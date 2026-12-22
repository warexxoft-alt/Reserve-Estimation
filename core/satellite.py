"""Satellite imagery access (near-real-time Sentinel-2 L2A through public STAC APIs), reading, cloud masking and spectral indices.

Providers: Earth Search (AWS, open, no key) and Microsoft Planetary Computer (anonymous; the SAS token is fetched automatically).
Reading uses rasterio windowed reads of Cloud-Optimized GeoTIFFs, so only the requested area is transferred.
Also: multi-band GeoTIFF upload and a labelled SYNTHETIC scene generator used for tests.
"Real time" here means the newest available acquisition: Sentinel-2 revisits every ~5 days (2 satellites), plus processing latency of hours to days.
NOT tested against the live services in the build sandbox (outbound access blocked); the request/response handling follows the public STAC specification and is
tested with mocked responses and local COG files."""
import os, time, json, datetime as dt
import numpy as np

PROVIDERS = {
    "Earth Search (AWS, open)": dict(url="https://earth-search.aws.element84.com/v1", coll="sentinel-2-l2a", sign=None, assets=dict(blue="blue", green="green", red="red", re1="rededge1", nir="nir", swir1="swir16", swir2="swir22", scl="scl")),
    "Planetary Computer (Microsoft)": dict(url="https://planetarycomputer.microsoft.com/api/stac/v1", coll="sentinel-2-l2a", sign="https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a", assets=dict(blue="B02", green="B03", red="B04", re1="B05", nir="B08", swir1="B11", swir2="B12", scl="SCL")),
}
BANDS = ("blue", "green", "red", "re1", "nir", "swir1", "swir2")

def search(bbox, days=30, max_cloud=40, provider="Earth Search (AWS, open)", limit=12, timeout=40, end=None):
    """STAC item search. bbox = (lon_min, lat_min, lon_max, lat_max). Returns list of dict(id, datetime, cloud, assets{band:href}, props), newest first."""
    import requests
    P = PROVIDERS[provider]; end = end or dt.datetime.now(dt.timezone.utc); start = end - dt.timedelta(days=int(days))
    body = {"collections": [P["coll"]], "bbox": list(map(float, bbox)), "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}", "limit": int(limit), "query": {"eo:cloud_cover": {"lt": float(max_cloud)}}, "sortby": [{"field": "properties.datetime", "direction": "desc"}]}
    r = requests.post(P["url"].rstrip("/") + "/search", json=body, timeout=timeout); r.raise_for_status(); out = []
    for f in r.json().get("features", []):
        a = {k: f["assets"][v]["href"] for k, v in P["assets"].items() if v in f.get("assets", {})}
        if not all(b in a for b in BANDS): continue
        pr = f.get("properties", {}); out.append(dict(id=f["id"], datetime=pr.get("datetime", ""), cloud=pr.get("eo:cloud_cover"), assets=a, props=pr, provider=provider))
    return out

def _sign(provider, hrefs, timeout=20):
    s = PROVIDERS[provider]["sign"]
    if not s: return hrefs
    import requests
    tok = requests.get(s, timeout=timeout).json()["token"]; return {k: v + ("&" if "?" in v else "?") + tok for k, v in hrefs.items()}

def read_scene(item, bbox, max_px=700, timeout_note=None):
    """Windowed read of all bands for the lon/lat bbox onto ONE common grid (<= max_px on the long side).
    Returns dict(bands{name: float32 reflectance 0..1 (NaN masked)}, scl, extent=(l,b,r,t) in `crs`, crs, bbox, px_m, item)."""
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.warp import transform_bounds
    hrefs = _sign(item.get("provider", "Earth Search (AWS, open)"), item["assets"]); bl = item["props"].get("s2:processing_baseline", "04.00") if item.get("props") else "04.00"
    try: off = -0.1 if float(bl) >= 4.0 else 0.0
    except ValueError: off = -0.1
    bands = {}; shape = None; ext = None; crs = None; px = None
    with rasterio.Env(GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_RETRY_DELAY=1, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2"):
        for name in BANDS + ("scl",):
            with rasterio.open(hrefs[name]) as ds:
                l, b, r, t = transform_bounds("EPSG:4326", ds.crs, *bbox); win = from_bounds(l, b, r, t, ds.transform).round_offsets().round_lengths()
                if shape is None:
                    sc = max(1.0, max(win.height, win.width) / max_px); shape = (max(2, int(win.height / sc)), max(2, int(win.width / sc))); crs = ds.crs.to_string(); px = ds.res[0] * sc
                    ext = (l, b, r, t)
                a = ds.read(1, window=win, out_shape=shape, resampling=rasterio.enums.Resampling.nearest if name == "scl" else rasterio.enums.Resampling.bilinear, boundless=True, fill_value=0).astype("float32")
                bands[name] = a
    scl = bands.pop("scl").astype(np.uint8); valid = np.all([bands[k] > 0 for k in BANDS], axis=0)
    for k in BANDS: bands[k] = np.where(valid, bands[k] / 10000.0 + off, np.nan).clip(0, 1.5)
    return dict(bands=bands, scl=scl, extent=ext, crs=crs, bbox=tuple(bbox), px_m=px, item=dict(id=item["id"], datetime=item["datetime"], cloud=item["cloud"]), synthetic=False)

def cloud_mask(scl):
    """True where pixel is unusable: no data(0), saturated(1), cloud shadow(3), cloud medium/high(8,9), cirrus(10), snow(11)."""
    return np.isin(scl, (0, 1, 3, 8, 9, 10, 11))
def water_mask_scl(scl): return scl == 6

def read_geotiff(path, band_order=("blue", "green", "red", "re1", "nir", "swir1", "swir2"), scale=1.0, offset=0.0, max_px=900):
    """Multi-band GeoTIFF (e.g. exported from Sentinel Hub / GEE). band_order names the first bands in file order; scale/offset convert to reflectance."""
    import rasterio
    with rasterio.open(path) as ds:
        if ds.count < len(band_order): raise ValueError(f"File has {ds.count} bands but {len(band_order)} are needed ({band_order}).")
        sc = max(1.0, max(ds.height, ds.width) / max_px); shape = (int(ds.height / sc), int(ds.width / sc)); arr = ds.read(list(range(1, len(band_order) + 1)), out_shape=shape).astype("float32")
        b = ds.bounds; crs = ds.crs.to_string() if ds.crs else "unknown"
    bands = {n: np.where(arr[i] != 0, arr[i] * scale + offset, np.nan) for i, n in enumerate(band_order)}
    return dict(bands=bands, scl=np.zeros(shape, np.uint8), extent=(b.left, b.bottom, b.right, b.top), crs=crs, bbox=None, px_m=None, item=dict(id=os.path.basename(path), datetime="", cloud=None), synthetic=False)

# ------------------------------------------------------------------ indices
def _nd(a, b): return (a - b) / (a + b + 1e-9)
def indices(B):
    """Spectral indices (inputs are surface reflectance 0..1). References are listed in REFERENCES.md (†)."""
    blue, green, red, re1, nir, s1, s2 = (B[k] for k in BANDS); bright = (blue + green + red) / 3
    return {
        "NDVI": _nd(nir, red), "NDRE": _nd(nir, re1), "NDWI": _nd(green, nir), "MNDWI": _nd(green, s1), "NDMI": _nd(nir, s1),
        "BSI": _nd((s1 + red), (nir + blue)), "NDTI": _nd(red, green), "NDCI": _nd(re1, red), "SI_salt": np.sqrt(np.clip(green * red, 0, None)),
        "SWIR_ratio": s2 / (s1 + 1e-9), "Brightness": bright, "SWIR1": s1, "SWIR2": s2, "Red": red, "Green": green, "NIR": nir,
    }
def water_mask(idx, scl=None):
    m = idx["MNDWI"] > 0.1
    if scl is not None and scl.any(): m = m | water_mask_scl(scl)
    return m & np.isfinite(idx["MNDWI"])

# ------------------------------------------------------------------ synthetic scene (for tests/demo; labelled synthetic)
TYPES = ["Hydrocarbon", "Saline brine", "Acid / heavy-metal stress", "Sediment / turbidity", "Algal / nutrient"]
SIG = dict(veg=(.03, .06, .03, .15, .40, .20, .10), soil=(.08, .11, .15, .20, .25, .35, .30), water=(.05, .06, .04, .03, .02, .01, .005))
def synthetic_scene(n=240, seed=0, n_patches=5, noise=0.012, strength=1.0):
    """Land (vegetation / bare soil mosaic) + a river, with randomly placed contaminant patches of known type.
    Returns scene dict + truth dict(type_map int (0 none, 1..5), mask). DESIGNED signatures: use only as a pipeline test, not as evidence of field accuracy."""
    rng = np.random.default_rng(seed); yy, xx = np.mgrid[0:n, 0:n]; sm = lambda a, s: __import__("scipy.ndimage", fromlist=["x"]).gaussian_filter(a, s)
    veg_f = np.clip((sm(rng.normal(size=(n, n)), 18) * 25 + 0.5), 0, 1)[..., None]
    river = np.abs(yy - (n * 0.55 + 18 * np.sin(xx / 26.0))) < 9; lake = (xx - 0.8 * n) ** 2 + (yy - 0.2 * n) ** 2 < (0.11 * n) ** 2; water = river | lake
    land = np.array(SIG["veg"]) * veg_f + np.array(SIG["soil"]) * (1 - veg_f); bands = np.where(water[..., None], np.array(SIG["water"]), land)
    bands = bands * (1 + 0.06 * sm(rng.normal(size=(n, n)), 3)[..., None] * 8)
    truth = np.zeros((n, n), int); tries = 0; placed = 0; order = rng.permutation(len(TYPES))
    while placed < n_patches and tries < 300:
        tries += 1; t = int(order[placed % len(TYPES)]); r = rng.integers(n // 22, n // 11); cx, cy = rng.integers(r + 3, n - r - 3, 2); blob = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        w = water[blob].mean()
        if (t in (3, 4) and w < 0.9) or (t in (0, 1, 2) and (t != 0 and w > 0.1)) or (t == 0 and 0.15 < w < 0.85) or (truth[blob] > 0).any(): continue
        edge = np.clip(1 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r, 0, 1) ** 0.5 * blob * strength; E = edge[..., None]
        if t == 0:
            if w > 0.5: bands = bands + E * np.array([.02, .03, .04, .04, .06, .02, .01])
            else: bands = bands * (1 - 0.45 * E) * (1 - E * np.array([0, 0, 0, 0, .1, .25, .35]))
        elif t == 1: bands = bands + E * np.array([.07, .09, .10, .09, .03, .08, .06]) - E * np.array([0, 0, 0, .05, .14, 0, 0])
        elif t == 2: bands = bands * (1 - E * np.array([0, 0, -.6, .25, .45, .05, .05]))
        elif t == 3: bands = bands + E * np.array([.03, .06, .09, .08, .05, .005, 0])
        else: bands = bands + E * np.array([.01, .06, .02, .09, .06, .005, 0])
        truth[blob & (edge > 0.25)] = t + 1; placed += 1
    bands = np.clip(bands + rng.normal(0, noise, bands.shape), 0.001, 1.2).astype("float32"); B = {k: bands[..., i] for i, k in enumerate(BANDS)}
    scl = np.where(water, 6, 4).astype(np.uint8); lon0, lat0 = 6.20, 5.30; ext = (lon0, lat0, lon0 + n * 0.0001, lat0 + n * 0.0001)
    return dict(bands=B, scl=scl, extent=ext, crs="EPSG:4326", bbox=ext, px_m=11.1, item=dict(id=f"SYNTHETIC-{seed}", datetime="", cloud=0), synthetic=True), dict(type_map=truth, water=water)

def pixel_lonlat(scene, rc):
    """(row, col) arrays -> lon, lat (works for EPSG:4326 extents and projected CRS)."""
    l, b, r, t = scene["extent"]; h, w = next(iter(scene["bands"].values())).shape; x = l + (np.asarray(rc[1]) + .5) / w * (r - l); y = t - (np.asarray(rc[0]) + .5) / h * (t - b)
    if scene["crs"] and scene["crs"].upper() not in ("EPSG:4326", "UNKNOWN"):
        from rasterio.warp import transform; lo, la = transform(scene["crs"], "EPSG:4326", np.atleast_1d(x), np.atleast_1d(y)); return np.array(lo), np.array(la)
    return x, y
def rgb(scene, gain=3.0):
    B = scene["bands"]; a = np.dstack([B["red"], B["green"], B["blue"]]); return np.clip(np.nan_to_num(a) * gain, 0, 1)
