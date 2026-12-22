"""Approximate geographic reference of the local grid. The Soku-26 checkshot header carries BOTH grid coordinates (X, Y) and longitude/latitude for the surface
location and the bottom hole. That anchors a north-aligned local approximation (metres per degree from the WGS84 ellipsoid at the anchor latitude):
good to tens of metres over a few km, NOT an official CRS transform. Use it for orientation maps and labels only."""
import os, re, numpy as np
M_LAT = lambda lat: 111132.92 - 559.82 * np.cos(2 * np.radians(lat)) + 1.175 * np.cos(4 * np.radians(lat))
M_LON = lambda lat: 111412.84 * np.cos(np.radians(lat)) - 93.5 * np.cos(3 * np.radians(lat))
PAT = re.compile(r"(SUR|BHL)\s+LON=\s*([-\d.]+)\s+LAT=\s*([-\d.]+)\s+X=\s*([-\d.]+)\s+Y=\s*([-\d.]+)")
def anchor(path):
    """Parse the checkshot header: dict(lon0, lat0, x0, y0, bhl=(lon, lat, x, y), source, check_m). None if absent."""
    if not os.path.exists(path): return None
    got = {}
    for line in open(path, errors="ignore"):
        for m in PAT.finditer(line): got[m.group(1)] = tuple(float(v) for v in m.groups()[1:])
    if "SUR" not in got: return None
    lon0, lat0, x0, y0 = got["SUR"]; a = dict(lon0=lon0, lat0=lat0, x0=x0, y0=y0, bhl=got.get("BHL"), source=os.path.basename(path) + " (SUR line)")
    if a["bhl"]: lo, la = xy_to_lonlat(a["bhl"][2], a["bhl"][3], a); a["check_m"] = float(np.hypot((lo - a["bhl"][0]) * M_LON(lat0), (la - a["bhl"][1]) * M_LAT(lat0)))
    return a
def xy_to_lonlat(x, y, a):
    x = np.asarray(x, float); y = np.asarray(y, float); lat = a["lat0"] + (y - a["y0"]) / M_LAT(a["lat0"]); lon = a["lon0"] + (x - a["x0"]) / M_LON(lat); return lon, lat
def lonlat_to_xy(lon, lat, a):
    lat = np.asarray(lat, float); return a["x0"] + (np.asarray(lon, float) - a["lon0"]) * M_LON(lat), a["y0"] + (lat - a["lat0"]) * M_LAT(a["lat0"])
