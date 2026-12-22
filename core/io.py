"""Data loaders: LAS, deviation (.pth), SEG-Y, ROKDOC (.rok), Eclipse UNRST, and URL download."""
from __future__ import annotations
import io, os, re, tempfile, zipfile, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
NULLS = (-9999, -999.25, -999.0, 9999.0)

def _to_path(src, suffix=""):
    """Accept a path, bytes, or a file-like object (Streamlit UploadedFile) and return a real path."""
    if isinstance(src, (str, os.PathLike)): return str(src)
    data = src.getvalue() if hasattr(src, "getvalue") else (src.read() if hasattr(src, "read") else src)
    f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix); f.write(data); f.close(); return f.name

def read_las(src):
    """Return (DataFrame indexed by the reference curve, meta dict). Nulls become NaN."""
    import lasio
    p = _to_path(src, ".las")
    if os.path.getsize(p) == 0: raise ValueError("The LAS file is empty (0 bytes); re-upload it.")
    las = lasio.read(p, ignore_header_errors=True)
    df = las.df()
    for n in NULLS: df = df.replace(n, np.nan)
    df = df.loc[:, df.notna().any()]
    meta = {"well": str(las.well.get("WELL", las.well.get("WELL-NAME", "?")).value),
            "index_name": df.index.name, "index_unit": las.curves[0].unit,
            "units": {c.mnemonic: c.unit for c in las.curves[1:] if c.mnemonic in df.columns},
            "descr": {c.mnemonic: (c.descr or "")[:80] for c in las.curves[1:] if c.mnemonic in df.columns},
            "n": len(df), "start": float(df.index.min()), "stop": float(df.index.max())}
    return df, meta

def read_pth(src):
    """Parse the '4PL' deviation file. Columns are INFERRED as x(m), y(m), z(m, depth), MD_top(ft), MD_base(ft)."""
    p = _to_path(src, ".pth"); rows = []
    for line in open(p, errors="ignore"):
        if line.startswith("4PL"):
            v = line.split()[1:]
            if len(v) >= 5: rows.append([float(t) for t in v[:5]])
    if not rows: raise ValueError("No 4PL rows found in the path file.")
    d = pd.DataFrame(rows, columns=["x_m", "y_m", "z_m", "md_a_ft", "md_b_ft"])
    return d[d.md_a_ft > 0].reset_index(drop=True)

def read_segy(src, ignore_geometry=False):
    """Read a SEG-Y file with segyio. Returns dict(data, dt_ms, ilines, xlines, ntr, mode)."""
    import segyio
    p = _to_path(src, ".segy")
    try:
        if ignore_geometry: raise RuntimeError
        with segyio.open(p, "r") as f:
            f.mmap(); data = segyio.tools.cube(f)
            return dict(data=data, dt_ms=segyio.tools.dt(f) / 1000.0, ilines=np.array(f.ilines), xlines=np.array(f.xlines),
                        ntr=f.tracecount, mode="3D cube", twt=np.array(f.samples))
    except Exception:
        from .ingest import open_segy, _dt
        with open_segy(p, ignore_geometry=True) as f:
            data = np.stack([f.trace[i] for i in range(min(f.tracecount, 20000))])
            return dict(data=data[:, None, :], dt_ms=_dt(f) / 1000.0, ilines=np.arange(data.shape[0]),
                        xlines=np.array([0]), ntr=f.tracecount, mode="unsorted traces", twt=np.array(f.samples))

def read_rok(src):
    """Summarise a ROKDOC archive (.rok = zip). Returns (equation names, table row counts)."""
    p = _to_path(src, ".rok"); z = zipfile.ZipFile(p)
    eq = sorted(n.split("/")[1] for n in z.namelist() if n.startswith("equations/") and len(n.split("/")) > 1 and n.split("/")[1])
    tables = {}
    if "Database/database.script" in z.namelist():
        s = z.read("Database/database.script").decode("latin1")
        for t in re.findall(r"INSERT INTO (\w+) ", s): tables[t] = tables.get(t, 0) + 1
    return eq, tables

def read_unrst(src):
    """Read an Eclipse/OPM binary restart (UNRST) with resdata or opm if available. Returns dict of arrays."""
    p = _to_path(src, ".UNRST"); err = []
    try:
        from resdata.resfile import ResdataFile
        f = ResdataFile(p); return {k: np.array(f[k][0].numpy_copy()) for k in ("PRESSURE", "SWAT", "SGAS") if k in f}
    except Exception as e: err.append(f"resdata: {e}")
    try:
        from opm.io.ecl import EclFile
        f = EclFile(p); out = {}
        for k in ("PRESSURE", "SWAT", "SGAS"):
            if f.__contains__(k): out[k] = np.array(f[k][0] if hasattr(f[k], "__getitem__") else f[k])
        return out
    except Exception as e: err.append(f"opm: {e}")
    raise RuntimeError("No UNRST reader available (" + "; ".join(err) + "). Install `resdata` or `opm` (see TUTORIAL).")

def fetch_url(url, max_mb=300):
    """Download a dataset by URL (https only) with a size cap. Returns bytes."""
    import requests
    if not url.lower().startswith(("https://", "http://")): raise ValueError("Only http(s) URLs are supported.")
    r = requests.get(url, stream=True, timeout=60); r.raise_for_status(); buf = io.BytesIO(); n = 0
    for chunk in r.iter_content(1 << 20):
        n += len(chunk)
        if n > max_mb * 2**20: raise ValueError(f"File larger than {max_mb} MB cap.")
        buf.write(chunk)
    return buf.getvalue()

def md_to_tvd(pth: pd.DataFrame, md_ft):
    """Interpolate TVD (m, inferred from z column) at given MD (ft) using the upper MD column."""
    return np.interp(md_ft, pth.md_a_ft.values, pth.z_m.values)
