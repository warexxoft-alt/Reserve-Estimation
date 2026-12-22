"""Unified, memory-safe data ingestion for .segy/.sgy, .pth, .las, .xlsx, .csv, .txt (up to 10 GB).
Design: nothing large is ever loaded whole. Uploads are streamed to disk in chunks, SEG-Y files are memory-mapped and scanned by
header only, CSV is read in chunks, XLSX in read-only mode. Local paths are registered in place (no copy)."""
from __future__ import annotations
import os, shutil, time, hashlib, urllib.request, numpy as np, pandas as pd
from . import config as C

def human(n): 
    for u in ("B", "kB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB": return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024
def kind_of(path):
    ext = os.path.splitext(path)[1].lower()
    return C.KINDS.get(ext, "unknown")
def check_size(nbytes):
    if nbytes > C.MAX_BYTES: raise ValueError(f"File is {human(nbytes)}; the limit is {human(C.MAX_BYTES)}.")

def save_stream(fileobj, dest_dir, name=None, chunk=C.CHUNK, max_bytes=C.MAX_BYTES):
    """Copy an uploaded object (anything with .read) to disk in chunks; enforce the size limit; return the path."""
    os.makedirs(dest_dir, exist_ok=True); name = os.path.basename(name or getattr(fileobj, "name", "upload.bin")); p = os.path.join(dest_dir, name); n = 0
    if hasattr(fileobj, "seek"): fileobj.seek(0)
    with open(p, "wb") as out:
        while True:
            b = fileobj.read(chunk)
            if not b: break
            n += len(b)
            if n > max_bytes: out.close(); os.remove(p); raise ValueError(f"Upload exceeds {human(max_bytes)}.")
            out.write(b)
    return p
def download(url, dest_dir, max_bytes=C.MAX_BYTES, chunk=C.CHUNK, timeout=60):
    """Stream an http(s) URL to disk (resumable-size check via Content-Length when given)."""
    if not url.lower().startswith(("http://", "https://")): raise ValueError("Only http(s) URLs are accepted.")
    os.makedirs(dest_dir, exist_ok=True); name = os.path.basename(url.split("?")[0]) or "download.bin"; p = os.path.join(dest_dir, name)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        cl = r.headers.get("Content-Length")
        if cl: check_size(int(cl))
        n = 0
        with open(p, "wb") as out:
            while True:
                b = r.read(chunk)
                if not b: break
                n += len(b); check_size(n); out.write(b)
    return p
def list_inbox(): return sorted(os.path.join(C.INBOX, f) for f in os.listdir(C.INBOX) if kind_of(f) != "unknown") if os.path.isdir(C.INBOX) else []

# ------------------------------------------------------------------ scanners (all memory-light)
def scan_las(p):
    import lasio; las = lasio.read(p, ignore_header_errors=True); df = las.df()
    return dict(kind="las", well=str(las.well.get("WELL", "?").value), n=len(df), curves=list(df.columns), start=float(df.index.min()), stop=float(df.index.max()), unit=las.curves[0].unit)
def scan_pth(p):
    from .io import read_pth; d = read_pth(p); return dict(kind="pth", stations=len(d), x0=float(d.x_m.iloc[0]), y0=float(d.y_m.iloc[0]), md_ft=(float(d.md_b_ft.min()), float(d.md_b_ft.max())), twt_ms=(float(d.z_m.min()), float(d.z_m.max())))
def scan_csv(p, nrows=2000, chunksize=250_000):
    """Schema from a preview; total row count by streaming chunks (never whole-file in memory)."""
    head = pd.read_csv(p, nrows=nrows, sep=None, engine="python"); n = 0
    for ch in pd.read_csv(p, chunksize=chunksize, usecols=[0], sep=None, engine="python"): n += len(ch)
    return dict(kind="csv", rows=n, columns=list(head.columns), dtypes={c: str(t) for c, t in head.dtypes.items()}, preview=head.head(10))
def scan_txt(p, nlines=60):
    lines = []
    with open(p, errors="ignore") as f:
        for i, l in enumerate(f):
            if i >= nlines: break
            lines.append(l.rstrip("\n")[:200])
    return dict(kind="txt", preview_lines=lines)
def scan_xlsx(p):
    out = {}
    if p.lower().endswith(".xls"):     # legacy Excel 97-2003: needs xlrd (pip install xlrd)
        try: import xlrd
        except ImportError: raise RuntimeError("legacy .xls needs the 'xlrd' package (pip install xlrd) or convert the file to .xlsx")
        wb = xlrd.open_workbook(p, on_demand=True)
        for sh in wb.sheets(): out[sh.name] = (sh.nrows, sh.ncols)
        return dict(kind="xlsx", sheets=out)
    import openpyxl; wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    for ws in wb.worksheets: out[ws.title] = (ws.max_row, ws.max_column)
    return dict(kind="xlsx", sheets=out)
def read_xlsx_sheet(p, sheet=0, nrows=None): return pd.read_excel(p, sheet_name=sheet, nrows=nrows, engine="xlrd" if p.lower().endswith(".xls") else None)
def read_csv_chunks(p, chunksize=250_000, **kw):
    """Generator of DataFrames; combine with .pipe / aggregation to process files larger than memory."""
    yield from pd.read_csv(p, chunksize=chunksize, sep=None, engine="python", **kw)

def open_segy(p, **kw):
    """segyio.open that falls back to the tolerant reader when segyio rejects the file (trace count vs file size, non-uniform traces ...)."""
    import segyio
    try: return segyio.open(p, "r", **kw)
    except Exception as e:
        if not kw.get("ignore_geometry"): raise  # geometry-dependent callers handle this themselves
        from . import segylite
        f = segylite.SegyLite(p); f.fallback_reason = f"{type(e).__name__}: {e}"; return f
def _dt(f):
    import segyio
    return f.dt_us() if hasattr(f, "dt_us") else segyio.tools.dt(f)

def _map_for(p):
    """Saved header mapping / manual geometry for this file (set in Data hub > File details > SEG-Y header mapping), or None."""
    try: from . import registry; return registry.segy_map_for(p)
    except Exception: return None
def scan_segy(p, sample_traces=2000):
    """Header-only scan of a SEG-Y file by memory mapping. Returns geometry, sampling, coordinate extent, scalar-corrected."""
    import segyio
    out = dict(kind="segy", size=os.path.getsize(p))
    with open_segy(p, ignore_geometry=True) as f:
        f.mmap(); n = f.tracecount
        if hasattr(f, "warnings"): out.update(tolerant_reader=True, reader_warnings=f.warnings, segyio_error=getattr(f, "fallback_reason", ""))
        out.update(traces=n, samples=len(f.samples), dt_ms=_dt(f) / 1000.0, t0_ms=float(f.samples[0]), tN_ms=float(f.samples[-1]), format=int(f.format), endian=str(f.endian))
        idx = np.unique(np.linspace(0, n - 1, min(n, sample_traces)).astype(int)); H = segyio.TraceField
        def attr(field): return np.array([f.header[i][field] for i in idx], float)
        sc = attr(H.SourceGroupScalar); sc = np.where(sc == 0, 1, sc); sc = np.where(sc < 0, 1.0 / np.abs(sc), sc)
        x = attr(H.CDP_X) * sc; y = attr(H.CDP_Y) * sc; il = attr(H.INLINE_3D); xl = attr(H.CROSSLINE_3D); mp = _map_for(p)
        if mp:
            from . import segyhdr as SH; x, y, il, xl = [np.asarray(a, float) for a in SH.coords(p, mp, idx)]; out["mapping_used"] = mp.get("mode")
        elif np.nanmax(np.abs(x)) == 0:
            try:
                from . import segyhdr as SH; s_ = SH.inspect(p); out["suggested_map"] = dict(s_["proposal"], traces_per_line=s_["traces_per_line"], notes=s_["notes"])
            except Exception as e: out["suggested_map"] = dict(error=f"{type(e).__name__}: {e}")
        out.update(x_range=(float(np.nanmin(x)), float(np.nanmax(x))), y_range=(float(np.nanmin(y)), float(np.nanmax(y))), il_range=(int(il.min()), int(il.max())), xl_range=(int(xl.min()), int(xl.max())), coords_present=bool(np.nanmax(np.abs(x)) > 0))
        s = np.array([f.trace[i] for i in idx[:50]]); out["amp_rms"] = float(np.sqrt(np.mean(s ** 2))); out["amp_absmax"] = float(np.abs(s).max())
        out["est_memory_if_loaded_GB"] = n * len(f.samples) * 4 / 1024 ** 3
    try:
        with segyio.open(p, "r") as f: out.update(structured=True, n_il=len(f.ilines), n_xl=len(f.xlines))
    except Exception: out["structured"] = False
    return out

def segy_trace_coords(p, chunk=200_000):
    """(trace_index, x, y, iline, xline) for all traces, read from headers in chunks (works for multi-GB files)."""
    import segyio; H = segyio.TraceField; mp = _map_for(p)
    if mp:
        from . import segyhdr as SH; X, Y, IL, XL = SH.coords(p, mp); return np.arange(len(X)), np.asarray(X, float), np.asarray(Y, float), np.asarray(IL), np.asarray(XL)
    with open_segy(p, ignore_geometry=True) as f:
        f.mmap(); n = f.tracecount; X = np.empty(n); Y = np.empty(n); IL = np.empty(n, int); XL = np.empty(n, int)
        sc = np.asarray(f.attributes(H.SourceGroupScalar)[:], float); sc = np.where(sc == 0, 1, np.where(sc < 0, 1.0 / np.abs(sc), sc))
        X[:] = np.asarray(f.attributes(H.CDP_X)[:], float) * sc; Y[:] = np.asarray(f.attributes(H.CDP_Y)[:], float) * sc
        IL[:] = f.attributes(H.INLINE_3D)[:]; XL[:] = f.attributes(H.CROSSLINE_3D)[:]
    return np.arange(n), X, Y, IL, XL
def segy_extract(p, trace_idx, t_ms=None):
    """Read only selected traces (random access through the memory map)."""
    import segyio
    with open_segy(p, ignore_geometry=True) as f:
        f.mmap(); tw = np.array(f.samples); A = np.stack([f.trace[int(i)] for i in trace_idx]).astype(np.float32)
    if t_ms is not None: m = (tw >= t_ms[0]) & (tw <= t_ms[1]); return tw[m], A[:, m]
    return tw, A
def segy_decimated_volume(p, step_il=4, step_xl=4, max_gb=2.0):
    """Structured SEG-Y: read every n-th inline/crossline into memory, refusing if the result would exceed max_gb."""
    import segyio
    with segyio.open(p, "r") as f:
        f.mmap(); il = np.array(f.ilines)[::step_il]; xl = np.array(f.xlines)[::step_xl]; ns = len(f.samples)
        if len(il) * len(xl) * ns * 4 / 1024 ** 3 > max_gb: raise MemoryError("Decimated volume still exceeds max_gb; increase the steps.")
        vol = np.empty((len(il), len(xl), ns), np.float32)
        for a, i in enumerate(il):
            sl = f.iline[int(i)]; vol[a] = sl[::step_xl][:len(xl)]
        return dict(data=vol, ilines=il, xlines=xl, twt=np.array(f.samples), dt_ms=_dt(f) / 1000.0)
def write_test_segy(path, n_il, n_xl, ns, x0, y0, dx=25.0, dt_us=2000, seed=0, scalar=-100):
    """Write a geo-referenced structured SEG-Y trace-by-trace (constant memory) for testing at any size."""
    import segyio
    spec = segyio.spec(); spec.format = 5; spec.samples = (np.arange(ns) * dt_us / 1000.0).astype("f4"); spec.ilines = np.arange(1, n_il + 1); spec.xlines = np.arange(1, n_xl + 1); spec.sorting = 2
    rng = np.random.default_rng(seed); H = segyio.TraceField
    with segyio.create(path, spec) as f:
        f.bin[segyio.BinField.Interval] = dt_us; k = 0
        for i in range(n_il):
            for j in range(n_xl):
                h = f.header[k]; h[H.INLINE_3D] = i + 1; h[H.CROSSLINE_3D] = j + 1; h[H.SourceGroupScalar] = scalar; h[H.CDP_X] = int((x0 + j * dx) * -scalar); h[H.CDP_Y] = int((y0 + i * dx) * -scalar); h[H.TRACE_SAMPLE_INTERVAL] = dt_us; h[H.TRACE_SAMPLE_COUNT] = ns
                f.trace[k] = rng.standard_normal(ns).astype("f4"); k += 1
    return path

def ingest(path_or_obj, name=None, dest=None):
    """Register one file: stream to disk if it is an upload object, classify, scan, return a record dict."""
    t0 = time.time(); dest = dest or C.WORK
    p = save_stream(path_or_obj, dest, name) if hasattr(path_or_obj, "read") else str(path_or_obj)
    size = os.path.getsize(p); check_size(size); k = kind_of(p); rec = dict(name=os.path.basename(p), path=p, kind=k, size=size, size_h=human(size))
    try: rec["meta"] = dict(las=scan_las, pth=scan_pth, csv=scan_csv, txt=scan_txt, xlsx=scan_xlsx, segy=scan_segy).get(k, lambda q: {})(p)
    except Exception as e: rec["error"] = f"{type(e).__name__}: {e}"
    rec["scan_s"] = round(time.time() - t0, 2); return rec

def segy_legacy(path, max_gb=1.0):
    """Adapter for the older tabs: a decimated in-memory cube (<= max_gb) from a SEG-Y of any size, as the dict read_segy() returns."""
    import segyio
    try:
        with segyio.open(path, "r") as f: ni, nj, ns = len(f.ilines), len(f.xlines), len(f.samples); dt = _dt(f) / 1000.0
        step = 1
        while (ni // step + 1) * (nj // step + 1) * ns * 4 / 1024 ** 3 > max_gb: step += 1
        v = segy_decimated_volume(path, step, step, max_gb); return dict(data=v["data"], dt_ms=v["dt_ms"], ilines=v["ilines"], xlines=v["xlines"], ntr=ni * nj, mode=f"3D cube (every {step}th line)", twt=v["twt"])
    except Exception:
        with open_segy(path, ignore_geometry=True) as f:
            n = f.tracecount; idx = np.linspace(0, n - 1, min(n, 20000)).astype(int); data = np.stack([f.trace[int(i)] for i in idx])
            return dict(data=data[:, None, :], dt_ms=_dt(f) / 1000.0, ilines=np.arange(len(idx)), xlines=np.array([0]), ntr=n, mode="unsorted traces (subsampled)", twt=np.array(f.samples))
