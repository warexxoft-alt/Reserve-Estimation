"""SEG-Y trace-header inspector and geometry mapping for files whose coordinates / line numbers are NOT in the standard bytes
(CDP_X/CDP_Y 181/185, INLINE 189, CROSSLINE 193) or are absent altogether.
inspect(path)  -> candidate table for every 4-byte header position + an automatic proposal (inline, crossline, X, Y, scalar).
coords(path, mapping) -> (X, Y, IL, XL) for all traces from byte positions ("headers") or from a manual regular geometry ("manual").
Works on multi-GB files: only the headers are read (memory map, chunked) and the reader is the tolerant SegyLite, so truncated/padded files are fine."""
import numpy as np, pandas as pd
from .segylite import SegyLite

NAMES = {1: "TRACE_SEQ_LINE", 5: "TRACE_SEQ_FILE", 9: "FFID", 13: "TRACE_NO_IN_FIELD_REC", 17: "ENERGY_SRC_POINT", 21: "CDP_ENSEMBLE", 25: "TRACE_NO_IN_ENSEMBLE", 37: "OFFSET", 41: "RECEIVER_ELEV", 45: "SOURCE_ELEV",
         73: "SOURCE_X", 77: "SOURCE_Y", 81: "GROUP_X", 85: "GROUP_Y", 181: "CDP_X", 185: "CDP_Y", 189: "INLINE_3D", 193: "CROSSLINE_3D", 197: "SHOTPOINT", 237: "(user)"}
STD_PAIRS = [(181, 185), (73, 77), (81, 85)]

def _open(path): return SegyLite(path)
def field(f, byte, width=4, idx=None):
    """Raw header field (big/little endian per file) for all traces or the traces in idx; byte is 1-based as in the SEG-Y standard."""
    idx = np.arange(f._n) if idx is None else np.asarray(idx, np.int64); o = f._offs(idx); out = np.empty(len(o), np.int64); dt = f._e + ("i4" if width == 4 else "i2")
    for s in range(0, len(o), 400_000):
        oo = o[s:s + 400_000]; g = f._mm[(oo[:, None] + (byte - 1) + np.arange(width)[None, :])]; out[s:s + 400_000] = np.ascontiguousarray(g).view(dt).ravel()
    return out
def scalar_of(v):
    v = np.asarray(v, float); a = np.where(v == 0, 1.0, np.abs(v)); return np.where(v == 0, 1.0, np.where(v < 0, 1.0 / a, v))

def inspect(path, n_contig=30000, n_strided=4000, wells_xy=None):
    """Return dict(table, proposal, n_traces, ns, dt_ms). wells_xy: optional list of (x, y) in metres to test whether candidate coordinates fall near the wells."""
    f = _open(path); n = f._n; nc = min(n, n_contig); ci = np.arange(nc); si = np.unique(np.linspace(0, n - 1, min(n, n_strided)).astype(np.int64)); rows = {}
    for b in range(1, 238):
        a = field(f, b, 4, ci); s = field(f, b, 4, si); d = np.diff(a); nzd = d[d != 0]
        if len(nzd): vals, cnt = np.unique(nzd, return_counts=True); step = int(vals[cnt.argmax()]); fstep = float(cnt.max() / len(nzd))
        else: step, fstep = 0, 0.0
        chg = np.flatnonzero(d != 0); runs = np.diff(np.r_[-1, chg, len(a) - 1]) if len(a) > 1 else np.array([len(a)])
        rows[b] = dict(byte=b, name=NAMES.get(b, ""), vmin=int(s.min()), vmax=int(s.max()), n_unique=int(len(np.unique(s))), nonzero_frac=float((s != 0).mean()), median_run=float(np.median(runs)), step=step, step_frac=fstep,
                       changes_contig=int(len(chg)), smooth=float(np.median(np.abs(nzd)) / (np.ptp(s) + 1e-9)) if len(nzd) else 1.0)
    T = pd.DataFrame(rows.values()); sc_raw = field(f, 71, 2, si); sv = int(pd.Series(sc_raw).mode().iloc[0]); sc = float(scalar_of([sv])[0]); notes = []; prop = dict(il=None, xl=None, x=None, y=None, scalar_byte=71, scalar_value=sv, confidence="none")
    live = T[(T.n_unique > 1) & (T.vmax - T.vmin > 0)]
    # inline-like: constant for long runs, then steps; crossline-like: steps every trace and cycles
    ilc = live[(live.median_run >= 5) & (live.changes_contig >= 1) & (live.vmax < 10_000_000) & (live.vmin >= 0)].sort_values(["byte"]); xlc = live[(live.median_run <= 1.5) & (live.step_frac > .8) & (live.step != 0) & (live.n_unique >= 10) & (live.vmax < 10_000_000) & (live.vmin >= 0)]
    pri = lambda df, pref: next((b for b in pref if b in set(df.byte)), (int(df.byte.iloc[0]) if len(df) else None))
    prop["il"] = pri(ilc, (189, 9, 5, 21)); prop["xl"] = pri(xlc, (193, 21, 25, 13))
    if prop["il"] == prop["xl"]: prop["xl"] = None
    pairs = STD_PAIRS + [(b, b + 4) for b in range(1, 234) if b not in {x for p in STD_PAIRS for x in p}]
    best = None
    for bx, by in pairs:
        rx, ry = T[T.byte == bx].iloc[0], T[T.byte == by].iloc[0]
        if rx.n_unique < 20 or ry.n_unique < 20 or rx.nonzero_frac < .9 or ry.nonzero_frac < .9: continue
        x = field(f, bx, 4, si) * sc; y = field(f, by, 4, si) * sc; score = (bx in {p[0] for p in STD_PAIRS}) * 1.0
        if wells_xy is not None and len(wells_xy):
            wx, wy = np.array(wells_xy).T; inside = (x.min() - 500 <= wx) & (wx <= x.max() + 500) & (y.min() - 500 <= wy) & (wy <= y.max() + 500); score += 3.0 * inside.mean()
        if rx.smooth < .05 or ry.smooth < .05: score += .5
        if best is None or score > best[0]: best = (score, bx, by, x, y)
    if best:
        _, bx, by, x, y = best; prop.update(x=bx, y=by, x_range=(float(x.min()), float(x.max())), y_range=(float(y.min()), float(y.max())))
        if wells_xy is not None and len(wells_xy): wx, wy = np.array(wells_xy).T; prop["wells_inside"] = int(((x.min() - 500 <= wx) & (wx <= x.max() + 500) & (y.min() - 500 <= wy) & (wy <= y.max() + 500)).sum())
        prop["confidence"] = "high" if prop["il"] and prop["xl"] and prop.get("wells_inside", 1) else "medium"
    else: notes.append("No header position holds plausible coordinates (non-zero, varying). Use the manual geometry option.")
    L = None
    if prop["il"]:
        r = T[T.byte == prop["il"]].iloc[0]; L = int(r.median_run) if r.median_run > 1 else None
    if prop["xl"] is None and prop["il"] is None: notes.append("No inline/crossline-like fields found: traces are probably stored line after line without numbers.")
    return dict(table=T, proposal=prop, n_traces=int(n), ns=int(f.ns0), dt_ms=float(f.dt_us()) / 1000.0, traces_per_line=L, notes=notes, endian=f.endian, warnings=list(f.warnings))

def manual_coords(n, nxl, x0, y0, dx, dy, az_deg=0.0, il0=1, xl0=1, snake=False, flip=False):
    """Regular geometry for files without coordinates: trace i -> line i // nxl, position i % nxl (reversed on odd lines if snake). az_deg = azimuth of the in-line direction (clockwise from north)."""
    i = np.arange(n); line = i // nxl; pos = i % nxl
    if snake: pos = np.where(line % 2 == 1, nxl - 1 - pos, pos)
    a = np.deg2rad(az_deg); ux, uy = np.sin(a), np.cos(a); vx, vy = (-np.cos(a), np.sin(a)) if flip else (np.cos(a), -np.sin(a))    # u along the line, v across lines (to the right of u)
    X = x0 + pos * dx * ux + line * dy * vx; Y = y0 + pos * dx * uy + line * dy * vy
    return X, Y, (line + il0).astype(np.int64), (pos + xl0).astype(np.int64)
def coords(path, mapping, idx=None):
    """(X, Y, IL, XL) from a saved mapping. mapping = dict(mode='headers', il, xl, x, y, scalar_byte, scalar_value|None) or dict(mode='manual', nxl, x0, y0, dx, dy, az_deg, il0, xl0, snake)."""
    f = _open(path); n = f._n
    if mapping.get("mode") == "manual":
        X, Y, IL, XL = manual_coords(n, int(mapping["nxl"]), mapping["x0"], mapping["y0"], mapping.get("dx", 25.0), mapping.get("dy", 25.0), mapping.get("az_deg", 0.0), mapping.get("il0", 1), mapping.get("xl0", 1), mapping.get("snake", False), mapping.get("flip", False))
        return (X, Y, IL, XL) if idx is None else (X[idx], Y[idx], IL[idx], XL[idx])
    if not mapping.get("x") or not mapping.get("y"): raise ValueError("The header mapping has no X/Y byte positions: use the header inspector or enter a manual geometry.")
    sv = mapping.get("scalar_value"); sc = scalar_of(field(f, mapping.get("scalar_byte", 71), 2, idx)) if sv is None else float(scalar_of([sv])[0])
    X = field(f, mapping["x"], 4, idx) * sc; Y = field(f, mapping["y"], 4, idx) * sc
    IL = field(f, mapping["il"], 4, idx) if mapping.get("il") else np.zeros(len(X), np.int64); XL = field(f, mapping["xl"], 4, idx) if mapping.get("xl") else np.zeros(len(X), np.int64)
    return X, Y, IL, XL
def write_test_segy_custom(path, n_il, n_xl, ns, x0, y0, dx=25.0, dt_us=4000, bytes_=dict(il=9, xl=21, x=73, y=77), scalar=-100, write_coords=True, seed=0):
    """Test helper: structured-looking SEG-Y whose line numbers/coordinates sit in NON-standard bytes (or nowhere); CDP_X/Y and INLINE/XLINE stay zero."""
    import segyio
    spec = segyio.spec(); spec.format = 5; spec.samples = (np.arange(ns) * dt_us / 1000.0).astype("f4"); spec.tracecount = n_il * n_xl; rng = np.random.default_rng(seed)
    with segyio.create(path, spec) as f:
        f.bin[segyio.BinField.Interval] = dt_us; k = 0
        for i in range(n_il):
            for j in range(n_xl):
                h = f.header[k]; h[segyio.TraceField.TRACE_SAMPLE_INTERVAL] = dt_us; h[segyio.TraceField.TRACE_SAMPLE_COUNT] = ns
                if write_coords:
                    h[71] = scalar; h[bytes_["il"]] = i + 100; h[bytes_["xl"]] = j + 1000
                    h[bytes_["x"]] = int((x0 + j * dx) * -scalar); h[bytes_["y"]] = int((y0 + i * dx) * -scalar)
                f.trace[k] = rng.standard_normal(ns).astype("f4"); k += 1
    return path
