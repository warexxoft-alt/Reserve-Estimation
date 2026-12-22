"""Multi-well loaders (LQC LAS, checkshot, directional survey, wellhead xlsx), per-well normalisation, leave-one-well-out CV,
and chunked upload helpers for very large files (the app is configured for uploads up to 6 GB)."""
import os, re, shutil, numpy as np, pandas as pd, lasio
CHUNK = 8 * 1024 * 1024
def save_upload_stream(fileobj, dest_dir, name=None, **kw):
    """Kept for backward compatibility; delegates to core.ingest.save_stream (chunked, size-limited)."""
    from .ingest import save_stream; return save_stream(fileobj, dest_dir, name, **kw)

def read_lqc(src):
    """LQC log -> DataFrame indexed by depth (ft) with columns RHOB, DT, GR, RT, CALI where present. -9999 -> NaN."""
    l = lasio.read(src); d = l.df().replace(-9999, np.nan)
    ren = {c: n for c in d.columns for n, pat in (("RHOB", r"^(DEN|RHOB)"), ("DT", r"^(DT|DTC)"), ("GR", r"^GR"), ("RT", r"^RT"), ("CALI", r"^CALI")) if re.match(pat, c, re.I)}
    d = d.rename(columns=ren); d = d[[c for c in ("RHOB", "DT", "GR", "RT", "CALI") if c in d.columns]]
    return d, {"well": str(l.well["WELL"].value).strip(), "start": float(l.well["STRT"].value), "stop": float(l.well["STOP"].value)}
def read_checkshot(src):
    """Return DataFrame depth_ft, twt_ms. Handles tz_CheckShot (SUBDAT depth / seismic time, ms TWT) and *_chk.vel (TWT or OWT; OWT is detected by the
    velocity implied if t were one-way: depth/(t/1000) below 5,000 ft/s is implausible for sediments, so t is two-way; above it, t is one-way and is doubled)."""
    rows = []
    for ln in open(src, errors="ignore"):
        p = ln.split()
        if len(p) == 2 and re.match(r"^-?\d+(\.\d+)?$", p[0]) and re.match(r"^-?\d+(\.\d+)?$", p[1]): rows.append((float(p[0]), float(p[1])))
    d = pd.DataFrame(rows, columns=["depth_ft", "t_ms"]); d = d[d.depth_ft > 0].reset_index(drop=True)
    if d.empty: return d.rename(columns={"t_ms": "twt_ms"})
    v = d.depth_ft.iloc[0] / (d.t_ms.iloc[0] / 1000.0)
    owt = v >= 5000; d["twt_ms"] = d.t_ms * (2.0 if owt else 1.0); d["kind"] = "OWT x2" if owt else "TWT"
    d["avg_v_ftps"] = d.depth_ft / (d.twt_ms / 2000.0); return d.drop(columns="t_ms")
def read_dev(src):
    """Baker Atlas-style directional survey -> MD, INC, AZI, TVD, NS, EW (ft)."""
    rows = []
    for ln in open(src, errors="ignore"):
        p = ln.split()
        if len(p) == 6:
            try: rows.append([float(x) for x in p])
            except ValueError: pass
    return pd.DataFrame(rows, columns=["MD", "INC", "AZI", "TVD", "NS", "EW"])
def read_wellhead(src):
    """wellhead xlsx with 'Name', 'X', 'Y', 'TD' columns in either order and a unit row -> dict(name, x_m, y_m, td_ft)."""
    t = pd.read_excel(src, header=None).dropna(how="all"); cols = [str(c).strip().lower() for c in t.iloc[0]]
    vals = list(t.iloc[1]); out = dict(zip(cols, vals))
    return {"name": str(out.get("name")).replace("_", "-"), "x_m": float(out["x"]), "y_m": float(out["y"]), "td_ft": float(out["td"])}
def read_xy_txt(src, name):
    """'Well 32' note with 'Lat - <northing>' and 'Long - <easting>' lines (projected metres, labels as written) -> wellhead dict."""
    t = open(src, errors="ignore").read(); y = float(re.search(r"Lat\D*([\d.]+)", t).group(1)); x = float(re.search(r"Long\D*([\d.]+)", t).group(1)); return {"name": name, "x_m": x, "y_m": y, "td_ft": float("nan")}
def normalise_gr(gr, lo=5, hi=95, ref=(20.0, 120.0)):
    a, b = np.nanpercentile(gr, [lo, hi]); return (gr - a) / (b - a) * (ref[1] - ref[0]) + ref[0]
def load_bundle(data_dir):
    """Load every well in `data_dir`/multiwell (lqc_*.las, soku13 las, wellheads.json, checkshot, dev) into {name: {df, x_m, y_m, td_ft}}."""
    W = {}; md = os.path.join(data_dir, "multiwell"); heads = {}
    for f in sorted(os.listdir(md)):
        p = os.path.join(md, f)
        if f.lower().endswith(".xlsx"): h = read_wellhead(p); heads[h["name"].upper()] = h
    for f in sorted(os.listdir(md)):
        if f.lower().startswith("well_32"): h = read_xy_txt(os.path.join(md, f), "Soku-32"); heads["SOKU-32"] = h
    for f in sorted(os.listdir(md)):
        p = os.path.join(md, f)
        if f.lower().endswith(".las") and "LQC" in f.upper():
            d, m = read_lqc(p); nm = m["well"].upper().replace("SOKU-", "SOKU-"); W[nm] = {"df": d, "meta": m}
    return W, heads
def density_table(wells, normalise=True, window13=(12795.0, 13480.5), soku13=None):
    """Stack all wells into a Task-B table (RHOB, DT, GR[, RT]) with a `well` column; Soku-13 uses its analysis window."""
    parts = []
    for nm, w in wells.items():
        d = w["df"][["RHOB", "DT", "GR"]].dropna(); d = d[(d.RHOB > 1.5) & (d.RHOB < 3.2) & (d.DT > 30) & (d.DT < 200)]; d = d.assign(well=nm, depth=d.index.values); parts.append(d)
    if soku13 is not None:
        s = soku13.loc[window13[0]:window13[1], ["RHOB", "DTC_JN", "GR_JN"]].dropna(); s.columns = ["RHOB", "DT", "GR"]; parts.append(s.assign(well="SOKU-13", depth=s.index.values))
    T = pd.concat(parts, ignore_index=True)
    if normalise: T["GR_n"] = T.groupby("well").GR.transform(normalise_gr)
    return T
def lowo(T, feats, models, thin=2):
    """Leave-one-well-out. models: dict name -> sklearn estimator factory. Returns per-well metrics and predictions."""
    from sklearn.base import clone
    rows, preds = [], {}
    for te in T.well.unique():
        tr = T[T.well != te].iloc[::thin]; X = T[T.well == te]
        for nm, mk in models.items():
            if nm == "Gardner": p = 0.23 * (1e6 / X.DT.values) ** 0.25
            elif nm == "Train-mean": p = np.full(len(X), tr.RHOB.mean())
            else: m = clone(mk); m.fit(tr[feats], tr.RHOB); p = m.predict(X[feats])
            e = p - X.RHOB.values; rows.append(dict(held_out=te, model=nm, n=len(X), RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), bias=float(e.mean()), R2=float(1 - np.sum(e ** 2) / np.sum((X.RHOB - X.RHOB.mean()) ** 2)))); preds[(te, nm)] = p
    return pd.DataFrame(rows), preds
