"""Contaminant screening from imagery + in-situ data: anomaly detection, type attribution, trend forecast and plume spread forecast.

IMPORTANT (scientific status). Detection is statistical (robust multivariate anomaly vs. the scene's own background, per land-cover class).
Type attribution is a transparent KNOWLEDGE-BASED scoring of index anomalies (rule weights in RULES; every score is reported with its evidence). The rules encode
commonly reported spectral behaviour (darkening and SWIR absorption by hydrocarbons, bright salt crusts, vegetation stress, turbidity and chlorophyll signals in
water) and have NOT been calibrated or validated on field-confirmed incidents. Output is a ranked hypothesis for targeting sampling, never proof of a contaminant.
A supervised model can replace the rules when labelled examples are supplied (cross-validated, permutation-tested)."""
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from . import satellite as S

CLASSES = ["Hydrocarbon", "Saline brine", "Acid / heavy-metal stress", "Sediment / turbidity", "Algal / nutrient"]
FEATS = ["NDVI", "NDRE", "NDMI", "BSI", "NDTI", "NDCI", "SI_salt", "SWIR_ratio", "Brightness", "SWIR1", "SWIR2", "Red", "Green", "NIR"]
# (feature, weight) per class and context. positive weight: higher-than-background raises the score; negative weight: lower-than-background raises it.
RULES = {
    "land": {
        "Hydrocarbon": [("Brightness", -.8), ("SWIR1", -.8), ("SWIR2", -.9), ("NDVI", -.5), ("SWIR_ratio", -.3)],
        "Saline brine": [("Brightness", .9), ("SI_salt", .8), ("SWIR1", .6), ("NDVI", -.5), ("BSI", .3)],
        "Acid / heavy-metal stress": [("NDVI", -1.0), ("NDRE", -.8), ("NIR", -.4), ("Red", .6)],
    },
    "water": {
        "Hydrocarbon": [("NIR", .8), ("Brightness", .5), ("NDTI", -.2)],
        "Sediment / turbidity": [("NDTI", 1.0), ("Red", .8), ("NIR", .4)],
        "Algal / nutrient": [("NDCI", 1.0), ("Green", .6), ("NDTI", -.3)],
    },
}
# in-situ evidence: (column, test, class, weight)
INSITU = [("pH", lambda v: v < 5.5, "Acid / heavy-metal stress", 2.0), ("EC_uScm", lambda v: v > 2500, "Saline brine", 2.0), ("TPH_mgL", lambda v: v > 10, "Hydrocarbon", 2.5),
          ("turbidity_NTU", lambda v: v > 50, "Sediment / turbidity", 2.0), ("chlorophyll_ugL", lambda v: v > 20, "Algal / nutrient", 2.0), ("heavy_metals_mgL", lambda v: v > 1, "Acid / heavy-metal stress", 1.5)]

def robust_z(x, mask_ref):
    ref = x[mask_ref & np.isfinite(x)]
    if ref.size < 30: return np.full_like(x, np.nan)
    med = np.median(ref); mad = 1.4826 * np.median(np.abs(ref - med)); return (x - med) / max(mad, 1e-6)

def local_background(x, ctx, win=61, f=None):
    """Median background of x inside context mask `ctx` (pixels outside ctx are filled from the nearest inside pixel so land/water edges do not mix).
    Computed on a block-reduced grid for speed and interpolated back, so the cost is independent of the window size."""
    h, w = x.shape; f = f or max(1, int(round(win / 11.0))); ok = ctx & np.isfinite(x)
    if ok.sum() < 30: return np.full_like(x, np.nan)
    idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); xf = x[tuple(idx)]
    hh, ww = (h // f) * f, (w // f) * f; blk = np.median(xf[:hh, :ww].reshape(hh // f, f, ww // f, f), axis=(1, 3)); size = max(3, int(round(win / f)) | 1)
    bg = ndi.median_filter(blk, size=size, mode="nearest"); return ndi.zoom(bg, (h / bg.shape[0], w / bg.shape[1]), order=1, mode="nearest")[:h, :w]

def feature_stack(scene, extra=None):
    I = S.indices(scene["bands"]); water = S.water_mask(I, scene["scl"]); bad = S.cloud_mask(scene["scl"]) if scene["scl"].any() else np.zeros_like(water)
    bad = bad | ~np.isfinite(I["NDVI"]) | ~np.isfinite(I["MNDWI"]); return {k: I[k] for k in FEATS}, water, bad, I

def detect(scene, method="mahalanobis", alpha=1e-3, min_px=20, open_px=1, seed=0, local_win=61, k_mad=5.0, smooth_px=2.0):
    """Anomaly map. Features are first referenced to a LOCAL median background (window `local_win` px; 0 = scene-wide) so smooth natural gradients are not flagged. Per land-cover class (land / water) fit a robust location/scatter (MinCovDet) or IsolationForest on the 14 features (robust-z scaled).
    Returns dict(score, mask, labels, regions DataFrame, water, bad, Z{feature: z-map}, I)."""
    F, water, bad, I = feature_stack(scene); n = bad.size; shape = bad.shape; Z = {}
    for k, v in F.items():
        z = np.full(shape, np.nan, "float32")
        for ctx in (water, ~water):
            m = ctx & ~bad; vv = v - local_background(np.where(bad, np.nan, v), ctx & ~bad, local_win) if local_win else v; vv = np.where(m, vv, np.nan)
            if smooth_px:  # spatial coherence: contamination forms connected patches, noise does not; masked (normalised) Gaussian smoothing raises SNR
                w_ = ndi.gaussian_filter(m.astype("float32"), smooth_px); vv = np.where(m, ndi.gaussian_filter(np.nan_to_num(vv) * m, smooth_px) / np.maximum(w_, 1e-3), np.nan)
            z[m] = robust_z(vv, m)[m]
        Z[k] = z
    score = np.zeros(shape, "float32"); rng = np.random.default_rng(seed)
    for ctx in (water, ~water):
        m = ctx & ~bad & np.all([np.isfinite(Z[k]) for k in FEATS], axis=0)
        if m.sum() < 200: continue
        X = np.column_stack([Z[k][m] for k in FEATS]); X = np.clip(X, -15, 15)
        if method == "isolation":
            from sklearn.ensemble import IsolationForest
            f = IsolationForest(n_estimators=200, random_state=seed, contamination="auto").fit(X[rng.choice(len(X), min(len(X), 20000), replace=False)]); s = -f.score_samples(X); p = (s - np.median(s)) / (1.4826 * np.median(np.abs(s - np.median(s))) + 1e-9); thr = 0
            score[m] = p.astype("float32")
        else:
            from sklearn.covariance import MinCovDet; from scipy.stats import chi2
            sub = X[rng.choice(len(X), min(len(X), 6000), replace=False)]; mcd = MinCovDet(random_state=seed, support_fraction=0.75).fit(sub); d2 = mcd.mahalanobis(X); score[m] = (np.sqrt(d2 / X.shape[1])).astype("float32")
    valid = score[~bad & (score > 0)]
    thr_rob = float(np.median(valid) + k_mad * 1.4826 * np.median(np.abs(valid - np.median(valid)))) if valid.size > 100 else np.inf  # data-driven (scores are not chi-square distributed in real scenes)
    if method == "isolation": thr = max(4.0, thr_rob)
    else:
        from scipy.stats import chi2; thr = max(float(np.sqrt(chi2.isf(alpha, len(FEATS)) / len(FEATS))), thr_rob)
    mask = (score > thr) & ~bad
    if open_px: mask = ndi.binary_opening(mask, iterations=open_px)
    mask = ndi.binary_closing(mask, iterations=1); lab, nl = ndi.label(mask)
    sizes = ndi.sum(mask, lab, index=np.arange(1, nl + 1)); keep = np.where(sizes >= min_px)[0] + 1; mask = np.isin(lab, keep); lab, nl = ndi.label(mask)
    reg = []
    for i in range(1, nl + 1):
        m = lab == i; rr, cc = np.where(m); reg.append(dict(region=i, n_px=int(m.sum()), row=float(rr.mean()), col=float(cc.mean()), water_frac=float(water[m].mean()), peak_score=float(score[m].max()), mean_score=float(score[m].mean())))
    return dict(score=score, mask=mask, labels=lab, regions=pd.DataFrame(reg), water=water, bad=bad, Z=Z, I=I, threshold=thr, method=method)

def _bg_ring(lab, i, water_ctx, bad, width=6):
    m = lab == i; ring = ndi.binary_dilation(m, iterations=width) & ~ndi.binary_dilation(m, iterations=1) & (lab == 0) & ~bad & (water_ctx == water_ctx[m].mean().round().astype(bool)); return ring

def attribute(det, scene=None, insitu=None, temperature=1.0, min_conf=0.0):
    """Knowledge-based type attribution for every detected region. Returns (table, evidence) where evidence lists (region, class, feature, z, weight, contribution)."""
    reg = det["regions"].copy(); ev = []; rows = []
    if reg.empty: return reg, pd.DataFrame(ev)
    for _, r in reg.iterrows():
        i = int(r.region); m = det["labels"] == i; ctx = "water" if r.water_frac >= 0.5 else "land"; zmean = {k: float(np.nanmean(det["Z"][k][m])) for k in FEATS}; sc = {}
        for cls, rules in RULES[ctx].items():
            tot = 0.0
            for f, w in rules:
                z = float(np.clip(zmean[f], -10, 10)); c = w * z; tot += c; ev.append(dict(region=i, cls=cls, feature=f, z=round(z, 2), weight=w, contribution=round(c, 2)))
            sc[cls] = tot
        if insitu is not None and len(insitu):
            for col, test, cls, w in INSITU:
                if col in insitu and cls in sc:
                    n_hit = int(sum(test(v) for v in insitu[col].dropna().values))
                    if n_hit: sc[cls] += w * min(n_hit, 3); ev.append(dict(region=i, cls=cls, feature=f"in-situ {col}", z=np.nan, weight=w, contribution=w * min(n_hit, 3)))
        base = 2.0  # "no clear type" reference score: a type needs evidence above this
        names = list(sc) + ["Unclassified / mixed"]; s = np.array([sc[k] for k in sc] + [base]); p = np.exp((s - s.max()) / max(temperature, .05)); p /= p.sum(); o = np.argsort(-p)
        rows.append(dict(region=i, context=ctx, n_px=int(r.n_px), area_ha=np.nan if scene is None or not scene.get("px_m") else float(r.n_px * scene["px_m"] ** 2 / 1e4), type=names[o[0]], confidence=float(p[o[0]]), second=names[o[1]], second_p=float(p[o[1]]),
                         **{f"p_{k}": float(v) for k, v in zip(names, p)}, mean_anomaly=float(r.mean_score)))
    t = pd.DataFrame(rows); return t, pd.DataFrame(ev)

def sample_features(det, mask=None):
    """Per-pixel feature table (robust z) for supervised training/prediction."""
    m = (det["mask"] if mask is None else mask); X = np.column_stack([det["Z"][k][m] for k in FEATS]); return pd.DataFrame(np.clip(X, -15, 15), columns=FEATS), np.argwhere(m)

def supervised_cv(df, label="label", k=5, seed=0, n_perm=50):
    """Random-forest classifier on labelled feature rows: stratified k-fold accuracy / macro-F1, confusion matrix, permutation-test p-value (H0: no feature-label association)."""
    from sklearn.ensemble import RandomForestClassifier; from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score; from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    cols = [c for c in df.columns if c != label and pd.api.types.is_numeric_dtype(df[c])]; X = df[cols].fillna(0).values; y = df[label].astype(str).values
    kk = max(2, min(k, int(pd.Series(y).value_counts().min()))); cv = StratifiedKFold(kk, shuffle=True, random_state=seed); rf = RandomForestClassifier(300, random_state=seed, n_jobs=-1, class_weight="balanced")
    pr = cross_val_predict(rf, X, y, cv=cv); labs = sorted(set(y)); acc_f = [accuracy_score(y[te], pr[te]) for _, te in cv.split(X, y)]
    sc, perm, pv = permutation_test_score(rf, X, y, cv=cv, n_permutations=n_perm, random_state=seed, n_jobs=-1)
    return dict(accuracy=float(accuracy_score(y, pr)), acc_fold_mean=float(np.mean(acc_f)), acc_fold_sd=float(np.std(acc_f, ddof=1)), macro_f1=float(f1_score(y, pr, average="macro")), cm=pd.DataFrame(confusion_matrix(y, pr, labels=labs), index=labs, columns=labs), perm_p=float(pv), n=len(y), k=kk, features=cols, model=rf.fit(X, y))

def trend_forecast(t_days, y, horizon_days=30, step=5.0, limit=None):
    """Holt linear-trend forecast of a time series (e.g. region mean anomaly, in-situ concentration) with a ~95 % prediction band from residual sd and an exceedance probability for `limit`.
    Needs >= 4 points; irregular dates are linearly resampled to a regular grid first."""
    from scipy.stats import norm
    t = np.asarray(t_days, float); y = np.asarray(y, float); o = np.argsort(t); t, y = t[o], y[o]
    if len(t) < 4: raise ValueError("At least 4 observations are needed for a trend forecast.")
    g = np.arange(t[0], t[-1] + 1e-9, step); yg = np.interp(g, t, y)
    from statsmodels.tsa.holtwinters import Holt
    m = Holt(yg, initialization_method="estimated").fit(); h = int(np.ceil(horizon_days / step)); f = m.forecast(h); sd = float(np.std(m.resid, ddof=1)) if len(yg) > 3 else float(np.std(yg)); k = np.sqrt(np.arange(1, h + 1)); ft = g[-1] + step * np.arange(1, h + 1)
    out = pd.DataFrame(dict(t_day=ft, forecast=f, lo=f - 1.96 * sd * k, hi=f + 1.96 * sd * k))
    if limit is not None: out["P_exceed"] = 1 - norm.cdf((limit - f) / (sd * k + 1e-9))
    return out, dict(slope_per_day=float((m.params.get("smoothing_trend", 0) or 0)), resid_sd=sd, n_obs=len(t), n_grid=len(g))

def plume_forecast(C0, px_m, u=0.1, v=0.0, D=5.0, k_decay_per_day=0.0, hours=(6, 12, 24, 48, 72), mask_domain=None):
    """2-D advection-diffusion-decay screening model dC/dt + u.dC = D lap C - kC on the image grid (explicit upwind scheme, stability-limited step).
    u (east, +col) and v (north, -row) in m/s; D in m2/s. Parameters are assumptions: they must come from local hydrology/wind data. Not a calibrated transport model."""
    C = np.nan_to_num(C0.astype("float64")); dx = float(px_m); vmax = max(abs(u), abs(v), 1e-9); dt = 0.4 * min(dx / vmax, dx * dx / (4 * max(D, 1e-9))); out = {}; t = 0.0; k = k_decay_per_day / 86400.0
    Cx = C.copy(); targets = sorted(h * 3600.0 for h in hours); ti = 0; nstep = 0
    while ti < len(targets):
        step = min(dt, targets[ti] - t); cp = np.pad(Cx, 1, mode="edge")
        dCx = (cp[1:-1, 1:-1] - cp[1:-1, :-2]) / dx if u >= 0 else (cp[1:-1, 2:] - cp[1:-1, 1:-1]) / dx
        dCy = (cp[1:-1, 1:-1] - cp[2:, 1:-1]) / dx if v >= 0 else (cp[:-2, 1:-1] - cp[1:-1, 1:-1]) / dx  # north = up (-row)
        lap = (cp[:-2, 1:-1] + cp[2:, 1:-1] + cp[1:-1, :-2] + cp[1:-1, 2:] - 4 * Cx) / dx ** 2
        Cx = Cx + step * (-u * dCx - v * dCy + D * lap - k * Cx); Cx = np.clip(Cx, 0, None)
        if mask_domain is not None: Cx = np.where(mask_domain, Cx, Cx * 0.0 + Cx)  # domain mask reserved (no-flux not enforced)
        t += step; nstep += 1
        if abs(t - targets[ti]) < 1e-6: out[int(round(targets[ti] / 3600))] = Cx.copy(); ti += 1
        if nstep > 400000: break
    return out, dict(dt_s=dt, steps=nstep, mass0=float(C.sum()), peclet=float(vmax * dx / max(D, 1e-9)))

def det_metrics(det_mask, truth_type, water=None):
    """Detection precision / recall / F1 / IoU vs a truth type map (>0 = contaminated)."""
    t = truth_type > 0; p = det_mask; tp = (t & p).sum(); fp = (~t & p).sum(); fn = (t & ~p).sum(); pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(precision=float(pr), recall=float(rc), f1=float(2 * pr * rc / max(pr + rc, 1e-9)), iou=float(tp / max(tp + fp + fn, 1)))

def synthetic_benchmark(n_scenes=10, size=200, seed0=0, method="mahalanobis"):
    """Run detection and attribution on labelled SYNTHETIC scenes. Signatures were designed with the same knowledge as the rules, so the numbers measure the PIPELINE
    (and its sensitivity to noise/overlap), not performance on real incidents. Returns (per-scene table, pooled confusion matrix, summary with 95 % CI)."""
    rows = []; pairs = []
    for s in range(n_scenes):
        sc, tr = S.synthetic_scene(size, seed0 + s, n_patches=5); det = detect(sc, method=method, seed=s); m = det_metrics(det["mask"], tr["type_map"], tr["water"]); tab, _ = attribute(det, sc); ok = 0; tot = 0
        for _, r in tab.iterrows():
            tt = tr["type_map"][det["labels"] == r.region]; tt = tt[tt > 0]
            if len(tt) / max(r.n_px, 1) < 0.3: continue
            truth = CLASSES[int(np.bincount(tt).argmax()) - 1]; pairs.append((truth, r["type"])); ok += truth == r["type"]; tot += 1
        rows.append(dict(scene=s, **m, regions=len(tab), regions_matched=tot, type_correct=ok))
    df = pd.DataFrame(rows); labs = CLASSES + ["Unclassified / mixed"]; cm = pd.DataFrame(0, index=CLASSES, columns=labs)
    for a, b in pairs: cm.loc[a, b] += 1
    n = len(pairs); acc = float(np.mean([a == b for a, b in pairs])) if n else np.nan; se = np.sqrt(acc * (1 - acc) / max(n, 1))
    f1 = df.f1.values; summ = dict(det_f1_mean=float(f1.mean()), det_f1_ci95=(float(f1.mean() - 1.96 * f1.std(ddof=1) / np.sqrt(len(f1))), float(f1.mean() + 1.96 * f1.std(ddof=1) / np.sqrt(len(f1)))) if len(f1) > 1 else (np.nan, np.nan), type_acc=acc, type_acc_ci95=(acc - 1.96 * se, acc + 1.96 * se), n_regions=n)
    return df, cm, summ
