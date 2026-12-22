"""Models, spatially blocked cross-validation, hybrid stack, conformal intervals, 1D U-Net / FNO."""
import numpy as np, pandas as pd, warnings, time
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from .stats import metrics
warnings.filterwarnings("ignore")

def model_zoo(seed=0, fast=False):
    n = 120 if fast else 300
    return {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "RandomForest": RandomForestRegressor(n_estimators=n, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=n, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "GradBoost": GradientBoostingRegressor(n_estimators=n, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed),
        "HistGB": HistGradientBoostingRegressor(max_iter=n, learning_rate=0.06, random_state=seed),
        "SVR": make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.02)),
        "MLP(32,32)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-3, max_iter=800, early_stopping=True, random_state=seed)),
        "GP(RBF)": make_pipeline(StandardScaler(), GaussianProcessRegressor(C(1.0) * RBF(1.0) + WhiteKernel(0.1), normalize_y=True, n_restarts_optimizer=0, random_state=seed)),
    }

def blocked_folds(depth, k=5, buffer=10.0, n_blocks=None, shuffle_seed=None):
    """Contiguous depth blocks assigned round-robin to k folds; a buffer (depth units) around each test block is excluded from training."""
    depth = np.asarray(depth, float); n_blocks = n_blocks or k * 3
    edges = np.linspace(depth.min(), depth.max() + 1e-9, n_blocks + 1); blk = np.clip(np.digitize(depth, edges) - 1, 0, n_blocks - 1)
    fold_of_blk = np.arange(n_blocks) % k
    if shuffle_seed is not None: fold_of_blk = np.random.default_rng(shuffle_seed).permutation(fold_of_blk)
    out = []
    for f in range(k):
        te = np.isin(blk, np.where(fold_of_blk == f)[0]); near = np.zeros(len(depth), bool)
        for b in np.where(fold_of_blk == f)[0]:
            near |= (depth >= edges[b] - buffer) & (depth <= edges[b + 1] + buffer)
        out.append((np.where(~near)[0], np.where(te)[0]))
    return out

def random_folds(n, k=5, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(n); parts = np.array_split(idx, k)
    return [(np.concatenate([parts[j] for j in range(k) if j != f]), parts[f]) for f in range(k)]

def stack_weights(P, y):
    """Non-negative, sum-to-one stacking weights (Breiman 1996) minimising MSE; scaled so SLSQP converges."""
    m = P.shape[1]; s = np.var(y) + 1e-12
    r = minimize(lambda w: np.mean((y - P @ w) ** 2) / s, np.ones(m) / m, bounds=[(0, 1)] * m,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP", options={"ftol": 1e-12, "maxiter": 300})
    return np.clip(r.x, 0, 1) / np.clip(r.x, 0, 1).sum()

def physics_prior_residual(prior_fn, base_model):
    """Hybrid: y = prior(x) + f(x) where f is a learned residual (Kennedy & O'Hagan style discrepancy)."""
    class H:
        def fit(self, X, y, prior=None): self.m = clone(base_model).fit(X, y - prior); return self
        def predict(self, X, prior=None): return prior + self.m.predict(X)
    return H()

def run_cv(X, y, depth, models, folds, prior=None, hybrid_members=("Ridge", "ExtraTrees", "GradBoost", "HistGB"), inner_k=4,
           buffer=10.0, physics_residual_model="GradBoost", verbose=None):
    """Out-of-fold predictions for every model plus the stacked Hybrid and a physics-residual hybrid.
    prior: optional empirical-baseline prediction (same length as y) used as the physics term."""
    X = np.asarray(X, float); y = np.asarray(y, float); names = list(models); n = len(y)
    oof = {m: np.full(n, np.nan) for m in names + ["Hybrid-Stack"] + (["Hybrid-Physics"] if prior is not None else [])}
    fold_id = np.full(n, -1); weights = []; times = {m: 0.0 for m in names}
    for fi, (tr, te) in enumerate(folds):
        fold_id[te] = fi
        for m in names:
            t0 = time.time(); mod = clone(models[m]).fit(X[tr], y[tr]); oof[m][te] = mod.predict(X[te]); times[m] += time.time() - t0
        # stack weights from inner blocked CV on the training part only (no test leakage)
        mem = [m for m in hybrid_members if m in models]; inner = blocked_folds(depth[tr], inner_k, buffer, n_blocks=inner_k * 3)
        P = np.full((len(tr), len(mem)), np.nan)
        for itr, ite in inner:
            if len(itr) < 25 or len(ite) == 0: continue
            for j, m in enumerate(mem): P[ite, j] = clone(models[m]).fit(X[tr][itr], y[tr][itr]).predict(X[tr][ite])
        ok = np.isfinite(P).all(1); w = stack_weights(P[ok], y[tr][ok]); weights.append(dict(zip(mem, w)))
        oof["Hybrid-Stack"][te] = np.column_stack([oof[m][te] for m in mem]) @ w
        if prior is not None:
            h = physics_prior_residual(None, models[physics_residual_model]).fit(X[tr], y[tr], prior=prior[tr])
            oof["Hybrid-Physics"][te] = h.predict(X[te], prior=prior[te])
    return oof, fold_id, pd.DataFrame(weights), times

def fold_table(y, oof, fold_id):
    rows = []
    for m, p in oof.items():
        for f in np.unique(fold_id[fold_id >= 0]):
            mk = fold_id == f
            if np.isfinite(p[mk]).all(): rows.append(dict(model=m, fold=int(f), **metrics(y[mk], p[mk])))
    return pd.DataFrame(rows)

# ---------------- conformal ----------------
def conformal_blocked(y, pred, depth, alpha=0.1, n_blocks=10, cal_frac=0.4, seed=0):
    """Split-conformal on out-of-fold predictions, calibration set = whole depth blocks (not random points).
    Returns lo, hi arrays (NaN on calibration blocks), q, and boolean mask of evaluated points."""
    rng = np.random.default_rng(seed); depth = np.asarray(depth); edges = np.linspace(depth.min(), depth.max() + 1e-9, n_blocks + 1)
    blk = np.clip(np.digitize(depth, edges) - 1, 0, n_blocks - 1); cal_b = rng.choice(n_blocks, max(int(cal_frac * n_blocks), 1), replace=False)
    cal = np.isin(blk, cal_b); r = np.abs(y[cal] - pred[cal]); n = cal.sum(); k = int(np.ceil((n + 1) * (1 - alpha)))
    q = np.sort(r)[min(k, n) - 1] if k <= n else np.inf
    lo, hi = pred - q, pred + q; ev = ~cal
    return lo, hi, q, ev

def conformal_scale_adaptive(y, pred, depth, X, alpha=0.1, n_blocks=10, cal_frac=0.4, seed=0):
    """Locally-adaptive conformal: widths scale with a random-forest model of |residual| (normalised score)."""
    rng = np.random.default_rng(seed); depth = np.asarray(depth); edges = np.linspace(depth.min(), depth.max() + 1e-9, n_blocks + 1)
    blk = np.clip(np.digitize(depth, edges) - 1, 0, n_blocks - 1); cal_b = rng.choice(n_blocks, max(int(cal_frac * n_blocks), 1), replace=False)
    cal = np.isin(blk, cal_b); ev = ~cal
    sigm = RandomForestRegressor(200, min_samples_leaf=10, oob_score=True, bootstrap=True, n_jobs=-1, random_state=seed).fit(X[ev], np.abs(y[ev] - pred[ev]))
    s = np.empty(len(y)); s[ev] = sigm.oob_prediction_; s[cal] = sigm.predict(X[cal]); s = np.clip(s, 1e-6, None)   # out-of-bag for fitted points: no in-sample optimism
    sc = np.abs(y[cal] - pred[cal]) / s[cal]; n = cal.sum(); k = int(np.ceil((n + 1) * (1 - alpha)))
    q = np.sort(sc)[min(k, n) - 1]
    return pred - q * s, pred + q * s, q, ev

def interval_report(y, lo, hi, ev, alpha):
    from .stats import coverage_test
    ins = (y[ev] >= lo[ev]) & (y[ev] <= hi[ev]); cov, p = coverage_test(ins, alpha)
    return dict(PICP=cov, nominal=1 - alpha, mean_width=float(np.mean(hi[ev] - lo[ev])), p_binom=p, n_eval=int(ev.sum()))

# ---------------- deep nets (optional torch) ----------------
def torch_ok():
    try: import torch; return True
    except Exception: return False

def make_windows(X, y, L=64, stride=16):
    xs, ys, ix = [], [], []
    for s in range(0, len(y) - L + 1, stride): xs.append(X[s:s + L]); ys.append(y[s:s + L]); ix.append(np.arange(s, s + L))
    return np.array(xs), np.array(ys), ix

def _nets():
    import torch, torch.nn as nn, torch.nn.functional as F
    class UNet1D(nn.Module):
        def __init__(s, cin, base=16):
            super().__init__(); c = lambda a, b: nn.Sequential(nn.Conv1d(a, b, 5, padding=2), nn.BatchNorm1d(b), nn.GELU())
            s.e1, s.e2, s.e3 = c(cin, base), c(base, base * 2), c(base * 2, base * 4)
            s.d2, s.d1 = c(base * 4 + base * 2, base * 2), c(base * 2 + base, base); s.out = nn.Conv1d(base, 1, 1)
        def forward(s, x):
            e1 = s.e1(x); e2 = s.e2(F.max_pool1d(e1, 2)); e3 = s.e3(F.max_pool1d(e2, 2))
            d2 = s.d2(torch.cat([F.interpolate(e3, size=e2.shape[-1]), e2], 1)); d1 = s.d1(torch.cat([F.interpolate(d2, size=e1.shape[-1]), e1], 1))
            return s.out(d1)
    class SpecConv1d(nn.Module):
        def __init__(s, c, modes):
            super().__init__(); s.m = modes; s.w = nn.Parameter(torch.randn(c, c, modes, dtype=torch.cfloat) / c)
        def forward(s, x):
            xf = torch.fft.rfft(x); o = torch.zeros_like(xf); m = min(s.m, xf.shape[-1])
            o[..., :m] = torch.einsum("bix,iox->box", xf[..., :m], s.w[..., :m]); return torch.fft.irfft(o, n=x.shape[-1])
    class FNO1D(nn.Module):
        def __init__(s, cin, width=24, modes=12, layers=3):
            super().__init__(); s.lift = nn.Conv1d(cin + 1, width, 1); s.sp = nn.ModuleList([SpecConv1d(width, modes) for _ in range(layers)])
            s.pw = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)]); s.proj = nn.Sequential(nn.Conv1d(width, 48, 1), nn.GELU(), nn.Conv1d(48, 1, 1))
        def forward(s, x):
            g = torch.linspace(0, 1, x.shape[-1], device=x.device).expand(x.shape[0], 1, -1); h = s.lift(torch.cat([x, g], 1))
            for sp, pw in zip(s.sp, s.pw): h = F.gelu(sp(h) + pw(h))
            return s.proj(h)
    return UNet1D, FNO1D

def fit_predict_net(kind, Xtr, ytr, Xte, L=64, epochs=60, seed=0, lr=3e-3):
    """Train a 1D U-Net or FNO on windows of the training samples and predict the test samples (window-averaged).
    Xtr/Xte must already be standardised; y standardised internally."""
    import torch
    torch.manual_seed(seed); torch.set_num_threads(max(1, torch.get_num_threads())); UNet1D, FNO1D = _nets()
    ym, ys = ytr.mean(), ytr.std() + 1e-9
    xw, yw, _ = make_windows(Xtr, (ytr - ym) / ys, L, 8)
    if len(xw) < 4: return np.full(len(Xte), np.nan)
    net = (UNet1D if kind == "UNet" else FNO1D)(Xtr.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    xt = torch.tensor(xw.transpose(0, 2, 1), dtype=torch.float32); yt = torch.tensor(yw[:, None, :], dtype=torch.float32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(xt) / 32)))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 32):
            b = perm[i:i + 32]
            if len(b) < 2: continue
            opt.zero_grad(); loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b]); loss.backward(); opt.step(); sched.step()
    net.eval(); pred = np.zeros(len(Xte)); cnt = np.zeros(len(Xte))
    xe, _, ix = make_windows(Xte, np.zeros(len(Xte)), L, L // 4) if len(Xte) >= L else (None, None, [])
    if xe is None or len(xe) == 0:  # short segment: pad
        pad = np.pad(Xte, ((0, L - len(Xte)), (0, 0)), mode="edge"); xe = pad[None]; ix = [np.arange(len(Xte))]
        with torch.no_grad(): o = net(torch.tensor(xe.transpose(0, 2, 1), dtype=torch.float32)).numpy()[0, 0][:len(Xte)]
        return o * ys + ym
    with torch.no_grad(): out = net(torch.tensor(xe.transpose(0, 2, 1), dtype=torch.float32)).numpy()[:, 0, :]
    for o, i in zip(out, ix): pred[i] += o; cnt[i] += 1
    tail = cnt == 0
    if tail.any():  # last partial window
        pad = Xte[-L:]; 
        with torch.no_grad(): o = net(torch.tensor(pad.T[None], dtype=torch.float32)).numpy()[0, 0]
        pred[-L:][tail[-L:]] = o[tail[-L:]]; cnt[-L:][tail[-L:]] = 1
    return pred / np.maximum(cnt, 1) * ys + ym

# ---------------- enhancement: context features + nested blocked tuning ----------------
def context_features(df, windows=(7, 31)):
    """Add rolling-mean and local-gradient features along depth (inputs only; no target information)."""
    out = {c: df[c] for c in df.columns}
    for c in df.columns:
        for w in windows:
            out[f"{c}_m{w}"] = df[c].rolling(w, center=True, min_periods=1).mean()
        out[f"{c}_d"] = np.gradient(df[c].rolling(5, center=True, min_periods=1).mean().values)
    return pd.DataFrame(out, index=df.index)

def nested_tuned_oof(X, y, depth, estimator, param_dist, outer_folds, n_iter=12, inner_k=4, buffer=10.0, seed=0):
    """Out-of-fold predictions where hyperparameters are tuned *inside* each outer training set with blocked inner CV."""
    from sklearn.model_selection import RandomizedSearchCV
    oof = np.full(len(y), np.nan); best = []
    for tr, te in outer_folds:
        inner = blocked_folds(depth[tr], inner_k, buffer, n_blocks=inner_k * 3)
        s = RandomizedSearchCV(clone(estimator), param_dist, n_iter=n_iter, cv=inner, scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=-1, refit=True)
        s.fit(X[tr], y[tr]); oof[te] = s.predict(X[te]); best.append(s.best_params_)
    return oof, best
