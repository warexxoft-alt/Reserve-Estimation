"""Seismic-guided 3-D reservoir property modelling at the Soku location (well coordinates as supplied, metres).
Pipeline: well layers -> time-depth -> variograms -> 3-D ordinary kriging + conditional simulation (+ optional seismic trend)
-> synthetic seismic / SEG-Y -> band-limited sparse-spike impedance inversion -> maps, net pay, volumes, blind-well tests, VTK export.
ASSUMPTIONS (flagged in outputs): horizontal range = anis x vertical range (4 wells cannot constrain it); one field-wide time-depth curve;
vertical wells except Soku-13; MD = TVD for vertical wells; Archie parameters and Bo are user inputs; no structural dip unless supplied."""
from __future__ import annotations
import os, numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from . import config as C, multiwell as M

# ------------------------------------------------------------------ 1. wells -> layers
def _norm_gr(g, lo=None, hi=None):
    lo = np.nanpercentile(g, 5) if lo is None else lo; hi = np.nanpercentile(g, 95) if hi is None else hi
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)

def well_positions(H, d13, pth, dev):
    """x(md), y(md), tvd(md) callables for every well. Soku-13: .pth stations (x,y) and DEV survey (TVD); others vertical at the wellhead."""
    P = {}
    for k, h in H.items(): P[k] = (lambda md, h=h: np.full_like(np.asarray(md, float), h["x_m"]), lambda md, h=h: np.full_like(np.asarray(md, float), h["y_m"]), lambda md: np.asarray(md, float))
    if pth is not None and dev is not None:
        md = pth.md_b_ft.values; xs, ys = pth.x_m.values, pth.y_m.values
        P["SOKU-13"] = (lambda m: np.interp(m, md, xs), lambda m: np.interp(m, md, ys), lambda m: np.interp(m, dev.MD.values, dev.TVD.values))
    return P

def well_layers(W, H, d13, pth, dev, dz_ft=50.0, petro=None, window13=(12795.0, 13480.5)):
    """Block-average logs into dz_ft layers in TVD and derive PHI, VSH, SW, AI. Returns DataFrame."""
    par = dict(C.PETRO, **(petro or {})); pos = well_positions(H, d13, pth, dev); rows = []
    logs = {k: v["df"] for k, v in W.items()}
    if d13 is not None:
        s = d13.loc[window13[0]:window13[1], ["RHOB", "DTC_JN", "GR_JN", "RT"]].copy(); s.columns = ["RHOB", "DT", "GR", "RT"]; logs["SOKU-13"] = s
    for k, df in logs.items():
        if k not in pos: continue
        t = df[["RHOB", "DT", "GR", "RT"]].dropna(); t = t[(t.RHOB > 1.5) & (t.RHOB < 3.2) & (t.DT > 30) & (t.DT < 200) & (t.RT > 0)]
        if t.empty: continue
        md = t.index.values.astype(float); tvd = pos[k][2](md); t = t.assign(tvd=tvd, lrt=np.log10(t.RT.values), gr_n=_norm_gr(t.GR.values))
        t["layer"] = np.floor(t.tvd / dz_ft).astype(int); g = t.groupby("layer")
        a = g[["RHOB", "DT", "gr_n", "lrt", "tvd"]].mean(); a["n"] = g.size(); a = a[a.n >= max(5, int(0.3 * dz_ft / 0.5))]
        a["md"] = g.apply(lambda q: q.index.values.mean()).reindex(a.index).values
        a["x"] = pos[k][0](a.md.values); a["y"] = pos[k][1](a.md.values); a["well"] = k; rows.append(a)
    L = pd.concat(rows, ignore_index=True); L = L.rename(columns={"tvd": "z_ft", "gr_n": "VSH"}); L["RT"] = 10 ** L.lrt
    L["PHI"] = np.clip((par["rho_matrix"] - L.RHOB) / (par["rho_matrix"] - par["rho_fluid"]), 0.0, 0.40)
    L["SW"] = np.clip((par["a"] * par["rw"] / (np.maximum(L.PHI, 0.02) ** par["m"] * L.RT)) ** (1 / par["n"]), 0.0, 1.0)
    L["VP"] = 304800.0 / L.DT; L["AI"] = L.RHOB * L.VP / 1000.0          # (g/cc)(m/s)/1000, i.e. 10^6 kg/m2s units
    return L[["well", "x", "y", "z_ft", "md", "RHOB", "DT", "VSH", "RT", "PHI", "SW", "VP", "AI", "n"]]

# ------------------------------------------------------------------ 2. time-depth
def field_tdr(checkshots: dict):
    """One monotone depth(ft)->TWT(ms) curve from all checkshots (PCHIP through the pooled, binned data). Returns (func, diagnostics).
    Diagnostics give the inter-well spread of TWT at common depths: the error that a single laterally-invariant TDR can hide."""
    pts = pd.concat([c.assign(src=k) for k, c in checkshots.items()], ignore_index=True).sort_values("depth_ft")
    g = pts.groupby((pts.depth_ft // 100).astype(int)).agg(depth_ft=("depth_ft", "mean"), twt_ms=("twt_ms", "mean")); g = g[g.twt_ms.diff().fillna(1) > 0]
    f = PchipInterpolator(g.depth_ft.values, g.twt_ms.values, extrapolate=True); diag = []
    ks = list(checkshots)
    if len(ks) > 1:
        lo = max(c.depth_ft.min() for c in checkshots.values()); hi = min(c.depth_ft.max() for c in checkshots.values())
        if hi > lo:
            zz = np.linspace(lo, hi, 20); T = np.array([np.interp(zz, c.depth_ft, c.twt_ms) for c in checkshots.values()]); diag = dict(depth_range=(lo, hi), max_spread_ms=float(np.ptp(T, 0).max()), mean_spread_ms=float(np.ptp(T, 0).mean()))
    return f, diag
def depth_from_twt(f, t_ms, z_lo=0.0, z_hi=20000.0):
    zz = np.linspace(z_lo, z_hi, 4000); return np.interp(t_ms, f(zz), zz)

# ------------------------------------------------------------------ 3. variograms and kriging
def depth_trend(L, prop, deg=2):
    """Pooled polynomial depth (compaction) trend, coefficients for np.polyval in z_ft/1000. Residuals from it are what is kriged."""
    return np.polyfit(L.z_ft.values / 1000.0, L[prop].values, deg)
def vertical_variogram(L, prop, nlag=14, max_lag_ft=800.0, deg=2):
    """Pooled vertical experimental variogram of the DETRENDED layer values (lags in ft) and an exponential fit (gstools). Returns dict."""
    lags = np.linspace(0, max_lag_ft, nlag + 1)[1:]; num = np.zeros(nlag); den = np.zeros(nlag); coef = depth_trend(L, prop, deg) if deg >= 0 else None
    for w, g in L.groupby("well"):
        z = g.z_ft.values; v = g[prop].values - (np.polyval(coef, z / 1000.0) if coef is not None else 0.0)
        for i in range(len(z)):
            h = np.abs(z - z[i]); sq = (v - v[i]) ** 2
            for b in range(nlag):
                m = (h > (lags[b] - max_lag_ft / nlag / 2)) & (h <= lags[b] + max_lag_ft / nlag / 2) & (h > 0); num[b] += sq[m].sum() / 2; den[b] += m.sum()
    gam = num / np.maximum(den, 1); ok = den > 5
    from scipy.optimize import curve_fit
    g, h = gam[ok], lags[ok]; v0 = max(float(np.nanmax(g)), 1e-9)
    try:
        f = lambda x, nug, var, rng: nug + var * (1 - np.exp(-3 * x / rng)); po, _ = curve_fit(f, h, g, p0=[0.1 * v0, 0.9 * v0, 150.0], bounds=([0, 1e-12, 20.0], [v0, 10 * v0, 1500.0]), maxfev=5000); par = dict(var=float(po[1]), len_ft=float(po[2]), nugget=float(po[0]))
    except Exception: par = dict(var=float(np.var(L[prop])), len_ft=150.0, nugget=0.0)
    par["len_ft"] = float(np.clip(par["len_ft"], 20.0, 2000.0)); par["var"] = max(par["var"], 1e-9)
    return dict(lags=lags, gamma=gam, n_pairs=den, coef=coef, deg=deg, **par)

class OK:
    """Ordinary kriging with a 3-D anisotropic exponential covariance; weights are computed once so that conditional simulations are cheap."""
    def __init__(self, xyz_m, var, nugget, ah_m, av_m):
        self.xyz = np.asarray(xyz_m, float); self.var, self.nug, self.ah, self.av = var, nugget, ah_m, av_m; n = len(self.xyz); C0 = self._cov(self._h(self.xyz, self.xyz)); C0[np.diag_indices(n)] = var + nugget
        A = np.ones((n + 1, n + 1)); A[:n, :n] = C0; A[n, n] = 0.0; self.Ainv = np.linalg.pinv(A)
    def _h(self, a, b):
        dx = (a[:, None, 0] - b[None, :, 0]) / self.ah; dy = (a[:, None, 1] - b[None, :, 1]) / self.ah; dz = (a[:, None, 2] - b[None, :, 2]) / self.av; return np.sqrt(dx * dx + dy * dy + dz * dz)
    def _cov(self, h): return self.var * np.exp(-3.0 * h)          # practical (effective) range convention: 3 x length scale -> range = ah
    def weights(self, pos, chunk=20000):
        """Yield (slice, lambda[n_cells,n]) and kriging variance for chunks of target positions."""
        n = len(self.xyz)
        for s in range(0, len(pos), chunk):
            p = pos[s:s + chunk]; c0 = np.vstack([self._cov(self._h(p, self.xyz)).T, np.ones((1, len(p)))]); sol = self.Ainv @ c0
            lam = sol[:n].T; kv = self.var + self.nug - (lam * c0[:n].T).sum(1) - sol[n]; yield slice(s, s + chunk), lam.astype(np.float32), kv
    def estimate(self, vals, pos):
        est = np.empty(len(pos)); kv = np.empty(len(pos))
        for sl, lam, k in self.weights(pos): est[sl] = lam @ np.asarray(vals, np.float32); kv[sl] = k
        return est, np.maximum(kv, 0)

def make_grid(L, H, dx=200.0, dy=200.0, dz_ft=50.0, pad_m=800.0, zlim_ft=None):
    xs = np.r_[L.x.values, [h["x_m"] for h in H.values()]]; ys = np.r_[L.y.values, [h["y_m"] for h in H.values()]]
    x0, x1, y0, y1 = xs.min() - pad_m, xs.max() + pad_m, ys.min() - pad_m, ys.max() + pad_m; z0, z1 = zlim_ft or (np.floor(L.z_ft.min() / dz_ft) * dz_ft, np.ceil(L.z_ft.max() / dz_ft) * dz_ft)
    return dict(x=np.arange(x0 + dx / 2, x1, dx), y=np.arange(y0 + dy / 2, y1, dy), z_ft=np.arange(z0 + dz_ft / 2, z1, dz_ft), dx=dx, dy=dy, dz_ft=dz_ft)
def grid_positions(G, dip_ft_per_km=0.0, dip_az_deg=0.0):
    X, Y, Z = np.meshgrid(G["x"], G["y"], G["z_ft"], indexing="ij"); return np.column_stack([X.ravel(), Y.ravel(), Z.ravel() * C.FT]), X.shape
def flatten_z(x, y, z_ft, x_ref, y_ref, dip_ft_per_km=0.0, dip_az_deg=0.0):
    """Structural flattening: subtract a planar dip (ft per km along azimuth, measured from north) so that kriging follows stratigraphy."""
    if dip_ft_per_km == 0: return z_ft
    az = np.deg2rad(dip_az_deg); s = ((x - x_ref) * np.sin(az) + (y - y_ref) * np.cos(az)) / 1000.0; return z_ft - dip_ft_per_km * s

PROP_BOUNDS = dict(PHI=(0.0, 0.40), VSH=(0.0, 1.0), SW=(0.0, 1.0), AI=(0.0, None), RHOB=(1.5, 3.2))
def model_property(L, G, prop, anis=40.0, dip=(0.0, 0.0), nsim=0, seed=0, vario=None, trend_cube=None, trend_at_wells=None, use_vario_len=True):
    """Kriged mean (+ optional nsim conditional realisations) of one property on grid G. trend_cube/trend_at_wells enable regression-kriging with a seismic trend."""
    import gstools as gs
    vg = vario or vertical_variogram(L, prop); av = vg["len_ft"] * C.FT; ah = anis * av
    x_ref, y_ref = L.x.mean(), L.y.mean(); zf = flatten_z(L.x.values, L.y.values, L.z_ft.values, x_ref, y_ref, *dip)
    cond = np.column_stack([L.x.values, L.y.values, zf * C.FT]); pos, shape = grid_positions(G); pos = pos.copy(); pos[:, 2] = flatten_z(pos[:, 0], pos[:, 1], pos[:, 2] / C.FT, x_ref, y_ref, *dip) * C.FT
    v = L[prop].values.astype(float); cf = vg.get("coef"); dtw = np.polyval(cf, zf / 1000.0) if cf is not None else np.zeros(len(v)); dtg = np.polyval(cf, pos[:, 2] / C.FT / 1000.0) if cf is not None else np.zeros(len(pos))
    trend = dtg.copy(); tw = dtw.copy()
    if trend_cube is not None: trend = np.asarray(trend_cube).ravel() * 1.0; tw = np.asarray(trend_at_wells) * 1.0        # seismic-derived trend replaces the depth trend
    ok = OK(cond, vg["var"], vg["nugget"], ah, av); resid = v - tw; est, kv = ok.estimate(resid - resid.mean(), pos); est = est + resid.mean() + trend
    lo, hi = PROP_BOUNDS.get(prop, (None, None)); clip = lambda a: np.clip(a, lo, hi) if lo is not None else a
    out = dict(mean=clip(est).reshape(shape), krig_sd=np.sqrt(kv).reshape(shape), vario=vg, ah_m=ah, av_m=av)
    if nsim:
        model = gs.Exponential(dim=3, var=vg["var"], len_scale=[ah / 3, ah / 3, av / 3], nugget=0.0); sims = np.empty((nsim,) + shape, np.float32); rng = np.random.default_rng(seed)
        lam_all = []; 
        for sl, lam, _ in ok.weights(pos): lam_all.append(lam)
        lam_all = np.vstack(lam_all) if len(lam_all) > 1 else lam_all[0]; ex = est.copy()
        for r in range(nsim):
            srf = gs.SRF(model, seed=int(rng.integers(1, 2 ** 31 - 1))); s_g = srf((pos[:, 0], pos[:, 1], pos[:, 2]), mesh_type="unstructured"); s_w = srf((cond[:, 0], cond[:, 1], cond[:, 2]), mesh_type="unstructured")
            f = ex + (s_g - lam_all @ (s_w - s_w.mean()) - s_w.mean()); sims[r] = clip(f).reshape(shape)
        out["sims"] = sims
    return out

# ------------------------------------------------------------------ 4. seismic forward / inverse
def ricker(f, dt, n=None):
    n = n or int(2 * 1.5 / f / dt) | 1; t = (np.arange(n) - n // 2) * dt; a = (np.pi * f * t) ** 2; return (1 - 2 * a) * np.exp(-a)
def ai_to_time(ai_cube, G, tdr, dt_ms=2.0, t_range=None):
    """Resample an AI cube (x,y,z_ft) onto uniform TWT using the time-depth curve. Returns (cube[x,y,t], t_ms)."""
    z = G["z_ft"]; t = tdr(z); t_lo, t_hi = t_range or (t.min(), t.max()); tt = np.arange(np.ceil(t_lo / dt_ms) * dt_ms, t_hi, dt_ms); out = np.empty(ai_cube.shape[:2] + (len(tt),), np.float32)
    for i in range(ai_cube.shape[0]):
        for j in range(ai_cube.shape[1]): out[i, j] = np.interp(tt, t, ai_cube[i, j])
    return out, tt
def forward_synthetic(ai_t, dt_ms, f=30.0, noise=0.05, seed=0):
    """Convolutional model: reflectivity from AI(t), Ricker wavelet, additive Gaussian noise (fraction of rms). SYNTHETIC, not field data."""
    rc = np.zeros_like(ai_t); rc[..., 1:] = np.diff(ai_t, axis=-1) / (ai_t[..., 1:] + ai_t[..., :-1]); w = ricker(f, dt_ms / 1000.0)
    s = fftconvolve(rc, w[None, None, :], mode="same", axes=-1); rng = np.random.default_rng(seed); s = s + noise * s.std() * rng.standard_normal(s.shape); return s.astype(np.float32), w
def sparse_spike_fista(s, w, lam=0.05, iters=150):
    """Vectorised FISTA for min 0.5||w*r - s||^2 + lam||r||_1 on all traces at once (last axis = time)."""
    from scipy.signal import fftconvolve as fc
    wr = w[::-1]; L = (np.abs(np.fft.rfft(w, 2 * s.shape[-1])).max()) ** 2; r = np.zeros_like(s); y = r.copy(); t = 1.0; lam_ = lam * np.abs(s).max()
    for _ in range(iters):
        grad = fc(fc(y, w[None, None, :], mode="same", axes=-1) - s, wr[None, None, :], mode="same", axes=-1); z = y - grad / L
        rn = np.sign(z) * np.maximum(np.abs(z) - lam_ / L, 0); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; y = rn + (t - 1) / tn * (rn - r); r, t = rn, tn
    return r
def invert_ai(seis_t, dt_ms, w, ai_lowfreq_t, fc_hz=10.0, lam=0.05, iters=150, scale=None):
    """Band-limited impedance: log AI = LP(log AI_lowfreq model, fc) + HP(2 cumsum r, fc), r from sparse-spike deconvolution of the (scaled) seismic."""
    s = seis_t if scale is None else seis_t * scale; r = sparse_spike_fista(s, w, lam, iters); lai = 2 * np.cumsum(r, axis=-1); sig = 1.0 / (2 * np.pi * fc_hz * dt_ms / 1000.0)
    lp = gaussian_filter1d(np.log(ai_lowfreq_t), sig, axis=-1, mode="nearest"); hp = lai - gaussian_filter1d(lai, sig, axis=-1, mode="nearest"); return np.exp(lp + hp).astype(np.float32), r
def sparse_spike_cvxpy(s, w, lam):
    """Reference single-trace solution with CVXPY (used to verify the FISTA implementation)."""
    import cvxpy as cp, scipy.linalg as sl
    n = len(s); col = np.zeros(n); h = len(w) // 2; col[:h + 1] = w[h:][:n]; row = np.zeros(n); row[:h + 1] = w[h::-1][:n]; Wm = sl.toeplitz(col, row); r = cp.Variable(n); cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Wm @ r - s) + lam * cp.norm1(r))).solve(solver=cp.CLARABEL); return r.value
def to_depth(cube_t, t_ms, G, tdr):
    t_of_z = tdr(G["z_ft"]); out = np.empty(cube_t.shape[:2] + (len(G["z_ft"]),), np.float32)
    for i in range(cube_t.shape[0]):
        for j in range(cube_t.shape[1]): out[i, j] = np.interp(t_of_z, t_ms, cube_t[i, j])
    return out
def write_geo_segy(path, vol, xs, ys, t0_ms, dt_ms, scalar=-100):
    """Write a geo-referenced SEG-Y (CDP_X/CDP_Y in header, scalar -100) trace by trace."""
    import segyio; H = segyio.TraceField; ni, nj, ns = vol.shape; spec = segyio.spec(); spec.format = 5; spec.samples = (t0_ms + np.arange(ns) * dt_ms).astype("f4"); spec.ilines = np.arange(1, ni + 1); spec.xlines = np.arange(1, nj + 1); spec.sorting = 2
    with segyio.create(path, spec) as f:
        f.bin[segyio.BinField.Interval] = int(dt_ms * 1000); k = 0
        for i in range(ni):
            for j in range(nj):
                h = f.header[k]; h[H.INLINE_3D] = i + 1; h[H.CROSSLINE_3D] = j + 1; h[H.SourceGroupScalar] = scalar; h[H.CDP_X] = int(xs[i] * -scalar); h[H.CDP_Y] = int(ys[j] * -scalar); h[H.DelayRecordingTime] = int(t0_ms); h[H.TRACE_SAMPLE_INTERVAL] = int(dt_ms * 1000); h[H.TRACE_SAMPLE_COUNT] = ns; f.trace[k] = vol[i, j]; k += 1
    return path
def corr_shift(a, b, max_shift=20):
    best = (-2, 0)
    for s in range(-max_shift, max_shift + 1):
        x, y = (a[s:], b[:len(b) - s]) if s >= 0 else (a[:s], b[-s:]); c = np.corrcoef(x, y)[0, 1]
        if c > best[0]: best = (c, s)
    return best

# ------------------------------------------------------------------ 5. net pay, maps, volumes
def pay_flags(PHI, VSH, SW, cut=None):
    c = dict(C.CUTOFFS, **(cut or {})); return (VSH < c["vsh"]) & (PHI > c["phi"]) & (SW < c["sw"])
def maps_from_cubes(PHI, VSH, SW, G, cut=None):
    """Net-pay thickness (ft), net-to-gross, mean PHI in pay, hydrocarbon pore thickness HPT (ft) = sum(PHI(1-Sw) pay dz)."""
    pay = pay_flags(PHI, VSH, SW, cut); dz = G["dz_ft"]; net = pay.sum(-1) * dz; gross = PHI.shape[-1] * dz; hpt = (PHI * (1 - SW) * pay).sum(-1) * dz
    return dict(net_ft=net, ntg=net / gross, phi_pay=np.where(net > 0, (PHI * pay).sum(-1) * dz / np.maximum(net, 1e-9), np.nan), hpt_ft=hpt)
def stoiip_mmbbl(hpt_ft, G, bo=1.2):
    """STOIIP = 7758 * A(acre) * HPT(ft) / Bo  [stb]; returned in MMstb over the model area (illustrative, assumed Bo)."""
    area_acre = G["dx"] * G["dy"] / 4046.8564; return float(7758.0 * area_acre * hpt_ft.sum() / bo / 1e6)

# ------------------------------------------------------------------ 6. blind-well test (real data only)
def blind_well_test(L, G_args, props=("PHI", "RHOB", "AI"), anis=40.0):
    """Leave-one-well-out kriging of layer values at the held-out well's own layer positions. Baseline = mean of the other wells."""
    rows = []
    for wl in L.well.unique():
        tr = L[L.well != wl]; te = L[L.well == wl]
        if len(tr) < 20: continue
        for p in props:
            vg = vertical_variogram(tr, p); av = vg["len_ft"] * C.FT; ok = OK(np.column_stack([tr.x, tr.y, tr.z_ft * C.FT]), vg["var"], vg["nugget"], anis * av, av)
            cf = vg["coef"]; trd_tr = np.polyval(cf, tr.z_ft.values / 1000.0); trd_te = np.polyval(cf, te.z_ft.values / 1000.0); r_tr = tr[p].values - trd_tr
            est, _ = ok.estimate(r_tr - r_tr.mean(), np.column_stack([te.x, te.y, te.z_ft * C.FT])); est = est + r_tr.mean() + trd_te; y = te[p].values
            rm = lambda e: float(np.sqrt(np.mean(e ** 2))); rows.append(dict(held_out=wl, prop=p, n=len(te), RMSE_krig=rm(est - y), RMSE_trend=rm(trd_te - y), RMSE_mean=rm(tr[p].mean() - y), RMSE_sd_within=float(y.std()), bias_krig=float((est - y).mean()), vert_range_ft=vg["len_ft"],
                                                                      skill_vs_trend=1 - rm(est - y) / rm(trd_te - y), skill_vs_mean=1 - rm(est - y) / rm(tr[p].mean() - y), z_overlap=bool((te.z_ft.min() < tr.z_ft.max()) & (te.z_ft.max() > tr.z_ft.min()))))
    return pd.DataFrame(rows)
