"""Publication figures built from the WELL LOGS (no seismic needed): GP-kernel blind test of PHIT, Markov chains / variograms with depth
discretisation, multi-well correlation, petrophysical evaluation, facies priors (KDE) and the rock-physics 'bridge'.
Every function returns dict(fig=Figure, table=DataFrame|dict, text=str).  Style: white, no grid, >=14 pt, 1.5 pt lines.
ASSUMPTIONS (all stated in `text`): PHIT is DENSITY-DERIVED, (2.65 - RHOB)/1.65 (no core calibration); Archie a=1, m=2, n=2, Rw=0.08;
shale porosity 0.25; Timur-type permeability with Buckles Swirr is an UNCALIBRATED proxy; facies = Vsh classes, not core facies."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
from . import style, multiwell as M

PAR = dict(rho_ma=2.65, rho_fl=1.0, rw=0.08, a=1.0, m=2.0, n=2.0, phi_sh=0.25, cut=dict(vsh=0.40, phie=0.10, swe=0.60), sand=0.25, silt=0.50)
FAC = ["Sand", "Silt", "Clay"]; FCOL = ["#E3A21A", "#5B9E5B", "#6E6E6E"]; KCOL = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
W13 = (12795.0, 13480.5)

def _fig(*a, **k): style.apply_mpl(); return plt.subplots(*a, **k)

# ------------------------------------------------------------------ petrophysical frames
def petro_frame(df, par=None):
    p = dict(PAR, **(par or {})); d = df.copy(); gr = d.GR.values; a, b = np.nanpercentile(gr, [5, 95])
    d["VSH"] = np.clip((gr - a) / (b - a), 0, 1); d["PHIT"] = np.clip((p["rho_ma"] - d.RHOB) / (p["rho_ma"] - p["rho_fl"]), 0, 0.40)
    d["PHIE"] = np.clip(d.PHIT - p["phi_sh"] * d.VSH, 0, 0.40)
    d["SWT"] = np.clip((p["a"] * p["rw"] / (np.maximum(d.PHIT, 0.02) ** p["m"] * d.RT)) ** (1 / p["n"]), 0, 1)
    d["SWE"] = np.where(d.PHIE > 0.02, np.clip(1 - d.PHIT * (1 - d.SWT) / np.maximum(d.PHIE, 0.02), 0, 1), 1.0)
    swirr = np.clip(0.035 / np.maximum(d.PHIE, 0.01), 0.05, 1.0); d["K"] = np.clip(0.136 * (100 * d.PHIE) ** 4.4 / (100 * swirr) ** 2, 1e-3, 1e5)
    d["FAC"] = np.where(d.VSH < p["sand"], 0, np.where(d.VSH < p["silt"], 1, 2)); d["VP"] = 304800.0 / d.DT; d["AI"] = d.RHOB * d.VP / 1000.0
    return d
def frames(pr, par=None, w13=W13):
    """{well: petrophysical DataFrame indexed by MD (ft)} from a pipeline.load_project() dict."""
    out = {}
    for k, v in pr["W"].items():
        t = v["df"][["RHOB", "DT", "GR", "RT"]].dropna(); t = t[(t.RHOB > 1.5) & (t.RHOB < 3.2) & (t.DT > 30) & (t.DT < 200) & (t.RT > 0)]
        if len(t): out[k] = petro_frame(t, par)
    if pr.get("d13") is not None:
        s = pr["d13"].loc[w13[0]:w13[1], ["RHOB", "DTC_JN", "GR_JN", "RT"]].dropna(); s.columns = ["RHOB", "DT", "GR", "RT"]; s = s[(s.RT > 0) & (s.RHOB > 1.5)]
        if len(s): out["SOKU-13"] = petro_frame(s, par)
    return dict(sorted(out.items()))
def pay_flag(d, cut=None):
    c = dict(PAR["cut"], **(cut or {})); return ((d.VSH < c["vsh"]) & (d.PHIE > c["phie"]) & (d.SWE < c["swe"])).values
def pay_top(d, cut=None, min_ft=10.0):
    """MD of the first interval where the pay flag holds continuously for >= min_ft (None if never)."""
    f = pay_flag(d, cut); z = d.index.values.astype(float); i = 0
    while i < len(f):
        if f[i]:
            j = i
            while j + 1 < len(f) and f[j + 1]: j += 1
            if z[j] - z[i] >= min_ft: return float(z[i])
            i = j + 1
        else: i += 1
    return None

# ------------------------------------------------------------------ 1. GP kernels, leave-one-well-out PHIT
def gp_kernels(nf):
    from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel, ConstantKernel as Ck, DotProduct
    w = lambda: WhiteKernel(1e-2, (1e-6, 1.0)); ls = lambda: np.ones(nf)
    return {"RBF": Ck(1.0) * RBF(ls(), (1e-2, 1e2)) + w(), "Matern 1/2": Ck(1.0) * Matern(ls(), (1e-2, 1e2), nu=0.5) + w(),
            "Matern 3/2": Ck(1.0) * Matern(ls(), (1e-2, 1e2), nu=1.5) + w(), "Matern 5/2": Ck(1.0) * Matern(ls(), (1e-2, 1e2), nu=2.5) + w(),
            "Rational quadratic": Ck(1.0) * RationalQuadratic(1.0, 1.0) + w(), "RBF + linear": Ck(1.0) * RBF(ls(), (1e-2, 1e2)) + Ck(0.1) * DotProduct(1.0) + w()}
def gp_job(T, kernels=None, feats=("DT", "GRn"), n_train=450, n_test=260, seed=0):
    """T: DataFrame(well, depth, DT, GRn, [DEPTH_n], PHIT). Leave-one-well-out; returns long DataFrame well,depth,kernel,y,mu,sd + fit times. Runs in a worker."""
    import time, warnings
    from sklearn.gaussian_process import GaussianProcessRegressor as GPR
    warnings.filterwarnings("ignore"); T = pd.DataFrame(T).dropna(); feats = list(feats); K = gp_kernels(len(feats)); K = {k: K[k] for k in (kernels or K)}; rng = np.random.default_rng(seed); rows = []
    for w in sorted(T.well.unique()):
        tr, te = T[T.well != w], T[T.well == w]
        if len(te) < 20 or len(tr) < 50: continue
        tr = tr.iloc[np.sort(rng.choice(len(tr), min(n_train, len(tr)), replace=False))]; te = te.iloc[np.linspace(0, len(te) - 1, min(n_test, len(te))).astype(int)]
        mu_x, sd_x = tr[feats].mean(), tr[feats].std().replace(0, 1); Xtr = ((tr[feats] - mu_x) / sd_x).values; Xte = ((te[feats] - mu_x) / sd_x).values
        for kn, ker in K.items():
            t0 = time.time(); g = GPR(ker, normalize_y=True, n_restarts_optimizer=0, random_state=seed).fit(Xtr, tr.PHIT.values); mu, sd = g.predict(Xte, return_std=True)
            rows.append(pd.DataFrame(dict(well=w, depth=te.depth.values, kernel=kn, y=te.PHIT.values, mu=mu, sd=sd, fit_s=time.time() - t0, lml=g.log_marginal_likelihood_value_)))
    return pd.concat(rows, ignore_index=True)
def gp_table(R):
    from scipy.stats import norm
    def m(g):
        e = g.y - g.mu; z = e / g.sd; crps = (g.sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean()
        return pd.Series(dict(RMSE=float(np.sqrt(np.mean(e ** 2))), R2=float(1 - (e ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()), mean_sd=float(g.sd.mean()), PICP90=float((np.abs(z) < 1.645).mean()),
                              NLL=float(np.mean(0.5 * np.log(2 * np.pi * g.sd ** 2) + 0.5 * z ** 2)), CRPS=float(crps), fit_s=float(g.fit_s.mean()), n=len(g)))
    return R.groupby(["well", "kernel"]).apply(m).reset_index(), R.groupby("kernel").apply(m).reset_index()
def gp_fig(R, well, kernel=None, shown=None):
    from scipy.stats import norm
    byw, pool = gp_table(R); sub = R[R.well == well]; shown = shown or list(sub.kernel.unique()); tw = byw[byw.well == well].set_index("kernel")
    kernel = kernel or tw.loc[shown].RMSE.idxmin(); fig, ax = _fig(1, 3, figsize=(20, 9), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    s = sub[sub.kernel == kernel].sort_values("depth"); a = ax[0]
    a.fill_betweenx(s.depth, s.mu - 1.96 * s.sd, s.mu + 1.96 * s.sd, color="#f4b6b6", alpha=.6, lw=0, label="95 % band"); a.plot(s.y, s.depth, "k", label="True (density-derived)"); a.plot(s.mu, s.depth, "r", label=f"Predicted ({kernel})")
    a.invert_yaxis(); a.set_xlabel("PHIT (v/v)"); a.set_ylabel("Depth MD (ft)"); a.set_title("(a) True vs predicted"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.09), fontsize=12)
    a = ax[1]; x = np.arange(len(shown)); a.bar(x - .2, tw.loc[shown].RMSE, .4, color="#444", label="RMSE (actual error)"); a.bar(x + .2, tw.loc[shown].mean_sd, .4, color="#d33", label="Mean predicted s.d.")
    a2 = a.twinx(); a2.plot(x, tw.loc[shown].PICP90, "o", color="#1f77b4", ms=9); a2.axhline(.9, color="#1f77b4", ls="--"); a2.set_ylim(0, 1.05); a2.set_ylabel("Coverage of 90 % interval (blue; dashed = nominal)")
    a.set_xticks(x); a.set_xticklabels(shown, rotation=30, ha="right"); a.set_ylabel("PHIT (v/v)"); a.set_title("(b) Uncertainty vs error by kernel"); a.legend(loc="upper left", fontsize=12)
    a = ax[2]
    for i, k in enumerate(shown):
        q = sub[sub.kernel == k].sort_values("depth"); a.plot(q.sd, q.depth, color=KCOL[i % 6], label=k)
    a.invert_yaxis(); a.set_xlabel("Predicted standard deviation (v/v)"); a.set_title("(c) Predicted s.d."); a.legend(fontsize=11)
    fig.suptitle(f"Blind-test PHIT, Gaussian processes, held-out well {well}", y=1.0); fig.tight_layout()
    best = tw.loc[shown].RMSE.idxmin(); txt = (f"Held-out {well}: lowest RMSE = {tw.loc[best].RMSE:.3f} v/v with {best}; its 90 % interval covers {100*tw.loc[best].PICP90:.0f} % of points (nominal 90 %). "
        f"Kernels whose mean s.d. is below RMSE are over-confident; the s.d. mostly reflects distance from training feature space, not geological risk. PHIT is density-derived, so the test measures how well DT+GR predict the density porosity, not core porosity.")
    return dict(fig=fig, table=byw, pooled=pool, text=txt)
def gp_input(fr, use_depth=False, step=2):
    parts = []
    for w, d in fr.items():
        x = d.iloc[::step]; gr = M.normalise_gr(x.GR.values); t = pd.DataFrame(dict(well=w, depth=x.index.values, DT=x.DT.values, GRn=gr, PHIT=x.PHIT.values))
        if use_depth: t["DEPTH"] = x.index.values
        parts.append(t)
    return pd.concat(parts, ignore_index=True)

# ------------------------------------------------------------------ 2. Markov chains and variograms with depth discretisation
def _resample(d, dz, col):
    z = d.index.values.astype(float); b = np.floor((z - z[0]) / dz).astype(int); g = d[col].groupby(b)
    return (g.mean() if col != "FAC" else g.agg(lambda s: np.bincount(s.astype(int), minlength=3).argmax())).values
def markov_run(fr, dzs=(2, 5, 10, 25, 50), lag_max=400.0):
    from scipy.optimize import curve_fit
    mats, stat, runs, vg, vfit = {}, [], [], {}, []
    for dz in dzs:
        C = np.zeros((3, 3)); seqs = [_resample(d, dz, "FAC") for d in fr.values()]
        for s in seqs:
            for a, b in zip(s[:-1], s[1:]): C[int(a), int(b)] += 1
        P = (C + 1e-9) / (C + 1e-9).sum(1, keepdims=True); w, v = np.linalg.eig(P.T); pi = np.real(v[:, np.argmax(np.real(w))]); pi = pi / pi.sum(); mats[dz] = P
        stat.append(dict(dz_ft=dz, **{f"pi_{f}": pi[i] for i, f in enumerate(FAC)})); runs.append(dict(dz_ft=dz, **{f"run_{f}_ft": dz / max(1 - P[i, i], 1e-6) for i, f in enumerate(FAC)}))
        ph = [(_resample(d, dz, "PHIT")) for d in fr.values()]; nl = int(min(lag_max / dz, 400)); lags = np.arange(1, nl + 1); num = np.zeros(nl); den = np.zeros(nl)
        for s in ph:
            for h in lags:
                if len(s) > h: dd = s[h:] - s[:-h]; num[h - 1] += (dd ** 2).sum(); den[h - 1] += len(dd)
        gam = .5 * num / np.maximum(den, 1); ok = den > 20; vg[dz] = (lags[ok] * dz, gam[ok])
        try:
            f = lambda h, c0, c, r: c0 + c * (1 - np.exp(-3 * h / r)); p, _ = curve_fit(f, vg[dz][0], vg[dz][1], p0=[0, np.nanmax(vg[dz][1]), 50], bounds=([0, 0, 1], [1, 1, 5000])); vfit.append(dict(dz_ft=dz, nugget=p[0], sill=p[0] + p[1], range_ft=p[2]))
        except Exception: vfit.append(dict(dz_ft=dz, nugget=np.nan, sill=np.nan, range_ft=np.nan))
    return dict(P=mats, stationary=pd.DataFrame(stat), runs=pd.DataFrame(runs), vario=vg, vfit=pd.DataFrame(vfit))
def markov_fig(fr, dzs=(2, 5, 10, 25, 50), show_dz=5):
    R = markov_run(fr, dzs); fig, ax = _fig(1, 3, figsize=(21, 7.5)); col = {dz: KCOL[i % 6] for i, dz in enumerate(dzs)}
    for dz in dzs: h, g = R["vario"][dz]; ax[0].plot(h, g, color=col[dz], label=f"dz = {dz} ft")
    ax[0].set_xlabel("Vertical lag (ft)"); ax[0].set_ylabel("Semivariance of PHIT"); ax[0].set_title("(a) Variograms by depth discretisation"); ax[0].legend(fontsize=12)
    # empirical Sand->Sand transiogram (dz=min) vs Markov-chain prediction P^n from each discretisation
    d0 = min(dzs); seqs = [_resample(d, d0, "FAC") for d in fr.values()]; nl = int(300 / d0); emp = np.zeros(nl); cnt = np.zeros(nl)
    for s in seqs:
        for h in range(1, nl + 1):
            m = s[:-h] == 0
            if m.sum(): emp[h - 1] += (s[h:][m] == 0).sum(); cnt[h - 1] += m.sum()
    hh = np.arange(1, nl + 1) * d0; ax[1].plot(hh, emp / np.maximum(cnt, 1), "k", label=f"Empirical (dz = {d0} ft)")
    for dz in dzs:
        n = np.arange(1, int(300 / dz) + 1); P = R["P"][dz]; t = [np.linalg.matrix_power(P, i)[0, 0] for i in n]; ax[1].plot(n * dz, t, "--", color=col[dz], label=f"Markov, dz = {dz} ft")
    ax[1].set_xlabel("Vertical lag (ft)"); ax[1].set_ylabel("P(Sand at z+h | Sand at z)"); ax[1].set_title("(b) Sand–sand transiogram"); ax[1].legend(fontsize=11); ax[1].set_ylim(0, 1)
    P = R["P"][show_dz if show_dz in R["P"] else dzs[0]]; im = ax[2].imshow(P, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): ax[2].text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", color="w" if P[i, j] > .55 else "k")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(FAC); ax[2].set_yticks(range(3)); ax[2].set_yticklabels(FAC); ax[2].set_xlabel("To"); ax[2].set_ylabel("From"); ax[2].set_title(f"(c) Transition matrix, dz = {show_dz} ft"); fig.colorbar(im, ax=ax[2], fraction=.046)
    fig.tight_layout(); vf = R["vfit"]; st = R["stationary"]
    txt = (f"Exponential variogram range of PHIT: {', '.join(f'{r.range_ft:.0f} ft (dz {r.dz_ft:g})' for r in vf.itertuples())}. A first-order Markov chain is discretisation-dependent: staying probabilities rise as dz shrinks, "
           f"and the chain reproduces the empirical sand–sand transiogram only approximately where beds are not memoryless (compare black and dashed). Stationary proportions at dz = {dzs[0]} ft: "
           + ", ".join(f"{f} {st.iloc[0][f'pi_{f}']:.2f}" for f in FAC) + ". Facies are Vsh classes from GR (not core facies).")
    return dict(fig=fig, table=pd.concat([R["vfit"].set_index("dz_ft"), R["runs"].set_index("dz_ft"), R["stationary"].set_index("dz_ft")], axis=1).reset_index(), P=R["P"], text=txt)

# ------------------------------------------------------------------ 3. correlation, petrophysical panel, evaluation table
def _dtw_path(a, b, band=0.3):
    n, m = len(a), len(b); D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0; w = int(max(band * max(n, m), abs(n - m) + 5))
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1): D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1)); k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]); i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
    return path[::-1]
def correlation_fig(fr, order=None, cut=None, step_ft=10.0, n_links=6):
    from scipy.signal import find_peaks
    names = order or list(fr); n = len(names); fig, ax = _fig(1, n, figsize=(4.2 * n + 2, 12), sharey=False); ax = np.atleast_1d(ax); tops = {}; links = []
    for a, k in zip(ax, names):
        d = fr[k]; z = d.index.values.astype(float); vs = d.VSH.rolling(21, center=True, min_periods=1).mean().values; a.fill_betweenx(z, 0, vs, color="#9c9c9c", lw=0); a.plot(vs, z, "k"); f = pay_flag(d, cut); a.fill_betweenx(z, 0, 1, where=f, color="#E3A21A", alpha=.5, lw=0)
        a.set_xlim(0, 1); a.set_ylim(z.max(), z.min()); a.set_title(f"{k}\n{z.min():.0f}–{z.max():.0f} ft"); a.set_xlabel("Vsh (GR-derived)"); tops[k] = pay_top(d, cut)
        if tops[k]: a.axhline(tops[k], color="r", lw=1.5); a.text(.98, tops[k], " top pay", color="r", ha="right", va="bottom", fontsize=12)
    ax[0].set_ylabel("Depth MD (ft)")
    for (k1, a1), (k2, a2) in zip(zip(names[:-1], ax[:-1]), zip(names[1:], ax[1:])):
        d1, d2 = fr[k1], fr[k2]; z1, z2 = d1.index.values.astype(float), d2.index.values.astype(float); ov = min(z1.max(), z2.max()) - max(z1.min(), z2.min())
        if ov > 0.3 * min(np.ptp(z1), np.ptp(z2)):
            g1, g2 = np.arange(z1.min(), z1.max(), step_ft), np.arange(z2.min(), z2.max(), step_ft); v1, v2 = np.interp(g1, z1, d1.VSH.values), np.interp(g2, z2, d2.VSH.values)
            pk, _ = find_peaks(v1, prominence=.25, distance=max(2, int(60 / step_ft))); pa = dict(_dtw_path(v1, v2)); sel = pk[np.linspace(0, len(pk) - 1, min(n_links, len(pk))).astype(int)] if len(pk) else []
            for i in sel:
                if i in pa:
                    from matplotlib.patches import ConnectionPatch
                    fig.add_artist(ConnectionPatch((1, g1[i]), (0, g2[pa[i]]), "data", "data", axesA=a1, axesB=a2, color="#2a6", lw=1.5, ls="--")); links.append((k1, k2, g1[i], g2[pa[i]]))
        elif tops.get(k1) and tops.get(k2):
            from matplotlib.patches import ConnectionPatch
            fig.add_artist(ConnectionPatch((1, tops[k1]), (0, tops[k2]), "data", "data", axesA=a1, axesB=a2, color="r", lw=1.5)); links.append((k1, k2, tops[k1], tops[k2]))
    fig.tight_layout()
    txt = ("Panels show the Vsh log (black), net-pay flag (orange: Vsh, PHIE and SWE cut-offs) and the first continuous pay interval (red). Green dashed links are open-end DTW matches of shale peaks between neighbouring wells "
           "WHERE their depth ranges overlap; where they do not, only the pay tops are joined (red). There are no interpreted stratigraphic tops in the data set, so these are log-pattern correlations to be confirmed by a geologist.")
    return dict(fig=fig, table=pd.DataFrame(links, columns=["well_a", "well_b", "depth_a_ft", "depth_b_ft"]), tops=tops, text=txt)
def petro_fig(d, name, z0=None, z1=None):
    z0 = z0 if z0 is not None else d.index.min(); z1 = z1 if z1 is not None else d.index.max(); s = d.loc[z0:z1]; z = s.index.values.astype(float); fig, ax = _fig(1, 8, figsize=(24, 12), sharey=True)
    ax[0].plot(s.GR, z, "g"); ax[0].set_xlabel("GR (API)"); ax[0].set_title("GR"); ax[1].plot(s.VSH, z, "k"); ax[1].set_xlim(0, 1); ax[1].set_xlabel("Vsh"); ax[1].set_title("Vsh")
    ax[2].semilogx(s.RT, z, "r"); ax[2].set_xlabel("RT (ohm.m)"); ax[2].set_title("Resistivity"); ax[3].plot(s.RHOB, z, "r", label="RHOB"); a3 = ax[3].twiny(); a3.plot(s.DT, z, "b"); ax[3].set_xlabel("RHOB (g/cc)"); a3.set_xlabel("DT (us/ft)"); ax[3].set_title("Density / sonic")
    ax[4].plot(s.PHIT, z, "k", label="PHIT"); ax[4].plot(s.PHIE, z, "r", label="PHIE"); ax[4].set_xlim(0, .4); ax[4].set_xlabel("Porosity (v/v)"); ax[4].legend(fontsize=11, loc="lower right"); ax[4].set_title("PHIT / PHIE")
    ax[5].plot(s.SWT, z, "k", label="SWT"); ax[5].plot(s.SWE, z, "b", label="SWE"); ax[5].set_xlim(0, 1); ax[5].set_xlabel("Water saturation"); ax[5].legend(fontsize=11, loc="lower right"); ax[5].set_title("SWT / SWE")
    ax[6].semilogx(s.K, z, "m"); ax[6].set_xlabel("k proxy (mD)"); ax[6].set_title("Permeability (proxy)")
    for i, c in enumerate(FCOL): ax[7].fill_betweenx(z, 0, 1, where=(s.FAC.values == i), color=c, lw=0, step="mid", label=FAC[i])
    ax[7].set_xlim(0, 1); ax[7].set_xticks([]); ax[7].set_title("Sand / Silt / Clay"); ax[7].legend(fontsize=11, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09))
    ax[0].set_ylim(z.max(), z.min()); ax[0].set_ylabel("Depth MD (ft)"); fig.suptitle(f"Petrophysical evaluation, {name}", y=1.0); fig.tight_layout()
    return dict(fig=fig, text=("PHIT density-derived (matrix 2.65, fluid 1.0 g/cc); PHIE = PHIT - 0.25 Vsh; SWT Archie (a 1, m 2, n 2, Rw 0.08); SWE from conservation of hydrocarbon pore volume; "
                               "k = Timur-type with Buckles Swirr (UNCALIBRATED, no core); Sand/Silt/Clay = Vsh < 0.25 / 0.25-0.50 / > 0.50 (indicator, not lab data)."))
def eval_table(fr, cut=None):
    rows = []
    for k, d in fr.items():
        z = d.index.values.astype(float); dz = float(np.median(np.diff(z))); f = pay_flag(d, cut); g = (d.PHIT > 0)
        rows.append(dict(well=k, gross_ft=float(np.ptp(z)), net_pay_ft=f.sum() * dz, NTG=f.mean(), PHIT_net=d.PHIT[f].mean() if f.any() else np.nan, PHIE_net=d.PHIE[f].mean() if f.any() else np.nan,
                         SWE_net=d.SWE[f].mean() if f.any() else np.nan, Vsh_net=d.VSH[f].mean() if f.any() else np.nan, k_geo_mD=float(np.exp(np.log(d.K[f]).mean())) if f.any() else np.nan,
                         HPT_ft=float((d.PHIE * (1 - d.SWE))[f].sum() * dz), sand_frac=float((d.FAC == 0).mean()), silt_frac=float((d.FAC == 1).mean()), clay_frac=float((d.FAC == 2).mean()), top_pay_MD=pay_top(d, cut)))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ 4. priors (facies, elastic) and KDEs; Bayes facies classifier
def fit_priors(fr, nmax=4000, seed=0):
    from scipy.stats import gaussian_kde
    rng = np.random.default_rng(seed); A = pd.concat([d.assign(well=k) for k, d in fr.items()]); A = A[(A.AI > 0)]; pri = A.FAC.value_counts(normalize=True).reindex([0, 1, 2]).fillna(1e-3).values
    kd, k2 = {}, {}
    for f in range(3):
        s = A[A.FAC == f]
        if len(s) > 30: s = s.iloc[rng.choice(len(s), min(nmax, len(s)), replace=False)]; kd[f] = gaussian_kde(s.AI.values); k2[f] = gaussian_kde(np.vstack([s.VP.values, s.RHOB.values]))
    return dict(prior=pri, kde_ai=kd, kde_vprho=k2, A=A)
def facies_posterior(x, pri, kde):
    L = np.stack([pri["prior"][f] * (kde[f](np.ravel(x)) if f in kde else np.zeros(np.size(x))) for f in range(3)], 1) + 1e-12; return (L / L.sum(1, keepdims=True)).reshape(np.shape(x) + (3,))
def priors_fig(fr, seis=None):
    pri = fit_priors(fr); A = pri["A"]; ncol = 4 if seis is not None else 3; fig, ax = _fig(1, ncol, figsize=(6.2 * ncol, 7.2))
    ax[0].bar(FAC, pri["prior"], color=FCOL); ax[0].set_ylabel("Prior probability"); ax[0].set_title("(a) Facies prior")
    for i, v in enumerate(pri["prior"]): ax[0].text(i, v + .01, f"{v:.2f}", ha="center")
    g = np.linspace(A.AI.quantile(.005), A.AI.quantile(.995), 300)
    for f in range(3):
        if f in pri["kde_ai"]: ax[1].plot(g, pri["kde_ai"][f](g), color=FCOL[f], label=FAC[f])
    ax[1].set_xlabel("Acoustic impedance (g/cc·m/s ÷1000)"); ax[1].set_ylabel("KDE density"); ax[1].set_title("(b) Facies-conditional AI prior"); ax[1].legend()
    gx, gy = np.meshgrid(np.linspace(A.VP.quantile(.01), A.VP.quantile(.99), 80), np.linspace(A.RHOB.quantile(.01), A.RHOB.quantile(.99), 80))
    for f in range(3):
        if f in pri["kde_vprho"]:
            z = pri["kde_vprho"][f](np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape); ax[2].contour(gx, gy, z, levels=4, colors=[FCOL[f]], linewidths=1.5)
    ax[2].plot([], [], color=FCOL[0], label="Sand"); ax[2].plot([], [], color=FCOL[1], label="Silt"); ax[2].plot([], [], color=FCOL[2], label="Clay"); ax[2].legend(); ax[2].set_xlabel("Vp (m/s)"); ax[2].set_ylabel("Density (g/cc)"); ax[2].set_title("(c) Elastic prior (Vp, ρ)")
    if seis is not None:
        v = np.asarray(seis).ravel(); v = v[np.isfinite(v)]; ax[3].hist(v, bins=120, color="#555", density=True); ax[3].set_xlabel("Seismic amplitude"); ax[3].set_ylabel("Density"); ax[3].set_title("(d) Seismic prior (uncompressed)")
    fig.tight_layout()
    # leave-one-well-out accuracy of the Bayes classifier on (AI)
    acc = []; cm = np.zeros((3, 3))
    for w in A.well.unique():
        tr = {k: v for k, v in fr.items() if k != w}
        if not tr: continue
        p = fit_priors(tr, nmax=2500); te = A[A.well == w]; te = te.iloc[::5]; post = facies_posterior(te.AI.values, p, p["kde_ai"]); pred = post.argmax(1)
        acc.append(dict(well=w, accuracy=float((pred == te.FAC.values).mean()), majority_baseline=float((te.FAC == p["prior"].argmax()).mean()), n=len(te)))
        for a, b in zip(te.FAC.values, pred): cm[int(a), int(b)] += 1
    T = pd.DataFrame(acc); txt = (f"Priors from the well logs (facies = Vsh classes): " + ", ".join(f"{f} {p:.2f}" for f, p in zip(FAC, pri['prior'])) + ". Leave-one-well-out Bayes classification from AI alone: mean accuracy "
           f"{T.accuracy.mean():.2f} versus {T.majority_baseline.mean():.2f} for always guessing the majority class. AI overlaps strongly between silt and clay, so facies probability cubes derived from inverted AI are weak constraints.")
    return dict(fig=fig, table=T, confusion=pd.DataFrame(cm, index=FAC, columns=FAC), priors=pri, text=txt)

# ------------------------------------------------------------------ 5. rock physics as the bridge between geology and seismic
def bridge_fig(fr, template=None):
    A = pd.concat([d.assign(well=k) for k, d in fr.items()]).iloc[::6]; fig = plt.figure(figsize=(21, 7.5)); ax0 = fig.add_axes([.02, .1, .34, .8]); ax0.axis("off")
    boxes = [(0.05, .72, "Geology\nfacies, Vsh, porosity, fluids"), (0.05, .38, "Rock physics\nGassmann, Gardner,\nsoft-sand / contact-cement"), (0.05, .04, "Seismic\nAI, Vp/Vs, amplitude, AVO")]
    for x, y, t in boxes: ax0.add_patch(plt.Rectangle((x, y), .9, .2, fc="#eaf1fb", ec="k", lw=1.5)); ax0.text(x + .45, y + .1, t, ha="center", va="center", fontsize=14)
    for y0, y1 in ((.72, .58), (.38, .24)): ax0.annotate("", xy=(.5, y1), xytext=(.5, y0), arrowprops=dict(arrowstyle="<->", lw=1.5))
    ax0.set_xlim(0, 1); ax0.set_ylim(0, 1); ax0.set_title("(a) Rock physics links geology and seismic")
    a1 = fig.add_axes([.42, .14, .26, .74]); sc = a1.scatter(A.PHIT, A.AI, c=A.VSH, s=10, cmap="viridis", vmin=0, vmax=1); c = np.polyfit(A.PHIT, A.AI, 1); xx = np.linspace(A.PHIT.min(), A.PHIT.max(), 50)
    a1.plot(xx, np.polyval(c, xx), "r", label=f"AI = {c[0]:.1f}·PHIT + {c[1]:.1f}"); a1.set_xlabel("PHIT (density-derived)"); a1.set_ylabel("AI"); a1.legend(fontsize=12); a1.set_title("(b) Well logs: AI vs PHIT"); fig.colorbar(sc, ax=a1, label="Vsh", fraction=.046)
    a2 = fig.add_axes([.76, .14, .22, .74])
    if template is not None and len(template):
        for nm, g in template.groupby(template.columns[0]): a2.plot(g["phi"] if "phi" in g else g.iloc[:, 1], g["Vp"] if "Vp" in g else g.iloc[:, 2], label=str(nm))
        a2.set_xlabel("Porosity"); a2.set_ylabel("Vp (m/s)"); a2.legend(fontsize=11)
    else: a2.scatter(A.PHIT, A.VP, c=A.VSH, s=8, cmap="viridis"); a2.set_xlabel("PHIT"); a2.set_ylabel("Vp (m/s)")
    a2.set_title("(c) Vp–porosity" + (" with rockphypy templates" if template is not None else ""))
    return dict(fig=fig, text=f"Within the logged data AI falls {abs(c[0]):.0f} units per unit PHIT (r = {np.corrcoef(A.PHIT, A.AI)[0,1]:.2f}); this empirical slope is what lets seismic AI constrain porosity, and its scatter (Vsh colour) is the reason the constraint is partial.")
