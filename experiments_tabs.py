"""Scenario runs for the new tabs -> results4/ (CSV) and thesis/fig (PNG, white, >=14 pt, 1.5 pt lines, 400 dpi).
S12 multi-well scenarios; S13 probabilistic scenarios; S14 geostatistics; S15 VTK; S16 Task-A Optuna enhancement."""
import sys, os, json, time, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here); sys.path.insert(0, here)
from core import io as cio, petro, multiwell as M, uq, geo2, vtkio, ml, style
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
style.apply_mpl(); P = style.panel; O = "results4/"; F = "thesis/fig/"; os.makedirs(O, exist_ok=True); C = plt.get_cmap("tab10").colors
def save(fig, n): fig.savefig(F + n + ".png", dpi=400, bbox_inches="tight"); plt.close(fig); print("saved", n, flush=True)
which = sys.argv[1:] or ["12", "13", "14", "15", "16"]
df, meta = cio.read_las("data/Soku_13las.las"); d = petro.enrich(df); d["LRT"] = np.log10(d.RT.clip(lower=.1)); w = d.loc[12795:13480.5]
W, H = M.load_bundle("data"); T = M.density_table(W, True, soku13=d); T["depth_n"] = T.groupby("well").depth.transform(lambda s: (s - s.min()) / (s.max() - s.min()))
rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
def bblock(e1, e2, B=2000, blk=60, seed=0):
    """Moving-block bootstrap of mean(e1^2 - e2^2) (autocorrelation-aware). Returns diff, 95% CI, two-sided p."""
    rng = np.random.default_rng(seed); d_ = e1 ** 2 - e2 ** 2; n = len(d_); nb = int(np.ceil(n / blk)); st = np.arange(n - blk + 1); m = []
    for _ in range(B): idx = np.concatenate([np.arange(s, s + blk) for s in rng.choice(st, nb)])[:n]; m.append(d_[idx].mean())
    m = np.array(m); p = 2 * min((m <= 0).mean(), (m >= 0).mean()); return d_.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), max(p, 1 / B)
# ------------------------------------------------------------------ S12 multi-well scenarios
if "12" in which:
    t0 = time.time(); rows = []; errs = {}
    FS = {"DT": ["DT"], "DT+GR": ["DT", "GR"], "DT+GR_n": ["DT", "GR_n"], "DT+GR_n+depth": ["DT", "GR_n", "depth_n"]}
    MODELS = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(1.0)), "ExtraTrees": lambda: ExtraTreesRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0), "RandomForest": lambda: RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0), "GradBoost": lambda: GradientBoostingRegressor(random_state=0)}
    for fs, feats in FS.items():
        for te in T.well.unique():
            tr = T[T.well != te].iloc[::3]; X = T[T.well == te].iloc[::2]; y = X.RHOB.values
            for mn, mk in MODELS.items():
                p = mk().fit(tr[feats].values, tr.RHOB.values).predict(X[feats].values); e = p - y; errs[(fs, te, mn)] = e
                rows.append(dict(scenario="feature set", setting=fs, held_out=te, model=mn, n=len(y), RMSE=rm(e), MAE=float(np.abs(e).mean()), bias=float(e.mean()), R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    # training-size scenario (thinning) with DT+GR_n
    for thin in (1, 2, 4, 8, 16):
        for te in T.well.unique():
            tr = T[T.well != te].iloc[::thin]; X = T[T.well == te].iloc[::2]; y = X.RHOB.values; p = MODELS["ExtraTrees"]().fit(tr[["DT", "GR_n"]].values, tr.RHOB.values).predict(X[["DT", "GR_n"]].values)
            rows.append(dict(scenario="training size", setting=f"{len(tr)}", held_out=te, model="ExtraTrees", n=len(y), RMSE=rm(p - y), MAE=float(np.abs(p - y).mean()), bias=float((p - y).mean()), R2=1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    R = pd.DataFrame(rows); R.to_csv(O + "S12_multiwell_scenarios.csv", index=False)
    # block-bootstrap paired tests within held-out wells (features DT+GR_n): Ridge vs ExtraTrees, Gardner vs Ridge
    tb = []
    for te in T.well.unique():
        X = T[T.well == te].iloc[::2]; y = X.RHOB.values; g = 0.23 * (1e6 / X.DT.values) ** 0.25 - y; er, ee = errs[("DT+GR_n", te, "Ridge")], errs[("DT+GR_n", te, "ExtraTrees")]
        for a, b_, ea, eb in (("Gardner", "Ridge", g, er), ("Ridge", "ExtraTrees", er, ee), ("RandomForest", "ExtraTrees", errs[("DT+GR_n", te, "RandomForest")], ee)):
            dm, lo, hi, p = bblock(ea, eb); tb.append(dict(held_out=te, A=a, B=b_, mean_sq_err_diff=dm, ci_lo=lo, ci_hi=hi, p_block_boot=p, n=len(y)))
    pd.DataFrame(tb).to_csv(O + "S12_blockboot_tests.csv", index=False)
    # Gardner calibration scenario: refit a, b by log-log regression on training wells (local recalibration)
    gr = []
    for te in T.well.unique():
        tr = T[T.well != te]; X = T[T.well == te].iloc[::2]; A = np.polyfit(np.log(1e6 / tr.DT.values), np.log(tr.RHOB.values), 1); p = np.exp(A[1]) * (1e6 / X.DT.values) ** A[0]; gr.append(dict(held_out=te, a=float(np.exp(A[1])), b=float(A[0]), RMSE_recal=rm(p - X.RHOB.values), RMSE_gardner=rm(0.23 * (1e6 / X.DT.values) ** 0.25 - X.RHOB.values)))
    pd.DataFrame(gr).to_csv(O + "S12_gardner_recal.csv", index=False)
    # Fig 4.21
    fig, ax = plt.subplots(1, 3, figsize=(24, 7)); wells = list(T.well.unique()); fsl = list(FS)
    for i, fs in enumerate(fsl): v = [R[(R.scenario == "feature set") & (R.setting == fs) & (R.held_out == te) & (R.model == "ExtraTrees")].RMSE.item() for te in wells]; ax[0].bar(np.arange(4) + i * .2, v, .2, label=fs, color=C[i], edgecolor="k", lw=1.5)
    ax[0].set_xticks(np.arange(4) + .3); ax[0].set_xticklabels(wells); ax[0].set_ylabel("RMSE, ExtraTrees (g/cc)"); ax[0].legend(); P(ax[0], "a")
    for te in wells: g = R[(R.scenario == "training size") & (R.held_out == te)]; ax[1].plot(g.setting.astype(int), g.RMSE, "o-", label=te, mfc="white", lw=1.5)
    ax[1].set_xscale("log"); ax[1].minorticks_off(); ax[1].set_xticks([2000, 5000, 10000, 20000]); ax[1].set_xticklabels(["2k", "5k", "10k", "20k"]); ax[1].set_xlabel("Training samples"); ax[1].set_ylabel("RMSE (g/cc)"); ax[1].legend(); P(ax[1], "b")
    gg = pd.DataFrame(gr); xs = np.arange(4); ax[2].bar(xs - .2, gg.RMSE_gardner, .4, color="white", edgecolor="k", lw=1.5, label="Gardner (a = 0.23, b = 0.25)"); ax[2].bar(xs + .2, gg.RMSE_recal, .4, color="0.6", edgecolor="k", lw=1.5, label="Recalibrated power law"); ax[2].set_xticks(xs); ax[2].set_xticklabels(gg.held_out); ax[2].set_ylabel("RMSE (g/cc)"); ax[2].legend(); P(ax[2], "c")
    plt.tight_layout(w_pad=3); save(fig, "Fig4_21_multiwell_scenarios"); print("S12", time.time() - t0, flush=True)
# ------------------------------------------------------------------ S13 probabilistic scenarios
if "13" in which:
    t0 = time.time(); feats = ["DT", "GR_n"]; rows = []; rel = []; pp = {}; stk = []; mc = []
    for te in T.well.unique():
        tr = T[T.well != te].iloc[::3]; X = T[T.well == te].iloc[::2]; Xtr, ytr, Xte, y = tr[feats].values, tr.RHOB.values, X[feats].values, X.RHOB.values; k = len(Xtr) // 2
        # MAPIE scenarios: score x alpha
        for sc in ("absolute", "gamma"):
            for a in (0.2, 0.1, 0.05):
                try: p, lo, hi = uq.mapie_intervals(ExtraTreesRegressor(150, min_samples_leaf=5, n_jobs=-1, random_state=0), Xtr[:k], ytr[:k], Xtr[k:], ytr[k:], Xte, a, sc); rows.append(dict(held_out=te, method=f"MAPIE-{sc}", nominal=1 - a, PICP=float(np.mean((y >= lo) & (y <= hi))), width=float(np.mean(hi - lo)), RMSE=rm(p - y)))
                except Exception as ex: print("MAPIE", sc, a, ex)
        mu, sd = uq.gp_gpytorch(Xtr[::2], ytr[::2], Xte, 100, 0); r = uq.bayes_linear_pymc(Xtr[::3], ytr[::3], Xte, 300, 300, 2, 0); mu2, sd2, diag = r; mu3, sd3 = uq.bayes_linear_pyro(Xtr[::3], ytr[::3], Xte, 800, 0)
        mc.append(dict(held_out=te, rhat_max=diag["rhat_max"], ess_min=diag["ess_min"], w_DT=diag["w_mean"][0], w_GRn=diag["w_mean"][1], RMSE_pymc=rm(mu2 - y), RMSE_pyro=rm(mu3 - y), corr_pymc_pyro=float(np.corrcoef(mu2, mu3)[0, 1])))
        from scipy.stats import norm
        for nm, m_, s_ in (("GP (gpytorch)", mu, sd), ("Bayes-linear (PyMC)", mu2, sd2), ("Bayes-linear (Pyro)", mu3, sd3)):
            for a in (0.2, 0.1, 0.05): z = norm.ppf(1 - a / 2); rows.append(dict(held_out=te, method=nm, nominal=1 - a, PICP=float(np.mean(np.abs(y - m_) <= z * s_)), width=float(2 * z * s_.mean()), RMSE=rm(m_ - y)))
            rel.append((te, nm, np.abs(y - m_) / np.maximum(s_, 1e-6)))
        pp[te] = (X.depth.values, y, mu, sd)
        Ms = [ExtraTreesRegressor(150, min_samples_leaf=5, random_state=0, n_jobs=-1), RandomForestRegressor(150, min_samples_leaf=5, random_state=0, n_jobs=-1), GradientBoostingRegressor(random_state=0), make_pipeline(StandardScaler(), Ridge())]
        Pc = np.column_stack([m.fit(Xtr[:k], ytr[:k]).predict(Xtr[k:]) for m in Ms]); wt = uq.cvx_stack(Pc, ytr[k:]); Pt = np.column_stack([m.predict(Xte) for m in Ms])
        stk.append(dict(held_out=te, **{f"w_{n}": float(v) for n, v in zip(["ET", "RF", "GB", "Ridge"], wt)}, RMSE_stack=rm(Pt @ wt - y), RMSE_equal=rm(Pt.mean(1) - y), **{f"RMSE_{n}": rm(Pt[:, i] - y) for i, n in enumerate(["ET", "RF", "GB", "Ridge"])}))
        print("S13 well", te, time.time() - t0, flush=True)
    pd.DataFrame(rows).to_csv(O + "S13_coverage_scenarios.csv", index=False); pd.DataFrame(mc).to_csv(O + "S13_bayes_diagnostics.csv", index=False); pd.DataFrame(stk).to_csv(O + "S13_cvx_stacking.csv", index=False)
    # Optuna: ExtraTrees and GradBoost on pooled wells, blocked-by-well folds (leave-well-out inside Optuna)
    Z = T.iloc[::4]; Xz, yz = Z[feats].values, Z.RHOB.values; wl = Z.well.values; folds = [(np.where(wl != u)[0], np.where(wl == u)[0]) for u in np.unique(wl)]; ot = {}
    for kind in ("ExtraTrees", "GradBoost"):
        bp, bv, tdf = uq.optuna_tune(Xz, yz, folds, 30, 0, kind); tdf.to_csv(O + f"S13_optuna_{kind}.csv", index=False); ot[kind] = (bp, bv, tdf); print("optuna", kind, bv, bp, flush=True)
    json.dump({k: dict(best=v[0], rmse=v[1]) for k, v in ot.items()}, open(O + "S13_optuna_best.json", "w"), default=float)
    # default-vs-tuned LOWO RMSE
    dt = []
    for te in T.well.unique():
        tr = T[T.well != te].iloc[::3]; X = T[T.well == te].iloc[::2]; y = X.RHOB.values; d0 = ExtraTreesRegressor(200, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(tr[feats].values, tr.RHOB.values).predict(X[feats].values); bp = ot["ExtraTrees"][0]
        d1 = ExtraTreesRegressor(n_estimators=bp["n"], max_depth=bp["d"], min_samples_leaf=bp["leaf"], max_features=bp["mf"], random_state=0, n_jobs=-1).fit(tr[feats].values, tr.RHOB.values).predict(X[feats].values); dt.append(dict(held_out=te, default=rm(d0 - y), tuned=rm(d1 - y)))
    pd.DataFrame(dt).to_csv(O + "S13_optuna_default_vs_tuned.csv", index=False)
    # Fig 4.22: reliability + widths + stacking weights ; Fig 4.23: posterior predictive for held-out + Optuna history
    R = pd.DataFrame(rows); fig, ax = plt.subplots(1, 3, figsize=(24, 7))
    for i, (m, g) in enumerate(R.groupby("method")): gg = g.groupby("nominal").PICP.mean(); ax[0].plot(gg.index, gg.values, "o-", color=C[i], mfc="white", lw=1.5, label=m)
    ax[0].plot([.78, .96], [.78, .96], "k--", lw=1.5); ax[0].set_xlabel("Nominal coverage"); ax[0].set_ylabel("Empirical coverage (mean of 4 wells)"); ax[0].legend(fontsize=14); P(ax[0], "a")
    sub = R[R.nominal == 0.9]; pv_ = sub.pivot(index="held_out", columns="method", values="PICP"); xs = np.arange(len(pv_))
    for i, m in enumerate(pv_.columns): ax[1].bar(xs + i * .13, pv_[m], .13, color=C[i], edgecolor="k", lw=1.5)
    ax[1].axhline(.9, color="k", ls="--", lw=1.5); ax[1].set_xticks(xs + .3); ax[1].set_xticklabels(pv_.index); ax[1].set_ylabel("PICP at nominal 0.90"); P(ax[1], "b")
    pw = sub.pivot(index="held_out", columns="method", values="width")
    for i, m in enumerate(pw.columns): ax[2].bar(xs + i * .13, pw[m], .13, color=C[i], edgecolor="k", lw=1.5, label=m)
    ax[2].set_xticks(xs + .3); ax[2].set_xticklabels(pw.index); ax[2].set_ylabel("Mean 90 % interval width (g/cc)"); P(ax[2], "c"); plt.tight_layout(w_pad=3); save(fig, "Fig4_22_probabilistic_coverage")
    fig, ax = plt.subplots(2, 2, figsize=(20, 14)); dep, y, mu, sd = pp["SOKU-26"]; o = np.argsort(dep); o = o[(dep[o] >= 9000) & (dep[o] <= 9500)]; ax[0, 0].fill_betweenx(dep[o], (mu - 1.645 * sd)[o], (mu + 1.645 * sd)[o], color="0.85"); ax[0, 0].plot(y[o], dep[o], "k", lw=1.5, label="Measured"); ax[0, 0].plot(mu[o], dep[o], "r", lw=1.5, label="GP mean"); ax[0, 0].invert_yaxis(); ax[0, 0].set_xlabel("RHOB (g/cc)"); ax[0, 0].set_ylabel("Depth (ft)"); ax[0, 0].legend(); P(ax[0, 0], "a")
    zs_ = {te_: ((pp[te_][1] - pp[te_][2]) / pp[te_][3]) for te_ in pp}; pd.DataFrame([dict(held_out=k_, z_mean=float(v_.mean()), z_std=float(v_.std()), bias_gcc=float((pp[k_][2] - pp[k_][1]).mean()), resid_std_gcc=float((pp[k_][2] - pp[k_][1]).std()), mean_sd_gcc=float(pp[k_][3].mean())) for k_, v_ in zs_.items()]).to_csv(O + "S13_gp_calibration.csv", index=False); z = zs_["SOKU-26"]; ax[0, 1].hist(z, bins=50, density=True, color="white", edgecolor="k", lw=1.5); xx = np.linspace(-5, 5, 200); ax[0, 1].plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "r", lw=1.5); ax[0, 1].set_xlabel("Standardised residual, SOKU-26 GP"); ax[0, 1].set_ylabel("Density"); P(ax[0, 1], "b")
    for kd, c in (("ExtraTrees", C[0]), ("GradBoost", C[1])): tdf = ot[kd][2]; ax[1, 0].plot(tdf.number, tdf.value.cummin(), "o-", color=c, mfc="white", lw=1.5, label=kd)
    ax[1, 0].set_xlabel("Optuna trial"); ax[1, 0].set_ylabel("Best leave-well-out RMSE (g/cc)"); ax[1, 0].legend(); P(ax[1, 0], "c")
    sk = pd.DataFrame(stk); xs = np.arange(len(sk)); bt = np.zeros(len(sk))
    for i, n in enumerate(["ET", "RF", "GB", "Ridge"]): ax[1, 1].bar(xs, sk[f"w_{n}"], .6, bottom=bt, color=C[i], edgecolor="k", lw=1.5, label=n); bt += sk[f"w_{n}"].values
    ax[1, 1].set_xticks(xs); ax[1, 1].set_xticklabels(sk.held_out); ax[1, 1].set_ylabel("CVXPY stacking weight"); ax[1, 1].set_ylim(0, 1.3); ax[1, 1].legend(ncol=4, loc="upper center", fontsize=14); P(ax[1, 1], "d"); plt.tight_layout(w_pad=3, h_pad=3); save(fig, "Fig4_23_bayes_optuna_stack"); print("S13", time.time() - t0, flush=True)
# ------------------------------------------------------------------ S14 geostatistics
if "14" in which:
    t0 = time.time(); rows = []; cvr = []; spec = [("SOKU-26", 10500, 11600), ("SOKU-30", 9000, 10200), ("SOKU-32", 8500, 9700), ("SOKU-13", 12795, 13480)]
    fig, ax = plt.subplots(2, 4, figsize=(28, 12)); gl = {}
    for j, (nm, a, b) in enumerate(spec):
        s = T[(T.well == nm) & (T.depth >= a) & (T.depth <= b)].sort_values("depth").iloc[::4]; x = s.depth.values; v = s.RHOB.values
        for mdl in ("exponential", "spherical", "gaussian"):
            try: V = geo2.skgstat_variogram(x, v, model=mdl); p = list(V["params"]); rows.append(dict(well=nm, library="scikit-gstat", model=mdl, range_ft=float(p[0]), sill=float(p[1]), nugget=float(p[2]) if len(p) > 2 else 0., fit_rmse=V["rmse"], n=len(x)))
            except Exception as ex: print("skg", nm, mdl, ex)
        for mdl in ("Exponential", "Spherical", "Gaussian", "Matern"):
            try: bc, gam, g = geo2.gstools_fit(x, v, 25, mdl); rows.append(dict(well=nm, library="GSTools", model=mdl, range_ft=float(g.len_scale), sill=float(g.var), nugget=float(g.nugget), fit_rmse=float(np.sqrt(np.mean((g.variogram(bc) - gam) ** 2))), n=len(x))); gl[(nm, mdl)] = (bc, gam, g)
            except Exception as ex: print("gs", nm, mdl, ex)
        lags = np.linspace(8, (b - a) / 3, 14); sv = geo2.semivariance_geostatsmodels(x, v, lags, lags[1] - lags[0]); bc, gam, g = gl[(nm, "Exponential")]
        ax[0, j].plot(lags, sv, "s", color=C[2], mfc="white", ms=8, mew=1.5, label="geostatsmodels"); ax[0, j].plot(bc, gam, "o", color="k", mfc="white", ms=8, mew=1.5, label="GSTools empirical")
        xx = np.linspace(0, bc.max(), 100)
        for mdl, c in (("Exponential", C[0]), ("Spherical", C[1]), ("Gaussian", C[3]), ("Matern", C[4])):
            if (nm, mdl) in gl: ax[0, j].plot(xx, gl[(nm, mdl)][2].variogram(xx), color=c, lw=1.5, label=mdl)
        ax[0, j].set_xlabel("Lag (ft)"); ax[0, j].set_ylabel("Semivariance (g/cc)²"); ax[0, j].set_title(nm, fontsize=14); P(ax[0, j], "abcd"[j])
        if j == 0: ax[0, j].legend(fontsize=14)
        # kriging block cross-validation (PyKrige) by variogram model
        blk = np.digitize(x, np.linspace(x.min(), x.max() + 1e-6, 9)) - 1
        for mdl in ("linear", "spherical", "exponential", "gaussian"):
            pr = np.full(len(x), np.nan)
            for bkk in range(8):
                te_ = blk == bkk; tr_ = (np.abs(x[:, None] - x[te_][None, :]).min(1) > 40) & ~te_
                try: z, ss, _ = geo2.pykrige_ok_1d(x[tr_], v[tr_], x[te_], mdl); pr[te_] = z
                except Exception as ex: pass
            ok = ~np.isnan(pr); cvr.append(dict(well=nm, variogram=mdl, block_RMSE=rm(pr[ok] - v[ok]), R2=float(1 - ((pr[ok] - v[ok]) ** 2).sum() / ((v[ok] - v[ok].mean()) ** 2).sum()), baseline_mean_RMSE=float(np.std(v[ok])), n=int(ok.sum())))
        grid = np.linspace(x.min(), x.max(), 300); z, ss, _ = geo2.pykrige_ok_1d(x, v, grid, "exponential"); sd = np.sqrt(np.abs(ss))
        ax[1, j].fill_between(grid, z - 1.645 * sd, z + 1.645 * sd, color="0.85"); ax[1, j].plot(x, v, ".", color="0.4", ms=4); ax[1, j].plot(grid, z, "r", lw=1.5); ax[1, j].set_xlabel("Depth (ft)"); ax[1, j].set_ylabel("RHOB (g/cc)"); P(ax[1, j], "efgh"[j])
    plt.tight_layout(w_pad=3, h_pad=3); save(fig, "Fig4_24_geostatistics")
    pd.DataFrame(rows).to_csv(O + "S14_variogram_fits.csv", index=False); pd.DataFrame(cvr).to_csv(O + "S14_kriging_blockcv.csv", index=False); print("S14", time.time() - t0, flush=True)
# ------------------------------------------------------------------ S15 VTK
if "15" in which:
    import pyvista as pv; t0 = time.time(); pth = cio.read_pth("data/SOKU-013.pth"); dev = M.read_dev("data/multiwell/DEV_13.ascii"); od = "results4/vtk/"; os.makedirs(od, exist_ok=True); paths = {}; ft = 0.3048
    md13 = np.r_[0.0, pth.md_b_ft.values]; tvd13 = np.interp(md13, dev.MD.values, dev.TVD.values) * ft; x13 = np.r_[pth.x_m.iloc[0], pth.x_m.values]; y13 = np.r_[pth.y_m.iloc[0], pth.y_m.values]
    rh13 = np.interp(md13, d.index.values, d.RHOB.interpolate().values, left=np.nan, right=np.nan); paths["SOKU_13"] = (x13, y13, -tvd13, {"RHOB": rh13, "MD_ft": md13})
    for k, h in H.items():
        if k in W: dd = W[k]["df"]; dep = dd.index.values; dep = np.r_[0.0, dep]; rb = np.r_[np.nan, dd.RHOB.values]; paths[k.replace("-", "_")] = (np.full(len(dep), h["x_m"]), np.full(len(dep), h["y_m"]), -dep * ft, {"RHOB": rb, "MD_ft": dep})
    fs = vtkio.wells_to_vtp(paths, od); vol = np.load("results2/S8_volume.npy"); vtkio.volume_to_vti(vol, (25, 25, 4), od + "synthetic_volume.vti", "amplitude"); fs.append(od + "synthetic_volume.vti")
    inv = []
    for f in fs: m = pv.read(f); inv.append(dict(file=os.path.basename(f), kind=type(m).__name__, points=int(getattr(m, "n_points", 0)), cells=int(getattr(m, "n_cells", 0)), arrays=", ".join(m.array_names) if hasattr(m, "array_names") else "", size_kB=round(os.path.getsize(f) / 1024, 1)))
    pd.DataFrame(inv).to_csv(O + "S15_vtk_inventory.csv", index=False)
    mesh = [pv.read(f) for f in fs if f.endswith(".vtp")]; pl = pv.Plotter(off_screen=True, window_size=(1600, 1400)); pl.set_background("white")
    for m in mesh: m.points[:, 2] *= 1.0; pl.add_mesh(m.tube(radius=45), scalars="RHOB", cmap="viridis", clim=[1.9, 2.7], nan_color="lightgrey", show_scalar_bar=False)
    pl.add_axes(); pl.camera_position = "xz"; pl.camera.azimuth = 20; pl.camera.elevation = 12; pl.camera.zoom(1.6); pl.screenshot(od + "wells.png"); pl.close()
    g = pv.read(od + "synthetic_volume.vti"); pl = pv.Plotter(off_screen=True, window_size=(1600, 1400)); pl.set_background("white"); sl = g.slice_orthogonal(); pl.add_mesh(sl, scalars="amplitude", cmap="gray", show_scalar_bar=False); pl.add_axes(); pl.screenshot(od + "volume.png"); pl.close()
    import matplotlib.image as mi; fig, ax = plt.subplots(1, 3, figsize=(24, 8))
    ax[0].imshow(mi.imread(od + "wells.png")); ax[0].axis("off"); P(ax[0], "a", .02, .98); ax[1].imshow(mi.imread(od + "volume.png")); ax[1].axis("off"); P(ax[1], "b", .02, .98)
    for k, (x, y, z, s_) in paths.items(): ax[2].plot(x - paths["SOKU_13"][0][0], y - paths["SOKU_13"][1][0], "o-", lw=1.5, ms=8, mfc="white", label=k.replace("_", "-"))
    ax[2].set_xlabel("ΔEasting from Soku-13 (m)"); ax[2].set_ylabel("ΔNorthing (m)"); ax[2].set_aspect("equal", "datalim"); ax[2].legend(); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_25_vtk"); print("S15", time.time() - t0, flush=True)
# ------------------------------------------------------------------ S16 Task A: Optuna-tuned learners (nested, blocked)
if "16" in which:
    t0 = time.time(); X = w[["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT", "DTS_JN"]].dropna(); dep = X.index.values; Xa = X[["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT"]].values; y = X.DTS_JN.values; print("n", len(y), flush=True)
    outer = ml.blocked_folds(dep, 5, 10.0); oof = {k: np.full(len(y), np.nan) for k in ("ET default", "GB default", "ET Optuna", "GB Optuna", "Ridge")}; best = []
    for tr, te in outer:
        oof["ET default"][te] = ExtraTreesRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(Xa[tr], y[tr]).predict(Xa[te]); oof["GB default"][te] = GradientBoostingRegressor(random_state=0).fit(Xa[tr], y[tr]).predict(Xa[te])
        oof["Ridge"][te] = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xa[tr], y[tr]).predict(Xa[te]); inner = ml.blocked_folds(dep[tr], 4, 10.0, n_blocks=12)
        for kd, key in (("ExtraTrees", "ET Optuna"), ("GradBoost", "GB Optuna")):
            bp, bv, _ = uq.optuna_tune(Xa[tr], y[tr], inner, 20, 0, kd)
            m = ExtraTreesRegressor(n_estimators=bp["n"], max_depth=bp["d"], min_samples_leaf=bp["leaf"], max_features=bp["mf"], n_jobs=-1, random_state=0) if kd == "ExtraTrees" else GradientBoostingRegressor(n_estimators=bp["n"], learning_rate=bp["lr"], max_depth=bp["d"], subsample=bp["ss"], random_state=0)
            oof[key][te] = m.fit(Xa[tr], y[tr]).predict(Xa[te]); best.append(dict(model=kd, **bp, inner_rmse=bv))
        print("fold", time.time() - t0, flush=True)
    cas = 0.0
    rows = [dict(model=k, RMSE=rm(v - y), MAE=float(np.abs(v - y).mean()), R2=float(1 - ((v - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()), bias=float((v - y).mean())) for k, v in oof.items()]
    pd.DataFrame(rows).to_csv(O + "S16_taskA_optuna.csv", index=False); pd.DataFrame(best).to_csv(O + "S16_taskA_best_params.csv", index=False)
    tt = []
    for a_, b_ in (("ET default", "ET Optuna"), ("GB default", "GB Optuna"), ("ET Optuna", "GB Optuna"), ("ET default", "Ridge")): dm, lo, hi, p = bblock(oof[a_] - y, oof[b_] - y, 2000, 30); tt.append(dict(A=a_, B=b_, mean_sq_err_diff=dm, ci_lo=lo, ci_hi=hi, p_block_boot=p))
    pd.DataFrame(tt).to_csv(O + "S16_taskA_blockboot.csv", index=False); pickle_ = __import__("pickle"); pickle_.dump(dict(oof=oof, y=y, dep=dep), open(O + "S16_oof.pkl", "wb"))
    fig, ax = plt.subplots(1, 3, figsize=(24, 7)); rr = pd.DataFrame(rows); ax[0].bar(rr.model, rr.RMSE, color="white", edgecolor="k", lw=1.5); ax[0].set_ylabel("Blocked 5-fold RMSE (µs/ft)"); ax[0].tick_params(axis="x", rotation=40); P(ax[0], "a")
    ax[1].scatter(y, oof["ET Optuna"], s=8, c="0.3"); lim = [y.min(), y.max()]; ax[1].plot(lim, lim, "r", lw=1.5); ax[1].set_xlabel("Measured DTS (µs/ft)"); ax[1].set_ylabel("Predicted, ET Optuna (µs/ft)"); P(ax[1], "b")
    for k, c in (("ET default", C[0]), ("ET Optuna", C[1]), ("GB Optuna", C[2])): ax[2].plot(dep, np.abs(oof[k] - y), color=c, lw=1.5, alpha=.8, label=k)
    ax[2].set_xlabel("Depth (ft)"); ax[2].set_ylabel("|Error| (µs/ft)"); ax[2].legend(); P(ax[2], "c"); plt.tight_layout(w_pad=3); save(fig, "Fig4_26_taskA_optuna"); print("S16", time.time() - t0, flush=True)
