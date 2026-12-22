"""Headless end-to-end run: reproduces every table/figure in results/. Usage: python run_analysis.py [--fast]"""
import sys, json, warnings, numpy as np, pandas as pd, os, time
from scipy import stats as sps
warnings.filterwarnings("ignore")
from core import io as cio, petro, ml, stats as st, reserves as rv, seis, fits
fast = "--fast" in sys.argv; R = "results"; os.makedirs(R, exist_ok=True)
t0 = time.time(); df, meta = cio.read_las("data/Soku_13las.las"); d = petro.enrich(df)
lo, hi = 12795.0, 13480.5; w = d.loc[lo:hi].copy(); print("window", w.shape)
res = {}
# ---------- Task A: predict shear slowness DTS from DTC, GR, TNPH, RHOB, log10 RT ----------
w["LRT"] = np.log10(w.RT.clip(lower=0.1)); feats = ["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT"]
A = w[feats + ["DTS_JN", "VP", "VS"]].dropna(); depth = A.index.values; X = A[feats].values; y = A.DTS_JN.values
print("Task A n =", len(A))
prior = (304800 / np.clip(petro.castagna_vs(A.VP.values), 100, None))         # Castagna mudrock => DTS prior
models = ml.model_zoo(fast=fast); 
pass
out = {}
for scheme, folds in {"Spatial-blocked 5-fold": ml.blocked_folds(depth, 5, buffer=10.0), "Random 5-fold": ml.random_folds(len(A), 5)}.items():
    oof, fid, wts, tm = ml.run_cv(X, y, depth, models, folds, prior=prior)
    oof["Hybrid-Avg(ET,GB,RF)"] = np.mean([oof["ExtraTrees"], oof["GradBoost"], oof["RandomForest"]], axis=0)
    oof["Castagna-mudrock (industry empirical)"] = prior.copy()
    m = {k: st.metrics(y[fid >= 0], v[fid >= 0], k=len(feats)) for k, v in oof.items()}
    ft = ml.fold_table(y, oof, fid); out[scheme] = dict(oof=oof, fid=fid, wts=wts, tm=tm, metrics=pd.DataFrame(m).T, folds=ft)
    out[scheme]["metrics"].to_csv(f"{R}/A_metrics_{scheme.split()[0]}.csv"); ft.to_csv(f"{R}/A_foldmetrics_{scheme.split()[0]}.csv", index=False)
    print(scheme); print(out[scheme]["metrics"][["RMSE", "MAE", "R2", "Bias"]].round(3).to_string())
# ---------- significance (blocked scheme) ----------
S = out["Spatial-blocked 5-fold"]; best = S["metrics"].drop(index=["Castagna-mudrock (industry empirical)"]).RMSE.idxmin()
rows = []; err_ref = y - S["oof"]["Castagna-mudrock (industry empirical)"]
ftab = S["folds"]; ref_f = ftab[ftab.model == "Ridge"].set_index("fold").RMSE
for mname in S["oof"]:
    e = y - S["oof"][mname]; tt = st.paired_tests(err_ref, e)    # vs industry empirical baseline
    fm = ftab[ftab.model == mname].set_index("fold").RMSE
    if mname in S["oof"] and len(fm) == 5:
        dlt = (S["folds"][S["folds"].model == "Castagna-mudrock (industry empirical)"].set_index("fold").RMSE - fm).values if False else None
    rows.append(dict(model=mname, **tt))
sig = pd.DataFrame(rows).set_index("model"); sig["p_t_holm"] = st.holm(sig.p_t.fillna(1).values); sig["p_wilc_holm"] = st.holm(sig.p_wilcoxon.fillna(1).values)
sig.to_csv(f"{R}/A_significance_vs_Castagna.csv"); print(sig[["mean_sq_err_diff", "p_t", "p_wilcoxon", "p_t_holm"]].round(4).to_string())
# Nadeau-Bengio corrected t on fold RMSE (best vs Ridge)
fa = ftab[ftab.model == best].set_index("fold").RMSE; fb = ftab[ftab.model == "Ridge"].set_index("fold").RMSE
tcr, pcr = st.corrected_resampled_t((fb - fa).values, int(0.8 * len(y)), int(0.2 * len(y)))
res["best_model"] = best; res["corrected_t_best_vs_ridge"] = [float(tcr), float(pcr)]
# GOF of residuals for best and baseline
gof = {m: st.gof_residuals(y - S["oof"][m]) for m in [best, "Ridge", "Castagna-mudrock (industry empirical)"]}
pd.DataFrame(gof).T.to_csv(f"{R}/A_gof_residuals.csv"); lb = {m: st.ljung_box(y - S["oof"][m]) for m in gof}; res["ljung_box"] = {m: list(map(float, v)) for m, v in lb.items()}
# bootstrap CI
res["rmse_ci"] = {m: list(map(float, st.boot_ci(y, S["oof"][m]))) for m in [best, "Ridge", "Castagna-mudrock (industry empirical)"]}
# OLS F-test
ols = st.regression_ftest(y, X); res["ols_F"] = [float(ols.fvalue), float(ols.f_pvalue), float(ols.rsquared), float(ols.rsquared_adj)]
pd.DataFrame({"coef": ols.params, "t": ols.tvalues, "p": ols.pvalues}, index=["const"] + feats).to_csv(f"{R}/A_ols_coefficients.csv")
# ---------- conformal on best ----------
alpha = 0.1; cp = []
for nm in list(dict.fromkeys([best, "Hybrid-Avg(ET,GB,RF)", "Hybrid-Stack", "Hybrid-Physics"])):
    for kind in ("abs", "adaptive"):
        reps = []
        for sd in range(10):
            f = ml.conformal_blocked if kind == "abs" else None
            l, h, q, ev = (ml.conformal_blocked(y, S["oof"][nm], depth, alpha, seed=sd) if kind == "abs" else ml.conformal_scale_adaptive(y, S["oof"][nm], depth, X, alpha, seed=sd))
            reps.append(ml.interval_report(y, l, h, ev, alpha))
        r = pd.DataFrame(reps); cp.append(dict(model=nm, method=kind, PICP_mean=r.PICP.mean(), PICP_sd=r.PICP.std(), width_mean=r.mean_width.mean(), frac_p_lt_05=(r.p_binom < 0.05).mean()))
pd.DataFrame(cp).to_csv(f"{R}/A_conformal.csv", index=False); print(pd.DataFrame(cp).round(3).to_string())
# ---------- deep nets (U-Net, FNO) ----------
if ml.torch_ok():
    from sklearn.preprocessing import StandardScaler
    for kind in ("UNet", "FNO"):
        ep = 25 if fast else 70; pred = np.full(len(y), np.nan); folds = ml.blocked_folds(depth, 5, buffer=10.0)
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr]); pred[te] = ml.fit_predict_net(kind, sc.transform(X[tr]), y[tr], sc.transform(X[te]), epochs=ep)
        S["oof"][kind + "1D"] = pred; mk = np.isfinite(pred); S["metrics"].loc[kind + "1D"] = pd.Series(st.metrics(y[mk], pred[mk], k=len(feats)))
        print(kind, S["metrics"].loc[kind + "1D", ["RMSE", "R2"]].round(3).to_dict())
    S["metrics"].to_csv(f"{R}/A_metrics_Spatial-blocked.csv")
# ---------- Enhancement: context features + nested tuning ----------
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
Xc = ml.context_features(A[feats]).values; folds = ml.blocked_folds(depth, 5, buffer=10.0); enh = {}
etp = dict(n_estimators=[150, 300], min_samples_leaf=[1, 2, 3, 5], max_features=[0.4, 0.6, 0.8, 1.0], max_depth=[None, 12, 20])
gbp = dict(n_estimators=[150, 300, 500], learning_rate=[0.02, 0.05, 0.1], max_depth=[2, 3, 4], subsample=[0.6, 0.8, 1.0], min_samples_leaf=[3, 10, 20])
for nm, est, pd_ in (("ExtraTrees+context+tuned", ExtraTreesRegressor(n_jobs=-1, random_state=0), etp), ("GradBoost+context+tuned", GradientBoostingRegressor(random_state=0), gbp)):
    oo, bp = ml.nested_tuned_oof(Xc, y, depth, est, pd_, folds, n_iter=8 if fast else 16); enh[nm] = oo; print(nm, st.metrics(y, oo, k=Xc.shape[1])["RMSE"].round(3), bp[0])
# simple untuned context-feature baseline for ablation
oo, _, _, _ = ml.run_cv(Xc, y, depth, {"ExtraTrees": ml.model_zoo(fast=fast)["ExtraTrees"], "Ridge": ml.model_zoo(fast=fast)["Ridge"], "GradBoost": ml.model_zoo(fast=fast)["GradBoost"]}, folds, hybrid_members=("Ridge", "ExtraTrees", "GradBoost"))
enh["ExtraTrees+context"] = oo["ExtraTrees"]; enh["Ridge+context"] = oo["Ridge"]; enh["Hybrid-Stack+context"] = oo["Hybrid-Stack"]
em = pd.DataFrame({k: st.metrics(y, v, k=Xc.shape[1]) for k, v in enh.items()}).T; em.to_csv(f"{R}/A_enhanced_metrics.csv"); print(em[["RMSE", "MAE", "R2", "Bias"]].round(3).to_string())
for k, v in enh.items(): S["oof"][k] = v
S["metrics"] = pd.concat([S["metrics"], em.loc[:, S["metrics"].columns]]); S["metrics"].to_csv(f"{R}/A_metrics_Spatial-blocked.csv")
bestE = em.RMSE.idxmin(); res["best_enhanced"] = bestE
# paired test: enhanced best vs best baseline model
tt = st.paired_tests(y - S["oof"][best], y - enh[bestE]); res["enh_vs_best_baseline"] = {k: float(v) for k, v in tt.items()}; res["enh_vs_castagna"] = {k: float(v) for k, v in st.paired_tests(y - prior, y - enh[bestE]).items()}
# ---------- Task B: porosity-proxy PHIND? (use density porosity from RHOB predicted from DT, GR) over full section ----------
fB = ["DTC_JN", "GR_JN"]; B = w[fB + ["RHOB"]].dropna(); xb, yb, db = B[fB].values, B.RHOB.values, B.index.values
mB = {k: v for k, v in ml.model_zoo(fast=fast).items() if k in ("Ridge", "RandomForest", "GradBoost", "MLP(32,32)")}
oofB, fidB, wB, _ = ml.run_cv(xb, yb, db, mB, ml.blocked_folds(db, 5, buffer=10.0), prior=petro.gardner_rho(petro.slow2vel(B.DTC_JN.values)))
oofB["Gardner (industry empirical)"] = petro.gardner_rho(petro.slow2vel(B.DTC_JN.values))
mt = pd.DataFrame({k: st.metrics(yb, v, k=2) for k, v in oofB.items()}).T; mt.to_csv(f"{R}/B_density_metrics.csv"); print("Task B (RHOB from DT+GR)"); print(mt[["RMSE", "MAE", "R2", "Bias"]].round(4).to_string())
# full-section density prediction with best B model
bestB = mt.drop(index="Gardner (industry empirical)").RMSE.idxmin(); res["bestB"] = bestB
# ---------- reserves illustration ----------
net = w[(w.VSH < 0.35) & (w.PHIND > 0.10)].dropna(subset=["PHIND", "SW"]); ntg = len(net) / max(len(w.dropna(subset=["PHIND"])), 1)
phi_mu, phi_sd = net.PHIND.mean(), net.PHIND.std(); sw_mu, sw_sd = net.SW.mean(), net.SW.std()
res["net"] = dict(n=int(len(net)), ntg=float(ntg), phi_mu=float(phi_mu), phi_sd=float(phi_sd), sw_mu=float(sw_mu), sw_sd=float(sw_sd))
# property uncertainty: well-only (sd of mean unknown between wells) vs hybrid-ML (prediction RMSE shrinks sd)
rm = S["metrics"].loc[best, "RMSE"]
sets = {"Well-only (field sd = logged variability)": (phi_sd, sw_sd), "Hybrid (residual sd from blocked CV)": (min(phi_sd, phi_sd * rm / sps.tstd(y)), min(sw_sd, sw_sd * rm / sps.tstd(y)))}
rr = {}
for k, (a, b) in sets.items():
    s = rv.mc_reserve(phi_mu, a, sw_mu, b, ntg, 0.08, 12.0, 2.0, 60.0, 8.0, 1.25, 0.05); rr[k] = rv.p_values(s) | {"URI": rv.uri(s)}
    np.save(f"{R}/mc_{k.split()[0]}.npy", s)
pd.DataFrame(rr).T.to_csv(f"{R}/C_reserves_illustrative.csv"); print(pd.DataFrame(rr).T.round(3).to_string())
json.dump(res, open(f"{R}/summary.json", "w"), indent=1, default=float)
import pickle; pickle.dump(dict(y=y, depth=depth, X=X, feats=feats, oof=S["oof"], fid=S["fid"], oofR=out["Random 5-fold"]["oof"], wts=S["wts"]), open(f"{R}/A_oof.pkl", "wb"))
print("done", round(time.time() - t0, 1), "s")
