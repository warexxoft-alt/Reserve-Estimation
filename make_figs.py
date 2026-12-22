import numpy as np, pandas as pd, pickle, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
from core import io as cio, petro, fits, libs, stats as st
os.makedirs("results/fig", exist_ok=True); plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25})
df, meta = cio.read_las("data/Soku_13las.las"); d = petro.enrich(df); w = d.loc[12795:13480.5]
cs = ["GR_JN", "DTC_JN", "DTS_JN", "RHOB", "TNPH", "RT", "PHIND", "SW"]; fig, ax = plt.subplots(1, 8, figsize=(12, 7), sharey=True)
for a, c in zip(ax, cs):
    a.plot(w[c], w.index, lw=.6); a.set_title(c, fontsize=8)
    if c == "RT": a.set_xscale("log")
ax[0].invert_yaxis(); ax[0].set_ylabel("MD (ft)"); plt.tight_layout(); plt.savefig("results/fig/f1_logs.png", dpi=170); plt.close()
mb = pd.read_csv("results/A_metrics_Spatial-blocked.csv", index_col=0); mr = pd.read_csv("results/A_metrics_Random.csv", index_col=0)
keep = ["Ridge", "RandomForest", "ExtraTrees", "GradBoost", "HistGB", "SVR", "MLP(32,32)", "GP(RBF)", "Hybrid-Stack", "Hybrid-Physics", "Hybrid-Avg(ET,GB,RF)", "Castagna-mudrock (industry empirical)"]
x = np.arange(len(keep)); fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(x - .2, mr.loc[keep, "RMSE"], .4, label="Random 5-fold"); ax.bar(x + .2, mb.loc[keep, "RMSE"], .4, label="Spatial-blocked 5-fold")
ax.set_xticks(x); ax.set_xticklabels([k.replace(" (industry empirical)", "\n(industry)") for k in keep], rotation=40, ha="right"); ax.set_ylabel("RMSE of DTS (µs/ft)"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig/f2_rmse.png", dpi=170); plt.close()
o = pickle.load(open("results/A_oof.pkl", "rb")); y, dep = o["y"], o["depth"]; p = o["oof"]["Hybrid-Avg(ET,GB,RF)"]; c = o["oof"]["Castagna-mudrock (industry empirical)"]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8)); ax[0].scatter(y, p, s=3, label="Hybrid-Avg"); ax[0].scatter(y, c, s=3, alpha=.4, label="Castagna"); lim = [y.min(), y.max()]; ax[0].plot(lim, lim, "k--"); ax[0].set_xlabel("observed DTS"); ax[0].set_ylabel("predicted"); ax[0].legend()
ax[1].plot(dep, y - p, lw=.6); ax[1].set_xlabel("MD (ft)"); ax[1].set_ylabel("residual"); import scipy.stats as ss; ss.probplot(y - p, plot=ax[2]); ax[2].set_title("Normal Q-Q"); plt.tight_layout(); plt.savefig("results/fig/f3_diag.png", dpi=170); plt.close()
cf = pd.read_csv("results/A_conformal.csv").drop_duplicates(["model", "method"]); fig, ax = plt.subplots(figsize=(7, 3.5)); lab = cf.model + "\n" + cf.method
ax.bar(range(len(cf)), cf.PICP_mean, yerr=cf.PICP_sd, capsize=3); ax.axhline(.9, color="r", ls="--", label="nominal 0.90"); ax.set_xticks(range(len(cf))); ax.set_xticklabels(lab, rotation=40, ha="right", fontsize=7); ax.set_ylim(.6, 1); ax.set_ylabel("PICP"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig/f4_conf.png", dpi=170); plt.close()
fig, ax = plt.subplots(figsize=(6.5, 4))
for k in ("Well-only", "Hybrid"):
    s = np.sort(np.load(f"results/mc_{k}.npy")); ax.plot(s, 100 * (1 - (np.arange(len(s)) + .5) / len(s)), label=k)
ax.set_xlabel("STOIIP (MMbbl), illustrative"); ax.set_ylabel("P(exceed) %"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig/f5_scurve.png", dpi=170); plt.close()
rp = libs.rockphysics_templates(); fig, ax = plt.subplots(figsize=(6.5, 4.5)); 
for m, g in rp.groupby("model"): ax.plot(g.AI, g.VpVs, label=m)
s = w.dropna(subset=["AI", "VPVS"]); sc = ax.scatter(s.AI, s.VPVS, c=s.PHIND, s=5, cmap="viridis"); plt.colorbar(sc, label="φ (N-D)"); ax.set_xlabel("AI (g/cc·m/s)"); ax.set_ylabel("Vp/Vs"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig/f6_rp.png", dpi=170); plt.close()
ok = w[["DTC_JN", "DTS_JN"]].dropna(); fd = fits.fit_all(ok.DTC_JN.values, ok.DTS_JN.values); fd.drop(columns="params").round(4).to_csv("results/D_fits_DTC_DTS.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4.5)); ax.scatter(ok.DTC_JN, ok.DTS_JN, s=3, alpha=.3); xs = np.linspace(ok.DTC_JN.min(), ok.DTC_JN.max(), 200)
for _, r in fd.head(4).iterrows(): ax.plot(xs, fits.FORMS[r.form][0](xs, *r.params), label=f"{r.form} (R²={r.R2:.3f})")
ax.set_xlabel("DTC"); ax.set_ylabel("DTS"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig/f7_fits.png", dpi=170); plt.close()
fig = plt.figure(figsize=(7, 5.5)); a3 = fig.add_subplot(111, projection="3d"); s = w.dropna(subset=["DTC_JN", "DTS_JN", "RHOB", "GR_JN", "PHIND"]).iloc[::3]
sc = a3.scatter(s.DTC_JN, s.DTS_JN, s.RHOB, c=s.GR_JN, s=(s.PHIND * 120) + 3, cmap="plasma"); plt.colorbar(sc, label="GR (colour = 4th D; size = φ, 5th D)"); a3.set_xlabel("DTC"); a3.set_ylabel("DTS"); a3.set_zlabel("RHOB"); plt.tight_layout(); plt.savefig("results/fig/f8_nd.png", dpi=170); plt.close()
print(fd.drop(columns="params").round(4).to_string())
