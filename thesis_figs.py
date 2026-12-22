"""Generates every numbered thesis figure (white, no grid, >=12 pt, 1.0 pt lines, 400 dpi) and table CSV for Chapter 4."""
import os, pickle, json, warnings, itertools, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from scipy import stats as sps
warnings.filterwarnings("ignore")
from core import io as cio, petro, fits, libs, stats as st, style
import sys; style.apply_mpl(); P = style.panel; R = "results2/"; F = "thesis/fig/"; T = "thesis/tab/"; os.makedirs(F, exist_ok=True); os.makedirs(T, exist_ok=True)
df, meta = cio.read_las("data/Soku_13las.las"); d = petro.enrich(df); d["LRT"] = np.log10(d.RT.clip(lower=.1)); w = d.loc[12795:13480.5]; pth = cio.read_pth("data/SOKU-013.pth")
C = plt.get_cmap("tab10").colors; BLK = "black"
def save(fig, name): fig.savefig(F + name + ".png", dpi=400, bbox_inches="tight"); plt.close(fig); print("saved", name)
def clean(ax): ax.grid(False)
# ---------- Fig 4.1 well logs
cs = [("GR_JN", "GR (gAPI)"), ("DTC_JN", "DTC (µs/ft)"), ("DTS_JN", "DTS (µs/ft)"), ("RHOB", "RHOB (g/cc)"), ("TNPH", "TNPH (v/v)"), ("RT", "RT (Ω·m)"), ("PHIND", "φ N–D (v/v)"), ("SW", "Sw (v/v)")]
fig, ax = plt.subplots(1, 8, figsize=(16, 9), sharey=True)
for k, (a, (c, lab)) in enumerate(zip(ax, cs)):
    a.plot(w[c], w.index, color=C[k % 10], lw=1.5); a.set_xlabel(lab, fontsize=14); P(a, "abcdefgh"[k], 0.0, 1.01)
    if c == "RT": a.set_xscale("log")
    a.xaxis.set_label_position("top"); a.xaxis.tick_top()
ax[0].invert_yaxis(); ax[0].set_ylabel("Measured depth (ft)"); save(fig, "Fig4_1_logs")
# ---------- Fig 4.2 QC / coverage / path
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5)); cov = (100 * df.notna().mean()).sort_values()
ax[0].barh(cov.index, cov.values, color="white", edgecolor=BLK, lw=1.5); ax[0].set_xlabel("Valid samples (%)"); P(ax[0], "a")
ax[1].plot(pth.x_m - pth.x_m.iloc[0], pth.y_m - pth.y_m.iloc[0], "-", color=BLK, lw=1.5); ax[1].set_xlabel("ΔEasting (m)"); ax[1].set_ylabel("ΔNorthing (m)"); ax[1].set_aspect("equal", "datalim"); P(ax[1], "b")
ax[2].plot(pth.md_b_ft, pth.z_m, "-", color=BLK, lw=1.5); ax[2].set_xlabel("MD (ft)"); ax[2].set_ylabel("z column (ms, two-way time)"); ax[2].invert_yaxis(); P(ax[2], "c"); save(fig, "Fig4_2_QC_path")
# ---------- Fig 4.3 petrophysics
fig, ax = plt.subplots(2, 2, figsize=(12, 10)); ax = ax.ravel()
ax[0].hist(w.VSH.dropna(), bins=40, color="white", edgecolor=BLK, lw=1.5); ax[0].set_xlabel("Vsh (Larionov)"); ax[0].set_ylabel("Count"); P(ax[0], "a")
s = w.dropna(subset=["PHIND", "SW"]); sc = ax[1].scatter(s.PHIND, s.SW, c=s.VSH, s=8, cmap="viridis", edgecolors="none"); plt.colorbar(sc, ax=ax[1], label="Vsh"); ax[1].set_xlabel("φ N–D"); ax[1].set_ylabel("Sw"); P(ax[1], "b")
sw = pd.read_csv(R + "S10_netpay_sweep.csv"); sub = sw[sw.sw == 0.65].pivot(index="vsh", columns="phi", values="NTG"); im = ax[2].imshow(sub.values, cmap="Greys", aspect="auto", origin="lower"); ax[2].set_xticks(range(len(sub.columns))); ax[2].set_xticklabels(sub.columns); ax[2].set_yticks(range(len(sub.index))); ax[2].set_yticklabels(sub.index)
for i in range(sub.shape[0]):
    for j in range(sub.shape[1]): ax[2].text(j, i, f"{sub.values[i,j]:.2f}", ha="center", va="center", color="white" if sub.values[i, j] > sub.values.mean() else "black", fontsize=14)
ax[2].set_xlabel("φ cutoff"); ax[2].set_ylabel("Vsh cutoff"); plt.colorbar(im, ax=ax[2], label="NTG (Sw<0.65)"); P(ax[2], "c")
s = w.dropna(subset=["AI", "VPVS"]); sc = ax[3].scatter(s.AI, s.VPVS, c=s.PHIND, s=8, cmap="plasma", edgecolors="none"); plt.colorbar(sc, ax=ax[3], label="φ N–D"); ax[3].set_xlabel("AI (g/cc·m/s)"); ax[3].set_ylabel("Vp/Vs"); P(ax[3], "d"); plt.tight_layout(); save(fig, "Fig4_3_petrophysics")
# ---------- Fig 4.4 rock-physics grid
rp = pd.read_csv(R + "S7_rockphysics_grid.csv"); fig, ax = plt.subplots(2, 2, figsize=(13, 10)); ax = ax.ravel(); ls = {"soft sand": "-", "stiff sand": "--", "constant cement": ":"}
for k, Sw in enumerate((0.2, 0.5, 0.8, 1.0)):
    for m, g in rp[(rp.Sw == Sw) & (rp.P == 20) & (rp.Cn == 8)].groupby("model"): ax[0].plot(g.phi, g.Vp, ls=ls[m], color=C[k], lw=1.5, label=f"{m}, Sw={Sw}" if m == "stiff sand" else None)
ax[0].set_xlabel("Porosity φ"); ax[0].set_ylabel("Vp (m/s)"); ax[0].legend(fontsize=14); P(ax[0], "a")
for m, g in rp[(rp.Sw == 0.8) & (rp.P == 20) & (rp.Cn == 8)].groupby("model"): ax[1].plot(g.AI, g.VpVs, ls=ls[m], color=BLK, lw=1.5, label=m)
s = w.dropna(subset=["AI", "VPVS"]); ax[1].scatter(s.AI, s.VPVS, s=6, c="0.6", edgecolors="none", label="Soku-13"); ax[1].set_xlabel("AI (g/cc·m/s)"); ax[1].set_ylabel("Vp/Vs"); ax[1].legend(fontsize=14); P(ax[1], "b")
for k, Pm in enumerate((10, 20, 40)): g = rp[(rp.Sw == 0.8) & (rp.P == Pm) & (rp.Cn == 8) & (rp.model == "soft sand")]; ax[2].plot(g.phi, g.Vp, color=C[k], lw=1.5, label=f"{Pm} MPa")
ax[2].set_xlabel("Porosity φ"); ax[2].set_ylabel("Vp, soft sand (m/s)"); ax[2].legend(fontsize=14); P(ax[2], "c")
for k, Cn in enumerate((6, 8, 10)): g = rp[(rp.Sw == 0.8) & (rp.P == 20) & (rp.Cn == Cn) & (rp.model == "soft sand")]; ax[3].plot(g.phi, g.Vp, color=C[k], lw=1.5, label=f"Cn={Cn}")
ax[3].set_xlabel("Porosity φ"); ax[3].set_ylabel("Vp, soft sand (m/s)"); ax[3].legend(fontsize=14); P(ax[3], "d"); plt.tight_layout(); save(fig, "Fig4_4_rockphysics")
# ---------- Fig 4.5 seismic
S8 = pickle.load(open(R + "S8_synth.pkl", "rb")); out = S8["out"]; vol = np.load(R + "S8_volume.npy"); tt = pickle.load(open(R + "S8_t.pkl", "rb")); zf = pd.read_csv(R + "S8_zfp.csv"); bk = pd.read_csv(R + "S8_backus.csv")
fig, ax = plt.subplots(2, 3, figsize=(16, 10)); ax = ax.ravel()
from core import seis
for k, f in enumerate(out): wv, tw = seis.ricker(f, 0.002, 128); ax[0].plot(tw * 1000, wv, color=C[k], lw=1.5, label=f"{f} Hz")
ax[0].set_xlabel("Time (ms)"); ax[0].set_ylabel("Amplitude"); ax[0].legend(fontsize=14); P(ax[0], "a")
for k, f in enumerate((20, 30, 50)): t, tr, rc = out[f]; ax[1].plot(tr / np.abs(tr).max() + 1.6 * k, t, color=C[k], lw=1.5)
ax[1].set_xlabel("Normalised amplitude (offset by wavelet)"); ax[1].set_ylabel("Two-way time in logged interval (s)"); ax[1].invert_yaxis(); P(ax[1], "b")
for k, f in enumerate(out): t, tr, rc = out[f]; fr, am = seis.spectrum(tr, 0.002); ax[2].plot(fr, am, color=C[k], lw=1.5, label=f"{f} Hz")
ax[2].set_xlim(0, 150); ax[2].set_xlabel("Frequency (Hz)"); ax[2].set_ylabel("Normalised amplitude"); ax[2].legend(fontsize=14); P(ax[2], "c")
sl = vol[12]; a_ = np.percentile(np.abs(sl), 99); ax[3].imshow(sl.T, aspect="auto", cmap="Greys", vmin=-a_, vmax=a_, extent=[0, sl.shape[0], tt[-1], tt[0]]); ax[3].set_xlabel("Crossline"); ax[3].set_ylabel("TWT in logged interval (s)"); P(ax[3], "d")
ok = zf.dropna(subset=["ratio"]); ax[4].plot(ok.bits, 32 / ok.bits, "o-", color=BLK, mfc="white", lw=1.5); ax[4].set_xlabel("ZFP bits per voxel"); ax[4].set_ylabel("Nominal compression ratio (32/bits)", color=BLK); a2 = ax[4].twinx(); a2.plot(ok.bits, ok.snr_db, "s--", color=C[3], mfc="white", lw=1.5); a2.set_ylabel("SNR (dB)", color=C[3]); P(ax[4], "e")
ax[5].plot(bk.thickness_ft, bk.AI_backus, "o-", color=BLK, mfc="white", lw=1.5, label="Backus AI"); ax[5].plot(bk.thickness_ft, bk.AI_arith, "s--", color=C[3], mfc="white", lw=1.5, label="Arithmetic AI"); ax[5].set_xlabel("Averaging block thickness (ft)"); ax[5].set_ylabel("Mean AI (g/cc·m/s)"); ax[5].legend(fontsize=14); P(ax[5], "f"); plt.tight_layout(); save(fig, "Fig4_5_seismic")
# ---------- ML results
s1 = pd.read_csv(R + "S1_scheme_k_buffer.csv"); rep = pd.read_csv(R + "S3_repeated_blocked.csv"); keep = pickle.load(open(R + "S1_oof.pkl", "rb")); oofB, wtsB = keep[("Blocked", 5, 10)]; REF = "Castagna (industry)"
y = pickle.load(open("results/A_oof.pkl", "rb"))["y"]; depth = pickle.load(open("results/A_oof.pkl", "rb"))["depth"]
order = ["Castagna (industry)", "Ridge", "SVR", "MLP(32,32)", "HistGB", "GP(RBF)", "Hybrid-Stack", "Hybrid-Physics", "RandomForest", "GradBoost", "ExtraTrees", "Hybrid-Avg"]
b = s1[(s1.scheme == "Blocked") & (s1.k == 5) & (s1.buffer == 10)].set_index("model"); r = s1[(s1.scheme == "Random") & (s1.k == 5)].set_index("model"); order = [o for o in order if o in b.index]
sd = rep.groupby(["model", "rep"]).RMSE.mean().groupby("model").std()
fig, ax = plt.subplots(1, 3, figsize=(17, 6)); xs = np.arange(len(order))
ax[0].bar(xs - .2, r.loc[order, "RMSE"], .4, color="white", edgecolor=BLK, lw=1.5, label="Random 5-fold"); ax[0].bar(xs + .2, b.loc[order, "RMSE"], .4, color="0.6", edgecolor=BLK, lw=1.5, label="Blocked 5-fold", yerr=sd.reindex(order).values, capsize=3); ax[0].set_xticks(xs); ax[0].set_xticklabels(order, rotation=60, ha="right"); ax[0].set_ylabel("RMSE (µs/ft)"); ax[0].legend(fontsize=14); P(ax[0], "a")
ax[1].bar(xs - .2, r.loc[order, "R2"], .4, color="white", edgecolor=BLK, lw=1.5); ax[1].bar(xs + .2, b.loc[order, "R2"], .4, color="0.6", edgecolor=BLK, lw=1.5); ax[1].set_ylim(.8, 1.0); ax[1].set_xticks(xs); ax[1].set_xticklabels(order, rotation=60, ha="right"); ax[1].set_ylabel("R²"); P(ax[1], "b")
ax[2].bar(xs, b.loc[order, "Bias"], .6, color="white", edgecolor=BLK, lw=1.5); ax[2].axhline(0, color=BLK, lw=1.5); ax[2].set_xticks(xs); ax[2].set_xticklabels(order, rotation=60, ha="right"); ax[2].set_ylabel("Mean bias, p − y (µs/ft)"); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_6_accuracy")
# sensitivity to k and buffer
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5)); mods = ["Ridge", "RandomForest", "ExtraTrees", "Hybrid-Avg"]
for i, m in enumerate(mods):
    rr = s1[(s1.scheme == "Random") & (s1.model == m)].sort_values("k"); bb = s1[(s1.scheme == "Blocked") & (s1.buffer == 10) & (s1.model == m)].sort_values("k")
    ax[0].plot(rr.k, rr.RMSE, "o--", color=C[i], mfc="white", lw=1.5); ax[0].plot(bb.k, bb.RMSE, "s-", color=C[i], lw=1.5, label=m)
ax[0].set_xlabel("k (folds)"); ax[0].set_ylabel("RMSE (µs/ft)"); ax[0].legend(fontsize=14, title="solid = blocked, dashed = random", title_fontsize=14); P(ax[0], "a")
for i, m in enumerate(mods):
    bb = s1[(s1.scheme == "Blocked") & (s1.k == 5) & (s1.model == m)].sort_values("buffer"); ax[1].plot(bb.buffer, bb.RMSE, "s-", color=C[i], lw=1.5, label=m)
ax[1].set_xlabel("Buffer around test blocks (ft)"); ax[1].set_ylabel("RMSE (µs/ft)"); ax[1].legend(fontsize=14); P(ax[1], "b")
gap = []; 
for m in order:
    rv = s1[(s1.scheme == "Random") & (s1.k == 5) & (s1.model == m)].RMSE.values[0]; bv = s1[(s1.scheme == "Blocked") & (s1.k == 5) & (s1.buffer == 10) & (s1.model == m)].RMSE.values[0]; gap.append(100 * (bv - rv) / rv)
ax[2].barh(order, gap, color="white", edgecolor=BLK, lw=1.5); ax[2].set_xlabel("Optimism of random CV: (blocked − random)/random RMSE (%)"); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_7_validation")
# repeated blocked: boxplots + mean ranks
mat = rep.groupby(["rep", "model"]).RMSE.mean().unstack(); mat = mat[order]; fig, ax = plt.subplots(1, 2, figsize=(15, 6))
bp = ax[0].boxplot([mat[m] for m in order], tick_labels=order, patch_artist=True, medianprops=dict(color=BLK)); [p.set(facecolor="white", edgecolor=BLK, linewidth=1.5) for p in bp["boxes"]]; ax[0].set_xticklabels(order, rotation=60, ha="right"); ax[0].set_ylabel("Mean fold RMSE per repetition (µs/ft)"); P(ax[0], "a")
rk = mat.rank(axis=1).mean().sort_values(); ax[1].barh(rk.index, rk.values, color="white", edgecolor=BLK, lw=1.5); ax[1].set_xlabel("Mean rank over 10 repetitions (1 = best)"); P(ax[1], "b"); plt.tight_layout(); save(fig, "Fig4_8_repeated")
fr = sps.friedmanchisquare(*[mat[m].values for m in order]); json.dump(dict(chi2=float(fr.statistic), p=float(fr.pvalue), k=len(order), n=len(mat)), open(T + "friedman.json", "w"))
hol = []; 
for m in order:
    if m != "Hybrid-Avg": 
        a_, b_ = mat[m].values, mat["Hybrid-Avg"].values
        try: pw = sps.wilcoxon(a_, b_).pvalue
        except Exception: pw = np.nan
        t, pt = sps.ttest_rel(a_, b_); hol.append(dict(model=m, mean_RMSE=a_.mean(), diff_vs_HybridAvg=(a_ - b_).mean(), t=t, p_t=pt, p_wilcoxon=pw, wins_HybridAvg=int((b_ < a_).sum())))
hol = pd.DataFrame(hol); hol["p_t_holm"] = st.holm(hol.p_t.fillna(1).values); hol["p_w_holm"] = st.holm(hol.p_wilcoxon.fillna(1).values); hol.to_csv(T + "T_repeated_tests.csv", index=False); mat.describe().T.to_csv(T + "T_repeated_summary.csv")
# predicted vs observed, residuals
fig, ax = plt.subplots(2, 3, figsize=(16, 10)); ax = ax.ravel(); show = ["Castagna (industry)", "Ridge", "RandomForest", "ExtraTrees", "Hybrid-Avg"]
for k, m in enumerate(show[:4]): ax[k].scatter(y, oofB[m], s=6, color="0.35", edgecolors="none"); lim = [y.min(), y.max()]; ax[k].plot(lim, lim, color=BLK, lw=1.5); ax[k].set_title(m, fontsize=14); ax[k].set_xlabel("Observed DTS (µs/ft)"); ax[k].set_ylabel("Predicted DTS (µs/ft)"); P(ax[k], "abcd"[k])
for k, m in enumerate(["Castagna (industry)", "Hybrid-Avg"]): ax[4].plot(depth, y - oofB[m], lw=1.5, color=[C[3], BLK][k], label=m)
ax[4].set_xlabel("MD (ft)"); ax[4].set_ylabel("Residual, y − ŷ (µs/ft)"); ax[4].legend(fontsize=14); P(ax[4], "e")
ax[5].plot(depth, y, color=BLK, lw=1.5, label="Observed"); ax[5].plot(depth, oofB["Hybrid-Avg"], color=C[0], lw=1.5, label="Hybrid-Avg (out-of-block)"); ax[5].set_xlabel("MD (ft)"); ax[5].set_ylabel("DTS (µs/ft)"); ax[5].legend(fontsize=14); P(ax[5], "f"); plt.tight_layout(); save(fig, "Fig4_9_pred_obs")
# diagnostics
res = y - oofB["Hybrid-Avg"]; fig, ax = plt.subplots(2, 2, figsize=(12, 10)); ax = ax.ravel()
ax[0].hist(res, bins=40, density=True, color="white", edgecolor=BLK, lw=1.5); xs_ = np.linspace(res.min(), res.max(), 200); ax[0].plot(xs_, sps.norm.pdf(xs_, res.mean(), res.std()), color=C[3], lw=1.5); ax[0].set_xlabel("Residual (µs/ft)"); ax[0].set_ylabel("Density"); P(ax[0], "a")
(osm, osr), (sl_, ic, rr_) = sps.probplot(res, dist="norm"); ax[1].plot(osm, osr, "o", ms=3, color="0.35"); ax[1].plot(osm, sl_ * osm + ic, color=BLK, lw=1.5); ax[1].set_xlabel("Theoretical quantiles"); ax[1].set_ylabel("Ordered residuals"); P(ax[1], "b")
lags = np.arange(1, 61); ac = [np.corrcoef(res[:-l], res[l:])[0, 1] for l in lags]; ax[2].vlines(lags, 0, ac, color=BLK, lw=1.5); ax[2].axhline(1.96 / np.sqrt(len(res)), color=C[3], lw=1.5, ls="--"); ax[2].axhline(-1.96 / np.sqrt(len(res)), color=C[3], lw=1.5, ls="--"); ax[2].set_xlabel("Lag (samples, 0.5 ft)"); ax[2].set_ylabel("Autocorrelation"); P(ax[2], "c")
ax[3].scatter(oofB["Hybrid-Avg"], res, s=6, color="0.35", edgecolors="none"); ax[3].axhline(0, color=BLK, lw=1.5); ax[3].set_xlabel("Fitted DTS (µs/ft)"); ax[3].set_ylabel("Residual (µs/ft)"); P(ax[3], "d"); plt.tight_layout(); save(fig, "Fig4_10_diagnostics")
# importance / ablation
ab = pd.read_csv(R + "S3_ablation.csv"); pi = pd.read_csv(R + "S3_perm_importance.csv"); fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ax[0].barh(pi.feature, pi.dRMSE_mean, xerr=pi.dRMSE_sd, color="white", edgecolor=BLK, lw=1.5, capsize=3); ax[0].set_xlabel("Increase in blocked RMSE after permutation (µs/ft)"); P(ax[0], "a")
ax[1].barh(ab.removed, ab.RMSE, color="white", edgecolor=BLK, lw=1.5); ax[1].set_xlabel("Blocked RMSE with feature removed (µs/ft)"); P(ax[1], "b"); plt.tight_layout(); save(fig, "Fig4_11_importance")
# learning curve + deep nets
lc = pd.read_csv(R + "S4_learning_curve.csv"); dn = pd.read_csv(R + "S4_deepnets_epochs.csv"); fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
for i, (m, g) in enumerate(lc.groupby("model")): ax[0].plot(g.n_train, g.RMSE, "o-", color=C[i], mfc="white", lw=1.5, label=m)
ax[0].set_xlabel("Training samples per fold"); ax[0].set_ylabel("Blocked RMSE (µs/ft)"); ax[0].legend(fontsize=14); P(ax[0], "a")
for i, (m, g) in enumerate(dn.groupby("net")): ax[1].plot(g.epochs, g.RMSE, "s-", color=C[i], lw=1.5, label=m)
ax[1].axhline(b.loc["ExtraTrees", "RMSE"], color=BLK, ls="--", lw=1.5, label="ExtraTrees"); ax[1].set_xlabel("Training epochs"); ax[1].set_ylabel("Blocked RMSE (µs/ft)"); ax[1].legend(fontsize=14); P(ax[1], "b")
for i, (m, g) in enumerate(dn.groupby("net")): ax[2].plot(g.epochs, g.secs, "s-", color=C[i], lw=1.5, label=m)
ax[2].set_xlabel("Training epochs"); ax[2].set_ylabel("Wall time for 5 folds (s)"); ax[2].legend(fontsize=14); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_12_learning")
# Task B
s2 = pd.read_csv(R + "S2_density.csv"); ob = pickle.load(open(R + "S2_oof.pkl", "rb")); fig, ax = plt.subplots(1, 3, figsize=(16, 5.5)); mB = ["Gardner (industry)", "Ridge", "MLP(32,32)", "RandomForest", "GradBoost", "Hybrid-Stack", "Hybrid-Physics", "Hybrid-Avg"]; mB = [m for m in mB if m in set(s2.model)]
sb = s2[s2.scheme == "Blocked"].set_index("model"); sr = s2[s2.scheme == "Random"].set_index("model"); xs = np.arange(len(mB)); ax[0].bar(xs - .2, sr.loc[mB, "RMSE"], .4, color="white", edgecolor=BLK, lw=1.5, label="Random"); ax[0].bar(xs + .2, sb.loc[mB, "RMSE"], .4, color="0.6", edgecolor=BLK, lw=1.5, label="Blocked"); ax[0].set_xticks(xs); ax[0].set_xticklabels(mB, rotation=60, ha="right"); ax[0].set_ylabel("RMSE of RHOB (g/cc)"); ax[0].legend(fontsize=14); P(ax[0], "a")
ax[1].scatter(ob["y"], ob["oof"]["Hybrid-Avg"], s=6, color="0.35", edgecolors="none"); lim = [ob["y"].min(), ob["y"].max()]; ax[1].plot(lim, lim, color=BLK, lw=1.5); ax[1].set_xlabel("Observed RHOB (g/cc)"); ax[1].set_ylabel("Predicted (Hybrid-Avg)"); P(ax[1], "b")
ax[2].scatter(ob["y"], ob["oof"]["Gardner (industry)"], s=6, color="0.35", edgecolors="none"); ax[2].plot(lim, lim, color=BLK, lw=1.5); ax[2].set_xlabel("Observed RHOB (g/cc)"); ax[2].set_ylabel("Predicted (Gardner)"); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_13_density")
# conformal
cf = pd.read_csv(R + "S5_conformal.csv"); fig, ax = plt.subplots(2, 2, figsize=(13, 10)); ax = ax.ravel(); c10 = cf[cf.n_blocks == 10]
for i, kind in enumerate(("abs", "adaptive")): g = c10[c10.method == kind]; ax[0].errorbar(1 - g.alpha, g.PICP, yerr=g.PICP_sd, fmt="o-", color=C[i], mfc="white", lw=1.5, capsize=3, label=kind)
ax[0].plot([.65, 1], [.65, 1], color=BLK, lw=1.5, ls="--"); ax[0].set_xlabel("Nominal coverage 1 − α"); ax[0].set_ylabel("Empirical PICP"); ax[0].legend(fontsize=14); P(ax[0], "a")
for i, kind in enumerate(("abs", "adaptive")): g = c10[c10.method == kind]; ax[1].plot(1 - g.alpha, g.width, "o-", color=C[i], mfc="white", lw=1.5, label=kind)
ax[1].set_xlabel("Nominal coverage 1 − α"); ax[1].set_ylabel("Mean interval width (µs/ft)"); ax[1].legend(fontsize=14); P(ax[1], "b")
g1 = cf[cf.alpha == 0.1]
for i, kind in enumerate(("abs", "adaptive")): g = g1[g1.method == kind].sort_values("n_blocks"); ax[2].errorbar(g.n_blocks, g.PICP, yerr=g.PICP_sd, fmt="s-", color=C[i], mfc="white", lw=1.5, capsize=3, label=kind)
ax[2].axhline(.9, color=BLK, ls="--", lw=1.5); ax[2].set_xlabel("Number of depth blocks"); ax[2].set_ylabel("PICP at α = 0.10"); ax[2].legend(fontsize=14); P(ax[2], "c")
from core import ml; Xc = pickle.load(open("results/A_oof.pkl", "rb"))["X"]; l, h, q, ev = ml.conformal_scale_adaptive(y, oofB["Hybrid-Avg"], depth, Xc, 0.1, seed=0)
ax[3].fill_between(depth, l, h, where=ev, interpolate=False, color="0.8", lw=0, label="90% interval"); ax[3].plot(depth, y, color=BLK, lw=1.5, label="Observed"); ax[3].set_xlabel("MD (ft)"); ax[3].set_ylabel("DTS (µs/ft)"); ax[3].legend(fontsize=14); P(ax[3], "d"); plt.tight_layout(); save(fig, "Fig4_14_conformal")
# reserves
rs = pd.read_csv(R + "S6_reserve_scenarios.csv"); sob = pd.read_csv(R + "S6_sobol_first_order.csv"); tor = pd.read_csv(R + "S6_tornado_uri.csv"); fig, ax = plt.subplots(2, 2, figsize=(13, 10)); ax = ax.ravel()
from core import reserves as rv
dd = petro.enrich(df).loc[12795:13480.5]; net = dd[(dd.VSH < .35) & (dd.PHIND > .10)].dropna(subset=["PHIND", "SW"]); ntg = len(net) / dd.PHIND.notna().sum()
for i, (lab, shr) in enumerate((("Well-only", 1.0), ("Hybrid (σ × 0.45)", 0.45))): s = np.sort(rv.mc_reserve(net.PHIND.mean(), net.PHIND.std() * shr, net.SW.mean(), net.SW.std() * shr, ntg, .08, 12, 1.8, 60, 7.8, 1.25, .05, 20000, 0)); ax[0].plot(s, 100 * (1 - (np.arange(len(s)) + .5) / len(s)), color=C[i], lw=1.5, label=lab)
ax[0].set_xlabel("STOIIP (MMbbl)"); ax[0].set_ylabel("Probability of exceedance (%)"); ax[0].legend(fontsize=14); P(ax[0], "a")
pv = rs[(rs.Rw == 0.05) & (rs.shrink == 1.0)].pivot(index="vsh_cut", columns="phi_cut", values="P50"); im = ax[1].imshow(pv.values, cmap="Greys", origin="lower", aspect="auto"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(pv.columns); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(pv.index)
for i in range(3):
    for j in range(3): ax[1].text(j, i, f"{pv.values[i,j]:.0f}", ha="center", va="center", color="white" if pv.values[i, j] > pv.values.mean() else "black", fontsize=14)
plt.colorbar(im, ax=ax[1], label="P50 STOIIP (MMbbl)"); ax[1].set_xlabel("φ cutoff"); ax[1].set_ylabel("Vsh cutoff"); P(ax[1], "b")
for i, shr in enumerate((1.0, 0.45)): g = rs[(rs.shrink == shr) & (rs.vsh_cut == .35) & (rs.phi_cut == .10)].sort_values("Rw"); ax[2].plot(g.Rw, g.URI, "o-", color=C[i], mfc="white", lw=1.5, label=f"σ × {shr}")
ax[2].set_xlabel("Rw (Ω·m)"); ax[2].set_ylabel("URI = (P10 − P90)/P50"); ax[2].legend(fontsize=14); P(ax[2], "c")
sob = sob.sort_values("S1"); ax[3].barh(sob.input, sob.S1, color="white", edgecolor=BLK, lw=1.5); ax[3].set_xlabel("First-order variance share S₁ of STOIIP"); P(ax[3], "d"); plt.tight_layout(); save(fig, "Fig4_15_reserves")
# fits
ft = pd.read_csv(R + "S9_fits.csv"); pairs = [("DTC_JN", "DTS_JN"), ("DTC_JN", "RHOB"), ("TNPH", "RHOB"), ("LRT", "SW")]; fig, ax = plt.subplots(2, 2, figsize=(13, 10)); ax = ax.ravel(); w2 = w.copy()
for k, (xv, yv) in enumerate(pairs):
    fd = pickle.load(open(R + f"S9_{xv}_{yv}.pkl", "rb")); ok = w2[[xv, yv]].dropna(); ax[k].scatter(ok[xv], ok[yv], s=5, color="0.7", edgecolors="none"); xs_ = np.linspace(ok[xv].min(), ok[xv].max(), 200)
    for i, (_, rr_) in enumerate(fd.head(3).iterrows()): ax[k].plot(xs_, fits.FORMS[rr_.form][0](xs_, *rr_.params), color=C[i], lw=1.5, label=f"{rr_.form} (R²={rr_.R2:.2f})")
    ax[k].set_xlabel(xv.replace("_JN", "").replace("LRT", "log10 RT")); ax[k].set_ylabel(yv.replace("_JN", "")); ax[k].legend(fontsize=14); P(ax[k], "abcd"[k])
plt.tight_layout(); save(fig, "Fig4_16_fits")
# variogram, kriging
vg = pickle.load(open(R + "S10_vario.pkl", "rb")); kg = pickle.load(open(R + "S10_krige.pkl", "rb")); fig, ax = plt.subplots(1, 2, figsize=(14, 5.5)); ax[0].plot(vg["h"], vg["g"], "o", color=BLK, mfc="white"); hx = np.linspace(0, vg["h"].max(), 100)
ax[0].plot(hx, vg["nug"] + (vg["var"]) * (1 - np.exp(-hx / vg["len"])), color=C[3], lw=1.5); ax[0].set_xlabel("Lag (ft)"); ax[0].set_ylabel("Semivariance of φ N–D"); P(ax[0], "a")
sd_ = np.sqrt(kg["var"]); ax[1].fill_between(kg["grid"], kg["f"] - 2 * sd_, kg["f"] + 2 * sd_, color="0.8", lw=0); ax[1].plot(kg["grid"], kg["f"], color=BLK, lw=1.5); ax[1].set_xlabel("MD (ft)"); ax[1].set_ylabel("Kriged φ N–D (±2σ)"); P(ax[1], "b"); plt.tight_layout(); save(fig, "Fig4_17_variogram")
# GRV and PVT
top = np.load(R + "S10_top.npy"); grv = pd.read_csv(R + "S10_grv.csv"); pvt = pd.read_csv(R + "S10_gas_pvt.csv"); fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); im = ax[0].imshow(top, cmap="Greys_r", origin="lower"); plt.colorbar(im, ax=ax[0], label="Top depth (m)"); ax[0].set_xlabel("Column (100 m)"); ax[0].set_ylabel("Row (100 m)"); P(ax[0], "a")
ax[1].plot(grv.contact, grv.GRV_Mm3, "o-", color=BLK, mfc="white", lw=1.5); ax[1].set_xlabel("Contact depth (m)"); ax[1].set_ylabel("GRV (10⁶ m³)"); P(ax[1], "b")
for i, (T_, g) in enumerate(pvt.groupby("T_C")): ax[2].plot(g.P_bara, g.Bg, "o-", color=C[i], mfc="white", lw=1.5, label=f"{T_} °C")
ax[2].set_xlabel("Pressure (bara)"); ax[2].set_ylabel("Bg (rm³/sm³)"); ax[2].legend(fontsize=14); P(ax[2], "c"); plt.tight_layout(); save(fig, "Fig4_18_grv_pvt")
# N-D
fig = plt.figure(figsize=(26, 16)); a1 = fig.add_subplot(2, 3, 1, projection="3d"); s = w.dropna(subset=["DTC_JN", "DTS_JN", "RHOB", "GR_JN", "PHIND"]).iloc[::3]; sc = a1.scatter(s.DTC_JN, s.DTS_JN, s.RHOB, c=s.GR_JN, s=s.PHIND * 150 + 4, cmap="plasma", edgecolors="none"); a1.set_xlabel("DTC"); a1.set_ylabel("DTS"); a1.set_zlabel("RHOB"); a1.grid(False); a1.xaxis.pane.fill = False; a1.yaxis.pane.fill = False; a1.zaxis.pane.fill = False; fig.colorbar(sc, ax=a1, shrink=.55, pad=.2, label="GR (gAPI)"); a1.set_box_aspect(None, zoom=1.15); a1.set_xlabel("DTC (µs/ft)", labelpad=8); a1.set_ylabel("DTS (µs/ft)", labelpad=8); a1.set_zlabel("RHOB (g/cc)", labelpad=6); a1.text2D(-.05, 1.0, "(a)", transform=a1.transAxes, fontsize=15, fontweight="bold")
a2 = fig.add_subplot(2, 3, 2); cols = ["GR_JN", "DTC_JN", "DTS_JN", "RHOB", "TNPH", "LRT", "PHIND", "SW"]; z = (w[cols].dropna() - w[cols].dropna().min()) / (w[cols].dropna().max() - w[cols].dropna().min()); zs = z.iloc[::10]; col = plt.cm.viridis((w.loc[zs.index, "PHIND"] - w.PHIND.min()) / (w.PHIND.max() - w.PHIND.min()))
for (i_, row), c_ in zip(zs.iterrows(), col): a2.plot(range(len(cols)), row.values, color=c_, lw=1.5, alpha=.6)
a2.set_xticks(range(len(cols))); a2.set_xticklabels([c.replace("_JN", "") for c in cols], rotation=45, ha="right"); a2.set_ylabel("Min–max scaled value"); P(a2, "b")
a3 = fig.add_subplot(2, 3, 3); cm = w[cols].corr(); im = a3.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); a3.set_xticks(range(len(cols))); a3.set_yticks(range(len(cols))); a3.set_xticklabels([c.replace("_JN", "") for c in cols], rotation=45, ha="right"); a3.set_yticklabels([c.replace("_JN", "") for c in cols])
for i in range(len(cols)):
    for j in range(len(cols)): a3.text(j, i, f"{cm.values[i,j]:.1f}", ha="center", va="center", fontsize=14, color="black")
fig.colorbar(im, ax=a3, shrink=.7, label="Pearson r"); P(a3, "c")
a4 = fig.add_subplot(2, 3, 4); s = w.dropna(subset=["DTC_JN", "DTS_JN", "GR_JN", "PHIND", "RHOB"]); s["dep_bin"] = pd.qcut(s.index.values, 4, labels=False); mk = ["o", "s", "^", "D"]
for q in range(4): g = s[s.dep_bin == q]; a4.scatter(g.DTC_JN, g.DTS_JN, c=g.GR_JN, s=g.PHIND * 100 + 3, marker=mk[q], cmap="plasma", edgecolors="none", label=f"depth quartile {q+1}", vmin=s.GR_JN.min(), vmax=s.GR_JN.max())
a4.set_xlabel("DTC"); a4.set_ylabel("DTS"); a4.legend(fontsize=14, markerscale=.8); P(a4, "d")
a5 = fig.add_subplot(2, 3, 5, projection="polar"); sc_ = b.loc[["Ridge", "RandomForest", "ExtraTrees", "Hybrid-Avg", "Castagna (industry)"]]; met = ["RMSE", "MAE", "R2", "CCC"]; ang = np.linspace(0, 2 * np.pi, len(met), endpoint=False).tolist(); ang += ang[:1]
for i, (m, rr_) in enumerate(sc_.iterrows()):
    v = []
    for c in met: col_ = b.loc[order, c]; v.append((col_.max() - rr_[c]) / np.ptp(col_) if c in ("RMSE", "MAE") else (rr_[c] - col_.min()) / np.ptp(col_))
    a5.plot(ang, v + v[:1], color=C[i], lw=1.5, label=m)
a5.set_xticks(ang[:-1]); a5.set_xticklabels(met); a5.set_yticklabels([]); a5.grid(False); a5.legend(fontsize=14, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2); a5.text(-.1, 1.12, "(e)", transform=a5.transAxes, fontsize=15, fontweight="bold")
a6 = fig.add_subplot(2, 3, 6); s = w.dropna(subset=["VP", "VS", "RHOB", "SW"]); sc = a6.scatter(s.VP, s.VS, c=s.SW, s=8, cmap="coolwarm", edgecolors="none"); fig.colorbar(sc, ax=a6, label="Sw"); a6.set_xlabel("Vp (m/s)"); a6.set_ylabel("Vs (m/s)"); P(a6, "f"); plt.tight_layout(w_pad=4, h_pad=3); save(fig, "Fig4_19_ND")
print("figures done")
