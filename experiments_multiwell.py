"""Multi-well extension: LOWO density with Gardner/Ridge/ET/GP/Bayes/MAPIE; per-well coverage, effect sizes. Outputs to results3/."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import io as cio, petro, multiwell as M, uq
from sklearn.ensemble import ExtraTreesRegressor; from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12, "axes.linewidth": 1.0, "lines.linewidth": 1.0, "axes.grid": False, "figure.facecolor": "white", "savefig.dpi": 400, "font.family": "serif"})
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(here, "results3"); os.makedirs(out, exist_ok=True)
df, meta = cio.read_las(os.path.join(here, "data", "Soku_13las.las")); d = petro.enrich(df); W, H = M.load_bundle(os.path.join(here, "data")); T = M.density_table(W, True, soku13=d)
feats = ["DT", "GR_n"]; rows = []; preds = {}
for te in T.well.unique():
    tr = T[T.well != te].iloc[::3]; X = T[T.well == te].iloc[::2]; Xtr, ytr, Xte, yte = tr[feats].values, tr.RHOB.values, X[feats].values, X.RHOB.values; dep = X.depth.values
    def add(nm, mu, lo=None, hi=None):
        e = mu - yte; r = dict(held_out=te, method=nm, n=len(yte), RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(abs(e)), bias=e.mean(), R2=1 - (e**2).sum() / ((yte - yte.mean())**2).sum())
        if lo is not None: r.update(PICP90=np.mean((yte >= lo) & (yte <= hi)), width=np.mean(hi - lo))
        rows.append(r); preds[(te, nm)] = (dep, mu, yte)
    add("Gardner", 0.23 * (1e6 / X.DT.values) ** 0.25)
    rg = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xtr, ytr); add("Ridge", rg.predict(Xte))
    k = len(Xtr) // 2; p, lo, hi = uq.mapie_intervals(ExtraTreesRegressor(150, min_samples_leaf=5, n_jobs=-1, random_state=0), Xtr[:k], ytr[:k], Xtr[k:], ytr[k:], Xte, 0.1); add("ExtraTrees+MAPIE", p, lo, hi)
    mu, sd = uq.gp_gpytorch(Xtr[::2], ytr[::2], Xte, 80, 0); add("GP (gpytorch)", mu, mu - 1.645 * sd, mu + 1.645 * sd)
    r = uq.bayes_linear_pymc(Xtr[::3], ytr[::3], Xte, 300, 300, 2, 0); add("Bayes-linear (PyMC)", r[0], r[0] - 1.645 * r[1], r[0] + 1.645 * r[1])
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "LOWO_probabilistic.csv"), index=False); print(R.round(4).to_string())
piv = R.pivot(index="held_out", columns="method", values="RMSE"); print(piv.round(4)); piv.to_csv(os.path.join(out, "LOWO_RMSE_matrix.csv"))
cov = R.dropna(subset=["PICP90"]).groupby("method")[["PICP90", "width"]].mean(); print(cov.round(3)); cov.to_csv(os.path.join(out, "coverage_mean.csv"))
fig, ax = plt.subplots(1, 3, figsize=(20, 5.6)); wells = list(piv.index); w = 0.14
for i, m in enumerate(piv.columns): ax[0].bar(np.arange(len(wells)) + i * w, piv[m], w, label=m, edgecolor="k", linewidth=1.5)
ax[0].set_xticks(np.arange(len(wells)) + 2 * w); ax[0].set_xticklabels(wells); ax[0].set_ylabel("Held-out RMSE (g/cc)"); ax[0].legend(frameon=False, fontsize=11); ax[0].set_title("(a) Leave-one-well-out RMSE")
pc = R.dropna(subset=["PICP90"]); 
for m, g in pc.groupby("method"): ax[1].plot(g.held_out, g.PICP90, "o-", label=m)
ax[1].axhline(0.9, color="k", ls="--"); ax[1].set_ylabel("PICP at nominal 90 %"); ax[1].set_title("(b) Interval coverage"); ax[1].legend(frameon=False, fontsize=11); ax[1].set_ylim(0, 1.02)
dep, mu, y = preds[("SOKU-26", "GP (gpytorch)")]; o = np.argsort(dep); ax[2].plot(y[o], dep[o], "k", label="measured"); ax[2].plot(mu[o], dep[o], "r", label="GP LOWO"); ax[2].invert_yaxis(); ax[2].set_xlabel("RHOB (g/cc)"); ax[2].set_ylabel("Depth (ft)"); ax[2].set_title("(c) SOKU-26 held out"); ax[2].legend(frameon=False)
for a in ax: [s.set_linewidth(1.0) for s in a.spines.values()]
plt.tight_layout(); plt.savefig(os.path.join(out, "Fig_multiwell_probabilistic.png")); print("done")
