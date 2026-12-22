"""Extra Streamlit tabs: multi-well / cross-well, probabilistic models (MAPIE, GP, PyMC, Pyro, Optuna, cvxpy), geostatistics + VTK export."""
import os, io, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from . import multiwell as M, uq, geo2, vtkio
def _wells(st, DATA):
    @st.cache_data(show_spinner=False)
    def _b(p): return M.load_bundle(p)
    W, H = _b(DATA)
    for f in st.session_state.get("extra_lqc", []):   # user-uploaded LQC/LAS wells
        try: dd, m = M.read_lqc(f); W[m["well"].upper()] = {"df": dd, "meta": m}
        except Exception as e: st.warning(f"{f}: {e}")
    return W, H
def _table(st, DATA, d):
    W, H = _wells(st, DATA); T = M.density_table(W, normalise=True, soku13=d); return W, H, T
def multiwell_tab(st, show, DATA, d, seed, fast):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor; from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    W, H, T = _table(st, DATA, d)
    st.subheader("Wells loaded"); st.dataframe(T.groupby("well").agg(n=("RHOB", "size"), depth_min=("depth", "min"), depth_max=("depth", "max"), RHOB_mean=("RHOB", "mean"), DT_mean=("DT", "mean")).round(3), width="stretch")
    st.caption("Only Soku-13 has DTS; the other wells support density (Task B) and cross-well transfer, not shear-slowness (Task A).")
    feats = st.multiselect("Features", ["DT", "GR", "GR_n"], ["DT", "GR"]); thin = st.slider("Training thinning (every n-th sample)", 1, 6, 2)
    if st.button("Run leave-one-well-out") and feats:
        n = 100 if fast else 300
        mods = {"Gardner": None, "Train-mean": None, "Ridge": make_pipeline(StandardScaler(), Ridge(1.0)), "ExtraTrees": ExtraTreesRegressor(n, min_samples_leaf=5, n_jobs=-1, random_state=seed), "RandomForest": RandomForestRegressor(n, min_samples_leaf=5, n_jobs=-1, random_state=seed)}
        res, preds = M.lowo(T, feats, mods, thin); st.session_state["lowo"] = res
    if "lowo" in st.session_state:
        res = st.session_state["lowo"]; st.dataframe(res.round(4), width="stretch")
        show(px.bar(res, x="held_out", y="RMSE", color="model", barmode="group", labels={"RMSE": "RMSE (g/cc)"}))
        piv = res.pivot(index="held_out", columns="model", values="RMSE"); st.write("Paired Wilcoxon needs more than 4 wells; with this few folds report effect sizes, not p-values."); st.dataframe(piv.round(4))
    st.subheader("Well locations and checkshot"); rows = [dict(well=k, x_m=v["x_m"], y_m=v["y_m"]) for k, v in H.items()]
    if rows: show(px.scatter(pd.DataFrame(rows), x="x_m", y="y_m", text="well", labels={"x_m": "Easting (m)", "y_m": "Northing (m)"})); 
    ck = [f for f in os.listdir(os.path.join(DATA, "multiwell")) if "chk" in f.lower() or "checkshot" in f.lower()]
    if ck:
        fig = go.Figure()
        for f in ck:
            try: c = M.read_checkshot(os.path.join(DATA, "multiwell", f)); fig.add_scatter(x=c["twt_ms"], y=c["depth_ft"], mode="lines+markers", name=f)
            except Exception as e: st.warning(f"{f}: {e}")
        fig.update_yaxes(autorange="reversed", title="Depth (ft)"); fig.update_xaxes(title="Two-way time (ms)"); show(fig)
def prob_tab(st, show, DATA, d, seed, fast):
    from sklearn.ensemble import ExtraTreesRegressor; from sklearn.model_selection import KFold
    W, H, T = _table(st, DATA, d); te = st.selectbox("Held-out well", sorted(T.well.unique()), index=0); feats = ["DT", "GR_n"]
    tr = T[T.well != te].iloc[::3]; X = T[T.well == te].iloc[::2]; Xtr, ytr, Xte, yte = tr[feats].values, tr.RHOB.values, X[feats].values, X.RHOB.values
    ms = st.multiselect("Methods", ["MAPIE conformal", "GP (gpytorch)", "GP (GPy)", "Bayesian linear (PyMC)", "Bayesian linear (Pyro)", "Optuna-tuned ExtraTrees", "cvxpy stacking"], ["MAPIE conformal", "GP (gpytorch)", "Bayesian linear (PyMC)"])
    if st.button("Run probabilistic models"):
        out = []; prog = st.progress(0.0); rm = lambda p: float(np.sqrt(np.mean((p - yte) ** 2)))
        for i, m in enumerate(ms):
            try:
                if m == "MAPIE conformal":
                    k = len(Xtr) // 2; p, lo, hi = uq.mapie_intervals(ExtraTreesRegressor(150, min_samples_leaf=5, n_jobs=-1, random_state=seed), Xtr[:k], ytr[:k], Xtr[k:], ytr[k:], Xte, 0.1); out.append((m, rm(p), np.mean((yte >= lo) & (yte <= hi)), np.mean(hi - lo)))
                elif m.startswith("GP (gpytorch"): mu, sd = uq.gp_gpytorch(Xtr[::2], ytr[::2], Xte, 80 if fast else 150, seed)[:2]; out.append((m, rm(mu), np.mean(np.abs(yte - mu) <= 1.645 * sd), 3.29 * np.mean(sd)))
                elif m.startswith("GP (GPy"): r = uq.gp_GPy(Xtr[::3], ytr[::3], Xte); mu, sd = r[0], r[1]; out.append((m, rm(mu), np.mean(np.abs(yte - mu) <= 1.645 * sd), 3.29 * np.mean(sd)))
                elif "PyMC" in m: r = uq.bayes_linear_pymc(Xtr[::3], ytr[::3], Xte, 300, 300, 2, seed); mu, sd = r[0], r[1]; out.append((m, rm(mu), np.mean(np.abs(yte - mu) <= 1.645 * sd), 3.29 * np.mean(sd)))
                elif "Pyro" in m: r = uq.bayes_linear_pyro(Xtr[::3], ytr[::3], Xte, 800 if fast else 1500, seed); mu, sd = r[0], r[1]; out.append((m, rm(mu), np.mean(np.abs(yte - mu) <= 1.645 * sd), 3.29 * np.mean(sd)))
                elif m.startswith("Optuna"):
                    folds = list(KFold(4).split(Xtr)); bp, bv, tdf = uq.optuna_tune(Xtr, ytr, folds, 10 if fast else 25, seed); st.session_state["optuna"] = tdf; out.append((m + f" (CV RMSE {bv:.4f})", np.nan, np.nan, np.nan))
                elif m == "cvxpy stacking":
                    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor; from sklearn.linear_model import Ridge
                    Ms = [ExtraTreesRegressor(150, min_samples_leaf=5, random_state=seed, n_jobs=-1), RandomForestRegressor(150, min_samples_leaf=5, random_state=seed, n_jobs=-1), GradientBoostingRegressor(random_state=seed), Ridge()]
                    k = len(Xtr) // 2; P = np.column_stack([a.fit(Xtr[:k], ytr[:k]).predict(Xtr[k:]) for a in Ms]); w = np.asarray(uq.cvx_stack(P, ytr[k:])).ravel(); Pt = np.column_stack([a.predict(Xte) for a in Ms]); st.write("Non-negative stacking weights", dict(zip(["ET", "RF", "GB", "Ridge"], np.round(w, 3)))); out.append((m, rm(Pt @ w), np.nan, np.nan))
            except Exception as e: st.error(f"{m}: {e}")
            prog.progress((i + 1) / len(ms))
        if out: st.session_state["prob"] = pd.DataFrame(out, columns=["method", "RMSE (g/cc)", "PICP @90%", "mean width (g/cc)"])
    if "prob" in st.session_state:
        r = st.session_state["prob"]; st.dataframe(r.round(4), width="stretch"); st.caption("PICP = prediction-interval coverage probability at nominal 90 %; a calibrated method sits near 0.90.")
        if r["PICP @90%"].notna().any(): show(px.bar(r.dropna(subset=["PICP @90%"]), x="method", y="PICP @90%"))
    if "optuna" in st.session_state: show(px.scatter(st.session_state["optuna"], x="number", y="value", labels={"number": "Trial", "value": "Blocked-CV RMSE"}))
def geo_tab(st, show, DATA, d, seed, fast):
    W, H, T = _table(st, DATA, d); nm = st.selectbox("Well / curve for variography", [k for k in T.well.unique()]); c = st.selectbox("Curve", ["RHOB", "DT", "GR"])
    s = T[T.well == nm].sort_values("depth"); lo, hi = float(s.depth.min()), float(s.depth.max()); a, b = st.slider("Depth window (ft)", lo, hi, (lo, min(hi, lo + 1200.0))); s = s[(s.depth >= a) & (s.depth <= b)].iloc[::4]
    if st.button("Fit variograms (scikit-gstat, GSTools, geostatsmodels) and krige (PyKrige)") and len(s) > 30:
        x, v = s.depth.values, s[c].values; rows = []
        try: V = geo2.skgstat_variogram(x, v); p = list(V["params"]); rows.append(("scikit-gstat", "exponential", float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0))
        except Exception as e: st.warning(f"scikit-gstat: {e}")
        try: _, _, g = geo2.gstools_fit(x, v); rows.append(("GSTools", "Exponential", float(g.len_scale), float(g.var), float(g.nugget)))
        except Exception as e: st.warning(f"GSTools: {e}")
        if rows: st.dataframe(pd.DataFrame(rows, columns=["library", "model", "range / len_scale (ft)", "sill / var", "nugget"]), width="stretch")
        lags = np.linspace(5, (b - a) / 3, 10)
        try: sv = geo2.semivariance_geostatsmodels(x, v, lags, lags[1] - lags[0]); show(px.line(x=lags, y=sv, markers=True, labels={"x": "Lag (ft)", "y": "Semivariance"}, title="geostatsmodels empirical semivariogram"))
        except Exception as e: st.warning(f"geostatsmodels: {e}")
        try: grid = np.linspace(x.min(), x.max(), 300); z, ss, _ = geo2.pykrige_ok_1d(x, v, grid); fig = go.Figure(); fig.add_scatter(x=x, y=v, mode="markers", name="data"); fig.add_scatter(x=grid, y=z, name="OK"); fig.add_scatter(x=grid, y=z + 1.645 * np.sqrt(np.abs(ss)), line=dict(dash="dot"), name="90 %"); fig.add_scatter(x=grid, y=z - 1.645 * np.sqrt(np.abs(ss)), line=dict(dash="dot"), name="90 %"); fig.update_xaxes(title="Depth (ft)"); fig.update_yaxes(title=c); show(fig)
        except Exception as e: st.warning(f"PyKrige: {e}")
    st.subheader("VTK / PyVista export (open the files in ParaView, napari or mayavi)")
    if st.button("Build well-path .vtp/.vtm and a PNG"):
        import tempfile, zipfile; od = tempfile.mkdtemp(); paths = {}
        for k, h in H.items():
            w = W.get(k); 
            if w is None: continue
            dd = w["df"]; dep = dd.index.values * 0.3048; paths[k.replace("-", "_")] = (np.full(len(dep), h["x_m"]), np.full(len(dep), h["y_m"]), -dep, {"RHOB": dd.get("RHOB", pd.Series(np.nan, dd.index)).values})
        if paths:
            fs = vtkio.wells_to_vtp(paths, od); zf = os.path.join(od, "wells_vtk.zip")
            with zipfile.ZipFile(zf, "w") as z:
                for f in fs: z.write(f, os.path.basename(f))
            st.download_button("Download VTK files (zip)", open(zf, "rb").read(), "wells_vtk.zip")
            try:
                import pyvista as pv; vtkio.render_png([pv.read(f) for f in fs if f.endswith(".vtp")], os.path.join(od, "w.png"), scalar="RHOB", zscale=1.0); st.image(os.path.join(od, "w.png"))
            except Exception as e: st.warning(f"Render: {e}")
