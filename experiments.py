"""Exhaustive scenario runs covering every tab option. Writes CSV/pickle to results2/. Usage: python experiments.py [stage ...]"""
import sys, os, time, json, pickle, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy import stats as sps
from core import io as cio, petro, ml, stats as st, reserves as rv, seis, fits, libs
R = "results2/"; os.makedirs(R, exist_ok=True); stages = sys.argv[1:] or ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"]
df, meta = cio.read_las("data/Soku_13las.las"); d = petro.enrich(df); d["LRT"] = np.log10(d.RT.clip(lower=0.1)); pth = cio.read_pth("data/SOKU-013.pth")
w = d.loc[12795:13480.5]; FEATS = ["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT"]
A = w[FEATS + ["DTS_JN", "VP"]].dropna(); depth = A.index.values; X = A[FEATS].values; y = A.DTS_JN.values; prior = 304800 / np.clip(petro.castagna_vs(A.VP.values), 100, None)
REF = "Castagna (industry)"; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
def zoo(): return ml.model_zoo(fast=True)
def run(X, y, depth, folds, prior, refname, models=None):
    m = models or zoo(); oof, fid, wts, tm = ml.run_cv(X, y, depth, m, folds, prior=prior)
    oof["Hybrid-Avg"] = np.mean([oof["ExtraTrees"], oof["GradBoost"], oof["RandomForest"]], 0); oof[refname] = prior.copy()
    mets = pd.DataFrame({k: st.metrics(y, v, k=X.shape[1]) for k, v in oof.items() if np.isfinite(v).all()}).T
    return oof, fid, wts, tm, mets
if "S1" in stages:   # scheme / k / buffer grid, Task A
    rows = []; keep = {}
    for scheme, k, buf in [("Random", 3, 0), ("Random", 5, 0), ("Random", 10, 0), ("Blocked", 3, 10), ("Blocked", 5, 0), ("Blocked", 5, 10), ("Blocked", 5, 30), ("Blocked", 10, 10), ("Blocked", 10, 30)]:
        folds = ml.random_folds(len(y), k, 0) if scheme == "Random" else ml.blocked_folds(depth, k, buf)
        oof, fid, wts, tm, mets = run(X, y, depth, folds, prior, REF); keep[(scheme, k, buf)] = (oof, wts)
        for m, r in mets.iterrows(): rows.append(dict(scheme=scheme, k=k, buffer=buf, model=m, **r.to_dict()))
        log("S1", scheme, k, buf, "best", mets.drop(index=REF).RMSE.idxmin(), round(mets.drop(index=REF).RMSE.min(), 3))
    pd.DataFrame(rows).to_csv(R + "S1_scheme_k_buffer.csv", index=False); pickle.dump(keep, open(R + "S1_oof.pkl", "wb"))
if "S2" in stages:   # Task B density
    fB = ["DTC_JN", "GR_JN"]; B = w[fB + ["RHOB", "VP"]].dropna(); xb, yb, db = B[fB].values, B.RHOB.values, B.index.values; pb = petro.gardner_rho(B.VP.values); rows = []
    for scheme in ("Random", "Blocked"):
        folds = ml.random_folds(len(yb), 5, 0) if scheme == "Random" else ml.blocked_folds(db, 5, 10)
        oof, fid, wts, tm, mets = run(xb, yb, db, folds, pb, "Gardner (industry)")
        for m, r in mets.iterrows(): rows.append(dict(scheme=scheme, model=m, **r.to_dict()))
        if scheme == "Blocked": pickle.dump(dict(y=yb, depth=db, oof=oof), open(R + "S2_oof.pkl", "wb"))
        log("S2", scheme)
    pd.DataFrame(rows).to_csv(R + "S2_density.csv", index=False)
if "S3" in stages:   # feature ablation + permutation importance + repeated blocked CV
    folds = ml.blocked_folds(depth, 5, 10); et = ml.model_zoo(fast=True)["ExtraTrees"]; rows = []
    base = np.full(len(y), np.nan)
    for tr, te in folds: base[te] = ml.clone(et).fit(X[tr], y[tr]).predict(X[te])
    rows.append(dict(removed="none", **st.metrics(y, base, k=5)))
    for j, f in enumerate(FEATS):
        cols = [i for i in range(5) if i != j]; p = np.full(len(y), np.nan)
        for tr, te in folds: p[te] = ml.clone(et).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        rows.append(dict(removed=f, **st.metrics(y, p, k=4)))
    pd.DataFrame(rows).to_csv(R + "S3_ablation.csv", index=False)
    rng = np.random.default_rng(0); imp = []
    for j, f in enumerate(FEATS):
        inc = []
        for rep in range(10):
            p = np.full(len(y), np.nan)
            for tr, te in folds:
                m = ml.clone(et).fit(X[tr], y[tr]); Xt = X[te].copy() if rep or True else None; Xt[:, j] = rng.permutation(Xt[:, j]); p[te] = m.predict(Xt)
            inc.append(np.sqrt(np.mean((y - p) ** 2)) - np.sqrt(np.mean((y - base) ** 2)))
        imp.append(dict(feature=f, dRMSE_mean=np.mean(inc), dRMSE_sd=np.std(inc)))
    pd.DataFrame(imp).to_csv(R + "S3_perm_importance.csv", index=False); log("S3 done")
    # repeated randomised blocked CV (10 assignments) for fold-level inference
    reps = []; names = None
    for rep in range(10):
        folds = ml.blocked_folds(depth, 5, 10, shuffle_seed=rep); oof, fid, wts, tm, mets = run(X, y, depth, folds, prior, REF)
        ft = ml.fold_table(y, oof, fid); ft["rep"] = rep; ft.loc[len(ft)] = None; 
        for m in oof:
            if np.isfinite(oof[m]).all():
                for f in range(5):
                    mk = fid == f; reps.append(dict(rep=rep, fold=f, model=m, RMSE=np.sqrt(np.mean((y[mk] - oof[m][mk]) ** 2)), MAE=np.mean(np.abs(y[mk] - oof[m][mk]))))
        log("S3 rep", rep)
    pd.DataFrame(reps).to_csv(R + "S3_repeated_blocked.csv", index=False)
if "S4" in stages:   # learning curve: number of training blocks, and deep nets vs epochs
    rows = []; folds_full = ml.blocked_folds(depth, 5, 10); ms = ml.model_zoo(fast=True); sel = {k: ms[k] for k in ("Ridge", "RandomForest", "ExtraTrees", "GradBoost")}; rng = np.random.default_rng(0)
    for frac in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        P = {k: np.full(len(y), np.nan) for k in sel}
        for tr, te in folds_full:
            sub = np.sort(rng.choice(tr, max(int(frac * len(tr)), 30), replace=False)) if frac < 1 else tr   # random subsample (thinning)
            for k, m in sel.items(): P[k][te] = ml.clone(m).fit(X[sub], y[sub]).predict(X[te])
        for k, p in P.items(): rows.append(dict(frac=frac, n_train=int(frac * 0.8 * len(y)), model=k, RMSE=np.sqrt(np.mean((y - p) ** 2))))
    pd.DataFrame(rows).to_csv(R + "S4_learning_curve.csv", index=False); log("S4 LC")
    from sklearn.preprocessing import StandardScaler
    rows = []
    for kind in ("UNet", "FNO"):
        for ep in (20, 60, 120):
            p = np.full(len(y), np.nan); t1 = time.time()
            for tr, te in folds_full: sc = StandardScaler().fit(X[tr]); p[te] = ml.fit_predict_net(kind, sc.transform(X[tr]), y[tr], sc.transform(X[te]), epochs=ep)
            mk = np.isfinite(p); rows.append(dict(net=kind, epochs=ep, secs=time.time() - t1, **st.metrics(y[mk], p[mk], k=5))); log("S4", kind, ep, round(rows[-1]["RMSE"], 3))
    pd.DataFrame(rows).to_csv(R + "S4_deepnets_epochs.csv", index=False)
if "S5" in stages:   # conformal scenarios
    oof = pickle.load(open(R + "S1_oof.pkl", "rb"))[("Blocked", 5, 10)][0]; p = oof["Hybrid-Avg"]; rows = []
    for alpha in (0.05, 0.1, 0.2, 0.3):
        for kind in ("abs", "adaptive"):
            for nb in (6, 10, 20):
                reps = []
                for sd in range(20):
                    l, h, q, ev = (ml.conformal_blocked(y, p, depth, alpha, n_blocks=nb, seed=sd) if kind == "abs" else ml.conformal_scale_adaptive(y, p, depth, X, alpha, n_blocks=nb, seed=sd))
                    reps.append(ml.interval_report(y, l, h, ev, alpha))
                r = pd.DataFrame(reps); rows.append(dict(alpha=alpha, method=kind, n_blocks=nb, PICP=r.PICP.mean(), PICP_sd=r.PICP.std(), width=r.mean_width.mean(), frac_reject=(r.p_binom < .05).mean()))
        log("S5 alpha", alpha)
    pd.DataFrame(rows).to_csv(R + "S5_conformal.csv", index=False)
if "S6" in stages:   # reserves: Rw, cutoffs, shrink ratio, tornado
    rows = []
    for rw in (0.03, 0.05, 0.08):
        dd = petro.enrich(df, rw=rw).loc[12795:13480.5]
        for vc, pc in itertools.product((0.25, 0.35, 0.5), (0.08, 0.10, 0.12)):
            net = dd[(dd.VSH < vc) & (dd.PHIND > pc)].dropna(subset=["PHIND", "SW"]); ntg = len(net) / dd.PHIND.notna().sum()
            for shr in (1.0, 0.45):
                s = rv.mc_reserve(net.PHIND.mean(), net.PHIND.std() * shr, net.SW.mean(), net.SW.std() * shr, ntg, .08, 12, 1.8, 60, 7.8, 1.25, .05, 20000, 0)
                rows.append(dict(Rw=rw, vsh_cut=vc, phi_cut=pc, shrink=shr, NTG=ntg, phi=net.PHIND.mean(), Sw=net.SW.mean(), n_net=len(net), **rv.p_values(s), URI=rv.uri(s)))
    pd.DataFrame(rows).to_csv(R + "S6_reserve_scenarios.csv", index=False); log("S6 grid")
    dd = petro.enrich(df).loc[12795:13480.5]; net = dd[(dd.VSH < .35) & (dd.PHIND > .10)].dropna(subset=["PHIND", "SW"]); ntg = len(net) / dd.PHIND.notna().sum()
    base = dict(phi_mu=net.PHIND.mean(), phi_sd=net.PHIND.std(), sw_mu=net.SW.mean(), sw_sd=net.SW.std(), ntg_mu=ntg, ntg_sd=.08, area=12., area_sd=1.8, h=60., h_sd=7.8, bo=1.25, bo_sd=.05)
    b0 = rv.p_values(rv.mc_reserve(**base, n=20000))["P50"]; tor = []
    for k, sdk in (("phi", "phi_sd"), ("sw", "sw_sd"), ("ntg", "ntg_sd"), ("area", "area_sd"), ("h", "h_sd"), ("bo", "bo_sd")):
        res = []
        for f in (0.0, 2.0):
            b = dict(base); b[sdk] = base[sdk] * f; res.append(rv.uri(rv.mc_reserve(**b, n=20000)))
        tor.append(dict(input=k, URI_sd0=res[0], URI_sd2x=res[1], span=res[1] - res[0]))
    pd.DataFrame(tor).to_csv(R + "S6_tornado_uri.csv", index=False); log("S6 tornado")
    # Sobol-type first-order indices via variance of conditional means (binned) on 20000 draws
    rng = np.random.default_rng(1); n = 20000; z = rng.multivariate_normal([0, 0], [[1, -.5], [-.5, 1]], n)
    phi = np.clip(base["phi_mu"] + base["phi_sd"] * z[:, 0], .01, .45); sw = np.clip(base["sw_mu"] + base["sw_sd"] * z[:, 1], .05, .95); ntgs = np.clip(rng.normal(ntg, .08, n), .05, 1)
    A_ = np.clip(rng.normal(12, 1.8, n), .01, None); H_ = np.clip(rng.normal(60, 7.8, n), .1, None); B_ = np.clip(rng.normal(1.25, .05, n), .5, None); Y = rv.stoiip_mmbbl(A_, H_, ntgs, phi, sw, B_)
    ind = []
    for nm, v in dict(phi=phi, sw=sw, ntg=ntgs, area=A_, thickness=H_, Bo=B_).items():
        q = pd.qcut(v, 40, duplicates="drop"); cm = pd.Series(Y).groupby(q).mean(); ind.append(dict(input=nm, S1=float(np.var(cm.values) / np.var(Y))))
    pd.DataFrame(ind).to_csv(R + "S6_sobol_first_order.csv", index=False); log("S6 sobol")
if "S7" in stages:   # rock physics scenarios
    rows = []
    for Sw, P, Cn in itertools.product((0.2, 0.5, 0.8, 1.0), (10, 20, 40), (6, 8, 10)):
        t = libs.rockphysics_templates(Sw=Sw, P_MPa=P, Cn=Cn); t["Sw"], t["P"], t["Cn"] = Sw, P, Cn; rows.append(t)
    pd.concat(rows).to_csv(R + "S7_rockphysics_grid.csv", index=False); log("S7")
if "S8" in stages:   # seismic: wavelet, synthetic volume, ZFP
    a = d.loc[12795:13480.5].dropna(subset=["AI"]); twt = seis.tdr_from_sonic(a.index.values, a.DTC_JN.interpolate().values); twt = twt - twt.min(); out = {}
    for f in (20, 30, 50, 70):
        t, tr, rc = seis.synth_trace(a.AI.values, twt, f); out[f] = (t, tr, rc)
    pickle.dump(dict(out=out, twt=twt, ai=a.AI.values, md=a.index.values), open(R + "S8_synth.pkl", "wb"))
    t, vol = seis.synth_volume(a.AI.values, twt, 24, 24, 30); np.save(R + "S8_volume.npy", vol); pickle.dump(t, open(R + "S8_t.pkl", "wb")); rows = []
    for bits in (2, 4, 8, 16):
        seis.write_segy(R + "syn.sgy", vol)
        try:
            from seismic_zfp.conversion import SegyConverter; import seismic_zfp, segyio
            with SegyConverter(R + "syn.sgy") as c: c.run(R + "syn.sgz", bits_per_voxel=bits)
            from seismic_zfp.read import SgzReader
            with SgzReader(R + "syn.sgz") as r: rec = np.stack([r.read_subvolume(i, i + 1, 0, vol.shape[1], 0, vol.shape[2])[0] for i in range(vol.shape[0])]) if False else r.read_subvolume(0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2])
            err = rec - vol; rows.append(dict(bits=bits, segy_MB=os.path.getsize(R + "syn.sgy") / 1e6, sgz_MB=os.path.getsize(R + "syn.sgz") / 1e6, ratio=os.path.getsize(R + "syn.sgy") / os.path.getsize(R + "syn.sgz"), rmse=float(np.sqrt(np.mean(err ** 2))), snr_db=float(10 * np.log10(np.var(vol) / np.mean(err ** 2)))))
        except Exception as e: rows.append(dict(bits=bits, error=str(e)[:120]))
        log("S8 zfp", bits, rows[-1])
    pd.DataFrame(rows).to_csv(R + "S8_zfp.csv", index=False)
    # tie: synthetic vs 'true' reflectivity correlation by frequency and Backus block size
    brows = []
    ww = w.dropna(subset=["VP", "VS", "RHOB"]); 
    for n in (1, 4, 8, 16, 32):
        vp, vs, rho = seis.backus_layers(ww.VP.values, ww.VS.values, ww.RHOB.values, n); brows.append(dict(block=n, thickness_ft=n * 0.5, Vp_rmse_vs_arith=float(np.sqrt(np.mean((vp - ww.VP.values[:len(vp) * n].reshape(-1, n).mean(1)) ** 2))), AI_backus=float(np.mean(rho * vp)), AI_arith=float(np.mean(rho * ww.VP.values[:len(vp) * n].reshape(-1, n).mean(1)))))
    pd.DataFrame(brows).to_csv(R + "S8_backus.csv", index=False); log("S8 done")
if "S9" in stages:   # curve fits on several pairs
    rows = []; allw = w.copy(); allw["LRT"] = np.log10(allw.RT.clip(lower=.1))
    for xv, yv in (("DTC_JN", "DTS_JN"), ("DTC_JN", "RHOB"), ("TNPH", "RHOB"), ("LRT", "SW"), ("VP", "VS")):
        ok = allw[[xv, yv]].dropna()
        if len(ok) < 50: continue
        fd = fits.fit_all(ok[xv].values, ok[yv].values); fd["x"], fd["y"], fd["n"] = xv, yv, len(ok); rows.append(fd.drop(columns="params")); pickle.dump(fits.fit_all(ok[xv].values, ok[yv].values), open(R + f"S9_{xv}_{yv}.pkl", "wb"))
    pd.concat(rows).to_csv(R + "S9_fits.csv", index=False); log("S9")
if "S10" in stages:  # petrophysics sweep, variogram, GRV, PVT, point cloud
    rows = []
    for vc, pc, sc in itertools.product((0.2, 0.3, 0.4, 0.5), (0.06, 0.08, 0.10, 0.12, 0.15), (0.5, 0.65, 0.8)):
        f = (w.VSH < vc) & (w.PHIND > pc) & (w.SW < sc); rows.append(dict(vsh=vc, phi=pc, sw=sc, net_ft=f.sum() * 0.5, NTG=f.sum() / w.PHIND.notna().sum(), phi_mean=w[f].PHIND.mean(), sw_mean=w[f].SW.mean()))
    pd.DataFrame(rows).to_csv(R + "S10_netpay_sweep.csv", index=False)
    s_ = d.PHIND.dropna(); h, g, m = libs.variogram_1d(s_.index.values, s_.values, max_lag=150); pickle.dump(dict(h=h, g=g, var=m.var, len=m.len_scale, nug=m.nugget), open(R + "S10_vario.pkl", "wb"))
    gr = np.arange(12795, 13480, 5.0); f, v, mk = libs.krige_1d(s_.loc[12795:13480.5].index.values, s_.loc[12795:13480.5].values, gr); pickle.dump(dict(grid=gr, f=f, var=v), open(R + "S10_krige.pkl", "wb"))
    yy, xx = np.mgrid[0:30, 0:30]; top = 2000 - 40 * np.exp(-((xx - 15) ** 2 + (yy - 15) ** 2) / 120); grv = [dict(contact=c, GRV_Mm3=libs.grv_from_surface(top, c)[0] / 1e6) for c in (1970., 1980., 1990., 2000.)]
    pd.DataFrame(grv).to_csv(R + "S10_grv.csv", index=False); np.save(R + "S10_top.npy", top)
    pv = []
    for T in (60, 100, 140):
        for P in (150, 250, 350, 450):
            try: pv.append(dict(T_C=T, P_bara=P, **libs.gas_pvt(T, P)))
            except Exception as e: pv.append(dict(T_C=T, P_bara=P, err=str(e)[:60]))
    pd.DataFrame(pv).to_csv(R + "S10_gas_pvt.csv", index=False)
    a = d.dropna(subset=["AI"]).iloc[::3]; tv = cio.md_to_tvd(pth, a.index.values); xyz = np.c_[np.interp(a.index, pth.md_a_ft, pth.x_m), np.interp(a.index, pth.md_a_ft, pth.y_m), tv]
    info, vp = libs.pointcloud_stats(xyz, a.AI.values); json.dump(info, open(R + "S10_pointcloud.json", "w")); np.save(R + "S10_xyz.npy", np.c_[xyz, a.AI.values]); log("S10")
if "S11" in stages:  # libraries
    libs.lib_status().to_csv(R + "S11_libs.csv", index=False); log("S11")
log("ALL DONE")
