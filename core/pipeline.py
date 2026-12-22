"""End-to-end Soku reservoir-model pipeline (used by the Streamlit tab, the CLI and the batch script)."""
from __future__ import annotations
import os, glob, json, time, numpy as np, pandas as pd
from . import config as C, io as cio, petro, multiwell as M, reservoir as R, ingest as I

DEFAULT = dict(dz_ft=50.0, dx=200.0, dy=200.0, pad_m=800.0, anis=40.0, nsim=10, seed=7, f_hz=30.0, dt_ms=2.0, noise=0.05, lam=0.05, fc_hz=10.0, iters=120, bo=1.2,
               dip_ft_per_km=0.0, dip_az_deg=0.0, zone_ft=None, use_segy=None, petro=None, cutoffs=None, seis_trend=True)

def load_project(data_dir=C.DATA, extra_las=()):
    """Read every well asset found in data_dir (LAS logs, wellheads, .pth, DEV, checkshots); extra_las = additional LQC LAS paths."""
    df, meta = cio.read_las(os.path.join(data_dir, "Soku_13las.las")); d = petro.enrich(df); W, H = M.load_bundle(data_dir); pth = cio.read_pth(os.path.join(data_dir, "SOKU-013.pth")); dev = M.read_dev(os.path.join(data_dir, "multiwell", "DEV_13.ascii"))
    for p in extra_las:
        dd, m = M.read_lqc(p); W[m["well"].upper()] = dict(df=dd, meta=m)
    cs = {}
    for f in glob.glob(os.path.join(data_dir, "multiwell", "*chk*")) + glob.glob(os.path.join(data_dir, "multiwell", "tz_*")):
        try: c = M.read_checkshot(f); cs[os.path.basename(f)] = c if hasattr(c, "columns") else c[0]
        except Exception as e: print("checkshot", f, e)
    # Soku-13 has two checkshot files (TWT/OWT variants of the same data): keep one.
    keep = {}
    for k, c in cs.items():
        key = "SOKU-26" if "SOKU-26" in k.upper() else "SOKU-13"
        if key not in keep: keep[key] = c
    return dict(d13=d, W=W, H=H, pth=pth, dev=dev, checkshots=keep)

def _segy_cube(path, G, tdr_t_range, dt_ms):
    """Pick, for every grid column, the nearest trace in a (possibly multi-GB) SEG-Y by header coordinates and read ONLY those traces."""
    from scipy.spatial import cKDTree
    idx, X, Y, IL, XL = I.segy_trace_coords(path); tree = cKDTree(np.column_stack([X, Y])); gx, gy = np.meshgrid(G["x"], G["y"], indexing="ij"); dist, nn = tree.query(np.column_stack([gx.ravel(), gy.ravel()]))
    tw, A = I.segy_extract(path, nn, tdr_t_range); tt = np.arange(np.ceil(tw[0] / dt_ms) * dt_ms, tw[-1], dt_ms); cube = np.stack([np.interp(tt, tw, a) for a in A]).reshape(gx.shape + (len(tt),))
    md = float(np.median(dist))
    if md > 1500: raise ValueError(f"The SEG-Y does not cover the model grid: median distance from a grid column to the nearest trace is {md:,.0f} m. Check the header mapping / manual geometry in Data hub > File details (coordinates must be in the same system as the wells).")
    return cube.astype(np.float32), tt, dict(max_dist_m=float(dist.max()), median_dist_m=md, n_unique_traces=int(len(np.unique(nn))))

def run(P: dict | None = None, project=None, out_dir=None, log=print):
    """Execute the pipeline; returns a dict of arrays, tables and diagnostics. Nothing is written unless out_dir is given."""
    cfg = dict(DEFAULT, **(P or {})); t0 = time.time(); pr = project or load_project(); R_ = {}
    L = R.well_layers(pr["W"], pr["H"], pr["d13"], pr["pth"], pr["dev"], cfg["dz_ft"], cfg["petro"]); G = R.make_grid(L, pr["H"], cfg["dx"], cfg["dy"], cfg["dz_ft"], cfg["pad_m"]); dip = (cfg["dip_ft_per_km"], cfg["dip_az_deg"]); log(f"layers {len(L)}, grid {len(G['x'])}x{len(G['y'])}x{len(G['z_ft'])}")
    tdr, tdr_diag = R.field_tdr(pr["checkshots"]); R_.update(L=L, G=G, tdr=tdr, tdr_diag=tdr_diag, cfg=cfg)
    # 1) kriged acoustic-impedance model (low-frequency model + truth for the synthetic test)
    ai = R.model_property(L, G, "AI", cfg["anis"], dip, nsim=0); AI = ai["mean"]; R_["AI_model"] = AI; R_["vario_AI"] = ai["vario"]
    # 2) seismic: real SEG-Y (nearest traces) or synthetic forward model
    ai_t, tt = R.ai_to_time(AI, G, tdr, cfg["dt_ms"]); R_["t_ms"] = tt; segy_info = None
    if cfg.get("use_segy") and os.path.exists(cfg["use_segy"]):
        seis_t, ts, segy_info = _segy_cube(cfg["use_segy"], G, (tt.min(), tt.max()), cfg["dt_ms"]); R_["seis_source"] = "real SEG-Y (" + os.path.basename(cfg["use_segy"]) + ")"
        if len(ts) != len(tt): ai_t = np.stack([np.stack([np.interp(ts, tt, ai_t[i, j]) for j in range(ai_t.shape[1])]) for i in range(ai_t.shape[0])]); tt = ts; R_["t_ms"] = tt
        w = R.ricker(cfg["f_hz"], cfg["dt_ms"] / 1000.0)
    else:
        seis_t, w = R.forward_synthetic(ai_t, cfg["dt_ms"], cfg["f_hz"], cfg["noise"], cfg["seed"]); R_["seis_source"] = "SYNTHETIC (convolutional model of the kriged AI; closed-loop, not field data)"
    R_.update(seis_t=seis_t, wavelet=w, segy_info=segy_info)
    rc_ref = np.zeros_like(ai_t); rc_ref[..., 1:] = np.diff(ai_t, axis=-1) / (ai_t[..., 1:] + ai_t[..., :-1]); scale = float(rc_ref.std() / max(seis_t.std(), 1e-12)); R_["amp_scale"] = scale
    lowf = R.gaussian_filter1d(ai_t, 1.0 / (2 * np.pi * cfg["fc_hz"] * cfg["dt_ms"] / 1000.0), axis=-1, mode="nearest")
    ai_inv_t, rc = R.invert_ai(seis_t, cfg["dt_ms"], w, lowf, cfg["fc_hz"], cfg["lam"], cfg["iters"], scale); R_["AI_inv_t"] = ai_inv_t; AI_inv = R.to_depth(ai_inv_t, tt, G, tdr); R_["AI_inv"] = AI_inv
    # inversion quality against the model it was generated from (only meaningful for the synthetic case) and against well AI
    m_ = np.isfinite(ai_inv_t) & np.isfinite(ai_t); R_["inv_qc"] = dict(corr_model=float(np.corrcoef(ai_inv_t[m_], ai_t[m_])[0, 1]), rmse_model=float(np.sqrt(np.mean((ai_inv_t[m_] - ai_t[m_]) ** 2))), rel_err_pct=float(100 * np.mean(np.abs(ai_inv_t[m_] - ai_t[m_]) / ai_t[m_])))
    gi = lambda x, ax: np.abs(ax[None, :] - np.asarray(x)[:, None]).argmin(1); ix = gi(L.x.values, G["x"]); iy = gi(L.y.values, G["y"]); iz = gi(L.z_ft.values, G["z_ft"]); R_["AI_inv_at_wells"] = AI_inv[ix, iy, iz]
    wt = L.assign(AI_inv=R_["AI_inv_at_wells"]); R_["well_tie"] = wt.groupby("well").apply(lambda g: pd.Series(dict(corr_AI_inv_vs_log=float(np.corrcoef(g.AI, g.AI_inv)[0, 1]) if len(g) > 3 else np.nan, rmse=float(np.sqrt(np.mean((g.AI - g.AI_inv) ** 2))), n=len(g)))).reset_index()
    # 3) properties: depth-trend kriging, and seismic-trend regression kriging; conditional simulations for uncertainty
    props = {}; ns = cfg["nsim"]
    for p in ("PHI", "VSH", "SW"):
        kw = {}
        if cfg["seis_trend"] and p in ("PHI", "SW", "VSH"):
            c = np.polyfit(R_["AI_inv_at_wells"], L[p].values, 1); kw = dict(trend_cube=np.polyval(c, AI_inv), trend_at_wells=np.polyval(c, R_["AI_inv_at_wells"])); R_[f"seis_regression_{p}"] = dict(slope=float(c[0]), intercept=float(c[1]), r=float(np.corrcoef(R_["AI_inv_at_wells"], L[p].values)[0, 1]))
        props[p] = R.model_property(L, G, p, cfg["anis"], dip, nsim=ns, seed=cfg["seed"] + {"PHI": 11, "VSH": 23, "SW": 37}[p], **kw); log(f"{p}: vertical range {props[p]['vario']['len_ft']:.0f} ft, horizontal {props[p]['ah_m']/1000:.2f} km ({time.time()-t0:.0f}s)")
    R_["props"] = props; PHI, VSH, SW = props["PHI"]["mean"], props["VSH"]["mean"], props["SW"]["mean"]; zs = slice(None) if not cfg["zone_ft"] else np.where((G["z_ft"] >= cfg["zone_ft"][0]) & (G["z_ft"] <= cfg["zone_ft"][1]))[0]; zsl = (lambda a: a[..., zs]); maps = R.maps_from_cubes(zsl(PHI), zsl(VSH), zsl(SW), G, cfg["cutoffs"]); R_["maps"] = maps; R_["stoiip_mean_model"] = R.stoiip_mmbbl(maps["hpt_ft"], G, cfg["bo"])
    if ns:
        mp = [R.maps_from_cubes(zsl(props["PHI"]["sims"][r].astype(float)), zsl(props["VSH"]["sims"][r].astype(float)), zsl(props["SW"]["sims"][r].astype(float)), G, cfg["cutoffs"]) for r in range(ns)]
        hpt = np.stack([m["hpt_ft"] for m in mp]); net = np.stack([m["net_ft"] for m in mp]); R_["sim_maps"] = dict(hpt_p10=np.percentile(hpt, 90, 0), hpt_p50=np.percentile(hpt, 50, 0), hpt_p90=np.percentile(hpt, 10, 0), hpt_sd=hpt.std(0), net_p50=np.percentile(net, 50, 0), net_sd=net.std(0))
        st = np.array([R.stoiip_mmbbl(h, G, cfg["bo"]) for h in hpt]); R_["stoiip"] = dict(P90=float(np.percentile(st, 10)), P50=float(np.percentile(st, 50)), P10=float(np.percentile(st, 90)), mean=float(st.mean()), sd=float(st.std()), n=int(ns), all=st.tolist())
    R_["blind"] = R.blind_well_test(L, None, ("PHI", "VSH", "SW", "AI"), cfg["anis"]); R_["elapsed_s"] = time.time() - t0
    if out_dir: export(R_, out_dir, pr)
    return R_

def export(R_, out_dir, pr=None):
    """Write VTK (.vti with real easting/northing), CSV maps and tables, SEG-Y of the (synthetic) seismic, JSON summary."""
    import pyvista as pv; os.makedirs(out_dir, exist_ok=True); G = R_["G"]; nx, ny, nz = len(G["x"]), len(G["y"]), len(G["z_ft"])
    g = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=(G["dx"], G["dy"], G["dz_ft"] * C.FT), origin=(G["x"][0] - G["dx"] / 2, G["y"][0] - G["dy"] / 2, -(G["z_ft"][-1] + G["dz_ft"] / 2) * C.FT))
    flip = lambda a: np.asarray(a)[:, :, ::-1].ravel(order="F")          # z axis points up in VTK (negative depth)
    for k, v in (("PHI", R_["props"]["PHI"]["mean"]), ("VSH", R_["props"]["VSH"]["mean"]), ("SW", R_["props"]["SW"]["mean"]), ("AI_model", R_["AI_model"]), ("AI_inverted", R_["AI_inv"]), ("PHI_krig_sd", R_["props"]["PHI"]["krig_sd"])): g.cell_data[k] = flip(v)
    g.save(os.path.join(out_dir, "soku_reservoir_model.vti")); X, Y = np.meshgrid(G["x"], G["y"], indexing="ij")
    for k, v in {**R_["maps"], **R_.get("sim_maps", {})}.items(): pd.DataFrame({"x": X.ravel(), "y": Y.ravel(), k: np.asarray(v).ravel()}).to_csv(os.path.join(out_dir, f"map_{k}.csv"), index=False)
    R_["L"].to_csv(os.path.join(out_dir, "well_layers.csv"), index=False); R_["blind"].to_csv(os.path.join(out_dir, "blind_well_test.csv"), index=False); R_["well_tie"].to_csv(os.path.join(out_dir, "well_tie.csv"), index=False)
    if "SYNTHETIC" in R_["seis_source"]: R.write_geo_segy(os.path.join(out_dir, "soku_synthetic_seismic.sgy"), R_["seis_t"], G["x"], G["y"], R_["t_ms"][0], R_["cfg"]["dt_ms"])
    summ = dict(cfg={k: v for k, v in R_["cfg"].items()}, seis_source=R_["seis_source"], tdr_diag=R_["tdr_diag"], inv_qc=R_["inv_qc"], stoiip=R_.get("stoiip"), stoiip_mean_model=R_["stoiip_mean_model"], amp_scale=R_["amp_scale"], segy_info=R_["segy_info"],
                vario={k: {a: float(b) for a, b in v["vario"].items() if a in ("var", "len_ft", "nugget")} for k, v in R_["props"].items()}, seis_regression={k: v for k, v in R_.items() if k.startswith("seis_regression")}, elapsed_s=R_["elapsed_s"])
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
