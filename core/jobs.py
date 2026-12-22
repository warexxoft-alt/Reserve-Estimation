"""Heavy / native-library jobs, written as plain top-level functions so they can run in an isolated worker (core.isolate)."""
import os, sys, time, platform, numpy as np, pandas as pd
from . import petro, ml, stats as st_, seis, libs, io as cio

TARGETS = {"DTS_JN (shear slowness)": ("DTS_JN", ["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT"]), "RHOB (bulk density)": ("RHOB", ["DTC_JN", "GR_JN"])}

def benchmark_job(tgt, scheme, k, buffer, fast, seed, use_dl, dl_epochs, rwv, rhoma, df):
    """Cross-validated model comparison (the 'ML benchmark' tab)."""
    dd = petro.enrich(df, rw=rwv, rho_ma=rhoma); dd["LRT"] = np.log10(dd.RT.clip(lower=0.1)) if "RT" in dd else np.nan
    yname, feats = TARGETS[tgt]; A = dd[feats + [yname, "VP"]].dropna(); depth = A.index.values; X = A[feats].values; y = A[yname].values
    if len(y) < 5 * k: raise ValueError(f"Only {len(y)} complete rows for {k} folds; lower k or check the curves.")
    prior = (304800 / np.clip(petro.castagna_vs(A.VP.values), 100, None)) if yname == "DTS_JN" else petro.gardner_rho(A.VP.values)
    folds = ml.blocked_folds(depth, k, buffer) if scheme.startswith("Spatial") else ml.random_folds(len(y), k, seed)
    folds = [(tr, te) for tr, te in folds if len(tr) > 10 and len(te) > 0]
    if not folds: raise ValueError("The buffer removes all training data; lower the buffer or k.")
    models = ml.model_zoo(seed, fast); oof, fid, wts, tm = ml.run_cv(X, y, depth, models, folds, prior=prior)
    oof["Hybrid-Avg(ET,GB,RF)"] = np.mean([oof["ExtraTrees"], oof["GradBoost"], oof["RandomForest"]], 0)
    oof["Industry empirical (" + ("Castagna" if yname == "DTS_JN" else "Gardner") + ")"] = prior; dl_note = ""
    if use_dl:
        if not ml.torch_ok(): dl_note = "torch is not installed: U-Net/FNO skipped."
        else:
            from sklearn.preprocessing import StandardScaler
            for kind in ("UNet", "FNO"):
                p = np.full(len(y), np.nan)
                for tr, te in folds: sc = StandardScaler().fit(X[tr]); p[te] = ml.fit_predict_net(kind, sc.transform(X[tr]), y[tr], sc.transform(X[te]), epochs=dl_epochs, seed=seed)
                oof[kind + "1D"] = p
    mets = pd.DataFrame({m: st_.metrics(y[fid >= 0], v[fid >= 0], k=len(feats)) for m, v in oof.items() if np.isfinite(v[fid >= 0]).all()}).T
    return dict(y=y, depth=depth, X=X, feats=feats, oof=oof, fid=fid, wts=wts, tm=tm, mets=mets, prior=prior, yname=yname, ftab=ml.fold_table(y, oof, fid), note=dl_note)

def rockphysics_job(Sw, P_MPa, Cn): return libs.rockphysics_templates(Sw=Sw, P_MPa=P_MPa, Cn=Cn)

def seismic_volume_job(ai, twt, f0, out_sgy, nx=16, ny=16, bits=4):
    """Synthetic 3-D volume -> SEG-Y (segyio) -> .sgz (seismic-zfp); the native writers run here."""
    tt, vol = seis.synth_volume(np.asarray(ai), np.asarray(twt), nx, ny, f0); seis.write_segy(out_sgy, vol); msg = {}
    try: a1, a2, how = seis.zfp_compress(out_sgy, out_sgy + ".sgz", bits); msg = dict(zfp=(a1, a2, how))
    except Exception as e: msg = dict(zfp_error=f"{type(e).__name__}: {e}")
    return tt, vol, os.path.getsize(out_sgy), msg

# ---------------------------------------------------------------- diagnostics probes (each runs in its own process)
def _stamp(): 
    try: import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 1024 ** 2)
    except Exception:
        try: import psutil; return psutil.Process().memory_info().peak_wset / 2 ** 20
        except Exception: return float("nan")
def probe_env():
    import importlib; v = {}
    for m in ("numpy", "scipy", "pandas", "sklearn", "streamlit", "plotly", "matplotlib", "torch", "segyio", "seismic_zfp", "rockphypy", "gstools", "numba", "pyvista", "vtk"):
        try: v[m] = getattr(importlib.import_module(m), "__version__", "ok")
        except Exception as e: v[m] = f"MISSING ({type(e).__name__})"
    return dict(python=sys.version.split()[0], platform=platform.platform(), cpus=os.cpu_count(), versions=v)
def probe_matplotlib():
    import matplotlib, matplotlib.pyplot as plt; plt.figure(); plt.plot([1, 2]); plt.close("all"); return f"backend={matplotlib.get_backend()} (worker forces Agg). In the app, MPLBACKEND=Agg is set at start-up."
def probe_threads_matplotlib_gui():
    """Shows whether the *configured* matplotlib backend is a GUI backend (would crash when used from Streamlit's script thread)."""
    os.environ.pop("MPLBACKEND", None); import matplotlib; b = matplotlib.get_backend(); return f"default backend without MPLBACKEND: {b}" + ("  <- GUI backend: plotting from Streamlit threads can kill the process; the app now forces Agg" if b.lower() not in ("agg", "svg", "pdf", "ps", "cairo", "template") else "")
def probe_sklearn_torch():
    import numpy as np; from sklearn.ensemble import RandomForestRegressor
    X = np.random.rand(200, 4); y = X.sum(1); RandomForestRegressor(50, n_jobs=-1, random_state=0).fit(X, y)
    try: import torch
    except Exception as e: return f"torch not installed ({type(e).__name__}): U-Net/FNO unavailable, everything else fine"
    t = torch.nn.Linear(4, 1); l = t(torch.tensor(X, dtype=torch.float32)).sum(); l.backward(); RandomForestRegressor(50, n_jobs=-1, random_state=0).fit(X, y); return f"torch {torch.__version__} + sklearn OK, threads={torch.get_num_threads()}"
def probe_rockphypy(): r = libs.rockphysics_templates(Sw=.8, P_MPa=20, Cn=8); return f"templates {r.shape}, Vp range {r.Vp.min():.0f}-{r.Vp.max():.0f} m/s"
def probe_segyio_zfp():
    d = seis.workdir(); p = os.path.join(d, "diag.sgy"); vol = np.random.default_rng(0).normal(size=(8, 8, 120)).astype("f4"); seis.write_segy(p, vol); a1, a2, how = seis.zfp_compress(p, p + ".sgz", 4); return f"segyio write OK; {how}: {a1} -> {a2} bytes"
def probe_benchmark_small():
    from . import config as C; df, _ = cio.read_las(os.path.join(C.DATA, "Soku_13las.las")); t = time.time(); r = benchmark_job("DTS_JN (shear slowness)", "Spatial-blocked", 3, 10.0, True, 0, False, 10, 0.05, 2.65, df); return f"3-fold benchmark OK in {time.time() - t:.1f} s; best RMSE {r['mets'].RMSE.min():.2f}"
def probe_benchmark_dl():
    from . import config as C; df, _ = cio.read_las(os.path.join(C.DATA, "Soku_13las.las")); t = time.time(); r = benchmark_job("DTS_JN (shear slowness)", "Spatial-blocked", 3, 10.0, True, 0, True, 10, 0.05, 2.65, df); return f"benchmark incl. U-Net/FNO OK in {t and time.time() - t:.1f} s; {r['note'] or 'DL models: ' + str([m for m in r['mets'].index if '1D' in m])}"
PROBES = [("Environment and versions", "probe_env"), ("Matplotlib backend", "probe_matplotlib"), ("Default matplotlib backend (GUI check)", "probe_threads_matplotlib_gui"), ("scikit-learn + torch together", "probe_sklearn_torch"),
          ("Rock physics (rockphypy)", "probe_rockphypy"), ("SEG-Y write + seismic-zfp", "probe_segyio_zfp"), ("ML benchmark, small", "probe_benchmark_small"), ("ML benchmark with U-Net/FNO", "probe_benchmark_dl")]

# ---------------------------------------------------------------- self-test jobs for the crash guard (used by tests/test_isolate.py)
def selftest_ok(x): return x * 2
def selftest_raise(): raise ValueError("boom")
def selftest_segfault():
    import ctypes; ctypes.string_at(0)
def selftest_abort(): os.abort()
def selftest_omp():
    sys.stderr.write("OMP: Error #15: Initializing libiomp5md.dll, but found libomp140.x86_64.dll already initialized.\n"); sys.stderr.flush(); os._exit(3)
