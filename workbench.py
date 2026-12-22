"""Well & rock-physics workbench (16 analysis tabs in 5 groups). Executed by the app shell (app.py) after sign-in; not meant to be run directly.
v9: grouped navigation, section guides, tooltips on every control, registry-linked data sources, HD export settings and advanced plots."""
import json, os, io, time, warnings, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
warnings.filterwarnings("ignore")
from core import isolate as iso, jobs, config as C, ingest as I, tabs_reservoir as TR, tabs_extra as TX, io as cio, petro, ml, stats as st_, reserves as rv, seis, fits, viz, libs, style, hd, tips, registry as RG, ui
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); T = tips.T
def show(fig, **kw):
    """Render a Plotly figure in the publication style; the camera button exports PNG/SVG at the quality chosen in the sidebar (Plot quality)."""
    hd.show(fig)

def _crash(what, e):
    """Explain a crashed worker; the app itself keeps running."""
    st.error(f"**{what}** crashed in its isolated worker, so the app stayed alive. {e}"); st.info(e.hint)
    with st.expander("Worker output (stderr tail)"): st.code(e.stderr or "(empty)")
    st.caption("Open *System diagnostics* in the navigation to test each component on this machine.")
@st.cache_data(show_spinner=False)
def _rockphysics(Sw, P, Cn): return iso.call("core.jobs:rockphysics_job", Sw, P, Cn, timeout=600)

# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False)
def _read_las_path(path, mtime): return cio.read_las(path)
@st.cache_data(show_spinner=False)
def _load_las_bytes(b, name): return cio.read_las(io.BytesIO(b))
@st.cache_data(show_spinner="Reading SEG-Y (decimated cube for the older tabs) ...")
def _segy_cached(path, mtime): return I.segy_legacy(path)

def sidebar_data():
    """Sidebar: data source, optional files, parameters and plot quality. Returns df, meta, pth, segy, unrst, rok, rw, rho_ma, seed, fast."""
    sb = st.sidebar; RG.apply_roles(st.session_state); recs = RG.all_records(); las_reg = {k: r for k, r in recs.items() if r["kind"] == "las" and r.get("status") != "missing"}
    df = meta = None; src_label = ""
    with sb.expander("1 · Well-log source", expanded=True):
        src = st.radio("Source", ["Bundled: Soku-13", "Registered in Data hub", "Upload LAS", "From URL"], key="src", help=T["src"], label_visibility="collapsed")
        try:
            if src == "Bundled: Soku-13": df, meta = cio.read_las(os.path.join(DATA, "Soku_13las.las")); src_label = "Soku_13las.las (bundled)"
            elif src == "Registered in Data hub":
                if not las_reg: st.info("No LAS registered yet. Add one in the **Data hub** page (Register / update).")
                else:
                    nm = st.selectbox("Registered LAS", list(las_reg), format_func=lambda n: f"{n} · v{las_reg[n].get('version', 1)}", help="Files registered in the Data hub. Updating a file there refreshes it here.")
                    df, meta = _read_las_path(las_reg[nm]["path"], os.path.getmtime(las_reg[nm]["path"])); src_label = f"{nm} (v{las_reg[nm].get('version', 1)})"
            elif src == "Upload LAS":
                f = st.file_uploader("LAS file", type=["las", "LAS"], help="Registered in the Data hub as you click the button, so it keeps its version history.")
                if f and st.button("Register and use", key="wb_reg_las"):
                    rec, act, dif = RG.register_upload(f); st.session_state["wb_las"] = rec["path"]; st.toast(f"{rec['name']}: {act}" + (f" ({'; '.join(dif)})" if dif else ""))
                if st.session_state.get("wb_las") and os.path.exists(st.session_state["wb_las"]): df, meta = _read_las_path(st.session_state["wb_las"], os.path.getmtime(st.session_state["wb_las"])); src_label = os.path.basename(st.session_state["wb_las"])
            else:
                links = json.load(open(os.path.join(DATA, "links.json"))); url = st.text_input("LAS URL (https)", value=links.get("LAS well log", ""))
                if url and st.button("Download"): st.session_state["url_las"] = cio.fetch_url(url, 100)
                if "url_las" in st.session_state: df, meta = _load_las_bytes(st.session_state["url_las"], "url"); src_label = "downloaded LAS"
        except Exception as e: st.error(f"Could not read LAS: {e}")
    pth = segy = unrst = rok = None
    with sb.expander("2 · Optional files"):
        f = st.file_uploader("Deviation file (.pth)", type=["pth"], help=T["role_deviation"]); dp = st.session_state.get("deviation_path")
        try: pth = cio.read_pth(f) if f else (cio.read_pth(dp) if dp else (cio.read_pth(os.path.join(DATA, "SOKU-013.pth")) if src.startswith("Bundled") else None))
        except Exception as e: st.warning(f"Deviation file: {e}")
        f = st.file_uploader("SEG-Y volume (.sgy/.segy)", type=["sgy", "segy"], help="Streamed to disk and registered in the Data hub; becomes the active seismic.")
        if f and st.button("Register as active seismic", key="wb_reg_segy"):
            try: rec, act, dif = RG.register_upload(f); RG.set_use(rec["name"], "active_seismic"); RG.apply_roles(st.session_state); st.toast(f"{rec['name']}: {act}")
            except Exception as e: st.error(f"SEG-Y: {e}")
        ap = st.session_state.get("active_segy")
        try:
            if ap and os.path.exists(ap): segy = _segy_cached(ap, os.path.getmtime(ap)); st.caption(f"Active SEG-Y: **{os.path.basename(ap)}** ({I.human(os.path.getsize(ap))}). Older tabs use a decimated cube; the Reservoir tab reads traces directly.")
            else: st.caption("No active SEG-Y (the Reservoir model uses a synthetic seismic).")
        except Exception as e: st.warning(f"SEG-Y: {e}")
        unrst = st.file_uploader("Eclipse/OPM UNRST (binary)", type=["unrst", "UNRST"]); rok = st.file_uploader("ROKDOC archive (.rok)", type=["rok"])
        st.caption("Files up to 10 GB, extra wells, local paths, URLs: open the **Data hub** page.")
    with sb.expander("3 · Parameters", expanded=True):
        rw = st.number_input("Rw (ohm·m) for Archie", 0.01, 1.0, 0.05, 0.01, help=T["rw"]); rho_ma = st.number_input("Matrix density (g/cc)", 2.5, 2.9, 2.65, 0.01, help=T["rho_ma"])
        seed = st.number_input("Random seed", 0, 9999, 0, help=T["seed"]); fast = st.checkbox("Fast mode (fewer trees/epochs)", True, help=T["fast"])
    with sb.expander("4 · Plot quality (HD export)"):
        c = st.columns(2); c[0].selectbox("Format", ["png", "svg", "jpeg", "webp"], key="hd_fmt", help=T["hd_fmt"]); c[1].select_slider("Scale", [1, 2, 3, 4, 6, 8], 4, key="hd_scale", help=T["hd_scale"])
        c = st.columns(2); c[0].number_input("Width px", 600, 4000, 1400, 100, key="hd_width", help=T["hd_w"]); c[1].number_input("Height px", 400, 3000, 800, 100, key="hd_height", help=T["hd_h"])
        st.slider("Font size", 12, 22, 14, key="hd_font", help=T["hd_font"]); st.caption("Use the camera icon on any plot. SVG is resolution-independent. Plots use a white background, no grid, 1.5 pt lines.")
    return df, meta, pth, segy, unrst, rok, rw, rho_ma, seed, fast, src_label

df, meta, pth, segy, unrst, rok, rw, rho_ma, seed, fast, src_label = sidebar_data()
if df is None: ui.header("Well & rock-physics workbench", "Well + seismic integration · spatially blocked validation · conformal uncertainty · Monte-Carlo reserves", ("16 tabs · 5 groups",)); st.info("Choose a data source in the sidebar (the bundled Soku-13 log needs no upload)."); st.stop()
ui.side_card(f"<b>Active well log</b><br>{src_label}<br>{meta['n']:,} samples · {len(df.columns)} curves<br>{meta['start']:.0f}–{meta['stop']:.0f} {meta['index_unit']}")
ui.header("Well & rock-physics workbench", "Well + seismic integration · spatially blocked validation · conformal uncertainty · Monte-Carlo reserves", ("16 tabs · 5 groups", "HD plots", "tooltips"))
d = petro.enrich(df, rw=rw, rho_ma=rho_ma)
GROUPS = {"Data": ["Guide", "Data & QC", "Data hub (≤10 GB)"], "Petrophysics & rock physics": ["Petrophysics", "Rock physics & seismic", "Industry benchmark"],
          "Machine learning & statistics": ["ML benchmark", "Significance & GOF", "Probabilistic & Bayesian"], "Reserves & geostatistics": ["Uncertainty & reserves", "Multi-well & cross-well", "Geostatistics & VTK", "Reservoir model (Soku)"],
          "Visualisation & reference": ["Visualisation 1D–9D", "Libraries", "References"]}
SECTIONS = [s for g in GROUPS.values() for s in g]
# Only the selected section is executed: heavy sections (rock physics, benchmark, Bayesian, kriging ...) do not run on every interaction.
GRP = st.radio("Area", list(GROUPS), horizontal=True, key="wb_group", label_visibility="collapsed", help="Five areas group the 16 tabs. Only the selected tab is computed.")
NAME = st.radio("Section", GROUPS[GRP], horizontal=True, key="wb_section", label_visibility="collapsed"); SEL = SECTIONS.index(NAME)
if NAME not in ("Guide", "References"): ui.section_info(NAME, tips.GUIDE, GRP)
# NOTE: section numbers below follow the order of the v8 list (kept so the code blocks stay stable)
SEL = ["Guide", "Data & QC", "Petrophysics", "Rock physics & seismic", "ML benchmark", "Significance & GOF", "Uncertainty & reserves", "Visualisation 1D–9D", "Industry benchmark", "Libraries", "References", "Multi-well & cross-well", "Probabilistic & Bayesian", "Geostatistics & VTK", "Data hub (≤10 GB)", "Reservoir model (Soku)"].index(NAME)
# ------------------------------------------------------------------ guide
if SEL == 0:
    st.markdown(open(os.path.join(HERE, "TUTORIAL.md")).read() if os.path.exists(os.path.join(HERE, "TUTORIAL.md")) else "Tutorial missing.")

# ------------------------------------------------------------------ data & QC
if SEL == 1:
    c1, c2 = st.columns(2); c1.metric("Well", meta["well"]); c1.metric("Depth range", f"{meta['start']:.0f}–{meta['stop']:.0f} {meta['index_unit']}")
    c2.metric("Samples", f"{meta['n']:,}"); c2.metric("Curves", len(df.columns))
    cov = pd.DataFrame({"valid": df.notna().sum(), "pct": (100 * df.notna().mean()).round(1), "min": df.min(), "p50": df.median(), "max": df.max(), "unit": pd.Series(meta["units"])})
    st.dataframe(cov, width="stretch")
    T_ = st.tabs(["Coverage", "Correlation", "Distributions", "Well path"])
    with T_[0]: show(hd.completeness(df))
    with T_[1]:
        c_ = st.columns([2, 1]); cs_ = c_[0].multiselect("Curves", [c for c in d.columns if d[c].notna().sum() > 300], [c for c in ["GR_JN", "DTC_JN", "DTS_JN", "RHOB", "TNPH", "RT", "VSH", "PHIND", "SW", "AI"] if c in d], help="Curves in the correlation matrix. Order follows hierarchical clustering, so related curves sit together.")
        mth = c_[1].radio("Method", ["spearman", "pearson"], horizontal=True, help="Spearman uses ranks (robust to outliers and monotonic non-linearity); Pearson measures linear correlation.")
        if len(cs_) >= 3: show(hd.corr_clustered(d, cs_, mth))
    with T_[2]:
        cs2 = st.multiselect("Curves to compare", [c for c in d.columns if d[c].notna().sum() > 300], [c for c in ["GR_JN", "DTC_JN", "RHOB", "TNPH", "PHIND", "SW"] if c in d], help="Distributions are robust-scaled so curves with different units can share one axis.", key="qc_dist")
        if cs2: show(hd.ridgeline(d, cs2))
    out_of_range = {c: int(((df[c] > df[c].quantile(.999) * 10) | (df[c] < 0)).sum()) for c in df.columns}; st.write("Spike/negative flags (value >10× the 99.9th percentile or <0):", {k: v for k, v in out_of_range.items() if v})
    with T_[3]:
        if pth is not None: show(viz.well_path_3d(pth)); st.caption("Path columns are inferred as x, y, z (m) and MD (ft); confirm against your survey header.")
        else: st.info("No deviation survey for this source. Add a .pth in the sidebar or the Data hub.")
    if rok is not None:
        try: eq, tabs = cio.read_rok(rok); st.write(f"ROKDOC archive: {len(eq)} equations (e.g. {', '.join(eq[:6])}…); tables with rows: {tabs}")
        except Exception as e: st.error(e)
    if unrst is not None:
        try: u = cio.read_unrst(unrst); st.write({k: v.shape for k, v in u.items()})
        except Exception as e: st.error(e)
    st.download_button("Download enriched logs (CSV)", d.to_csv().encode(), "enriched_logs.csv")

# ------------------------------------------------------------------ petrophysics
if SEL == 2:
    cur = [c for c in ["GR_JN", "DTC_JN", "DTS_JN", "RHOB", "TNPH", "RT", "VSH", "PHIND", "SW", "AI"] if c in d]; sel = st.multiselect("Curves", list(d.columns), default=cur[:8], help=T["curves"])
    lo, hi = st.slider("Depth window", float(d.index.min()), float(d.index.max()), (float(d.index.min()), float(d.index.max())), help=T["depth_win"]); w = d.loc[lo:hi]
    if sel: show(viz.log_panel(w, sel), width="stretch")
    if {"VSH", "PHIND", "SW"} <= set(d):
        c1, c2, c3 = st.columns(3); vsh_c = c1.slider("Vsh cutoff", 0.05, 0.8, 0.35, help=T["vsh_c"]); phi_c = c2.slider("Porosity cutoff", 0.02, 0.25, 0.10, help=T["phi_c"]); sw_c = c3.slider("Sw cutoff", 0.2, 1.0, 0.65, help=T["sw_c"])
        flag = (w.VSH < vsh_c) & (w.PHIND > phi_c) & (w.SW < sw_c); step = float(np.median(np.diff(w.index))); res = w[flag]
        st.write(pd.DataFrame({"gross (ft)": [len(w.dropna(subset=["PHIND"])) * step], "net pay (ft)": [len(res) * step], "NTG": [len(res) / max(len(w.dropna(subset=["PHIND"])), 1)],
                               "mean φ": [res.PHIND.mean()], "mean Sw": [res.SW.mean()], "mean Vsh": [res.VSH.mean()]}).round(3))
        pt = st.tabs(["Cumulative net pay", "Pickett", "Buckles", "Neutron–density", "Porosity vs Sw (density)"])
        with pt[0]: show(hd.netpay_cum(w, flag, step))
        with pt[1]:
            c_ = st.columns(3); a_ = c_[0].number_input("a", .5, 2.0, 1.0, .05, help="Archie tortuosity factor."); m_ = c_[1].number_input("m", 1.5, 2.5, 2.0, .05, help="Cementation exponent."); n_ = c_[2].number_input("n", 1.5, 2.5, 2.0, .05, help="Saturation exponent."); show(hd.pickett(w, rw, a_, m_, n_))
        with pt[2]: show(hd.buckles(w)); st.caption("Points along one hyperbola share bulk-volume water, which is the signature of an interval at irreducible water saturation.")
        with pt[3]: show(hd.neutron_density(w))
        with pt[4]: show(hd.density_xplot(w, "PHIND", "SW", "VSH", "Water saturation against porosity (density colour = Vsh)"))

# ------------------------------------------------------------------ rock physics & seismic
if SEL == 3:
    st.subheader("Rock-physics templates (rockphypy + Gassmann)")
    c = st.columns(4); Sw = c[0].slider("Water saturation", 0.0, 1.0, 0.8, help=T["Sw"]); P = c[1].slider("Effective stress (MPa)", 5, 60, 20, help=T["P"]); Cn = c[2].slider("Coordination number", 4, 12, 8, help=T["Cn"])
    try:
        rp = _rockphysics(Sw, P, Cn); rt = st.tabs(["Vp–porosity", "Well data over templates", "3-D space"])
        with rt[0]: show(px.line(rp, x="phi", y="Vp", color="model", labels=dict(phi="Porosity", Vp="Vp (m/s)")).update_layout(height=520))
        with rt[1]: show(hd.template_density(rp, d)); st.caption("Blue = density of well samples; lines = soft-sand, stiff-sand and constant-cement templates (markers every 0.01 porosity). Units: AI in g/cc·m/s.")
        with rt[2]: show(hd.template_3d(rp, d))
    except iso.WorkerCrash as e: _crash("Rock-physics templates (rockphypy)", e)
    except Exception as e: st.error(f"rockphypy: {type(e).__name__}: {e}")
    st.subheader("Synthetic seismogram & seismic")
    if {"AI", "DTC_JN"} <= set(d):
        a = d.dropna(subset=["AI"]); f0 = st.slider("Ricker peak frequency (Hz)", 10, 80, 30, help=T["f0"])
        twt = seis.tdr_from_sonic(a.index.values, a.DTC_JN.interpolate().values) + 2 * 0; t, tr, rc = seis.synth_trace(a.AI.values, twt - twt.min(), f0)
        show(hd.seismogram_panel(t, tr, rc)); fr, am = seis.spectrum(tr, 0.002); show(px.line(x=fr, y=am, labels=dict(x="Frequency (Hz)", y="Amplitude"), title="Amplitude spectrum of the synthetic").update_layout(height=380))
        if st.button("Build synthetic 3D volume → SEG-Y → ZFP"):
            tmp = os.path.join(seis.workdir(), "synthetic.sgy")
            try:
                with st.spinner("Building volume and writing SEG-Y / ZFP in an isolated worker ..."): tt, vol, nbytes, msg = iso.call("core.jobs:seismic_volume_job", a.AI.values, (twt - twt.min()), f0, tmp, timeout=900)
                show(viz.seismic_section(vol, tt)); st.success(f"SEG-Y written ({nbytes/1e6:.2f} MB) at {tmp}")
                if "zfp" in msg: a1, a2, how = msg["zfp"]; (st.success if how.startswith("seismic-zfp") else st.warning)(f"{how}: {a1/1e6:.2f} MB → {a2/1e6:.2f} MB (ratio {a1/a2:.1f})")
                else: st.warning(f"Compression failed: {msg.get('zfp_error')}")
            except iso.WorkerCrash as e: _crash("SEG-Y / seismic-zfp writer", e)
            except Exception as e: st.error(f"{type(e).__name__}: {str(e)[-600:]}")
    if segy is not None:
        st.subheader(f"Uploaded SEG-Y ({segy['mode']}, {segy['ntr']} traces, dt={segy['dt_ms']} ms)"); v = segy["data"]; show(viz.seismic_section(v, segy["twt"] / 1000.0), width="stretch")
        trs = v.reshape(-1, v.shape[-1]); fr, am = seis.spectrum(trs[len(trs) // 2], segy["dt_ms"] / 1000); show(px.line(x=fr, y=am, title="Amplitude spectrum, central trace"), width="stretch")

# ------------------------------------------------------------------ ML benchmark
TARGETS = {"DTS_JN (shear slowness)": ("DTS_JN", ["DTC_JN", "GR_JN", "TNPH", "RHOB", "LRT"]), "RHOB (bulk density)": ("RHOB", ["DTC_JN", "GR_JN"])}
TARGETS = jobs.TARGETS
@st.cache_data(show_spinner=False)
def run_benchmark(tgt, scheme, k, buffer, fast, seed, use_dl, dl_epochs, rwv, rhoma, _df):
    """Runs core.jobs.benchmark_job in an isolated worker (a native crash or out-of-memory cannot kill the app)."""
    return iso.call("core.jobs:benchmark_job", tgt, scheme, k, buffer, fast, seed, use_dl, dl_epochs, rwv, rhoma, _df, timeout=3600)
if SEL == 4:
    if not {"RT", "VP"} <= set(d): st.warning("Needs DTC, resistivity and GR curves.")
    c = st.columns(6); tgt = c[0].selectbox("Target", list(TARGETS), help=T["target"]); scheme = c[1].selectbox("CV scheme", ["Spatial-blocked", "Random"], help=T["scheme"]); k = c[2].slider("k folds", 3, 10, 5, help=T["kfold"])
    buf = c[3].number_input("Buffer (depth units)", 0.0, 100.0, 10.0, help=T["buffer"]); use_dl = c[4].checkbox("Include U-Net / FNO (torch)", False, help=T["dl"]); ep = c[5].slider("DL epochs", 10, 150, 40, help=T["epochs"])
    if st.button("Run benchmark", type="primary"):
        try:
            with st.spinner("Running the benchmark in an isolated worker (first call imports the libraries; a few tens of seconds) ..."): st.session_state["bm"] = run_benchmark(tgt, scheme, k, buf, fast, seed, use_dl, ep, rw, rho_ma, df); st.session_state["bm_cfg"] = (tgt, scheme)
        except iso.WorkerCrash as e: _crash("ML benchmark", e)
        except iso.WorkerError as e: st.error("The benchmark raised an error:"); st.code(str(e)[-1800:])
        except Exception as e: st.error(f"{type(e).__name__}: {e}")
    if "bm" in st.session_state:
        R = st.session_state["bm"]; st.caption(f"Result for: {st.session_state['bm_cfg']}")
        if R.get("note"): st.warning(R["note"])
        st.dataframe(R["mets"][["RMSE", "MAE", "R2", "adjR2", "Bias", "MAPE", "CCC"]].sort_values("RMSE").round(4), width="stretch")
        c1, c2 = st.columns(2); c1.plotly_chart(viz.bar_metric(R["mets"], "RMSE"), width="stretch"); c2.plotly_chart(viz.fold_box(R["ftab"]), width="stretch")
        m = st.selectbox("Diagnostics for model", list(R["oof"]), index=list(R["oof"]).index("Hybrid-Avg(ET,GB,RF)")); p = R["oof"][m]; ok = np.isfinite(p)
        show(viz.residual_panel(R["y"][ok], p[ok], R["depth"][ok], m), width="stretch")
        st.write("Stack weights per outer fold (inner blocked CV)"); st.dataframe(R["wts"].round(3))
        show(viz.radar(R["mets"], ["RMSE", "MAE", "R2", "CCC"]), width="stretch")

# ------------------------------------------------------------------ significance
if SEL == 5:
    if "bm" not in st.session_state: st.info("Run the benchmark first.")
    else:
        R = st.session_state["bm"]; ref = [k for k in R["oof"] if k.startswith("Industry")][0]; names = [k for k in R["oof"] if k != ref]
        A_ = st.selectbox("Model A (tested against reference)", names, index=names.index("Hybrid-Avg(ET,GB,RF)")); B_ = st.selectbox("Reference", [ref] + names, index=0)
        ea, eb = R["y"] - R["oof"][B_], R["y"] - R["oof"][A_]; t = st_.paired_tests(ea, eb); st.write(pd.Series(t).to_frame("value").T.round(5))
        fa = R["ftab"][R["ftab"].model == A_].set_index("fold").RMSE; fb = R["ftab"][R["ftab"].model == B_].set_index("fold").RMSE
        if len(fa) == len(fb) and len(fa) > 1:
            tc, pc = st_.corrected_resampled_t((fb - fa).values, int(.8 * len(R["y"])), int(.2 * len(R["y"]))); st.write(f"Nadeau–Bengio corrected resampled t over folds: t={tc:.3f}, p={pc:.4f} (fold-level, accounts for overlapping training sets)")
        st.caption("The sample-level paired t / Wilcoxon p-values treat 1,300+ autocorrelated depth samples as independent and are therefore far too optimistic; weight the fold-level corrected test and block-bootstrap CI more.")
        lo_, hi_ = st_.boot_ci(R["y"], R["oof"][A_]); st.write(f"Moving-block bootstrap 95% CI for RMSE of {A_}: [{lo_:.3f}, {hi_:.3f}]")
        allp = {m: st_.paired_tests(R["y"] - R["oof"][ref], R["y"] - R["oof"][m])["p_t"] for m in names}; ptab = pd.DataFrame({"p_t": allp}); ptab["p_holm"] = st_.holm(ptab.p_t.values); st.write("All models vs industry reference (Holm-adjusted):"); st.dataframe(ptab)
        g = st_.gof_residuals(R["y"] - R["oof"][A_]); q, pq = st_.ljung_box(R["y"] - R["oof"][A_]); st.write("Goodness-of-fit of residuals"); st.dataframe(pd.Series({**g, "LjungBox_Q": q, "LjungBox_p": pq}).to_frame("value").round(5))
        m = st_.regression_ftest(R["y"], R["X"]); st.write(f"OLS baseline: F={m.fvalue:.1f}, p={m.f_pvalue:.3g}, R²={m.rsquared:.4f}, adj R²={m.rsquared_adj:.4f}"); st.dataframe(pd.DataFrame({"coef": m.params, "t": m.tvalues, "p": m.pvalues}, index=["const"] + R["feats"]).round(5))
        alpha = st.slider("Conformal α", 0.02, 0.4, 0.1, help=T["alpha"]); lo_, hi_, q_, ev = ml.conformal_scale_adaptive(R["y"], R["oof"][A_], R["depth"], R["X"], alpha, seed=seed); rep = ml.interval_report(R["y"], lo_, hi_, ev, alpha); st.write(rep)
        fig = go.Figure(); fig.add_trace(go.Scatter(x=R["depth"][ev], y=hi_[ev], line=dict(width=0), showlegend=False)); fig.add_trace(go.Scatter(x=R["depth"][ev], y=lo_[ev], fill="tonexty", name="interval", line=dict(width=0))); fig.add_trace(go.Scatter(x=R["depth"], y=R["y"], mode="markers", marker=dict(size=3), name="observed")); show(fig, width="stretch")

# ------------------------------------------------------------------ uncertainty & reserves
if SEL == 6:
    st.subheader("Monte-Carlo STOIIP (illustrative; area, thickness and Bo are YOUR inputs)")
    if {"VSH", "PHIND", "SW"} <= set(d):
        net = d[(d.VSH < .35) & (d.PHIND > .10)].dropna(subset=["PHIND", "SW"]); ntg = len(net) / max(d.PHIND.notna().sum(), 1)
        c = st.columns(5); A_ = c[0].number_input("Area km²", 0.1, 500.0, 12.0, help=T["area"]); H_ = c[1].number_input("Gross thickness m", 1.0, 500.0, 60.0, help=T["gross"]); Bo = c[2].number_input("Bo", 1.0, 2.5, 1.25, help=T["bo"]); rmse_ratio = c[3].slider("ML residual sd / field sd", 0.1, 1.0, 0.45, help=T["shrink"]); n = c[4].select_slider("Samples", [5000, 20000, 50000], 20000, help=T["nmc"])
        sets = {"Well-only (logged variability)": (net.PHIND.std(), net.SW.std()), "Hybrid (shrunk sd)": (net.PHIND.std() * rmse_ratio, net.SW.std() * rmse_ratio)}; samples = {}; rows = {}
        for k_, (a, b) in sets.items(): s = rv.mc_reserve(net.PHIND.mean(), a, net.SW.mean(), b, ntg, .08, A_, A_ * .15, H_, H_ * .13, Bo, .05, n, seed); samples[k_] = s; rows[k_] = rv.p_values(s) | {"URI": rv.uri(s)}
        st.dataframe(pd.DataFrame(rows).T.round(2)); show(viz.s_curve_cdf(samples), width="stretch")
        st.caption("φ and Sw inputs come from Soku-13 net-reservoir statistics; area, gross thickness, NTG variability and Bo are placeholders. Porosity and Sw here use density–neutron porosity and Archie with the Rw in the sidebar — no core calibration, so absolute volumes are NOT a reserves estimate.")
        st.subheader("Variogram & kriging of porosity along depth (gstools)")
        try:
            s_ = d.PHIND.dropna(); h, g, m = libs.variogram_1d(s_.index.values, s_.values, max_lag=150); fig = go.Figure(go.Scatter(x=h, y=g, mode="markers", name="empirical")); xs = np.linspace(0, h.max(), 100); fig.add_trace(go.Scatter(x=xs, y=m.variogram(xs), name="exponential fit")); show(fig, width="stretch"); st.write(f"sill={m.var:.4g}, range≈{m.len_scale:.1f}, nugget={m.nugget:.4g}")
        except Exception as e: st.warning(e)
        st.subheader("GRV from a structure surface (xtgeo) and gas PVT (neqsim)")
        try:
            yy, xx = np.mgrid[0:30, 0:30]; top = 2000 - 40 * np.exp(-((xx - 15) ** 2 + (yy - 15) ** 2) / 120); cont = st.slider("Contact depth (m)", 1965.0, 2005.0, 1990.0, help=T["contact"]); grv, _ = libs.grv_from_surface(top, cont); st.write(f"GRV of synthetic dome = {grv/1e6:.2f} ×10⁶ m³")
        except Exception as e: st.warning(e)
        try: st.write(libs.gas_pvt())
        except Exception as e: st.warning(f"neqsim: {e}")
    else: st.info("Needs GR, density/neutron and resistivity curves.")

# ------------------------------------------------------------------ visualisation
if SEL == 7:
    num = [c for c in d.columns if d[c].notna().sum() > 300]; dd = d[num].copy(); dd["MD"] = dd.index
    mode = st.radio("View", ["Fits: linear / polynomial / non-polynomial / S-curve", "2D–7D scatter (3D + colour, size, symbol, animation)", "8D–9D faceted scatter", "Parallel coordinates / SPLOM", "Point cloud (open3d / pyntcloud) & pyvista"], horizontal=False)
    if mode.startswith("Fits"):
        c = st.columns(2); xv = c[0].selectbox("x", num, index=num.index("DTC_JN") if "DTC_JN" in num else 0, help=T["vx"]); yv = c[1].selectbox("y", num, index=num.index("DTS_JN") if "DTS_JN" in num else 1, help=T["vy"])
        ok = dd[[xv, yv]].dropna(); fd = fits.fit_all(ok[xv].values, ok[yv].values); st.dataframe(fd.drop(columns="params").round(4)); show(viz.crossplot_fits(ok[xv].values, ok[yv].values, fd, forms=list(fd.form), xl=xv, yl=yv), width="stretch")
    elif mode.startswith("2D"):
        c = st.columns(4); x = c[0].selectbox("x", num, 0, help=T["vx"]); y = c[1].selectbox("y", num, 1, help=T["vy"]); z = c[2].selectbox("z (3D)", ["—"] + num, 0, help=T["vz"]); col = c[3].selectbox("colour (4D)", ["—"] + num, 0, help=T["vcol"])
        c = st.columns(4); sz = c[0].selectbox("size (5D)", ["—"] + num, 0, help=T["vsize"]); sy = c[1].selectbox("symbol (6D, binned)", ["—"] + num, 0, help=T["vsym"]); fr = c[2].selectbox("animation frame (7D, binned)", ["—"] + num, 0, help=T["vframe"])
        n_ = lambda v: None if v == "—" else v; show(viz.scatter_nd(dd, x, y, n_(z), n_(col), n_(sz), n_(sy), n_(fr)), width="stretch")
    elif mode.startswith("8D"):
        c = st.columns(5); x = c[0].selectbox("x", num, 0); y = c[1].selectbox("y", num, 1); col = c[2].selectbox("colour", num, 2); sz = c[3].selectbox("size", num, 3); sy = c[4].selectbox("symbol", num, 4)
        c = st.columns(3); fr = c[0].selectbox("frame", num, 5, help=T["vframe"]); fc = c[1].selectbox("facet column", num, 6, help=T["vfac"]); fro = c[2].selectbox("facet row (9th)", ["—"] + num, 0, help=T["vfacr"])
        show(viz.scatter_nd(dd, x, y, None, col, sz, sy, fr, fc, None if fro == "—" else fro), width="stretch"); st.caption("Nine variables are encoded at once (x, y, colour, size, symbol, frame, facet column, facet row, plus hover). This is a visual encoding, not a 9-D geometric space.")
    elif mode.startswith("Parallel"):
        cols = st.multiselect("Variables", num, default=num[:6]); colr = st.selectbox("Colour", num, 0)
        if len(cols) >= 2: show(viz.parallel(dd, cols, colr), width="stretch"); show(viz.splom(dd, cols[:6], colr), width="stretch")
        corr = dd[num].corr(); show(hd.corr_clustered(dd, [c for c in num if c != "MD"][:24]))
    else:
        try:
            a = d.dropna(subset=["AI"]) if "AI" in d else d.dropna(subset=["GR_JN"]); p = a.iloc[::3]; tv = cio.md_to_tvd(pth, p.index.values) if pth is not None else p.index.values * .3048
            rng = np.random.default_rng(0); n_ = len(p); xyz = np.c_[rng.normal(0, 20, (n_, 3))[:, :2] * 0 + np.c_[np.interp(p.index, pth.md_a_ft, pth.x_m) if pth is not None else np.zeros(n_), np.interp(p.index, pth.md_a_ft, pth.y_m) if pth is not None else np.zeros(n_)], tv]
            sc = (p.AI if "AI" in p else p.GR_JN).values; info, vp = libs.pointcloud_stats(xyz, sc); st.write(info); show(px.scatter_3d(x=xyz[:, 0], y=xyz[:, 1], z=-xyz[:, 2], color=sc, opacity=.7).update_layout(height=550), width="stretch")
        except Exception as e: st.warning(f"point cloud: {e}")
        try:
            tt, vol = seis.synth_volume(np.interp(np.linspace(0, 1, 400), np.linspace(0, 1, len(d.AI.dropna())), d.AI.dropna().values), np.linspace(0, 1, 400), 12, 12); png = libs.pyvista_png(vol); st.image(png, caption="pyvista orthogonal slices of the synthetic volume (off-screen render)")
        except Exception as e: st.warning(f"pyvista: {e}")

# ------------------------------------------------------------------ industry benchmark
if SEL == 8:
    st.markdown("""Industry reference methods implemented here (open literature, not vendor software):
**Castagna et al. (1985) mudrock line** for Vs, **Gardner et al. (1974)** for density, **Wyllie et al. (1956)** and **Raymer–Hunt–Gardner (1980)** for porosity from sonic, **Archie (1942)** for Sw, **Larionov (1969)** for Vsh.
A like-for-like comparison against commercial packages (e.g. Interactive Petrophysics, Petrel, RokDoc) requires their outputs for the same wells — upload them as LAS curves to compare below.""")
    if "bm" in st.session_state:
        R = st.session_state["bm"]; ref = [k for k in R["oof"] if k.startswith("Industry")][0]; best = R["mets"].drop(index=ref).RMSE.idxmin()
        imp = (1 - R["mets"].loc[best, "RMSE"] / R["mets"].loc[ref, "RMSE"]) * 100; st.metric(f"Best ML ({best}) vs {ref}", f"{R['mets'].loc[best,'RMSE']:.3f} vs {R['mets'].loc[ref,'RMSE']:.3f}", f"-{imp:.1f}% RMSE")
        st.caption("The empirical relations are generic (not calibrated to this well), so beating them is expected; a fair industry comparison also includes a locally calibrated linear fit — see the Ridge row.")
    if {"PHIND", "PHIS"} <= set(d):
        c = d.dropna(subset=["PHIND", "PHIS"]); c["PHI_RHG"] = petro.phi_raymer(c.DTC_JN.values)
        mm = pd.DataFrame({n: st_.metrics(c.PHIND.values, c[n].values) for n in ("PHIS", "PHI_RHG")}).T[["RMSE", "MAE", "R2", "Bias"]]; st.write("Sonic porosity transforms vs density–neutron porosity (same well, independent log)"); st.dataframe(mm.round(4))
    up = st.file_uploader("Upload an external benchmark LAS (commercial-software output) to compare a curve", type=["las"], key="ext")
    if up:
        try:
            ex, _ = cio.read_las(up); cc = st.selectbox("External curve", list(ex.columns)); tc = st.selectbox("Our curve", list(d.columns)); j = pd.concat([d[tc], ex[cc]], axis=1, join="inner").dropna(); j.columns = ["ours", "external"]; st.write(st_.metrics(j.external.values, j.ours.values)); show(px.scatter(j, x="external", y="ours", trendline="ols"), width="stretch")
        except Exception as e: st.error(e)

# ------------------------------------------------------------------ libraries
if SEL == 9:
    st.dataframe(libs.lib_status(), width="stretch"); st.caption("Missing entries are reported honestly: surfquake and PointCloudSeismicInterpretation could not be installed from PyPI when this suite was built; UNRST reading needs resdata or opm.")

# ------------------------------------------------------------------ references
if SEL == 10:
    st.markdown(open(os.path.join(HERE, "REFERENCES.md")).read() if os.path.exists(os.path.join(HERE, "REFERENCES.md")) else "References file missing.")

# ------------------------------------------------------------------ extra tabs
if SEL == 11: TX.multiwell_tab(st, show, DATA, d, seed, fast)
if SEL == 12: TX.prob_tab(st, show, DATA, d, seed, fast)
if SEL == 13: TX.geo_tab(st, show, DATA, d, seed, fast)
if SEL == 14: TR.data_hub_tab(st, show)
if SEL == 15: TR.reservoir_tab(st, show, seed)
