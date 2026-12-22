"""Publication figure studio page: GP-kernel blind test, uncertainty sections, Markov/variograms, maps, correlation, petrophysics, tie/DHI, priors,
inversion and reservoir bodies. Figures: white, no grid, >=14 pt, 1.5 pt lines, PNG export up to 400 dpi. Heavy numerics (GP, ZFP) run in an isolated worker."""
import io, os, zipfile, numpy as np, pandas as pd, streamlit as st
from . import ui, isolate as iso, auth, figs_wells as FW, figs_model as FM, page_viz

SECTIONS = ["1 GP kernels: blind-test PHIT", "2 Porosity uncertainty (2D / 3D)", "3 Markov chains & variograms", "4 Maps: base map & Niger Delta", "5 Log correlation & petrophysics",
            "6 Seismic: inline, structure, tie & DHI", "7 Priors, rock physics & amplitudes", "8 Inversion, delineation & bodies", "9 Export all figures"]

@st.cache_resource(show_spinner="Reading well data ...")
def _project():
    from . import pipeline as PL; return PL.load_project()
def _frames(par_key=()):
    ss = st.session_state
    if "fig_fr" not in ss: ss["fig_fr"] = FW.frames(_project())
    return ss["fig_fr"]

def _png(fig, dpi):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight", facecolor="white"); return b.getvalue()
def _out(o, name, label, table=None, key=None):
    """Display figure + caption + interpretation + table, with a lazily-built PNG download."""
    key = key or name; st.pyplot(o["fig"], width="stretch"); st.caption(f"**Figure {label}.** {o['text']}")
    c = st.columns([1, 1, 4]); dpi = c[0].selectbox("PNG dpi", [150, 300, 400], index=1, key=f"{key}_dpi")
    if c[1].button("Prepare PNG", key=f"{key}_prep"): st.session_state[f"{key}_png"] = _png(o["fig"], dpi)
    if st.session_state.get(f"{key}_png"): c[2].download_button("Download PNG", st.session_state[f"{key}_png"], f"{name}.png", "image/png", key=f"{key}_dl")
    t = table if table is not None else o.get("table")
    if t is not None and len(t): st.markdown(f"**Table {label}.** Numerical results behind Figure {label}."); st.dataframe(t.round(4) if hasattr(t, "round") else t, width="stretch"); st.download_button("Table CSV", t.to_csv(index=False).encode(), f"{name}.csv", "text/csv", key=f"{key}_csv")
    import matplotlib.pyplot as plt; plt.close(o["fig"])

def _cut():
    c = st.columns(3); return dict(vsh=c[0].slider("Vsh <", .05, .6, .25, .05, key="fc_v"), phi=c[1].slider("PHI >", .05, .3, .15, .01, key="fc_p"), sw=c[2].slider("Sw <", .1, .9, .35, .05, key="fc_s"))
def _well_cut():
    c = st.columns(3); return dict(vsh=c[0].slider("Vsh <", .05, .6, .40, .05, key="wc_v"), phie=c[1].slider("PHIE >", .02, .3, .10, .01, key="wc_p"), swe=c[2].slider("SWE <", .1, .9, .60, .05, key="wc_s"))

def render():
    ui.header("Publication figure studio", "GP kernels · uncertainty · Markov & variograms · maps · correlation · tie & DHI · priors · inversion · bodies", ("white / no grid", "14 pt", "400 dpi"))
    st.info("Everything here is computed from the supplied well logs and from the reservoir model. PHIT is **density-derived** (no core), facies are **Vsh classes**, permeability is an **uncalibrated proxy**, and the seismic is **synthetic** unless a real SEG-Y was registered. Each figure's caption states what its numbers can and cannot support.")
    sec = st.radio("Section", SECTIONS, horizontal=True, key="fig_sec", label_visibility="collapsed"); n = int(sec.split()[0]); fr = _frames()
    if n in (2, 4, 6, 8, 9):
        r = st.session_state.get("res")
        if r is None: page_viz._ensure(); r = st.session_state.get("res")
        if r is None: return
    else: r = st.session_state.get("res")
    badge = lambda r: ui.badge("SYNTHETIC SEISMIC", "syn") if r is not None and "SYNTHETIC" in r["seis_source"] else ""
    if n == 1:
        st.subheader("Blind-test PHIT with Gaussian processes (leave-one-well-out)")
        c = st.columns(4); ks = c[0].multiselect("Kernels", list(FW.gp_kernels(2)), ["RBF", "Matern 1/2", "Matern 3/2", "Matern 5/2", "Rational quadratic"]); use_d = c[1].checkbox("Add depth as feature", False); ntr = c[2].slider("Training points", 150, 900, 450, 50); seed = c[3].number_input("Seed", 0, 99, 0)
        if st.button("Run blind test", type="primary") and ks:
            if not auth.can("analyst"): st.error("Analyst role required."); return
            T = FW.gp_input(fr, use_d); feats = ["DT", "GRn"] + (["DEPTH"] if use_d else [])
            with st.spinner("Fitting GPs in an isolated worker ..."):
                try: st.session_state["gp"] = iso.call("core.figs_wells:gp_job", T, ks, feats, int(ntr), 260, int(seed), timeout=1800)
                except Exception as e: st.error(f"{type(e).__name__}: {e}"); return
        R = st.session_state.get("gp")
        if R is not None:
            c = st.columns(2); w = c[0].selectbox("Held-out well", sorted(R.well.unique())); k = c[1].selectbox("Kernel shown in (a)", ["(best)"] + list(R.kernel.unique())); o = FW.gp_fig(R, w, None if k == "(best)" else k)
            _out(o, f"GP_blind_{w}", "1a", o["table"][o["table"].well == w]); st.markdown("**Table 1b.** Pooled over held-out wells."); st.dataframe(o["pooled"].round(4), width="stretch")
            st.caption("Soku-13 and Soku-32 are co-located, so holding one out leaves its twin in training: their blind scores are optimistic. Soku-26 and Soku-30 are the honest tests.")
    elif n == 2:
        st.subheader("Porosity uncertainty on 2-D and 3-D sections"); G = r["G"]; c = st.columns(2); iy = c[0].slider("Inline index (y)", 0, len(G["y"]) - 1, FM.well_cols(r)[max(FM.well_cols(r), key=lambda k: (r["L"].well == k).sum())][1]); z = c[1].slider("Map depth (ft)", int(G["z_ft"][0]), int(G["z_ft"][-1]), int(np.median(G["z_ft"])), int(G["dz_ft"]))
        _out(FM.uncertainty_fig(r, iy, z), "PHI_uncertainty", "2")
    elif n == 3:
        st.subheader("Markov chains and variograms with depth discretisation"); c = st.columns(2); dzs = c[0].multiselect("Depth steps dz (ft)", [1, 2, 5, 10, 25, 50, 100], [2, 5, 10, 25, 50]); sd = c[1].selectbox("Transition matrix shown for dz", dzs or [5])
        if dzs: _out(FW.markov_fig(fr, tuple(sorted(dzs)), sd), "markov_variogram", "3")
    elif n == 4:
        st.subheader("Base map and location map"); xy = None; reg = st.session_state.get("registry", {}); segs = [k for k, v in reg.items() if v.get("kind") == "segy"]
        if segs:
            s = st.selectbox("Use SEG-Y trace positions from", ["(none)"] + segs)
            if s != "(none)":
                from . import ingest as I
                try: _, X, Y, _, _ = I.segy_trace_coords(reg[s]["path"]); sub = np.linspace(0, len(X) - 1, min(len(X), 20000)).astype(int); xy = (np.asarray(X)[sub], np.asarray(Y)[sub])
                except Exception as e: st.warning(f"Could not read trace coordinates: {e}")
        _out(FM.basemap_fig(r, xy), "base_map", "4a"); st.markdown("#### Location map of the Niger Delta"); c = st.columns(4)
        from . import geo_ref as GR, config as C_; an = GR.anchor(os.path.join(C_.DATA, "multiwell", "tz_CheckShot_SOKU-26.txt"))
        lat = c[0].text_input("Field latitude (°N, decimal)", f"{an['lat0']:.4f}" if an else "", help="Pre-filled from the Soku-26 checkshot header (surface location). Edit to place the marker elsewhere."); lon = c[1].text_input("Field longitude (°E, decimal)", f"{an['lon0']:.4f}" if an else ""); cp = c[2].checkbox("Cartopy coastlines (downloads Natural Earth)", False)
        try: la, lo = (float(lat), float(lon)) if lat and lon else (None, None)
        except ValueError: la = lo = None; st.warning("Enter numbers such as 4.60 and 6.95.")
        _out(FM.niger_fig(la, lo, "Soku field", cp), "niger_delta_map", "4b")
    elif n == 5:
        st.subheader("Stratigraphic (log) correlation and petrophysical evaluation"); cut = _well_cut(); names = list(fr); o = FW.correlation_fig(fr, names, cut); _out(o, "well_correlation", "5a")
        w = st.selectbox("Well for the petrophysical panel", names, index=min(1, len(names) - 1)); d = fr[w]; z = st.slider("Depth window (ft MD)", float(d.index.min()), float(d.index.max()), (float(d.index.min()), min(float(d.index.max()), float(d.index.min()) + 1200)))
        _out(FW.petro_fig(d, w, *z), f"petrophysics_{w}", "5b"); st.markdown("**Table 5c.** Quantitative log evaluation per well (net pay at the cut-offs above)."); T = FW.eval_table(fr, cut); st.dataframe(T.round(3), width="stretch"); st.download_button("Table CSV", T.to_csv(index=False).encode(), "log_evaluation.csv", "text/csv")
    elif n == 6:
        st.markdown(badge(r)); st.subheader("Interpreted inline, depth structure map, well tie and DHI test"); cut = _cut(); G = r["G"]; wc = FM.well_cols(r); iy = st.slider("Inline index (y)", 0, len(G["y"]) - 1, wc[max(wc, key=lambda k: (r["L"].well == k).sum())][1], key="fig_iy")
        _out(FM.inline_fig(r, iy, cut), "interpreted_inline", "6a"); _out(FM.structure_fig(r, cut), "structure_map_top_reservoir", "6b"); w = st.selectbox("Well for the tie", list(wc)); _out(FM.tie_fig(r, w, cut), f"tie_dhi_{w}", "6c")
    elif n == 7:
        st.subheader("Priors, rock physics as bridge, uncompressed amplitudes"); o = FW.priors_fig(fr, r["seis_t"] if r is not None else None); st.markdown(badge(r) if r is not None else ""); _out(o, "priors_kde", "7a")
        st.markdown("**Table 7b.** Leave-one-well-out facies confusion (rows true, columns predicted)."); st.dataframe(o["confusion"], width="stretch")
        c = st.columns(3); sw = c[0].slider("Sw for template", .1, 1.0, .8, .1); pm = c[1].slider("Effective pressure (MPa)", 5, 60, 20); cn = c[2].slider("Coordination number", 4, 12, 8); tpl = None
        if st.checkbox("Overlay rockphypy templates (isolated worker)", False):
            try: tpl = iso.call("core.jobs:rockphysics_job", float(sw), float(pm), int(cn))
            except Exception as e: st.warning(f"Templates unavailable: {e}")
        _out(FW.bridge_fig(fr, tpl), "rock_physics_bridge", "7c")
        if r is not None:
            st.markdown("#### Uncompressed amplitudes vs seismic-zfp style compression"); bits = st.multiselect("Bits per sample", [2, 4, 8, 12, 16], [2, 4, 8])
            if bits and st.button("Run ZFP round trip"):
                try: st.session_state["amp"] = iso.call("core.figs_model:amp_job", np.asarray(r["seis_t"]), tuple(bits))
                except Exception as e: st.error(f"{type(e).__name__}: {e}")
            if st.session_state.get("amp"): _out(FM.amp_fig(r, st.session_state["amp"]), "amplitude_zfp", "7d")
    elif n == 8:
        st.markdown(badge(r)); st.subheader("3-D inversion, reservoir delineation, vertical-average impedance and reservoir bodies"); cut = _cut(); z0, z1 = FM.default_zone(r, cut); G = r["G"]
        zone = st.slider("Reservoir zone (ft)", float(G["z_ft"][0]), float(G["z_ft"][-1]), (z0, z1), float(G["dz_ft"])); _out(FM.inv3d_fig(r, None, zone), "inversion_3d", "8a"); _out(FM.vavg_fig(r, zone), "vertical_average_AI", "8b"); _out(FM.bodies_fig(r, cut), "reservoir_bodies", "8c")
    elif n == 9:
        st.subheader("Export every figure and table (ZIP)"); dpi = st.select_slider("PNG dpi", [150, 300, 400], 300); gp = st.session_state.get("gp")
        if st.button("Build ZIP", type="primary"):
            buf = io.BytesIO(); zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED); prog = st.progress(0.0); import matplotlib.pyplot as plt
            jobs = [("02_porosity_uncertainty", lambda: FM.uncertainty_fig(r)), ("03_markov_variograms", lambda: FW.markov_fig(fr)), ("04a_base_map", lambda: FM.basemap_fig(r)), ("04b_niger_delta_map", lambda: FM.niger_fig()),
                    ("05a_well_correlation", lambda: FW.correlation_fig(fr)), ("06a_interpreted_inline", lambda: FM.inline_fig(r)), ("06b_structure_map", lambda: FM.structure_fig(r)), ("06c_tie_dhi", lambda: FM.tie_fig(r)),
                    ("07a_priors_kde", lambda: FW.priors_fig(fr, r["seis_t"])), ("07c_rock_physics_bridge", lambda: FW.bridge_fig(fr)), ("08a_inversion_3d", lambda: FM.inv3d_fig(r)), ("08b_vertical_average", lambda: FM.vavg_fig(r)), ("08c_reservoir_bodies", lambda: FM.bodies_fig(r))]
            for w in fr: jobs.append((f"05b_petrophysics_{w}", (lambda w=w: FW.petro_fig(fr[w], w))))
            if gp is not None: jobs.append(("01_gp_blind_" + sorted(gp.well.unique())[0], lambda: FW.gp_fig(gp, sorted(gp.well.unique())[0])))
            readme = ["Figures and tables exported by SOKU-GEO Publication figure studio", f"Seismic source: {r['seis_source']}", ""]
            for i, (nm, f) in enumerate(jobs):
                try:
                    o = f(); zf.writestr(nm + ".png", _png(o["fig"], dpi)); plt.close(o["fig"]); readme.append(f"{nm}: {o['text']}")
                    if o.get("table") is not None and len(o["table"]): zf.writestr(nm + ".csv", o["table"].to_csv(index=False))
                except Exception as e: readme.append(f"{nm}: FAILED {type(e).__name__}: {e}")
                prog.progress((i + 1) / len(jobs))
            zf.writestr("README.txt", "\n".join(readme)); zf.close(); st.session_state["fig_zip"] = buf.getvalue()
        if st.session_state.get("fig_zip"): st.download_button("Download figures.zip", st.session_state["fig_zip"], "soku_publication_figures.zip", "application/zip")
