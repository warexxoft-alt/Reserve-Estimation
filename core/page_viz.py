"""Reservoir visualisation studio page: 2D-9D encodings, PyVista / VTK / VTP, animation, statistics and fits."""
import io, os, zipfile, tempfile, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from . import ndviz as N, ui, style, fits, viz, auth, config as C

def _show(f, key=None): st.plotly_chart(style.plotly_style(f), width="stretch", key=key, config=dict(toImageButtonOptions=dict(format="png", scale=4, filename="figure")))
def _ensure():
    ss = st.session_state; r = ss.get("res")
    if r is not None: return r
    st.info("No reservoir model in this session yet. Build the standard model here (coarse grid, ~1 min) or use *Reservoir model* in the navigation for full control.")
    c = st.columns(3); dx = c[0].select_slider("Cell size (m)", [200, 400, 600], 400); nsim = c[1].slider("Realisations", 2, 20, 8); dz = c[2].select_slider("Layer (ft)", [50, 100], 100)
    if st.button("Build model now", type="primary"):
        if not auth.can("analyst"): st.error("Analyst role required."); return None
        from . import pipeline as PL
        with st.spinner("Modelling ..."):
            try: ss["res"] = PL.run(dict(nsim=int(nsim), dx=float(dx), dy=float(dx), dz_ft=float(dz)), PL.load_project()); st.rerun()
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
    return None

def render():
    ui.header("Visualisation studio 2D-9D", "Reservoir seismic and property models · PyVista · VTK · VTP", ("2D → 9D", "PyVista", "VTK/VTP"))
    r = _ensure()
    if r is None: return
    C_ = N.cubes(r); G = r["G"]; names = list(C_); nx, ny, nz = len(G["x"]), len(G["y"]), len(G["z_ft"])
    src = r["seis_source"]; st.markdown((ui.badge("SYNTHETIC SEISMIC", "syn") if "SYNTHETIC" in src else ui.badge("REAL SEG-Y", "ok")) + f"  {src[:90]} · grid {nx}×{ny}×{nz} · {len(names)} properties", unsafe_allow_html=True)
    T = st.tabs(["2D maps & sections", "3D interactive", "3D PyVista / VTK", "4D animation", "5D–9D multivariate", "Properties, fits & S-curves"])
    with T[0]:
        c = st.columns([2, 1, 1, 1]); nm = c[0].selectbox("Property", names, index=names.index("PHI"), key="v2n"); cs = c[1].selectbox("Colour scale", ["Viridis", "Turbo", "Cividis", "RdBu", "Greys"], key="v2c"); k = c[2].slider("Depth slice", 0, nz - 1, nz // 2, key="v2k"); ct = c[3].checkbox("Contours", True)
        _show(N.map_view(r, nm, k, contour=ct, cscale=cs), "v2m"); c = st.columns(2); ax = c[0].radio("Section along", ["x", "y"], horizontal=True); i = c[1].slider("Section index", 0, (nx if ax == "x" else ny) - 1, (nx if ax == "x" else ny) // 2); _show(N.section_view(r, nm, ax, i, cs), "v2s")
        _show(px.line(pd.DataFrame({"z_ft": G["z_ft"], "mean": C_[nm].mean((0, 1)), "p10": np.percentile(C_[nm], 10, (0, 1)), "p90": np.percentile(C_[nm], 90, (0, 1))}).melt("z_ft"), x="value", y="z_ft", color="variable").update_yaxes(autorange="reversed", title="TVD (ft)").update_layout(height=420, title=f"{nm}: vertical trend (areal mean, P10, P90)"), "v2t")
    with T[1]:
        c = st.columns(4); nm = c[0].selectbox("Property", names, index=names.index("AI_model"), key="v3n"); mode = c[1].radio("Mode", ["Iso-surfaces", "Orthogonal slices"], horizontal=True); st_ = c[2].selectbox("Decimation", [1, 2, 3], index=0); op = c[3].slider("Opacity", .1, 1.0, .45, .05)
        if mode == "Iso-surfaces": lv = st.multiselect("Levels (fraction of P5–P95 range)", [.1, .25, .4, .5, .6, .75, .9], default=[.25, .5, .75]); _show(N.iso3d(r, nm, tuple(sorted(lv)) or (.5,), st_, op), "v3i")
        else: c = st.columns(3); kx = c[0].slider("X index", 0, nx - 1, nx // 2); ky = c[1].slider("Y index", 0, ny - 1, ny // 2); kz = c[2].slider("Z index", 0, nz - 1, nz // 2, key="v3z"); _show(N.slices3d(r, nm, kx, ky, kz), "v3s")
    with T[2]:
        ui.help_panel("PyVista / VTK", "The model is converted to a VTK **RectilinearGrid** (metres, depth negative). Render modes: orthogonal slices, threshold, iso-surfaces, volume rendering. Export writes `.vtr` and `.vti` (cell data for every property), `.vtk` legacy, one `.vtp` polyline per well (with PHI/VSH/SW/AI along the path) and `wells.vtm`; open them in ParaView, napari-vtk or mayavi. Rendering is off-screen (white background) and works on servers without a display.")
        c = st.columns(5); nm = c[0].selectbox("Scalar", names, index=names.index("PHI"), key="pvn"); mode = c[1].selectbox("Mode", ["slices", "threshold", "isosurface", "volume", "outline"]); cm = c[2].selectbox("Colour map", ["viridis", "turbo", "cividis", "coolwarm", "gray"]); zex = c[3].slider("Vertical exaggeration", 1.0, 12.0, 3.0, .5); wl = c[4].checkbox("Show wells", True)
        c = st.columns(4); lo, hi = [float(x) for x in np.nanpercentile(C_[nm], [2, 98])]; thr = c[0].number_input("Threshold (mode threshold)", value=float((lo + hi) / 2), format="%.4f"); niso = c[1].slider("Iso-surfaces", 2, 8, 4); az = c[2].slider("Azimuth", -180, 180, 35); el = c[3].slider("Elevation", 0, 80, 25)
        if st.button("Render with PyVista", type="primary"):
            try:
                with st.spinner("Rendering ..."): st.session_state["pvimg"] = N.pv_png(r, mode, nm, zex, cm, (1800, 1200), thr, niso, wl, None, az, el)
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
        if "pvimg" in st.session_state: st.image(st.session_state["pvimg"], width="stretch"); st.download_button("Download PNG", st.session_state["pvimg"], "pyvista_view.png", "image/png")
        if st.button("Prepare VTK / VTP export"):
            d = tempfile.mkdtemp(); fs = N.export_vtk(r, d, 1.0); b = io.BytesIO()
            with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
                for f in fs: z.write(f, os.path.relpath(f, d))
            st.session_state["vtkzip"] = b.getvalue(); st.success(f"{len(fs)} files ready")
        if "vtkzip" in st.session_state: st.download_button("Download VTK/VTP package (.zip)", st.session_state["vtkzip"], "soku_vtk.zip", "application/zip")
    with T[3]:
        c = st.columns(4); over = c[0].radio("Fourth dimension", ["depth", "time", "realisation"], horizontal=True); nm = c[1].selectbox("Property", names, index=names.index("PHI"), key="v4n"); stp = c[2].slider("Frame step", 1, 6, 2); cs = c[3].selectbox("Colour scale", ["Viridis", "Turbo", "RdBu"], key="v4c")
        try: _show(N.anim4d(r, nm, over, stp, cs), "v4")
        except Exception as e: st.warning(str(e))
        st.caption("depth: z slices · time: seismic TWT slices (4th dimension is two-way time) · realisation: depth-averaged map per conditional simulation (uncertainty).")
    with T[4]:
        lvl = st.select_slider("Number of simultaneous dimensions", [5, 6, 7, 8, 9], 7); d = N.table(r, 1 if len(G["x"]) * len(G["y"]) * len(G["z_ft"]) < 60000 else 2)
        num = [c for c in d.columns if d[c].nunique() > 3]; ui.help_panel("what N-D means here", "N counts variables encoded at once: x, y, z (3D), colour (4D), size (5D), symbol (6D), animation (7D), facet column (8D), facet row (9D). Continuous variables used for symbol/frame/facets are binned into quantiles. Parallel coordinates, scatter-matrix and PCA/t-SNE give complementary views for 7D–9D. This is a visualisation device, not a 9-D geometry.")
        defs = ["x_m", "y_m", "z_ft", "PHI", "SW", "VSH", "AI_model", "Seismic_amp", "Net_pay"]; ch = ["x", "y", "z", "colour", "size", "symbol", "animation frame", "facet column", "facet row"]; mp = {}
        cols = st.columns(3)
        for i, c_ in enumerate(ch[:lvl]): mp[c_] = cols[i % 3].selectbox(f"{i + 1}. {c_}", num, index=num.index(defs[i]) if defs[i] in num else i % len(num), key=f"nd{i}")
        st.dataframe(N.dimension_ledger(mp), hide_index=True, width="stretch")
        g = lambda k: mp.get(k)
        try:
            f = viz.scatter_nd(d, g("x"), g("y"), g("z") if lvl < 8 else None, g("colour"), g("size"), g("symbol"), g("animation frame"), g("facet column"), g("facet row"))
            _show(f, "ndsc")
        except Exception as e: st.warning(f"{type(e).__name__}: {e}")
        if lvl >= 8: st.caption("At 8-9 dimensions the 3-D axes are replaced by a 2-D scatter with facets (x, y, colour, size, symbol, frame, facet column, facet row); the z variable is then not drawn.")
        pc = st.multiselect("Parallel coordinates / SPLOM variables", num, default=[c for c in ("PHI", "VSH", "SW", "AI_model", "AI_inverted", "Seismic_amp", "Net_pay", "z_ft", "TWT_ms") if c in num][:max(lvl, 5)], key="pcv"); cc = st.selectbox("Colour by", num, index=num.index("PHI") if "PHI" in num else 0, key="pcc")
        if len(pc) >= 2:
            _show(viz.parallel(d, pc, cc), "pcp"); c = st.columns(2)
            with c[0]: _show(N.corr_heat(d, pc), "pch")
            with c[1]:
                mth = st.radio("Embedding", ["PCA", "t-SNE"], horizontal=True); f, ev = N.multi_embed(d, pc, cc, mth); _show(f, "pce")
            if st.checkbox("Scatter matrix (slow for many variables)", False): _show(viz.splom(d, pc[:7], cc), "spl")
        _show(N.radar_wells(r), "rad"); st.caption("Radar: well-mean PHI, VSH, SW and AI, each min-max normalised across the four wells (shape comparison only).")
    with T[5]:
        d = N.table(r, 1); num = [c for c in d.columns if d[c].nunique() > 3]; c = st.columns(3); xv = c[0].selectbox("x", num, index=num.index("AI_model") if "AI_model" in num else 0, key="fx"); yv = c[1].selectbox("y", num, index=num.index("PHI") if "PHI" in num else 1, key="fy"); n = c[2].slider("Sample size", 500, 5000, 2000, 500)
        ok = d[[xv, yv]].dropna().sample(min(n, len(d)), random_state=0)
        if len(ok) > 20:
            fd = fits.fit_all(ok[xv].values, ok[yv].values); st.dataframe(fd.drop(columns="params").round(4), hide_index=True, width="stretch"); _show(viz.crossplot_fits(ok[xv].values, ok[yv].values, fd, forms=list(fd.form)[:6], xl=xv, yl=yv), "fit")
        if r.get("stoiip") and len(r["stoiip"].get("all", [])) > 2: _show(viz.s_curve_cdf({"Volume index (relative)": np.asarray(r["stoiip"]["all"])}, "Volume index (relative, not a reserve estimate)"), "scv")
        c = st.columns(2)
        with c[0]: st.markdown("**Well-layer statistics**"); st.dataframe(r["L"].groupby("well")[["PHI", "VSH", "SW", "AI"]].describe().round(3).T, width="stretch")
        with c[1]: st.markdown("**Well tie (inverted vs log AI)**"); st.dataframe(r["well_tie"].round(3), hide_index=True, width="stretch"); st.write("Inversion QC:", {k: round(v, 3) for k, v in r["inv_qc"].items()}); st.caption("QC compares the inversion with the model it was generated from when the seismic is synthetic (closed loop).")
