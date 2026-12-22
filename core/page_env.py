"""Satellite imagery and contaminant analysis page."""
import os, io, time, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from . import satellite as S, contam as K, ui, auth, style, config as C

COL = {"Hydrocarbon": "#1b1b1b", "Saline brine": "#c9a227", "Acid / heavy-metal stress": "#b42318", "Sediment / turbidity": "#8c564b", "Algal / nutrient": "#1b7f5c", "Unclassified / mixed": "#7f7f7f"}
def _axes(sc):
    h, w = next(iter(sc["bands"].values())).shape; l, b, r, t = sc["extent"]; return np.linspace(l, r, w), np.linspace(t, b, h)
def _map(sc, z, title, cscale="Viridis", zmin=None, zmax=None, cbar=""):
    xs, ys = _axes(sc); f = go.Figure(go.Heatmap(x=xs, y=ys, z=z, colorscale=cscale, zmin=zmin, zmax=zmax, colorbar=dict(title=cbar))); f.update_yaxes(scaleanchor="x", title="Latitude / northing" if sc["crs"] == "EPSG:4326" else "Northing"); f.update_xaxes(title="Longitude / easting" if sc["crs"] == "EPSG:4326" else "Easting"); f.update_layout(title=title, height=560); return f

def _scene_tab():
    ss = st.session_state; ui.help_panel("scene sources", "**Live STAC**: newest Sentinel-2 L2A scenes over your area (revisit ~5 days). **GeoTIFF**: your own export with bands blue, green, red, red-edge (B05), NIR (B08), SWIR1 (B11), SWIR2 (B12). **Synthetic**: generated scene with known contaminant patches, for learning and testing.")
    src = st.radio("Imagery source", ["Live Sentinel-2 (STAC)", "Upload GeoTIFF", "Synthetic demo scene"], horizontal=True)
    if src.startswith("Live"):
        c = st.columns(5); lat = c[0].number_input("Centre latitude", -90.0, 90.0, 5.30, .01, format="%.4f"); lon = c[1].number_input("Centre longitude", -180.0, 180.0, 6.30, .01, format="%.4f"); km = c[2].number_input("Half-width (km)", .5, 25.0, 4.0, .5)
        days = c[3].number_input("Look-back (days)", 3, 365, 30); cc = c[4].number_input("Max cloud (%)", 0, 100, 40)
        prov = st.selectbox("Provider", list(S.PROVIDERS)); dlat = km / 111.32; dlon = km / (111.32 * max(np.cos(np.radians(lat)), .05)); bbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
        if st.button("Search newest scenes", type="primary"):
            if not auth.can("analyst"): st.error("Analyst role required.")
            else:
                try:
                    with st.spinner("Querying STAC ..."): ss["env_items"] = S.search(bbox, days, cc, prov); ss["env_bbox"] = bbox
                except Exception as e: st.error(f"STAC search failed: {type(e).__name__}: {e}. Check network access to the provider, or use the GeoTIFF / synthetic option.")
        items = ss.get("env_items")
        if items is not None:
            if not items: st.warning("No scenes found: widen the look-back or the cloud limit.")
            else:
                st.dataframe(pd.DataFrame([dict(id=i["id"], datetime=i["datetime"], cloud_pct=i["cloud"]) for i in items]), hide_index=True, width="stretch")
                k = st.selectbox("Scene", range(len(items)), format_func=lambda i: f"{items[i]['datetime'][:16]}  cloud {items[i]['cloud']}%  {items[i]['id']}"); mp = st.slider("Max pixels (long side)", 200, 1500, 700, 50)
                if st.button("Read scene"):
                    try:
                        with st.spinner("Reading bands (windowed) ..."): ss["env_scene"] = S.read_scene(items[k], ss["env_bbox"], mp); ss.pop("env_det", None)
                    except Exception as e: st.error(f"Read failed: {type(e).__name__}: {e}")
    elif src.startswith("Upload"):
        up = st.file_uploader("Multi-band GeoTIFF", type=["tif", "tiff"]); c = st.columns(3); order = c[0].text_input("Band order in file", "blue,green,red,re1,nir,swir1,swir2"); sc_ = c[1].number_input("Scale", value=0.0001, format="%.6f"); off = c[2].number_input("Offset", value=0.0)
        if up is not None and st.button("Load GeoTIFF"):
            try:
                from . import ingest as I; p = I.save_stream(up, C.WORK, up.name); ss["env_scene"] = S.read_geotiff(p, tuple(x.strip() for x in order.split(",")), sc_, off); ss.pop("env_det", None)
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
    else:
        c = st.columns(4); seed = c[0].number_input("Seed", 0, 999, 1); n = c[1].number_input("Size (px)", 100, 500, 220, 20); npat = c[2].number_input("Patches", 1, 10, 5); stg = c[3].slider("Contamination strength", .3, 1.5, 1.0, .1)
        if st.button("Generate synthetic scene"): ss["env_scene"], ss["env_truth"] = S.synthetic_scene(int(n), int(seed), int(npat), strength=float(stg)); ss.pop("env_det", None)
    sc = ss.get("env_scene")
    if sc is not None:
        if sc["synthetic"]: st.markdown(ui.badge("SYNTHETIC SCENE", "syn") + " signatures are designed; use to test the workflow only", unsafe_allow_html=True)
        it = sc["item"]; st.caption(f"Scene {it['id']} · {it['datetime']} · cloud {it['cloud']} · CRS {sc['crs']} · pixel ≈ {sc['px_m'] or '?'} m")
        xs, ys = _axes(sc); f = px.imshow(S.rgb(sc), x=xs, y=ys); f.update_layout(height=560, title="True colour"); st.plotly_chart(style.plotly_style(f), width="stretch")

def _index_tab(sc):
    F, water, bad, I = K.feature_stack(sc); names = list(I); c = st.columns(3); k = c[0].selectbox("Index", names, index=names.index("NDVI")); cs = c[1].selectbox("Colour scale", ["Viridis", "RdYlGn", "Cividis", "Turbo", "Greys"]); msk = c[2].checkbox("Mask clouds/no-data", True)
    z = np.where(bad, np.nan, I[k]) if msk else I[k]; lo, hi = np.nanpercentile(z, [2, 98]); st.plotly_chart(style.plotly_style(_map(sc, z, k, cs, lo, hi, k)), width="stretch")
    c = st.columns(3); c[0].metric("Water fraction", f"{100 * water.mean():.1f} %"); c[1].metric("Cloud / no-data", f"{100 * bad.mean():.1f} %"); c[2].metric(f"{k} mean", f"{np.nanmean(z):.3f}")
    with st.expander("Index definitions"): st.markdown("NDVI=(NIR−R)/(NIR+R); NDRE=(NIR−RE)/(NIR+RE); NDWI=(G−NIR)/(G+NIR); MNDWI=(G−SWIR1)/(G+SWIR1); NDMI=(NIR−SWIR1)/(NIR+SWIR1); BSI=((SWIR1+R)−(NIR+B))/((SWIR1+R)+(NIR+B)); NDTI=(R−G)/(R+G); NDCI=(RE−R)/(RE+R); SI_salt=√(G·R); SWIR_ratio=SWIR2/SWIR1 (heuristic); Brightness=mean(B,G,R).")

def _detect_tab(sc):
    ss = st.session_state; ui.help_panel("detection", "Each feature is referenced to a local median background, converted to robust z-scores per land cover (land / water), spatially smoothed, then scored with a robust multivariate distance (MinCovDet) or IsolationForest. The threshold is data-driven (median + k·MAD of scores) and never below the chi-square 0.1 % limit. Connected regions below the minimum size are dropped.")
    c = st.columns(5); meth = c[0].selectbox("Method", ["mahalanobis", "isolation"]); k = c[1].slider("Sensitivity k (lower = more sensitive)", 2.0, 9.0, 5.0, .5); lw = c[2].slider("Background window (px)", 0, 151, 61, 10); sm = c[3].slider("Smoothing (px)", 0.0, 4.0, 2.0, .5); mp = c[4].slider("Min region (px)", 5, 200, 20, 5)
    if st.button("Run anomaly detection", type="primary"):
        with st.spinner("Detecting ..."): ss["env_det"] = K.detect(sc, meth, min_px=int(mp), local_win=int(lw), k_mad=float(k), smooth_px=float(sm)); ss.pop("env_attr", None)
    det = ss.get("env_det")
    if det is None: return
    c = st.columns(3); c[0].plotly_chart(style.plotly_style(_map(sc, np.where(det["bad"], np.nan, det["score"]), "Anomaly score", "Magma", 0, float(np.nanpercentile(det["score"], 99.5)), "score")), width="stretch")
    f = go.Figure(go.Heatmap(x=_axes(sc)[0], y=_axes(sc)[1], z=det["labels"].astype(float) * (det["labels"] > 0), colorscale="Turbo", showscale=False)); f.update_yaxes(scaleanchor="x"); f.update_layout(title=f"Detected regions ({len(det['regions'])})", height=560); c[1].plotly_chart(style.plotly_style(f), width="stretch")
    if "env_truth" in ss and sc["synthetic"]: m = K.det_metrics(det["mask"], ss["env_truth"]["type_map"]); c[2].dataframe(pd.DataFrame([m]).T.rename(columns={0: "vs synthetic truth"}).round(3), width="stretch")
    st.dataframe(det["regions"].round(3), hide_index=True, width="stretch")

def _type_tab(sc):
    ss = st.session_state; det = ss.get("env_det")
    if det is None or det["regions"].empty: st.info("Run detection first (and make sure at least one region was found)."); return
    ui.note("Type attribution is a <b>knowledge-based hypothesis</b>: rule weights encode reported spectral behaviour and are not calibrated on confirmed incidents. Confirm with sampling and laboratory analysis. Optical detection of oil on water is weak; SAR (Sentinel-1) is the operational tool.")
    st.markdown("**In-situ measurements (optional)**: columns pH, EC_uScm, TPH_mgL, turbidity_NTU, chlorophyll_ugL, heavy_metals_mgL. Values are applied as extra evidence to all detected regions.")
    up = st.file_uploader("In-situ CSV", type=["csv"], key="insitu"); ins = pd.read_csv(up) if up else st.data_editor(pd.DataFrame({"pH": [np.nan], "EC_uScm": [np.nan], "TPH_mgL": [np.nan], "turbidity_NTU": [np.nan], "chlorophyll_ugL": [np.nan], "heavy_metals_mgL": [np.nan]}), num_rows="dynamic", key="ins_ed")
    T = st.slider("Probability temperature (higher = less decisive)", .3, 3.0, 1.0, .1)
    if st.button("Attribute contaminant types", type="primary"): ss["env_attr"] = K.attribute(det, sc, ins.dropna(how="all") if len(ins) else None, T)
    if "env_attr" not in ss: return
    tab, ev = ss["env_attr"]; show = tab[["region", "context", "n_px", "area_ha", "type", "confidence", "second", "second_p", "mean_anomaly"]].round(3); st.dataframe(show, hide_index=True, width="stretch")
    pc = [c for c in tab.columns if c.startswith("p_")]; m = tab.melt(id_vars="region", value_vars=pc, var_name="class", value_name="p"); m["class"] = m["class"].str[2:]
    f = px.bar(m, x="region", y="p", color="class", color_discrete_map=COL, barmode="stack"); f.update_layout(height=360, title="Type probabilities per region", xaxis_type="category"); st.plotly_chart(style.plotly_style(f), width="stretch")
    lab = det["labels"]; tm = np.zeros(lab.shape); names = list(COL); 
    for _, r in tab.iterrows(): tm[lab == r.region] = names.index(r["type"]) + 1
    f = go.Figure(go.Heatmap(x=_axes(sc)[0], y=_axes(sc)[1], z=np.where(tm > 0, tm, np.nan), colorscale=[[i / (len(names) - 1 or 1), COL[n]] for i, n in enumerate(names)], zmin=1, zmax=len(names), colorbar=dict(tickvals=list(range(1, len(names) + 1)), ticktext=names)))
    f.add_trace(go.Contour(x=_axes(sc)[0], y=_axes(sc)[1], z=(~det["water"]).astype(float), showscale=False, contours=dict(coloring="none", start=.5, end=.5, size=1), line=dict(color="#4c78a8", width=1.5), hoverinfo="skip")); f.update_yaxes(scaleanchor="x"); f.update_layout(height=560, title="Attributed contaminant type (blue line = shoreline)"); st.plotly_chart(style.plotly_style(f), width="stretch")
    rid = st.selectbox("Evidence for region", tab.region.tolist()); st.dataframe(ev[ev.region == rid].sort_values("contribution", ascending=False), hide_index=True, width="stretch")
    with st.expander("Supervised alternative (your labelled data)"):
        st.caption("CSV with the feature columns " + ", ".join(K.FEATS) + " and a `label` column (robust-z features, e.g. from detected pixels you have verified).")
        lb = st.file_uploader("Labelled CSV", type=["csv"], key="lab")
        if lb and st.button("Cross-validate random forest"):
            try:
                r = K.supervised_cv(pd.read_csv(lb)); c = st.columns(4); c[0].metric("CV accuracy", f"{r['accuracy']:.3f}"); c[1].metric("Macro-F1", f"{r['macro_f1']:.3f}"); c[2].metric("Fold sd", f"{r['acc_fold_sd']:.3f}"); c[3].metric("Permutation p", f"{r['perm_p']:.3f}"); st.dataframe(r["cm"], width="stretch")
            except Exception as e: st.error(f"{type(e).__name__}: {e}")

def _forecast_tab(sc):
    ss = st.session_state; det = ss.get("env_det"); st.subheader("Trend forecast (time series)")
    st.caption("Upload or edit a series (e.g. in-situ concentration, or mean anomaly of a region at successive acquisitions). Holt linear trend with ~95 % band and exceedance probability. Needs ≥ 4 points; the band assumes independent residuals and widens with √horizon.")
    up = st.file_uploader("Series CSV (columns: date,value)", type=["csv"], key="ts"); df = pd.read_csv(up) if up else st.data_editor(pd.DataFrame({"date": pd.date_range("2026-10-01", periods=6, freq="10D").strftime("%Y-%m-%d"), "value": [1.0, 1.2, 1.1, 1.5, 1.8, 2.0]}), num_rows="dynamic", key="ts_ed")
    c = st.columns(3); hz = c[0].number_input("Horizon (days)", 5, 365, 40); lim = c[1].number_input("Limit (same units)", value=2.5); stp = c[2].number_input("Grid step (days)", 1.0, 30.0, 10.0)
    if st.button("Forecast trend"):
        try:
            d = df.dropna(); t = (pd.to_datetime(d["date"]) - pd.to_datetime(d["date"]).min()).dt.days.values; fc, info = K.trend_forecast(t, d["value"].values, hz, stp, lim)
            f = go.Figure(); f.add_trace(go.Scatter(x=t, y=d["value"], mode="markers+lines", name="observed", line=dict(width=1.5))); f.add_trace(go.Scatter(x=fc.t_day, y=fc.forecast, name="forecast", line=dict(width=1.5, color="#E07A1F")))
            f.add_trace(go.Scatter(x=list(fc.t_day) + list(fc.t_day[::-1]), y=list(fc.hi) + list(fc.lo[::-1]), fill="toself", fillcolor="rgba(224,122,31,.15)", line=dict(width=0), name="95 % band")); f.add_hline(y=lim, line_dash="dash", line_color="#B42318"); f.update_layout(height=380, xaxis_title="Days since first observation", yaxis_title="Value"); st.plotly_chart(style.plotly_style(f), width="stretch"); st.dataframe(fc.round(3), hide_index=True, width="stretch"); st.caption(f"Residual sd {info['resid_sd']:.3f}; {info['n_obs']} observations.")
        except Exception as e: st.error(f"{type(e).__name__}: {e}")
    st.subheader("Plume spread forecast (screening)")
    if det is None or det["regions"].empty: st.info("Run detection to seed a plume."); return
    ui.note("Advection–diffusion screening model on the image grid. Velocity, dispersion and decay are <b>assumed inputs</b>; use local wind/current/hydrology. Not a calibrated transport simulation.")
    c = st.columns(5); rid = c[0].selectbox("Source region", det["regions"].region.tolist()); u = c[1].number_input("East velocity (m/s)", -3.0, 3.0, 0.15, .05); v = c[2].number_input("North velocity (m/s)", -3.0, 3.0, 0.0, .05); D = c[3].number_input("Dispersion D (m²/s)", 0.1, 500.0, 5.0, 1.0); kd = c[4].number_input("Decay (1/day)", 0.0, 5.0, 0.1, .05)
    if st.button("Run plume forecast"):
        px_m = sc["px_m"] or 10.0; C0 = np.where(det["labels"] == rid, np.clip(det["score"], 0, None), 0.0); out, info = K.plume_forecast(C0, px_m, u, v, D, kd, (6, 12, 24, 48, 72)); ss["env_plume"] = (out, info, C0, px_m)
    if "env_plume" in ss:
        out, info, C0, px_m = ss["env_plume"]; hs = sorted(out); cols = st.columns(3); thr = 0.05 * C0.max()
        for i, h in enumerate([0] + hs[:5]):
            z = C0 if h == 0 else out[h]; cols[i % 3].plotly_chart(style.plotly_style(_map(sc, np.where(z > thr * 0.2, z, np.nan), f"t = +{h} h", "YlOrRd", 0, float(C0.max()), "conc. (rel.)")), width="stretch")
        st.dataframe(pd.DataFrame([dict(hours=h, area_ha_above_5pct_peak=float((((C0 if h == 0 else out[h]) > thr).sum()) * px_m ** 2 / 1e4), mass_rel=float((C0 if h == 0 else out[h]).sum() / max(C0.sum(), 1e-9))) for h in [0] + hs]).round(3), hide_index=True, width="stretch"); st.caption(f"Time step {info['dt_s']:.1f} s ({info['steps']} steps); grid Péclet number {info['peclet']:.2f} (upwind scheme adds numerical diffusion when > 2).")

def _validate_tab():
    ui.note("This benchmark runs on <b>synthetic</b> scenes whose signatures were designed with the same knowledge used in the rules. It tests that the pipeline works and how it degrades with noise and overlap; it does <u>not</u> measure accuracy on real incidents.")
    c = st.columns(3); n = c[0].number_input("Scenes", 3, 40, 8); sz = c[1].number_input("Size (px)", 120, 320, 200, 20); meth = c[2].selectbox("Detector", ["mahalanobis", "isolation"], key="bm")
    if st.button("Run synthetic benchmark", type="primary"):
        with st.spinner("Running ..."): st.session_state["env_bm"] = K.synthetic_benchmark(int(n), int(sz), 0, meth)
    if "env_bm" in st.session_state:
        df, cm, sm = st.session_state["env_bm"]; c = st.columns(3); c[0].metric("Detection F1 (mean)", f"{sm['det_f1_mean']:.2f}", f"95 % CI {sm['det_f1_ci95'][0]:.2f}–{sm['det_f1_ci95'][1]:.2f}", delta_color="off"); c[1].metric("Type accuracy", f"{sm['type_acc']:.2f}", f"95 % CI {sm['type_acc_ci95'][0]:.2f}–{sm['type_acc_ci95'][1]:.2f}", delta_color="off"); c[2].metric("Regions matched", sm["n_regions"])
        st.dataframe(df.round(3), hide_index=True, width="stretch"); st.markdown("**Confusion matrix (rows truth, columns predicted)**"); st.dataframe(cm, width="stretch")

def _export_tab(sc):
    ss = st.session_state; det = ss.get("env_det")
    if det is None: st.info("Nothing to export yet."); return
    st.download_button("Regions (CSV)", det["regions"].to_csv(index=False).encode(), "regions.csv")
    if "env_attr" in ss: st.download_button("Attributed types (CSV)", ss["env_attr"][0].to_csv(index=False).encode(), "contaminant_types.csv"); st.download_button("Evidence (CSV)", ss["env_attr"][1].to_csv(index=False).encode(), "evidence.csv")
    try:
        import rasterio; from rasterio.transform import from_bounds
        h, w = det["score"].shape; l, b, r, t = sc["extent"]; buf = io.BytesIO(); tmp = os.path.join(C.WORK, "anomaly_score.tif"); os.makedirs(C.WORK, exist_ok=True)
        with rasterio.open(tmp, "w", driver="GTiff", height=h, width=w, count=2, dtype="float32", crs=sc["crs"] if sc["crs"] != "unknown" else None, transform=from_bounds(l, b, r, t, w, h)) as ds: ds.write(det["score"].astype("float32"), 1); ds.write(det["labels"].astype("float32"), 2)
        st.download_button("Anomaly score + region labels (GeoTIFF)", open(tmp, "rb").read(), "anomaly_score.tif")
    except Exception as e: st.caption(f"GeoTIFF export unavailable: {e}")

def render():
    ui.header("Satellite imagery & contaminant analysis", "Sentinel-2 scenes · spectral indices · anomaly detection · type screening · forecasts", ("near-real-time", "screening-level"))
    T = st.tabs(["1 Imagery", "2 Indices", "3 Anomaly detection", "4 Contaminant type", "5 Forecast", "6 Validation (synthetic)", "7 Export"]); sc = st.session_state.get("env_scene")
    with T[0]: _scene_tab(); sc = st.session_state.get("env_scene")
    for i, fn in ((1, _index_tab), (2, _detect_tab), (3, _type_tab), (4, _forecast_tab), (6, _export_tab)):
        with T[i]:
            if sc is None: st.info("Load or generate a scene in tab 1.")
            else: fn(sc)
    with T[5]: _validate_tab()
