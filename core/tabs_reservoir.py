"""Streamlit tabs: Data hub (<=10 GB ingestion) and Reservoir model (Soku). All figures: white background, no grid, >=14 pt, 1.5 pt lines."""
import os, io, json, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from . import config as C, ingest as I, pipeline as PL, reservoir as R

def registry(st): return st.session_state.setdefault("registry", {})
def register(st, rec): registry(st)[rec["name"]] = rec; return rec

def data_hub_tab(st, show=None):
    """Data hub (register / update / validate / version / roles); implemented in core.page_hub."""
    from . import page_hub; page_hub.render()

def _map(show, X, Y, Z, title, wells, cs="Viridis", unit=""):
    fig = go.Figure(go.Heatmap(x=X[:, 0], y=Y[0], z=np.asarray(Z).T, colorscale=cs, colorbar=dict(title=unit)))
    fig.add_scatter(x=wells.x, y=wells.y, mode="markers+text", text=wells.well, textposition="top center", marker=dict(size=12, color="white", line=dict(width=1.5, color="black")), showlegend=False)
    fig.update_layout(title=title); fig.update_xaxes(title="Easting (m)"); fig.update_yaxes(title="Northing (m)", scaleanchor="x"); show(fig)

def reservoir_tab(st, show, seed):
    st.subheader("Seismic reservoir and property model at the Soku wells (coordinates as supplied, metres)")
    st.caption("Well layers → time-depth → 3-D kriging and conditional simulation → seismic (real SEG-Y, or a SYNTHETIC forward model when none is active) → sparse-spike impedance inversion → net pay, hydrocarbon pore thickness, volume index. Four wells cannot constrain horizontal continuity: the horizontal range is an assumed multiple of the fitted vertical range.")
    a, b, c = st.columns(3)
    with a: dz = st.select_slider("Layer thickness (ft)", [25, 50, 100], 50); dx = st.select_slider("Cell size (m)", [100, 200, 400], 200); anis = st.slider("Horizontal : vertical range ratio (assumed)", 5, 200, 40); pad = st.slider("Model padding around wells (m)", 200, 3000, 800, 100)
    with b: nsim = st.slider("Conditional realisations", 0, 30, 8); f_hz = st.slider("Seismic dominant frequency (Hz)", 10, 80, 30); noise = st.slider("Synthetic noise (fraction of rms)", 0.0, 0.5, 0.05, 0.01); lam = st.slider("Sparse-spike λ", 0.005, 0.3, 0.05, 0.005); fc = st.slider("Low-frequency model corner (Hz)", 3, 20, 10)
    with c: dip = st.slider("Structural dip (ft/km)", -300, 300, 0, 10); az = st.slider("Dip azimuth (° from north)", 0, 359, 90); vsh_c = st.slider("Vsh cut-off", 0.1, 0.8, 0.4, 0.05); phi_c = st.slider("φ cut-off", 0.02, 0.2, 0.10, 0.01); sw_c = st.slider("Sw cut-off", 0.2, 1.0, 0.6, 0.05); bo = st.number_input("Bo (rb/stb)", 1.0, 2.0, 1.2, 0.05)
    c1, c2 = st.columns(2); rw = c1.number_input("Rw for Archie (ohm·m)", 0.01, 1.0, 0.08, 0.01); zone = c2.checkbox("Restrict pay summation to the Soku-13 window (12,795–13,480 ft)", False)
    seg = st.session_state.get("active_segy"); st.write("Seismic source:", f"real SEG-Y `{os.path.basename(seg)}`" if seg else "synthetic forward model (no SEG-Y active; register one in the Data hub)")
    cfg = dict(dz_ft=float(dz), dx=float(dx), dy=float(dx), pad_m=float(pad), anis=float(anis), nsim=int(nsim), seed=int(seed), f_hz=float(f_hz), noise=noise, lam=lam, fc_hz=float(fc), dip_ft_per_km=float(dip), dip_az_deg=float(az), cutoffs=dict(vsh=vsh_c, phi=phi_c, sw=sw_c), bo=bo, petro=dict(rw=rw), use_segy=seg, zone_ft=(12795.0, 13480.5) if zone else None)
    if st.button("Build reservoir model", type="primary"):
        with st.spinner("Modelling (about one to two minutes)..."):
            @st.cache_resource(show_spinner=False)
            def _proj(extra): return PL.load_project(extra_las=extra)
            try: st.session_state["res"] = PL.run(cfg, _proj(tuple(st.session_state.get("extra_lqc", []))))
            except Exception as e: st.error(f"{type(e).__name__}: {e}"); return
    r = st.session_state.get("res")
    if not r: return
    G, L = r["G"], r["L"]; X, Y = np.meshgrid(G["x"], G["y"], indexing="ij"); wells = L.groupby("well")[["x", "y"]].mean().reset_index(); st.success(f"Seismic: {r['seis_source']} · {r['elapsed_s']:.0f} s")
    t = st.tabs(["Maps", "Sections", "Seismic & inversion", "Variograms", "Uncertainty & volumes", "Validation", "Export"])
    with t[0]:
        c1, c2 = st.columns(2)
        with c1: _map(show, X, Y, r["maps"]["net_ft"], "Net pay (ft), kriged mean", wells, "YlGnBu", "ft"); _map(show, X, Y, r["maps"]["phi_pay"], "Mean porosity in pay", wells, "Viridis", "v/v")
        with c2: _map(show, X, Y, r["maps"]["hpt_ft"], "Hydrocarbon pore thickness (ft)", wells, "YlOrBr", "ft"); _map(show, X, Y, r["maps"]["ntg"], "Net-to-gross", wells, "Greens", "")
    with t[1]:
        names = list(wells.well); a_ = st.selectbox("From well", names, 0); b_ = st.selectbox("To well", names, min(1, len(names) - 1)); prop = st.selectbox("Property", ["PHI", "VSH", "SW", "AI (kriged)", "AI (inverted)"]); n = 120
        wa, wb = wells[wells.well == a_].iloc[0], wells[wells.well == b_].iloc[0]; xs = np.linspace(wa.x, wb.x, n); ys = np.linspace(wa.y, wb.y, n); ix = np.abs(G["x"][None, :] - xs[:, None]).argmin(1); iy = np.abs(G["y"][None, :] - ys[:, None]).argmin(1)
        cube = {"PHI": r["props"]["PHI"]["mean"], "VSH": r["props"]["VSH"]["mean"], "SW": r["props"]["SW"]["mean"], "AI (kriged)": r["AI_model"], "AI (inverted)": r["AI_inv"]}[prop]; sec = cube[ix, iy, :].T; dist = np.hypot(xs - xs[0], ys - ys[0]) / 1000.0
        fig = go.Figure(go.Heatmap(x=dist, y=G["z_ft"], z=sec, colorscale="Viridis", colorbar=dict(title=prop))); fig.update_yaxes(autorange="reversed", title="TVD (ft)"); fig.update_xaxes(title=f"Distance {a_} → {b_} (km)"); show(fig)
    with t[2]:
        ti = r["t_ms"]; i0 = st.slider("Inline index", 0, len(G["x"]) - 1, len(G["x"]) // 2); fig = go.Figure(go.Heatmap(x=G["y"], y=ti, z=r["seis_t"][i0].T, colorscale="Greys", zmid=0, colorbar=dict(title="Amp"))); fig.update_yaxes(autorange="reversed", title="TWT (ms)"); fig.update_xaxes(title="Northing (m)"); show(fig)
        fig = go.Figure(go.Heatmap(x=G["y"], y=ti, z=r["AI_inv_t"][i0].T, colorscale="Viridis", colorbar=dict(title="AI"))); fig.update_yaxes(autorange="reversed", title="TWT (ms)"); fig.update_xaxes(title="Northing (m)"); show(fig)
        st.write("Inversion QC against the model that generated the seismic (closed loop for the synthetic case; informative about the algorithm only):", r["inv_qc"]); st.dataframe(r["well_tie"], width="stretch")
        st.write("Time-depth spread between checkshots over their common depth range:", r["tdr_diag"]); w = r["wavelet"]; show(px.line(x=np.arange(len(w)) * r["cfg"]["dt_ms"], y=w, labels={"x": "Time (ms)", "y": "Amplitude"}, title="Wavelet"))
    with t[3]:
        rows = []
        for p, v in r["props"].items():
            vg = v["vario"]; rows.append(dict(property=p, vertical_range_ft=vg["len_ft"], horizontal_range_km=v["ah_m"] / 1000, variance=vg["var"], nugget=vg["nugget"])); fig = go.Figure(); fig.add_scatter(x=vg["lags"], y=vg["gamma"], mode="markers", name="experimental"); hh = np.linspace(0, vg["lags"].max(), 80); fig.add_scatter(x=hh, y=vg["nugget"] + vg["var"] * (1 - np.exp(-3 * hh / vg["len_ft"])), name="exponential fit"); fig.update_layout(title=f"{p}: detrended vertical semivariogram"); fig.update_xaxes(title="Lag (ft)"); fig.update_yaxes(title="Semivariance"); show(fig)
        st.dataframe(pd.DataFrame(rows).round(4), width="stretch")
    with t[4]:
        if "stoiip" in r:
            s = r["stoiip"]; st.write(f"Volume index over the model area (relative index only: it sums every logged depth with assumed Archie, cut-off and Bo inputs, so the absolute number is not credible as a reserve; use it for sensitivity): P90 {s['P90']:.0f}, P50 {s['P50']:.0f}, P10 {s['P10']:.0f} MMstb-equivalent, n = {s['n']}"); show(px.histogram(x=s["all"], nbins=15, labels={"x": "Volume index (MMstb-equivalent)"}))
            c1, c2 = st.columns(2); sm = r["sim_maps"]
            with c1: _map(show, X, Y, sm["hpt_p50"], "HPT P50 (ft)", wells, "YlOrBr", "ft")
            with c2: _map(show, X, Y, sm["hpt_sd"], "HPT standard deviation across realisations (ft)", wells, "Reds", "ft")
        else: st.info("Set the number of realisations above zero.")
    with t[5]:
        st.write("Leave-one-well-out kriging of layer values. skill_vs_trend > 0 means the lateral information from other wells improves on the depth trend alone."); st.dataframe(r["blind"].round(3), width="stretch")
        st.caption("Soku-13 lies below the logged range of the others (z_overlap = False), so its rows are extrapolation tests.")
    with t[6]:
        if st.button("Write VTK / SEG-Y / CSV export"):
            od = os.path.join(C.WORK, "export"); PL.export(r, od); st.write("Wrote:", sorted(os.listdir(od)))
            import zipfile; zf = os.path.join(od, "export.zip")
            with zipfile.ZipFile(zf, "w") as z:
                for f in os.listdir(od):
                    if f != "export.zip": z.write(os.path.join(od, f), f)
            st.download_button("Download export (zip)", open(zf, "rb").read(), "soku_reservoir_export.zip")
