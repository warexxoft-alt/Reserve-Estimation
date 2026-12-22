"""Live data page: connect a stream, process it in real time, show tracks, QC flags, alarms and online prediction."""
import os, time, numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
from . import realtime as RT, ui, auth, style, config as C

@st.cache_resource(show_spinner="Fitting the Soku-13 shear-slowness model ...")
def _model(): return RT.soku13_task_a_model()

def _make_source(kind, p):
    if kind == "Simulated well (synthetic demo)": return RT.SimulatedWell(seed=p["seed"], rows_per_poll=p["rows"])
    if kind == "HTTP / REST polling": return RT.HttpPoll(p["url"], p.get("token") or None, time_col=p.get("tcol") or None)
    if kind == "Folder watch (CSV export folder)": return RT.FolderWatch(p["folder"])
    return RT.MqttSource(p["host"], p["topic"], int(p["port"]), p.get("user") or None, p.get("pw") or None)

def _plot(d, curves, depth_mode):
    xcol = "DEPT" if depth_mode and "DEPT" in d else "time"; fig = make_subplots(rows=1, cols=len(curves), shared_yaxes=depth_mode, horizontal_spacing=.03 if depth_mode else .06, subplot_titles=curves)
    for i, c in enumerate(curves, 1):
        yc = c + "_clean" if c + "_clean" in d else c
        if depth_mode: fig.add_trace(go.Scatter(x=d[yc], y=d[xcol], mode="lines", line=dict(width=1.5, color="#0F4C81"), name=c, showlegend=False), 1, i)
        else: fig.add_trace(go.Scatter(x=d[xcol], y=d[yc], mode="lines", line=dict(width=1.5, color="#0F4C81"), name=c, showlegend=False), 1, i)
        bad = d[d.qc_flag] if "qc_flag" in d else d.iloc[:0]
        if len(bad):
            xb, yb = (bad[c], bad[xcol]) if depth_mode else (bad[xcol], bad[c])
            fig.add_trace(go.Scatter(x=xb, y=yb, mode="markers", marker=dict(color="#B42318", size=6, symbol="x"), name="QC flag", showlegend=(i == 1)), 1, i)
    if depth_mode: fig.update_yaxes(autorange="reversed", title_text="Depth (ft)", row=1, col=1)
    fig.update_layout(height=520); return fig

def render():
    ui.header("Live data", "Real-time acquisition, processing and prediction", ("polling", "Hampel QC", "online model"))
    if not auth.can("analyst"): st.warning("Analyst or administrator role required to start live sources."); return
    ss = st.session_state; L = ss.setdefault("live", dict(src=None, proc=None, running=False, kind=None, log=[]))
    ui.help_panel("data flow and limits", """**Flow:** source → `poll()` every *N* seconds → column mapping → physical-range QC → Hampel despiking → EWMA smoothing → alarms → optional model prediction.
The page polls on a timer (it is not a message broker). The buffer is memory-bound (max rows setting). Credentials typed here live only in this browser session and are never written to disk.
*Simulated well* is **synthetic** and exists to exercise the pipeline. The shear-slowness model is fitted to the single Soku-13 well (n = 1,338) and is a demonstration, not validated for other wells (see Results: cross-well skill is limited).""")
    with st.expander("Source and processing settings", expanded=L["src"] is None):
        c = st.columns([2, 1, 1, 1]); kind = c[0].selectbox("Source", ["Simulated well (synthetic demo)", "HTTP / REST polling", "Folder watch (CSV export folder)", "MQTT broker"])
        every = c[1].number_input("Poll every (s)", 1, 3600, 2); maxrows = c[2].number_input("Buffer rows", 500, 200000, 5000, 500); zt = c[3].number_input("Hampel threshold (σ)", 3.0, 10.0, 5.0, .5)
        p = dict(seed=int(c[1].number_input("Sim seed", 0, 999, 1)) if kind.startswith("Sim") else 0, rows=3)
        if kind.startswith("HTTP"): c2 = st.columns([3, 1, 1]); p["url"] = c2[0].text_input("URL (JSON list / {'data': [...]} / CSV)"); p["token"] = c2[1].text_input("Bearer token (optional)", type="password"); p["tcol"] = c2[2].text_input("Time column (optional)")
        elif kind.startswith("Folder"): p["folder"] = st.text_input("Folder to watch", os.path.join(C.DATA, "inbox", "live")); st.caption("New rows appended to *.csv files here are picked up; a header line is required.")
        elif kind.startswith("MQTT"):
            c2 = st.columns(5); p["host"] = c2[0].text_input("Host"); p["port"] = c2[1].number_input("Port", 1, 65535, 1883); p["topic"] = c2[2].text_input("Topic", "wells/soku/logs"); p["user"] = c2[3].text_input("User"); p["pw"] = c2[4].text_input("Password", type="password"); st.caption("Messages must be JSON objects; needs `pip install paho-mqtt`.")
        cm = st.text_input("Column mapping (incoming=standard, comma separated)", "", placeholder="gamma=GR, density=RHOB, sonic=DTC, depth_ft=DEPT"); use_model = st.checkbox("Online prediction of shear slowness (DTS) from DTC, GR, TNPH, RHOB, log10 RT", True)
        b = st.columns(4)
        if b[0].button("Connect / restart", type="primary"):
            try:
                if L["src"]: L["src"].close()
                cmap = dict(x.split("=", 1) for x in cm.split(",") if "=" in x); cmap = {a.strip(): b_.strip() for a, b_ in cmap.items()}
                mdl, feat, n = _model() if use_model else (None, None, 0)
                L.update(src=_make_source(kind, p), proc=RT.StreamProcessor(cmap, int(maxrows), z_thresh=float(zt), model=mdl, features=feat), kind=kind, running=True, every=int(every), log=[]); st.rerun()
            except Exception as e: st.error(f"Could not connect: {type(e).__name__}: {e}")
        if b[1].button("Pause" if L["running"] else "Resume") and L["src"]: L["running"] = not L["running"]; st.rerun()
        if b[2].button("Clear buffer") and L["proc"]: L["proc"].raw = L["proc"].raw.iloc[:0]; L["proc"].n_total = 0; st.rerun()
    if L["src"] is None: st.info("Choose a source and press **Connect / restart**. The simulated stream needs nothing else."); return
    if L["src"].synthetic: st.markdown(ui.badge("SYNTHETIC STREAM", "syn") + "  data are generated, not measured", unsafe_allow_html=True)

    @st.fragment(run_every=(L.get("every", 2) if L["running"] else None))
    def live():
        try: new = L["src"].poll(); n = L["proc"].ingest(new)
        except Exception as e: n = 0; L["log"].append(f"{time.strftime('%H:%M:%S')} poll error: {type(e).__name__}: {e}"); L["log"] = L["log"][-20:]
        d = L["proc"].processed(); s = L["proc"].stats(); c = st.columns(5)
        ui.kpi(c[0], "Rows received", f"{s['rows_total']:,}", f"+{n} last poll"); ui.kpi(c[1], "In buffer", f"{s['rows_buffer']:,}"); ui.kpi(c[2], "QC flagged", f"{s['qc_flagged']:,}", f"{100 * s['flag_rate']:.1f} % of buffer")
        ui.kpi(c[3], "Status", "LIVE" if L["running"] else "PAUSED", f"every {L.get('every', 2)} s"); ui.kpi(c[4], "Last depth", f"{d['DEPT'].iloc[-1]:,.1f}" if len(d) and "DEPT" in d else "n/a", "ft")
        if L["log"]: st.warning(L["log"][-1])
        if d.empty: st.info("Waiting for data ..."); return
        num = [x for x in d.columns if x not in ("time", "DEPT", "qc_flag") and not x.endswith("_clean") and pd.api.types.is_numeric_dtype(d[x])]
        pick = st.multiselect("Curves", num, default=[x for x in ("GR", "RHOB", "DTC", "TNPH", "RT") if x in num][:5] or num[:4], key="live_curves"); win = st.slider("Show last N rows", 50, max(100, len(d)), min(400, len(d)), key="live_win")
        dm = st.toggle("Depth track view", value="DEPT" in d, key="live_depth")
        if pick: st.plotly_chart(style.plotly_style(_plot(d.tail(win), pick, dm)), width="stretch", key=f"lp{int(time.time() * 1000)}")
        if "DTS_pred" in d and d.DTS_pred.notna().any():
            f2 = go.Figure(); f2.add_trace(go.Scatter(x=d.tail(win)["DEPT" if "DEPT" in d else "time"], y=d.tail(win).DTS_pred, mode="lines", line=dict(width=1.5, color="#E07A1F"), name="DTS predicted")); f2.update_layout(height=300, xaxis_title="Depth (ft)" if "DEPT" in d else "Time", yaxis_title="DTS (µs/ft)"); st.plotly_chart(style.plotly_style(f2), width="stretch", key=f"lq{int(time.time() * 1000)}")
            st.caption("Prediction from a model fitted on Soku-13 only; treat as indicative. Compare with a measured dipole log when one arrives.")
        with st.expander("Alarms"):
            lim = {c_: (st.number_input(f"{c_} min", value=float(d[c_].min()) - 1, key=f"lo{c_}"), st.number_input(f"{c_} max", value=float(d[c_].max()) + 1, key=f"hi{c_}")) for c_ in pick[:3]}
            br = [dict(curve=k, n_below=int((d[k] < v[0]).sum()), n_above=int((d[k] > v[1]).sum())) for k, v in lim.items()]; st.dataframe(br, hide_index=True)
        st.download_button("Download processed buffer (CSV)", d.to_csv(index=False).encode(), "live_buffer.csv", key=f"dl{int(time.time() * 1000)}")
    live()
