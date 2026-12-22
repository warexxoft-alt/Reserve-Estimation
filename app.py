"""SOKU-GEO v9 - application shell: authentication, theme, grouped navigation.  Run:  python -m streamlit run app.py"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core import auth, ui, pages, style
import os, sys, runpy
os.environ.setdefault("MPLBACKEND", "Agg")              # a GUI backend (Tk/Qt/macOS) used from Streamlit's script thread can kill the process
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # duplicate OpenMP runtimes (torch + scikit-learn) abort the process otherwise
import faulthandler
try:                                                    # native crashes leave a Python traceback in work/crash.log
    _w = os.environ.get("SOKU_WORKDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"); os.makedirs(_w, exist_ok=True); _crash_fh = open(os.path.join(_w, "crash.log"), "a"); faulthandler.enable(_crash_fh, all_threads=True)
except Exception: faulthandler.enable()
import streamlit as st
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    _in_streamlit = get_script_run_ctx(suppress_warning=True) is not None
except Exception: _in_streamlit = True
if not _in_streamlit:
    # Started with "python app.py" / IDLE / "Run" button instead of "streamlit run": there is no Streamlit session, so start the server properly.
    import subprocess
    if os.environ.get("SOKU_NO_LAUNCH"): print("Not running under Streamlit. Start with:  python -m streamlit run app.py"); sys.exit(0)
    print("This is a Streamlit app. Starting it for you: python -m streamlit run app.py  (close this window or press Ctrl+C to stop)")
    try: sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)]))
    except KeyboardInterrupt: sys.exit(0)
st.set_page_config(page_title="SOKU-GEO | Reservoir & environmental analytics", page_icon="🛢️", layout="wide", initial_sidebar_state="expanded")
from core import auth, ui, pages, style
HERE = os.path.dirname(os.path.abspath(__file__))
S = auth.gate()
if S is None: st.stop(); raise SystemExit  # not signed in: the sign-in screen has been drawn
ui.inject()

def workbench(): runpy.run_path(os.path.join(HERE, "workbench.py"))
def show(fig, **kw):
    """Plotly figure in the publication style (white, no grid, 14 pt); camera button exports 4x PNG."""
    st.plotly_chart(style.plotly_style(fig), width="stretch", config=dict(toImageButtonOptions=dict(format="png", scale=4, filename="figure")))
def data_hub_page():
    from core import tabs_reservoir as TR
    if not auth.can("analyst"): st.warning("Analyst or administrator role required to ingest data."); return
    ui.header("Data hub", "Upload or link .segy .las .pth .xlsx .csv .txt (up to 10 GB)"); TR.data_hub_tab(st, show)
def reservoir_page():
    from core import tabs_reservoir as TR
    if not auth.can("analyst"): st.warning("Analyst or administrator role required to build models."); return
    ui.header("Reservoir model (Soku)", "Kriged properties, synthetic seismic, sparse-spike inversion, uncertainty"); TR.reservoir_tab(st, show, 0)
def viz_page():
    from core import page_viz; page_viz.render()
def fig_page():
    from core import page_fig; page_fig.render()
def live_page():
    from core import page_live; page_live.render()
def env_page():
    from core import page_env; page_env.render()

P = st.Page
nav = {"Overview": [P(pages.home, title="Operations overview", icon=":material/dashboard:", default=True)],
       "Subsurface": [P(workbench, title="Well & rock-physics workbench", icon=":material/query_stats:", url_path="workbench"),
                      P(data_hub_page, title="Data hub", icon=":material/upload_file:", url_path="datahub"),
                      P(reservoir_page, title="Reservoir model", icon=":material/layers:", url_path="reservoir"),
                      P(viz_page, title="Visualisation studio 2D-9D", icon=":material/view_in_ar:", url_path="studio"),
                      P(fig_page, title="Publication figure studio", icon=":material/insert_chart:", url_path="figures")],
       "Monitoring": [P(live_page, title="Live data", icon=":material/sensors:", url_path="live"),
                      P(env_page, title="Satellite & contaminants", icon=":material/satellite_alt:", url_path="satellite")],
       "Support": [P(pages.diagnostics, title="System diagnostics", icon=":material/monitor_heart:", url_path="diagnostics")],
       "Account": [P(pages.account, title="My account", icon=":material/person:", url_path="account")]}
if S["role"] == "admin": nav["Account"].append(P(auth.admin_page, title="Users & audit", icon=":material/admin_panel_settings:", url_path="admin"))
st.sidebar.markdown(f"**{ui.APP}**  \n<span style='color:#9FB6D3;font-size:.8rem'>{S['name']} · {S['role']}</span>", unsafe_allow_html=True)
st.navigation(nav).run()
