"""Interface kit: theme CSS, page headers, KPI cards, help panels, status badges, login screen furniture."""
import streamlit as st
APP = "SOKU-GEO"; TAGLINE = "Integrated reservoir, seismic and environmental analytics"
CSS = """
<style>
:root{--navy:#0B2545;--blue:#0F4C81;--sky:#6FB1E8;--ink:#14213D;--mute:#5B6B82;--line:#D5DCE6;--panel:#F2F5F9;--ok:#1B7F5C;--warn:#B7791F;--bad:#B42318}
.block-container{padding-top:1.2rem;padding-bottom:3rem;max-width:1500px}
h1,h2,h3{letter-spacing:-.01em;color:var(--ink)}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.soku-hero{background:linear-gradient(110deg,#0B2545 0%,#13315C 60%,#0F4C81 100%);color:#fff;border-radius:10px;padding:18px 24px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:16px}
.soku-hero h1{color:#fff;font-size:1.45rem;margin:0;font-weight:650}.soku-hero p{margin:2px 0 0;color:#C9D8EA;font-size:.9rem}
.soku-chip{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.72rem;font-weight:600;border:1px solid rgba(255,255,255,.35);color:#fff;margin-left:6px}
.soku-kpi{background:#fff;border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:8px;padding:10px 14px}
.soku-kpi .l{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;color:var(--mute)}.soku-kpi .v{font-size:1.5rem;font-weight:650;color:var(--ink);line-height:1.2}.soku-kpi .s{font-size:.78rem;color:var(--mute)}
.soku-badge{display:inline-block;padding:1px 8px;border-radius:4px;font-size:.74rem;font-weight:600}
.b-ok{background:#E3F4EC;color:var(--ok)}.b-warn{background:#FBF1DC;color:var(--warn)}.b-bad{background:#FCE6E4;color:var(--bad)}.b-syn{background:#E8EEF9;color:#2C4A8B}
.soku-note{border-left:4px solid var(--warn);background:#FFFAF0;padding:8px 12px;border-radius:4px;font-size:.88rem;color:#3d3420;margin:6px 0}
div[data-testid="stTabs"] button[role="tab"]{font-weight:600}
section[data-testid="stSidebar"] .stMarkdown,section[data-testid="stSidebar"] label{color:#E8EEF6}
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 12px}
.stButton>button[kind="primary"]{font-weight:600}

/* v9 refinements */
html{scroll-behavior:smooth}
.stApp{background:#FAFBFD}
div[data-testid="stTabs"] [role="tablist"]{gap:4px;border-bottom:1px solid var(--line)}
div[data-testid="stTabs"] button[role="tab"]{border-radius:8px 8px 0 0;padding:8px 14px;color:var(--mute)}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--blue);background:#EAF1F9}
div[data-testid="stRadio"] > div[role="radiogroup"]{gap:6px 10px}
.stButton>button,.stDownloadButton>button{border-radius:8px;transition:box-shadow .15s,transform .05s}
.stButton>button:hover,.stDownloadButton>button:hover{box-shadow:0 2px 10px rgba(15,76,129,.22)}
.stButton>button:active{transform:translateY(1px)}
div[data-testid="stExpander"]{border:1px solid var(--line);border-radius:10px;background:#fff}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px}
div[data-testid="stFileUploaderDropzone"]{border:2px dashed #9DB4D0;background:#F4F8FD;border-radius:10px}
.soku-sec{background:#fff;border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:10px;padding:12px 18px;margin:4px 0 12px}
.soku-sec h3{margin:0 0 2px;font-size:1.15rem}.soku-sec p{margin:0;color:var(--mute);font-size:.92rem}
.soku-crumb{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);margin-bottom:2px}
.soku-side{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.18);border-radius:8px;padding:8px 10px;margin:4px 0 10px;font-size:.82rem;color:#E8EEF6}
.soku-side b{color:#fff}
section[data-testid="stSidebar"] div[data-testid="stExpander"]{background:rgba(255,255,255,.05);border-color:rgba(255,255,255,.18)}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary{color:#fff;font-weight:600}
section[data-testid="stSidebar"] .stCaption,section[data-testid="stSidebar"] small{color:#B9C8DC}
[data-testid="stTooltipIcon"] svg{opacity:.75}
::-webkit-scrollbar{width:10px;height:10px}::-webkit-scrollbar-thumb{background:#B8C4D6;border-radius:6px}
@media (max-width:900px){.soku-hero{flex-direction:column;align-items:flex-start}}
</style>"""
def inject(): st.markdown(CSS, unsafe_allow_html=True)
def header(title, subtitle="", chips=()):
    ch = "".join(f'<span class="soku-chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="soku-hero"><div><h1>{title}</h1><p>{subtitle}</p></div><div>{ch}</div></div>', unsafe_allow_html=True)
def kpi(col, label, value, sub=""): col.markdown(f'<div class="soku-kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
def badge(text, kind="ok"): return f'<span class="soku-badge b-{kind}">{text}</span>'
def note(text): st.markdown(f'<div class="soku-note">{text}</div>', unsafe_allow_html=True)
def help_panel(title, body_md, expanded=False):
    with st.expander(f"How this works: {title}", expanded=expanded): st.markdown(body_md)
def login_css():
    st.markdown(CSS + "<style>section[data-testid='stSidebar']{display:none}.block-container{padding-top:6vh}</style>", unsafe_allow_html=True)
def login_header():
    st.markdown(f'<div style="text-align:center;margin-bottom:14px"><div style="font-size:2rem;font-weight:700;color:#0B2545;letter-spacing:.04em">{APP}</div><div style="color:#5B6B82">{TAGLINE}</div></div>', unsafe_allow_html=True)
def login_footer(): st.caption("Authorised use only. Activity is recorded in the audit log.")

def section_info(name, guide, group=None):
    """Section card with a one-line purpose and a collapsible 'how to use' (what it does / how to read it / limits)."""
    what, read, lim = guide.get(name, (name, "", ""))
    st.markdown(f'<div class="soku-sec"><div class="soku-crumb">{group or "Workbench"}</div><h3>{name}</h3><p>{what}</p></div>', unsafe_allow_html=True)
    if read or lim:
        with st.expander("How to use and read this tab"):
            if read: st.markdown(f"**How to read it.** {read}")
            if lim: st.markdown(f"**Limits.** {lim}")
def side_card(html): st.sidebar.markdown(f'<div class="soku-side">{html}</div>', unsafe_allow_html=True)
