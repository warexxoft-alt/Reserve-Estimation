"""High-definition and advanced interactive plots for the workbench (Plotly). Export settings (format, scale, size) come from the sidebar 'Plot quality' panel.
Look: white background, no grid, >=14 pt text, 1.5 pt axes/lines (core.style.plotly_style). Camera button exports PNG at 1-8x or SVG."""
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px
from plotly.subplots import make_subplots
from . import style
DEFAULT = dict(fmt="png", scale=4, width=1400, height=800, font=14, cmap="Viridis")
PAL = ["#0F4C81", "#D1495B", "#2A9D8F", "#E9A23B", "#6A4C93", "#3D5A80", "#8D6A9F", "#43AA8B", "#F28F3B", "#577590"]

def settings(ss=None):
    try:
        import streamlit as st; ss = ss if ss is not None else st.session_state
        return {k: ss.get(f"hd_{k}", v) for k, v in DEFAULT.items()}
    except Exception: return dict(DEFAULT)
def plot_config(s=None):
    s = s or settings(); return dict(displaylogo=False, responsive=True, scrollZoom=True, modeBarButtonsToAdd=["drawline", "drawrect", "eraseshape"], modeBarButtonsToRemove=["lasso2d"],
                                      toImageButtonOptions=dict(format=s["fmt"], scale=s["scale"], width=s["width"], height=s["height"], filename="soku_figure"))
def finish(fig, s=None):
    """Publication style + the user's font size + unified hover."""
    s = s or settings(); style.plotly_style(fig); fig.update_layout(font=dict(size=s["font"]), hoverlabel=dict(font_size=max(12, s["font"] - 1), bgcolor="white"), margin=dict(l=70, r=30, t=60, b=60), legend=dict(font=dict(size=s["font"]))); return fig
def show(fig, key=None):
    import streamlit as st; s = settings(); st.plotly_chart(finish(fig, s), width="stretch", config=plot_config(s), key=key)

# ------------------------------------------------------------------ data & QC
def completeness(df):
    """Left: percentage of valid samples per curve; right: depth-coverage strip (dark = valid)."""
    pct = (100 * df.notna().mean()).sort_values(); n = len(df); step = max(1, n // 600); m = df.notna().iloc[::step].T.astype(int)
    f = make_subplots(1, 2, column_widths=[.35, .65], horizontal_spacing=.12, subplot_titles=("Valid samples (%)", "Coverage along depth (dark = valid)"))
    f.add_bar(x=pct.values, y=pct.index, orientation="h", marker_color=[PAL[0] if v > 90 else (PAL[3] if v > 30 else PAL[1]) for v in pct.values], row=1, col=1, hovertemplate="%{y}: %{x:.1f} %<extra></extra>")
    f.add_heatmap(z=m.values, x=df.index.values[::step], y=m.index, colorscale=[[0, "#F4F6FA"], [1, "#0F4C81"]], showscale=False, row=1, col=2, hovertemplate="%{y} @ %{x:.0f}<extra></extra>")
    f.update_xaxes(range=[0, 100], row=1, col=1); f.update_xaxes(title_text="Depth", row=1, col=2); f.update_layout(height=max(420, 22 * len(pct) + 120), showlegend=False); return f
def corr_clustered(df, cols=None, method="spearman"):
    from scipy.cluster.hierarchy import linkage, leaves_list
    cols = cols or list(df.columns); c = df[cols].corr(method=method).fillna(0); o = leaves_list(linkage(1 - np.abs(c.values), "average")); c = c.iloc[o, o]
    f = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=-1, zmax=1, colorscale="RdBu_r", text=np.round(c.values, 2), texttemplate="%{text}", colorbar=dict(title=method.capitalize()), hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    f.update_yaxes(autorange="reversed", scaleanchor="x"); f.update_layout(height=max(520, 34 * len(c)), title=f"{method.capitalize()} correlation, clustered"); return f
def ridgeline(df, cols, normalise=True):
    f = go.Figure()
    for i, c in enumerate(cols):
        v = df[c].dropna().values
        if len(v) < 10: continue
        if normalise: v = (v - np.nanmedian(v)) / (np.nanpercentile(v, 95) - np.nanpercentile(v, 5) + 1e-12)
        f.add_violin(x=v, name=c, side="positive", orientation="h", width=1.8, line_color=PAL[i % 10], fillcolor=PAL[i % 10], opacity=.55, meanline_visible=True, points=False, spanmode="hard")
    f.update_layout(title="Distributions (robust-scaled: median 0, P5–P95 = 1)", violinmode="overlay", height=max(420, 52 * len(cols) + 140), showlegend=False); return f
def density_xplot(d, x, y, color=None, title=None, logx=False, logy=False):
    """Scatter with 2-D density contours and marginal histograms."""
    t = d[[x, y] + ([color] if color else [])].dropna()
    f = px.scatter(t, x=x, y=y, marginal_x="histogram", marginal_y="histogram", opacity=.55, log_x=logx, log_y=logy)
    if color: f.data[0].marker = dict(color=t[color].values, colorscale="Viridis", showscale=True, colorbar=dict(title=color, x=1.12), size=6, opacity=.6)
    f.add_trace(go.Histogram2dContour(x=t[x], y=t[y], colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,.45)"]], contours=dict(coloring="lines", showlabels=False), line=dict(width=1.5), showscale=False, ncontours=6, hoverinfo="skip"), row=1, col=1) if not (logx or logy) else None
    f.update_layout(height=700, title=title or f"{y} vs {x}"); return f

# ------------------------------------------------------------------ petrophysics
def pickett(d, rw=0.05, a=1.0, m=2.0, n=2.0, color="VSH"):
    """Pickett plot: log RT against log porosity; lines of constant Sw (Archie)."""
    t = d[["RT", "PHIND"] + ([color] if color in d else [])].dropna(); t = t[(t.RT > 0) & (t.PHIND > 0.01)]
    f = px.scatter(t, x="RT", y="PHIND", color=color if color in t else None, log_x=True, log_y=True, color_continuous_scale="Viridis", opacity=.6, render_mode="webgl")
    phi = np.logspace(np.log10(max(t.PHIND.min() * .8, .01)), np.log10(min(t.PHIND.max() * 1.2, .6)), 40)
    for sw, dash in ((1.0, "solid"), (.5, "dash"), (.25, "dot")): f.add_scatter(x=a * rw / (phi ** m * sw ** n), y=phi, mode="lines", line=dict(color="black", dash=dash, width=1.5), name=f"Sw = {int(sw*100)} %")
    f.update_layout(height=620, title=f"Pickett plot (Rw {rw}, a {a}, m {m}, n {n})", legend=dict(orientation="h", y=-0.14, x=0)); f.update_xaxes(title="RT (ohm·m)", range=[np.log10(t.RT.min() * .8), np.log10(t.RT.max() * 1.5)]); f.update_yaxes(title="Porosity (v/v)"); return f
def buckles(d):
    """Buckles plot: Sw against porosity with lines of constant bulk-volume water (PHI*Sw)."""
    t = d[["PHIND", "SW"] + (["VSH"] if "VSH" in d else [])].dropna(); f = px.scatter(t, x="PHIND", y="SW", color="VSH" if "VSH" in t else None, color_continuous_scale="Viridis", opacity=.6, render_mode="webgl"); phi = np.linspace(max(t.PHIND.min(), .02), t.PHIND.max(), 60)
    for b in (.02, .04, .06, .08, .10): f.add_scatter(x=phi, y=np.clip(b / phi, 0, 1), mode="lines", line=dict(color="black", width=1.5, dash="dot"), name=f"BVW {b:.2f}")
    f.update_yaxes(range=[0, 1.02], title="Water saturation"); f.update_xaxes(title="Porosity (v/v)"); f.update_layout(height=560, title="Buckles plot: bulk-volume-water lines", legend=dict(orientation="h", y=-0.18, x=0)); return f
def neutron_density(d):
    t = d[["TNPH", "RHOB"] + (["GR_JN"] if "GR_JN" in d else [])].dropna(); f = px.scatter(t, x="TNPH", y="RHOB", color="GR_JN" if "GR_JN" in t else None, color_continuous_scale="Turbo", opacity=.6, render_mode="webgl")
    f.update_yaxes(autorange="reversed", title="RHOB (g/cc)"); f.update_xaxes(title="Neutron porosity (v/v)"); f.update_layout(height=560, title="Neutron–density crossplot (coloured by GR)")
    f.add_trace(go.Histogram2dContour(x=t.TNPH, y=t.RHOB, colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,.4)"]], showscale=False, contours=dict(coloring="lines"), line=dict(width=1.5), ncontours=6, hoverinfo="skip")); return f
def netpay_cum(w, flag, step):
    """Cumulative net pay along depth next to the flag, and a histogram of porosity inside net pay."""
    z = w.index.values; cum = np.cumsum(flag.values * step); f = make_subplots(1, 2, column_widths=[.6, .4], subplot_titles=("Cumulative net pay (ft)", "Porosity in net pay vs rest"))
    f.add_scatter(x=cum, y=z, mode="lines", line=dict(color=PAL[0], width=1.5), row=1, col=1, name="cumulative"); f.update_yaxes(autorange="reversed", title_text="Depth", row=1, col=1)
    for lab, msk, col in (("Net pay", flag.values, PAL[1]), ("Other", ~flag.values, "#9AA5B1")):
        v = w.PHIND[msk].dropna(); f.add_histogram(x=v, name=lab, marker_color=col, opacity=.65, histnorm="probability density", nbinsx=30, row=1, col=2)
    f.update_layout(barmode="overlay", height=520); return f
# ------------------------------------------------------------------ rock physics
def template_3d(rp, d):
    """3-D view: templates (AI, Vp/Vs, porosity) and well samples."""
    f = go.Figure()
    for i, (nm, g) in enumerate(rp.groupby("model")): f.add_scatter3d(x=g.AI, y=g.VpVs, z=g.phi, mode="lines", line=dict(width=6, color=PAL[i % 10]), name=nm)
    if {"AI", "VPVS", "PHIND"} <= set(d):
        t = d.dropna(subset=["AI", "VPVS", "PHIND"]); t = t.iloc[:: max(1, len(t) // 1500)]; f.add_scatter3d(x=t.AI, y=t.VPVS, z=t.PHIND, mode="markers", marker=dict(size=3, color=t.PHIND, colorscale="Viridis", opacity=.7), name="well")
    f.update_layout(height=640, scene=dict(xaxis_title="AI", yaxis_title="Vp/Vs", zaxis_title="Porosity"), title="Templates and well data in AI – Vp/Vs – porosity space"); return f
def template_density(rp, d):
    """AI against Vp/Vs: well-data density (hexagon-like 2-D histogram) with the rock-physics templates on top."""
    f = go.Figure()
    if {"AI", "VPVS"} <= set(d):
        t = d.dropna(subset=["AI", "VPVS"]); f.add_histogram2d(x=t.AI, y=t.VPVS, nbinsx=50, nbinsy=50, colorscale="Blues", colorbar=dict(title="samples"), hovertemplate="AI %{x:.0f}, Vp/Vs %{y:.2f}: %{z}<extra></extra>")
    for i, (nm, g) in enumerate(rp.groupby("model")): f.add_scatter(x=g.AI, y=g.VpVs, mode="lines+markers", line=dict(width=1.5, color=PAL[(i + 1) % 10]), marker=dict(size=5), name=nm, text=g.phi.round(3), hovertemplate=nm + "<br>AI %{x:.0f}, Vp/Vs %{y:.2f}, φ %{text}<extra></extra>")
    f.update_layout(height=600, title="Well-data density over rock-physics templates"); f.update_xaxes(title="AI (g/cc·m/s)"); f.update_yaxes(title="Vp/Vs"); return f
def seismogram_panel(t, tr, rc):
    """Reflectivity and the synthetic trace (wiggle with filled positive lobes) on a shared time axis."""
    f = make_subplots(1, 2, shared_yaxes=True, column_widths=[.35, .65], horizontal_spacing=.03, subplot_titles=("Reflectivity", "Synthetic seismogram"))
    f.add_scatter(x=rc, y=t, mode="lines", line=dict(color="#9AA5B1", width=1.5), row=1, col=1); f.add_scatter(x=tr, y=t, mode="lines", line=dict(color="black", width=1.5), row=1, col=2)
    f.add_scatter(x=np.where(tr > 0, tr, 0), y=t, mode="lines", line=dict(width=0), fill="tozerox", fillcolor="rgba(15,76,129,.45)", showlegend=False, hoverinfo="skip", row=1, col=2)
    f.update_yaxes(autorange="reversed", title_text="TWT (s)", row=1, col=1); f.update_layout(height=640, showlegend=False); return f
