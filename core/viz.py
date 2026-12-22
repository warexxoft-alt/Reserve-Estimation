"""Plotly figure builders (1D-9D encodings, S-curves, diagnostics, seismic, 3D well path)."""
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
PAL = px.colors.qualitative.Safe

def log_panel(d, curves, depth_name="MD (ft)", title="Well-log panel"):
    fig = make_subplots(rows=1, cols=len(curves), shared_yaxes=True, horizontal_spacing=0.02, subplot_titles=curves)
    for i, c in enumerate(curves, 1):
        fig.add_trace(go.Scattergl(x=d[c], y=d.index, mode="lines", line=dict(width=1, color=PAL[(i - 1) % len(PAL)]), name=c), 1, i)
    fig.update_yaxes(autorange="reversed", title=depth_name, row=1, col=1); fig.update_layout(height=700, showlegend=False, title=title, margin=dict(t=60)); return fig

def crossplot_fits(x, y, fitdf, forms=("linear", "poly2", "power", "S-curve (logistic)"), xl="x", yl="y"):
    from .fits import FORMS
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", marker=dict(size=4, opacity=.35), name="data")); xs = np.linspace(np.nanmin(x), np.nanmax(x), 300)
    for _, r in fitdf.iterrows():
        if r.form in forms: fig.add_trace(go.Scatter(x=xs, y=FORMS[r.form][0](xs, *r.params), mode="lines", name=f"{r.form} (R²={r.R2:.3f}, AIC={r.AIC:.0f})"))
    fig.update_layout(xaxis_title=xl, yaxis_title=yl, height=520); return fig

def s_curve_cdf(samples_dict, xl="STOIIP (MMbbl)"):
    """Cumulative S-curve (exceedance) with P90/P50/P10 markers for each sample set."""
    fig = go.Figure()
    for i, (k, s) in enumerate(samples_dict.items()):
        s = np.sort(s); p = 1 - (np.arange(len(s)) + 0.5) / len(s); fig.add_trace(go.Scatter(x=s, y=p * 100, mode="lines", name=k, line=dict(color=PAL[i])))
        for q, lab in ((90, "P90"), (50, "P50"), (10, "P10")): fig.add_trace(go.Scatter(x=[np.percentile(s, 100 - q)], y=[q], mode="markers+text", text=[lab], textposition="top right", marker=dict(size=8, color=PAL[i]), showlegend=False))
    fig.update_layout(xaxis_title=xl, yaxis_title="Probability of exceedance (%)", height=480); return fig

def scatter_nd(df, x, y, z=None, color=None, size=None, symbol=None, frame=None, facet_col=None, facet_row=None, hover=None, max_pts=6000):
    """Up to 9 simultaneous encodings: x,y,z (3), colour (4), size (5), symbol (6), animation frame (7), facet column (8), facet row (9).
    Nine encoded variables is a visual device, not a 9-dimensional geometry."""
    d = df.dropna(subset=[c for c in (x, y, z, color, size) if c]).copy()
    if len(d) > max_pts: d = d.sample(max_pts, random_state=0).sort_index()
    for c in (symbol, frame, facet_col, facet_row):
        if c and pd.api.types.is_numeric_dtype(d[c]): d[c + "_bin"] = pd.qcut(d[c], 4 if c != frame else 6, duplicates="drop").astype(str); 
    m = lambda c: (c + "_bin") if c and (c + "_bin") in d else c
    if size: d["_s"] = (d[size] - d[size].min()) / (np.ptp(d[size]) + 1e-12) * 0.9 + 0.1
    common = dict(color=color, hover_data=hover, symbol=m(symbol))
    if z:
        kw = dict(common, size="_s" if size else None, animation_frame=m(frame)); fig = px.scatter_3d(d, x=x, y=y, z=z, **{k: v for k, v in kw.items() if v}, size_max=12)
    else:
        kw = dict(common, size="_s" if size else None, animation_frame=m(frame), facet_col=m(facet_col), facet_row=m(facet_row)); fig = px.scatter(d, x=x, y=y, **{k: v for k, v in kw.items() if v}, size_max=14)
    fig.update_layout(height=650); return fig

def parallel(df, cols, color):
    d = df[list(dict.fromkeys(cols + [color]))].dropna(); return px.parallel_coordinates(d, dimensions=cols, color=color, color_continuous_scale="Viridis").update_layout(height=520)

def splom(df, cols, color=None):
    d = df[list(dict.fromkeys(cols + ([color] if color else [])))].dropna(); d = d.sample(min(1500, len(d)), random_state=0)
    return px.scatter_matrix(d, dimensions=cols, color=color, opacity=.4).update_traces(diagonal_visible=False, marker=dict(size=2)).update_layout(height=750)

def radar(metrics_df, cols, title="Normalised model scorecard"):
    """Radar of metrics, each min-max scaled so outer = better."""
    m = metrics_df[cols].copy()
    for c in cols: m[c] = (m[c].max() - m[c]) / (np.ptp(m[c]) + 1e-12) if c in ("RMSE", "MAE", "MAPE") else (m[c] - m[c].min()) / (np.ptp(m[c]) + 1e-12)
    fig = go.Figure()
    for k, r in m.iterrows(): fig.add_trace(go.Scatterpolar(r=list(r.values) + [r.values[0]], theta=cols + [cols[0]], name=k, fill="toself", opacity=.35))
    return fig.update_layout(height=550, title=title)

def residual_panel(y, p, depth, name):
    r = y - p; fig = make_subplots(rows=2, cols=2, subplot_titles=("Predicted vs observed", "Residuals vs depth", "Residual histogram", "Normal Q-Q"))
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    fig.add_trace(go.Scattergl(x=y, y=p, mode="markers", marker=dict(size=3, opacity=.4)), 1, 1); fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash")), 1, 1)
    fig.add_trace(go.Scattergl(x=depth, y=r, mode="markers", marker=dict(size=3, opacity=.5)), 1, 2); fig.add_trace(go.Histogram(x=r, nbinsx=40), 2, 1)
    (osm, osr), (sl, ic, _) = stats.probplot(r, dist="norm"); fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", marker=dict(size=3)), 2, 2)
    fig.add_trace(go.Scatter(x=osm, y=sl * osm + ic, mode="lines"), 2, 2); fig.update_layout(height=700, showlegend=False, title=f"Diagnostics: {name}"); return fig

def bar_metric(df, metric, title=None, err=None):
    d = df[metric].sort_values(); fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", error_x=dict(array=err.reindex(d.index).values) if err is not None else None))
    return fig.update_layout(height=max(350, 28 * len(d)), title=title or metric, xaxis_title=metric)

def fold_box(ftab, metric="RMSE"): return px.box(ftab, x="model", y=metric, points="all").update_layout(height=480, xaxis_tickangle=-30)

def heat(df, title="", fmt=".2f", scale="RdBu_r"):
    return px.imshow(df, text_auto=fmt, aspect="auto", color_continuous_scale=scale, title=title).update_layout(height=500)

def seismic_section(vol, t, il=None, xl=None):
    sl = vol[vol.shape[0] // 2] if il is None else vol[il]; a = np.percentile(np.abs(sl), 99)
    return go.Figure(go.Heatmap(z=sl.T, y=t, colorscale="Greys", zmin=-a, zmax=a)).update_layout(yaxis=dict(autorange="reversed", title="TWT (s)"), xaxis_title="crossline", height=550)

def well_path_3d(pth, md_color=True):
    d = pth.copy(); return go.Figure(go.Scatter3d(x=d.x_m, y=d.y_m, z=-d.z_m, mode="lines+markers", marker=dict(size=3, color=d.md_a_ft, colorscale="Viridis", colorbar=dict(title="MD ft")), line=dict(width=5))).update_layout(height=600, scene=dict(zaxis_title="-depth (m)"))
