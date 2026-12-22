"""Publication style: white background, no grid, fonts >= 14 pt, 1.5 pt lines/outlines, high-resolution export."""
import matplotlib as mpl
DPI = 400
def apply_mpl():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": DPI, "figure.dpi": 100,
        "axes.grid": False, "axes.linewidth": 1.5, "lines.linewidth": 1.5, "patch.linewidth": 1.5, "lines.markeredgewidth": 1.5,
        "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.major.size": 4, "ytick.major.size": 4,
        "font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 14, "legend.frameon": False, "figure.titlesize": 14, "axes.spines.top": True, "axes.spines.right": True,
        "hatch.linewidth": 1.5, "boxplot.boxprops.linewidth": 1.5, "boxplot.whiskerprops.linewidth": 1.5, "boxplot.medianprops.linewidth": 1.5,
        "boxplot.capprops.linewidth": 1.5, "errorbar.capsize": 3,
    })
def panel(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="right")
def plotly_style(fig, scale_note=True):
    """Apply the same look to a Plotly figure (white, no grid, >=12 pt text, 1.0 pt lines/outlines)."""
    fig.update_layout(template="plotly_white", plot_bgcolor="white", paper_bgcolor="white", font=dict(size=14, color="black"),
                      legend=dict(font=dict(size=14)), title_font=dict(size=14))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linewidth=1.5, linecolor="black", mirror=True, ticks="outside", tickwidth=1.5,
                     tickfont=dict(size=14), title_font=dict(size=14))
    fig.update_yaxes(showgrid=False, zeroline=False, showline=True, linewidth=1.5, linecolor="black", mirror=True, ticks="outside", tickwidth=1.5,
                     tickfont=dict(size=14), title_font=dict(size=14))
    for a in fig.layout.annotations: a.font = dict(size=14)
    try:
        fig.update_scenes(xaxis=dict(showgrid=False, backgroundcolor="white", showbackground=False, linecolor="black", linewidth=1.5),
                          yaxis=dict(showgrid=False, backgroundcolor="white", showbackground=False, linecolor="black", linewidth=1.5),
                          zaxis=dict(showgrid=False, backgroundcolor="white", showbackground=False, linecolor="black", linewidth=1.5))
    except Exception: pass
    for tr in fig.data:
        t = tr.type
        if t in ("scatter", "scattergl"):
            if getattr(tr, "line", None) is not None and tr.mode and "lines" in tr.mode: tr.line.width = 1.5
            if tr.mode and "markers" in tr.mode and tr.marker is not None:
                n = len(tr.x) if getattr(tr, "x", None) is not None else 0
                tr.marker.line = dict(width=1.5 if n <= 300 else 0.0, color="black")
        elif t in ("bar", "histogram", "box", "violin"):
            tr.marker.line = dict(width=1.5, color="black")
        elif t == "scatterpolar": tr.line = dict(width=1.5)
        elif t == "scatter3d":
            if tr.mode and "lines" in tr.mode: tr.line.width = 3
    fig.update_polars(radialaxis=dict(showgrid=False, linecolor="black", linewidth=1.5), angularaxis=dict(showgrid=False, linecolor="black", linewidth=1.5)) if any(t.type == "scatterpolar" for t in fig.data) else None
    return fig
