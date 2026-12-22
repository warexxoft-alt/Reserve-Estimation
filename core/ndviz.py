"""Reservoir visualisation studio: 2D maps/sections, 3D (PyVista/VTK + Plotly), 4D animation (depth / time / realisation), and 5D-9D multivariate encodings.
Operates on the dict returned by core.pipeline.run(). 'N-D' = number of variables encoded simultaneously (position, colour, size, symbol, animation, facets); it is a
visual device, not an N-dimensional geometry. Units: x, y in m (as supplied), depth in ft TVD (converted to m for 3-D rendering), time in ms TWT."""
import os, io, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from plotly.subplots import make_subplots
from . import reservoir as R, viz

FT = 0.3048
def cubes(R_):
    """name -> (nx, ny, nz) depth-domain cubes available from a pipeline run."""
    G = R_["G"]; c = dict(PHI=R_["props"]["PHI"]["mean"], VSH=R_["props"]["VSH"]["mean"], SW=R_["props"]["SW"]["mean"], AI_model=R_["AI_model"], AI_inverted=R_["AI_inv"])
    try: c["Seismic_amp"] = R.to_depth(R_["seis_t"], R_["t_ms"], G, R_["tdr"])
    except Exception: pass
    for p in ("PHI", "VSH", "SW"):
        if "krig_sd" in R_["props"][p]: c[f"{p}_krig_sd"] = R_["props"][p]["krig_sd"]
        if "sims" in R_["props"][p] and len(R_["props"][p]["sims"]) > 1: c[f"{p}_sim_sd"] = R_["props"][p]["sims"].std(0)
    from . import config as _C; cf = dict(_C.CUTOFFS, **(R_["cfg"].get("cutoffs") or {})); c["Net_pay"] = ((c["VSH"] < cf["vsh"]) & (c["PHI"] > cf["phi"]) & (c["SW"] < cf["sw"])).astype("float32")
    c["TWT_ms"] = np.broadcast_to(R_["tdr"](G["z_ft"])[None, None, :], c["PHI"].shape).astype("float32")
    return {k: np.asarray(v, "float32") for k, v in c.items()}

def table(R_, stride=2, zone=None):
    """Long table of grid cells: x, y, z_ft, plus every cube as a column (9+ variables for the 5D-9D views)."""
    G = R_["G"]; C = cubes(R_); xs, ys, zs = G["x"][::stride], G["y"][::stride], G["z_ft"][::stride]; X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    d = pd.DataFrame({"x_m": X.ravel(), "y_m": Y.ravel(), "z_ft": Z.ravel()})
    for k, v in C.items(): d[k] = v[::stride, ::stride, ::stride].ravel()
    if zone: d = d[(d.z_ft >= zone[0]) & (d.z_ft <= zone[1])]
    return d.reset_index(drop=True)

def dimension_ledger(mapping):
    """DataFrame of the channels used. mapping: dict channel -> variable."""
    ch = ["x", "y", "z", "colour", "size", "symbol", "animation frame", "facet column", "facet row"]; rows = [dict(dimension=i + 1, channel=c, variable=mapping.get(c, "-")) for i, c in enumerate(ch)]; return pd.DataFrame(rows)

# ------------------------------------------------------------------ 2D
def map_view(R_, name, k, title=None, contour=True, cscale="Viridis"):
    G = R_["G"]; C = cubes(R_)[name]; z = C[:, :, k].T; f = go.Figure(go.Heatmap(x=G["x"], y=G["y"], z=z, colorscale=cscale, colorbar=dict(title=name)))
    if contour: f.add_trace(go.Contour(x=G["x"], y=G["y"], z=z, showscale=False, contours=dict(coloring="none"), line=dict(color="rgba(0,0,0,.45)", width=1), hoverinfo="skip"))
    L = R_["L"].groupby("well")[["x", "y"]].mean().reset_index(); f.add_trace(go.Scatter(x=L.x, y=L.y, mode="markers+text", text=L.well, textposition="top center", marker=dict(size=9, color="white", line=dict(color="black", width=2)), name="wells"))
    f.update_layout(title=title or f"{name} at {G['z_ft'][k]:.0f} ft", xaxis_title="X (m)", yaxis_title="Y (m)", height=560); f.update_yaxes(scaleanchor="x"); return f
def section_view(R_, name, axis, i, cscale="Viridis"):
    G = R_["G"]; C = cubes(R_)[name]
    if axis == "x": z = C[i, :, :].T; h = G["y"]; hl = "Y (m)"; t = f"{name}, X = {G['x'][i]:.0f} m"
    else: z = C[:, i, :].T; h = G["x"]; hl = "X (m)"; t = f"{name}, Y = {G['y'][i]:.0f} m"
    f = go.Figure(go.Heatmap(x=h, y=G["z_ft"], z=z, colorscale=cscale, colorbar=dict(title=name))); f.update_yaxes(autorange="reversed", title="TVD (ft)"); f.update_xaxes(title=hl); f.update_layout(title=t, height=520); return f

# ------------------------------------------------------------------ 3D (Plotly)
def iso3d(R_, name, levels=(0.25, 0.5, 0.75), stride=1, opacity=.45, cscale="Viridis"):
    G = R_["G"]; C = cubes(R_)[name][::stride, ::stride, ::stride]; xs, ys, zs = G["x"][::stride], G["y"][::stride], G["z_ft"][::stride]; X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij"); v = C.ravel(); lo, hi = np.nanpercentile(v, [5, 95])
    f = go.Figure(go.Isosurface(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), value=np.nan_to_num(v), isomin=lo + levels[0] * (hi - lo), isomax=lo + levels[-1] * (hi - lo), surface_count=len(levels), opacity=opacity, colorscale=cscale, caps=dict(x_show=False, y_show=False, z_show=False), colorbar=dict(title=name)))
    f.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="TVD (ft)", zaxis_autorange="reversed", aspectmode="manual", aspectratio=dict(x=1, y=1, z=.5)), height=650); return f
def slices3d(R_, name, kx, ky, kz, cscale="Viridis"):
    G = R_["G"]; C = cubes(R_)[name]; nx, ny, nz = C.shape; lo, hi = np.nanpercentile(C, [2, 98]); f = go.Figure()
    X, Y = np.meshgrid(G["x"], G["y"], indexing="ij"); f.add_trace(go.Surface(x=X, y=Y, z=np.full_like(X, G["z_ft"][kz]), surfacecolor=C[:, :, kz], colorscale=cscale, cmin=lo, cmax=hi, showscale=True, colorbar=dict(title=name)))
    Y2, Z2 = np.meshgrid(G["y"], G["z_ft"], indexing="ij"); f.add_trace(go.Surface(x=np.full_like(Y2, G["x"][kx]), y=Y2, z=Z2, surfacecolor=C[kx, :, :], colorscale=cscale, cmin=lo, cmax=hi, showscale=False))
    X3, Z3 = np.meshgrid(G["x"], G["z_ft"], indexing="ij"); f.add_trace(go.Surface(x=X3, y=np.full_like(X3, G["y"][ky]), z=Z3, surfacecolor=C[:, ky, :], colorscale=cscale, cmin=lo, cmax=hi, showscale=False))
    f.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="TVD (ft)", zaxis_autorange="reversed", aspectmode="manual", aspectratio=dict(x=1, y=1, z=.5)), height=650); return f

# ------------------------------------------------------------------ 4D (animation)
def anim4d(R_, name, over="depth", step=1, cscale="Viridis"):
    """Animated map. over='depth' (z slices), 'time' (seismic TWT slices of the amplitude volume) or 'realisation' (conditional simulations of PHI/VSH/SW)."""
    G = R_["G"]
    if over == "realisation":
        p = name if name in R_["props"] else "PHI"; S = R_["props"][p].get("sims")
        if S is None or len(S) < 2: raise ValueError("Needs conditional simulations: rebuild the model with nsim >= 2.")
        zk = slice(None); frames = [(f"real {i + 1}", S[i].mean(2).T) for i in range(len(S))]; title = f"{p}: depth-averaged map per realisation"
    elif over == "time":
        V = R_["seis_t"]; t = R_["t_ms"]; frames = [(f"{t[i]:.0f} ms", V[:, :, i].T) for i in range(0, V.shape[2], max(1, step * 6))]; title = "Seismic amplitude time slices"; name = "Seismic amplitude"
    else:
        C = cubes(R_)[name]; frames = [(f"{G['z_ft'][k]:.0f} ft", C[:, :, k].T) for k in range(0, C.shape[2], step)]; title = f"{name}: depth slices"
    lo = float(np.nanpercentile(np.concatenate([a.ravel() for _, a in frames]), 2)); hi = float(np.nanpercentile(np.concatenate([a.ravel() for _, a in frames]), 98))
    f = go.Figure(data=[go.Heatmap(x=G["x"], y=G["y"], z=frames[0][1], colorscale=cscale, zmin=lo, zmax=hi)], frames=[go.Frame(data=[go.Heatmap(x=G["x"], y=G["y"], z=a, colorscale=cscale, zmin=lo, zmax=hi)], name=n) for n, a in frames])
    f.update_layout(title=title, height=600, updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=-0.08, buttons=[dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True)]), dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
                    sliders=[dict(steps=[dict(method="animate", label=n, args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for n, _ in frames], x=0.12, len=0.85)]); f.update_yaxes(scaleanchor="x"); return f

# ------------------------------------------------------------------ 5D-9D
def multi_embed(df, cols, color, method="PCA", n=4000, seed=0):
    from sklearn.preprocessing import StandardScaler; from sklearn.decomposition import PCA
    d = df[list(dict.fromkeys(cols + [color]))].dropna(); d = d.sample(min(n, len(d)), random_state=seed); X = StandardScaler().fit_transform(d[cols].values)
    if method == "t-SNE":
        from sklearn.manifold import TSNE; Z = TSNE(2, init="pca", perplexity=min(30, max(5, len(d) // 20)), random_state=seed).fit_transform(X); ev = None
    else: p = PCA(2, random_state=seed).fit(X); Z = p.transform(X); ev = p.explained_variance_ratio_
    f = px.scatter(x=Z[:, 0], y=Z[:, 1], color=d[color].values, labels=dict(x=f"{method} 1" + (f" ({100 * ev[0]:.0f} %)" if ev is not None else ""), y=f"{method} 2" + (f" ({100 * ev[1]:.0f} %)" if ev is not None else ""), color=color), opacity=.6).update_layout(height=560); f.update_traces(marker=dict(size=5)); return f, ev
def radar_wells(R_, cols=("PHI", "VSH", "SW", "AI")):
    L = R_["L"]; g = L.groupby("well")[list(cols)].mean(); z = (g - g.min()) / (g.max() - g.min() + 1e-12); f = go.Figure()
    for w, r in z.iterrows(): f.add_trace(go.Scatterpolar(r=list(r.values) + [r.values[0]], theta=list(cols) + [cols[0]], name=w, line=dict(width=1.5), fill="toself", opacity=.35))
    f.update_layout(height=520, polar=dict(radialaxis=dict(range=[0, 1]))); return f
def corr_heat(df, cols):
    c = df[cols].corr(); f = px.imshow(c, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"); f.update_layout(height=520); return f

# ------------------------------------------------------------------ PyVista / VTK
def pv_grid(R_, names=None, zex=1.0):
    """RectilinearGrid in metres with real x,y and depth as negative z; cell data = cubes (point data interpolated for iso-surfaces)."""
    import pyvista as pv
    G = R_["G"]; C = cubes(R_); xs, ys, zs = G["x"], G["y"], -G["z_ft"] * FT * zex
    def edges(a): d = np.diff(a); e = np.r_[a[0] - d[0] / 2, a[:-1] + d / 2, a[-1] + d[-1] / 2]; return e
    ez = edges(zs); ez = np.sort(ez); g = pv.RectilinearGrid(edges(xs), edges(ys), ez)
    for k in (names or C): g.cell_data[k] = np.asarray(C[k][:, :, ::-1], float).flatten(order="F")  # z axis stored increasing (depth reversed)
    return g, G
def well_polys(R_, zex=1.0):
    import pyvista as pv; out = {}
    for w, d in R_["L"].groupby("well"):
        d = d.sort_values("z_ft"); pts = np.c_[d.x.values, d.y.values, -d.z_ft.values * FT * zex]; ln = pv.lines_from_points(pts)
        for c in ("PHI", "VSH", "SW", "AI"):
            if c in d: ln[c] = d[c].values
        out[w] = ln
    return out
def pv_png(R_, mode, scalar, zex=3.0, cmap="viridis", size=(1500, 1000), threshold=None, n_iso=4, show_wells=True, clim=None, azimuth=35, elevation=25):
    """Off-screen PyVista render to PNG bytes. White background, black text, 14 pt-class fonts. modes: slices | threshold | isosurface | volume | outline"""
    import pyvista as pv; g, G = pv_grid(R_, [scalar], zex); pl = pv.Plotter(off_screen=True, window_size=size); pl.set_background("white")
    vals = g.cell_data[scalar]; lo, hi = clim or tuple(np.nanpercentile(vals, [2, 98])); sb = dict(title=scalar, color="black", title_font_size=22, label_font_size=20, n_labels=5, vertical=True, position_x=.9, position_y=.2, height=.6, width=.05)
    if mode == "slices": pl.add_mesh(g.slice_orthogonal(), scalars=scalar, cmap=cmap, clim=(lo, hi), scalar_bar_args=sb)
    elif mode == "threshold":
        t = threshold if threshold is not None else (lo + hi) / 2; m = g.threshold(value=t, scalars=scalar)
        if m.n_cells == 0: raise ValueError("Threshold removes every cell; lower it.")
        pl.add_mesh(g.outline(), color="black", line_width=1.5); pl.add_mesh(m, scalars=scalar, cmap=cmap, clim=(lo, hi), scalar_bar_args=sb)
    elif mode == "isosurface":
        gp = g.cell_data_to_point_data(); levels = np.linspace(lo + .15 * (hi - lo), hi - .15 * (hi - lo), n_iso); c = gp.contour(levels.tolist(), scalars=scalar)
        if c.n_points == 0: raise ValueError("No iso-surface at these levels.")
        pl.add_mesh(gp.outline(), color="black", line_width=1.5); pl.add_mesh(c, scalars=scalar, cmap=cmap, clim=(lo, hi), opacity=.6, scalar_bar_args=sb)
    elif mode == "volume": pl.add_volume(g.cell_data_to_point_data(), scalars=scalar, cmap=cmap, clim=(lo, hi), opacity="sigmoid", scalar_bar_args=sb)
    else: pl.add_mesh(g.outline(), color="black", line_width=2); pl.add_mesh(g.slice_orthogonal(), scalars=scalar, cmap=cmap, opacity=.15, show_scalar_bar=False)
    if show_wells:
        for w, ln in well_polys(R_, zex).items(): pl.add_mesh(ln.tube(radius=max(G["dx"], G["dy"]) * .05), color="black"); pl.add_point_labels([ln.points[0]], [w], font_size=18, text_color="black", shape=None, always_visible=True)
    pl.show_bounds(grid=False, color="black", font_size=14, xtitle="X (m)", ytitle="Y (m)", ztitle=f"Depth (m, x{zex:g})", n_xlabels=3, n_ylabels=3, n_zlabels=4, fmt="%.0f", location="outer", ticks="outside"); pl.camera_position = "iso"; pl.camera.azimuth = azimuth; pl.camera.elevation = elevation
    buf = io.BytesIO(); img = pl.screenshot(None, return_img=True); pl.close()
    from PIL import Image; Image.fromarray(img).save(buf, "PNG"); return buf.getvalue()
def export_vtk(R_, out_dir, zex=1.0):
    """Writes soku_model.vtr (rectilinear, all cubes), soku_model.vti (resampled uniform), wells/*.vtp + wells.vtm, soku_model.vtk (legacy). Returns file list."""
    import pyvista as pv; _img = getattr(pv, 'ImageData', None) or pv.UniformGrid; os.makedirs(out_dir, exist_ok=True); g, G = pv_grid(R_, None, zex); files = []
    p = os.path.join(out_dir, "soku_model.vtr"); g.save(p); files.append(p)
    p = os.path.join(out_dir, "soku_model.vtk"); g.save(p); files.append(p)
    up = _img(dimensions=g.dimensions, spacing=(G["dx"], G["dy"], G["dz_ft"] * FT), origin=(g.bounds[0], g.bounds[2], g.bounds[4]))
    for k in g.cell_data.keys(): up.cell_data[k] = g.cell_data[k]
    p = os.path.join(out_dir, "soku_model.vti"); up.save(p); files.append(p)
    mb = pv.MultiBlock(); os.makedirs(os.path.join(out_dir, "wells"), exist_ok=True)
    for w, ln in well_polys(R_, zex).items(): q = os.path.join(out_dir, "wells", f"{w}.vtp"); ln.save(q); files.append(q); mb[w] = ln
    q = os.path.join(out_dir, "wells.vtm"); mb.save(q); files.append(q); return files
