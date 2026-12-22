"""VTK/PyVista exports: well paths and logs (.vtp), point clouds (.vtp), structured volumes (.vti), and an off-screen PNG. napari/mayavi open these files."""
import numpy as np, pyvista as pv
def well_path_polydata(x, y, z, scalars=None):
    pts = np.c_[x, y, z]; line = pv.lines_from_points(pts); 
    for k, v in (scalars or {}).items(): line[k] = np.asarray(v, float)
    return line
def wells_to_vtp(paths, out_dir):
    """paths: {name: (x,y,z,scalars_dict)} -> one .vtp per well plus a combined .vtm; returns list of files."""
    import os; os.makedirs(out_dir, exist_ok=True); files = []; mb = pv.MultiBlock()
    for nm, (x, y, z, s) in paths.items():
        pd_ = well_path_polydata(x, y, z, s); f = os.path.join(out_dir, f"{nm}.vtp"); pd_.save(f); files.append(f); mb[nm] = pd_
    f = os.path.join(out_dir, "wells.vtm"); mb.save(f); files.append(f); return files
def volume_to_vti(vol, spacing=(1, 1, 1), path="volume.vti", name="amplitude"):
    g = _image_data(dimensions=np.array(vol.shape) + 1, spacing=spacing); g.cell_data[name] = np.asarray(vol, float).flatten(order="F"); g.save(path); return path
def _image_data(**kw):
    """pv.ImageData (pyvista >= 0.40) or pv.UniformGrid (older)."""
    return (getattr(pv, "ImageData", None) or pv.UniformGrid)(**kw)
def render_png(meshes, path, scalar=None, zscale=1.0, size=(1400, 1000), cmap="viridis", tube_frac=0.004):
    """Off-screen render. `meshes` may be a list of datasets OR of (dataset, add_mesh-kwargs) pairs. Line meshes (well paths) are drawn as tubes
    coloured by `scalar` when that array exists. White background, black annotations."""
    pl = pv.Plotter(off_screen=True, window_size=size); pl.set_background("white")
    items = []
    for it in meshes:
        m, kw = it if (isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], dict)) else (it, {})
        items.append((m, dict(kw)))
    allb = np.array([m.bounds for m, _ in items if getattr(m, "n_points", 0)]); span = float(max(allb[:, 1::2].max() - allb[:, 0::2].min(), allb[:, 3::2].max() - allb[:, 2::2].min(), allb[:, 5::2].max() - allb[:, 4::2].min())) if len(allb) else 1.0
    arrays = [m[scalar] for m, _ in items if scalar and scalar in m.array_names]; clim = (float(np.nanmin(np.concatenate(arrays))), float(np.nanmax(np.concatenate(arrays)))) if arrays else None; bar = True
    for m, kw in items:
        if m.n_points == 0: continue
        if m.n_cells and m.n_lines == m.n_cells and m.n_lines > 0 and not kw.get("render_lines_as_tubes"): m = m.tube(radius=span * tube_frac)
        if scalar and scalar in m.array_names and "scalars" not in kw: kw.update(scalars=scalar, cmap=cmap, clim=clim, scalar_bar_args=dict(title=scalar, color="black", title_font_size=20, label_font_size=18) if bar else None, show_scalar_bar=bar); bar = False
        kw = {k: v for k, v in kw.items() if v is not None}; pl.add_mesh(m, **kw)
    pl.set_scale(zscale=zscale); pl.show_bounds(grid=False, color="black", font_size=14); pl.camera_position = "iso"; pl.screenshot(path); pl.close(); return path
