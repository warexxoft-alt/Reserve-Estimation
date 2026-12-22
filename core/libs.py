"""Thin, fault-tolerant wrappers around the optional geoscience libraries. Each returns data or raises a readable error."""
import importlib, importlib.metadata as im, numpy as np, pandas as pd, os, tempfile
REQUESTED = {"seismic_zfp": "seismic-zfp", "obspy": "obspy", "surfquake": "surfquake", "xtgeo": "xtgeo", "opm": "opm", "resdata": "resdata",
             "rockphypy": "rockphypy", "open_petro_elastic": "open-petro-elastic", "rock_physics_open": "rock-physics-open", "fmu.pem": "fmu-pem",
             "santex": "santex", "pide": "pide", "petropt": "petropt", "petrocalc": "petrocalc", "petropy": "petropy", "neqsim": "neqsim", "pygmi": "pygmi",
             "segyio": "segyio", "open3d": "open3d", "pyntcloud": "pyntcloud", "PointCloudSeismicInterpretation": "PointCloudSeismicInterpretation",
             "torch": "torch", "lasio": "lasio", "gstools": "gstools", "pyvista": "pyvista", "sklearn": "scikit-learn", "scipy": "scipy",
             "statsmodels": "statsmodels", "plotly": "plotly", "optuna": "optuna", "shap": "shap",
             "mapie": "mapie", "pykrige": "pykrige", "skgstat": "scikit-gstat", "gpytorch": "gpytorch", "pyro": "pyro-ppl", "pymc": "pymc", "GPy": "GPy",
             "geostatsmodels": "geostatsmodels", "cvxpy": "cvxpy", "altair": "altair", "seaborn": "seaborn", "numba": "numba", "vtk": "vtk", "mayavi": "mayavi", "napari": "napari", "jupyter": "jupyter"}
def lib_status():
    """Report installed packages WITHOUT importing them (some, e.g. pygmi, pull in GUI toolkits and are slow)."""
    import importlib.util as iu
    rows = []
    for mod, dist in REQUESTED.items():
        try: spec = iu.find_spec(mod.split(".")[0])
        except Exception: spec = None
        try: v = im.version(dist)
        except Exception: v = "-"
        rows.append((mod, dist, "installed" if spec is not None else "missing", v))
    return pd.DataFrame(rows, columns=["module", "pip name", "status", "version"])

def rockphysics_templates(phi=None, K0=36.6, G0=45.0, rho0=2.65, Kw=2.25, Kh=0.08, Sw=0.8, phic=0.4, Cn=8, P_MPa=20.0, phi_b=0.36, f=0.5):
    """Soft-sand, stiff-sand and constant-cement dry frames (rockphypy) + Gassmann fluid substitution with Brie mixing of brine and gas (GPa, g/cc).
    Effective stress is passed to rockphypy in GPa (P_MPa/1000)."""
    from rockphypy import GM, Fluid
    phi = np.linspace(0.05, 0.36, 32) if phi is None else np.asarray(phi); sig = P_MPa / 1000.0
    Kf = Fluid.Brie(Kw, Kh, Sw, 3.0); rho_f = Sw * 1.05 + (1 - Sw) * 0.25; rows = []
    def frame(name, p):
        if name == "soft sand": return GM.softsand(K0, G0, p, phic, Cn, sig, f)
        if name == "stiff sand": return GM.stiffsand(K0, G0, p, phic, Cn, sig, f)
        return GM.constantcement(phi_b, K0, G0, K0, G0, p, phic, Cn, 2)
    for name in ("soft sand", "stiff sand", "constant cement"):
        for p in phi:
            Kd, Gd = frame(name, p); r = Fluid.Gassmann(Kd, Gd, K0, Kf, p); Ks, Gs = (r if isinstance(r, (tuple, list)) else (r, Gd))
            rho = (1 - p) * rho0 + p * rho_f; vp = np.sqrt((Ks + 4 / 3 * Gs) / rho) * 1000; vs = np.sqrt(Gs / rho) * 1000
            rows.append(dict(model=name, phi=p, Vp=vp, Vs=vs, rho=rho, AI=rho * vp, VpVs=vp / vs))
    return pd.DataFrame(rows)

def variogram_1d(depth, v, max_lag=None, bins=25):
    """Empirical variogram of a log along depth (gstools) and a fitted exponential model."""
    import gstools as gs
    ok = np.isfinite(v); h, g = gs.vario_estimate((np.asarray(depth)[ok],), np.asarray(v)[ok], max_dist=max_lag, bin_edges=np.linspace(0, max_lag or np.ptp(depth) / 3, bins))
    m = gs.Exponential(dim=1); m.fit_variogram(h, g, nugget=True); return h, g, m

def krige_1d(depth, v, grid):
    import gstools as gs
    ok = np.isfinite(v); h, g, m = variogram_1d(depth, v)
    k = gs.krige.Ordinary(m, cond_pos=(np.asarray(depth)[ok][::4],), cond_val=np.asarray(v)[ok][::4]); f, var = k((grid,), return_var=True); return f, var, m

def grv_from_surface(top_depth, contact, dx=100.0, dy=100.0):
    """Gross rock volume (m^3) between a top structure surface (xtgeo RegularSurface) and a flat contact."""
    import xtgeo
    nc, nr = top_depth.shape; s = xtgeo.RegularSurface(ncol=nc, nrow=nr, xinc=dx, yinc=dy, values=np.ma.masked_invalid(top_depth))
    thick = np.clip(contact - np.ma.filled(s.values, np.nan), 0, None); return float(np.nansum(thick) * dx * dy), s

def gas_pvt(T_c=100.0, P_bara=300.0, comp=(("methane", .85), ("ethane", .10), ("propane", .05))):
    """Gas density and Z-factor from neqsim (SRK) -> Bg (rm3/sm3)."""
    from neqsim.thermo import fluid, TPflash
    def run(T, P):
        f = fluid("srk")
        for n, x in comp: f.addComponent(n, x)
        f.setMixingRule("classic"); f.setPressure(P, "bara"); f.setTemperature(T, "C"); TPflash(f); f.initProperties(); return f.getZ()
    z = run(T_c, P_bara); bg = (z * (T_c + 273.15) / P_bara) / (1.0 * 288.15 / 1.01325) ; return dict(Z=z, Bg=bg)

def pointcloud_stats(xyz, scalar):
    """Build an open3d point cloud + a pyntcloud object; return counts and a voxel-downsampled cloud."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(np.asarray(xyz, float))
    col = (scalar - scalar.min()) / (np.ptp(scalar) + 1e-12); pc.colors = o3d.utility.Vector3dVector(np.c_[col, 0.3 * np.ones_like(col), 1 - col])
    vox = pc.voxel_down_sample(voxel_size=max(np.ptp(xyz, axis=0).max() / 60, 1e-6))
    info = dict(n_points=len(pc.points), n_voxel=len(vox.points))
    try:
        from pyntcloud import PyntCloud
        pn = PyntCloud(pd.DataFrame(np.c_[xyz, scalar], columns=["x", "y", "z", "amp"])); info["pyntcloud_points"] = len(pn.points)
    except Exception as e: info["pyntcloud"] = str(e)
    return info, np.asarray(vox.points)

def pyvista_png(vol, path=None):
    """Render a volume's mid-slices off-screen with pyvista; returns PNG path or raises."""
    import pyvista as pv; pv.OFF_SCREEN = True
    g = __import__('core.vtkio',fromlist=['x'])._image_data(dimensions=np.array(vol.shape) + 1); g.cell_data["amp"] = vol.flatten(order="F")
    pl = pv.Plotter(off_screen=True, window_size=(700, 500)); pl.add_mesh(g.slice_orthogonal(), scalars="amp", cmap="gray"); path = path or tempfile.mktemp(suffix=".png"); pl.screenshot(path); pl.close(); return path
