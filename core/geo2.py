"""Geostatistics add-ons: scikit-gstat variograms, PyKrige ordinary kriging, GSTools Matérn fit, geostatsmodels semivariance."""
import numpy as np
def skgstat_variogram(coords, values, model="exponential", n_lags=20, maxlag=None):
    import skgstat as skg; V = skg.Variogram(coords, values, model=model, n_lags=n_lags, maxlag=maxlag, normalize=False)
    return {"bins": V.bins, "exp": V.experimental, "params": V.parameters, "rmse": float(V.rmse), "r": float(V.r), "model": model, "V": V}
def pykrige_ok(x, y, v, gx, gy, variogram_model="spherical", **kw):
    from pykrige.ok import OrdinaryKriging; ok = OrdinaryKriging(x, y, v, variogram_model=variogram_model, verbose=False, enable_plotting=False, **kw)
    z, ss = ok.execute("grid", gx, gy); return np.asarray(z), np.asarray(ss), ok
def pykrige_ok_1d(depth, v, grid, variogram_model="exponential"):
    from pykrige.ok import OrdinaryKriging; ok = OrdinaryKriging(depth, np.zeros_like(depth), v, variogram_model=variogram_model, verbose=False, enable_plotting=False)
    z, ss = ok.execute("grid", grid, np.zeros(1)); return np.asarray(z)[0], np.asarray(ss)[0], ok
def gstools_fit(depth, v, bins=25, model="Exponential"):
    import gstools as gs; bc, gam = gs.vario_estimate(depth, v, bin_edges=np.linspace(0, (depth.max() - depth.min()) / 3, bins))
    m = getattr(gs, model)(dim=1); m.fit_variogram(bc, gam, nugget=True); return bc, gam, m
def semivariance_geostatsmodels(coords, values, lags, tol):
    """Empirical semivariogram with geostatsmodels (coords: n x 1 or n x 2)."""
    from geostatsmodels import variograms; from scipy.spatial.distance import pdist, squareform
    c = np.asarray(coords, float); c = np.c_[c, np.zeros(len(c))] if c.ndim == 1 or c.shape[1] == 1 else c
    D = np.c_[c, np.asarray(values, float)]; dist = squareform(pdist(c)); iu = np.triu_indices(len(c), 1); out = []
    for h in lags:
        m = np.abs(dist[iu] - h) <= tol; idx = np.c_[iu[0][m], iu[1][m]]; out.append(variograms.semivariance(D, idx) if len(idx) else np.nan)
    return np.array(out)
