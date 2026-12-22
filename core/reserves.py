"""Monte Carlo volumetrics (STOIIP/GIIP) with property uncertainty from well data and ML intervals."""
import numpy as np
BBL_PER_M3 = 6.28981

def stoiip_mmbbl(area_km2, h_m, ntg, phi, sw, bo): return area_km2 * 1e6 * h_m * ntg * phi * (1 - sw) / bo * BBL_PER_M3 / 1e6
def giip_bcf(area_km2, h_m, ntg, phi, sw, bg_rm3_sm3): return area_km2 * 1e6 * h_m * ntg * phi * (1 - sw) / bg_rm3_sm3 * 35.3147 / 1e9

def mc_reserve(phi_mu, phi_sd, sw_mu, sw_sd, ntg_mu, ntg_sd, area, area_sd, h, h_sd, bo, bo_sd, n=20000, seed=0, rho_phi_sw=-0.5, gas=False):
    """Truncated-normal inputs, with correlated (phi, Sw) via Gaussian copula. Returns samples."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho_phi_sw], [rho_phi_sw, 1]], n)
    phi = np.clip(phi_mu + phi_sd * z[:, 0], 0.01, 0.45); sw = np.clip(sw_mu + sw_sd * z[:, 1], 0.05, 0.95)
    ntg = np.clip(rng.normal(ntg_mu, ntg_sd, n), 0.05, 1); A = np.clip(rng.normal(area, area_sd, n), 0.01, None)
    H = np.clip(rng.normal(h, h_sd, n), 0.1, None); B = np.clip(rng.normal(bo, bo_sd, n), 0.5, None)
    return (giip_bcf if gas else stoiip_mmbbl)(A, H, ntg, phi, sw, B)

def p_values(s): return dict(P90=np.percentile(s, 10), P50=np.percentile(s, 50), P10=np.percentile(s, 90), mean=s.mean())
def uri(s):  # spread-based uncertainty ratio (P10-P90)/P50
    p = p_values(s); return (p["P10"] - p["P90"]) / p["P50"]
