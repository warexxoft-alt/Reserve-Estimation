"""Petrophysics and rock-physics helpers. Slowness in us/ft, density g/cc, velocity m/s."""
import numpy as np, pandas as pd
FT2M = 0.3048
def slow2vel(dt_us_ft): return 304800.0 / np.asarray(dt_us_ft, float)          # m/s
def vsh_linear(gr, gr_min, gr_max): return np.clip((gr - gr_min) / (gr_max - gr_min), 0, 1)
def vsh_larionov_tertiary(gr, gr_min, gr_max):
    i = vsh_linear(gr, gr_min, gr_max); return np.clip(0.083 * (2 ** (3.7 * i) - 1), 0, 1)
def phi_density(rhob, rho_ma=2.65, rho_f=1.0): return np.clip((rho_ma - rhob) / (rho_ma - rho_f), 0, 0.5)
def phi_nd(rhob, tnph, rho_ma=2.65, rho_f=1.0):
    return np.clip(np.sqrt((phi_density(rhob, rho_ma, rho_f) ** 2 + np.asarray(tnph) ** 2) / 2), 0, 0.5)
def phi_wyllie(dt, dt_ma=55.5, dt_f=189.0): return np.clip((np.asarray(dt) - dt_ma) / (dt_f - dt_ma), 0, 0.6)
def phi_raymer(dt, v_ma=5486.0, v_f=1500.0):
    """Raymer-Hunt-Gardner (1980) transform, Vp = (1-phi)^2 Vma + phi Vf (inverted on a grid)."""
    phi = np.linspace(0, 0.6, 2001); vp = (1 - phi) ** 2 * v_ma + phi * v_f
    return np.interp(slow2vel(dt), vp[::-1], phi[::-1])
def archie_sw(rt, phi, rw=0.05, a=1.0, m=2.0, n=2.0):
    phi = np.clip(np.asarray(phi, float), 1e-3, None); rt = np.clip(np.asarray(rt, float), 1e-3, None)
    return np.clip((a * rw / (rt * phi ** m)) ** (1.0 / n), 0, 1)
def gardner_rho(vp_ms, a=0.31, b=0.25): return a * np.asarray(vp_ms) ** b          # g/cc, Vp in m/s (Gardner 1974, a=0.31)
def castagna_vs(vp_ms): return 0.8621 * np.asarray(vp_ms) - 1172.4                  # m/s, mudrock line (Castagna 1985)
def impedance(rho, vp_ms): return np.asarray(rho) * np.asarray(vp_ms)
def poisson(vp, vs): vp, vs = np.asarray(vp, float), np.asarray(vs, float); return (vp**2 - 2*vs**2) / (2*(vp**2 - vs**2))
def moduli(rho, vp, vs):
    mu = rho * 1000 * vs ** 2 / 1e9; K = rho * 1000 * (vp ** 2 - 4 / 3 * vs ** 2) / 1e9; return K, mu          # GPa

def enrich(df: pd.DataFrame, rw=0.05, gr_min=None, gr_max=None, rho_ma=2.65) -> pd.DataFrame:
    """Add derived curves: VP, VS, VPVS, RHOB_G (Gardner), VSH, PHID, PHIND, SW, AI, PR."""
    d = df.copy()
    if "DTC_JN" in d: d["VP"] = slow2vel(d.DTC_JN)
    if "DTS_JN" in d: d["VS"] = slow2vel(d.DTS_JN)
    if {"VP", "VS"} <= set(d): d["VPVS"] = d.VP / d.VS; d["PR"] = poisson(d.VP, d.VS)
    if "VP" in d: d["RHOB_GARDNER"] = gardner_rho(d.VP)
    if "GR_JN" in d:
        lo = gr_min if gr_min is not None else np.nanpercentile(d.GR_JN, 5); hi = gr_max if gr_max is not None else np.nanpercentile(d.GR_JN, 95)
        d["VSH"] = vsh_larionov_tertiary(d.GR_JN, lo, hi)
    if "RHOB" in d: d["PHID"] = phi_density(d.RHOB, rho_ma)
    if {"RHOB", "TNPH"} <= set(d): d["PHIND"] = phi_nd(d.RHOB, d.TNPH, rho_ma)
    if "DTC_JN" in d: d["PHIS"] = phi_wyllie(d.DTC_JN)
    rt = next((c for c in ("P34H", "P28H", "A34H") if c in d), None)
    if rt:
        d["RT"] = d[rt].where(d[rt] < 1000)
        phi = d["PHIND"] if "PHIND" in d else d.get("PHID", d.get("PHIS"))
        if phi is not None: d["SW"] = archie_sw(d.RT, phi, rw)
    if {"RHOB", "VP"} <= set(d): d["AI"] = impedance(d.RHOB, d.VP)
    return d
