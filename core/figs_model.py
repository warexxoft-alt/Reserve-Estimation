"""Publication figures built from the 3-D reservoir MODEL cubes of core.pipeline.run (R): porosity uncertainty on 2-D / 3-D sections, base map,
Niger Delta location map, structural map, interpreted inline, well-to-seismic tie with a direct-hydrocarbon-indicator (DHI) test, inversion result,
vertical-average impedance comparison, reservoir bodies and uncompressed vs seismic-zfp amplitudes.
IMPORTANT: unless a real SEG-Y was registered, the seismic is SYNTHETIC (convolution of the kriged AI), so the DHI test and the well tie are CLOSED-LOOP
checks of the workflow, not evidence of a field hydrocarbon indicator. Cube axes: (x, y, z_ft) in depth, (x, y, t_ms) in time."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from . import style, reservoir as RS, config as C
def _fig(*a, **k): style.apply_mpl(); return plt.subplots(*a, **k)
def _ij(R, L=None):
    G = R["G"]; L = R["L"] if L is None else L; gi = lambda v, ax: np.abs(ax[None, :] - np.asarray(v)[:, None]).argmin(1); return gi(L.x.values, G["x"]), gi(L.y.values, G["y"])
def well_cols(R):
    G = R["G"]; out = {}
    for w, g in R["L"].groupby("well"): out[w] = (int(np.abs(G["x"] - g.x.mean()).argmin()), int(np.abs(G["y"] - g.y.mean()).argmin()), float(g.x.mean()), float(g.y.mean()))
    return out
def to_time(R, cube):
    G, t = R["G"], R["t_ms"]; tz = R["tdr"](G["z_ft"]); out = np.empty(cube.shape[:2] + (len(t),), np.float32)
    for i in range(cube.shape[0]):
        for j in range(cube.shape[1]): out[i, j] = np.interp(t, tz, cube[i, j])
    return out
FIGCUT = dict(vsh=0.25, phi=0.15, sw=0.35)   # stricter than the pipeline default (0.40/0.10/0.60), which flags most of the column as pay with these logs
def pay_cube(R, cut=None):
    P = R["props"]; return RS.pay_flags(P["PHI"]["mean"], P["VSH"]["mean"], P["SW"]["mean"], dict(FIGCUT, **(cut or {})))
def dist_to_wells(R):
    G = R["G"]; X, Y = np.meshgrid(G["x"], G["y"], indexing="ij"); wc = well_cols(R); return np.min([np.hypot(X - v[2], Y - v[3]) for v in wc.values()], 0)
EXT = lambda G: [G["x"][0] / 1000, G["x"][-1] / 1000, G["y"][0] / 1000, G["y"][-1] / 1000]

# ------------------------------------------------------------------ porosity uncertainty on 2-D and 3-D sections
def uncertainty_fig(R, iy=None, z_ft=None):
    G, P = R["G"], R["props"]["PHI"]; m = P["mean"]; ks = P["krig_sd"]; S = P["sims"].astype(float); ssd = S.std(0); w = np.percentile(S, 90, 0) - np.percentile(S, 10, 0); wc = well_cols(R)
    iy = iy if iy is not None else wc[max(wc, key=lambda k: (R["L"].well == k).sum())][1]; kz = int(np.abs(G["z_ft"] - (z_ft if z_ft else np.median(G["z_ft"]))).argmin()); d = dist_to_wells(R)
    fig = plt.figure(figsize=(24, 15)); style.apply_mpl(); ax = [fig.add_subplot(2, 3, i + 1) for i in (0, 1, 2)]; x = G["x"] / 1000; zf = G["z_ft"]
    for a, (c, t, cm, lab) in zip(ax, [(m, "(a) Mean PHI", "viridis", "PHI (v/v)"), (ks, "(b) Kriging s.d.", "magma", "s.d. (v/v)"), (w, "(c) P10–P90 width, simulations", "magma", "width (v/v)")]):
        im = a.imshow(c[:, iy, :].T, aspect="auto", cmap=cm, extent=[x[0], x[-1], zf[-1], zf[0]]); fig.colorbar(im, ax=a, label=lab, fraction=.046); a.set_title(t); a.set_xlabel("Easting (km, local)"); a.set_ylabel("Depth TVD (ft)")
        for k, v in wc.items():
            if abs(v[1] - iy) <= 1: a.axvline(v[2] / 1000, color="w", lw=1.5, ls="--"); a.text(v[2] / 1000, zf[0], k, color="w", va="top", ha="right", rotation=90, fontsize=12)
    a = fig.add_subplot(2, 3, 4); im = a.imshow(ks[:, :, kz].T, origin="lower", cmap="magma", extent=EXT(G)); fig.colorbar(im, ax=a, label="Kriging s.d. (v/v)", fraction=.046)
    for k, v in wc.items(): a.plot(v[2] / 1000, v[3] / 1000, "w^", ms=11, mec="k", mew=1.5); a.text(v[2] / 1000, v[3] / 1000, " " + k, color="w", fontsize=12)
    a.set_title(f"(d) Map of s.d. at {zf[kz]:.0f} ft"); a.set_xlabel("Easting (km)"); a.set_ylabel("Northing (km)")
    a3 = fig.add_subplot(2, 3, 5, projection="3d"); nx, ny, nz = m.shape; X, Y, Z = np.meshgrid(G["x"] / 1000, G["y"] / 1000, zf, indexing="ij"); keep = np.zeros(m.shape, bool); keep[:, iy, :] = True; keep[nx // 2, :, :] = True; keep[:, :, kz] = True
    sc = a3.scatter(X[keep], Y[keep], -Z[keep], c=ks[keep], s=14, cmap="magma", alpha=.85); a3.set_xlabel("E (km)", labelpad=10); a3.set_ylabel("N (km)", labelpad=10); a3.set_zlabel("−Depth (ft)", labelpad=12); a3.set_title("(e) 3-D slices of kriging s.d."); a3.view_init(22, -55)
    a = fig.add_subplot(2, 3, 6); dd = np.repeat(d[:, :, None], len(zf), 2).ravel(); sv = ks.ravel(); sub = np.random.default_rng(0).choice(len(dd), min(6000, len(dd)), replace=False); a.scatter(dd[sub] / 1000, sv[sub], s=6, c="#888")
    bins = np.linspace(0, dd.max(), 12); ix = np.digitize(dd, bins); mu = [sv[ix == i].mean() if (ix == i).any() else np.nan for i in range(1, len(bins))]; a.plot((bins[:-1] + np.diff(bins) / 2) / 1000, mu, "r", label="binned mean")
    a.set_xlabel("Distance to nearest well (km)"); a.set_ylabel("Kriging s.d. (v/v)"); a.set_title("(f) Uncertainty vs well distance"); a.legend(); fig.tight_layout()
    r = np.corrcoef(dd[sub], sv[sub])[0, 1]; near = sv[dd < np.percentile(dd, 20)].mean(); far = sv[dd > np.percentile(dd, 80)].mean()
    txt = (f"Kriging s.d. averages {near:.3f} v/v in the 20 % of cells nearest a well and {far:.3f} v/v in the 20 % farthest (r = {r:.2f} with distance); mean simulation P10–P90 width = {w.mean():.3f} v/v. "
           + ("Uncertainty grows with distance from the wells. " if far > 1.1 * near else "Uncertainty depends only weakly on well distance here (wells are sparse relative to the variogram range and the trend/inversion term dominates). ") + f"Kriging s.d. assumes the fitted variogram (horizontal range = 40 × vertical, ASSUMED) and is not a validated predictive interval: blind-well tests show under-coverage.")
    return dict(fig=fig, table=pd.DataFrame(dict(metric=["sd near wells", "sd far from wells", "corr(sd, distance)", "mean P10-P90 width", "mean sim s.d."], value=[near, far, r, w.mean(), ssd.mean()])), text=txt)

# ------------------------------------------------------------------ maps
def basemap_fig(R, segy_xy=None):
    G = R["G"]; wc = well_cols(R); fig, a = _fig(figsize=(10, 9)); xs, ys = G["x"] / 1000, G["y"] / 1000
    a.add_patch(plt.Rectangle((xs[0], ys[0]), xs[-1] - xs[0], ys[-1] - ys[0], fill=False, ec="#1f77b4", lw=1.5, ls="--", label="Seismic / model footprint"))
    if segy_xy is not None and len(segy_xy[0]): a.scatter(np.asarray(segy_xy[0]) / 1000, np.asarray(segy_xy[1]) / 1000, s=1, c="#888", label="SEG-Y trace positions")
    else:
        for i in range(0, len(xs), max(1, len(xs) // 6)): a.plot([xs[i]] * 2, [ys[0], ys[-1]], color="#888", lw=1.5, label="Seismic lines (synthetic grid)" if i == 0 else None)
        for j in range(0, len(ys), max(1, len(ys) // 4)): a.plot([xs[0], xs[-1]], [ys[j]] * 2, color="#bbb", lw=1.5)
    for k, v in wc.items(): a.plot(v[2] / 1000, v[3] / 1000, "r^", ms=12, mec="k", mew=1.5); a.annotate(k, (v[2] / 1000, v[3] / 1000), xytext=(6, 6), textcoords="offset points")
    a.set_xlabel("Easting (km, coordinates as supplied; CRS unknown)"); a.set_ylabel("Northing (km)"); a.set_aspect("equal"); a.legend(loc="lower left", fontsize=12); a.set_title("Base map: wells and seismic coverage"); fig.tight_layout()
    tab = pd.DataFrame([dict(well=k, easting_m=v[2], northing_m=v[3]) for k, v in wc.items()])
    try:
        from . import geo_ref as GR, config as C_; an = GR.anchor(os.path.join(C_.DATA, "multiwell", "tz_CheckShot_SOKU-26.txt"))
        if an: lo, la = GR.xy_to_lonlat(tab.easting_m, tab.northing_m, an); tab["lon_approx_E"] = lo.round(5); tab["lat_approx_N"] = la.round(5)
    except Exception: pass
    return dict(fig=fig, table=tab, text="Coordinates are plotted exactly as supplied in the well-head files; the coordinate reference system is not stated, so no latitude/longitude is derived. " + ("Trace positions come from the registered SEG-Y headers." if segy_xy is not None else "No real SEG-Y is registered: the lines drawn are the synthetic model grid."))
NDELTA = dict(lon0=5.0, lon1=8.0, lat0=3.8, lat1=6.2)      # APPROXIMATE bounding box of the Niger Delta, for orientation only
def niger_fig(lat=None, lon=None, name="Soku field", use_cartopy=False):
    """Orientation map. Tries Cartopy coastlines/borders (needs Natural Earth files, so may be unavailable offline); otherwise a graticule schematic. The field marker is drawn
    ONLY if the user supplies lat/lon: the coordinates are not in the data and are not guessed."""
    style.apply_mpl(); fig = plt.figure(figsize=(18, 8)); ok = False
    try:
        if not use_cartopy: raise RuntimeError("cartopy off")
        import cartopy.crs as ccrs, cartopy.feature as cf
        for i, (ext, t) in enumerate([([-1, 17, 2, 15], "(a) Nigeria"), ([NDELTA["lon0"] - .5, NDELTA["lon1"] + .5, NDELTA["lat0"] - .3, NDELTA["lat1"] + .3], "(b) Niger Delta (approximate box)")]):
            a = fig.add_subplot(1, 2, i + 1, projection=ccrs.PlateCarree()); a.set_extent(ext); a.add_feature(cf.COASTLINE.with_scale("50m"), lw=1.5); a.add_feature(cf.BORDERS.with_scale("50m"), lw=1.0); a.gridlines(draw_labels=True); a.set_title(t); _mark(a, lat, lon, name)
        fig.canvas.draw(); ok = True
    except Exception: fig.clf()
    if not ok:
        for i, (ext, t) in enumerate([((2, 15, 2, 14), "(a) Nigeria region (no coastline data offline)"), ((NDELTA["lon0"] - .5, NDELTA["lon1"] + .5, NDELTA["lat0"] - .3, NDELTA["lat1"] + .3), "(b) Niger Delta (approximate box)")]):
            a = fig.add_subplot(1, 2, i + 1); a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_xlabel("Longitude (°E)"); a.set_ylabel("Latitude (°N)"); a.set_title(t); a.set_aspect("equal"); _mark(a, lat, lon, name)
    fig.tight_layout(); return dict(fig=fig, cartopy=ok, text="The box is an approximate extent of the Niger Delta for orientation only. " + ("The field marker uses the latitude/longitude you entered." if lat is not None else "Enter the field latitude/longitude to place the marker; it is not contained in the supplied data."))
def _mark(a, lat, lon, name):
    a.add_patch(plt.Rectangle((NDELTA["lon0"], NDELTA["lat0"]), NDELTA["lon1"] - NDELTA["lon0"], NDELTA["lat1"] - NDELTA["lat0"], fill=False, ec="#1f77b4", lw=1.5, ls="--"))
    if lat is not None and lon is not None: a.plot(lon, lat, "r*", ms=18, mec="k", mew=1.0); a.annotate(name, (lon, lat), xytext=(8, 8), textcoords="offset points", color="r")
def structure_fig(R, cut=None, min_cells=2):
    G = R["G"]; f = pay_cube(R, cut); nz = f.shape[2]; run = f.copy()
    for k in range(1, min_cells): run[:, :, :nz - k] &= f[:, :, k:]
    has = run.any(2); top = np.where(has, G["z_ft"][run.argmax(2)], np.nan); wc = well_cols(R); L = R["L"]; fig, ax = _fig(1, 2, figsize=(18, 8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    a = ax[0]; im = a.imshow(top.T, origin="lower", extent=EXT(G), cmap="viridis_r"); fig.colorbar(im, ax=a, label="Depth TVD to top of reservoir (ft)", fraction=.046)
    if np.isfinite(top).sum() > 10:
        X, Y = np.meshgrid(G["x"] / 1000, G["y"] / 1000, indexing="ij"); cs = a.contour(X, Y, top, 8, colors="k", linewidths=1.5); a.clabel(cs, fmt="%d", fontsize=11)
    rows = []
    for k, v in wc.items():
        a.plot(v[2] / 1000, v[3] / 1000, "r^", ms=11, mec="k", mew=1.5); a.annotate(k, (v[2] / 1000, v[3] / 1000), xytext=(5, 5), textcoords="offset points", color="w"); g = L[L.well == k].sort_values("z_ft")
        cc = dict(FIGCUT, **(cut or {})); fl = ((g.VSH < cc["vsh"]) & (g.PHI > cc["phi"]) & (g.SW < cc["sw"])).values; lt = float(g.z_ft.values[fl.argmax()]) if fl.any() else np.nan
        rows.append(dict(well=k, log_top_ft=lt, model_top_ft=float(top[v[0], v[1]]) if np.isfinite(top[v[0], v[1]]) else np.nan))
    a.set_xlabel("Easting (km)"); a.set_ylabel("Northing (km)"); a.set_title("(a) Depth structure map, top reservoir (net-pay model)")
    a = ax[1]; T = pd.DataFrame(rows); xx = np.arange(len(T)); a.bar(xx - .2, T.log_top_ft, .4, color="#444", label="From 50-ft log layers"); a.bar(xx + .2, T.model_top_ft, .4, color="#d33", label="From kriged model at well")
    a.set_xticks(xx); a.set_xticklabels(T.well, rotation=20); a.invert_yaxis(); a.set_ylabel("Top depth TVD (ft)"); a.legend(fontsize=12); a.set_title("(b) Well control vs model"); fig.tight_layout()
    ok = np.isfinite(top); txt = (f"The reservoir top (first {min_cells} consecutive net-pay layers) lies between {np.nanmin(top):.0f} and {np.nanmax(top):.0f} ft TVD over {100*ok.mean():.0f} % of the model; it is a PROPERTY-DEFINED surface (cut-offs Vsh < {dict(FIGCUT, **(cut or {}))['vsh']}, PHI > {dict(FIGCUT, **(cut or {}))['phi']}, Sw < {dict(FIGCUT, **(cut or {}))['sw']}), "
           "not a mapped seismic horizon, and the datum (sea level or rotary table) is not stated in the data.") if ok.any() else "No net pay at these cut-offs."
    return dict(fig=fig, table=T, top=top, text=txt)
def inline_fig(R, iy=None, cut=None):
    G, t, S = R["G"], R["t_ms"], R["seis_t"]; wc = well_cols(R); iy = iy if iy is not None else wc[max(wc, key=lambda k: (R["L"].well == k).sum())][1]; sec = S[:, iy, :]; x = G["x"] / 1000
    pay = to_time(R, pay_cube(R, cut).astype(np.float32)) > .5; has = pay[:, iy, :].any(1); tt_top = np.where(has, t[pay[:, iy, :].argmax(1)], np.nan); tt_base = np.where(has, t[len(t) - 1 - pay[:, iy, ::-1].argmax(1)], np.nan)
    def snap(tt, sign):
        out = np.full(len(tt), np.nan)
        for i, v in enumerate(tt):
            if np.isfinite(v): m = np.abs(t - v) <= 16; seg = sign * sec[i, m]; out[i] = t[m][seg.argmax()]
        return out
    ptop = snap(tt_top, +1); pbase = snap(tt_base, -1); v = np.percentile(np.abs(sec), 99); fig, a = _fig(figsize=(17, 9)); im = a.imshow(sec.T, aspect="auto", cmap="seismic_r" if False else "RdBu", vmin=-v, vmax=v, extent=[x[0], x[-1], t[-1], t[0]])
    fig.colorbar(im, ax=a, label="Amplitude", fraction=.03); a.plot(x, ptop, "k", lw=1.5, label="Top reservoir (snapped to peak)"); a.plot(x, pbase, "m", lw=1.5, label="Base reservoir (snapped to trough)")
    a.fill_between(x, tt_top, tt_base, color="#E3A21A", alpha=.18, lw=0, label="Net-pay window from model")
    for k, w in wc.items():
        if abs(w[1] - iy) <= 1: a.axvline(w[2] / 1000, color="k", ls="--", lw=1.5); a.text(w[2] / 1000, t[0] + 8, k, rotation=90, va="top", ha="right")
    a.set_xlabel(f"Easting (km) along inline at northing {G['y'][iy]/1000:.2f} km"); a.set_ylabel("TWT (ms)"); a.set_title("Interpreted inline section"); a.legend(fontsize=12, loc="lower right"); fig.tight_layout()
    thick = np.nanmean(tt_base - tt_top) if np.isfinite(tt_top).any() else np.nan
    return dict(fig=fig, table=pd.DataFrame(dict(easting_km=x, top_ms=ptop, base_ms=pbase)), text=f"Horizons are picked automatically: the model's net-pay window is converted to time and snapped to the nearest peak (top) / trough (base) within ±16 ms. Mean window thickness {thick:.0f} ms TWT. " + ("The section is SYNTHETIC (convolutional model), so picks follow the model by construction." if "SYNTHETIC" in R["seis_source"] else "Section is from the registered SEG-Y."))

# ------------------------------------------------------------------ well-to-seismic tie and DHI
def tie_fig(R, well=None, cut=None):
    from scipy.stats import mannwhitneyu; from scipy.signal import hilbert
    G, t, S = R["G"], R["t_ms"], R["seis_t"]; wc = well_cols(R); well = well or max(wc, key=lambda k: (R["L"].well == k).sum()); i, j = wc[well][:2]; P = R["props"]; pay = pay_cube(R, cut)
    syn, _ = RS.forward_synthetic(to_time(R, R["AI_model"])[i:i + 1, j:j + 1], R["cfg"]["dt_ms"], R["cfg"]["f_hz"], noise=0.0); syn = syn[0, 0] * R.get("amp_scale", 1.0) if np.isscalar(R.get("amp_scale", 1.0)) else syn[0, 0]; tr = S[i, j]
    c, sh = RS.corr_shift(syn / (np.abs(syn).max() + 1e-12), tr / (np.abs(tr).max() + 1e-12), 10); env = np.abs(hilbert(S, axis=-1)); env = env / np.percentile(env, 99); pt = to_time(R, pay.astype(np.float32)) > .5; ia, ib = env[pt], env[~pt]
    U, p = mannwhitneyu(ia, ib, alternative="greater"); delta = 2 * U / (len(ia) * len(ib)) - 1; z = G["z_ft"]
    fig, ax = _fig(1, 6, figsize=(26, 11), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3, 1, 1.2])); zt = R["tdr"](z)
    for a, (arr, lab, col) in zip(ax[:3], [(P["VSH"]["mean"][i, j], "Vsh", "k"), (P["PHI"]["mean"][i, j], "PHI", "b"), (P["SW"]["mean"][i, j], "Sw", "r")]): a.plot(arr, z, col); a.fill_betweenx(z, 0, 1 if lab != "PHI" else .4, where=pay[i, j], color="#E3A21A", alpha=.4, lw=0); a.set_xlabel(lab); a.set_ylim(z[-1], z[0])
    ax[0].set_ylabel("Depth TVD (ft)"); ax[1].set_yticklabels([]); ax[2].set_yticklabels([])
    a = ax[3]; sc = 1 / (np.abs(tr).max() + 1e-12); a.plot(tr * sc * 3 + 0, t, "k", label="Seismic"); a.plot(np.roll(syn / (np.abs(syn).max() + 1e-12), sh) * 3 + 4, t, "r", label=f"Synthetic (r = {c:.2f}, shift {sh*R['cfg']['dt_ms']:.0f} ms)")
    a.fill_between([-3, 7], R["tdr"](z[pay[i, j]].min()) if pay[i, j].any() else t[0], R["tdr"](z[pay[i, j]].max()) if pay[i, j].any() else t[0], color="#E3A21A", alpha=.25, lw=0); a.set_ylim(t[-1], t[0]); a.set_xlim(-3, 7); a.set_xticks([]); a.set_ylabel("TWT (ms)"); a.legend(fontsize=11, loc="lower right"); a.set_title("Tie")
    a = ax[4]; a.plot(env[i, j], t, "g"); a.set_ylim(t[-1], t[0]); a.set_xlabel("Envelope"); a.set_title("Amplitude")
    a = ax[5]; bins = np.linspace(0, np.percentile(env, 99.5), 60); a.hist(ib, bins, density=True, alpha=.6, color="#888", label="Non-pay"); a.hist(ia, bins, density=True, alpha=.6, color="#E3A21A", label="Net pay"); a.set_xlabel("Envelope amplitude"); a.legend(fontsize=12); a.set_title(f"DHI test, p = {p:.1e}")
    fig.suptitle(f"Well-to-seismic tie and direct-hydrocarbon-indicator test, {well}", y=1.0); fig.tight_layout()
    txt = (f"Tie at {well}: zero-phase synthetic vs seismic correlation {c:.2f} at a {sh*R['cfg']['dt_ms']:.0f} ms shift. DHI test (one-sided Mann–Whitney): envelope amplitude in net-pay cells is higher than elsewhere with Cliff's delta {delta:.2f}, p = {p:.1e} "
           f"(median {np.median(ia):.3g} vs {np.median(ib):.3g}). " + ("CAUTION: the seismic is synthetic and generated from the same AI model that defines pay, so this is a closed-loop check; it shows the workflow would detect a bright spot, not that the field has one." if "SYNTHETIC" in R["seis_source"] else "Cells are spatially correlated, so p is optimistic; use delta as the effect size."))
    return dict(fig=fig, table=pd.DataFrame([dict(well=well, tie_corr=c, shift_ms=sh * R["cfg"]["dt_ms"], cliffs_delta=delta, p_value=p, median_env_pay=float(np.median(ia)), median_env_other=float(np.median(ib)))]), text=txt)

# ------------------------------------------------------------------ inversion, delineation, vertical averages, bodies
def _zsel(R, z0, z1): z = R["G"]["z_ft"]; return (z >= z0) & (z <= z1)
def default_zone(R, cut=None):
    f = pay_cube(R, cut); z = R["G"]["z_ft"]; occ = f.sum((0, 1)); k = np.where(occ > 0.2 * occ.max())[0]; return (float(z[k.min()]), float(z[k.max()])) if len(k) else (float(z[0]), float(z[-1]))
def inv3d_fig(R, ai_cut=None, zone=None):
    G, A = R["G"], R["AI_inv"]; zone = zone or default_zone(R); ai_cut = ai_cut if ai_cut is not None else float(np.percentile(A[:, :, _zsel(R, *zone)], 25)); X, Y, Z = np.meshgrid(G["x"] / 1000, G["y"] / 1000, G["z_ft"], indexing="ij")
    fig = plt.figure(figsize=(21, 9)); style.apply_mpl(); a = fig.add_subplot(1, 2, 1, projection="3d"); nx, ny, nz = A.shape; keep = np.zeros(A.shape, bool); keep[nx // 2] = True; keep[:, ny // 2] = True; keep[:, :, nz // 2] = True
    sc = a.scatter(X[keep], Y[keep], -Z[keep], c=A[keep], s=16, cmap="jet", alpha=.9); fig.colorbar(sc, ax=a, label="Inverted AI", shrink=.6); a.set_title("(a) 3-D inversion result (orthogonal slices)"); a.set_xlabel("E (km)", labelpad=10); a.set_ylabel("N (km)", labelpad=10); a.set_zlabel("−Depth (ft)", labelpad=12); a.view_init(22, -55)
    b = fig.add_subplot(1, 2, 2, projection="3d"); m = (A < ai_cut) & _zsel(R, *zone)[None, None, :]; b.scatter(X[m], Y[m], -Z[m], c=A[m], s=22, cmap="jet", alpha=.7); b.set_title(f"(b) Delineated reservoir: AI < {ai_cut:.2f} within {zone[0]:.0f}–{zone[1]:.0f} ft"); b.set_xlabel("E (km)", labelpad=10); b.set_ylabel("N (km)", labelpad=10); b.set_zlabel("−Depth (ft)", labelpad=12); b.view_init(22, -55)
    b.set_xlim(X.min(), X.max()); b.set_ylim(Y.min(), Y.max()); fig.tight_layout(); vol = m.sum() * G["dx"] * G["dy"] * G["dz_ft"] * C.FT / 1e6
    return dict(fig=fig, text=f"Low-impedance delineation (AI below the zone's 25th percentile, {ai_cut:.2f}) selects {m.sum()} cells = {vol:.1f} Mm³ bulk volume. Impedance alone cannot separate porous sand from other low-AI lithologies; the net-pay bodies below add Vsh and Sw cut-offs.", ai_cut=ai_cut)
def vavg_fig(R, zone=None):
    zone = zone or default_zone(R); k = _zsel(R, *zone); G = R["G"]; am, ai_ = R["AI_model"][:, :, k].mean(2), R["AI_inv"][:, :, k].mean(2); fig, ax = _fig(1, 4, figsize=(26, 7)); wc = well_cols(R); ext = EXT(G)
    lo, hi = np.percentile(np.r_[am.ravel(), ai_.ravel()], [2, 98])
    for a, (m_, t, cm, kw) in zip(ax[:3], [(am, "(a) Model AI, vertical mean", "jet", dict(vmin=lo, vmax=hi)), (ai_, "(b) Inverted AI, vertical mean", "jet", dict(vmin=lo, vmax=hi)), (ai_ - am, "(c) Inverted − model", "RdBu", dict(vmin=-np.abs(ai_ - am).max(), vmax=np.abs(ai_ - am).max()))]):
        im = a.imshow(m_.T, origin="lower", extent=ext, cmap=cm, **kw); fig.colorbar(im, ax=a, fraction=.046); a.set_title(t); a.set_xlabel("Easting (km)")
        for kk, v in wc.items(): a.plot(v[2] / 1000, v[3] / 1000, "k^", ms=9, mec="w")
    ax[0].set_ylabel("Northing (km)"); a = ax[3]; a.scatter(am.ravel(), ai_.ravel(), s=12, c="#555"); lim = [min(am.min(), ai_.min()), max(am.max(), ai_.max())]; a.plot(lim, lim, "r", label="1:1"); r = np.corrcoef(am.ravel(), ai_.ravel())[0, 1]; rm = np.sqrt(np.mean((ai_ - am) ** 2)); bi = np.mean(ai_ - am)
    a.set_xlabel("Model vertical-mean AI"); a.set_ylabel("Inverted vertical-mean AI"); a.set_title(f"(d) r = {r:.2f}, RMSE = {rm:.2f}"); a.legend(); fig.tight_layout()
    return dict(fig=fig, table=pd.DataFrame([dict(zone_top_ft=zone[0], zone_base_ft=zone[1], corr=r, rmse=rm, bias=bi, rel_err_pct=100 * np.mean(np.abs(ai_ - am) / am))]),
                text=f"Over {zone[0]:.0f}–{zone[1]:.0f} ft the vertically averaged inverted AI matches the model it was derived from with r = {r:.2f}, RMSE {rm:.2f}, bias {bi:+.2f} (g/cc·m/s ÷1000). Averaging suppresses the band-limitation of inversion; agreement here is expected in the synthetic case and says little about field accuracy.")
def bodies_fig(R, cut=None):
    G = R["G"]; f = pay_cube(R, cut); lab, n = ndi.label(f, structure=ndi.generate_binary_structure(3, 1)); P = R["props"]; vc = G["dx"] * G["dy"] * G["dz_ft"] * C.FT; rows = []
    for b in range(1, n + 1):
        m = lab == b; cnt = m.sum()
        if cnt < 3: continue
        th = m.sum(2); rows.append(dict(body=b, cells=int(cnt), bulk_Mm3=cnt * vc / 1e6, area_km2=float((th > 0).sum() * G["dx"] * G["dy"] / 1e6), max_thick_ft=float(th.max() * G["dz_ft"]), mean_PHI=float(P["PHI"]["mean"][m].mean()), mean_SW=float(P["SW"]["mean"][m].mean()),
                         pore_vol_Mm3=float((P["PHI"]["mean"][m] * vc).sum() / 1e6), top_ft=float(G["z_ft"][np.where(m.any((0, 1)))[0].min()]), base_ft=float(G["z_ft"][np.where(m.any((0, 1)))[0].max()])))
    T = pd.DataFrame(rows).sort_values("bulk_Mm3", ascending=False).reset_index(drop=True) if rows else pd.DataFrame(); S = R["props"]["PHI"]["sims"]; ns = []
    for r in range(S.shape[0]): fr = RS.pay_flags(S[r].astype(float), R["props"]["VSH"]["sims"][r].astype(float), R["props"]["SW"]["sims"][r].astype(float), dict(FIGCUT, **(cut or {}))); l2, n2 = ndi.label(fr); ns.append(int((np.bincount(l2.ravel())[1:] >= 3).sum()))
    fig = plt.figure(figsize=(25, 8)); style.apply_mpl(); a = fig.add_subplot(1, 3, 1, projection="3d"); X, Y, Z = np.meshgrid(G["x"] / 1000, G["y"] / 1000, G["z_ft"], indexing="ij"); order = list(T.body[:8]) if len(T) else []
    for q, b in enumerate(order): m = lab == b; a.scatter(X[m], Y[m], -Z[m], s=18, color=plt.cm.tab10(q % 10), alpha=.7, label=f"Body {b}")
    a.set_xlabel("E (km)", labelpad=10); a.set_ylabel("N (km)", labelpad=10); a.set_zlabel("−Depth (ft)", labelpad=12); a.set_title("(a) Connected net-pay bodies"); a.view_init(22, -55)
    if order: a.legend(fontsize=10, loc="upper left")
    b_ = fig.add_subplot(1, 3, 2); th = f.sum(2) * G["dz_ft"]; im = b_.imshow(th.T, origin="lower", extent=EXT(G), cmap="YlOrBr"); fig.colorbar(im, ax=b_, label="Gross net-pay thickness (ft)", fraction=.046); b_.set_title("(b) Net-pay thickness"); b_.set_xlabel("Easting (km)"); b_.set_ylabel("Northing (km)")
    c_ = fig.add_subplot(1, 3, 3)
    if len(T): c_.bar(T.body.astype(str)[:10], T.bulk_Mm3[:10], color="#E3A21A", ec="k"); c_.set_xlabel("Body id"); c_.set_ylabel("Bulk volume (Mm³)"); c_.set_title("(c) Body volumes")
    fig.tight_layout(); txt = (f"{len(T)} connected net-pay bodies (6-connectivity) in the mean model; the largest holds {100*T.bulk_Mm3.iloc[0]/T.bulk_Mm3.sum():.0f} % of net-pay bulk volume. Across {len(ns)} conditional simulations the number of connected components ranges {min(ns)}–{max(ns)}, "
           "so body count and connectivity are uncertain even where the mean model shows one body. Volumes are bulk, not reserves." if len(T) else "No net-pay bodies at these cut-offs.")
    return dict(fig=fig, table=T, text=txt)

# ------------------------------------------------------------------ uncompressed amplitudes vs seismic-zfp (fixed-rate ZFP)
def amp_job(vol, bits=(2, 4, 8)):
    """ZFP fixed-rate round trip (zfpy, the codec behind seismic-zfp). Returns dict(bits -> (ratio, snr_dB, decompressed))."""
    import zfpy; v = np.ascontiguousarray(vol, dtype=np.float32); out = {}
    for b in bits:
        c = zfpy.compress_numpy(v, rate=b); d = zfpy.decompress_numpy(c); e = v - d; out[b] = (v.nbytes / len(c), float(10 * np.log10((v ** 2).mean() / max((e ** 2).mean(), 1e-30))), d)
    return out
def amp_fig(R, Z):
    v = R["seis_t"].ravel(); fig, ax = _fig(1, 3, figsize=(22, 7)); bins = np.linspace(np.percentile(v, .1), np.percentile(v, 99.9), 120); ax[0].hist(v, bins, color="k", density=True, histtype="step", label="Uncompressed")
    for i, (b, (rt, snr, d)) in enumerate(Z.items()): ax[0].hist(d.ravel(), bins, density=True, histtype="step", color=["#d62728", "#1f77b4", "#2ca02c"][i % 3], ls="--", label=f"ZFP {b} bit/sample")
    ax[0].set_xlabel("Seismic amplitude"); ax[0].set_ylabel("Density"); ax[0].set_title("(a) Amplitude distributions"); ax[0].legend(fontsize=11)
    bs = list(Z); ax[1].plot(bs, [Z[b][1] for b in bs], "o-"); ax[1].set_xlabel("Bits per sample"); ax[1].set_ylabel("SNR (dB)"); ax[1].set_title("(b) Fidelity vs rate"); a2 = ax[1].twinx(); a2.plot(bs, [Z[b][0] for b in bs], "s--", color="r"); a2.set_ylabel("Compression ratio (×)", color="r")
    i, j = R["seis_t"].shape[:2]; i //= 2; j //= 2; t = R["t_ms"]; ax[2].plot(R["seis_t"][i, j], t, "k", label="Uncompressed"); b = bs[0]; ax[2].plot(Z[b][2][i, j], t, "r", label=f"ZFP {b} bit"); ax[2].invert_yaxis(); ax[2].set_xlabel("Amplitude"); ax[2].set_ylabel("TWT (ms)"); ax[2].legend(fontsize=11); ax[2].set_title("(c) Trace")
    fig.tight_layout(); return dict(fig=fig, table=pd.DataFrame([dict(bits_per_sample=b, ratio=Z[b][0], snr_dB=Z[b][1]) for b in bs]), text="ZFP is lossy at fixed rate: the table gives the SNR you accept for each compression ratio; amplitude histograms that stay on top of the uncompressed one mean the compression does not bias amplitude statistics used by inversion or DHI tests.")
