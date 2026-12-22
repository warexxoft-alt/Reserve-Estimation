"""Reservoir-model batch: base case (with realisations), sensitivity scenarios, figures (white, no grid, >=14 pt, 1.5 pt, 400 dpi) -> results5/, thesis/fig/Fig4_27-4_30."""
import sys, os, json, time, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here); sys.path.insert(0, here)
from core import pipeline as PL, reservoir as R, style
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
style.apply_mpl(); P = style.panel; O = "results5/"; F = "thesis/fig/"; os.makedirs(O, exist_ok=True); C = plt.get_cmap("tab10").colors
def save(fig, n): fig.savefig(F + n + ".png", dpi=400, bbox_inches="tight"); plt.close(fig); print("saved", n, flush=True)
pr = PL.load_project(); which = sys.argv[1:] or ["base", "sens"]
if "base" in which:
    r = PL.run(dict(nsim=24), pr, out_dir=O); G, L = r["G"], r["L"]; X, Y = np.meshgrid(G["x"], G["y"], indexing="ij"); wl = L.groupby("well")[["x", "y"]].mean()
    import pickle; pickle.dump({k: r[k] for k in ("blind", "well_tie", "inv_qc", "stoiip", "tdr_diag", "stoiip_mean_model", "seis_source") if k in r}, open(O + "base_small.pkl", "wb"))
    # Fig 4.27 variograms + checkshots
    fig, ax = plt.subplots(2, 3, figsize=(24, 13))
    for k, p in enumerate(("PHI", "VSH", "SW", "AI")):
        a = ax.flat[k]; vg = r["props"][p]["vario"] if p in r["props"] else r["vario_AI"]; hh = np.linspace(0, vg["lags"].max(), 100); a.plot(vg["lags"], vg["gamma"], "o", mfc="white", ms=9, mew=1.5, color="k"); a.plot(hh, vg["nugget"] + vg["var"] * (1 - np.exp(-3 * hh / vg["len_ft"])), color=C[3], lw=1.5)
        a.set_xlabel("Vertical lag (ft)"); a.set_ylabel("Semivariance"); a.set_title(f"{p}: range {vg['len_ft']:.0f} ft", fontsize=14); P(a, "abcd"[k])
    a = ax.flat[4]
    for nm, c in pr["checkshots"].items(): a.plot(c.twt_ms, c.depth_ft, "o-", mfc="white", lw=1.5, ms=7, label=nm)
    zz = np.linspace(5000, 13400, 100); a.plot(r["tdr"](zz), zz, "k--", lw=1.5, label="Field TDR (PCHIP)"); a.invert_yaxis(); a.set_xlabel("Two-way time (ms)"); a.set_ylabel("Depth (ft)"); a.legend(fontsize=14); P(a, "e")
    b = r["blind"]; pv = b.pivot(index="held_out", columns="prop", values="skill_vs_trend"); a = ax.flat[5]; xs = np.arange(len(pv)); [a.bar(xs + i * .2, pv[c], .2, color=C[i], edgecolor="k", lw=1.5, label=c) for i, c in enumerate(pv.columns)]; a.axhline(0, color="k", lw=1.5); a.set_xticks(xs + .3); a.set_xticklabels(pv.index); a.set_ylabel("Skill of kriging vs depth trend"); a.legend(fontsize=14); P(a, "f")
    plt.tight_layout(w_pad=3, h_pad=3); save(fig, "Fig4_27_reservoir_variograms_tdr_blind")
    # Fig 4.28 maps
    fig, ax = plt.subplots(2, 3, figsize=(26, 12)); ext = [G["x"][0] / 1000, G["x"][-1] / 1000, G["y"][0] / 1000, G["y"][-1] / 1000]
    items = [("Net pay (ft), kriged mean", r["maps"]["net_ft"], "YlGnBu"), ("Mean φ in pay", r["maps"]["phi_pay"], "viridis"), ("HPT (ft), kriged mean", r["maps"]["hpt_ft"], "YlOrBr"), ("HPT P50 (ft)", r["sim_maps"]["hpt_p50"], "YlOrBr"), ("HPT P10 − P90 spread (ft)", r["sim_maps"]["hpt_p10"] - r["sim_maps"]["hpt_p90"], "Reds"), ("HPT st. dev. (ft)", r["sim_maps"]["hpt_sd"], "Reds")]
    for k, (t, z, cm) in enumerate(items):
        a = ax.flat[k]; im = a.imshow(np.asarray(z).T, origin="lower", extent=ext, cmap=cm, aspect="equal"); cb = plt.colorbar(im, ax=a, shrink=.8); cb.outline.set_linewidth(1.5)
        a.scatter(wl.x / 1000, wl.y / 1000, s=120, c="white", edgecolors="k", linewidths=1.5, zorder=5)
        for n_, rw in wl.iterrows(): a.annotate(n_.replace("SOKU-", "S"), (rw.x / 1000, rw.y / 1000), textcoords="offset points", xytext=(6, 8), fontsize=14)
        a.set_xlabel("Easting (km)"); a.set_ylabel("Northing (km)"); a.set_title(t, fontsize=14); P(a, "abcdef"[k], .02, .94)
    plt.tight_layout(w_pad=2, h_pad=3); save(fig, "Fig4_28_reservoir_maps")
    # Fig 4.29 section S26 -> S30
    a_, b_ = "SOKU-26", "SOKU-30"; n = 160; xs_ = np.linspace(wl.loc[a_, "x"], wl.loc[b_, "x"], n); ys_ = np.linspace(wl.loc[a_, "y"], wl.loc[b_, "y"], n); ix = np.abs(G["x"][None] - xs_[:, None]).argmin(1); iy = np.abs(G["y"][None] - ys_[:, None]).argmin(1); dist = np.hypot(xs_ - xs_[0], ys_ - ys_[0]) / 1000
    fig, ax = plt.subplots(2, 2, figsize=(24, 15))
    for k, (t, cube, cm) in enumerate([("φ (kriged, depth trend + seismic trend)", r["props"]["PHI"]["mean"], "viridis"), ("Vsh", r["props"]["VSH"]["mean"], "YlOrBr"), ("AI, kriged model (10⁶ kg/m²s)", r["AI_model"], "viridis"), ("AI, inverted from seismic", r["AI_inv"], "viridis")]):
        a = ax.flat[k]; im = a.imshow(cube[ix, iy, :].T, aspect="auto", extent=[0, dist[-1], G["z_ft"][-1], G["z_ft"][0]], cmap=cm); cb = plt.colorbar(im, ax=a); cb.outline.set_linewidth(1.5); a.set_xlabel(f"Distance {a_} → {b_} (km)"); a.set_ylabel("TVD (ft)"); a.set_title(t, fontsize=14)
        for w_, xw in ((a_, 0), (b_, dist[-1])): a.axvline(xw, color="w", lw=1.5, ls="--")
        P(a, "abcd"[k], .02, .94)
    plt.tight_layout(w_pad=2, h_pad=3); save(fig, "Fig4_29_reservoir_section")
    # Fig 4.30 seismic, inversion QC, volume distribution
    fig, ax = plt.subplots(2, 2, figsize=(24, 15)); i0 = len(G["x"]) // 2; tt = r["t_ms"]; a = ax[0, 0]; im = a.imshow(r["seis_t"][i0].T, aspect="auto", cmap="gray", extent=[G["y"][0] / 1000, G["y"][-1] / 1000, tt[-1], tt[0]], vmin=-np.percentile(np.abs(r["seis_t"]), 99), vmax=np.percentile(np.abs(r["seis_t"]), 99)); a.set_xlabel("Northing (km)"); a.set_ylabel("TWT (ms)"); a.set_title("Synthetic seismic, mid inline", fontsize=14); P(a, "a", .02, .94)
    a = ax[0, 1]; a.plot(r["wavelet"], np.arange(len(r["wavelet"])) * r["cfg"]["dt_ms"], "k", lw=1.5); a.set_xlabel("Amplitude"); a.set_ylabel("Time (ms)"); a.invert_yaxis(); a.set_title(f"Ricker wavelet, {r['cfg']['f_hz']:.0f} Hz", fontsize=14); P(a, "b")
    wt = r["well_tie"]; a = ax[1, 0]; a.bar(wt.well, wt.corr_AI_inv_vs_log, color="white", edgecolor="k", lw=1.5); a.set_ylabel("Corr. inverted AI vs well AI"); a.set_ylim(0, 1.05); a.tick_params(axis="x", rotation=20); P(a, "c")
    a = ax[1, 1]; st_ = np.array(r["stoiip"]["all"]); a.hist(st_, bins=8, color="white", edgecolor="k", lw=1.5); [a.axvline(r["stoiip"][k], color=c, lw=1.5, ls="--", label=k) for k, c in (("P90", C[3]), ("P50", C[0]), ("P10", C[2]))]; a.set_xlabel("Volume index (MMstb-equivalent)"); a.set_ylabel("Realisations"); a.legend(fontsize=14); P(a, "d")
    plt.tight_layout(w_pad=3, h_pad=3); save(fig, "Fig4_30_reservoir_seismic_uncertainty")
if "sens" in which:
    base = dict(nsim=0, seis_trend=False); sc = [("base (anis 40, dz 50, Rw 0.08)", {}), ("anis 10", dict(anis=10)), ("anis 120", dict(anis=120)), ("dz 100 ft", dict(dz_ft=100.0)), ("Rw 0.05", dict(petro=dict(rw=0.05))), ("Rw 0.12", dict(petro=dict(rw=0.12))), ("cut-offs strict (Vsh .3, φ .15, Sw .5)", dict(cutoffs=dict(vsh=.3, phi=.15, sw=.5))), ("cut-offs loose (Vsh .5, φ .05, Sw .8)", dict(cutoffs=dict(vsh=.5, phi=.05, sw=.8))), ("dip +100 ft/km az 90", dict(dip_ft_per_km=100, dip_az_deg=90)), ("dip −100 ft/km az 90", dict(dip_ft_per_km=-100, dip_az_deg=90)), ("Soku-13 window only", dict(zone_ft=(12795.0, 13480.5))), ("Bo 1.4", dict(bo=1.4))]; rows = []
    for nm, kw in sc:
        t0 = time.time(); r = PL.run({**base, **kw}, pr, log=lambda *a: None); h = r["maps"]["hpt_ft"]; rows.append(dict(scenario=nm, volume_index_MMstb=r["stoiip_mean_model"], mean_hpt_ft=float(h.mean()), mean_net_ft=float(r["maps"]["net_ft"].mean()), vert_range_PHI_ft=r["props"]["PHI"]["vario"]["len_ft"], elapsed_s=time.time() - t0)); print(nm, rows[-1], flush=True)
    S = pd.DataFrame(rows); S["change_vs_base_%"] = 100 * (S.volume_index_MMstb / S.volume_index_MMstb.iloc[0] - 1); S.to_csv(O + "sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(14, 9)); o = S.iloc[1:].sort_values("change_vs_base_%"); ax.barh(o.scenario, o["change_vs_base_%"], color="white", edgecolor="k", lw=1.5); ax.axvline(0, color="k", lw=1.5); ax.set_xlabel("Change in volume index vs base (%)"); plt.tight_layout(); save(fig, "Fig4_31_reservoir_sensitivity")
