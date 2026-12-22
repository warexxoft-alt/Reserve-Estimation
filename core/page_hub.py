"""Data hub UI: register / update uploads (<=10 GB), validation details, version history, roles. Logic lives in core.registry."""
import os, json, time, numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from . import registry as RG, ingest as I, config as C, ui, tips

ICON = {"ok": "🟢", "warning": "🟠", "error": "🔴", "missing": "⚫"}; ACT = {"added": "➕ added", "updated": "🔄 updated", "unchanged": "⏸ unchanged"}
ACCEPT = ["segy", "sgy", "seg", "pth", "las", "xlsx", "xls", "csv", "txt", "ascii", "vel", "dat"]

def _auto_roles(rec, auto):
    if not auto or rec["status"] == "error": return
    if rec["kind"] == "segy" and (rec["meta"] or {}).get("coords_present") and not RG.roles_state()["active_segy"]: RG.set_use(rec["name"], "active_seismic")
    if rec["kind"] == "las" and "extra_well" not in rec.get("use", []): RG.set_use(rec["name"], "extra_well")
    if rec["kind"] == "pth" and not RG.roles_state()["deviation"]: RG.set_use(rec["name"], "deviation")
def _process(items, mode, auto, full_hash):
    """items: list of (label, callable returning (record, action, diffs)). Shows live progress and returns the result rows."""
    rows = []; bar = st.progress(0.0, text="Starting ..")
    with st.status("Registering files ...", expanded=True) as stt:
        for i, (label, fn) in enumerate(items):
            bar.progress(i / max(len(items), 1), text=f"{i + 1}/{len(items)} · {label}"); t0 = time.time()
            try:
                rec, act, dif = fn(); _auto_roles(rec, auto)
                if full_hash and rec["status"] != "error":
                    sh = RG.sha256_full(rec["path"], lambda f, l=label: bar.progress((i + f) / len(items), text=f"hashing {l} {100 * f:.0f} %")); RG.set_sha(rec["name"], sh); rec["sha256"] = sh
                rows.append(dict(file=rec["name"], result=ACT[act], version=rec["version"], status=ICON[rec["status"]] + " " + rec["status"], size=rec["size_h"], seconds=round(time.time() - t0, 1), what_changed="; ".join(dif) if dif else "new file",
                                 summary=rec.get("summary", ""), warnings=" | ".join(rec.get("warnings", []))))
                stt.write(f"{ICON[rec['status']]} **{rec['name']}** — {ACT[act]} · {rec.get('summary', '')}")
            except Exception as e:
                rows.append(dict(file=label, result="❌ failed", version=None, status="🔴 error", size="", seconds=round(time.time() - t0, 1), what_changed="", summary="", warnings=f"{type(e).__name__}: {e}")); stt.write(f"❌ **{label}** — {type(e).__name__}: {e}")
        n_ok = sum(r["status"].startswith(("🟢", "🟠")) for r in rows); stt.update(label=f"Done: {n_ok} of {len(rows)} registered", state="complete" if n_ok == len(rows) else "error", expanded=False)
    bar.empty(); st.session_state["hub_last"] = rows; return rows

def _kpis(d):
    s = RG.roles_state(); tot = sum(r["size"] for r in d.values()); c = st.columns(5); cnt = lambda x: sum(1 for r in d.values() if r.get("status") == x)
    ui.kpi(c[0], "Registered files", len(d), I.human(tot)); ui.kpi(c[1], "Valid", cnt("ok"), f"{cnt('warning')} with warnings"); ui.kpi(c[2], "Errors / missing", cnt("error") + cnt("missing"), "need attention" if cnt("error") + cnt("missing") else "none")
    ui.kpi(c[3], "Active seismic", os.path.basename(s["active_segy"]) if s["active_segy"] else "synthetic", "real SEG-Y in use" if s["active_segy"] else "no SEG-Y active"); ui.kpi(c[4], "Extra wells", len(s["extra_lqc"]), "added to multi-well / reservoir models")

def _register_tab():
    st.markdown("##### 1 · Choose how to add files")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Upload from your computer**"); ups = st.file_uploader("Files (multi-select)", type=ACCEPT, accept_multiple_files=True, key="hub_up", help=tips.T["hub_upload"])
    with c2:
        st.markdown("**Server folders**"); inbox = I.list_inbox(); sel = st.multiselect("From the inbox folder (no copy)", inbox, format_func=os.path.basename, help=tips.T["hub_inbox"]); st.caption(f"Inbox: `{C.INBOX}`")
        lp = st.text_input("Or a local path (file or folder)", placeholder=r"C:\data\survey.sgy  or  /data/wells/", help=tips.T["hub_path"])
    with c3:
        st.markdown("**Download from a URL**"); links = json.load(open(os.path.join(C.DATA, "links.json"))) if os.path.exists(os.path.join(C.DATA, "links.json")) else {}
        url = st.text_input("https URL (streamed to disk)", value=next((v for v in links.values() if isinstance(v, str) and v.startswith("http")), ""), help=tips.T["hub_url"])
    st.markdown("##### 2 · Options")
    o = st.columns([1.3, 1, 1])
    mode = o[0].radio("If a file with the same name is already registered", ["Update it (new version)", "Keep both (rename)", "Skip"], horizontal=False, help=tips.T["hub_conflict"], key="hub_mode")
    auto = o[1].checkbox("Apply sensible roles automatically", True, help=tips.T["hub_auto"]); full = o[2].checkbox("Compute full SHA-256 (slow for GB files)", False, help=tips.T["hub_sha"])
    rm = dict([("Update it (new version)", "auto"), ("Keep both (rename)", "new_name"), ("Skip", "skip")])[mode]
    n = len(ups or []) + len(sel) + bool(lp) + bool(url); st.markdown("##### 3 · Register")
    if st.button(f"Register {n or ''} file(s)".replace("  ", " "), type="primary", disabled=n == 0, key="hub_go", help=tips.T["hub_register"]):
        items = [(u.name, (lambda u=u: RG.register_upload(u, replace_mode=rm))) for u in (ups or [])] + [(os.path.basename(p), (lambda p=p: RG.register(p, "inbox", replace_mode=rm))) for p in sel]
        if lp:
            paths = [os.path.join(lp, f) for f in sorted(os.listdir(lp)) if I.kind_of(f) != "unknown"] if os.path.isdir(lp) else [lp]
            items += [(os.path.basename(p), (lambda p=p: RG.register(p, "path", replace_mode=rm))) for p in paths]
        if url: items.append((url.split("/")[-1][:60] or "download", lambda: RG.register(I.download(url, os.path.join(C.WORK, "downloads")), "download", replace_mode=rm)))
        _process(items, rm, auto, full); st.rerun()
    rows = st.session_state.get("hub_last")
    if rows:
        st.markdown("##### Result of the last registration"); df = pd.DataFrame(rows); st.dataframe(df, width="stretch", hide_index=True, column_config={"what_changed": st.column_config.TextColumn("What changed", width="large"), "summary": st.column_config.TextColumn("Contents", width="large"), "warnings": st.column_config.TextColumn("Warnings", width="large")})
        st.caption("Registering the same name again is an **update**: identical content is skipped, changed content becomes a new version (the previous copy of an uploaded file is archived in `work/uploads/_versions`).")
        st.download_button("Download this report (CSV)", df.to_csv(index=False).encode(), "registration_report.csv", "text/csv")

def _list_tab(d):
    if not d: st.info("Nothing registered yet. Add files in the **Register** tab. The bundled Soku files are always available to the Reservoir model."); return
    c = st.columns([2, 1, 1]); q = c[0].text_input("Search name or contents", "", key="hub_q"); kinds = sorted({r["kind"] for r in d.values()}); ks = c[1].multiselect("Type", kinds, kinds, key="hub_k"); sts = c[2].multiselect("Status", ["ok", "warning", "error", "missing"], ["ok", "warning", "error", "missing"], key="hub_s")
    t = RG.table(d); t = t[t.kind.isin(ks) & t.status.isin(sts)]
    if q: t = t[t.apply(lambda r: q.lower() in (r["name"] + " " + r["summary"]).lower(), axis=1)]
    t = t.assign(status=t.status.map(lambda s: ICON.get(s, "") + " " + str(s)))
    ev = st.dataframe(t, width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row", key="hub_tbl", column_config={"summary": st.column_config.TextColumn("Contents", width="large"), "v": st.column_config.NumberColumn("Ver", width="small")})
    picked = [t.iloc[i]["name"] for i in (ev.selection.rows if ev and ev.selection else [])]; st.caption(f"{len(t)} shown · {len(picked)} selected")
    b = st.columns(4)
    if b[0].button("Re-scan selected", disabled=not picked, help=tips.T["hub_rescan"]):
        for nm in picked:
            try: RG.rescan(nm)
            except Exception as e: st.error(f"{nm}: {e}")
        st.rerun()
    if b[1].button("Remove selected from registry", disabled=not picked, help=tips.T["hub_remove"]):
        for nm in picked: RG.remove(nm)
        st.rerun()
    b[2].download_button("Export registry (JSON)", json.dumps(RG.all_records(), indent=1, default=str).encode(), "registry.json", "application/json")
    b[3].download_button("Export table (CSV)", RG.table(d).to_csv(index=False).encode(), "registry.csv", "text/csv")

def _detail_tab(d):
    if not d: st.info("No files yet."); return
    nm = st.selectbox("File", list(d), key="hub_sel", format_func=lambda n: f"{ICON.get(d[n].get('status'), '')} {n}  (v{d[n].get('version', 1)}, {d[n]['size_h']})"); r = d[nm]; m = r.get("meta") or {}
    c = st.columns(4); ui.kpi(c[0], "Type", r["kind"].upper(), RG.HELP.get(r["kind"], "")[:48]); ui.kpi(c[1], "Version", f"v{r.get('version', 1)}", f"updated {r.get('updated', '')}"); ui.kpi(c[2], "Status", r.get("status", "?"), f"scan {r.get('scan_s')} s"); ui.kpi(c[3], "Source", r.get("source", "?"), r["size_h"])
    st.markdown(f"**Contents.** {r.get('summary', '')}"); st.caption(f"`{r['path']}` · fingerprint `{r.get('fingerprint')}`" + (f" · SHA-256 `{r['sha256']}`" if r.get("sha256") else ""))
    T = st.tabs(["Validation", "Contents", "Versions", "Use & actions"])
    with T[0]:
        ck = pd.DataFrame(r.get("checks", []));
        if len(ck): ck["ok"] = ck.ok.map({True: "✅ pass", False: "❌ fail"}); st.dataframe(ck, width="stretch", hide_index=True)
        for w in r.get("warnings", []): st.warning(w)
        if r.get("error"): st.error(r["error"])
    with T[1]:
        k = r["kind"]
        if k == "las":
            a, b = st.columns(2); a.markdown("**Curves**"); a.write(", ".join(m.get("curves", []))); b.json({x: m.get(x) for x in ("well", "n", "start", "stop", "unit", "null_pct")})
            if os.path.getsize(r["path"]) < 150 * 1024 ** 2 and st.checkbox("Quick-look log plot", key=f"ql_{nm}"):
                import lasio; from plotly.subplots import make_subplots; df = lasio.read(r["path"], ignore_header_errors=True).df(); cs = list(df.columns)[:6]; f = make_subplots(1, len(cs), shared_yaxes=True, subplot_titles=cs); step = max(1, len(df) // 4000)
                for i, cn in enumerate(cs): f.add_scatter(x=df[cn].values[::step], y=df.index.values[::step], mode="lines", row=1, col=i + 1, showlegend=False)
                f.update_yaxes(autorange="reversed", title_text="Depth", col=1); f.update_layout(height=620); st.plotly_chart(ui_plot(f), width="stretch")
        elif k == "segy":
            a, b = st.columns(2); a.json({x: v for x, v in m.items() if x not in ("preview", "reader_warnings")}); fig = go.Figure()
            if m.get("x_range"): fig.add_shape(type="rect", x0=m["x_range"][0], x1=m["x_range"][1], y0=m["y_range"][0], y1=m["y_range"][1], line=dict(width=1.5, color="#0F4C81"), fillcolor="rgba(15,76,129,.12)")
            try:
                from . import multiwell as M; W, H = M.load_bundle(C.DATA); fig.add_scatter(x=[h["x_m"] for h in H.values()], y=[h["y_m"] for h in H.values()], mode="markers+text", text=list(H), textposition="top center", marker=dict(size=11, color="#B42318"), name="wells")
                ov = [n for n, h in H.items() if m.get("x_range") and m["x_range"][0] <= h["x_m"] <= m["x_range"][1] and m["y_range"][0] <= h["y_m"] <= m["y_range"][1]]; st.info(f"Wells inside the survey footprint: {', '.join(ov) if ov else 'none (survey and wells do not overlap in these coordinates)'}")
            except Exception: pass
            fig.update_xaxes(title="Easting (m)"); fig.update_yaxes(title="Northing (m)", scaleanchor="x"); fig.update_layout(height=430); b.plotly_chart(ui_plot(fig), width="stretch")
            for w in m.get("reader_warnings", []) or []: st.warning(w)
            _segy_map_panel(nm, r)
        elif k == "csv": st.write(f"{m.get('rows', 0):,} rows"); st.dataframe(pd.DataFrame(m.get("preview", [])), width="stretch"); st.json(m.get("dtypes", {}), expanded=False)
        elif k == "txt": st.code("\n".join(m.get("preview_lines", [])))
        else: st.json(m, expanded=False)
    with T[2]:
        h = pd.DataFrame(r.get("history", [])); st.dataframe(h, width="stretch", hide_index=True, column_config={"note": st.column_config.TextColumn("What changed", width="large")}) if len(h) else st.caption("No history.")
        vdir = RG.VERS; arch = sorted(f for f in os.listdir(vdir) if f.endswith("_" + nm)) if os.path.isdir(vdir) else []
        if arch: st.caption("Archived earlier versions: " + ", ".join(arch))
        st.markdown("**Update this file with a new version**"); nf = st.file_uploader("Replacement file", type=ACCEPT, key=f"rep_{nm}", help=tips.T["hub_update"])
        if nf and st.button("Upload as new version", key=f"repgo_{nm}", type="primary"):
            try: rec, act, dif = RG.register_upload(nf, name=nm); st.success(f"{ACT[act]} → v{rec['version']}: " + "; ".join(dif)); st.rerun() if act != "unchanged" else None
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
    with T[3]:
        st.markdown("**Use this file as**")
        for role, desc in RG.ROLES.get(r["kind"], []):
            on = st.checkbox(desc, role in r.get("use", []), key=f"role_{nm}_{role}", help=tips.T["role_" + role])
            if on != (role in r.get("use", [])): RG.set_use(nm, role, on); st.rerun()
        if not RG.ROLES.get(r["kind"]): st.caption("This file type has no automatic role; it is registered for inspection and download.")
        a = st.columns(4)
        if a[0].button("Re-scan", key=f"rs_{nm}"): RG.rescan(nm); st.rerun()
        if a[1].button("Compute SHA-256", key=f"sh_{nm}"):
            bar = st.progress(0.0); RG.set_sha(nm, RG.sha256_full(r["path"], bar.progress)); st.rerun()
        a[2].download_button("Metadata (JSON)", json.dumps(r, indent=1, default=str).encode(), f"{nm}.meta.json", "application/json", key=f"dj_{nm}")
        conf = a[3].checkbox("Confirm removal", key=f"cf_{nm}")
        if a[3].button("Remove", disabled=not conf, key=f"rm_{nm}"): RG.remove(nm, delete_file=st.session_state.get(f"delf_{nm}", False)); st.rerun()
        st.checkbox("Also delete the stored file (uploads/downloads only)", key=f"delf_{nm}")


def _wells_xy():
    try:
        from . import multiwell as M; W, H = M.load_bundle(C.DATA); return {n: (h["x_m"], h["y_m"]) for n, h in H.items()}
    except Exception: return {}
def _segy_map_panel(nm, r):
    """Find coordinates in non-standard header bytes, or enter a regular geometry for files without coordinates; saved to the registry and used by every model."""
    from . import segyhdr as SH; m = r.get("meta") or {}; cur = r.get("segy_map") or {}; ss = st.session_state; wx = _wells_xy(); ik = f"insp_{nm}_{r.get('fingerprint')}"
    with st.expander("SEG-Y header mapping: coordinates, inline/crossline, manual geometry", expanded=not m.get("coords_present")):
        if m.get("coords_present") and not cur: st.success("Coordinates were found in the standard header bytes (CDP_X/CDP_Y). No mapping is needed.")
        elif cur: st.info(f"Saved mapping in use: **{cur.get('mode')}**. {json.dumps({k: v for k, v in cur.items() if k != 'mode'})}")
        else: st.warning("CDP_X/CDP_Y are zero, so this volume cannot be placed against the wells. Inspect the trace headers to find the coordinates, or describe the geometry manually.")
        if st.button("Inspect trace headers (reads ~30,000 contiguous + 4,000 spread-out traces)", key=f"insp_btn_{nm}", help="Lists every 4-byte header position with its range, uniqueness and run structure, and proposes inline/crossline/X/Y bytes. Takes seconds even for a 5 GB file."):
            with st.spinner("Reading headers ..."):
                try: ss[ik] = SH.inspect(r["path"], wells_xy=list(wx.values()))
                except Exception as e: st.error(f"{type(e).__name__}: {e}")
        res = ss.get(ik); prop = (res or {}).get("proposal") or m.get("suggested_map") or {}
        if res:
            c = st.columns(4); ui.kpi(c[0], "Traces", f"{res['n_traces']:,}", f"{res['ns']} samples @ {res['dt_ms']} ms"); ui.kpi(c[1], "Traces per line", res["traces_per_line"] or "?", "from inline run length"); ui.kpi(c[2], "Proposal", res["proposal"]["confidence"], f"X byte {prop.get('x')} · Y byte {prop.get('y')}"); ui.kpi(c[3], "Scalar (byte 71)", res["proposal"]["scalar_value"], "0 = none")
            for n_ in res["notes"]: st.warning(n_)
            if prop.get("x_range"): st.caption(f"Proposed X {prop['x_range'][0]:,.0f}–{prop['x_range'][1]:,.0f} m, Y {prop['y_range'][0]:,.0f}–{prop['y_range'][1]:,.0f} m · wells inside the footprint: {prop.get('wells_inside', '?')} of {len(wx)}")
            T = res["table"]; T = T[(T.n_unique > 1)].drop(columns=["smooth"]).round(3); st.dataframe(T, width="stretch", hide_index=True, height=280)
        mode = st.radio("Geometry source", ["Header bytes", "Manual regular grid"], index=1 if (cur.get("mode") == "manual" or (not cur and not prop.get("x"))) else 0, horizontal=True, key=f"gm_{nm}", help="Header bytes: coordinates are stored in some header position. Manual: the volume has no usable coordinates; traces are assumed to be stored line after line on a regular grid.")
        if mode == "Header bytes":
            c = st.columns(5); g = lambda k, d: int(cur.get(k) or prop.get(k) or d or 0)
            il = c[0].number_input("Inline byte (0 = none)", 0, 237, g("il", 189), key=f"b_il_{nm}"); xl = c[1].number_input("Crossline byte (0 = none)", 0, 237, g("xl", 193), key=f"b_xl_{nm}")
            xb = c[2].number_input("X byte", 1, 237, g("x", 181), key=f"b_x_{nm}"); yb = c[3].number_input("Y byte", 1, 237, g("y", 185), key=f"b_y_{nm}"); sv = c[4].number_input("Scalar override (0 = from byte 71)", -10000, 10000, 0, key=f"b_sv_{nm}", help="SEG-Y scalar: negative n divides by |n|, positive multiplies. Set only if byte 71 is wrong.")
            mp = dict(mode="headers", il=int(il) or None, xl=int(xl) or None, x=int(xb), y=int(yb), scalar_byte=71, scalar_value=int(sv) or None)
        else:
            ntr = int((res or {}).get("n_traces") or m.get("traces") or 0); tpl = int((res or {}).get("traces_per_line") or cur.get("nxl") or 0) or 1000
            c = st.columns(4); nxl = c[0].number_input("Traces per line", 1, max(ntr, 1), tpl, key=f"m_nxl_{nm}", help="Number of traces in one line (the fastest-varying direction). 874,832 traces = lines × traces per line; try the factors of the trace count."); dx = c[1].number_input("Trace spacing (m)", 1.0, 500.0, float(cur.get("dx", 25.0)), key=f"m_dx_{nm}")
            dy = c[2].number_input("Line spacing (m)", 1.0, 500.0, float(cur.get("dy", 25.0)), key=f"m_dy_{nm}"); az = c[3].number_input("Line azimuth (° from north)", -360.0, 360.0, float(cur.get("az_deg", 90.0)), key=f"m_az_{nm}", help="Direction of increasing trace number within a line: 90 = eastward, 0 = northward.")
            c = st.columns(4); ss.setdefault(f"m_x0_{nm}", float(cur.get("x0", 460000.0))); ss.setdefault(f"m_y0_{nm}", float(cur.get("y0", 70000.0))); x0 = c[0].number_input("X of trace 0 (m)", key=f"m_x0_{nm}", step=1.0); y0 = c[1].number_input("Y of trace 0 (m)", key=f"m_y0_{nm}", step=1.0); sn = c[2].checkbox("Alternate direction on odd lines", bool(cur.get("snake", False)), key=f"m_sn_{nm}"); fl = c[2].checkbox("Lines step to the left of the heading (default: right)", bool(cur.get("flip", False)), key=f"m_fl_{nm}", help="With azimuth 90 (east), the default puts line 2 south of line 1; tick this to put it north.")
            if ntr: dv = [d for d in range(50, 4001) if ntr % d == 0]; st.caption("Divisors of the trace count that could be a line length: " + (", ".join(map(str, dv[:24])) or "none between 50 and 4000, so the file is probably not a complete regular grid: use the header bytes instead"))
            if ntr and nxl: c[3].caption(f"{ntr:,} traces → {ntr / nxl:,.2f} lines" + ("" if ntr % nxl == 0 else " (not an integer: check the value)"))
            with st.container(border=True):
                st.markdown("**Anchor to a well** (computes X, Y of trace 0 so that a chosen trace sits on a well)")
                c = st.columns(3); wn = c[0].selectbox("Well", list(wx) or ["—"], key=f"m_w_{nm}"); ti = c[1].number_input("Trace index at that well", 0, max(ntr - 1, 0), 0, key=f"m_ti_{nm}", help="0-based trace number whose location is the well head. Use the well tie (correlation vs. trace) to find it.")
                if wn in wx and c[2].button("Compute X0, Y0", key=f"m_anc_{nm}"):
                    X0, Y0, _, _ = SH.manual_coords(int(ti) + 1, int(nxl), 0.0, 0.0, dx, dy, az, 1, 1, sn, fl); ss[f"m_x0_{nm}"] = float(wx[wn][0] - X0[-1]); ss[f"m_y0_{nm}"] = float(wx[wn][1] - Y0[-1]); st.rerun()
            mp = dict(mode="manual", nxl=int(nxl), dx=float(dx), dy=float(dy), az_deg=float(az), x0=float(x0), y0=float(y0), snake=bool(sn), flip=bool(fl), il0=1, xl0=1)
        b = st.columns(3)
        if b[0].button("Preview footprint", key=f"pv_{nm}"):
            try:
                n_ = int(m.get("traces", 0)); idx = np.unique(np.linspace(0, n_ - 1, min(n_, 6000)).astype(int)); X, Y, IL, XL = SH.coords(r["path"], mp, idx)
                f = go.Figure(); f.add_scatter(x=X, y=Y, mode="markers", marker=dict(size=3, color=idx, colorscale="Viridis", colorbar=dict(title="trace #")), name="traces")
                f.add_scatter(x=[v[0] for v in wx.values()], y=[v[1] for v in wx.values()], mode="markers+text", text=list(wx), textposition="top center", marker=dict(size=11, color="#B42318", symbol="triangle-up"), name="wells")
                f.update_xaxes(title="Easting (m)"); f.update_yaxes(title="Northing (m)", scaleanchor="x"); f.update_layout(height=520); st.plotly_chart(ui_plot(f), width="stretch")
                ins = [n for n, (a, b_) in wx.items() if X.min() - 200 <= a <= X.max() + 200 and Y.min() - 200 <= b_ <= Y.max() + 200]; st.info(f"Footprint X {X.min():,.0f}–{X.max():,.0f}, Y {Y.min():,.0f}–{Y.max():,.0f} m. Wells inside: {', '.join(ins) if ins else 'none: the mapping or origin is probably wrong'}.")
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
        if b[1].button("Save mapping and re-scan", type="primary", key=f"sv_{nm}", help="Stored in the registry; the Reservoir model, base map and figure studio then use these coordinates."):
            try: RG.set_segy_map(nm, mp); st.success("Saved."); st.rerun()
            except Exception as e: st.error(f"{type(e).__name__}: {e}")
        if cur and b[2].button("Clear saved mapping", key=f"cl_{nm}"): RG.set_segy_map(nm, None); st.rerun()

def ui_plot(f):
    from . import style; return style.plotly_style(f)

def render():
    ui.header("Data hub", "Register · validate · version · assign roles — SEG-Y, LAS, PTH, XLSX, CSV, TXT up to " + I.human(C.MAX_BYTES), ("persistent registry", "versioned", "validated"))
    st.session_state["registry"] = RG.all_records(); RG.apply_roles(st.session_state); d = st.session_state["registry"]; _kpis(d)
    T = st.tabs(["① Register / update", "② Registered files", "③ File details", "④ Help"])
    with T[0]: _register_tab()
    d = RG.all_records(); st.session_state["registry"] = d
    with T[1]: _list_tab(d)
    with T[2]: _detail_tab(d)
    with T[3]: st.markdown(tips.HUB_HELP)
