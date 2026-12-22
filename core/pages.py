"""Overview and account pages."""
import os, glob, json, pandas as pd, streamlit as st
from . import config as C, ui, auth

def home():
    s = auth.current(); ui.header("Operations overview", f"Welcome, {s['name']}. Choose a workspace in the left navigation.", (s["role"].upper(), "v7"))
    lib = os.path.join(C.ROOT, "results5", "library_audit.csv"); n_ok = n_all = None
    if os.path.exists(lib): a = pd.read_csv(lib); n_ok, n_all = int((a.status == "OK").sum()), len(a)
    logs = glob.glob(os.path.join(C.DATA, "**", "*.las"), recursive=True); segy = glob.glob(os.path.join(C.DATA, "**", "*.sg*y"), recursive=True)
    c = st.columns(4)
    ui.kpi(c[0], "Well log files", len(logs), "LAS in data/"); ui.kpi(c[1], "SEG-Y files", len(segy), "registered in data/")
    ui.kpi(c[2], "Libraries verified", f"{n_ok}/{n_all}" if n_all else "run test", "tests/test_libs.py"); ui.kpi(c[3], "Upload limit", f"{C.MAX_BYTES / 2**30:.0f} GB", "SOKU_MAX_GB to change")
    st.markdown("### Workspaces")
    a, b, c3 = st.columns(3)
    with a: st.markdown("**Subsurface**\n\n- *Well & rock-physics workbench*: QC, petrophysics, ML benchmark with spatially blocked validation, significance tests, uncertainty, geostatistics, Data hub, Soku reservoir model.\n- *Reservoir visualisation studio*: 2D to 9D property views, PyVista / VTK / VTP.")
    with b: st.markdown("**Monitoring**\n\n- *Live data*: simulated, URL-polling, folder-watch or MQTT streams, despiking, anomaly flags, online prediction.\n- *Satellite & contaminants*: Sentinel-2 scenes (STAC), spectral indices, anomaly mapping, contaminant-type screening, plume forecast.")
    with c3: st.markdown("**Administration**\n\n- *Account*: password change, sign out.\n- *Users & audit* (admin): roles, lock/unlock, audit trail.")
    ui.note("<b>Reading guide.</b> Results derived from the four Soku wells are screening-level: seismic is synthetic unless a real SEG-Y is registered, the horizontal variogram range is assumed, the coordinate system is unknown, and the 'volume index' is not a reserve estimate. Contaminant types are knowledge-based hypotheses that need laboratory confirmation. Every page states its own limits.")
    st.markdown("### Data and model status")
    rows = []
    for nm, path in (("Reservoir model outputs", os.path.join(C.ROOT, "results5", "summary.json")), ("Library audit", lib), ("Soku-13 well log (DTS)", os.path.join(C.DATA, "Soku_13las.las"))):
        rows.append(dict(item=nm, status="available" if os.path.exists(path) else "not found"))
    st.dataframe(rows, hide_index=True, width="stretch")

def account():
    s = auth.current(); ui.header("Account", "Profile, password and session")
    st.write(f"**User:** {s['user']}  |  **Role:** {s['role']}  |  **Idle timeout:** {auth.IDLE_S // 60} min")
    if s["user"] in auth.load_users():
        with st.form("pw"):
            old = st.text_input("Current password", type="password"); n1 = st.text_input("New password", type="password"); n2 = st.text_input("Repeat new password", type="password")
            if st.form_submit_button("Change password"):
                ok, _ = auth.authenticate(s["user"], old)
                if not ok: st.error("Current password is wrong.")
                elif n1 != n2: st.error("New passwords do not match.")
                else:
                    try: auth.set_password(s["user"], n1, s["user"]); st.success("Password changed.")
                    except ValueError as e: st.error(str(e))
    else: st.caption("Signed in through SSO: manage the password at your identity provider.")
    if st.button("Sign out"): auth.sign_out(); st.rerun()

def diagnostics():
    """Runs each risky component in its own process and reports pass / crash (exit code, hint, stderr). Safe: a crash only ends that probe."""
    from . import isolate as iso, jobs
    ui.header("System diagnostics", "Find out which component fails on this machine", ("isolated probes",))
    if not auth.can("analyst"): st.warning("Analyst or administrator role required."); return
    st.markdown("Each probe runs in a **separate Python process**. If a native library crashes there (segmentation fault, access violation, OpenMP abort, out of memory), only that probe fails and the table shows the exit code and a likely cause.")
    sel = st.multiselect("Probes", [n for n, _ in jobs.PROBES], default=[n for n, _ in jobs.PROBES if "U-Net" not in n])
    if st.button("Run diagnostics", type="primary"):
        rows = []; prog = st.progress(0.0)
        for i, (name, fn) in enumerate(jobs.PROBES):
            if name not in sel: continue
            t = __import__("time").time()
            try: res = iso.call(f"core.jobs:{fn}", timeout=900); st_, det_ = "PASS", (res if isinstance(res, str) else str(res))
            except iso.WorkerCrash as e: st_, det_ = "CRASH", f"exit {e.code}. {e.hint}\n{e.stderr[-600:]}"
            except iso.WorkerError as e: st_, det_ = "ERROR", str(e)[-600:]
            except Exception as e: st_, det_ = "ERROR", f"{type(e).__name__}: {e}"
            rows.append(dict(probe=name, status=st_, seconds=round(__import__("time").time() - t, 1), detail=det_)); prog.progress((i + 1) / len(jobs.PROBES))
        st.session_state["diag"] = rows
    rows = st.session_state.get("diag")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"detail": st.column_config.TextColumn(width="large")})
        bad = [r for r in rows if r["status"] != "PASS"]; st.success("All selected probes passed.") if not bad else st.error(f"{len(bad)} probe(s) failed. Send the table (or `data/crash.log`) when reporting a problem.")
        st.download_button("Download diagnostics (CSV)", pd.DataFrame(rows).to_csv(index=False).encode(), "soku_diagnostics.csv")
    log = os.path.join(C.WORK, "crash.log")
    with st.expander("Crash log of the main app process (faulthandler)"):
        st.code(open(log, errors="replace").read()[-4000:] if os.path.exists(log) else "No native crash recorded.")
