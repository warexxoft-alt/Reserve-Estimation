"""Local authentication for the Streamlit app.

* Users live in data/users.json (PBKDF2-HMAC-SHA256, 600 000 iterations, per-user random salt). No default password: the first
  visit shows a "create administrator" screen.
* Roles: admin (manage users + everything), analyst (run models, ingest data, live/satellite), viewer (read-only pages).
* Brute-force protection: 5 failed attempts lock the account for 15 minutes. Idle sessions expire after SOKU_IDLE_MIN (default 30).
* Every sign-in, failure, sign-out and admin action is appended to data/audit.log (JSON lines).
* Optional single sign-on: if .streamlit/secrets.toml has an [auth] section (OpenID Connect), a "Sign in with SSO" button
  appears (Streamlit st.login). SSO users get the role set in SOKU_SSO_ROLE (default viewer).
* Set SOKU_AUTH=off to disable the gate (development only).

Limits: this protects the application layer on one host. For internet exposure use HTTPS (reverse proxy) and, for teams, SSO."""
import hashlib, hmac, json, os, secrets, time, re
from datetime import datetime, timezone
import streamlit as st
from . import config as C

USERS = os.path.join(C.DATA, "users.json"); AUDIT = os.path.join(C.DATA, "audit.log")
ITER = 600_000; MAX_FAIL = 5; LOCK_S = 15 * 60; ROLES = ("admin", "analyst", "viewer")
IDLE_S = int(float(os.environ.get("SOKU_IDLE_MIN", "30")) * 60)

def _now(): return datetime.now(timezone.utc).isoformat(timespec="seconds")
def audit(event, user="-", **kw):
    try:
        os.makedirs(os.path.dirname(AUDIT), exist_ok=True)
        with open(AUDIT, "a", encoding="utf-8") as fh: fh.write(json.dumps(dict(t=_now(), event=event, user=user, **kw)) + "\n")
    except OSError: pass
def hash_pw(pw, salt=None, iters=ITER):
    salt = salt or secrets.token_bytes(16); h = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, iters); return dict(salt=salt.hex(), hash=h.hex(), iters=iters)
def verify_pw(pw, rec):
    h = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(rec["salt"]), int(rec["iters"])); return hmac.compare_digest(h.hex(), rec["hash"])
def load_users():
    try:
        with open(USERS, encoding="utf-8") as fh: return json.load(fh)
    except (OSError, ValueError): return {}
def save_users(u):
    os.makedirs(os.path.dirname(USERS), exist_ok=True); tmp = USERS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh: json.dump(u, fh, indent=1)
    os.replace(tmp, USERS)
    try: os.chmod(USERS, 0o600)
    except OSError: pass
def password_problem(pw):
    if len(pw) < 10: return "Use at least 10 characters."
    if not (re.search(r"[A-Za-z]", pw) and re.search(r"\d", pw)): return "Use letters and at least one digit."
    return None
def add_user(name, pw, role="analyst", full_name="", by="-"):
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", name): raise ValueError("User name: 3-32 characters a-z 0-9 . _ -")
    if role not in ROLES: raise ValueError("Unknown role")
    p = password_problem(pw)
    if p: raise ValueError(p)
    u = load_users()
    if name in u: raise ValueError("User already exists")
    u[name] = dict(pw=hash_pw(pw), role=role, full_name=full_name.strip(), created=_now(), fails=0, locked_until=0, active=True); save_users(u); audit("user_created", by, target=name, role=role)
def set_password(name, pw, by="-"):
    p = password_problem(pw)
    if p: raise ValueError(p)
    u = load_users(); u[name]["pw"] = hash_pw(pw); u[name]["fails"] = 0; u[name]["locked_until"] = 0; save_users(u); audit("password_changed", by, target=name)
def authenticate(name, pw):
    """Return (ok, message). Constant-time compare; failures are counted and the account is locked after MAX_FAIL."""
    name = (name or "").strip().lower(); u = load_users(); rec = u.get(name)
    if rec is None or not rec.get("active", True):
        hash_pw(pw or "x"); audit("login_failed", name, reason="unknown_or_disabled"); return False, "Invalid user name or password."
    if rec.get("locked_until", 0) > time.time(): audit("login_blocked", name); return False, f"Account locked. Try again in {int((rec['locked_until'] - time.time()) // 60) + 1} min."
    if verify_pw(pw or "", rec["pw"]):
        rec["fails"] = 0; rec["locked_until"] = 0; rec["last_login"] = _now(); save_users(u); audit("login_ok", name); return True, ""
    rec["fails"] = rec.get("fails", 0) + 1
    if rec["fails"] >= MAX_FAIL: rec["locked_until"] = time.time() + LOCK_S; rec["fails"] = 0; audit("account_locked", name)
    save_users(u); audit("login_failed", name, reason="bad_password"); return False, "Invalid user name or password."

# ---------------------------------------------------------------- Streamlit session helpers
def current():
    """dict(user, role, name) of the signed-in user or None. Expires after the idle timeout."""
    s = st.session_state.get("auth")
    if not s: return None
    if time.time() - s["seen"] > IDLE_S: st.session_state.pop("auth", None); audit("session_expired", s["user"]); st.session_state["auth_notice"] = "Session expired after inactivity. Please sign in again."; return None
    s["seen"] = time.time(); return s
def can(role_needed):
    s = current(); order = {r: i for i, r in enumerate(("viewer", "analyst", "admin"))}
    return bool(s) and order[s["role"]] >= order[role_needed]
def sign_out():
    s = st.session_state.pop("auth", None)
    if s: audit("logout", s["user"])
    for k in list(st.session_state.keys()):
        if k not in ("auth_notice",): st.session_state.pop(k, None)
def _sso_available():
    try: return "auth" in st.secrets and hasattr(st, "login")
    except Exception: return False
def gate():
    """Render the sign-in / first-run screen and stop the script until authenticated. Returns the session dict when signed in."""
    if os.environ.get("SOKU_AUTH", "on").lower() == "off":
        st.session_state["auth"] = dict(user="dev", role="admin", name="Developer (auth off)", seen=time.time()); return st.session_state["auth"]
    s = current()
    if s: return s
    if _sso_available() and getattr(getattr(st, "user", None), "is_logged_in", False):
        em = st.user.get("email", "sso-user"); st.session_state["auth"] = dict(user=em, role=os.environ.get("SOKU_SSO_ROLE", "viewer"), name=st.user.get("name", em), seen=time.time()); audit("login_ok_sso", em); st.rerun()
    from . import ui
    ui.login_css(); users = load_users(); _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        ui.login_header()
        if st.session_state.get("auth_notice"): st.info(st.session_state.pop("auth_notice"))
        if not users:
            st.markdown("##### First run: create the administrator account")
            st.caption("There is no default password. Choose your own; it is stored only as a salted PBKDF2 hash on this machine.")
            with st.form("first_run"):
                nm = st.text_input("User name", value="admin"); fn = st.text_input("Full name"); p1 = st.text_input("Password", type="password"); p2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create administrator", type="primary", width="stretch"):
                    try:
                        if p1 != p2: raise ValueError("Passwords do not match.")
                        add_user(nm, p1, "admin", fn, by="first_run"); st.success("Administrator created. Sign in below."); st.rerun()
                    except ValueError as e: st.error(str(e))
        else:
            with st.form("login"):
                nm = st.text_input("User name", autocomplete="username"); pw = st.text_input("Password", type="password", autocomplete="current-password")
                if st.form_submit_button("Sign in", type="primary", width="stretch"):
                    ok, msg = authenticate(nm, pw)
                    if ok: rec = load_users()[nm.strip().lower()]; st.session_state["auth"] = dict(user=nm.strip().lower(), role=rec["role"], name=rec.get("full_name") or nm, seen=time.time()); st.rerun()
                    else: st.error(msg)
            if _sso_available() and st.button("Sign in with SSO", width="stretch"): st.login()
        ui.login_footer()
    st.stop()
    return None

def admin_page():
    """User management (admin only): list, create, change role, disable, reset password, view audit log."""
    s = current()
    if not s or s["role"] != "admin": st.error("Administrator rights required."); return
    u = load_users(); st.subheader("Users")
    st.dataframe([dict(user=k, role=v["role"], name=v.get("full_name", ""), active=v.get("active", True), last_login=v.get("last_login", ""), locked=v.get("locked_until", 0) > time.time()) for k, v in u.items()], width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1, st.form("add_user"):
        st.markdown("**Add user**"); nm = st.text_input("User name"); fn = st.text_input("Full name"); rl = st.selectbox("Role", ROLES, index=1); pw = st.text_input("Initial password", type="password")
        if st.form_submit_button("Create user"):
            try: add_user(nm, pw, rl, fn, by=s["user"]); st.success("Created"); st.rerun()
            except ValueError as e: st.error(str(e))
    with c2, st.form("edit_user"):
        st.markdown("**Edit user**"); tg = st.selectbox("User", list(u)); act = st.selectbox("Action", ["Set role: admin", "Set role: analyst", "Set role: viewer", "Disable", "Enable", "Unlock", "Reset password"]); pw = st.text_input("New password (reset only)", type="password")
        if st.form_submit_button("Apply"):
            try:
                if act == "Reset password": set_password(tg, pw, s["user"])
                else:
                    uu = load_users()
                    if act.startswith("Set role"): uu[tg]["role"] = act.split(": ")[1]
                    elif act == "Disable":
                        if tg == s["user"]: raise ValueError("You cannot disable yourself.")
                        uu[tg]["active"] = False
                    elif act == "Enable": uu[tg]["active"] = True
                    else: uu[tg]["locked_until"] = 0; uu[tg]["fails"] = 0
                    if not any(v["role"] == "admin" and v.get("active", True) for v in uu.values()): raise ValueError("At least one active administrator is required.")
                    save_users(uu); audit("user_edited", s["user"], target=tg, action=act)
                st.success("Done"); st.rerun()
            except (ValueError, KeyError) as e: st.error(str(e))
    st.subheader("Audit log (latest 200)")
    try:
        with open(AUDIT, encoding="utf-8") as fh: rows = [json.loads(l) for l in fh.readlines()[-200:]][::-1]
        st.dataframe(rows, width="stretch", hide_index=True)
    except OSError: st.caption("No events yet.")
