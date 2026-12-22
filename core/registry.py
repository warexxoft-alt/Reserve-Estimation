"""Persistent, versioned file registry behind the Data hub.
A record describes one registered file: where it came from, a fast content fingerprint, a scan of its content, validation checks, the roles it is used for
(active seismic, extra well, ...), and a version history. Registering a file whose NAME already exists is an UPDATE: identical content is skipped, changed
content becomes a new version and the old copy of an uploaded file is kept under work/uploads/_versions. The registry is stored as work/registry.json
(atomic write), so it survives page reloads and restarts. Nothing here needs Streamlit."""
import os, json, time, hashlib, shutil, tempfile, threading, numpy as np, pandas as pd
from . import config as C, ingest as I

PATH = os.path.join(C.WORK, "registry.json"); VERS = os.path.join(C.WORK, "uploads", "_versions"); _LOCK = threading.Lock()
ROLES = {"segy": [("active_seismic", "Active seismic volume (Reservoir model, base map, workbench)")], "las": [("extra_well", "Extra well for multi-well and reservoir models")],
         "pth": [("deviation", "Deviation survey for the workbench well path")], "csv": [], "txt": [], "xlsx": [], "other": []}
HELP = {"las": "Well-log ASCII (LAS 1.2/2.0/3.0). Scanned with lasio: curves, depth range, null values.", "segy": "SEG-Y seismic. Headers are memory-mapped, so even multi-GB files are scanned quickly; nonstandard files use the tolerant reader.",
        "pth": "Well path / deviation survey (columns inferred as x, y, TWT or depth, MD).", "csv": "Delimited table; row count streamed in chunks, schema from a 2,000-row preview.", "xlsx": "Excel workbook; sheet names and sizes (read-only scan).",
        "txt": "Plain text (checkshots, coordinates, notes); first 60 lines are previewed.", "other": "Binary/archive/document (ROKDOC, RAR, HBK, PDF ...): registered and stored, not scanned.", "unknown": "Unrecognised extension: stored but not scanned."}

# ------------------------------------------------------------------ helpers
def now(): return time.strftime("%Y-%m-%d %H:%M:%S")
def fingerprint(path, block=8 * 1024 ** 2):
    """Fast content fingerprint: size + BLAKE2b of the first, middle and last 8 MB (exact for files <= 24 MB). Use sha256_full() for a cryptographic hash."""
    n = os.path.getsize(path); h = hashlib.blake2b(digest_size=16); h.update(str(n).encode())
    with open(path, "rb") as f:
        for off in sorted({0, max(0, n // 2 - block // 2), max(0, n - block)}): f.seek(off); h.update(f.read(block))
    return h.hexdigest()
def sha256_full(path, progress=None, chunk=I.C.CHUNK):
    h = hashlib.sha256(); n = os.path.getsize(path); done = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b); done += len(b)
            if progress: progress(done / max(n, 1))
    return h.hexdigest()
def clean(o):
    """Make a scan result JSON-safe (DataFrames -> records, numpy -> python, tuples -> lists)."""
    if isinstance(o, pd.DataFrame): return o.head(10).astype(object).where(o.head(10).notna(), None).to_dict("records")
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [clean(v) for v in o]
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o): return None
    return o

# ------------------------------------------------------------------ validation
def validate(rec):
    """Return (status, warnings, checks). checks = list of (name, ok, detail). status: ok | warning | error."""
    m = rec.get("meta") or {}; k = rec["kind"]; ch = []; add = lambda n, ok, d="": ch.append(dict(check=n, ok=bool(ok), detail=str(d)))
    add("File is not empty", rec["size"] > 0, I.human(rec["size"]))
    if rec.get("error"): add("Scan succeeded", False, rec["error"])
    elif k == "las":
        add("Has curves", len(m.get("curves", [])) > 0, f"{len(m.get('curves', []))} curves"); add("Depth range valid", m.get("stop", 0) > m.get("start", 1), f"{m.get('start')}–{m.get('stop')} {m.get('unit', '')}")
        add("Has samples", m.get("n", 0) > 10, f"{m.get('n')} samples"); nul = m.get("null_pct")
        if nul is not None: add("Null fraction below 95 % (logs usually start below surface)", nul < 95, f"{nul:.1f} % null")
        add("Well name present", m.get("well", "?") not in ("?", "", "None"), m.get("well"))
    elif k == "segy":
        add("Trace count > 0", m.get("traces", 0) > 0, f"{m.get('traces'):,} traces" if m.get("traces") else "0"); add("Sample interval plausible (0.25–16 ms)", 0.25 <= (m.get("dt_ms") or 0) <= 16, f"{m.get('dt_ms')} ms")
        sg = m.get("suggested_map") or {}; hint = (f" Header inspector suggests X byte {sg.get('x')}, Y byte {sg.get('y')}, inline {sg.get('il')}, crossline {sg.get('xl')} (open File details > SEG-Y header mapping)." if sg.get("x") else " No coordinates found in any header position: enter the geometry manually in File details > SEG-Y header mapping.") if sg else ""
        add("Coordinates available", m.get("coords_present"), ("from saved " + str(m.get("mapping_used")) + " mapping" if m.get("mapping_used") else "CDP_X/CDP_Y non-zero") if m.get("coords_present") else "CDP_X/CDP_Y are zero, so the volume cannot be placed against wells." + hint)
        add("Readable (strict reader or tolerant fallback)", True, "tolerant reader used: " + str((m.get("reader_warnings") or [""])[0])[:90] if m.get("tolerant_reader") else "inline/crossline sorted")
        add("Amplitudes non-zero", (m.get("amp_rms") or 0) > 0, f"rms {m.get('amp_rms')}")
    elif k == "csv": add("Has rows", m.get("rows", 0) > 0, f"{m.get('rows'):,} rows" if m.get("rows") else "0"); cols = m.get("columns", []); add("Unique column names", len(set(cols)) == len(cols), f"{len(cols)} columns")
    elif k == "xlsx": add("Has non-empty sheet", any(v[0] > 1 for v in m.get("sheets", {}).values()), str(m.get("sheets")))
    elif k == "pth": add("Has stations", m.get("stations", 0) > 1, f"{m.get('stations')} stations")
    elif k == "other": add("Stored (not scanned)", True, "binary / archive / document")
    elif k == "unknown": add("Recognised file type", False, "extension not supported")
    warn = [f"{c['check']}: {c['detail']}" for c in ch if not c["ok"]]; st = "error" if rec.get("error") or rec["size"] == 0 or k == "unknown" else ("warning" if warn else "ok"); return st, warn, ch
def summary(rec):
    """One-line human summary of what the file contains."""
    m = rec.get("meta") or {}; k = rec["kind"]
    if k == "las": return f"well {m.get('well')} · {m.get('n', 0):,} samples · {len(m.get('curves', []))} curves · {m.get('start')}–{m.get('stop')} {m.get('unit', '')}"
    if k == "segy": return f"{m.get('traces', 0):,} traces × {m.get('samples')} samples @ {m.get('dt_ms')} ms · IL {m.get('il_range')} · XL {m.get('xl_range')}"
    if k == "csv": return f"{m.get('rows', 0):,} rows × {len(m.get('columns', []))} columns"
    if k == "xlsx": return "sheets: " + ", ".join(f"{a} {b[0]}×{b[1]}" for a, b in (m.get("sheets") or {}).items())
    if k == "pth": return f"{m.get('stations')} stations · MD {m.get('md_ft')} ft"
    return rec.get("error") or I.human(rec["size"])
def diff(old, new):
    """Human-readable differences between two versions of a file."""
    out = []; a, b = old.get("meta") or {}, new.get("meta") or {}
    if old["size"] != new["size"]: out.append(f"size {I.human(old['size'])} → {I.human(new['size'])} ({new['size'] - old['size']:+,} B)")
    ca, cb = set(a.get("curves", [])), set(b.get("curves", []))
    if ca != cb: out.append(f"curves added: {sorted(cb - ca) or '—'}; removed: {sorted(ca - cb) or '—'}")
    for key, lab in (("start", "start depth"), ("stop", "stop depth"), ("traces", "trace count"), ("rows", "row count"), ("samples", "samples/trace"), ("dt_ms", "dt (ms)"), ("n", "samples")):
        if key in a and key in b and a[key] != b[key]: out.append(f"{lab}: {a[key]} → {b[key]}")
    if a.get("well") != b.get("well") and a.get("well"): out.append(f"well name: {a.get('well')} → {b.get('well')}")
    return out or (["content changed (hash differs) but the scanned metadata is identical"] if old.get("fingerprint") != new.get("fingerprint") else ["no change"])

# ------------------------------------------------------------------ registry
def _read():
    try: return json.load(open(PATH))
    except Exception: return {}
def _write(d):
    os.makedirs(os.path.dirname(PATH), exist_ok=True); fd, tmp = tempfile.mkstemp(dir=os.path.dirname(PATH), suffix=".tmp")
    with os.fdopen(fd, "w") as f: json.dump(d, f, indent=1, default=str)
    os.replace(tmp, PATH)
def all_records():
    """Records whose file still exists; those that vanished are flagged 'missing'."""
    d = _read()
    for r in d.values():
        if not os.path.exists(r["path"]): r["status"] = "missing"
    return d
def get(name): return _read().get(name)
def scan(path, source="path", name=None):
    """Scan a file on disk and return an unsaved record."""
    t0 = time.time(); size = os.path.getsize(path); I.check_size(size); k = I.kind_of(path)
    rec = dict(name=name or os.path.basename(path), path=os.path.abspath(path), kind=k, size=size, size_h=I.human(size), source=source, fingerprint=fingerprint(path), sha256=None)
    try:
        rec["meta"] = clean(dict(las=I.scan_las, pth=I.scan_pth, csv=I.scan_csv, txt=I.scan_txt, xlsx=I.scan_xlsx, segy=I.scan_segy).get(k, lambda q: {})(path))
        if k == "las" and size < 200 * 1024 ** 2:
            try: import lasio; df = lasio.read(path, ignore_header_errors=True).df(); rec["meta"]["null_pct"] = float(100 * df.isna().mean().mean())
            except Exception: pass
    except Exception as e: rec["error"] = f"{type(e).__name__}: {e}"
    rec["scan_s"] = round(time.time() - t0, 2); rec["status"], rec["warnings"], rec["checks"] = validate(rec); rec["summary"] = summary(rec); return rec
def register(path, source="path", name=None, replace_mode="auto"):
    """Add or update a file. Returns (record, action, differences) with action in {'added','unchanged','updated'}.
    replace_mode: 'auto' (update when the name exists), 'skip' (never update), 'new_name' (keep both: name gets a numeric suffix)."""
    new = scan(path, source, name)
    with _LOCK:
        d = _read(); nm = new["name"]
        if nm in d and replace_mode == "new_name":
            i = 2; base, ext = os.path.splitext(nm)
            while f"{base}_{i}{ext}" in d: i += 1
            nm = new["name"] = f"{base}_{i}{ext}"
        old = d.get(nm)
        for o in d.values():     # identical content registered under another name?
            if o["fingerprint"] == new["fingerprint"] and o["name"] != nm and o["size"] == new["size"]: new.setdefault("warnings", []).append(f"identical content to '{o['name']}'")
        if old is None:
            new.update(id=hashlib.md5(nm.encode()).hexdigest()[:8], added=now(), updated=now(), version=1, use=[], history=[dict(version=1, at=now(), size=new["size"], fingerprint=new["fingerprint"], summary=new["summary"], note="registered")])
            d[nm] = new; _write(d); return new, "added", []
        if old["fingerprint"] == new["fingerprint"] and old["size"] == new["size"]:
            old["updated"] = now(); d[nm] = old; _write(d); return old, "unchanged", ["identical content: nothing to update"]
        if replace_mode == "skip": return old, "unchanged", ["name exists; skipped by choice"]
        if old["source"] == "upload" and os.path.exists(old["path"]) and os.path.abspath(old["path"]) == new["path"]:
            pass   # the new bytes already overwrote the old file (same upload folder); older content cannot be recovered
        elif old["source"] == "upload" and os.path.exists(old["path"]):
            os.makedirs(VERS, exist_ok=True); shutil.copy2(old["path"], os.path.join(VERS, f"{old['version']:03d}_{nm}"))
        df_ = diff(old, new); ver = old["version"] + 1; new.update(id=old["id"], added=old["added"], updated=now(), version=ver, use=old.get("use", []), segy_map=old.get("segy_map"),
              history=old["history"] + [dict(version=ver, at=now(), size=new["size"], fingerprint=new["fingerprint"], summary=new["summary"], note="; ".join(df_)[:400])])
        d[nm] = new; _write(d); return new, "updated", df_
def register_upload(fileobj, name=None, replace_mode="auto"):
    """Stream an uploaded object to work/uploads and register it. The new bytes go to a temporary name first so the previous version can be archived."""
    dest = os.path.join(C.WORK, "uploads"); os.makedirs(dest, exist_ok=True); name = os.path.basename(name or getattr(fileobj, "name", "upload.bin"))
    tmp = I.save_stream(fileobj, dest, name + ".incoming"); final = os.path.join(dest, name); old = get(name)
    if old and old["source"] == "upload" and os.path.exists(final) and fingerprint(tmp) != old["fingerprint"] and replace_mode != "new_name":
        os.makedirs(VERS, exist_ok=True); shutil.copy2(final, os.path.join(VERS, f"{old['version']:03d}_{name}"))
    if replace_mode == "new_name" and old:
        base, ext = os.path.splitext(name); i = 2
        while get(f"{base}_{i}{ext}") or os.path.exists(os.path.join(dest, f"{base}_{i}{ext}")): i += 1
        name = f"{base}_{i}{ext}"; final = os.path.join(dest, name)
    os.replace(tmp, final); return register(final, "upload", name, replace_mode)
def rescan(name):
    old = get(name)
    if not old: raise KeyError(name)
    new = scan(old["path"], old["source"], name)
    with _LOCK:
        d = _read(); keep = {k: old[k] for k in ("id", "added", "version", "use", "history") if k in old}; keep.update({k: old[k] for k in ("segy_map",) if k in old}); new.update(keep, updated=now(), sha256=old.get("sha256")); new["history"] = old["history"] + [dict(version=old["version"], at=now(), size=new["size"], fingerprint=new["fingerprint"], summary=new["summary"], note="re-scanned")]
        d[name] = new; _write(d)
    return new
def remove(name, delete_file=False):
    with _LOCK:
        d = _read(); r = d.pop(name, None); _write(d)
    if r and delete_file and r["source"] in ("upload", "download") and os.path.exists(r["path"]): os.remove(r["path"])
    return r
def set_use(name, role, on=True):
    with _LOCK:
        d = _read(); r = d[name]; u = set(r.get("use", []))
        if role in ("active_seismic", "deviation"):       # exclusive roles: only one file at a time
            for o in d.values():
                if role in o.get("use", []): o["use"] = [x for x in o["use"] if x != role]
        (u.add if on else u.discard)(role); r["use"] = sorted(u); _write(d)
def segy_map_for(path):
    """Saved header mapping of the registered SEG-Y whose path is `path` (None if none)."""
    ap = os.path.abspath(path)
    for r in _read().values():
        if os.path.abspath(r.get("path", "")) == ap and r.get("segy_map"): return r["segy_map"]
    return None
def set_segy_map(name, mapping):
    """Store (or clear with None) the header mapping / manual geometry of a registered SEG-Y and re-scan it so validation and footprint update."""
    with _LOCK: d = _read(); d[name]["segy_map"] = mapping; _write(d)
    return rescan(name)
def set_sha(name, sha):
    with _LOCK: d = _read(); d[name]["sha256"] = sha; _write(d)
def roles_state():
    """{'active_segy': path|None, 'extra_lqc': [paths], 'deviation': path|None} from the stored roles."""
    d = _read(); seg = next((r["path"] for r in d.values() if "active_seismic" in r.get("use", []) and os.path.exists(r["path"])), None)
    dev = next((r["path"] for r in d.values() if "deviation" in r.get("use", []) and os.path.exists(r["path"])), None)
    return dict(active_segy=seg, extra_lqc=sorted(r["path"] for r in d.values() if "extra_well" in r.get("use", []) and os.path.exists(r["path"])), deviation=dev)
def apply_roles(ss):
    """Push the stored roles into st.session_state under the keys the rest of the app already reads."""
    s = roles_state(); ss["active_segy"] = s["active_segy"]; ss["extra_lqc"] = s["extra_lqc"]; ss["deviation_path"] = s["deviation"]; return s
def table(d=None):
    d = all_records() if d is None else d
    return pd.DataFrame([dict(name=r["name"], v=r.get("version", 1), kind=r["kind"], size=r["size_h"], status=r.get("status"), source=r.get("source"), use=", ".join(r.get("use", [])) or "—", updated=r.get("updated"), summary=r.get("summary", "")) for r in d.values()])
