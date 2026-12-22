"""Real-time data collection and processing.

Sources (all expose .poll() -> DataFrame of NEW rows since the last call; the Streamlit page calls poll() on a timer):
  SimulatedWell  synthetic drilling / logging stream (labelled SYNTHETIC) for demos and tests
  HttpPoll       GET a URL returning JSON (list of records or {"data":[...]}) or CSV; optional bearer token (kept in memory only)
  FolderWatch    new rows appended to a CSV (or new CSV files) in a folder, e.g. an acquisition system's export folder
  MqttSource     MQTT topic subscription (needs paho-mqtt; messages are JSON objects)
Processing (StreamProcessor): column mapping, physical-range QC, Hampel despiking, EWMA smoothing, rolling robust z-score
anomaly flags, and optional online prediction with any fitted sklearn-style model.
Limits: polling, not a message bus; the buffer is in memory (bounded); for production telemetry use a broker (MQTT/Kafka) and a historian."""
import io, os, time, json, threading, queue
import numpy as np, pandas as pd

class Source:
    name = "source"; synthetic = False
    def poll(self): raise NotImplementedError
    def close(self): pass

class SimulatedWell(Source):
    name = "Simulated well stream"; synthetic = True
    def __init__(self, depth0=12000.0, rate_ft_per_poll=3.0, seed=0, spike_p=0.03, rows_per_poll=3):
        self.d = depth0; self.rate = rate_ft_per_poll; self.rng = np.random.default_rng(seed); self.sp = spike_p; self.n = rows_per_poll; self.t = time.time()
    def poll(self):
        rows = []
        for _ in range(self.n):
            self.d += self.rate / self.n; z = self.d; lith = np.sin(z / 37.0) + 0.5 * np.sin(z / 11.0)
            gr = 70 + 30 * lith + self.rng.normal(0, 4); rhob = 2.35 - 0.10 * lith + self.rng.normal(0, .02); dtc = 95 - 12 * lith + self.rng.normal(0, 1.5) - 0.0015 * (z - 12000)
            tnph = 0.22 + 0.08 * lith + self.rng.normal(0, .01); rt = 10 ** (0.9 - 0.5 * lith + self.rng.normal(0, .08))
            r = dict(time=pd.Timestamp.utcnow().tz_localize(None), DEPT=z, GR=gr, RHOB=rhob, DTC=dtc, TNPH=tnph, RT=rt)
            if self.rng.random() < self.sp: r[self.rng.choice(["GR", "RHOB", "DTC"])] *= self.rng.choice([0.2, 2.5])
            rows.append(r)
        return pd.DataFrame(rows)

class HttpPoll(Source):
    name = "HTTP polling"
    def __init__(self, url, token=None, timeout=15, time_col=None):
        if not url.lower().startswith(("http://", "https://")): raise ValueError("URL must start with http:// or https://")
        self.url, self.token, self.timeout, self.time_col = url, token, timeout, time_col; self.seen = 0; self.last_key = None
    def poll(self):
        import requests
        h = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = requests.get(self.url, headers=h, timeout=self.timeout); r.raise_for_status(); ct = r.headers.get("content-type", "")
        if "json" in ct or r.text.lstrip()[:1] in "[{":
            j = r.json(); j = j.get("data", j.get("records", j)) if isinstance(j, dict) else j; df = pd.json_normalize(j) if isinstance(j, list) else pd.json_normalize([j])
        else: df = pd.read_csv(io.StringIO(r.text))
        if df.empty: return df
        if self.time_col and self.time_col in df: df["time"] = pd.to_datetime(df[self.time_col], errors="coerce")
        elif "time" not in df: df["time"] = pd.Timestamp.utcnow().tz_localize(None)
        new = df.iloc[self.seen:] if len(df) >= self.seen else df  # endpoint returns a growing table
        self.seen = len(df) if len(df) >= self.seen else self.seen + len(df)
        return new.reset_index(drop=True)

class FolderWatch(Source):
    name = "Folder watch"
    def __init__(self, folder, pattern=".csv"):
        self.folder, self.pattern = folder, pattern; self.pos = {}
        os.makedirs(folder, exist_ok=True)
    def poll(self):
        out = []
        for fn in sorted(os.listdir(self.folder)):
            if not fn.lower().endswith(self.pattern): continue
            p = os.path.join(self.folder, fn); size = os.path.getsize(p); start = self.pos.get(p, 0)
            if size <= start: continue
            with open(p, "rb") as fh: fh.seek(0); head = fh.readline().decode("utf-8", "ignore"); fh.seek(start if start else 0); chunk = fh.read().decode("utf-8", "ignore")
            self.pos[p] = size - (len(chunk) - len(chunk.rsplit("\n", 1)[0]) - 1 if not chunk.endswith("\n") else 0)  # only consume complete lines
            body = chunk if chunk.endswith("\n") else chunk.rsplit("\n", 1)[0] + "\n"
            if start: body = head + body
            elif not body.startswith(head): body = head + body
            try: df = pd.read_csv(io.StringIO(body))
            except Exception: continue
            if "time" not in df: df["time"] = pd.Timestamp.utcnow().tz_localize(None)
            out.append(df)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

class MqttSource(Source):
    name = "MQTT"
    def __init__(self, host, topic, port=1883, user=None, password=None):
        import paho.mqtt.client as mqtt
        self.q = queue.Queue(); self.err = None
        try: self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except Exception: self.c = mqtt.Client()
        if user: self.c.username_pw_set(user, password)
        def on_msg(c, u, m):
            try: self.q.put(json.loads(m.payload.decode("utf-8")))
            except Exception as e: self.err = str(e)
        self.c.on_message = on_msg
        self.c.on_connect = lambda c, u, f, rc, *a: c.subscribe(topic)
        self.c.connect(host, port, 30); self.c.loop_start()
    def poll(self):
        rows = []
        while not self.q.empty(): rows.append(self.q.get())
        df = pd.DataFrame(rows)
        if not df.empty and "time" not in df: df["time"] = pd.Timestamp.utcnow().tz_localize(None)
        return df
    def close(self):
        try: self.c.loop_stop(); self.c.disconnect()
        except Exception: pass

# ------------------------------------------------------------------ processing
RANGES = dict(GR=(0, 400), RHOB=(1.0, 3.2), DTC=(30, 250), DTS=(50, 500), TNPH=(-0.1, 1.0), RT=(0.01, 1e5), DEPT=(0, 40000))
def hampel(x, k=7, n_sigmas=3.5):
    """Hampel filter on a 1-D array: replaces points further than n*1.4826*MAD from the rolling median. Returns (filtered, flags)."""
    s = pd.Series(np.asarray(x, float)); med = s.rolling(2 * k + 1, center=True, min_periods=3).median(); mad = (s - med).abs().rolling(2 * k + 1, center=True, min_periods=3).median()
    bad = ((s - med).abs() > n_sigmas * 1.4826 * mad.replace(0, np.nan)).fillna(False).values; y = s.values.copy(); y[bad] = med.values[bad]; return y, bad
def rolling_z(x, w=60):
    s = pd.Series(np.asarray(x, float)); med = s.rolling(w, min_periods=10).median(); mad = (s - med).abs().rolling(w, min_periods=10).median() * 1.4826
    return ((s - med) / mad.replace(0, np.nan)).values

class StreamProcessor:
    def __init__(self, colmap=None, max_rows=20000, ewma_span=5, hampel_k=7, z_thresh=5.0, model=None, features=None, target="DTS_pred"):
        self.map = colmap or {}; self.max = max_rows; self.span = ewma_span; self.k = hampel_k; self.zt = z_thresh; self.model = model; self.features = features; self.target = target
        self.raw = pd.DataFrame(); self.n_total = 0; self.n_qc_flag = 0
    def ingest(self, df):
        if df is None or df.empty: return 0
        df = df.rename(columns=self.map).copy()
        for c in df.columns:
            if c != "time" and df[c].dtype == object: df[c] = pd.to_numeric(df[c], errors="coerce")
        self.raw = pd.concat([self.raw, df], ignore_index=True).tail(self.max).reset_index(drop=True); self.n_total += len(df); return len(df)
    def processed(self):
        d = self.raw.copy()
        if d.empty: return d
        num = [c for c in d.columns if c not in ("time", "DEPT", "MD") and pd.api.types.is_numeric_dtype(d[c]) and not c.endswith("_pred")]; flags = pd.DataFrame(index=d.index)
        for c in num:
            lo, hi = RANGES.get(c, (-np.inf, np.inf)); oor = (d[c] < lo) | (d[c] > hi); d.loc[oor, c] = np.nan
            y, spk = hampel(d[c].interpolate(limit_direction="both").values, self.k, self.zt); d[c + "_clean"] = pd.Series(y).ewm(span=self.span, adjust=False).mean().values
            flags[c] = oor.values | spk  # out of physical range, or Hampel spike
        d["qc_flag"] = flags.any(axis=1).values if len(num) else False; self.n_qc_flag = int(d["qc_flag"].sum())
        if self.model is not None and self.features and all(f + "_clean" in d or f in d for f in self.features):
            X = np.column_stack([d[f + "_clean"] if f + "_clean" in d else d[f] for f in self.features]); ok = np.isfinite(X).all(1); p = np.full(len(d), np.nan)
            if ok.any(): p[ok] = self.model.predict(X[ok])
            d[self.target] = p
        return d
    def stats(self):
        d = self.processed(); return dict(rows_total=self.n_total, rows_buffer=len(self.raw), qc_flagged=self.n_qc_flag, flag_rate=(self.n_qc_flag / len(d)) if len(d) else 0.0)

def soku13_task_a_model(seed=0):
    """Fit the Task A shear-slowness model (DTC, GR, TNPH, RHOB, log10 RT -> DTS) on the bundled Soku-13 log. Returns (model, features, n)."""
    from sklearn.ensemble import ExtraTreesRegressor
    from . import io as cio, config as C
    p = os.path.join(C.DATA, "Soku_13las.las")
    if not os.path.exists(p): return None, None, 0
    df, _ = cio.read_las(p); cols = {c.upper(): c for c in df.columns}
    need = [("DTC", ["DTC_JN", "DTC"]), ("GR", ["GR_JN", "GR"]), ("TNPH", ["TNPH"]), ("RHOB", ["RHOB"]), ("RT", ["P34H", "P28H", "A34H", "RT"]), ("DTS", ["DTS_JN", "DTS"])]; m = {}
    for k, alts in need:
        for a in alts:
            if a.upper() in cols: m[k] = cols[a.upper()]; break
    if len(m) < 6: return None, None, 0
    X = pd.DataFrame({"DTC": df[m["DTC"]], "GR": df[m["GR"]], "TNPH": df[m["TNPH"]], "RHOB": df[m["RHOB"]], "RT": df[m["RT"]]}); y = df[m["DTS"]]
    X["RT"] = np.log10(X["RT"].where(X["RT"] < 1000).clip(lower=0.1))  # same rule as petro.enrich + workbench (log10 RT, RT<1000 ohm.m)
    ok = X.notna().all(1) & y.notna(); mdl = ExtraTreesRegressor(200, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(X[ok].values, y[ok].values); return mdl, list(X.columns), int(ok.sum())
