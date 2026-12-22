"""Tolerant SEG-Y reader (pure numpy, memory-mapped) used when segyio refuses a file with
"trace count inconsistent with file size / trace lengths possibly non-uniform".

Handles: trailing bytes or a truncated last trace (partial trace dropped), wrong/zero binary-header sample count,
wrong extended-textual-header count (several candidates are tried), and genuinely variable-length traces (headers walked).
Exposes the small subset of the segyio API used by this project: tracecount, samples, format, endian, trace[i],
header[i][field], attributes(field)[:], mmap().  Fields are 1-based byte positions (same numbers as segyio.TraceField)."""
import os, numpy as np

_BPS = {1: 4, 2: 4, 3: 2, 5: 4, 8: 1}
_W = {71: 2, 73: 4, 77: 4, 81: 4, 85: 4, 115: 2, 117: 2, 181: 4, 185: 4, 189: 4, 193: 4, 21: 4, 25: 4, 9: 4, 13: 4, 17: 4}

def ibm2ieee(a):
    a = a.astype(">u4").astype(np.uint32); s = (a >> 31) & 1; e = ((a >> 24) & 0x7F).astype(np.int32); m = (a & 0x00FFFFFF).astype(np.float64)
    v = m / 16777216.0 * np.power(16.0, e - 64); return np.where(s == 1, -v, v).astype(np.float32)

class _Idx:
    def __init__(s, fn): s.fn = fn
    def __getitem__(s, k): return s.fn(k)

class SegyLite:
    def __init__(self, path):
        self.path = path; self.size = os.path.getsize(path); self.warnings = []
        with open(path, "rb") as fh: b = fh.read(3600)
        if len(b) < 3600: raise ValueError("file shorter than the 3600-byte SEG-Y header")
        best = None
        for end in (">", "<"):
            i16 = lambda o: int(np.frombuffer(b[o - 1:o + 1], end + "i2")[0]); u16 = lambda o: int(np.frombuffer(b[o - 1:o + 1], end + "u2")[0])
            fmt, ns, dt, ext = i16(3225), u16(3221), u16(3217), i16(3505)
            if fmt in _BPS and 0 <= ext < 1000 and (best is None or 0 < ns < 100000): best = (end, fmt, ns, dt, ext)
            if fmt in _BPS and 0 < ns < 100000: best = (end, fmt, ns, dt, ext); break
        if best is None: raise ValueError("not a recognisable SEG-Y file (binary header format code invalid in both byte orders)")
        self._e, self.format, ns_bin, self._dt_us, ext = best; self.endian = "big" if self._e == ">" else "little"
        self._bps = _BPS[self.format]
        self._mm = np.memmap(path, mode="r", dtype=np.uint8)
        def th(off, o, w=2): return int(np.frombuffer(self._mm[off + o - 1:off + o - 1 + w].tobytes(), self._e + ("i2" if w == 2 else "i4"))[0])
        self._th = th
        cands = [ext] + [e for e in (0, 1, 2, 3) if e != ext]; chosen = None
        for ce in cands:  # pick the extended-header count and ns that make the first trace header agree
            base = 3600 + 3200 * ce
            if base + 240 > self.size: continue
            n1 = th(base, 115)
            for ns in ([ns_bin] if ns_bin else []) + [n1]:
                if ns > 0 and n1 == ns: chosen = (ce, ns); break
            if chosen: break
        if not chosen:
            ce = ext if 3600 + 3200 * ext + 240 <= self.size else 0; chosen = (ce, th(3600 + 3200 * ce, 115)); self.warnings.append("binary-header and first-trace sample counts disagree; using the trace header value")
        ce, ns = chosen
        if ce != ext: self.warnings.append(f"extended textual header count corrected {ext} -> {ce}")
        if ns != ns_bin: self.warnings.append(f"binary header ns={ns_bin} differs from trace headers ns={ns}; using {ns}")
        self.base = 3600 + 3200 * ce; self.ns0 = ns; tsz = 240 + ns * self._bps; n = (self.size - self.base) // tsz
        rem = (self.size - self.base) - n * tsz
        if rem: self.warnings.append(f"{rem} stray bytes after {n} whole traces (file truncated or padded); partial trace ignored")
        ok = n > 0 and all(th(self.base + k * tsz, 115) == ns for k in {0, n // 2, n - 1})
        if ok:
            self._off = None; self._tsz = tsz; self._n = int(n); self._ns = None
        else:  # variable-length traces: walk the headers
            self.warnings.append("trace lengths are not uniform; headers walked sequentially (slower)")
            offs = []; nss = []; p = self.base
            while p + 240 <= self.size:
                k = th(p, 115)
                if k <= 0 or p + 240 + k * self._bps > self.size: break
                offs.append(p); nss.append(k); p += 240 + k * self._bps
            self._off = np.array(offs, np.int64); self._ns = np.array(nss, np.int32); self._n = len(offs)
        dtv = th(self.base, 117) if self._dt_us <= 0 else self._dt_us
        self._dt_us = dtv or 4000
        self.samples = (np.arange(self.ns0) * self._dt_us / 1000.0).astype("f4")
        d0 = th(self.base, 109)  # delay recording time
        if d0: self.samples = self.samples + d0
        self.header = _Idx(self._hdr_row); self.trace = _Idx(self._trace); self.ilines = self.xlines = None
    @property
    def tracecount(self): return self._n
    def mmap(self): return True
    def _offs(self, idx):
        idx = np.asarray(idx, np.int64); return self.base + idx * self._tsz if self._off is None else self._off[idx]
    def _field(self, idx, f):
        w = _W.get(int(f), 4); o = self._offs(idx); out = np.empty(len(o), np.int64)
        for s in range(0, len(o), 500_000):
            oo = o[s:s + 500_000]; g = self._mm[(oo[:, None] + (int(f) - 1) + np.arange(w)[None, :])]
            out[s:s + 500_000] = np.ascontiguousarray(g).view(self._e + ("i2" if w == 2 else "i4")).ravel()
        return out
    def _hdr_row(self, i):
        sl = self; i = int(i)
        class Row:
            def __getitem__(r, f): return int(sl._field([i], f)[0])
        return Row()
    def attributes(self, f): return _Idx(lambda k: self._field(np.arange(self._n)[k] if not isinstance(k, (int, np.integer)) else [k], f))
    def _trace(self, i):
        i = int(i)
        if i < 0: i += self._n
        o = int(self._offs([i])[0]) + 240; ns = self.ns0 if self._ns is None else int(self._ns[i]); raw = np.asarray(self._mm[o:o + ns * self._bps])
        if self.format == 1: a = ibm2ieee(raw.view(self._e + "u4"))
        elif self.format == 5: a = raw.view(self._e + "f4").astype(np.float32)
        elif self.format == 2: a = raw.view(self._e + "i4").astype(np.float32)
        elif self.format == 3: a = raw.view(self._e + "i2").astype(np.float32)
        else: a = raw.view(np.int8).astype(np.float32)
        if ns < self.ns0: a = np.pad(a, (0, self.ns0 - ns))
        return a[:self.ns0]
    def __enter__(self): return self
    def __exit__(self, *a): del self._mm
    def dt_us(self): return self._dt_us
