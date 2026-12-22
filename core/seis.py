"""Synthetic seismic: Backus averaging, time-depth, Ricker, reflectivity, 2D/3D synthetic volumes, SEG-Y export, ZFP."""
import numpy as np, os, tempfile
from scipy.signal import fftconvolve

def ricker(f, dt=0.002, n=128):
    t = (np.arange(n) - n // 2) * dt; a = (np.pi * f * t) ** 2; return (1 - 2 * a) * np.exp(-a), t

def backus_layers(vp, vs, rho, n):
    """Backus (1962) average over blocks of n samples for an isotropic layered medium; returns Vp, Vs, rho effective."""
    m = len(vp) // n * n; vp, vs, rho = (np.asarray(a[:m]).reshape(-1, n) for a in (vp, vs, rho))
    M = rho * vp ** 2; mu = rho * vs ** 2
    c33 = 1 / (1 / M).mean(1); c44 = 1 / (1 / mu).mean(1); r = rho.mean(1)   # vertical propagation
    return np.sqrt(c33 / r), np.sqrt(c44 / r), r

def tdr_from_sonic(md_ft, dt_us_ft):
    """Two-way time (s) from integrating sonic slowness (us/ft) along MD (ft)."""
    dz = np.gradient(md_ft); owt = np.nancumsum(np.nan_to_num(dt_us_ft, nan=np.nanmedian(dt_us_ft)) * dz) * 1e-6
    return 2 * owt

def synth_trace(ai, twt, f=30, dt=0.002):
    """Resample AI to uniform TWT, reflectivity, convolve with a Ricker wavelet. Returns t, trace, rc."""
    t = np.arange(twt.min(), twt.max(), dt); a = np.interp(t, twt, ai); rc = np.zeros_like(a); rc[1:] = np.diff(a) / (a[1:] + a[:-1])
    w, _ = ricker(f, dt); return t, fftconvolve(rc, w, mode="same"), rc

def synth_volume(ai, twt, nil=20, nxl=20, f=30, dt=0.002, dip=0.004, noise=0.05, seed=0):
    """Pseudo-3D volume: the well trace laterally shifted by a dipping structure plus noise (for demos, NOT real seismic)."""
    rng = np.random.default_rng(seed); t, tr, _ = synth_trace(ai, twt, f, dt); vol = np.zeros((nil, nxl, len(t)), np.float32)
    for i in range(nil):
        for j in range(nxl):
            sh = dip * (i + 0.5 * j); ti = np.interp(t - sh, t, tr, left=0, right=0)
            vol[i, j] = ti + noise * np.std(tr) * rng.standard_normal(len(t))
    return t, vol

def workdir():
    """A writable scratch folder on any OS (the TMPDIR/ /tmp assumption failed on Windows and some hosts)."""
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "soku_scratch"); os.makedirs(d, exist_ok=True); return d

def write_segy(path, vol, dt_s=0.002):
    import segyio
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    segyio.tools.from_array3D(path, vol.astype(np.float32), iline=189, xline=193, format=5, dt=int(dt_s * 1e6), delrt=0); return path

def zfp_compress(segy_path, out_path, bits=4):
    """seismic-zfp conversion (.sgz). Returns (bytes_in, bytes_out, method). If seismic-zfp is not installed,
    falls back to 16-bit quantisation + zlib (.q16z), clearly labelled: it is NOT the ZFP format."""
    if not os.path.exists(segy_path): raise FileNotFoundError(f"SEG-Y not found: {segy_path}")
    try:
        from seismic_zfp.conversion import SegyConverter
    except ImportError:
        import zlib, segyio
        with segyio.open(segy_path, "r", ignore_geometry=True) as f:
            A = np.stack([f.trace[i] for i in range(f.tracecount)]).astype(np.float32)
        sc = float(np.abs(A).max()) or 1.0; q = np.round(A / sc * 32767).astype(np.int16); out_path = out_path.replace(".sgz", ".q16z")
        with open(out_path, "wb") as fh: fh.write(zlib.compress(q.tobytes(), 6))
        return os.path.getsize(segy_path), os.path.getsize(out_path), "fallback int16+zlib (seismic-zfp missing: pip install seismic-zfp)"
    with SegyConverter(segy_path) as c: c.run(out_path, bits_per_voxel=bits)
    return os.path.getsize(segy_path), os.path.getsize(out_path), "seismic-zfp .sgz"

def spectrum(tr, dt):
    f = np.fft.rfftfreq(len(tr), dt); a = np.abs(np.fft.rfft(tr * np.hanning(len(tr)))); return f, a / a.max()
