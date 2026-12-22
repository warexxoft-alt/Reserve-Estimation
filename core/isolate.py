"""Crash isolation: run heavy or native-library work in a separate Python process so a hard crash (segfault, access violation, OpenMP abort,
out-of-memory kill) cannot terminate the Streamlit server. The parent receives a WorkerCrash exception with the exit code, a plain-language hint
and the tail of the worker's stderr.  Set SOKU_ISOLATE=0 to run in-process (debugging).

Protocol: arguments are pickled to a temp file; `python -X faulthandler -m core.worker in out` imports 'module:function', runs it and pickles
('ok', result) or ('err', traceback) to the output file; stdout/stderr go to a log file."""
import os, sys, pickle, subprocess, tempfile, time, importlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
class WorkerCrash(RuntimeError):
    def __init__(self, msg, code=None, stderr="", hint=""): super().__init__(msg); self.code, self.stderr, self.hint = code, stderr, hint
class WorkerError(RuntimeError):
    """The job raised an ordinary Python exception inside the worker (traceback in .args[0])."""

HINTS = [  # (predicate on (code, stderr), explanation)
    (lambda c, e: "OMP: Error #15" in e or "libiomp" in e, "Two OpenMP runtimes were loaded (typical when torch and scikit-learn/numpy come from different wheels or conda channels). The worker sets KMP_DUPLICATE_LIB_OK=TRUE; if it still fails, reinstall torch and numpy in a clean virtual environment."),
    (lambda c, e: c in (3221225477, -1073741819), "Windows access violation (0xC0000005): a native library crashed. Check which step with System diagnostics; usual causes are an incompatible binary wheel (numpy/scipy/torch/segyio/seismic-zfp) or a corrupt install."),
    (lambda c, e: c in (3221226505, -1073740791), "Windows stack/heap corruption (0xC0000409): a native library crashed; reinstall the packages used by this step."),
    (lambda c, e: c in (-11, 139), "Segmentation fault: a native library crashed (binary incompatibility between compiled packages is the usual cause)."),
    (lambda c, e: c in (-9, 137) or "MemoryError" in e or "bad_alloc" in e, "The process ran out of memory and was killed. Lower the number of folds/trees/epochs, switch on Fast mode, or close other programs."),
    (lambda c, e: c in (-6, 134), "The process aborted (abort/assert in a native library); see the stderr tail."),
    (lambda c, e: "DLL load failed" in e or "ImportError" in e, "A compiled dependency could not be loaded; reinstall the missing package (see message)."),
]
def hint_for(code, err):
    for p, h in HINTS:
        try:
            if p(code, err): return h
        except Exception: pass
    return "The worker process ended unexpectedly; see the stderr tail below."

def call(func, *args, timeout=1800, env=None, **kwargs):
    """func = 'core.jobs:benchmark_job'. Returns the job's result or raises WorkerCrash / WorkerError / TimeoutError."""
    if os.environ.get("SOKU_ISOLATE", "1") == "0":
        m, f = func.split(":"); return getattr(importlib.import_module(m), f)(*args, **kwargs)
    d = tempfile.mkdtemp(prefix="soku_job_"); fin, fout, flog = (os.path.join(d, n) for n in ("in.pkl", "out.pkl", "log.txt"))
    with open(fin, "wb") as fh: pickle.dump((func, args, kwargs), fh, protocol=4)
    e = dict(os.environ, MPLBACKEND="Agg", KMP_DUPLICATE_LIB_OK="TRUE", PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1"); e.update(env or {})
    t0 = time.time()
    with open(flog, "w") as lg:
        try: p = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "core.worker", fin, fout], cwd=ROOT, env=e, stdout=lg, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired: raise TimeoutError(f"{func} exceeded {timeout} s")
    log = open(flog, errors="replace").read()[-4000:]
    if p.returncode != 0 or not os.path.exists(fout):
        raise WorkerCrash(f"{func} crashed (exit code {p.returncode}) after {time.time() - t0:.1f} s", p.returncode, log, hint_for(p.returncode, log))
    with open(fout, "rb") as fh: status, payload = pickle.load(fh)
    if status == "err": raise WorkerError(payload)
    return payload
