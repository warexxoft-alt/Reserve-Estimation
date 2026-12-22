"""Worker entry point for core.isolate.call (python -m core.worker in.pkl out.pkl)."""
import os, sys, pickle, importlib, traceback, warnings
os.environ.setdefault("MPLBACKEND", "Agg"); os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ == "__main__":
    fin, fout = sys.argv[1:3]
    func, args, kwargs = pickle.load(open(fin, "rb")); m, f = func.split(":")
    try: res = ("ok", getattr(importlib.import_module(m), f)(*args, **kwargs))
    except BaseException: res = ("err", traceback.format_exc())
    pickle.dump(res, open(fout, "wb"), protocol=4)
