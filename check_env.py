"""Run:  python check_env.py   - prints Python/Streamlit versions and which project libraries import in THIS interpreter."""
import sys, importlib, importlib.metadata as m
print("Python", sys.version.split()[0], "|", sys.executable)
need = dict(streamlit="1.50", numpy="", pandas="", scipy="", sklearn="", plotly="", segyio="", lasio="", pyvista="", vtk="", obspy="", seismic_zfp="", gstools="", pykrige="", skgstat="", cvxpy="", optuna="", mapie="", numba="", altair="", seaborn="", openpyxl="", pyproj="")
opt = dict(gpytorch="", pyro="", pymc="", GPy="", geostatsmodels="", surfquakecore="", mayavi="", napari="")
for title, d in (("CORE", need), ("EXTRA", opt)):
    print("--", title)
    for k, v in d.items():
        try: mod = importlib.import_module(k); print(f"  ok    {k:15s}{getattr(mod, '__version__', '')}")
        except Exception as e: print(f"  MISSING {k:13s}{type(e).__name__}: {str(e)[:60]}   -> pip install {dict(sklearn='scikit-learn', skgstat='scikit-gstat', seismic_zfp='seismic-zfp', pyro='pyro-ppl', surfquakecore='surfquake').get(k, k)}")
import streamlit; a = tuple(int(x) for x in streamlit.__version__.split(".")[:2])
print("Streamlit", streamlit.__version__, "OK" if a >= (1, 50) else "-> upgrade: pip install -U streamlit")
