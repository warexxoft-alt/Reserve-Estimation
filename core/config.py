"""Central configuration: limits, paths, default petrophysical / grid parameters (all editable in the app)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
INBOX = os.path.join(DATA, "inbox")            # drop very large files here; the app lists them without copying
WORK = os.environ.get("SOKU_WORKDIR", os.path.join(ROOT, "work"))
MAX_BYTES = int(float(__import__("os").environ.get("SOKU_MAX_GB", "10")) * 1024 ** 3)   # ingestion limit (default 10 GB; set SOKU_MAX_GB=7 for 7 GB)
CHUNK = 16 * 1024 ** 2                          # streaming copy chunk
FT = 0.3048
KINDS = {".las": "las", ".pth": "pth", ".sgy": "segy", ".segy": "segy", ".seg": "segy", ".xlsx": "xlsx", ".xls": "xlsx",
         ".csv": "csv", ".txt": "txt", ".ascii": "txt", ".vel": "txt", ".dat": "txt", ".rok": "other", ".rar": "other", ".zip": "other", ".hbk": "other", ".history": "other", ".pdf": "other", ".pptx": "other"}
# default reservoir-model parameters (assumptions, flagged in every output)
PETRO = dict(rho_matrix=2.65, rho_fluid=1.00, rw=0.08, a=1.0, m=2.0, n=2.0, vsh_clean=20.0, vsh_shale=120.0)
CUTOFFS = dict(vsh=0.40, phi=0.10, sw=0.60)
GRID = dict(dx=100.0, dy=100.0, dz_ft=50.0, pad_m=800.0, anis=40.0)   # anis = horizontal:vertical range ratio (ASSUMED)
os.makedirs(INBOX, exist_ok=True); os.makedirs(WORK, exist_ok=True)
