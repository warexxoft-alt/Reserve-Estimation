"""Double-click / IDLE launcher: starts the Streamlit server for this folder.  Equivalent to:  python -m streamlit run app.py"""
import os, sys, subprocess
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"]))
