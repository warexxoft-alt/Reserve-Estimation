#!/usr/bin/env python3
"""Command-line interface.
  python soku_cli.py scan FILE...                      header-only scan of .segy/.sgy/.las/.pth/.csv/.txt/.xlsx (any size up to 10 GB)
  python soku_cli.py make-test-segy OUT --il 200 --xl 200 --ns 1000 --x0 460000 --y0 70000
  python soku_cli.py model --out results5 --nsim 12 [--segy FILE] [--anis 40] [--dz 50] [--dx 200]
  python soku_cli.py app                                 launch the Streamlit application"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("scan"); s.add_argument("files", nargs="+")
    t = sp.add_parser("make-test-segy"); t.add_argument("out"); t.add_argument("--il", type=int, default=200); t.add_argument("--xl", type=int, default=200); t.add_argument("--ns", type=int, default=1000); t.add_argument("--x0", type=float, default=460000); t.add_argument("--y0", type=float, default=70000)
    m = sp.add_parser("model"); m.add_argument("--out", default="results5"); m.add_argument("--nsim", type=int, default=10); m.add_argument("--segy"); m.add_argument("--anis", type=float, default=40); m.add_argument("--dz", type=float, default=50); m.add_argument("--dx", type=float, default=200); m.add_argument("--f", type=float, default=30); m.add_argument("--dip", type=float, default=0); m.add_argument("--dip-az", type=float, default=0); m.add_argument("--rw", type=float, default=0.08)
    sp.add_parser("app"); sp.add_parser("diagnose"); a = ap.parse_args()
    if a.cmd == "diagnose":
        from core import isolate as iso, jobs
        bad = 0
        for n, f in jobs.PROBES:
            try: r = iso.call("core.jobs:" + f, timeout=900); print(f"PASS   {n}: {str(r)[:200]}")
            except iso.WorkerCrash as e: bad += 1; print(f"CRASH  {n}: exit {e.code}. {e.hint}")
            except Exception as e: bad += 1; print(f"ERROR  {n}: {str(e)[-300:]}")
        sys.exit(1 if bad else 0)
    if a.cmd == "scan":
        from core import ingest as I
        for f in a.files:
            r = I.ingest(f); meta = {k: v for k, v in r.get("meta", {}).items() if k != "preview"}; print(json.dumps(dict(name=r["name"], kind=r["kind"], size=r["size_h"], scan_s=r["scan_s"], error=r.get("error"), meta=meta), indent=1, default=str))
    elif a.cmd == "make-test-segy":
        from core import ingest as I; I.write_test_segy(a.out, a.il, a.xl, a.ns, a.x0, a.y0); print(a.out, I.human(os.path.getsize(a.out)))
    elif a.cmd == "model":
        from core import pipeline as PL
        r = PL.run(dict(nsim=a.nsim, use_segy=a.segy, anis=a.anis, dz_ft=a.dz, dx=a.dx, dy=a.dx, f_hz=a.f, dip_ft_per_km=a.dip, dip_az_deg=a.dip_az, petro=dict(rw=a.rw)), out_dir=a.out); print(json.dumps(dict(seismic=r["seis_source"], inversion_qc=r["inv_qc"], volume_index=r.get("stoiip"), elapsed_s=r["elapsed_s"]), indent=1, default=str))
    elif a.cmd == "app": subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")])
if __name__ == "__main__": main()
