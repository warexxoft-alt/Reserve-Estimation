## User guide

**What this app does.** It implements the proposed hybrid framework on well-log (and optional seismic) data: QC → petrophysics → rock physics and synthetic seismic → ML benchmark with spatially blocked cross-validation → significance and goodness-of-fit tests → conformal intervals and Monte-Carlo volumetrics → 1D–9D visualisation.

### Quick start
1. `pip install -r requirements.txt`, then `streamlit run app.py`. The bundled Soku-13 log loads automatically.
2. **Sidebar → Data.** Choose *Bundled*, *Upload LAS* or *From URL*. Optional uploads: deviation `.pth`, SEG-Y (`.sgy/.segy`, e.g. `91_11_PreSDM_Full_T_Rzp0-40_SOKU.segy`), Eclipse/OPM `UNRST`, ROKDOC `.rok`. To load by link, paste an https URL (or put it in `data/links.json`) and press *Download*. Only http(s), 300 MB cap.
3. **Parameters.** Rw for Archie, matrix density, seed, fast mode.
4. Work through the tabs left to right.

### Tabs
- **Data & QC** – curve coverage, ranges, spike flags, well path, ROK/UNRST summaries, CSV export.
- **Petrophysics** – log panel; Vsh (Larionov), density and neutron-density porosity, sonic (Wyllie, Raymer–Hunt–Gardner) porosity, Archie Sw; interactive net-pay cutoffs.
- **Rock physics & seismic** – soft-sand, stiff-sand and constant-cement templates (rockphypy) with Gassmann/Brie fluid substitution against well data; synthetic seismogram; pseudo-3D volume → SEG-Y (segyio) → ZFP (seismic-zfp). An uploaded SEG-Y is shown as a section plus spectrum.
- **ML benchmark** – choose target (DTS or RHOB), CV scheme (spatial-blocked with depth buffer, or random), k, optional U-Net / FNO. Outputs RMSE, MAE, R², adjusted R², bias, MAPE, CCC, fold box-plots, residual diagnostics, stack weights, radar.
- **Significance & GOF** – paired t and Wilcoxon (sample level), Nadeau–Bengio corrected fold-level t, Holm adjustment, block-bootstrap CI, Shapiro, KS, Anderson, χ², Durbin–Watson, Ljung–Box, OLS F-test, conformal coverage with a binomial test.
- **Uncertainty & reserves** – Monte-Carlo STOIIP with S-curves (P90/P50/P10, URI), variogram (gstools), GRV from a structure surface (xtgeo), gas PVT (neqsim).
- **Visualisation 1D–9D** – linear / polynomial / power / exponential / logistic S-curve fits with AIC/BIC; 3D scatter with colour (4D), size (5D), symbol (6D), animation (7D); facet column/row (8D/9D); parallel coordinates, SPLOM, correlation heatmap; point cloud (open3d, pyntcloud) and pyvista slices.
- **Industry benchmark** – generic published relations (Castagna, Gardner, Wyllie, RHG, Archie, Larionov) and an upload slot for commercial-software curves.

### Reading the statistics correctly
- Depth samples are strongly autocorrelated, so sample-level p-values are far too optimistic. Use the fold-level corrected t and the block bootstrap.
- Random k-fold CV overstates skill; the spatially blocked scheme is the honest estimate.
- "9D" means nine variables encoded at once, not a nine-dimensional space.

### Limits of the bundled data
Only one well (Soku-13) has usable logs, there is no core, and the reserve inputs (area, thickness, Bo) are placeholders. Results show method behaviour on one well; they are not a reserves estimate.

### Extending
Add models in `core/ml.py:model_zoo`; add targets in `app.py:TARGETS`; run everything headless with `python run_analysis.py`.

---
## Addendum: multi-well, probabilistic and geostatistics tabs (new)
**Data.** `data/multiwell/` holds the LQC logs for Soku-26/-30/-32, wellheads (xlsx and the Well-32 note), the deviation survey (DEV_13.ascii), checkshots (TWT/OWT detected automatically) and the .pth. Add more wells in the sidebar under *More wells / large files* (multi-select LAS). Uploads are copied to disk in 8 MB chunks; `.streamlit/config.toml` sets `maxUploadSize = 6144` MB (6 GB). Files larger than that: type a local path in the sidebar (segyio memory-maps SEG-Y). Remote data: paste an https URL (see `data/links.json`; left blank because no public URLs were verified).
**Tab "Multi-well & cross-well".** Pick features (DT, GR, normalised GR), run leave-one-well-out, inspect RMSE per held-out well, well map and checkshot curves.
**Tab "Probabilistic & Bayesian".** Choose the held-out well and any of: MAPIE conformal, GP (gpytorch, GPy), Bayesian linear regression (PyMC NUTS, Pyro SVI), Optuna-tuned ExtraTrees, cvxpy non-negative stacking. Table reports RMSE, PICP at 90 % and interval width. Watch coverage: it drops under well-to-well shift.
**Tab "Geostatistics & VTK".** Variograms from scikit-gstat, GSTools, geostatsmodels; 1-D ordinary kriging with PyKrige; export well paths as .vtp/.vtm (open in ParaView, napari or mayavi).
**Batch run:** `python experiments_multiwell.py` regenerates `results3/`. **Tests:** `tests/test_app.py`.
**Limits.** surfquake and PointCloudSeismicInterpretation could not be installed (build failure / not on PyPI); napari and mayavi need a display, so only their input files (.vtp/.vti) are produced here. The IPDB well list and ROKDOC .las.xls files were not parsed. The 6 GB path was configured, not stress-tested at 6 GB.

**Scenario batch:** `python experiments_tabs.py [12 13 14 15 16]` (multi-well scenarios, probabilistic, geostatistics, VTK, Task-A Optuna) writes `results4/` and `thesis/fig/Fig4_21-4_26`; `python thesis/build_all.py && python thesis/build_docs.py` rebuilds Chapter 4 (all plots white, no grid, >= 14 pt, 1.5 pt lines, 400 dpi).

---
## Addendum 2: large-file ingestion and the Soku reservoir model
**Supported files (up to 10 GB):** `.segy/.sgy`, `.pth`, `.las`, `.xlsx`, `.csv`, `.txt` (also `.ascii`, `.vel`). Server limit: `.streamlit/config.toml` (`maxUploadSize = 10240`).
**Three ways in (Data hub tab).** (1) Browser upload: streamed to disk in 16 MB chunks, but Streamlit holds one copy in RAM while uploading, so use it below ~2 GB. (2) Inbox folder `data/inbox/` or any local path: registered in place, no copy, no RAM. (3) https URL: streamed to disk with a 10 GB cap. A scan reads headers only (SEG-Y: memory-mapped, 9.4 GB file scanned in 0.2 s in the test); CSV is counted in chunks; XLSX opened read-only.
**Reservoir model tab.** Needs no input beyond the bundled wells. Register a SEG-Y and tick "Use as active seismic" to replace the synthetic seismic with the nearest real traces (only traces under the model grid are read). Controls: layer thickness, cell size, horizontal:vertical range ratio (assumed), realisations, wavelet frequency, noise, sparse-spike λ, low-frequency corner, structural dip, cut-offs, Rw, Bo. Outputs: maps, sections, seismic and inversion, variograms, volume distribution, blind-well test, VTK/SEG-Y/CSV export.
**CLI:** `python soku_cli.py scan FILE`, `make-test-segy OUT`, `model --out results5 --nsim 12 [--segy FILE]`, `app`.
**Batch + figures:** `python experiments_reservoir.py` (base case, 12 sensitivity scenarios, Figures 4.27–4.31). **Tests:** `python tests/test_core.py`.
**Limits you must know.** With no field SEG-Y supplied, the seismic is a synthetic forward model of the kriged impedance, so inversion QC is a closed-loop algorithm check, not validation. Four wells give no horizontal variogram: the horizontal range is the vertical range times the chosen ratio. One time-depth curve is used for the whole field although checkshots differ by up to ~90 ms. CRS is unknown (coordinates are used as supplied; no lat/long is computed). The volume index depends on assumed Rw, Archie exponents, Bo and cut-offs and is not a reserves estimate.

## Addendum 3 - Requirements-to-implementation matrix and library audit

| Requested item | Where implemented | Evidence |
|---|---|---|
| Upload .segy/.las/.pth/.xlsx/.csv/.txt up to 7 GB (limit 10 GB; `SOKU_MAX_GB` env var changes it) | `core/ingest.py`, Data hub tab, `.streamlit/config.toml` | 9.4 GB SEG-Y scanned in 0.18 s |
| Load data via links | Data hub "URL" box, `data/links.json` | `ingest.download` (https, size-capped) |
| Well + seismic ML, cross-validation, k-fold, t-test, p-value, GOF, block bootstrap | original 11 tabs, `experiments_*.py` | `results/`..`results5/`, Chapter 4 |
| Uncertainty (MAPIE, GP, Pyro, PyMC, conformal) | Probabilistic & Bayesian tab | PICP tables |
| Geostatistics (PyKrige, scikit-gstat, gstools, geostatsmodels) | Geostatistics & VTK tab, `core/reservoir.py` | variograms, blind-well test |
| Reservoir model (PHI, Vsh, Sw, AI), synthetic seismic, sparse-spike inversion (CVXPY/FISTA) | Reservoir model (Soku) tab | `results5/` |
| VTK/VTP/PyVista 3-D, 2-D-9-D scatter/parallel-coordinate views, S-curves, linear/polynomial/non-polynomial fits | Geostatistics & VTK and earlier tabs | figures 4.x |
| Optuna / CVXPY tuning and stacking | Tuning tabs | no significant gain (documented) |
| Library check | `python tests/test_libs.py` -> `results5/library_audit.csv` | 27/27 import and run one real call |

Notes: surfquake installs as the Python package `surfquakecore` (the PyPI name differs from the import name). napari and mayavi are import-checked only because they need a display. `data/other/*NORTH_2X*.las` is a time-indexed drilling log (no depth axis), kept for reference and not used for density or DTS modelling.

## Troubleshooting: "SEG-Y: trace count inconsistent with file size, trace lengths possibly non-uniform"
segyio raises this when (file size - headers) is not a whole number of traces: stray/missing bytes (truncated or padded transfer), a wrong sample count or extended-textual-header count in the binary header, or traces of different lengths. The Data hub now falls back automatically to `core/segylite.py`, which drops a partial last trace, corrects the header counts, and walks headers for variable-length traces; a yellow warning states what was changed. Re-download if the trace count is lower than expected. Inline/crossline cube building (structured) still needs a regular file, so irregular files are used as nearest-trace lookups by header X/Y.

## Troubleshooting: "segyio: [Errno 2] No such file or directory" and "No module named 'seismic_zfp'"
* Errno 2 came from the synthetic-volume button writing to `$TMPDIR` or `/tmp`, which do not exist on every system (e.g. Windows). It now uses the OS temp folder (`seis.workdir()`) and reports the exact path if writing fails.
* `seismic_zfp` was simply not installed in your Python environment (the big requirements file stops at its first failing package). Install with `pip install seismic-zfp` in the same environment that runs Streamlit (`python -m pip install seismic-zfp`, then restart). Until then the app compresses with a labelled fallback (16-bit + zlib, not ZFP format).
* Use `requirements.txt` (core, installs reliably) and add heavy packages from `requirements-extra.txt` one by one. Check with `python tests/test_libs.py`.

## Python 3.10 / Streamlit 1.65
The code uses no syntax newer than Python 3.10 (checked by compiling every file) and Streamlit's `width="stretch"` (available from 1.50). On Python 3.10 pip installs older releases of some packages (pymc 5.x, cvxpy 1.6/1.7, numpy 2.2 or lower); MAPIE 0.x is handled by a fallback. Run `python check_env.py` to see exactly which libraries are present in the interpreter that launches the app, and start the app with `python -m streamlit run app.py` so the same interpreter is used.

# Version 7 user guide: sign-in, monitoring, satellite and visualisation

## Start
`python -m streamlit run app.py`. First visit: create the administrator (no default password). Later: sign in. Roles: **admin** (users, audit), **analyst** (ingest data, build models, live and satellite sources), **viewer** (read-only pages). Sessions end after 30 idle minutes (`SOKU_IDLE_MIN`). `SOKU_AUTH=off` disables the gate for local development only. Optional SSO: add an `[auth]` OpenID Connect section to `.streamlit/secrets.toml` (Streamlit `st.login`); SSO users get the role in `SOKU_SSO_ROLE` (default viewer). For anything beyond one trusted machine, serve over HTTPS behind a reverse proxy.

## Navigation
Overview · Subsurface (Well & rock-physics workbench with 16 tabs, Data hub, Reservoir model, Visualisation studio 2D-9D) · Monitoring (Live data, Satellite & contaminants) · Account (My account, Users & audit).

## Live data
Sources: simulated well (synthetic), HTTP/REST polling (JSON or CSV, optional bearer token held in memory), folder watch (new rows appended to CSVs), MQTT. Pipeline: column mapping → physical-range QC → Hampel despiking → EWMA → alarms → online DTS prediction (model fitted to Soku-13). Polling is timer-based inside the page; use a broker/historian for production telemetry.

## Satellite imagery and contaminants
1. *Imagery*: newest Sentinel-2 L2A over a centre point (STAC: Earth Search or Planetary Computer), your own multi-band GeoTIFF, or a synthetic scene. "Real time" = the latest acquisition (about 5-day revisit plus processing delay).
2. *Indices*: NDVI, NDRE, NDWI, MNDWI, NDMI, BSI, NDTI, NDCI, salinity, SWIR ratio, brightness.
3. *Anomaly detection*: local-background referencing, robust z per land cover, spatial smoothing, robust multivariate distance (or IsolationForest), data-driven threshold, region extraction.
4. *Contaminant type*: transparent rule scoring (hydrocarbon, saline brine, acid/heavy-metal stress, sediment, algal/nutrient, unclassified) with evidence table; optional in-situ measurements (pH, EC, TPH, turbidity, chlorophyll, metals); optional supervised random forest with stratified k-fold CV and permutation test on your labelled data.
5. *Forecast*: Holt trend with 95 % band and exceedance probability; advection-diffusion plume screening (assumed velocity, dispersion, decay).
6. *Validation*: synthetic benchmark (see limits). 7. *Export*: CSV and GeoTIFF.

## Visualisation studio
2D maps and sections; 3D Plotly iso-surfaces and slices; PyVista off-screen renders (slices, threshold, iso-surface, volume) with wells; VTK/VTP export (.vtr, .vti, .vtk, per-well .vtp, .vtm); 4D animation over depth, seismic time or realisations; 5D-9D encodings (x, y, z, colour, size, symbol, frame, facet column, facet row), parallel coordinates, correlation heat map, PCA/t-SNE, radar; property fits (linear, polynomial, non-polynomial, S-curve) and S-curves.

## Scientific limits (read before using results)
* Contaminant type is a **knowledge-based hypothesis**; the rule weights are not calibrated against field-confirmed incidents. The synthetic benchmark used signatures designed with the same knowledge, so its accuracy (detection F1 about 0.8, type accuracy about 0.9 in the build test) measures the pipeline, not real-world performance. Optical detection of oil on water is weak; SAR (Sentinel-1) is the operational tool and is not included.
* Live satellite access could not be tested against the real services in the build sandbox (outbound network blocked); the STAC/COG code was tested with mocked responses and local GeoTIFFs. Test with your network first.
* Plume forecasts use assumed transport parameters. Seismic is synthetic unless a real SEG-Y is registered; four wells only; unknown CRS; the "volume index" is not a reserve estimate.
* Local-password authentication protects the application on one host; it is not a substitute for network security.

## Troubleshooting: the app terminates when opening "Rock physics & seismic" or "ML benchmark"
**What was found.** In the build sandbox both sections ran without error (Python 3.13, headless), so the failure could not be reproduced there; it is specific to the machine. The code paths in those two sections touch the components that can end a Python process *without* a normal error message: (1) a GUI matplotlib backend (Tk/Qt/macOS) used by rockphypy from Streamlit's script thread; (2) duplicate OpenMP runtimes when torch and scikit-learn are loaded together (`OMP: Error #15`, process abort); (3) compiled readers/writers (segyio, seismic-zfp) with an incompatible binary wheel (access violation / segmentation fault); (4) out-of-memory kills during multi-fold, multi-model training. In the old layout every section also executed on **every** interaction (st.tabs is not lazy), so a crash in one of them could appear when merely clicking elsewhere.
**What changed (v7.1).**
* Sections are now **lazy**: only the selected section runs.
* Rock-physics templates, SEG-Y/ZFP writing and the ML benchmark run in an **isolated worker process** (`core/isolate.py`, `core/jobs.py`). A native crash now produces a red message with the exit code, a likely cause and the stderr tail; the app keeps running.
* `MPLBACKEND=Agg` and `KMP_DUPLICATE_LIB_OK=TRUE` are set before anything is imported; `faulthandler` writes native crash tracebacks to `work/crash.log`.
* **System diagnostics** page and `python soku_cli.py diagnose` test every component in its own process and show PASS / CRASH / ERROR with the exit code.
**What to do.** Open *System diagnostics* (or run the CLI command) on the machine that crashed and send the table plus `work/crash.log`. Typical fixes: reinstall torch/numpy/scipy in a clean virtual environment (same package manager for all), `pip install --force-reinstall segyio seismic-zfp`, lower k/trees/epochs or keep *Fast mode* on. `SOKU_ISOLATE=0` runs jobs in-process for debugging.

## Starting the app (Windows, IDLE, double-click)
Use `python -m streamlit run app.py`, or double-click `run_soku.bat`, or run `run_soku.py`. Since v7.2, running `app.py` directly (IDLE "Run Module", `python app.py`) also starts the Streamlit server automatically instead of failing with `'NoneType' object is not subscriptable`.

## Fixed in v7.3: "Render: Index (0) not understood ..." (Geostatistics & VTK, well-path PNG)
`vtkio.render_png` expected a list of (mesh, options) pairs but the tab passed bare meshes, so Python tried to unpack a PyVista mesh and PyVista raised that message. `render_png` now accepts either form, draws well paths as tubes coloured by the chosen log, and the image classes work on both old (UniformGrid) and new (ImageData) PyVista. Checked on PyVista 0.43 and 0.49.

## Addendum v8 - Publication figure studio (navigation: Subsurface > Publication figure studio)
Nine sections, each with controls, a numbered figure with an auto-written interpretation, a numbered table, PNG (150/300/400 dpi) and CSV download; section 9 exports everything as a ZIP.
1. **GP kernels** - leave-one-well-out blind test of PHIT (density-derived) with RBF, Matern 1/2, 3/2, 5/2, rational quadratic, RBF+linear. Left: true (black) vs predicted (red) with 95 % band; centre: RMSE vs mean predicted s.d. and 90 % coverage per kernel; right: predicted s.d. vs depth. Runs in the isolated worker. Soku-13/-32 are co-located, so only Soku-26/-30 are honest blind tests.
2. **Porosity uncertainty** - inline section of mean, kriging s.d. and P10-P90 width, a depth map, 3-D slices and s.d. vs distance to the nearest well.
3. **Markov chains & variograms** - transition matrices, stationary proportions, mean run lengths, exponential variogram fits and sand-sand transiograms for several depth steps dz.
4. **Maps** - base map (wells, seismic footprint or SEG-Y trace positions; local coordinates as supplied) and Niger Delta location map. The field latitude/longitude is NOT in the data: type it in to place the marker (Cartopy coastlines need internet to download Natural Earth).
5. **Log correlation & petrophysics** - Vsh correlation with DTW links where depth ranges overlap, pay tops, eight-track panel (GR, Vsh, RT, RHOB/DT, PHIT/PHIE, SWT/SWE, k proxy, sand/silt/clay) and the quantitative evaluation table.
6. **Seismic** - interpreted inline with auto-picked horizons, depth structure map of the reservoir top, well-to-seismic tie and Mann-Whitney DHI test.
7. **Priors, rock physics, amplitudes** - facies/elastic/seismic priors, KDE of facies-conditional AI and Vp-density, leave-one-well-out Bayes accuracy, rock-physics bridge (optional rockphypy templates), uncompressed vs ZFP-compressed amplitudes.
8. **Inversion & bodies** - 3-D inverted AI, low-AI delineation, vertical-average AI comparison and connected net-pay bodies with volumes and realisation-to-realisation body counts.
Limits: synthetic seismic makes the tie and DHI closed-loop; permeability is an uncalibrated Timur/Buckles proxy; net-pay cut-offs on the page (default Vsh<0.25, PHI>0.15, Sw<0.35) are stricter than the model default because the default flags most of the column; reservoir "top" is property-defined, not a seismic pick.

## Addendum v9 - Data hub registration, workbench redesign
**Register uploads (Data hub, Subsurface > Data hub).** Four tabs: ① *Register / update*, ② *Registered files*, ③ *File details*, ④ *Help*.
- Add files by upload, inbox folder (no copy), local path or folder, or URL; choose what happens when the name already exists (update = new version, keep both, skip); optionally compute a full SHA-256.
- Every file gets a **per-file report**: result (added / updated / unchanged), version, status (ok / warnings / error), scan time, what changed against the previous version, and warnings. Validation checks: not empty, LAS curves/depth range/null fraction/well name, SEG-Y trace count/sample interval/header coordinates/strict geometry/amplitudes, CSV rows and unique columns, Excel sheets, PTH stations.
- **Update:** re-registering a name with changed content creates version N+1 and lists differences (size, curves added/removed, depth range, trace count, rows); the previous copy of an uploaded file is archived in `work/uploads/_versions`. Identical content is skipped.
- **Roles:** active seismic (Reservoir model uses its traces), extra well, deviation survey. LAS files and the first SEG-Y with header coordinates get roles automatically if you leave that option on.
- The registry persists in `work/registry.json`; the workbench sidebar can read any registered LAS ("Registered in Data hub") and its uploads are registered there too.
**Workbench.** Tabs are grouped in five areas; every tab has a purpose card with "how to read it" and "limits"; every control has a tooltip (hover the ?); sidebar sections: well-log source, optional files, parameters, **Plot quality (PNG/SVG/JPEG/WebP, scale 1-8x, size, font)**. New advanced plots: clustered correlation, robust-scaled ridgeline distributions, depth-coverage strip, cumulative net pay, Pickett, Buckles, neutron-density, density crossplots with marginals, wiggle seismogram, rock-physics templates over well-data density and in 3-D.

## Addendum v10 - SEG-Y without standard coordinates (e.g. 91_11_PreSDM_Full_T_Rzp0-40_SOKU.segy)
Your registration report showed 874,832 traces x 1,501 samples @ 4 ms (5.1 GB, 6 s TWT) but zero CDP_X/CDP_Y and inline/crossline 0..0: the survey geometry is stored somewhere else, or not at all.
1. Data hub > **File details** > pick the SEG-Y > tab *Contents* > **SEG-Y header mapping**.
2. **Inspect trace headers**: lists every header position (range, uniqueness, run structure) and proposes inline / crossline / X / Y bytes. Source X/Y (73/77), group X/Y (81/85) and user bytes are tested as well as CDP_X/Y (181/185); candidates that fall near the wells are preferred.
3. **Preview footprint** shows the traces and the wells in the same plot and tells you which wells lie inside the survey. If none do, the bytes, the scalar (byte 71) or the coordinate system is wrong.
4. If no byte holds coordinates choose **Manual regular grid** (traces per line, spacing, azimuth, origin; "Anchor to a well" computes the origin from a trace index). Only valid for complete regular grids.
5. **Save mapping and re-scan**. The Reservoir model, base map and figure studio then use these coordinates; if the survey does not cover the model grid the run stops with an explanation.
Also new: legacy .xls scanning (needs `pip install xlrd`), ROKDOC/RAR/HBK/PDF stored as "other", and approximate longitude/latitude of every well from the Soku-26 header anchor (Niger Delta map is pre-filled with 6.6165 E, 4.6456 N; approximation good to tens of metres, not an official CRS).
