"""Tooltip texts (help=...) and short guides used across the interface. One place, so wording stays consistent."""
T = {
 # data hub
 "hub_upload": "Drag files here. Each file is streamed to disk in 16 MB chunks (never fully held in memory by the app), then scanned and validated. Browsers keep one copy in server RAM while uploading, so for files above ~2 GB prefer the inbox folder or a local path.",
 "hub_inbox": "Files you copied into the data/inbox folder. They are registered in place (no copy), which is the fastest way to add multi-GB SEG-Y files.",
 "hub_path": "Absolute path to a file or a folder on the machine running the app. A folder registers every supported file in it. Nothing is copied.",
 "hub_url": "https link to a file. It is downloaded in chunks to work/downloads and rejected if it exceeds the size limit.",
 "hub_conflict": "What to do when the file name is already registered. Update: identical content is skipped, changed content becomes version N+1 with a change report. Keep both: the new file gets a numeric suffix. Skip: nothing changes.",
 "hub_auto": "LAS files become extra wells; the first SEG-Y with coordinates in its headers becomes the active seismic; the first .pth becomes the deviation survey. You can change roles later in File details.",
 "hub_sha": "A full SHA-256 proves byte-for-byte identity but must read the whole file (about 10-20 s per GB). The fast fingerprint (size + first/middle/last 8 MB) is always computed.",
 "hub_register": "Scans, validates and registers everything selected above and shows a per-file report.",
 "hub_rescan": "Re-read the file from disk and refresh its scan and validation (keeps roles and history). Use after editing a file in place.",
 "hub_remove": "Removes the entries from the registry only; files on disk are untouched.",
 "hub_update": "Upload a corrected file with the same name. Differences against the previous version are listed in the history.",
 "role_active_seismic": "Uses this SEG-Y as the seismic in the Reservoir model (nearest traces to the model grid) instead of the synthetic forward model. Only one file can be active.",
 "role_extra_well": "Adds this LAS as a well in the multi-well, geostatistics and reservoir models. Needs DEN/DT/GR/RT-type curves and a wellhead position to take part in lateral modelling.",
 "role_deviation": "Uses this .pth as the deviation survey of the workbench well. Only one file can be active.",
 # workbench sidebar
 "src": "Where the main well log comes from: the bundled Soku-13 file, a file registered in the Data hub, a new upload, or a URL.",
 "rw": "Formation-water resistivity (ohm.m) used by Archie. A lower Rw gives lower water saturation. Calibrate from water-zone logs or produced-water samples.",
 "rho_ma": "Matrix (grain) density in g/cc used for density porosity. 2.65 for quartz sandstone, 2.71 limestone, 2.87 dolomite.",
 "seed": "Random seed for reproducible cross-validation splits, bootstraps and simulations.",
 "fast": "Uses fewer trees and epochs so results arrive quickly; turn off for final numbers.",
 "hd_fmt": "Format of the camera button on every interactive plot. SVG stays sharp at any zoom and can be edited in vector software; PNG is a raster.",
 "hd_scale": "Resolution multiplier for PNG export. 4 gives about 4x the on-screen pixels (print quality).",
 "hd_w": "Width in pixels of the exported image before scaling.", "hd_h": "Height in pixels of the exported image before scaling.",
 "hd_font": "Base font size (pt-equivalent) of interactive plots; publication figures use at least 14.",
 "cmap": "Default continuous colour scale of heat maps and scatter colouring.",
 # petrophysics
 "vsh_c": "Maximum shale volume for a depth to count as net reservoir. Lower is stricter.", "phi_c": "Minimum porosity for net reservoir.", "sw_c": "Maximum water saturation for net pay (hydrocarbon-bearing) intervals.",
 "curves": "Curves shown as tracks. Each track has its own scale; hover to read values.", "depth_win": "Restrict plots and net-pay statistics to this depth window.",
 # rock physics
 "Sw": "Water saturation in the fluid-substitution templates (Gassmann with Brie mixing of brine and gas).", "P": "Effective stress in MPa: higher stress stiffens the grain contacts.", "Cn": "Coordination number: average number of grain contacts (4-12); lower means a looser pack.",
 "f0": "Dominant frequency of the Ricker wavelet; higher frequency resolves thinner beds.",
 # ML
 "target": "What to predict: shear slowness (DTS) from the other logs, or bulk density.", "scheme": "Spatial-blocked CV keeps neighbouring depths together so the score is not inflated by autocorrelation; random CV is shown only for comparison.",
 "kfold": "Number of cross-validation folds.", "buffer": "Depth gap (same units as the index) removed between training and test blocks to stop leakage across the fold boundary.", "dl": "Adds the U-Net and Fourier-neural-operator models (needs PyTorch; slower).", "epochs": "Training epochs for the deep-learning models.",
 "alpha": "Conformal miscoverage level: 0.1 targets 90 % prediction-interval coverage.",
 # reserves
 "area": "Productive area in km2 (your input, not derived from the data).", "gross": "Gross reservoir thickness in metres (input).", "bo": "Oil formation volume factor, reservoir barrels per stock-tank barrel.", "shrink": "Ratio of ML residual spread to the logged field spread: 1 means no information gain, 0.45 means the hybrid model halves the spread.",
 "nmc": "Number of Monte-Carlo samples.", "contact": "Fluid contact depth used for the gross rock volume of the synthetic dome.",
 # visualisation
 "vx": "Variable on the horizontal axis.", "vy": "Variable on the vertical axis.", "vz": "Third spatial axis (turns the plot into 3-D).", "vcol": "Variable encoded as colour.", "vsize": "Variable encoded as marker size.", "vsym": "Variable binned into marker symbols.", "vframe": "Variable binned into animation frames.",
 "vfac": "Variable binned into facet columns.", "vfacr": "Variable binned into facet rows.",
}
GUIDE = {  # per-workbench-section short guides: (what it does, how to read it, limits)
 "Guide": ("Full tutorial and troubleshooting notes.", "Use the search of your browser (Ctrl+F) to find a topic.", "Written for the version in this package."),
 "Data & QC": ("Summarises the log, checks curve coverage and outliers, and shows the well path.", "Check that the curves you need are present across the depth range you will model; clustered heat maps show which curves move together.", "QC flags are rules of thumb, not a replacement for a petrophysicist's edit."),
 "Petrophysics": ("Log panels, net-pay summation, Pickett and Buckles plots, neutron-density crossplot.", "Net pay uses the three sliders; Pickett lines show water saturation of 100, 50 and 25 %.", "Archie parameters are assumed (a=1, m=2, n=2); there is no core calibration."),
 "Rock physics & seismic": ("Rockphypy templates with Gassmann substitution, well data over templates, synthetic seismogram, synthetic volume to SEG-Y and ZFP.", "Points falling on a template curve suggest that rock-physics model for the well; colour shows porosity.", "Templates assume clean sandstone mineralogy; the volume is synthetic."),
 "ML benchmark": ("Compares industry empirical relations, linear, tree, boosting, stacked and (optionally) deep models for shear slowness or density with depth-blocked cross-validation.", "Look at RMSE with its spread across folds, not at the single best number.", "One well with shear data: results do not prove generalisation to other wells."),
 "Significance & GOF": ("Paired tests, corrected resampled t-test, block bootstrap, residual diagnostics and conformal intervals.", "Trust the fold-level and block-bootstrap results; sample-level p-values ignore autocorrelation.", "Needs a benchmark run first."),
 "Uncertainty & reserves": ("Monte-Carlo STOIIP with well-only versus hybrid spread, a depth variogram, GRV and gas PVT demos.", "Compare P90/P50/P10 and the S-curves of both scenarios.", "Area, thickness and Bo are placeholders: the result is illustrative, not a reserves estimate."),
 "Visualisation 1D–9D": ("Fits (linear, polynomial, non-polynomial, S-curve), 2D-9D encodings, parallel coordinates, point clouds.", "Add one variable at a time: colour, size, symbol, frame, facets.", "More than 5 encodings are visual, not geometric dimensions."),
 "Industry benchmark": ("Published empirical relations versus the data and versus external software output.", "A locally calibrated model should beat generic relations.", "Generic relations are not calibrated to this well."),
 "Libraries": ("Which optional libraries are installed on this machine.", "Missing items are reported, not hidden.", ""),
 "References": ("Reference list; entries marked † are from memory and need checking.", "", ""),
 "Multi-well & cross-well": ("Leave-one-well-out density modelling, checkshot time-depth and cross-well comparisons.", "", "Only 4 wells; Soku-13/-32 are co-located."),
 "Probabilistic & Bayesian": ("Gaussian processes, Bayesian regression, quantile and conformal methods.", "Coverage on new wells is the honest test of an interval.", "Intervals under-cover on unseen wells."),
 "Geostatistics & VTK": ("Variograms, kriging, simulation and VTK/VTP export of well paths and volumes.", "", "Horizontal range is assumed from the vertical range."),
 "Data hub (≤10 GB)": ("Register, validate, version and assign roles to uploaded files.", "", ""),
 "Reservoir model": ("3-D property and seismic model at the wells, inversion, net pay and volumes.", "", "Synthetic seismic unless a SEG-Y is active."),
}
HUB_HELP = """
### How registration works
1. **Add** files by upload, from the inbox folder, from a local path/folder, or from a URL. Large SEG-Y files: copy them into `data/inbox` or give their path — nothing is copied.
2. Each file is **scanned** (LAS curves and depth range, SEG-Y geometry and header coordinates, CSV rows and columns, Excel sheets, deviation stations) and **validated** (not empty, sensible sampling, coordinates present, nulls, etc.). Status: 🟢 ok · 🟠 warnings · 🔴 error · ⚫ file missing on disk.
3. **Same name = update.** Identical content is skipped. Changed content becomes a new version, and the change report lists differences (size, curves added or removed, depth range, trace count, rows). The previous copy of an uploaded file is archived in `work/uploads/_versions`.
4. **Roles** connect a file to the models: *active seismic* (Reservoir model uses its traces instead of the synthetic seismic), *extra well*, *deviation survey*.
5. The registry is saved to `work/registry.json` and survives restarts. **Fingerprint** = size + BLAKE2b of the first, middle and last 8 MB; **SHA-256** reads the whole file (optional).

### Limits
Maximum file size is set by `SOKU_MAX_GB` (default 10). A SEG-Y without coordinates in its headers can be scanned but cannot be placed against the wells. The CRS of wells and seismic is not recorded; coordinates are used as supplied.
"""
