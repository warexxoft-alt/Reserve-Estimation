---
title: "Implementation, Evaluation and Benchmarking of the Hybrid ML Reserve-Uncertainty Framework on Soku-13 Data"
subtitle: "Results report accompanying the Streamlit code suite"
date: "December 2026"
---

# 1. What was received and what could be used

| File(s) | Content found | Used? |
|:--|:--|:--|
| Soku_13las.las | 6,281 depth samples, 10,475–13,539 ft, 15 curves (GR, DTC, DTS, RHOB, TNPH, four resistivities, caliper); RHOB, resistivity and TNPH exist only from 12,795 ft | **Yes: all ML, petrophysics and reserve work** |
| SOKU-013.pth | 4PL deviation records (x, y, z, two MD columns; column meaning inferred) | Yes: well path and TVD |
| SOKU_NORTH_2X_LIS_043_1.las | Time-indexed file with a single data block; no petrophysical logs | Loadable, not analysed |
| A-FIELD-26/30/32 LQC .las (three files) | **Empty (0 bytes)** | No: please re-upload |
| A-FIELD-26_LQC.las.rok | ROKDOC zip (rock-physics equations and database) | Summarised only |
| IPDBWell0001–0004 .dat/.hbk/.history | Interactive Petrophysics binary and SQLite history; the history shows the curve names (GR, DT_QI_EDIT, DEN_QI_EDIT, CALI, RT, A16H–P34H, TNPH, RHOB, DTS_JN) but not values | No: proprietary format; export LAS from IP to use them |
| 91_11_PreSDM_Full_T_Rzp0-40_SOKU.segy | **Not attached** | Upload slot and URL loader built and tested on a synthetic SEG-Y |
| UNRST | Not attached | Reader built (resdata/opm); untested on real data |

Consequence: every number below comes from **one well** with no core data, so results demonstrate method behaviour, not field-scale reserves.

# 2. What was built

A Streamlit application (`app.py`) and a headless pipeline (`run_analysis.py`) sharing a `core/` package: loaders (LAS, deviation, SEG-Y, ROKDOC, UNRST, URL), petrophysics (Larionov Vsh, density and neutron-density porosity, Wyllie and Raymer–Hunt–Gardner sonic porosity, Archie Sw, Gardner, Castagna), ML (eight scikit-learn models, three hybrids, 1D U-Net and 1D FNO in PyTorch, blocked and random CV, nested tuned search), statistics, conformal intervals, Monte-Carlo reserves, curve fitting (linear, polynomial, power, exponential, logistic S-curve), seismic tools (Ricker, Backus, SEG-Y write, ZFP), and Plotly visualisation. Library status in the build environment: installed and exercised were segyio, seismic-zfp, rockphypy, gstools, xtgeo, neqsim, open3d, pyntcloud, pyvista, lasio, torch; installed but not exercised beyond import were obspy, pygmi, petropy, petrocalc, open-petro-elastic, rock-physics-open, fmu-pem, petropt, santex, pide, opm, resdata. **Not installable:** surfquake and PointCloudSeismicInterpretation (not found on PyPI). The app was tested headlessly (load, benchmark, SEG-Y/ZFP, all visualisation modes) with no exceptions.

# 3. Design of the evaluation

- **Task A:** predict DTS (shear slowness) from DTC, GR, TNPH, RHOB and log RT; n = 1,338 samples, 12,795–13,477 ft. Reference: the Castagna mudrock line (generic, not calibrated to this well).
- **Task B:** predict RHOB from DTC and GR only (the inputs available over the whole section).
- **Validation:** spatially blocked 5-fold (15 contiguous depth blocks, a 10 ft buffer excluded from training around every test block) and, for contrast, random 5-fold. Stack weights are learned by inner blocked CV inside each training set.
- **Significance:** paired t and Wilcoxon on squared errors (sample level), Holm adjustment, Nadeau–Bengio corrected t on fold RMSE, moving-block bootstrap CI, residual goodness-of-fit tests, OLS F-test.
- **Uncertainty:** split-conformal intervals with calibration done on whole depth blocks (α = 0.10, 10 random calibration draws).

# 4. Results

## 4.1 Accuracy (Task A, DTS, µs/ft)

| Model | RMSE | MAE | R2 | adjR2 | Bias | MAPE | CCC | RMSE (random CV) |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Hybrid-Avg(ET,GB,RF) | 4.388 | 3.34 | 0.974 | 0.973 | 0.159 | 2.13 | 0.987 | 3.052 |
| ExtraTrees | 4.46 | 3.401 | 0.973 | 0.973 | 0.104 | 2.151 | 0.987 | 3.051 |
| GradBoost | 4.494 | 3.417 | 0.972 | 0.972 | 0.221 | 2.175 | 0.987 | 3.2 |
| RandomForest | 4.665 | 3.479 | 0.97 | 0.97 | 0.151 | 2.239 | 0.986 | 3.205 |
| Hybrid-Physics | 4.685 | 3.43 | 0.97 | 0.97 | -0.283 | 2.179 | 0.986 | 3.224 |
| GP(RBF) | 5.324 | 3.772 | 0.961 | 0.961 | 0.027 | 2.433 | 0.981 | 3.359 |
| HistGB | 5.349 | 4.076 | 0.961 | 0.961 | 0.087 | 2.561 | 0.981 | 3.078 |
| Hybrid-Stack | 5.615 | 4.1 | 0.957 | 0.957 | -0.187 | 2.511 | 0.979 | 3.351 |
| Ridge | 5.882 | 4.416 | 0.952 | 0.952 | -0.1 | 2.716 | 0.977 | 4.73 |
| MLP(32,32) | 5.954 | 4.518 | 0.951 | 0.951 | 0.07 | 2.813 | 0.977 | 4.513 |
| FNO1D | 6.23 | 4.769 | 0.947 | 0.946 | -0.135 | 2.897 | 0.974 | n/a |
| SVR | 6.579 | 4.567 | 0.941 | 0.94 | -0.662 | 2.715 | 0.969 | 4.229 |
| UNet1D | 6.619 | 4.857 | 0.94 | 0.94 | -0.026 | 2.934 | 0.969 | n/a |
| Castagna-mudrock (industry empirical) | 10.633 | 8.657 | 0.845 | 0.844 | 5.778 | 5.838 | 0.91 | 10.633 |

![RMSE by model: random versus spatially blocked CV](results/fig/f2_rmse.png)

Findings. (i) Every learned model beats the generic Castagna line decisively (RMSE 4.4 versus 10.6). (ii) Random CV understates error by roughly 30%: ExtraTrees 3.05 random against 4.46 blocked. (iii) The best blocked scores come from tree ensembles; the simple average of ExtraTrees, gradient boosting and random forest was best (RMSE 4.39, 95% block-bootstrap CI 3.86–5.00). (iv) The inner-CV **stacked** hybrid (5.6) did **not** beat the best single trees: its weights swung between folds (Ridge 0.2–1.0), a sign that four inner blocked folds on 1,300 autocorrelated points are too few to estimate weights reliably. (v) The physics-residual hybrid (Castagna prior plus gradient-boosted residual) reached 4.69, about as good as random forest, but not better than the plain trees. (vi) The 1D U-Net and FNO (6.6 and 6.2) were competitive with ridge and MLP but not with trees; with ~1,300 samples and few epochs this is the expected ordering, not a verdict on deep learning in general.

![Observed versus predicted, residuals versus depth, Q-Q](results/fig/f3_diag.png)

## 4.2 Attempted improvements

| Model | RMSE | MAE | R2 | Bias |
|:--|:--|:--|:--|:--|
| ExtraTrees+context+tuned | 4.632 | 3.541 | 0.971 | 0.499 |
| GradBoost+context+tuned | 4.881 | 3.69 | 0.967 | 0.498 |
| ExtraTrees+context | 4.675 | 3.575 | 0.97 | 0.554 |
| Ridge+context | 6.542 | 4.867 | 0.941 | 0.085 |
| Hybrid-Stack+context | 5.879 | 4.358 | 0.953 | 0.292 |

Adding rolling-mean and gradient context features and tuning hyper-parameters in a nested blocked search **did not help**: the tuned ExtraTrees (4.63) was significantly worse than the untuned baseline in a paired test (mean squared-error difference -2.20, p = 0.0009; Cohen's d_z = -0.09, a negligible effect). The context features add a positive bias (+0.5 µs/ft). The only improvement that held was model averaging (4.39 versus 4.46 for ExtraTrees), which is within noise.

## 4.3 Significance and goodness of fit

Sample-level paired tests of each model against the Castagna line:

| Model | mean_sq_err_diff | p_t | p_wilcoxon | cohens_dz | p_t_holm |
|:--|:--|:--|:--|:--|:--|
| Ridge | 78.466 | 6.8e-90 | 3.1e-70 | 0.594 | 2.7e-89 |
| RandomForest | 91.299 | 2.5e-126 | 2.5e-122 | 0.73 | 2.2e-125 |
| ExtraTrees | 93.168 | 2.4e-122 | 4.1e-114 | 0.716 | 1.9e-121 |
| GradBoost | 92.865 | 6.8e-131 | 2.6e-117 | 0.747 | 6.8e-130 |
| HistGB | 84.455 | 7.0e-100 | 2.9e-85 | 0.633 | 4.9e-99 |
| SVR | 69.786 | 1.3e-46 | 2.8e-61 | 0.407 | 2.7e-46 |
| MLP(32,32) | 77.613 | 6.9e-71 | 9.1e-55 | 0.517 | 2.1e-70 |
| GP(RBF) | 84.714 | 3.7e-96 | 3.1e-109 | 0.618 | 1.9e-95 |
| Hybrid-Stack | 81.538 | 9.6e-97 | 1.7e-78 | 0.621 | 5.8e-96 |
| Hybrid-Physics | 91.114 | 1.7e-135 | 6.0e-114 | 0.763 | 2.0e-134 |
| Hybrid-Avg(ET,GB,RF) | 93.806 | 2.2e-131 | 5.1e-123 | 0.748 | 2.5e-130 |

These p-values treat 1,338 autocorrelated samples as independent and are therefore **over-confident**. The residuals show strong autocorrelation (Ljung–Box p ≈ 0 for every model), so the fold-level test is the defensible one: the Nadeau–Bengio corrected t for Hybrid-Avg against ridge is t = 1.48, p = 0.21. **With five folds, the advantage of the trees over ridge is not statistically significant**, although the block-bootstrap intervals separate them from the Castagna line (9.5–11.6) and ridge (4.9–6.8) only partly (the Hybrid-Avg interval 3.9–5.0 overlaps ridge's).

Residual diagnostics:

| Model | Shapiro_W | Shapiro_p | KS_D | KS_p | Skew | ExcessKurt | DurbinWatson | Lag1_autocorr | Chi2_p |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Hybrid-Avg(ET,GB,RF) | 0.981 | 3.0e-12 | 0.037 | 5.3e-02 | 0.023 | 1.941 | 0.281 | 0.859 | 2.0e-02 |
| Ridge | 0.958 | 4.1e-19 | 0.047 | 5.7e-03 | 0.944 | 3.028 | 0.178 | 0.911 | 1.8e-03 |
| Castagna-mudrock (industry empirical) | 0.941 | 1.1e-22 | 0.101 | 2.5e-12 | 0.333 | 0.056 | 0.04 | 0.972 | 1.6e-69 |

Residuals are not normal (Shapiro p < 1e-11), mildly skewed with heavy tails and strongly autocorrelated (Durbin–Watson well below 2). The OLS baseline has F = 8447 (p ≈ 0), R² = 0.969, adjusted R² = 0.969; coefficients:

| Model | coef | t | p |
|:--|:--|:--|:--|
| const | -105.4545 | -15.6757 | 5.9e-51 |
| DTC_JN | 2.3497 | 47.4636 | 1.2e-288 |
| GR_JN | 0.0665 | 10.1619 | 2.0e-23 |
| TNPH | 55.6226 | 15.168 | 4.7e-48 |
| RHOB | 18.7065 | 10.2389 | 9.8e-24 |
| LRT | -8.6629 | -5.2335 | 1.9e-07 |

## 4.4 Calibrated intervals (α = 0.10)

| Model | PICP_mean | PICP_sd | width_mean | frac_p_lt_05 |
|:--|:--|:--|:--|:--|
| Hybrid-Avg(ET,GB,RF) / abs | 0.851 | 0.059 | 12.979 | 0.8 |
| Hybrid-Avg(ET,GB,RF) / adaptive | 0.941 | 0.038 | 15.665 | 0.6 |
| Hybrid-Stack / abs | 0.795 | 0.12 | 14.979 | 0.8 |
| Hybrid-Stack / adaptive | 0.947 | 0.034 | 19.77 | 0.8 |
| Hybrid-Physics / abs | 0.847 | 0.077 | 13.485 | 0.8 |
| Hybrid-Physics / adaptive | 0.945 | 0.04 | 16.817 | 0.8 |

![Empirical coverage versus nominal](results/fig/f4_conf.png)

Plain absolute-residual conformal intervals on blocked data **under-cover** (PICP 0.80–0.85 against 0.90), because depth blocks are not exchangeable, which is the failure mode the proposal predicted. The locally adaptive variant over-covers slightly (0.94–0.95) with 20–30% wider intervals. Neither is exactly calibrated; the adaptive one is the safer choice for reserve work.

## 4.5 Density prediction from DT and GR (Task B)

| Model | RMSE | MAE | R2 | Bias |
|:--|:--|:--|:--|:--|
| Ridge | 0.0897 | 0.0718 | 0.6323 | -0.0046 |
| RandomForest | 0.0817 | 0.0472 | 0.6944 | 0.0064 |
| GradBoost | 0.0811 | 0.0463 | 0.6989 | 0.0081 |
| MLP(32,32) | 0.1009 | 0.0595 | 0.5348 | 0.0114 |
| Hybrid-Stack | 0.0796 | 0.0493 | 0.7103 | 0.0031 |
| Hybrid-Physics | 0.0835 | 0.0477 | 0.6814 | 0.0067 |
| Gardner (industry empirical) | 0.1785 | 0.1691 | -0.4564 | 0.0198 |

Gardner's relation is biased and worse than a constant-density guess here (R² < 0), whereas trees reach R² ≈ 0.70, so a DT/GR-only density log is a usable but weak fill for the 2,300 ft of section that lacks RHOB (RMSE 0.08 g/cc against a standard deviation of about 0.15 g/cc).

## 4.6 Rock physics and fits

![Well data against soft-sand, stiff-sand and constant-cement templates](results/fig/f6_rp.png)

The well points (Vp/Vs 1.6–2.2) sit above the stiff-sand and constant-cement curves and far below the soft-sand template, which is consistent with a consolidated frame; they do not by themselves indicate gas, because the templates assume 80% water saturation and generic quartz moduli. Template inputs (quartz moduli, coordination number 8, 20 MPa, 80% brine) are generic, not fitted to this well.

Fit comparison, DTS against DTC:

| Model | k | R2 | RMSE | AIC | BIC |
|:--|:--|:--|:--|:--|:--|
| poly3 | 4.0 | 0.9199 | 7.6686 | 5597.8819 | 5618.778 |
| S-curve (logistic) | 4.0 | 0.9181 | 7.7552 | 5628.6998 | 5649.5959 |
| poly2 | 3.0 | 0.9141 | 7.9435 | 5692.5372 | 5708.2093 |
| power | 3.0 | 0.9131 | 7.9894 | 5708.3407 | 5724.0128 |
| exponential | 3.0 | 0.9127 | 8.0082 | 5714.8036 | 5730.4756 |
| linear | 2.0 | 0.899 | 8.6116 | 5912.1369 | 5922.5849 |
| logarithmic | 2.0 | 0.8877 | 9.0815 | 6057.9085 | 6068.3565 |

A cubic polynomial and the logistic S-curve are indistinguishable (ΔAIC ≈ 31 against 0 favours the cubic, but both explain ~92%); linear is clearly worse (ΔAIC ≈ 314). The tree models (R² 0.97) beat every single-variable fit because DTS depends on the other logs as well.

![3D scatter with colour and size encodings (5D)](results/fig/f8_nd.png)

## 4.7 Reserves (illustrative only)

Net-reservoir statistics (Vsh < 0.35, φ > 0.10): n = 635 samples, NTG = 0.47, mean φ = 0.235, mean Sw = 0.49. Area (12 km²), gross thickness (60 m) and Bo (1.25) are **placeholders**; Sw uses Archie with Rw = 0.05 and no core calibration.

| Model | P90 | P50 | P10 | mean | URI |
|:--|:--|:--|:--|:--|:--|
| Well-only (field sd = logged variability) | 124.77 | 198.27 | 298.71 | 206.99 | 0.88 |
| Hybrid (residual sd from blocked CV) | 136.06 | 201.37 | 281.66 | 206.03 | 0.72 |

![S-curves of the Monte-Carlo STOIIP](results/fig/f5_scurve.png)

Shrinking the property spread by the ML residual ratio narrows the P90–P10 range by about 16% (URI 0.88 to 0.72) with an unchanged P50. This is an **assumed** shrinkage, not a measured one: it shows how the framework propagates reduced property error, not that Soku-13 reduces field reserve uncertainty. Area and thickness, not φ or Sw, dominate real reserve uncertainty.

# 5. Comparison with industry benchmarks

Against published empirical relations, which are what an open study can honestly compare to: the Castagna line is biased by +5.8 µs/ft and has RMSE 10.6; trees cut that by 58%. A locally calibrated linear model (ridge, RMSE 5.9) captures most of that gain, so **local calibration, not machine learning per se, accounts for roughly three quarters of the improvement (10.6 → 5.9 of the 10.6 → 4.4 total)**; the trees add a further ~25% over ridge. No commercial-software outputs (Petrel, RokDoc, Interactive Petrophysics) were available, so no vendor comparison is claimed; the app has an upload slot for such curves. Published ML studies on well-log property prediction report similar leave-well-out degradation relative to random splits (see Chapter 2 of the proposal; several of those sources are unverified).

# 6. Interpretation and discussion

1. **Validation design dominates the conclusion.** The random-versus-blocked gap (≈30% in RMSE) is larger than the gap between most competing ML models.
2. **A hybrid is not automatically better.** Simple averaging worked; inner-CV stacking did not with this little data, and physics-residual hybrids matched but did not beat plain trees. This confirms the earlier synthetic finding that gains from hybrid structure depend on data volume and field nonlinearity.
3. **Uncertainty is the weak point.** Calibration on non-exchangeable depth blocks is imperfect; coverage of 0.94 with adaptive intervals is conservative but acceptable, 0.85 with plain intervals is not.
4. **The reserve consequence is indirect.** DTS and density errors affect impedance and AVO, not volumetrics directly; porosity and Sw need core and a calibrated Rw before the Monte-Carlo can be used for decisions.

# 7. Limitations and next steps

- One well; no independent blind well, so no leave-well-out test: please add LAS files for other wells (the three A-FIELD LQC files arrived empty).
- No seismic volume: the seismic-integration code paths run on a synthetic volume only. Upload the SEG-Y to test the loader on real data.
- Five folds give weak power for fold-level tests; use more wells for leave-well-out CV.
- U-Net and FNO were trained briefly on ~1,000 samples; they need more wells.
- Conformal guarantees assume exchangeability, which depth blocks violate.
- Reference list is from memory and unverified (see REFERENCES.md); the surfquake and PointCloudSeismicInterpretation packages could not be installed.
- The 7D–9D displays are visual encodings (colour, size, symbol, animation, facets), not geometric spaces.

# References

See `REFERENCES.md` (APA 7, unverified) and the Chapter 2 reference list of the proposal.
