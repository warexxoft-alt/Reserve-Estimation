# Chapter 4  Results and Discussion

## 4.1 Introduction and organisation of the chapter

This chapter reports, tests and interprets the results obtained by executing the Soku-13 implementation suite (Streamlit application with eleven tabs plus the batch drivers `experiments.py` and `thesis_figs.py`) under every option exposed by its tabs. Eleven scenario families (S1–S11) were run: validation scheme × fold number × buffer width (S1); density prediction (S2); feature ablation, permutation importance and ten randomised blocked repetitions (S3); learning curve and deep-network epochs (S4); conformal-interval design (S5); reserve-scenario grid (S6); rock-physics grid (S7); synthetic seismic, SEG-Y/ZFP compression and Backus averaging (S8); curve-family fitting (S9); net-pay, variogram, kriging, gross rock volume (GRV) and gas PVT (S10); and library audit (S11). All figures were exported at 400 dpi on a white background without grid lines, with fonts of at least 12 pt and 1.0 pt line and outline widths; every figure and subplot is lettered (a), (b), … and discussed individually. Numbered tables (4.1–4.28) report the corresponding numerical output.

The chapter proceeds from the data (Section 4.3) through rock physics and seismic forward modelling (4.4), shear-slowness prediction (Task A, Sections 4.5–4.8), density prediction (Task B, 4.9), predictive uncertainty (4.10), reserve uncertainty (4.11), curve-family and geostatistical analysis (4.12–4.13), multidimensional visualisation (4.14), software audit (4.15), cross-benchmark comparison (4.16), hypothesis testing (4.17), cross-well validation with the additional Soku wells (4.18), multi-well scenarios (4.19), probabilistic, Bayesian and optimisation models (4.20), geostatistics (4.21), three-dimensional VTK export (4.22), Optuna enhancement of Task A (4.23), software coverage (4.24), new benchmarks and synthesis (4.25), and limitations (4.26). Statistical conventions: α = 0.05; Holm (1979) step-down adjustment for multiplicity; RMSE and MAE in µs/ft for DTS and g/cc for RHOB; "blocked" refers to depth-blocked cross-validation with a buffer around held-out blocks (Roberts et al., 2017), "random" to conventional shuffled k-fold.

**Scope statement.** Tasks A and B, and all analyses up to Section 4.17, use a single well (Soku-13), the only well with shear slowness. Logs for Soku-26, -30 and -32 (compressional slowness, density, gamma ray, resistivity, caliper; no shear slowness) arrived later and are used only for density (Task B) in Sections 4.18–4.22 (leave-one-well-out tests, probabilistic models, geostatistics and VTK export). No SEG-Y or UNRST file was attached and the proprietary IPDB files could not be parsed, so seismic and reservoir-grid results are forward-model or synthetic demonstrations and are labelled as such; they are not field validations.

## 4.2 Experimental protocol and data inventory

**Table 4.1.** Data inventory and usage status.

| File | Type | Content | Status |
|---|---|---|---|
| Soku_13las.las | Well log | 6,281 samples, 10,436–13,576 ft, 15 curves | Used (analysis window 12,795–13,480.5 ft) |
| SOKU-013.pth | Deviation / time-depth path (4PL records) | x, y (m), TWT (ms), MD (ft) at two datums | Used (plan view, MD–time) |
| DEV_13.ascii | Baker Atlas directional survey, Soku 13 Re-Drill | MD, inclination, azimuth, TVD, N–S, E–W (ft) | Read; inclination ≤ 10.6°, TVD–MD ≤ 12 ft |
| soku-013_chk / SOKU-13_chk .vel | Checkshot (two-way / one-way time) | 28 levels, 4,749–13,438 ft | Used for time–depth QC (Section 4.18) |
| tz_CheckShot (Soku-26) | Time–depth table | to 11,547 ft | Read; not used in models |
| SOKU_NORTH_2X_LIS_043_1.las | Formation-tester (time-indexed) | time domain | Loaded; not depth-compatible |
| A-FIELD LQC (Soku-26, -30, -32) | Edited logs: CALI, DEN, DT, GR, RT | 24,402–26,002 samples at 0.5 ft; no DTS | Used for cross-well density (Section 4.18) |
| SEG-Y / UNRST | Seismic / simulator | not attached | Synthetic SEG-Y and ZFP substituted |
| IPDB .dat/.hbk/.history; .rok | Proprietary / ROKDOC archive | – | Not parsed |

Two supervised tasks were defined. **Task A** predicts shear slowness DTS (µs/ft) from compressional slowness DTC, gamma ray GR, neutron porosity TNPH, bulk density RHOB and log10 deep resistivity (log10 RT); n = 1,338 complete samples (0.5-ft sampling), with the Castagna et al. (1985) mudrock relation as the industry reference. **Task B** predicts RHOB from DTC and GR (n = 1,372), with Gardner et al. (1974) as reference. Twelve model families were compared: Ridge, Random Forest (RF), Extra-Trees (ET), Gradient Boosting (GB), Histogram GB, SVR, MLP(32,32), Gaussian-process regression (GP, RBF), non-negative stacking (Wolpert, 1992; Breiman, 1996) (Hybrid-Stack), physics-informed residual learning (Castagna prior plus GB residual; Hybrid-Physics), an equally weighted mean of ET, GB and RF (Hybrid-Avg), and 1-D U-Net and Fourier-neural-operator (FNO) networks (Ronneberger et al., 2015; Li et al., 2021).

**Dataset used for validation (summary).** Every validation result in this chapter derives from one source file, `Soku_13las.las`: 6,281 depth samples at 0.5 ft over 10,436–13,576 ft and 15 curves, of which 1,372 samples (12,795–13,480.5 ft; 685.5 ft) carry all sonic, gamma, density, neutron and resistivity curves. Task A uses 1,338 complete samples and Task B 1,372. Blocked cross-validation divides the window into 15 depth blocks assigned round-robin to five folds (about 268 test samples per fold), with a 10-ft buffer removed around each test block unless stated. For Task A there is no independent hold-out well (the other wells have no shear slowness); Section 4.18 adds a leave-one-well-out density test with three further wells. There is no core data and no field reserve outcome; the Task A validation is therefore *within-well and interpolative* by construction (Section 4.19).

## 4.3 Data characteristics and petrophysical results

![**Figure 4.1.** Well-log suite for Soku-13 over the analysis window. (a) GR; (b) DTC; (c) DTS; (d) RHOB; (e) TNPH; (f) log-scaled RT; (g) neutron–density porosity φN-D; (h) water saturation Sw (Archie).](thesis/fig/Fig4_1_logs.png){width=6.4in}

**Table 4.2.** Descriptive statistics of the analysis window (12,795–13,480.5 ft).

| Curve | count | mean | std | min | median | max |
|---|---|---|---|---|---|---|
| GR_JN | 1372 | 74.516 | 38.190 | 14.021 | 97.317 | 141.021 |
| DTC_JN | 1372 | 87.434 | 6.912 | 74.603 | 86.082 | 102.545 |
| DTS_JN | 1372 | 161.724 | 27.112 | 118.031 | 152.204 | 228.941 |
| RHOB | 1372 | 2.365 | 0.148 | 2.110 | 2.345 | 2.600 |
| TNPH | 1349 | 0.293 | 0.105 | 0.140 | 0.250 | 0.570 |
| RT | 1361 | 3.093 | 1.340 | 0.630 | 3.120 | 9.490 |
| PHIND | 1349 | 0.255 | 0.049 | 0.118 | 0.246 | 0.407 |
| SW | 1338 | 0.542 | 0.091 | 0.238 | 0.544 | 1 |
| VSH | 1372 | 0.485 | 0.407 | 0 | 0.634 | 0.996 |

**Interpretation of Figure 4.1.** *(a) GR* spans 14–141 gAPI (mean 74.5, median 97.3); the median exceeds the mean by about 23 gAPI, i.e. the distribution is left-skewed and bimodal, with clean, low-GR sand intervals (near 12,900, 12,950, 13,110–13,270 and 13,370 ft) alternating with thick high-GR shale. *(b) DTC* ranges 74.6–102.5 µs/ft; it mirrors GR, with the fastest (lowest-slowness) values in the sands. *(c) DTS* (118–229 µs/ft, coefficient of variation 16.8 %) has the largest dynamic range of the sonic pair and follows the same lithological alternation. *(d) RHOB* (2.11–2.60 g/cc) is lowest in the sands, consistent with higher porosity. *(e) TNPH* (0.14–0.57) is high in shales (bound water) and low in the sands, consistent with gas-affected neutron response in the porous intervals. *(f) RT* (0.63–9.49 Ω·m) is low overall, which, together with moderate φN-D (mean 0.255), explains the mid-range Sw (mean 0.542, range 0.24–1.00) in panel *(h)*. The strong inter-curve coupling visible by eye is quantified in Table 4.24 and Figure 4.19c. The abrupt, spike-like excursions of Sw towards unity are most likely thin-bed or borehole-edge artefacts where RT is low; they were retained because Sw is not a model input.

![**Figure 4.2.** Data-quality control. (a) Valid-sample percentage per curve; (b) well-path plan view; (c) measured depth versus the z column of the path file (two-way time, ms).](thesis/fig/Fig4_2_QC_path.png){width=6.4in}

**Interpretation of Figure 4.2.** *(a)* Only DTC, DTS and GR are populated over the full logged interval (valid fractions about 98 %, 98 % and 90 %); RHOB, TNPH and the ten array-resistivity curves are populated for only about 22–24 % of the file, which is why the analysis window starts at 12,795 ft. This coverage constraint reduces the usable sample from 6,281 to 1,372 and, after requiring complete Sw, to 1,338, and it bounds the achievable training-set size (see Fig. 4.12a). *(b)* The plan view shows a gently deviated well (ΔEasting ≈ −44 m, ΔNorthing ≈ −12 m); the Baker Atlas survey (DEV_13) gives a similar easting drift (≈ −153 ft) and a ≤ 10.6° maximum inclination. *(c)* **Correction to an earlier draft:** the z column of the path file is two-way time in ms (≈ 2.6 s at ≈ 10,500 ft, consistent with the checkshot 2.55–2.64 s), not metres of vertical depth, and the two MD columns differ by the 48-ft datum shift. Panel (c) therefore shows the MD–time relation, which is monotonic and nearly linear. Vertical depth follows from DEV_13, where TVD differs from MD by 12 ft at most (13,558 ft MD → 13,546 ft TVD, 0.09 %), so reporting results in MD introduces negligible error.

![**Figure 4.3.** Petrophysical analysis. (a) Histogram of Larionov volume of shale; (b) φN-D–Sw crossplot coloured by Vsh; (c) net-to-gross heat-map versus Vsh and φ cut-offs; (d) acoustic impedance–Vp/Vs crossplot coloured by φN-D.](thesis/fig/Fig4_3_petrophysics.png){width=6.4in}

**Table 4.3.** Net-to-gross (NTG) at Sw ≤ 0.65 as a function of Vsh and porosity cut-offs (S10).

| Vsh cut-off | φ ≥ 0.06 | φ ≥ 0.08 | φ ≥ 0.1 | φ ≥ 0.12 | φ ≥ 0.15 |
|---|---|---|---|---|---|
| 0.200 | 0.417 | 0.417 | 0.417 | 0.417 | 0.417 |
| 0.300 | 0.456 | 0.456 | 0.456 | 0.456 | 0.456 |
| 0.400 | 0.474 | 0.474 | 0.474 | 0.474 | 0.474 |
| 0.500 | 0.488 | 0.488 | 0.488 | 0.488 | 0.488 |

*Net-pay population for the reference cut-offs (Vsh, φ, Sw): n = 635 samples, NTG = 0.471, φ = 0.235 ± 0.024, Sw = 0.486 ± 0.057.*

**Interpretation of Figure 4.3.** *(a)* The Vsh histogram is strongly bimodal: about 290 samples have Vsh ≈ 0 and about 225 have Vsh ≈ 1, with a secondary mode near 0.75–0.85. The bimodality justifies treating the interval as a sand–shale sequence and explains why a single global regression underfits (Section 4.5). *(b)* The φN-D–Sw crossplot resolves two clusters: a clean-sand cluster (dark, Vsh < 0.2) at φ ≈ 0.19–0.28 with Sw ≈ 0.4–0.55, falling along a negative φ–Sw trend, and a shaly cluster (yellow–green, Vsh > 0.6) at φ ≈ 0.20–0.37 and Sw ≈ 0.55–0.7 where clay-bound water inflates both φN-D and apparent Sw. *(c)* NTG is insensitive to the porosity cut-off over 0.06–0.15 (each row is constant) because virtually all samples that pass the Vsh and Sw tests already exceed φ = 0.15, but it increases monotonically with the Vsh cut-off: 0.417, 0.456, 0.474 and 0.488 for Vsh ≤ 0.2, 0.3, 0.4 and 0.5 (a 17 % relative gain from the strictest to the loosest cut). The Vsh cut-off is therefore the dominant net-pay parameter, an observation carried into the reserve analysis (Fig. 4.15b). *(d)* In the AI–Vp/Vs plane, the data fall into a lower-Vp/Vs, higher-AI branch (Vp/Vs ≈ 1.55–1.85, AI ≈ 7,500–10,000 g/cc·m/s; low φN-D, clean/gas-bearing sands) and a higher-Vp/Vs branch (≈ 1.9–2.25, AI ≈ 7,400–9,000; high φN-D, shale). The separation of Vp/Vs by about 0.3 between the branches is the elastic signature that a seismic inversion would exploit.

## 4.4 Rock-physics and seismic forward modelling

![**Figure 4.4.** Rock-physics templates (rockphypy) with Soku-13 data. (a) Vp versus porosity for soft-sand (solid), stiff-sand (dashed) and constant-cement (dotted) models, colour = Sw (0.2, 0.5, 0.8, 1.0); (b) AI–Vp/Vs template with the well data; (c) effective-pressure sensitivity of the soft-sand model; (d) coordination-number (Cn) sensitivity.](thesis/fig/Fig4_4_rockphysics.png){width=6.4in}

**Table 4.4.** Rock-physics model output at φ = 0.20, 20 MPa effective pressure, Cn = 8 (from the 3,456-case grid, S7).

| Model | Vp, Sw=0.2 (m/s) | Vp, Sw=1.0 (m/s) | Δ Vp (%) | Vp/Vs, Sw=0.2 | Vp/Vs, Sw=1.0 |
|---|---|---|---|---|---|
| constant cement | 3607 | 3773 | 4.6 | 1.5 | 1.6 |
| soft sand | 904 | 2082 | 130.3 | 1.8 | 4.3 |
| stiff sand | 3925 | 4011 | 2.2 | 1.5 | 1.6 |

**Interpretation of Figure 4.4.** *(a)* All three models decrease monotonically with porosity; from φ = 0.05 to 0.36 the stiff-sand and constant-cement Vp fall from about 5,500 m/s to about 1,800–2,900 m/s, whereas soft-sand Vp spans about 1,800 → 700 m/s at Sw = 0.2 and about 3,100 → 1,700 m/s at Sw = 1.0. Fluid substitution is thus pronounced only in the soft-sand (unconsolidated) branch: at φ = 0.20 Vp rises 130 % from Sw = 0.2 to 1.0 in the soft-sand model but only 2.2 % (stiff sand) and 4.6 % (constant cement) in the cemented models (Table 4.4), as expected from Gassmann (1951) theory because the dry-frame bulk modulus of a cemented rock dominates the fluid-saturated modulus. *(b)* The well data (grey) lie between roughly 7,500 and 10,200 g/cc·m/s in AI and at Vp/Vs of 1.5–2.3, i.e. on the cemented/stiff side of the template and well outside the soft-sand line (AI 2,600–7,000), indicating that Soku-13 reservoir sands are consolidated and that unconsolidated-sand models should not be used for inversion here. The points with Vp/Vs > 1.9 are shales and cannot be represented by a sand template. *(c)* Increasing effective pressure from 10 to 40 MPa raises soft-sand Vp (grid mean 1494 → 1597 m/s, +6.9 %), a weak dependence relative to the porosity effect. *(d)* Raising Cn from 6 to 10 raises mean soft-sand Vp from 1505 to 1581 m/s (+5.0 %). Porosity, followed by saturation (soft-sand branch only), is the controlling variable; pressure and Cn are second-order, which agrees with the standard sensitivity hierarchy in Mavko et al. (2009).

![**Figure 4.5.** Seismic forward modelling and data-management tests. (a) Ricker wavelets, 20–70 Hz; (b) synthetic traces for the four wavelets; (c) amplitude spectra of the synthetics; (d) synthetic cross-section (24 × 24 volume); (e) ZFP nominal compression ratio (left axis) and SNR (right axis, red) versus bits per voxel; (f) Backus-averaged versus arithmetic-mean AI versus block thickness.](thesis/fig/Fig4_5_seismic.png){width=6.4in}

**Table 4.5.** SEG-Y → ZFP compression test on the synthetic volume (576 traces) and Backus-averaging test.

| Bits per voxel | Nominal ratio (32/bits) | RMSE | SNR (dB) |
|---|---|---|---|
| 2 | 16 | 0.0054 | 13.0333 |
| 4 | 8 | 0.0017 | 23.3373 |
| 8 | 4 | 1.0e-04 | 47.3199 |
| 16 | 2 | 4.0e-07 | 95.5610 |

*Measured file-size ratio was 1.74 for every setting because the 240-byte trace headers of this small volume dominate the compressed file; the nominal ratio is therefore reported. RMSE is in normalised amplitude units.*

**Table 4.6.** Backus averaging versus arithmetic averaging of the well-derived AI.

| Samples | Thickness (ft) | Vp RMSE vs arithmetic (m/s) | AI Backus | AI arithmetic | AI bias (%) |
|---|---|---|---|---|---|
| 1 | 0.500 | 1.9e-13 | 8270.769 | 8270.769 | 0 |
| 4 | 2 | 1.315 | 8269.759 | 8270.721 | -0.012 |
| 8 | 4 | 3.106 | 8266.275 | 8269.172 | -0.035 |
| 16 | 8 | 5.381 | 8260.240 | 8266.783 | -0.079 |
| 32 | 16 | 8.826 | 8249.319 | 8262.328 | -0.157 |

**Interpretation of Figure 4.5.** *(a)* The Ricker wavelets narrow as frequency increases, with main-lobe half-width about 25 ms at 20 Hz and about 7 ms at 70 Hz, setting the vertical resolution limit (≈ λ/4). *(b)* Synthetic traces computed from the Soku-13 reflectivity show progressively more oscillatory detail with frequency: the 20 Hz trace follows only the large-scale lithology cycles, whereas the 50–70 Hz traces add shorter-period structure. *(c)* The spectra confirm the dominant-frequency ordering (20 Hz wavelet: peak near 25 Hz; 50 Hz: near 55 Hz; 70 Hz: multi-peaked beyond 55 Hz) and show the additional spectral structure imposed by the reflectivity series. *(d)* The synthetic 24 × 24 volume displays a dipping, laterally continuous event pair between about 0.06 and 0.12 s, a deliberately simple geometry used to exercise the SEG-Y writer and the ZFP codec; it carries no geological information beyond the well-derived trace. *(e)* ZFP signal-to-noise ratio rises from 13.0 dB (2 bits) to 23.3, 47.3 and 95.6 dB (4, 8, 16 bits): gains of 5.2, 6.0 and 6.0 dB per added bit, i.e. approaching the 6.02 dB per bit expected of fixed-rate quantisation. Four bits (nominal 8:1) already deliver an SNR of 23 dB, adequate for visual interpretation; 8 bits (nominal 4:1, SNR 47 dB) is appropriate for quantitative attribute work. *(f)* Backus averaging lowers AI relative to arithmetic averaging, the gap growing from 0.96 at 2 ft to 13.0 g/cc·m/s at 16 ft (-0.16 %), and Vp deviates from the arithmetic average by up to 8.8 m/s (Table 4.6). The effect is small (< 0.3 %) for this well because the log is already smooth at the 16-ft scale, but it grows with thickness and should be applied when upscaling to seismic scale (Backus, 1962).

## 4.5 Shear-slowness prediction (Task A): accuracy of the model suite

![**Figure 4.6.** Task A accuracy under random and depth-blocked 5-fold validation. (a) RMSE (error bars: standard deviation over folds for blocked CV); (b) coefficient of determination R² (axis truncated at 0.80); (c) mean bias (predicted − observed).](thesis/fig/Fig4_6_accuracy.png){width=6.4in}

**Table 4.7.** Task A (DTS) out-of-fold metrics: random 5-fold versus depth-blocked 5-fold (10-ft buffer). RMSE, MAE and bias in µs/ft.

| Model | RMSE Random | MAE Random | R2 Random | RMSE Blocked | MAE Blocked | R2 Blocked | Bias blocked | CCC blocked |
|---|---|---|---|---|---|---|---|---|
| Ridge | 4.730 | 3.701 | 0.969 | 5.882 | 4.416 | 0.952 | -0.100 | 0.977 |
| RandomForest | 3.205 | 2.307 | 0.986 | 4.665 | 3.479 | 0.970 | 0.151 | 0.986 |
| ExtraTrees | 3.051 | 2.218 | 0.987 | 4.460 | 3.401 | 0.973 | 0.104 | 0.987 |
| GradBoost | 3.200 | 2.401 | 0.986 | 4.494 | 3.417 | 0.972 | 0.221 | 0.987 |
| HistGB | 3.078 | 2.275 | 0.987 | 5.349 | 4.076 | 0.961 | 0.087 | 0.981 |
| SVR | 4.229 | 3.133 | 0.975 | 6.579 | 4.567 | 0.941 | -0.662 | 0.969 |
| MLP(32,32) | 4.513 | 3.439 | 0.972 | 5.954 | 4.518 | 0.951 | 0.070 | 0.977 |
| GP(RBF) | 3.359 | 2.393 | 0.984 | 5.324 | 3.772 | 0.961 | 0.027 | 0.981 |
| Hybrid-Stack | 3.351 | 2.586 | 0.985 | 5.615 | 4.100 | 0.957 | -0.187 | 0.979 |
| Hybrid-Physics | 3.224 | 2.403 | 0.986 | 4.685 | 3.430 | 0.970 | -0.283 | 0.986 |
| Hybrid-Avg | 3.052 | 2.253 | 0.987 | 4.388 | 3.340 | 0.974 | 0.159 | 0.987 |
| Castagna (industry) | 10.633 | 8.657 | 0.845 | 10.633 | 8.657 | 0.845 | 5.778 | 0.910 |
| UNet1D | – | – | – | 6.619 | 4.857 | 0.940 | -0.026 | 0.969 |
| FNO1D | – | – | – | 6.230 | 4.769 | 0.947 | -0.135 | 0.974 |

**Interpretation of Figure 4.6 and Table 4.7.** *(a)* Under depth-blocked validation the ranking by RMSE is Hybrid-Avg (4.39 µs/ft) < ExtraTrees (4.46) < GradBoost (4.49) < RandomForest (4.67) ≈ Hybrid-Physics (4.69) < GP (5.32) ≈ HistGB (5.35) < Hybrid-Stack (5.61) < Ridge (5.88) ≈ MLP (5.95) < FNO (6.23) < SVR (6.58) ≈ U-Net (6.62) < Castagna (10.63). The best hybrid reduces the RMSE of the industry correlation by 58.7 % (10.63 → 4.39 µs/ft) and raises R² from 0.845 to 0.974. The Castagna error is identical under both schemes because the correlation has no fitted parameters, which provides a built-in control: any difference between the random and blocked bars is attributable to the learner, not to the data partition. The bars show fold-to-fold standard deviations of 0.2–0.5 µs/ft, which is comparable to the separation among the top four models; the ranking within the top tier is therefore not individually conclusive (formalised in Section 4.7). *(b)* R² is compressed into 0.94–0.974 for all learners, so R² discriminates poorly among competent models; RMSE and the Concordance Correlation Coefficient (Lin, 1989; CCC 0.987 for Hybrid-Avg versus 0.911 for Castagna) are the more informative indicators. *(c)* Castagna is biased by +5.78 µs/ft (over-prediction, about 3.6 % of mean DTS), which is 30 % of its mean-square error (MSE); the trained models are essentially unbiased (|bias| ≤ 0.28 µs/ft) except SVR (−0.66), whose ε-insensitive loss and RBF width compress extremes. Hence the principal failing of the empirical correlation at Soku-13 is a systematic lithology-dependent offset rather than random scatter; re-calibration of the correlation constants on local data would remove a large part of it, but not the non-linear structure captured by trees (Fig. 4.9).

## 4.6 Sensitivity to validation design

![**Figure 4.7.** Sensitivity of Task A RMSE to validation design. (a) RMSE versus number of folds k (solid = blocked, dashed = random); (b) RMSE versus buffer width around test blocks; (c) optimism of random CV, (blocked − random)/random RMSE (%).](thesis/fig/Fig4_7_validation.png){width=6.4in}

**Table 4.8.** Task A RMSE (µs/ft) across the validation grid (scheme, k, buffer b in ft); selected models (full 12-model grid in results2/S1_scheme_k_buffer.csv).

| Model | Blocked k=10, b=10 | Blocked k=10, b=30 | Blocked k=3, b=10 | Blocked k=5, b=0 | Blocked k=5, b=10 | Blocked k=5, b=30 | Random k=10, b=0 | Random k=3, b=0 | Random k=5, b=0 |
|---|---|---|---|---|---|---|---|---|---|
| Castagna (industry) | 10.63 | 10.63 | 10.63 | 10.63 | 10.63 | 10.63 | 10.63 | 10.63 | 10.63 |
| ExtraTrees | 4.19 | 5.15 | 5.83 | 4.23 | 4.44 | 5.78 | 3.00 | 3.20 | 3.04 |
| HistGB | 4.81 | 6.10 | 7.39 | 4.47 | 5.20 | 6.96 | 3.16 | 3.35 | 3.18 |
| Hybrid-Avg | 4.23 | 5.10 | 6.11 | 4.16 | 4.38 | 5.83 | 3.03 | 3.25 | 3.09 |
| Hybrid-Physics | 4.60 | 5.08 | 5.42 | 4.66 | 4.76 | 5.43 | 3.32 | 3.40 | 3.38 |
| Hybrid-Stack | 5.28 | 5.87 | 5.79 | 5.36 | 5.63 | 5.85 | 3.45 | 3.60 | 3.50 |
| RandomForest | 4.59 | 5.38 | 6.47 | 4.41 | 4.71 | 6.07 | 3.13 | 3.39 | 3.20 |
| Ridge | 5.69 | 6.02 | 5.93 | 5.80 | 5.88 | 5.95 | 4.74 | 4.74 | 4.73 |

**Table 4.9.** Optimism of random cross-validation at k = 5 (S1).

| Model | Random 5-fold | Blocked 5-fold, b = 10 | Optimism (%) |
|---|---|---|---|
| HistGB | 3.18 | 5.20 | 63.39 |
| Hybrid-Stack | 3.50 | 5.63 | 60.81 |
| GP(RBF) | 3.36 | 5.32 | 58.53 |
| SVR | 4.23 | 6.58 | 55.55 |
| RandomForest | 3.20 | 4.71 | 47.22 |
| ExtraTrees | 3.04 | 4.44 | 45.78 |
| Hybrid-Avg | 3.09 | 4.38 | 41.74 |
| Hybrid-Physics | 3.38 | 4.76 | 40.65 |
| GradBoost | 3.34 | 4.47 | 33.65 |
| MLP(32,32) | 4.51 | 5.95 | 31.92 |
| Ridge | 4.73 | 5.88 | 24.34 |
| Castagna (industry) | 10.63 | 10.63 | 0 |

**Interpretation of Figure 4.7 and Tables 4.8–4.9.** *(a)* Random-CV RMSE is nearly flat in k (ExtraTrees 3.20, 3.04, 3.00 µs/ft for k = 3, 5, 10) because every fold contains neighbours of its test samples, so extra training data merely tightens interpolation. Blocked-CV RMSE falls steeply from k = 3 to k = 5 (Hybrid-Avg 6.11 → 4.38; RF 6.47 → 4.71) and then flattens (k = 10: 4.23 and 4.59). At k = 3 each fold withholds one third of the interval (≈ 230 ft), forcing extrapolation across entire lithological cycles; the k = 3 result is a lower bound on performance that is not representative of in-fill prediction. Ridge is almost insensitive to k, as expected for a 6-parameter model. *(b)* Widening the buffer from 0 to 30 ft degrades every non-linear learner (Hybrid-Avg 4.16 → 4.38 → 5.83; ExtraTrees 4.23 → 4.44 → 5.78; RF 4.41 → 4.71 → 6.07), a rise of about 40 % across the range, whereas Ridge moves only from 5.80 to 5.95. This demonstrates that part of the apparent skill of tree ensembles at small buffers is memorisation of depth-adjacent samples that are separated by less than the autocorrelation length of the logs (the lag-1 residual autocorrelation is 0.86, Table 4.12); at b = 30 ft the learners converge to RMSE ≈ 5.8–6.1 µs/ft and their advantage over the linear model shrinks to about 0.1–0.2 µs/ft. Hybrid-Physics is the exception: its Castagna prior makes it the least sensitive non-linear model (4.66 → 4.76 → 5.43), and it is the best model at b = 30 ft for k = 3 and 5 (5.42, 5.43) and 10 (5.08). *(c)* Random CV overstates performance by 0 % (Ridge) to 63 % (HistGB); for the two leading models the optimism is 46 % (ExtraTrees) and 42 % (Hybrid-Avg). The more flexible the learner, the larger the optimism, with the exception of Castagna (0 %, no fitting). The magnitude is of the same order as the contrast reported for spatially structured ecological maps, where random 10-fold validation gave R² = 0.53 against 0.14 for spatial validation (Ploton et al., 2020), and it supports the recommendation of Roberts et al. (2017) to align the validation blocks with the dependence range of the data. Models should therefore be selected on the blocked metrics in Table 4.7, not on random-CV scores.

## 4.7 Statistical significance and model comparison

![**Figure 4.8.** Repeated randomised blocked cross-validation (10 repetitions of 5-fold blocked CV with different block-to-fold assignment). (a) Distribution of mean-fold RMSE per model; (b) mean rank (1 = best).](thesis/fig/Fig4_8_repeated.png){width=6.4in}

**Table 4.10.** Paired comparison of every model against Hybrid-Avg over ten randomised blocked-CV repetitions (Holm-adjusted).

| Model | Mean RMSE | SD | Δ vs Hybrid-Avg | Paired t | p (t, Holm) | p (Wilcoxon) | p (Wilcoxon, Holm) | Hybrid-Avg wins (of 10) |
|---|---|---|---|---|---|---|---|---|
| Castagna (industry) | 10.4766 | 0.0853 | 6.0089 | 112.5136 | 1.9e-14 | 0.0020 | 0.0215 | 10 |
| Ridge | 6.0379 | 0.2465 | 1.5702 | 31.4409 | 1.6e-09 | 0.0020 | 0.0215 | 10 |
| SVR | 6.1910 | 0.4443 | 1.7232 | 16.0389 | 5.0e-07 | 0.0020 | 0.0215 | 10 |
| MLP(32,32) | 5.7180 | 0.1886 | 1.2502 | 22.8039 | 2.6e-08 | 0.0020 | 0.0215 | 10 |
| HistGB | 5.1150 | 0.3031 | 0.6473 | 12.7890 | 3.1e-06 | 0.0020 | 0.0215 | 10 |
| GP(RBF) | 5.1946 | 0.3303 | 0.7268 | 7.7445 | 1.4e-04 | 0.0020 | 0.0215 | 10 |
| Hybrid-Stack | 5.0924 | 0.2568 | 0.6246 | 7.0063 | 2.5e-04 | 0.0020 | 0.0215 | 10 |
| Hybrid-Physics | 4.5579 | 0.1848 | 0.0902 | 2.0183 | 0.1486 | 0.1055 | 0.2109 | 7 |
| RandomForest | 4.9051 | 0.2576 | 0.4373 | 9.3770 | 3.7e-05 | 0.0020 | 0.0215 | 10 |
| GradBoost | 4.5833 | 0.2010 | 0.1155 | 5.2719 | 0.0015 | 0.0020 | 0.0215 | 10 |
| ExtraTrees | 4.5178 | 0.1878 | 0.0500 | 1.3344 | 0.2149 | 0.1309 | 0.2109 | 8 |

*Friedman test across the 12 models: χ² = 102.0, df = 11, p = 7.1e-17. With n = 10 the smallest attainable two-sided Wilcoxon p is 0.00195 (0.0215 after Holm over 11 comparisons).*

**Interpretation of Figure 4.8 and Table 4.10.** *(a)* Across ten different block-to-fold assignments, Hybrid-Avg has the lowest mean RMSE (4.47 ± 0.18 µs/ft) followed by ExtraTrees (4.52 ± 0.19), Hybrid-Physics (4.56 ± 0.18) and GradBoost (4.58 ± 0.20). The interquartile boxes of these four overlap almost completely; the Castagna box is a single point at 10.48 ± 0.09 µs/ft, because it has no training variance. SVR has the widest dispersion (SD 0.44; range 5.56–7.07), a sign of hyper-parameter sensitivity to fold composition. *(b)* The Friedman test rejects equal performance (χ² = 102.0, df = 11, p = 7.1e-17), and Hybrid-Avg attains the best mean rank (≈ 1.5), ahead of ExtraTrees (≈ 2.5) and Hybrid-Physics (≈ 2.9). Following Demšar (2006), the Friedman result licenses pairwise follow-up: after Holm correction, Hybrid-Avg is significantly better than every model except ExtraTrees (Δ = 0.050 µs/ft, p = 0.215, wins 8/10) and Hybrid-Physics (Δ = 0.090, p = 0.149, wins 7/10). It is, for example, better than GradBoost by 0.116 µs/ft (t = 5.27, Holm p = 0.0015) and than RF by 0.437 µs/ft (t = 9.38, p < 0.001). Hybrid-Stack (non-negative stacking) is worse than simple averaging by 0.62 µs/ft (t = 7.0, Holm p < 0.001): with 1,338 strongly autocorrelated samples, the weights learned by the inner blocked CV are noisy, and the unweighted mean acts as a lower-variance combiner. Conclusion: *a hybrid of tree ensembles is the best-performing model in rank terms, but its edge over a single ExtraTrees is of the order of 1 % of RMSE and is not statistically significant*; the dominant gain (≈ 59 %) is over the industry correlation.

**Table 4.11.** Sample-level paired tests of squared error versus the Castagna correlation (blocked 5-fold, n = 1,338).

| Model | Mean ΔSE vs Castagna (µs²/ft²) | Paired t | p (t, Holm) | p (Wilcoxon, Holm) | Cohen's d_z |
|---|---|---|---|---|---|
| Ridge | 78.466 | 21.729 | 2.7e-89 | 1.2e-69 | 0.594 |
| RandomForest | 91.299 | 26.713 | 2.2e-125 | 2.8e-121 | 0.730 |
| ExtraTrees | 93.168 | 26.186 | 1.9e-121 | 3.7e-113 | 0.716 |
| GradBoost | 92.865 | 27.314 | 6.8e-130 | 2.6e-116 | 0.747 |
| HistGB | 84.455 | 23.137 | 4.9e-99 | 1.7e-84 | 0.633 |
| SVR | 69.786 | 14.905 | 2.7e-46 | 8.4e-61 | 0.407 |
| MLP(32,32) | 77.613 | 18.914 | 2.1e-70 | 1.8e-54 | 0.517 |
| GP(RBF) | 84.714 | 22.616 | 1.9e-95 | 2.2e-108 | 0.618 |
| Hybrid-Stack | 81.538 | 22.698 | 5.8e-96 | 8.4e-78 | 0.621 |
| Hybrid-Physics | 91.114 | 27.916 | 2.0e-134 | 4.8e-113 | 0.763 |
| Hybrid-Avg | 93.806 | 27.377 | 2.5e-130 | 6.1e-122 | 0.748 |

*p-values reported as 0.000 are below 10⁻¹⁰⁰ for t-tests.*

**Interpretation of Table 4.11.** All 11 learners reduce the mean squared error relative to the Castagna correlation by 70–94 µs²/ft² (Cohen's d_z between 0.41 for SVR and 0.76 for Hybrid-Physics; Hybrid-Avg 0.75, t = 27.4). Effect sizes of 0.4–0.8 are medium-to-large for paired squared-error differences. Because squared errors are heavy-tailed, the Wilcoxon signed-rank test was run alongside the t-test and agrees in every case. A caveat is essential: both tests treat the 1,338 samples as independent, whereas the residual series of the best model has lag-1 autocorrelation 0.86. The effective sample size is n_eff ≈ n(1 − ρ)/(1 + ρ) ≈ 102, so the t statistic should be deflated by √(n_eff/n) ≈ 0.28; for Hybrid-Avg this gives t ≈ 7.6, which remains far beyond any critical value. The conclusion that learned models outperform the empirical correlation is therefore robust, whereas the *ordering among learners* must be judged from the fold-level and repeated-CV tests of Table 4.10. At fold level (Nadeau–Bengio, 2003, corrected resampled t-test), Hybrid-Avg versus Ridge gives t = 1.48, p = 0.21: with only five folds and training-set overlap, a 1.5 µs/ft difference is not distinguishable from fold noise, which is a conservative, and instructive, counterpoint to the repeated-CV result. The moving-block bootstrap 95 % confidence intervals of RMSE (Künsch, 1989) are [3.86, 5.00] for Hybrid-Avg, [4.87, 6.79] for Ridge and [9.55, 11.64] for Castagna; the Hybrid-Avg and Ridge intervals overlap (4.87–5.00), the Hybrid-Avg and Castagna intervals are separated by more than 4.5 µs/ft.

## 4.8 Residual analysis, goodness of fit and interpretability

![**Figure 4.9.** Predicted-versus-observed and residual-depth diagnostics (blocked 5-fold). (a) Castagna; (b) Ridge; (c) Random Forest; (d) ExtraTrees; (e) residuals versus MD for Castagna and Hybrid-Avg; (f) observed DTS and Hybrid-Avg out-of-block prediction versus MD.](thesis/fig/Fig4_9_pred_obs.png){width=6.4in}

**Interpretation of Figure 4.9.** *(a)* Castagna predictions lie systematically above the 1:1 line for observed DTS of 130–160 µs/ft (predictions 140–170), forming a detached cluster that corresponds to the clean, low-GR sand intervals; above 190 µs/ft the correlation is nearly unbiased. *(b)* Ridge removes the offset but under-fits the non-linearity: two low-slowness groups lie below the line and the sigmoid-like transition near 195–205 µs/ft is smoothed. *(c)* RF follows the transition but shows horizontal streaks (plateaus) characteristic of piecewise-constant trees and a few isolated outliers (observed ≈ 150, predicted ≈ 190). *(d)* ExtraTrees yields the tightest cloud around the 1:1 line; its randomised splits produce smoother plateaus than RF. *(e)* The Castagna residual (y − ŷ) is persistently negative (to −20 µs/ft) in 13,100–13,300 and near 13,350 ft, i.e. in the sand packages where Soku-13 shear slowness is lower than the mudrock line implies, whereas Hybrid-Avg residuals oscillate around zero within about ±10 µs/ft, with isolated excursions near the top of the window (≈ 12,820 ft, edge of the logged interval, where extrapolation occurs). *(f)* The out-of-block prediction reproduces the three large DTS peaks (≈ 12,880, 13,060 and 13,330 ft) and the inter-peak structure. The peak amplitudes are slightly under-predicted (smoothing toward the mean), the typical regression-to-the-mean behaviour of ensemble regressors.

![**Figure 4.10.** Residual diagnostics for Hybrid-Avg (blocked 5-fold). (a) Histogram with fitted normal density; (b) normal Q–Q plot; (c) autocorrelation function with 95 % bounds (dashed); (d) residual versus fitted DTS.](thesis/fig/Fig4_10_diagnostics.png){width=6.4in}

**Table 4.12.** Goodness-of-fit and residual-independence tests (blocked 5-fold residuals).

| Model | Shapiro W | KS D | KS p | AD A² | Skew | Excess kurtosis | Durbin–Watson | Lag-1 ρ | χ² | χ² p |
|---|---|---|---|---|---|---|---|---|---|---|
| Hybrid-Avg | 0.9811 | 0.0367 | 0.0526 | 2.8790 | 0.0230 | 1.9414 | 0.2807 | 0.8586 | 16.6356 | 0.0199 |
| Ridge | 0.9583 | 0.0467 | 0.0057 | 5.8332 | 0.9440 | 3.0278 | 0.1784 | 0.9108 | 22.8668 | 0.0018 |
| Castagna (industry) | 0.9409 | 0.1010 | 2.5e-12 | 25.2763 | 0.3335 | 0.0559 | 0.0397 | 0.9718 | 340.0976 | 1.6e-69 |

*Ljung–Box Q(lag) = 2364 (Hybrid-Avg), 6965 (Ridge), 16088 (Castagna); all p < 0.001. Shapiro–Wilk p < 0.001 for all three.*

**Interpretation of Figure 4.10 and Table 4.12.** *(a)* The residual histogram is close to the superimposed normal curve but more peaked (excess kurtosis 1.94) with symmetric skew (0.02), i.e. a leptokurtic, symmetric error law. *(b)* The Q–Q plot is linear over ±2 standard deviations, with heavy tails: three points at +21 to +23 µs/ft (≈ 4–5 σ) and a lower tail that bends below the line. These few points drive the Shapiro–Wilk rejection (W = 0.981, p < 0.001; Shapiro & Wilk, 1965) and the Anderson–Darling statistic of 2.88 (Anderson & Darling, 1954); the Kolmogorov–Smirnov test is borderline (D = 0.037, p = 0.053). Normality is therefore rejected in the strict sense, but the central 95 % of residuals is well described by a Gaussian, which supports using normal-theory prediction intervals only after the conformal calibration of Section 4.10. The χ² goodness-of-fit statistic is 16.6 (p = 0.020) for Hybrid-Avg, against 22.9 for Ridge and 340.1 for Castagna: the ratio of 20:1 between Castagna and Hybrid-Avg quantifies the magnitude of the distributional misfit the hybrid removes. *(c)* The autocorrelation function starts at 0.86 at lag 1 (0.5 ft) and stays above the 95 % bound (±0.054) until lag ≈ 12 (6 ft), with secondary maxima near lags 18–20 and 28–30 (≈ 9–10 ft and 14–15 ft), i.e. residuals have a bed-scale periodicity. The Durbin–Watson statistic (0.28, against 2 for independent errors) and the Ljung–Box Q = 2364 (p < 0.001) confirm this. The same diagnostics apply to Ridge (DW 0.18) and Castagna (DW 0.04, ρ₁ = 0.97), so residual autocorrelation is a property of the data (vertical dependence of log errors not explained by the five predictors) rather than of the algorithm; the hybrid reduces, but does not remove, it. Practically, error propagation that assumes independent errors will understate depth-integrated uncertainty by a factor of about √((1 + ρ)/(1 − ρ)) ≈ 3.6. *(d)* The residual-versus-fitted plot has a flat, symmetric cloud (no funnel), supporting homoscedasticity in the central range; the three outliers (residual ≈ +22 at fitted ≈ 148 µs/ft) and a mild negative residual band near 205 µs/ft (−10) mark the sigmoid transition where shales and sands mix within one sampling window.

**Table 4.13.** OLS benchmark regression for DTS (µs/ft) on the five predictors (full sample).

| Term | Coefficient | t | p |
|---|---|---|---|
| const | -105.455 | -15.676 | < 0.001 |
| DTC_JN | 2.350 | 47.464 | < 0.001 |
| GR_JN | 0.067 | 10.162 | < 0.001 |
| TNPH | 55.623 | 15.168 | < 0.001 |
| RHOB | 18.707 | 10.239 | < 0.001 |
| LRT | -8.663 | -5.234 | < 0.001 |

*F(5,1332) = 8447, p < 0.001; R² = 0.9694; adjusted R² = 0.9693. The in-sample R² of 0.969 exceeds the blocked out-of-fold R² of 0.952 for Ridge (Table 4.7) by 0.017, the OLS optimism.*

**Interpretation of Table 4.13.** The OLS model is highly significant (F = 8447, R² = 0.969), and all five coefficients are significant (|t| from 5.2 to 47.5). DTC dominates (2.35 µs/ft of DTS per µs/ft of DTC, t = 47.5), consistent with the known Vp–Vs coupling; the TNPH coefficient (+55.6 µs/ft per v/v) and the RHOB coefficient (+18.7 µs/ft per g/cc) carry the lithology and porosity information that distinguishes sand from shale at equal DTC; log10 RT enters negatively (−8.7), the sign expected if higher resistivity (hydrocarbon) lowers Vp/Vs. Because these p-values rely on independent residuals they are optimistic (Table 4.12, DW ≈ 0.18) and are used only for sign and magnitude, not for inference.

![**Figure 4.11.** Feature importance for Task A. (a) Permutation importance (increase in blocked RMSE, mean ± SD over repeats); (b) leave-one-feature-out ablation (blocked RMSE with the named feature removed; 'none' = full model).](thesis/fig/Fig4_11_importance.png){width=6.4in}

**Table 4.14.** Permutation importance and ablation for Task A (tree ensemble, blocked CV).

| Feature | Permutation ΔRMSE | SD | RMSE without feature | R² without feature |
|---|---|---|---|---|
| DTC_JN | 12.073 | 0.362 | 7.135 | 0.930 |
| GR_JN | 1.553 | 0.073 | 4.656 | 0.970 |
| TNPH | 1.893 | 0.096 | 4.437 | 0.973 |
| RHOB | 1.698 | 0.060 | 4.666 | 0.970 |
| LRT | 2.723 | 0.172 | 4.804 | 0.968 |
| none (full model) | – | – | 4.438 | 0.973 |

**Interpretation of Figure 4.11 and Table 4.14.** *(a)* Permuting DTC increases the blocked RMSE by 12.07 ± 0.36 µs/ft, more than four times the next feature (log10 RT, +2.72 ± 0.17), followed by TNPH (+1.89), RHOB (+1.70) and GR (+1.55). The small standard deviations (0.06–0.36) show that the importance ordering among the four secondary features is stable over repeats, although the differences among TNPH, RHOB and GR (0.2–0.3 µs/ft) are of the order of two to four standard deviations only. *(b)* Ablation corroborates the permutation result: removing DTC raises RMSE from 4.44 to 7.14 µs/ft (+61 %, R² 0.973 → 0.930), removing log10 RT, RHOB or GR raises it by 0.22–0.37 µs/ft (+5–8 %), and removing TNPH changes it by less than 0.01 µs/ft (4.437): TNPH is redundant given RHOB and GR, which carry the same porosity/lithology information (r = 0.8–0.9, Fig. 4.19c). The finding that resistivity ranks second is not trivial: resistivity is not an elastic property, and its contribution suggests that fluid and pore-fill effects modulate Vs/Vp at Soku-13. Because permutation importance of correlated features can understate their joint contribution, the ablation is the safer guide; together the two analyses justify a minimal input set of {DTC, GR, RHOB, log10 RT}.

![**Figure 4.12.** Data-volume and architecture sensitivity. (a) Learning curve: blocked RMSE versus training samples per fold; (b) 1-D U-Net and FNO RMSE versus training epochs (dashed: ExtraTrees); (c) wall time for five folds versus epochs.](thesis/fig/Fig4_12_learning.png){width=6.4in}

**Table 4.15.** Learning-curve RMSE (µs/ft) for four learners (blocked CV, S4).

| Training samples | ExtraTrees | GradBoost | RandomForest | Ridge |
|---|---|---|---|---|
| 107 | 6.524 | 5.734 | 6.950 | 5.474 |
| 214 | 5.365 | 5.231 | 5.567 | 5.984 |
| 428 | 4.654 | 4.619 | 4.925 | 5.903 |
| 642 | 4.475 | 4.451 | 4.706 | 5.918 |
| 856 | 4.479 | 4.450 | 4.672 | 5.839 |
| 1070 | 4.438 | 4.469 | 4.705 | 5.882 |

**Table 4.16.** 1-D U-Net and FNO performance versus training epochs (blocked 5-fold, Task A).

| Network | Epochs | Wall time (s) | RMSE | MAE | R2 | CCC |
|---|---|---|---|---|---|---|
| UNet | 20 | 37.891 | 6.458 | 4.837 | 0.943 | 0.971 |
| UNet | 60 | 6.547 | 6.284 | 4.637 | 0.946 | 0.972 |
| UNet | 120 | 12.760 | 6.801 | 5.010 | 0.936 | 0.967 |
| FNO | 20 | 4.019 | 6.548 | 5.071 | 0.941 | 0.970 |
| FNO | 60 | 7.772 | 6.304 | 4.817 | 0.945 | 0.973 |
| FNO | 120 | 15.409 | 6.283 | 4.825 | 0.946 | 0.973 |

*The 37.9-s wall time for U-Net at 20 epochs includes one-off framework initialisation and is not comparable with the other timings.*

**Interpretation of Figure 4.12 and Tables 4.15–4.16.** *(a)* Tree learners improve steeply up to about 430 training samples per fold (≈ 215 ft of log): ExtraTrees falls from 6.52 µs/ft at n = 107 to 4.65 at n = 428 and then to 4.44 at n = 1,070; RandomForest from 6.95 to 4.93 to 4.71; GradBoost from 5.73 to 4.62 to 4.47. Beyond n ≈ 640 the marginal gain is under 0.1 µs/ft, which indicates that the inputs, not the sample count, now limit accuracy; extending coverage of RHOB/TNPH (only 22 % of the file) would be expected to be more valuable than additional samples from the same interval. Ridge behaves oppositely, with RMSE rising from 5.47 (n = 107) to about 5.9 as additional, more heterogeneous data expose its linear misspecification (a typical bias-dominated learning curve). The small-sample regime (n < 200) is the only region in which the linear model beats the ensembles. *(b)* Neither network benefits from long training: the U-Net minimum is at 60 epochs (6.28 µs/ft) and degrades to 6.80 at 120 epochs (over-fitting), whereas FNO improves from 6.55 to 6.30 to 6.28 and saturates. The best deep model (6.28) remains 1.8 µs/ft (41 %) above the ExtraTrees reference (4.46). *(c)* FNO run time scales approximately linearly with epochs (4.0, 7.8, 15.4 s), so the deep models cost 2–4 × more than the tree ensembles for no accuracy gain. The result agrees with Grinsztajn et al. (2022), who found that tree-based models remain state of the art on medium-sized tabular data (several thousand samples) because of their robustness to uninformative features and their ability to learn irregular target functions. It should not be read as a general verdict on operator networks: with only five tabular inputs per sample and one 685-ft well, the sequence networks have little spatial context to exploit, and the window-based "context" features tested earlier did not help (Section 4.17).

## 4.9 Density prediction (Task B)

![**Figure 4.13.** Task B (RHOB from DTC and GR). (a) RMSE of random and blocked CV by model; (b) Hybrid-Avg predicted versus observed RHOB; (c) Gardner prediction versus observed RHOB.](thesis/fig/Fig4_13_density.png){width=6.4in}

**Table 4.17.** Task B (RHOB, g/cc) metrics under random and depth-blocked 5-fold validation.

| Model | RMSE Random | R2 Random | RMSE Blocked | R2 Blocked |
|---|---|---|---|---|
| ExtraTrees | 0.049 | 0.890 | 0.076 | 0.738 |
| Hybrid-Stack | 0.050 | 0.883 | 0.076 | 0.736 |
| Hybrid-Avg | 0.050 | 0.885 | 0.078 | 0.722 |
| GradBoost | 0.052 | 0.875 | 0.080 | 0.711 |
| SVR | 0.052 | 0.876 | 0.081 | 0.703 |
| HistGB | 0.051 | 0.879 | 0.082 | 0.693 |
| RandomForest | 0.052 | 0.878 | 0.082 | 0.691 |
| Hybrid-Physics | 0.051 | 0.880 | 0.083 | 0.686 |
| GP(RBF) | 0.049 | 0.889 | 0.084 | 0.679 |
| Ridge | 0.079 | 0.716 | 0.090 | 0.632 |
| MLP(32,32) | 0.054 | 0.864 | 0.101 | 0.535 |
| Gardner (industry) | 0.178 | -0.456 | 0.178 | -0.456 |

**Interpretation of Figure 4.13 and Table 4.17.** *(a)* Gardner's relation gives RMSE = 0.178 g/cc and R² = −0.456 (Pearson r = −0.55): it is worse than predicting the mean and its correlation has the wrong sign, which shows that a velocity-only power law cannot represent a sand–shale sequence in which density and velocity are not monotonically related. Trained models reach 0.049–0.054 g/cc under random CV (ExtraTrees R² 0.890) but degrade to 0.076–0.101 under blocked CV (ExtraTrees and Hybrid-Stack 0.076, R² 0.74), i.e. a 54 % rise for ExtraTrees, larger than for Task A (46 %), because density has a bimodal, step-like distribution and block-withheld intervals often contain a lithology absent from training. The best blocked R² (0.74) is much lower than that of Task A (0.97), reflecting that only two inputs (DTC, GR) are available. In Task B stacking matches the best learner (0.076) and Hybrid-Avg is marginally behind (0.078), the reverse of Task A, which indicates that the ranking of hybrid strategies is problem-dependent. *(b)* The Hybrid-Avg scatter shows two populations (≈ 2.2 and ≈ 2.5 g/cc) with some horizontal streaks (≈ 2.45–2.5 predicted for observed 2.1–2.3), the signature of lithological mis-classification at boundaries. *(c)* The Gardner scatter has almost no slope: predictions cover 2.3–2.5 g/cc whatever the observed value, a vertical stack at observed ≈ 2.5 with predictions down to 2.3; Gardner's coefficients, calibrated on a different lithology, should not be used here.

## 4.10 Predictive uncertainty: conformal intervals

![**Figure 4.14.** Split-conformal prediction intervals for Hybrid-Avg (depth-blocked calibration; 20 random seeds). (a) Empirical coverage (PICP) versus nominal coverage for absolute and locally adaptive scores (error bars: SD over seeds; dashed: ideal); (b) mean interval width versus nominal coverage; (c) PICP at α = 0.10 versus number of depth blocks; (d) example 90 % adaptive interval versus MD.](thesis/fig/Fig4_14_conformal.png){width=6.4in}

**Table 4.18.** Conformal coverage (PICP) and mean width as a function of α, score type and number of calibration blocks (S5).

| α | Score | Blocks | PICP | PICP SD | Mean width (µs/ft) | Fraction of seeds rejecting nominal coverage |
|---|---|---|---|---|---|---|
| 0.050 | abs | 6 | 0.925 | 0.027 | 16.173 | 1 |
| 0.050 | abs | 10 | 0.919 | 0.047 | 16.278 | 0.900 |
| 0.050 | abs | 20 | 0.933 | 0.038 | 16.740 | 0.800 |
| 0.050 | adaptive | 6 | 0.977 | 0.018 | 18.992 | 0.800 |
| 0.050 | adaptive | 10 | 0.982 | 0.016 | 20.175 | 0.800 |
| 0.050 | adaptive | 20 | 0.988 | 0.011 | 21.087 | 0.950 |
| 0.100 | abs | 6 | 0.872 | 0.051 | 13.434 | 0.750 |
| 0.100 | abs | 10 | 0.861 | 0.065 | 13.265 | 0.850 |
| 0.100 | abs | 20 | 0.879 | 0.046 | 13.613 | 0.750 |
| 0.100 | adaptive | 6 | 0.932 | 0.046 | 14.809 | 0.700 |
| 0.100 | adaptive | 10 | 0.945 | 0.042 | 15.875 | 0.700 |
| 0.100 | adaptive | 20 | 0.962 | 0.026 | 16.194 | 0.950 |
| 0.200 | abs | 6 | 0.774 | 0.077 | 10.286 | 0.600 |
| 0.200 | abs | 10 | 0.757 | 0.091 | 10.175 | 0.900 |
| 0.200 | abs | 20 | 0.788 | 0.052 | 10.442 | 0.750 |
| 0.200 | adaptive | 6 | 0.823 | 0.103 | 11.127 | 0.900 |
| 0.200 | adaptive | 10 | 0.837 | 0.084 | 11.376 | 0.800 |
| 0.200 | adaptive | 20 | 0.869 | 0.049 | 11.936 | 0.800 |
| 0.300 | abs | 6 | 0.673 | 0.096 | 8.304 | 0.700 |
| 0.300 | abs | 10 | 0.656 | 0.107 | 8.139 | 0.950 |
| 0.300 | abs | 20 | 0.688 | 0.050 | 8.487 | 0.600 |
| 0.300 | adaptive | 6 | 0.690 | 0.135 | 8.675 | 0.950 |
| 0.300 | adaptive | 10 | 0.703 | 0.117 | 8.884 | 0.800 |
| 0.300 | adaptive | 20 | 0.745 | 0.059 | 9.239 | 0.800 |

*Rejection: two-sided binomial test of PICP against 1 − α at the 5 % level, ignoring autocorrelation (liberal).*

**Interpretation of Figure 4.14 and Table 4.18.** *(a)* The absolute-residual score (constant-width band; Lei et al., 2018) under-covers at every nominal level: PICP = 0.919 (nominal 0.95), 0.861 (0.90), 0.757 (0.80), 0.656 (0.70) with block-to-block SD up to 0.09. The locally adaptive score (residual divided by an out-of-bag scale estimate) comes much closer: 0.982, 0.945, 0.837 and 0.703 respectively, i.e. slightly conservative at 0.95 and 0.90 and nearly exact at 0.70. The shortfall of the absolute score is the expected consequence of violated exchangeability: calibration and test samples lie in different depth blocks with different lithology, so the calibration quantile is not transferable. *(b)* Adaptive intervals are wider by 9–24 % (e.g. 15.9 versus 13.3 µs/ft at 90 %; 20.2 versus 16.3 at 95 %), the price of valid coverage, and interval width rises in a convex way with confidence. Efficiency should therefore be judged at equal coverage: at 90 % nominal, adaptive achieves 0.945 for a 20 % wider interval, whereas the absolute score would need to be inflated to reach the same coverage. *(c)* PICP at α = 0.10 changes little with the number of calibration blocks for the absolute score (0.872, 0.861, 0.879 for 6, 10, 20 blocks) but increases for the adaptive score (0.932, 0.945, 0.962), with a smaller SD at 20 blocks (0.026 versus 0.046 at 6), because more blocks provide a more representative sample of lithologies. The nominal 0.90 target is within the adaptive error bars at 6 and 10 blocks and above them at 20. *(d)* The 90 % adaptive band (grey) is narrower in homogeneous intervals and widens near sand–shale transitions, where Fig. 4.9e shows the largest residuals; the band is drawn only for samples in held-out blocks. In the earlier 10-draw experiment for three hybrids, adaptive PICP was 0.941–0.947 against 0.795–0.851 for the absolute score (Hybrid-Stack worst), and a binomial test rejected the nominal level in 60–80 % of draws, plausibly because of serial dependence. The recommended operating point is the adaptive score with ≥ 10 blocks at α = 0.10.

## 4.11 Reserve-estimation uncertainty

![**Figure 4.15.** Monte-Carlo STOIIP uncertainty. (a) Exceedance curves for well-only and hybrid (σ × 0.45) input uncertainty; (b) P50 STOIIP (MMbbl) versus Vsh and φ cut-offs; (c) Uncertainty Range Index (URI) versus water resistivity Rw for two σ scalings; (d) first-order Sobol indices S1.](thesis/fig/Fig4_15_reserves.png){width=6.4in}

**Table 4.19.** Reserve scenarios (S6; 54 cases averaged over the φ cut-off, which has no effect): STOIIP P90/P50/P10 in MMbbl and URI = (P10 − P90)/P50.

| Rw | Vsh cut | σ scale | NTG | Sw | P90 | P50 | P10 | URI |
|---|---|---|---|---|---|---|---|---|
| 0.030 | 0.250 | 0.450 | 0.447 | 0.375 | 157.710 | 233.568 | 326.794 | 0.724 |
| 0.030 | 0.250 | 1 | 0.447 | 0.375 | 150.644 | 231.630 | 337.734 | 0.808 |
| 0.030 | 0.350 | 0.450 | 0.471 | 0.377 | 166.805 | 244.495 | 340.132 | 0.709 |
| 0.030 | 0.350 | 1 | 0.471 | 0.377 | 158.696 | 242.572 | 352.218 | 0.798 |
| 0.030 | 0.500 | 0.450 | 0.493 | 0.378 | 175.482 | 254.931 | 353.332 | 0.698 |
| 0.030 | 0.500 | 1 | 0.493 | 0.378 | 166.305 | 252.887 | 366.517 | 0.792 |
| 0.050 | 0.250 | 0.450 | 0.447 | 0.484 | 129.596 | 192.604 | 271.047 | 0.734 |
| 0.050 | 0.250 | 1 | 0.447 | 0.484 | 120.752 | 190.284 | 284.178 | 0.859 |
| 0.050 | 0.350 | 0.450 | 0.471 | 0.486 | 136.510 | 201.145 | 281.663 | 0.722 |
| 0.050 | 0.350 | 1 | 0.471 | 0.486 | 126.926 | 198.676 | 295.670 | 0.849 |
| 0.050 | 0.500 | 0.450 | 0.493 | 0.487 | 143.384 | 209.708 | 292.387 | 0.711 |
| 0.050 | 0.500 | 1 | 0.493 | 0.487 | 132.622 | 207.145 | 307.150 | 0.843 |
| 0.080 | 0.250 | 0.450 | 0.447 | 0.612 | 95.927 | 144.393 | 205.768 | 0.761 |
| 0.080 | 0.250 | 1 | 0.447 | 0.612 | 84.574 | 141.682 | 222.348 | 0.972 |
| 0.080 | 0.350 | 0.450 | 0.471 | 0.615 | 100.677 | 150.261 | 213.520 | 0.751 |
| 0.080 | 0.350 | 1 | 0.471 | 0.615 | 88.107 | 147.621 | 231.865 | 0.974 |
| 0.080 | 0.500 | 0.450 | 0.493 | 0.616 | 105.439 | 156.347 | 221.411 | 0.742 |
| 0.080 | 0.500 | 1 | 0.493 | 0.616 | 92.007 | 153.723 | 240.851 | 0.968 |

*Illustrative well-only versus hybrid case (Rw = 0.05): P90/P50/P10 = 124.8/198.3/298.7 (URI 0.877) versus 136.1/201.4/281.7 (URI 0.723), an URI reduction of 17.6 %. Area, thickness, Bo and the σ scaling are scenario assumptions, not field data.*

**Table 4.20.** Global sensitivity: first-order Sobol index of STOIIP and tornado span of URI for each input.

| Input | Sobol S1 | URI (σ × 0) | URI (σ × 2) | URI span |
|---|---|---|---|---|
| Bo | 0.015 | 0.842 | 0.871 | 0.029 |
| area | 0.212 | 0.752 | 1.101 | 0.349 |
| ntg | 0.265 | 0.720 | 1.164 | 0.444 |
| phi | 0.218 | 0.747 | 1.021 | 0.274 |
| sw | 0.232 | 0.742 | 1.034 | 0.292 |
| thickness | 0.156 | 0.767 | 1.062 | 0.295 |

*Σ S1 = 1.10; values slightly above 1 arise from the binned estimator and the Gaussian-copula dependence between inputs.*

**Interpretation of Figure 4.15 and Tables 4.19–4.20.** *(a)* The STOIIP distributions are right-skewed (P90/P50/P10 = 125/198/299 MMbbl well-only; 136/201/282 hybrid), as expected for products of lognormal-like factors. Replacing the logged variability with the blocked-CV residual uncertainty (σ × 0.45) raises P90 by 11 MMbbl, lowers P10 by 17 MMbbl and leaves P50 within 1.6 %, so URI falls from 0.877 to 0.723, i.e. by 17.6 %. This reduction is conditional on the assumed σ scaling and on the assumption that the other inputs are unchanged; it is a scenario outcome showing how the framework's output would propagate into reserves, not an empirically verified reduction (no field outcome was available). *(b)* P50 is 190, 199 and 207 MMbbl for Vsh cut-offs of 0.25, 0.35 and 0.50 (+9 % across the range) and does not vary with the φ cut-off, mirroring the NTG behaviour of Table 4.3. Over the whole grid P50 ranges 142–255 MMbbl and URI 0.70–0.97 (Table 4.19). *(c)* URI increases with Rw (σ × 1.0: 0.798, 0.849, 0.974 for Rw = 0.03, 0.05, 0.08 Ω·m), because higher Rw raises Sw and magnifies the relative uncertainty of hydrocarbon pore volume; with σ × 0.45 the dependence is almost removed (0.709, 0.722, 0.751). Reducing input σ is therefore most valuable exactly where Rw is uncertain. *(d)* The first-order Sobol indices rank NTG (0.265), Sw (0.232), porosity (0.218), area (0.212), thickness (0.156) and Bo (0.015). The first three, which are petrophysical and learnable from logs, together carry 0.72 of the summed first-order index (1.10), about two-thirds, whereas Bo is negligible. The tornado spans of Table 4.20 agree: NTG has the widest span (URI 0.72 → 1.16), then area (0.75 → 1.10) and thickness (0.77 → 1.06), while Bo's span is 0.03. Machine-learning refinement of log-derived properties therefore addresses about two-thirds of the first-order variance; area and thickness, which depend on seismic mapping, address most of the remainder.

## 4.12 Curve-family analysis

![**Figure 4.16.** Best-fitting curve families for four crossplots. (a) DTS versus DTC; (b) RHOB versus DTC; (c) RHOB versus TNPH; (d) Sw versus log10 RT. The three best forms by AIC are shown in each panel.](thesis/fig/Fig4_16_fits.png){width=6.4in}

**Table 4.21.** Top three curve families by AIC for each variable pair (S9; seven forms tested: linear, quadratic, cubic, logarithmic, power, exponential, logistic S-curve).

| Relation | Form | Parameters | R² | RMSE | AIC | BIC | ΔAIC |
|---|---|---|---|---|---|---|---|
| DTC → DTS | poly3 | 4 | 0.920 | 7.669 | 5597.882 | 5618.778 | 0 |
| DTC → DTS | S-curve (logistic) | 4 | 0.918 | 7.755 | 5628.700 | 5649.596 | 30.818 |
| DTC → DTS | poly2 | 3 | 0.914 | 7.943 | 5692.537 | 5708.209 | 94.655 |
| DTC → RHOB | S-curve (logistic) | 4 | 0.410 | 0.114 | -5960.171 | -5939.275 | 0 |
| DTC → RHOB | poly3 | 4 | 0.371 | 0.117 | -5872.597 | -5851.700 | 87.574 |
| DTC → RHOB | poly2 | 3 | 0.329 | 0.121 | -5786.573 | -5770.901 | 173.598 |
| TNPH → RHOB | S-curve (logistic) | 4 | 0.701 | 0.081 | -6778.005 | -6757.177 | 0 |
| TNPH → RHOB | poly3 | 4 | 0.643 | 0.088 | -6539.153 | -6518.325 | 238.852 |
| TNPH → RHOB | poly2 | 3 | 0.598 | 0.094 | -6380.710 | -6365.088 | 397.295 |
| LRT → SW | S-curve (logistic) | 4 | 0.546 | 0.061 | -7468.639 | -7447.844 | 0 |
| LRT → SW | poly2 | 3 | 0.489 | 0.065 | -7314.106 | -7298.509 | 154.533 |
| LRT → SW | power | 3 | 0.489 | 0.065 | -7314.043 | -7298.446 | 154.596 |
| VP → VS | poly3 | 4 | 0.884 | 100.007 | 12644.780 | 12665.677 | 0 |
| VP → VS | S-curve (logistic) | 4 | 0.882 | 100.578 | 12660.393 | 12681.289 | 15.612 |
| VP → VS | poly2 | 3 | 0.871 | 105.251 | 12783.013 | 12798.685 | 138.233 |

**Interpretation of Figure 4.16 and Table 4.21.** *(a)* For DTS–DTC the cubic polynomial is best (R² = 0.920, RMSE 7.67 µs/ft, AIC 5,598), with the logistic S-curve second (ΔAIC = 30.8, R² = 0.918); the straight line gives R² = 0.899 (RMSE 8.61). The 2.1-point gain in R² from linear to cubic is statistically supported (ΔAIC > 300) but physically modest: a one-variable relation explains 92 % of the variance but leaves 7.7 µs/ft RMSE, nearly twice the 4.39 µs/ft of the multivariate hybrid. The scatter's two parallel bands (Section 4.5) show that lithology, not curve choice, is the missing information. *(b)* DTC–RHOB is poorly described by any curve (best: logistic, R² = 0.41; linear 0.31), because the relation is a lithology-dependent step; the logistic fit places a sharp transition near DTC ≈ 88 µs/ft, between a ≈ 2.3 g/cc plateau and a ≈ 2.5 g/cc plateau, and the polynomial forms oscillate at the edges (the cubic bends downward above 100 µs/ft, unphysical extrapolation). *(c)* TNPH–RHOB is best fitted by a logistic S-curve (R² = 0.70, against 0.64 for the cubic and 0.57 for the line), with a transition near TNPH ≈ 0.27; the cubic overshoots above TNPH = 0.4, again demonstrating the danger of polynomial extrapolation. *(d)* Sw–log10 RT follows a descending S-shape (logistic R² = 0.55 versus 0.43 linear; the log10 transformation is required, as the logarithmic-in-x form is the worst at 0.28) with a plateau Sw ≈ 0.60 for log10 RT < 0.5 and a drop to ≈ 0.46 at log10 RT > 0.6, an Archie-like inverse relation attenuated by shale. The VP–VS relation is best fitted by a cubic (R² = 0.884, RMSE 100 m/s) and the logistic (0.882), against 0.861 for the line (Table 4.21). Over the four pairs the logistic S-curve is first or second by AIC in all, and is first in three; it should be the default non-polynomial form for saturation-like or lithology-switching relations, with the cubic reserved for smooth, interpolation-only use.

## 4.13 Geostatistics, gross rock volume and gas PVT

![**Figure 4.17.** One-dimensional geostatistics of φN-D. (a) Experimental variogram (circles) with fitted model (line); (b) simple kriging along MD with ±2σ band.](thesis/fig/Fig4_17_variogram.png){width=6.4in}

![**Figure 4.18.** Structural and fluid-property demonstrations. (a) Synthetic top-structure map (100-m grid); (b) gross rock volume (GRV) versus gas–water contact depth; (c) gas formation volume factor Bg versus pressure at three temperatures (SRK equation of state via neqsim).](thesis/fig/Fig4_18_grv_pvt.png){width=6.4in}

**Table 4.22.** Gross rock volume of the synthetic closure versus contact depth.

| Contact depth (m) | GRV (10⁶ m³) |
|---|---|
| 1970 | 5.16 |
| 1980 | 23.12 |
| 1990 | 60.84 |
| 2000 | 135.20 |

**Table 4.23.** Gas compressibility factor Z and formation volume factor Bg (SRK, neqsim).

| T (°C) | P (bara) | Z | Bg (rm³/sm³) |
|---|---|---|---|
| 60 | 150 | 0.8500 | 0.0066 |
| 60 | 250 | 0.9000 | 0.0042 |
| 60 | 350 | 1.0070 | 0.0034 |
| 60 | 450 | 1.1320 | 0.0029 |
| 100 | 150 | 0.9210 | 0.0081 |
| 100 | 250 | 0.9600 | 0.0050 |
| 100 | 350 | 1.0420 | 0.0039 |
| 100 | 450 | 1.1440 | 0.0033 |
| 140 | 150 | 0.9660 | 0.0094 |
| 140 | 250 | 1.0030 | 0.0058 |
| 140 | 350 | 1.0720 | 0.0044 |
| 140 | 450 | 1.1580 | 0.0037 |

**Interpretation of Figures 4.17–4.18 and Tables 4.22–4.23.** *Fig. 4.17a:* The experimental variogram of φN-D rises from a nugget of 1.8e-04 to a plateau near 3.0e-03 (total sill), compared with the sample variance of φN-D in the window, 2.4e-03; the fitted model has a length scale of 35 ft and a nugget/sill ratio of 6 %, i.e. the porosity is strongly spatially structured and almost noise-free at the 0.5-ft scale. If the model is of exponential type, the practical range is about three length scales (≈ 105 ft), which is consistent with the autocorrelation lags of Fig. 4.10c and with the buffer experiment (Fig. 4.7b), where only buffers of 10–30 ft remove part, but not all, of the dependence. A buffer of ≈ 100 ft would be needed to remove it entirely; the buffers tested are therefore partially conservative with respect to leakage, and the true out-of-block error may be somewhat larger than the 4.4 µs/ft reported. The experimental points at 60–100 ft dip below the fitted model, which may indicate cyclicity of the sand–shale succession (a hole effect that a monotonic model does not capture). *Fig. 4.17b:* Kriging reproduces the three high-porosity packages (φ ≈ 0.35 near 12,880, 13,050 and 13,330 ft) with narrow ±2σ bands because the data are dense (0.5 ft); the kriging variance would widen across data gaps and therefore provides a spatial-uncertainty measure complementary to the conformal bands. *Fig. 4.18a:* The synthetic structural map is a symmetric dome (top from ≈ 1,960 m at the crest to ≈ 1,998 m at the corners over 3 × 3 km); it is a demonstration surface because no seismic horizon was supplied. *Fig. 4.18b:* GRV grows non-linearly with contact depth, from 5.2 to 23.1, 60.8 and 135.2 ×10⁶ m³ for contacts at 1,970, 1,980, 1,990 and 2,000 m: a 30-m contact change multiplies GRV by 26. This convexity (volume ∝ the product of contact depth and the growing closure area) makes contact uncertainty a first-order reserve risk and one that wells alone cannot constrain. *Fig. 4.18c:* Bg decreases with pressure (60 °C: 0.0066 → 0.0029 rm³/sm³ from 150 to 450 bara) and increases with temperature (at 150 bara: 0.0066, 0.0081, 0.0094 at 60, 100, 140 °C); Z has a minimum, 0.85 at 150 bara/60 °C, rising to 1.13 at 450 bara, as in real-gas behaviour. The relative change of Bg between 60 and 140 °C is 41 % at 150 bara and 27 % at 450 bara, so temperature must be specified with the same care as pressure when converting volumes.

## 4.14 Multidimensional visualisation (1D–9D)

![**Figure 4.19.** Multidimensional views of the Soku-13 data. (a) 3-D scatter (DTC, DTS, RHOB) coloured by GR and sized by φN-D (five dimensions); (b) parallel coordinates of eight variables; (c) correlation matrix; (d) faceted symbols by depth quartile (DTC–DTS, colour and marker by quartile); (e) radar of four metrics for five models; (f) Vp–Vs coloured by Sw.](thesis/fig/Fig4_19_ND.png){width=6.4in}

**Table 4.24.** Pearson correlation matrix of the eight variables (analysis window, pairwise complete).

| Variable | GR | DTC | DTS | RHOB | TNPH | LRT | PHIND | SW |
|---|---|---|---|---|---|---|---|---|
| GR | 1 | 0.48 | 0.67 | 0.83 | 0.71 | -0.64 | 0.36 | 0.59 |
| DTC | 0.48 | 1 | 0.95 | 0.56 | 0.87 | -0.89 | 0.84 | 0.41 |
| DTS | 0.67 | 0.95 | 1 | 0.73 | 0.94 | -0.93 | 0.81 | 0.51 |
| RHOB | 0.83 | 0.56 | 0.73 | 1 | 0.75 | -0.72 | 0.33 | 0.75 |
| TNPH | 0.71 | 0.87 | 0.94 | 0.75 | 1 | -0.90 | 0.86 | 0.41 |
| LRT | -0.64 | -0.89 | -0.93 | -0.72 | -0.90 | 1 | -0.77 | -0.66 |
| PHIND | 0.36 | 0.84 | 0.81 | 0.33 | 0.86 | -0.77 | 1 | 0.04 |
| SW | 0.59 | 0.41 | 0.51 | 0.75 | 0.41 | -0.66 | 0.04 | 1 |

**Interpretation of Figure 4.19 and Table 4.24.** *(a)* In the (DTC, DTS, RHOB) space colour and size add GR and φN-D: two clouds appear, a low-GR sand cloud (DTC ≈ 75–90, DTS ≈ 120–160, RHOB ≈ 2.1–2.3) and a high-GR shale cloud (DTC ≈ 90–103, DTS ≈ 160–230, RHOB ≈ 2.5). Five variables display a clustering that none of the 2-D projections shows separately. *(b)* The parallel-coordinates plot (colour = φN-D) shows the same two families as bundles that cross between GR/DTC and RHOB/TNPH: lines of the two families cross between adjacent axes, and the axes at which the bundles separate most (GR, DTC, RHOB, TNPH) are those that discriminate lithology best. *(c)* The correlations of DTS with DTC (0.95), TNPH (0.94), RHOB (0.73) and GR (0.67) are strong; DTC–TNPH is 0.87 and RHOB–TNPH 0.75, which explains the redundancy of TNPH found in the ablation (Table 4.14) and warns of multicollinearity in the OLS model (Table 4.13). log10 RT is weakly correlated with the other curves (|r| ≤ 0.93) and therefore contributes independent information, consistent with its second rank in permutation importance. A diverging colour map distinguishes negative from positive coefficients. *(d)* Faceting by depth quartile shows that the DTC–DTS relation shifts between quartiles at fixed DTC (quartiles 2 and 3 lie in the lower-DTS band, quartiles 1 and 4 in the upper band), a depth-dependent offset that a depth-agnostic regression cannot absorb and that is partly responsible for the blocked-CV penalty. *(e)* The radar chart of normalised MAE, RMSE, R² and CCC places Hybrid-Avg, ExtraTrees and RandomForest on an almost identical outer polygon, Ridge inside it and Castagna collapsed towards the centre by the min–max scaling; the plot is a compact summary but hides the statistical ties reported in Table 4.10. *(f)* The Vp–Vs plane coloured by Sw shows the high-Sw shale branch (Sw 0.55–0.65, Vp 3,000–3,500 m/s) and the lower-Sw sand branch with Vp up to 4,000 m/s, with a clear saturation gradient perpendicular to the lithology trend.

## 4.15 Software audit and reproducibility

**Table 4.25.** Library availability in the execution environment (S11).

| Module | Package | Status | Version |
|---|---|---|---|
| seismic_zfp | seismic-zfp | installed | 0.5.1 |
| obspy | obspy | installed | 1.5.2 |
| surfquake | surfquake | missing | - |
| xtgeo | xtgeo | installed | 4.29.0 |
| opm | opm | installed | 2026.10 |
| resdata | resdata | installed | 7.0.2 |
| rockphypy | rockphypy | installed | 0.0.4 |
| open_petro_elastic | open-petro-elastic | installed | 2.0.0 |
| rock_physics_open | rock-physics-open | installed | 1.0.1 |
| fmu.pem | fmu-pem | installed | 2.0.1 |
| santex | santex | installed | 1.2.3 |
| pide | pide | installed | 1.2.1 |
| petropt | petropt | installed | 1.0.1 |
| petrocalc | petrocalc | installed | 1.2.1 |
| petropy | petropy | installed | 0.1.6 |
| neqsim | neqsim | installed | 3.31.0 |
| pygmi | pygmi | installed | 3.3.1.0 |
| segyio | segyio | installed | 1.9.16 |
| open3d | open3d | installed | 0.20.0 |
| pyntcloud | pyntcloud | installed | 0.3.1 |
| PointCloudSeismicInterpretation | PointCloudSeismicInterpretation | missing | - |
| torch | torch | installed | 2.15.0 |
| lasio | lasio | installed | 0.34 |
| gstools | gstools | installed | 1.7.0 |
| pyvista | pyvista | installed | 0.49.3 |
| sklearn | scikit-learn | installed | 1.9.1 |
| scipy | scipy | installed | 1.18.1 |
| statsmodels | statsmodels | installed | 0.15.0 |
| plotly | plotly | installed | 7.2.0 |
| optuna | optuna | installed | 5.1.0 |
| shap | shap | installed | 0.54.1 |

29 of 31 libraries audited were available; the missing modules are surfquake, PointCloudSeismicInterpretation. The workflow therefore degrades gracefully: the application's tabs run with internal implementations (e.g. a Ricker/convolution forward model, Castagna/Gardner and Backus code) when an optional package is absent, and the library tab reports which back-end was used. This audit does not claim that every installed package was exercised by every tab: those with a direct functional role in the results above are rockphypy (Fig. 4.4), seismic-zfp and segyio (Fig. 4.5e), gstools (Fig. 4.17), xtgeo (Fig. 4.18b), neqsim (Fig. 4.18c), scikit-learn and PyTorch (Section 4.5), statsmodels and SciPy (Section 4.7) and Plotly (application tab 8; its export is configured at four times the screen resolution, white background, no grid, fonts ≥ 12 pt).

## 4.16 Cross-benchmark comparison with industry and recent literature

**Table 4.26.** Cross-benchmark comparison (this study versus published results). Errors for this study are converted to km/s by first-order linearisation, ΔVs = (3.048×10⁵ / DTS²)·ΔDTS evaluated at the mean DTS (162 µs/ft).

| Source / model | Data and validation | R² | Error | Remark |
|---|---|---|---|---|
| This study, Castagna mudrock (Task A) | Soku-13, blocked CV | 0.845 | 10.63 µs/ft ≈ 0.124 km/s | Industry baseline |
| This study, Hybrid-Avg (Task A) | Soku-13, blocked 5-fold, 10-ft buffer | 0.974 | 4.39 µs/ft ≈ 0.051 km/s | Within-well, depth-blocked |
| This study, ExtraTrees (Task A) | Soku-13, random 5-fold | 0.987 | 3.04 µs/ft ≈ 0.035 km/s | Optimistic (leakage) |
| This study, Gardner (Task B) | Soku-13 | −0.456 | 0.178 g/cc | Fails on sand–shale |
| This study, best ML (Task B) | Soku-13, blocked | 0.74 | 0.076 g/cc | Two inputs only |
| Rajabi et al. (2023), empirical equations | Marun field, Iran (Vs) | < 0.87 (Castagna ≈ 0.86) | > 0.11 km/s | Published benchmark ✓ |
| Rajabi et al. (2023), hybrid MELM models | Marun field, Iran | ≈ 0.96 | – | Published benchmark ✓ |
| Rajabi et al. (2023), CNN, unseen well | Marun field, Iran | 0.97 | 0.068 km/s | Cross-well test |
| Dehghani et al. (2024), random forest | One well, Darian carbonate, SW Iran; random 70/30 split, 20 runs | 0.9495 | RMSE reported inconsistently (9.46 / 3.08; units not stated) | Within-well random split ✓ |
| Ploton et al. (2020) | Ecological mapping | 0.53 random vs 0.14 spatial | – | CV optimism |
| Grinsztajn et al. (2022) | 45 tabular datasets | – | – | Trees beat deep nets on medium tabular data |

**Interpretation of Table 4.26.** *Empirical-equation baseline.* Rajabi et al. (2023) report that empirical equations in the Marun field gave R² < 0.87 and RMSE > 0.11 km/s, with Castagna's relation near R² ≈ 0.86. The present Castagna result (R² = 0.845; RMSE ≈ 0.124 km/s after unit conversion) falls in the same band, which indicates that the Soku-13 baseline is representative of the performance of the industry correlation rather than an artefact of this implementation. *Learned models.* The Hybrid-Avg blocked error (≈ 0.051 km/s, R² = 0.974) is lower than the unseen-well CNN error reported by Rajabi et al. (0.068 km/s, R² = 0.97) and the hybrid-MELM R² of ≈ 0.96, but this comparison **must not be read as superiority**: the published figure is a cross-well test, whereas the present figure is a within-well, depth-blocked test with a 10-ft buffer, a more benign generalisation task (Section 4.6 and Fig. 4.17a show that leakage persists up to ≈ 100 ft). The like-for-like statements supported by the data are (i) the relative improvement over the empirical baseline (59 % RMSE reduction here; the published CNN reduces error from > 0.11 to 0.068 km/s, ≥ 38 %), and (ii) the qualitative agreement that machine-learned models, including tree-based ones, outperform empirical equations by a wide margin. *Validation optimism.* The random-CV result for ExtraTrees (3.04 µs/ft, R² = 0.987) would, if used alone, suggest a 71 % improvement over Castagna; blocked CV reveals 46 % optimism, mirroring Ploton et al. (2020), where random cross-validation overstated spatial predictive R² almost four-fold (0.53 versus 0.14). *Model class.* The superiority of tree ensembles over the MLP, U-Net and FNO (Table 4.16) is consistent with Grinsztajn et al. (2022). *Within-well random-split studies.* Dehghani et al. (2024) estimated shear transit time in one carbonate well in south-west Iran with a random 70/30 split, and found random forest best (R² = 0.9495) among a multilayer perceptron, Bayesian and linear regression, SVM and LSBoost; the same ranking logic (forest ensembles ahead of neural networks and kernel methods) holds here (Table 4.7), and their R² is lower than the random-split R² of ExtraTrees here (0.987), which is unsurprising given a different lithology and input set. Their RMSE is reported inconsistently in the source (9.46 in the abstract, 3.08 in the table, units not stated), so it is not compared numerically. Such random-split figures cannot be used to rank methods against blocked or cross-well results. Ali and Qian (2026) report interpretable, uncertainty-aware machine-learning estimation of Vs from conventional logs; the record was verified but its metrics were not examined, so it is cited as context only. Finally, only two published geophysical benchmarks with comparable metrics were examined in detail in this work; no claim is made about commercial software, and the comparison to "recent industry benchmarks" is limited accordingly.

## 4.17 Hypothesis testing and synthesis of findings

**Table 4.27.** Summary of hypothesis tests.

| ID | Hypothesis | Evidence | Outcome |
|---|---|---|---|
| H1 | A learned hybrid reduces DTS error relative to the Castagna correlation | RMSE 10.63 → 4.39 µs/ft (−59 %); t = 27.4 (n_eff-adjusted ≈ 7.6); d_z = 0.75; Holm p < 0.001 | Supported |
| H2 | The hybrid outperforms the best single learner | Hybrid-Avg vs ExtraTrees: Δ = 0.050 µs/ft, Holm p = 0.215; vs Hybrid-Physics p = 0.149; best Friedman rank | Not supported (tie) |
| H3 | Stacking outperforms simple averaging | Hybrid-Stack is 0.62 µs/ft worse (Holm p < 0.001) | Rejected |
| H4 | Random CV overstates performance | Optimism 0–63 % across models at k = 5 | Supported |
| H5 | Deep sequence networks outperform tree ensembles | FNO 6.28, U-Net 6.28–6.80 vs ExtraTrees 4.46 µs/ft | Rejected |
| H6 | Context features and nested tuning improve accuracy | Paired ΔSE = -2.20 µs²/ft², p = 0.0009 (enhanced worse) | Rejected |
| H7 | Conformal intervals reach nominal coverage under blocked calibration | Absolute 0.861 and adaptive 0.945 at nominal 0.90 (10 blocks) | Adaptive supported; absolute rejected |
| H8 | Reducing input uncertainty narrows the reserve range | URI 0.877 → 0.723 (−17.6 %) under σ × 0.45 assumption | Supported conditionally (scenario) |
| H9 | Residuals are independent and normal | DW = 0.28; Ljung–Box p < 0.001; Shapiro p < 0.001 | Rejected |

**Synthesis.** Four conclusions are supported by the evidence. (1) Local learning removes most of the empirical-correlation error (≈ 59 % RMSE), and the gain is robust to the validation design, to the choice of learner and to the correction for autocorrelation. (2) Among learners, the differences among the top tier (Hybrid-Avg, ExtraTrees, Hybrid-Physics, GradBoost) are small (≤ 0.12 µs/ft, ≤ 2.6 %) and, for the first two, statistically indistinguishable; model selection should therefore weigh simplicity, speed and physical consistency, for which ExtraTrees (a single model) or Hybrid-Physics (physically anchored, least sensitive to buffer width) are defensible choices. (3) Validation design changes the reported accuracy by more than the model choice does (optimism 24–63 %, buffer effect ≈ 40 %), so the validation protocol must be reported with the metric. (4) Predictive uncertainty is only credible after calibration under blocked validation (adaptive conformal), and the residual autocorrelation (ρ₁ = 0.86) means independent-error propagation underestimates integrated uncertainty by a factor of about 3.6. Two findings are negative and equally informative: deep networks and context-enriched, tuned ensembles do not help at this data size, and uncertainty reduction in reserves is conditional on assumptions that field data must still validate.

## 4.18 Cross-well validation with the additional Soku wells

![**Figure 4.20.** Leave-one-well-out density prediction (inputs DT, GR). (a) RMSE and (b) R² for each held-out well; (c) Soku-13 checkshot interval slowness versus mean log DTC.](thesis/fig/Fig4_20_crosswell.png){width=6.4in}

**Table 4.28.** Leave-one-well-out density prediction (g/cc): RMSE of each model and R² of the two learners. Training uses every sample of the other three wells (every second sample, to limit autocorrelation).

| Held-out well | Gardner | Train-mean | Ridge | ExtraTrees | n | R² (ExtraTrees) | R² (Ridge) |
|---|---|---|---|---|---|---|---|
| S13 | 0.178 | 0.197 | 0.129 | 0.122 | 1372 | 0.321 | 0.238 |
| S26 | 0.118 | 0.092 | 0.048 | 0.050 | 11,010 | 0.579 | 0.619 |
| S30 | 0.110 | 0.117 | 0.073 | 0.074 | 10,602 | 0.548 | 0.561 |
| S32 | 0.092 | 0.088 | 0.064 | 0.067 | 8868 | 0.401 | 0.448 |

*Soku-26/-30/-32 intervals: 6,143–11,648, 6,890–12,190 and 6,286–10,719 ft; Soku-13: 12,795–13,480 ft. Gardner: ρ = 0.23·Vp^0.25 with Vp in ft/s. Soku-30 GR is a normalised curve (header note).*

**Interpretation of Figure 4.20 and Table 4.28.** The log files for Soku-26, -30 and -32 became available after the analyses of Sections 4.5–4.17, giving about 30,500 samples with compressional slowness, density and gamma ray. They contain no shear slowness, so Task A cannot be tested across wells; Task B (density from DT and GR) can. *(a)* In every held-out well the learned models beat Gardner and the training-mean predictor. For the three shallow wells ExtraTrees reaches RMSE 0.050 (Soku-26), 0.074 (Soku-30) and 0.067 g/cc (Soku-32), and Ridge 0.048, 0.073 and 0.064: the linear model is as good as, or slightly better than, the tree ensemble, which differs from the within-well result of Table 4.17. For Soku-13 held out, ExtraTrees (0.122 g/cc) is better than Ridge (0.129). The within-well blocked RMSE for Soku-13 was 0.076 g/cc, so predicting it from other wells is about 60 % worse; Soku-13 is also the deepest well here (12,795–13,480 ft, against at most 12,190 ft elsewhere) and has a higher mean density (2.36 against 2.21–2.27 g/cc), i.e. the test combines a well shift with extrapolation in depth. *(b)* R² ranges from 0.40 to 0.58 (ExtraTrees) and 0.45 to 0.62 (Ridge) for the three shallow wells and 0.32 (ExtraTrees) and 0.24 (Ridge) for Soku-13. Gardner has R² between −1.34 and 0.00 and is worse than predicting the training mean in two of the four wells (Soku-26 and -32) and has R² ≤ 0.00 in all four, reproducing the within-well failure of Section 4.9 in an independent test. *(c)* Checkshot interval slowness for Soku-13 (200-ft intervals, 12,040–13,438 ft) averages 2.1 µs/ft above the mean log DTC (RMSE 8.5 µs/ft), a bias of the order expected between low-frequency checkshot and high-frequency sonic data; the two series are uncorrelated at this 200-ft scale (r = −0.05), because the one-millisecond time resolution of the table limits the precision of individual interval slownesses to roughly ±10 µs/ft. The checkshots therefore support the average time–depth relationship but not an interval-by-interval calibration of the sonic.

**Implications.** (i) Cross-well generalisation of density from DT and GR is moderate (R² 0.3–0.6) and far below the within-well blocked value (0.74), confirming that single-well blocked validation is optimistic about transfer to new wells. (ii) With only two inputs and wells of different depth ranges, a linear model is competitive; the within-well advantage of tree ensembles does not carry over, which supports a physics-anchored or linear baseline in a cross-well hybrid. (iii) Differences in tool calibration between wells (for instance the normalised Soku-30 GR) are a probable contributor and should be handled by per-well normalisation. No significance test was applied because the four held-out wells are too few for a meaningful paired test; the differences between Ridge and ExtraTrees (0.001–0.003 g/cc) in the three shallow wells should be regarded as ties.

## 4.19 Multi-well scenario analysis (Tab: Multi-well & cross-well)

This section exercises every option of the multi-well tab: the feature set (compressional slowness DT alone, DT with raw gamma ray GR, DT with per-well-normalised gamma ray GR_n, and GR_n with normalised depth), the learner (Ridge, ExtraTrees, RandomForest, GradBoost), the amount of training data, and the Gardner et al. (1974) baseline with and without local recalibration. All results are leave-one-well-out (LOWO): each well is held out in turn and the model is trained on the other three, so the test well is never seen. Training samples are thinned by three and test samples by two to limit serial dependence; errors are expressed in g/cc.

![**Figure 4.21.** Multi-well scenarios (leave-one-well-out, ExtraTrees unless stated). (a) RMSE for four input sets in each held-out well. (b) RMSE as the number of training samples is varied. (c) Gardner relation (a = 0.23, b = 0.25) versus a power law recalibrated on the training wells.](thesis/fig/Fig4_21_multiwell_scenarios.png){width=6.4in}

**Table 4.29.** Leave-one-well-out RMSE (g/cc) for each input set and learner.

| Input set | Model | SOKU-26 | SOKU-30 | SOKU-32 | SOKU-13 | Mean |
|---|---|---|---|---|---|---|
| DT | ExtraTrees | 0.0835 | 0.1008 | 0.0798 | 0.1831 | 0.1118 |
| DT | GradBoost | 0.0822 | 0.0991 | 0.0810 | 0.1877 | 0.1125 |
| DT | RandomForest | 0.0884 | 0.1045 | 0.0850 | 0.1876 | 0.1164 |
| DT | Ridge | 0.0832 | 0.0994 | 0.0884 | 0.1822 | 0.1133 |
| DT+GR | ExtraTrees | 0.0494 | 0.0723 | 0.0646 | 0.1186 | 0.0762 |
| DT+GR | GradBoost | 0.0487 | 0.0714 | 0.0727 | 0.1206 | 0.0784 |
| DT+GR | RandomForest | 0.0526 | 0.0743 | 0.0749 | 0.1187 | 0.0801 |
| DT+GR | Ridge | 0.0478 | 0.0723 | 0.0647 | 0.1290 | 0.0784 |
| DT+GR_n | ExtraTrees | 0.0617 | 0.0709 | 0.0676 | 0.1254 | 0.0814 |
| DT+GR_n | GradBoost | 0.0626 | 0.0716 | 0.0675 | 0.1224 | 0.0810 |
| DT+GR_n | RandomForest | 0.0645 | 0.0730 | 0.0709 | 0.1225 | 0.0827 |
| DT+GR_n | Ridge | 0.0651 | 0.0719 | 0.0653 | 0.1309 | 0.0833 |
| DT+GR_n+depth | ExtraTrees | 0.0657 | 0.0737 | 0.0729 | 0.1293 | 0.0854 |
| DT+GR_n+depth | GradBoost | 0.0663 | 0.0733 | 0.0736 | 0.1262 | 0.0848 |
| DT+GR_n+depth | RandomForest | 0.0688 | 0.0774 | 0.0783 | 0.1266 | 0.0878 |
| DT+GR_n+depth | Ridge | 0.0648 | 0.0717 | 0.0726 | 0.1297 | 0.0847 |

**Interpretation of Figure 4.21(a) and Table 4.29.** Adding gamma ray to compressional slowness lowers the mean ExtraTrees RMSE from 0.1118 to 0.0762 g/cc (−32 %) and raises the mean R² from -0.10 to 0.49; DT alone has no cross-well skill (R² ≈ -0.10), which is consistent with the lithology dependence of the velocity–density relation in sand–shale sequences (Gardner et al., 1974). The result that raw GR outperforms the per-well-normalised GR_n (mean RMSE 0.0814 g/cc) for ExtraTrees in three of the four held-out wells (all except Soku-30) was not anticipated. A plausible but untested explanation is that min–max style normalisation of a single log removes real between-well differences in shale content and in tool response that happen to be informative, while the Soku-30 curve is already a normalised log, so that its normalisation is partly redundant. Adding normalised depth increases the error further (mean 0.0854 g/cc): depth is not transferable between wells: the Soku-13 window (12,795–13,480 ft) lies entirely below the logged intervals of the other three wells (6,143–12,190 ft; Section 4.2), so the learner extrapolates on this variable when Soku-13 is held out, and the normalised depth has different meaning in each well. Between learners the spread is small relative to the effect of the input set; for DT+GR the four learners differ by at most 0.004 g/cc in the mean RMSE.

**Interpretation of Figure 4.21(b).** Increasing the training set from about 1,303 to about 30,480 samples changes the RMSE by less than 0.01 g/cc in every well and not monotonically. The cross-well error is therefore limited by the shift between wells (different depth intervals, tool vintages and lithology mix), not by the sample size, and collecting more samples of the same wells would not reduce it. This agrees with the finding of Ploton et al. (2020) that validation error under spatial separation does not behave like random-split error, and it tells the practitioner that effort should go to additional wells and consistent log editing rather than to denser sampling.

**Table 4.30.** Paired moving-block bootstrap tests of squared-error differences within each held-out well (2,000 resamples, block length 60 samples, inputs DT and GR_n). A positive Δ means model B has the smaller squared error.

| Held-out well | Comparison (A vs B) | Δ = mean(eA² − eB²) (g/cc)² | CI low | CI high | p (block bootstrap) | Better model | n |
|---|---|---|---|---|---|---|---|
| SOKU-26 | Gardner vs Ridge | 0.00969 | 0.00823 | 0.01132 | 5.0e-04 | Ridge | 5505 |
| SOKU-26 | Ridge vs ExtraTrees | 4.4e-04 | 1.9e-04 | 7.3e-04 | 0.00100 | ExtraTrees | 5505 |
| SOKU-26 | RandomForest vs ExtraTrees | 3.5e-04 | 2.0e-04 | 5.0e-04 | 5.0e-04 | ExtraTrees | 5505 |
| SOKU-30 | Gardner vs Ridge | 0.00679 | 0.00544 | 0.00825 | 5.0e-04 | Ridge | 5301 |
| SOKU-30 | Ridge vs ExtraTrees | 1.5e-04 | -2.6e-04 | 5.0e-04 | 0.51600 | not resolved | 5301 |
| SOKU-30 | RandomForest vs ExtraTrees | 3.0e-04 | 6.6e-05 | 5.5e-04 | 0.01100 | ExtraTrees | 5301 |
| SOKU-32 | Gardner vs Ridge | 0.00429 | 0.00349 | 0.00529 | 5.0e-04 | Ridge | 4434 |
| SOKU-32 | Ridge vs ExtraTrees | -3.0e-04 | -7.1e-04 | 1.5e-04 | 0.20100 | not resolved | 4434 |
| SOKU-32 | RandomForest vs ExtraTrees | 4.6e-04 | 3.5e-04 | 6.0e-04 | 5.0e-04 | ExtraTrees | 4434 |
| SOKU-13 | Gardner vs Ridge | 0.01462 | 0.00877 | 0.02200 | 5.0e-04 | Ridge | 686 |
| SOKU-13 | Ridge vs ExtraTrees | 0.00142 | -3.4e-05 | 0.00267 | 0.05800 | not resolved | 686 |
| SOKU-13 | RandomForest vs ExtraTrees | -7.2e-04 | -0.00119 | -2.7e-04 | 0.00100 | RandomForest | 686 |

*The block bootstrap resamples contiguous runs so that the strong serial correlation of log samples (lag-1 autocorrelation 0.86 for Task A residuals, Section 4.8) does not inflate the effective sample size. The smallest attainable p is 1/2,000.*

**Interpretation of Table 4.30.** Replacing the Gardner relation by Ridge regression reduces the squared error significantly in all four wells (all p < 0.001), with Δ between 0.0043 and 0.0146 (g/cc)². Differences between the linear and the tree learners are small and well-dependent: ExtraTrees is better than Ridge in Soku-26 (p = 0.001), unresolved in Soku-30 and Soku-32 (confidence intervals include zero) and borderline in Soku-13 (p = 0.058). ExtraTrees beats RandomForest in three wells and loses in Soku-13. Because four wells constitute only four independent test units, no across-well significance test is reported; the sample-level tests quantify uncertainty within a well, not the uncertainty of generalising to a fifth well.

**Table 4.31.** Local recalibration of the power-law density–velocity relation ρ = a·(10⁶/DT)^b, fitted by log–log least squares on the three training wells.

| Held-out well | Fitted a | Fitted b | RMSE Gardner (g/cc) | RMSE recalibrated (g/cc) | Change (%) |
|---|---|---|---|---|---|
| SOKU-26 | 0.336 | 0.207 | 0.118 | 0.081 | -31.471 |
| SOKU-30 | 0.430 | 0.179 | 0.109 | 0.099 | -9.316 |
| SOKU-32 | 0.248 | 0.238 | 0.092 | 0.086 | -6.722 |
| SOKU-13 | 0.321 | 0.211 | 0.178 | 0.184 | 3.333 |

**Interpretation of Figure 4.21(c) and Table 4.31.** Refitting the coefficients on the training wells gives a ≈ 0.25–0.43 and b ≈ 0.18–0.24, against the published a = 0.23, b = 0.25 (Gardner et al., 1974). Recalibration lowers the RMSE by 31 % in the best well and by 7 % in the least improved of the three wells it helps, but increases it by 3.3 % in Soku-13, the deepest well. A recalibrated power law still leaves an RMSE of 0.081–0.184 g/cc, whereas the learners using GR reach 0.049–0.119 g/cc, so most of the improvement over the industry baseline in this data set comes from the lithology information in GR and not from re-tuning the velocity–density law.

## 4.20 Probabilistic, Bayesian and optimisation models (Tab: Probabilistic & Bayesian)

The probabilistic tab offers split-conformal prediction (MAPIE; Taquet et al., 2022) with absolute and gamma conformity scores, an exact Gaussian process with an ARD-type kernel implemented in GPyTorch (Gardner et al., 2018), Bayesian linear regression sampled with the No-U-Turn sampler in PyMC (Salvatier et al., 2016) and fitted by stochastic variational inference in Pyro (Bingham et al., 2018), hyper-parameter search with Optuna (Akiba et al., 2019), and non-negative convex stacking solved with CVXPY (Diamond & Boyd, 2016). Each method was run with each of the four wells held out, at three nominal coverage levels (0.80, 0.90, 0.95). Inputs are DT and the per-well-normalised gamma ray GR_n, chosen before the scenario study of Section 4.19 to limit tool-calibration differences between wells; Table 4.29 shows that raw GR would have been slightly more accurate for ExtraTrees, so the absolute RMSE values below are mildly pessimistic.

![**Figure 4.22.** Interval calibration under leave-one-well-out. (a) Empirical versus nominal coverage averaged over the four wells (dashed line: ideal). (b) Coverage at nominal 0.90 for each held-out well. (c) Mean width of the 90 % intervals (g/cc).](thesis/fig/Fig4_22_probabilistic_coverage.png){width=6.4in}

**Table 4.32.** Mean prediction-interval coverage probability (PICP) across the four held-out wells for each method and nominal level.

| Method | PICP at 0.80 | PICP at 0.90 | PICP at 0.95 |
|---|---|---|---|
| Bayes-linear (PyMC) | 0.717 | 0.813 | 0.862 |
| Bayes-linear (Pyro) | 0.718 | 0.813 | 0.863 |
| GP (gpytorch) | 0.704 | 0.798 | 0.850 |
| MAPIE-absolute | 0.776 | 0.850 | 0.897 |
| MAPIE-gamma | 0.739 | 0.850 | 0.901 |

**Table 4.33.** Accuracy, coverage and interval width at nominal 0.90 for each held-out well.

| Held-out well | Method | RMSE (g/cc) | PICP at 0.90 | Mean width (g/cc) |
|---|---|---|---|---|
| SOKU-26 | Bayes-linear (PyMC) | 0.065 | 0.933 | 0.231 |
| SOKU-26 | Bayes-linear (Pyro) | 0.065 | 0.935 | 0.231 |
| SOKU-26 | GP (gpytorch) | 0.062 | 0.923 | 0.214 |
| SOKU-26 | MAPIE-absolute | 0.056 | 0.959 | 0.237 |
| SOKU-26 | MAPIE-gamma | 0.056 | 0.936 | 0.229 |
| SOKU-30 | Bayes-linear (PyMC) | 0.072 | 0.877 | 0.211 |
| SOKU-30 | Bayes-linear (Pyro) | 0.072 | 0.877 | 0.211 |
| SOKU-30 | GP (gpytorch) | 0.074 | 0.827 | 0.193 |
| SOKU-30 | MAPIE-absolute | 0.082 | 0.910 | 0.283 |
| SOKU-30 | MAPIE-gamma | 0.082 | 0.903 | 0.228 |
| SOKU-32 | Bayes-linear (PyMC) | 0.065 | 0.927 | 0.223 |
| SOKU-32 | Bayes-linear (Pyro) | 0.066 | 0.926 | 0.223 |
| SOKU-32 | GP (gpytorch) | 0.068 | 0.871 | 0.204 |
| SOKU-32 | MAPIE-absolute | 0.074 | 0.972 | 0.314 |
| SOKU-32 | MAPIE-gamma | 0.074 | 0.958 | 0.247 |
| SOKU-13 | Bayes-linear (PyMC) | 0.131 | 0.515 | 0.205 |
| SOKU-13 | Bayes-linear (Pyro) | 0.131 | 0.515 | 0.205 |
| SOKU-13 | GP (gpytorch) | 0.124 | 0.571 | 0.193 |
| SOKU-13 | MAPIE-absolute | 0.143 | 0.561 | 0.260 |
| SOKU-13 | MAPIE-gamma | 0.143 | 0.602 | 0.226 |

**Interpretation of Figure 4.22 and Tables 4.32–4.33.** No method reaches nominal coverage on average. At the nominal 0.90 level the mean PICP is 0.850 for conformal intervals (both scores), 0.813 for Bayesian linear regression and 0.798 for the Gaussian process, and the shortfall relative to the nominal level is roughly constant at 0.08–0.10 for the model-based intervals but smaller for the conformal ones (0.02–0.05). The worst case is Soku-13, with PICP of 0.51–0.60, while in Soku-26, -30 and -32 the conformal intervals reach 0.910–0.972 and the model-based ones 0.83–0.94. Two effects operate. First, the Gaussian and Bayesian-linear intervals assume homoscedastic or kernel-driven noise and are overconfident when the error is dominated by a between-well bias (a systematic offset in the held-out well, not random scatter). Second, the finite-sample coverage guarantee of split-conformal prediction requires that calibration and test points be exchangeable; here the calibration set is drawn from other wells, so the guarantee does not apply to a new well, a limitation formalised by Barber et al. (2023) for non-exchangeable data and by Tibshirani et al. (2019) for covariate shift. The gamma (relative) score gives the same coverage at 0.90 as the absolute score with 15 % narrower intervals on average, because it scales the interval with the predicted density. The 0.90 intervals of the Gaussian process are the narrowest (0.201 g/cc) and the least reliable, which is the usual trade-off between sharpness and calibration (Gneiting et al., 2007). The practical consequence is that, in this data set, intervals computed from other wells should be widened or recalibrated with a few samples from the target well before use in reserve calculations.

![**Figure 4.23.** Bayesian, Optuna and stacking results. (a) Gaussian-process 90 % band and measured density in the held-out Soku-26. (b) Standardised GP residuals with the standard normal density. (c) Best leave-well-out RMSE versus Optuna trial. (d) Non-negative stacking weights found by CVXPY for each held-out well.](thesis/fig/Fig4_23_bayes_optuna_stack.png){width=6.4in}

**Table 4.34.** Bayesian linear regression: NUTS convergence diagnostics (PyMC, 2 chains × 300 draws) and agreement with stochastic variational inference (Pyro). Weights are for standardised inputs.

| Held-out well | max R-hat | min ESS | mean w(DT) | mean w(GR_n) | RMSE PyMC (g/cc) | RMSE Pyro (g/cc) | corr(PyMC, Pyro) |
|---|---|---|---|---|---|---|---|
| SOKU-26 | 1.0059 | 683.1105 | -0.4089 | 0.6273 | 0.0652 | 0.0646 | 1.0000 |
| SOKU-30 | 1.0168 | 560.6183 | -0.3712 | 0.6290 | 0.0716 | 0.0717 | 1.0000 |
| SOKU-32 | 1.0082 | 581.6291 | -0.4121 | 0.6055 | 0.0654 | 0.0657 | 1.0000 |
| SOKU-13 | 1.0089 | 620.3203 | -0.4210 | 0.6050 | 0.1307 | 0.1310 | 1.0000 |

**Interpretation of Figure 4.23(a)–(b) and Table 4.34.** The NUTS chains converged in every fold (maximum R-hat 1.017, below the 1.01–1.05 range commonly used as a threshold; Vehtari et al., 2021; minimum effective sample size 561). The posterior mean weights are stable across folds, about -0.40 for DT and +0.62 for GR_n (standardised inputs): density decreases as slowness increases, as expected from the velocity–density trend, and increases with gamma ray, as expected when shale is denser than the clean, gas-bearing sand. Variational inference in Pyro reproduces the NUTS predictions (correlation ≥ 1.000; RMSE differences below 0.0006 g/cc), so for this linear Gaussian model the cheaper approximation is adequate. Figure 4.23(a) shows the Gaussian-process mean over a 500-ft window of Soku-26 (9,000–9,500 ft): the model follows the shape of the measured density but sits above it by +0.044 g/cc on average (all depths), and Figure 4.23(b) shows the consequence: the standardised residuals are centred at -0.68 (not 0) with a standard deviation of 0.66 (not 1). The predictive standard deviation (0.065 g/cc) is larger than the residual scatter (0.043 g/cc) but the error is dominated by a well-level offset that the kernel cannot represent, which is why a mean-zero Gaussian band is both too wide in scatter and mis-centred. The other wells differ in kind: the standardised residuals have mean +0.26, +0.46 and +0.61 and standard deviation 1.19, 0.99 and 2.03 in Soku-30, -32 and -13; in Soku-13 the residual scatter is twice the predicted standard deviation, which is the over-confidence behind its PICP of 0.57. These patterns are the signature of dataset shift, and they explain why the coverage in Figure 4.22 depends on the well and not on the nominal level alone.

**Table 4.35.** CVXPY non-negative stacking (weights sum to one, fitted on a calibration half of the training wells) compared with the equal-weight mean and the single learners (RMSE in g/cc).

| Held-out well | w ET | w RF | w GB | w Ridge | RMSE stack | RMSE equal-weight | RMSE ET | RMSE RF | RMSE GB | RMSE Ridge |
|---|---|---|---|---|---|---|---|---|---|---|
| SOKU-26 | 0.408 | 0 | 0 | 0.592 | 0.056 | 0.055 | 0.056 | 0.058 | 0.057 | 0.059 |
| SOKU-30 | 0 | 0 | 0.829 | 0.171 | 0.080 | 0.080 | 0.082 | 0.080 | 0.080 | 0.083 |
| SOKU-32 | 0 | 0.235 | 0.680 | 0.085 | 0.074 | 0.073 | 0.074 | 0.074 | 0.074 | 0.074 |
| SOKU-13 | 0 | 0.057 | 0.456 | 0.487 | 0.144 | 0.143 | 0.143 | 0.142 | 0.141 | 0.148 |

**Interpretation of Table 4.35.** The convex weights are not stable between wells (ExtraTrees receives weight only in Soku-26, GradBoost dominates in Soku-30 and Soku-32, Ridge takes 0.59 and 0.49 of the weight in Soku-26 and Soku-13). The stacked RMSE equals the equal-weight mean to within 0.0011 g/cc and the best single learner to within 0.0029 g/cc, so optimised weighting brings no measurable advantage over averaging, in line with the Task A finding that a stacked hybrid was worse than a simple average (Section 4.5; Wolpert, 1992; Breiman, 1996).

**Table 4.36.** Effect of Optuna tuning (30 trials, leave-one-well-out inner objective on thinned pooled data) on ExtraTrees. Best ExtraTrees parameters: n = 250, max depth = 14, min leaf = 1, max features = 0.78 (inner RMSE 0.0856 g/cc); best GradBoost inner RMSE 0.0844 g/cc.

| Held-out well | Default ExtraTrees RMSE (g/cc) | Optuna-tuned RMSE (g/cc) | Change (%) |
|---|---|---|---|
| SOKU-26 | 0.0617 | 0.0622 | 0.8791 |
| SOKU-30 | 0.0709 | 0.0731 | 3.1352 |
| SOKU-32 | 0.0676 | 0.0665 | -1.6198 |
| SOKU-13 | 0.1254 | 0.1250 | -0.3017 |

*The tuning objective includes the held-out well; the tuned numbers are therefore optimistic by construction, and are still no better than the default.*

**Interpretation of Figure 4.23(c) and Table 4.36.** Both searches converge within about ten trials (Figure 4.23c): the inner leave-well-out RMSE falls from 0.105 to 0.086 g/cc for ExtraTrees and from 0.089 to 0.084 g/cc for GradBoost, and the curves are flat afterwards. The inner objective is computed on the pooled, thinned data and is larger than the per-well figures in Table 4.33 because each inner fold trains on three wells but is evaluated on the full held-out well with a different sampling. Re-evaluated in the standard LOWO design, the tuned ExtraTrees changes the RMSE by between -1.6 % and +3.1 %, i.e. it is not better than the defaults; the dominant error is the between-well shift, which no hyper-parameter controls. The finding is consistent with Grinsztajn et al. (2022), who report that tuning yields modest returns relative to model family on tabular data, and with the warning of Cawley and Talbot (2010) that selection by cross-validation can overfit the selection criterion.

## 4.21 Geostatistical analysis (Tab: Geostatistics & VTK)

The geostatistics tab fits experimental variograms of bulk density along depth with scikit-gstat (Mälicke, 2022), GSTools (Müller et al., 2022) and geostatsmodels, and performs ordinary kriging with PyKrige. The analysed windows (about 1,100–1,200 ft; every fourth sample, i.e. 2-ft spacing) are 10,500–11,600 ft (Soku-26), 9,000–10,200 ft (Soku-30), 8,500–9,700 ft (Soku-32) and 12,795–13,480 ft (Soku-13). Range conventions differ: scikit-gstat reports the effective range (where the model reaches 95 % of the sill), whereas GSTools reports the length scale ℓ, so that the practical range of its exponential model is about 3ℓ (Chilès & Delfiner, 2012).

![**Figure 4.24.** Variography and kriging of bulk density. (a)–(d) Empirical semivariograms (GSTools bins, black circles; geostatsmodels, green squares) with four GSTools model fits for Soku-26, Soku-30, Soku-32 and Soku-13. (e)–(h) Ordinary kriging with exponential variogram (red), 90 % kriging band (grey) and data (dots) for the same wells.](thesis/fig/Fig4_24_geostatistics.png){width=6.4in}

**Table 4.39.** Fitted variogram parameters for bulk density. Effective range = 3ℓ (exponential, Matérn, approximate) or √3·ℓ (Gaussian), ℓ for spherical models.

| Well | Library | Model | Range / length scale (ft) | Approx. effective range (ft) | Sill / variance | Nugget | Fit RMSE |
|---|---|---|---|---|---|---|---|
| SOKU-26 | scikit-gstat | exponential | 128.3324 | 128.3324 | 0.0083 | 0 | 0.0015 |
| SOKU-26 | scikit-gstat | spherical | 112.9693 | 112.9693 | 0.0083 | 0 | 0.0015 |
| SOKU-26 | scikit-gstat | gaussian | 103.9225 | 103.9225 | 0.0083 | 0 | 0.0015 |
| SOKU-26 | GSTools | Exponential | 23.8098 | 71.4293 | 0.0064 | 0.0017 | 7.4e-04 |
| SOKU-26 | GSTools | Spherical | 73.1981 | 73.1981 | 0.0052 | 0.0029 | 7.3e-04 |
| SOKU-26 | GSTools | Gaussian | 10170.9202 | 17616.5506 | 1.2e-06 | 0.0077 | 0.0013 |
| SOKU-26 | GSTools | Matern | 8719.7707 | 26159.3121 | 1.3e-07 | 0.0077 | 0.0013 |
| SOKU-30 | scikit-gstat | exponential | 1005.6476 | 1005.6476 | 0.0091 | 0 | 0.0015 |
| SOKU-30 | scikit-gstat | spherical | 919.9147 | 919.9147 | 0.0090 | 0 | 0.0016 |
| SOKU-30 | scikit-gstat | gaussian | 352.6853 | 352.6853 | 0.0076 | 0 | 0.0019 |
| SOKU-30 | GSTools | Exponential | 99.7891 | 299.3674 | 0.0019 | 0.0035 | 2.6e-04 |
| SOKU-30 | GSTools | Spherical | 265.2118 | 265.2118 | 0.0015 | 0.0038 | 2.8e-04 |
| SOKU-30 | GSTools | Gaussian | 122.0909 | 211.4677 | 0.0013 | 0.0041 | 3.0e-04 |
| SOKU-30 | GSTools | Matern | 84.4061 | 253.2183 | 0.0027 | 0.0028 | 2.4e-04 |
| SOKU-32 | scikit-gstat | exponential | 120.4538 | 120.4538 | 0.0063 | 0 | 0.0011 |
| SOKU-32 | scikit-gstat | spherical | 111.3555 | 111.3555 | 0.0063 | 0 | 0.0011 |
| SOKU-32 | scikit-gstat | gaussian | 104.6289 | 104.6289 | 0.0063 | 0 | 0.0011 |
| SOKU-32 | GSTools | Exponential | 23.3044 | 69.9132 | 0.0045 | 0.0018 | 5.2e-04 |
| SOKU-32 | GSTools | Spherical | 77.6678 | 77.6678 | 0.0035 | 0.0028 | 5.2e-04 |
| SOKU-32 | GSTools | Gaussian | 32.4237 | 56.1594 | 0.0031 | 0.0032 | 5.2e-04 |
| SOKU-32 | GSTools | Matern | 18.4621 | 55.3864 | 0.0033 | 0.0030 | 5.2e-04 |
| SOKU-13 | scikit-gstat | exponential | 115.0083 | 115.0083 | 0.0234 | 0 | 0.0082 |
| SOKU-13 | scikit-gstat | spherical | 103.5296 | 103.5296 | 0.0233 | 0 | 0.0081 |
| SOKU-13 | scikit-gstat | gaussian | 92.6175 | 92.6175 | 0.0233 | 0 | 0.0081 |
| SOKU-13 | GSTools | Exponential | 23.9417 | 71.8252 | 0.0231 | 1.4e-26 | 0.0037 |
| SOKU-13 | GSTools | Spherical | 68.1782 | 68.1782 | 0.0231 | 9.9e-17 | 0.0032 |
| SOKU-13 | GSTools | Gaussian | 28.6274 | 49.5841 | 0.0206 | 0.0025 | 0.0033 |
| SOKU-13 | GSTools | Matern | 16.1582 | 48.4747 | 0.0206 | 0.0025 | 0.0033 |

*Values > 1,000 ft with a variance near zero (GSTools Gaussian/Matérn in Soku-26) indicate a pure-nugget solution, i.e. the optimiser could not identify structure; they are shown for completeness and should not be interpreted as correlation lengths.*

**Interpretation of Figure 4.24(a)–(d) and Table 4.39.** All four semivariograms rise over the first 50–100 ft and then oscillate around the sill; this hole-effect pattern, clearest in Soku-13 (panel d) where the semivariance peaks near 90 ft and falls to about 60 % of that peak by 180 ft, reflects the alternation of sand and shale intervals of 100–200 ft thickness and violates the stationary monotone model assumed by exponential and spherical fits. Spherical ranges fitted by GSTools are 68–265 ft (median 75 ft), whereas scikit-gstat exponential effective ranges are 115–1006 ft; the larger values in the latter reflect its zero-nugget solutions and the non-stationarity, not a different geology. The nugget accounts for 36–72 % of the total variance in the three wells with a measurable nugget (the Soku-13 spherical fit has none), which is consistent with log noise and the 0.5-ft vertical resolution of the density tool. The geostatsmodels semivariance estimates agree visually with the GSTools bins (both estimate the same Matheron estimator, Matheron, 1963), so the choice of library affects only the fitting and plotting conveniences, not the experimental values. Gaussian and Matérn fits are unstable when the experimental curve has a hole effect, so a model should be chosen after inspection, not automatically.

**Table 4.40.** Ordinary-kriging block cross-validation (eight contiguous depth blocks, 40-ft exclusion buffer; PyKrige, four variogram models). The mean predictor is the standard deviation of the held-out values about their own mean (an optimistic baseline).

| Well | Variogram model | Block-CV RMSE (g/cc) | Mean-predictor RMSE (g/cc) | R² | Skill vs mean (%) | n |
|---|---|---|---|---|---|---|
| SOKU-26 | linear | 0.099 | 0.089 | -0.252 | -11.874 | 551 |
| SOKU-26 | spherical | 0.093 | 0.089 | -0.105 | -5.138 | 551 |
| SOKU-26 | exponential | 0.095 | 0.089 | -0.150 | -7.226 | 551 |
| SOKU-26 | gaussian | 0.097 | 0.089 | -0.206 | -9.826 | 551 |
| SOKU-30 | linear | 0.077 | 0.078 | 0.029 | 1.459 | 601 |
| SOKU-30 | spherical | 0.074 | 0.078 | 0.090 | 4.599 | 601 |
| SOKU-30 | exponential | 0.073 | 0.078 | 0.124 | 6.398 | 601 |
| SOKU-30 | gaussian | 0.092 | 0.078 | -0.402 | -18.405 | 601 |
| SOKU-32 | linear | 0.081 | 0.077 | -0.089 | -4.368 | 601 |
| SOKU-32 | spherical | 0.081 | 0.077 | -0.094 | -4.588 | 601 |
| SOKU-32 | exponential | 0.080 | 0.077 | -0.064 | -3.142 | 601 |
| SOKU-32 | gaussian | 0.082 | 0.077 | -0.131 | -6.340 | 601 |
| SOKU-13 | linear | 0.185 | 0.148 | -0.560 | -24.916 | 343 |
| SOKU-13 | spherical | 0.177 | 0.148 | -0.427 | -19.444 | 343 |
| SOKU-13 | exponential | 0.178 | 0.148 | -0.448 | -20.332 | 343 |
| SOKU-13 | gaussian | 0.182 | 0.148 | -0.516 | -23.145 | 343 |

**Interpretation of Figure 4.24(e)–(h) and Table 4.40.** The kriged curves follow the data inside each window and the 90 % band widens at the window edges, as expected. The block cross-validation, however, shows almost no predictive skill when whole blocks of about 140 ft are removed: R² is negative in 13 of 16 well–variogram combinations, and the only positive values are in Soku-30 (best: exponential, R² = 0.12, skill 6.4 % relative to the mean predictor). The reason is geometric: the fitted spherical ranges (about 68–78 ft in Soku-26, -32 and -13, and 265 ft in Soku-30) are comparable to or shorter than the removed blocks (about 140 ft, with 40-ft buffers on each side), so predictions in the block interior revert to the local mean, which is itself poorly estimated; the one well with positive skill, Soku-30, is the one with the longest range. Kriging is therefore a smoother and interpolator for short gaps (log editing, missing intervals; compare Bader et al., 2019), not a means of predicting density across 100-ft or longer gaps; for such gaps the multivariate models in Sections 4.9 and 4.19 that use DT and GR are required. Differences between variogram models (best–worst RMSE spread 0.019 g/cc) are small compared with the gap-length effect.

## 4.22 Three-dimensional visualisation and VTK export

The VTK tab converts the well data to polylines with attached curves and writes XML PolyData (.vtp), a MultiBlock container (.vtm) and, for the synthetic seismic cube of Section 4.4, an ImageData volume (.vti). The Soku-13 trajectory is built from the .pth stations (easting, northing) with true vertical depth interpolated from the deviation survey at the matching measured depth, preceded by a vertical segment from the surface (an assumption, because the first .pth station is at 10,561 ft MD); Soku-26, -30 and -32 are drawn as vertical wells at their wellhead coordinates, since no deviation surveys were supplied for them (their inclination is therefore not known and the lateral positions at depth are uncertain). The Soku-32 wellhead is that of the Well_32 note, which places it within metres of Soku-13.

![**Figure 4.25.** Three-dimensional outputs. (a) Well paths rendered with PyVista and coloured by bulk density (grey: no density log), vertical exaggeration 1. (b) Orthogonal slices through the synthetic seismic volume exported as .vti. (c) Wellhead map relative to Soku-13.](thesis/fig/Fig4_25_vtk.png){width=6.4in}

**Table 4.41.** Files written by the VTK export (points, cells and arrays read back with PyVista).

| File | VTK type | Points | Cells | Point arrays | Size (kB) |
|---|---|---|---|---|---|
| SOKU_13.vtp | PolyData | 23 | 22 | RHOB, MD_ft | 3.6 |
| SOKU_26.vtp | PolyData | 26,003 | 26,002 | RHOB, MD_ft | 394.2 |
| SOKU_30.vtp | PolyData | 26,002 | 26,001 | RHOB, MD_ft | 417.5 |
| SOKU_32.vtp | PolyData | 24,403 | 24,402 | RHOB, MD_ft | 386.7 |
| wells.vtm | MultiBlock | 0 | 0 | – | 0.5 |
| synthetic_volume.vti | ImageData | 38,125 | 34,560 | amplitude | 206.2 |

**Interpretation of Figure 4.25 and Table 4.41.** The exported set contains four well polylines (76,431 points in total), one multi-block index and one volume of 38,125 points; every file was read back by PyVista, which verifies that the writer produces valid VTK XML. Panel (c) shows that Soku-13 and Soku-32 are essentially co-located (re-drill slot), Soku-26 lies about 0.9 km north-east and Soku-30 about 4.9 km east-north-east; the wells are therefore sufficient to sample lateral variability at kilometre scale but not to constrain a three-dimensional geostatistical model (four points), which is why no areal kriging is reported. Soku-13 has only 23 stations because the .pth file lists 22 stations. The files open directly in ParaView, napari or mayavi; those graphical viewers need a display and were not run in the headless environment.

## 4.23 Enhancement of the shear-slowness models with Optuna (Task A)

To test whether systematic tuning improves Task A, ExtraTrees and gradient boosting were tuned with Optuna inside each outer depth-blocked training set (outer: five folds, 10-ft buffer; inner: four blocked folds; 20 trials per outer fold), so that the outer test blocks never influenced the search (nested validation).

![**Figure 4.26.** Task A tuning. (a) Blocked 5-fold RMSE of default and Optuna-tuned learners and Ridge. (b) Measured versus predicted DTS for tuned ExtraTrees. (c) Absolute error versus depth for default and tuned ExtraTrees and tuned GradBoost.](thesis/fig/Fig4_26_taskA_optuna.png){width=6.4in}

**Table 4.37.** Nested, depth-blocked 5-fold performance of default and Optuna-tuned learners (Task A, n = 1,338).

| Model | RMSE (µs/ft) | MAE (µs/ft) | R² | Bias (µs/ft) |
|---|---|---|---|---|
| ET default | 4.429 | 3.369 | 0.973 | 0.076 |
| GB default | 4.468 | 3.378 | 0.973 | 0.264 |
| ET Optuna | 4.480 | 3.408 | 0.972 | 0.059 |
| GB Optuna | 4.784 | 3.622 | 0.969 | -0.064 |
| Ridge | 5.866 | 4.412 | 0.953 | -0.095 |

**Table 4.38.** Paired moving-block bootstrap tests (block length 30 samples, 2,000 resamples) for the Task A models. Negative Δ favours model A.

| Model A | Model B | Δ = mean(eA² − eB²) (µs/ft)² | CI low | CI high | p (block bootstrap) |
|---|---|---|---|---|---|
| ET default | ET Optuna | -0.455 | -1.128 | 0.261 | 0.215 |
| GB default | GB Optuna | -2.932 | -5.165 | -0.161 | 0.030 |
| ET Optuna | GB Optuna | -2.819 | -5.620 | 0.523 | 0.107 |
| ET default | Ridge | -14.793 | -22.793 | -6.260 | 5.0e-04 |

**Interpretation of Figure 4.26 and Tables 4.37–4.38.** Nested tuning did not improve accuracy. Default ExtraTrees (RMSE 4.43 µs/ft, R² = 0.973) is statistically indistinguishable from tuned ExtraTrees (4.48 µs/ft; p = 0.215), and tuned gradient boosting is significantly worse than its default (4.78 versus 4.47 µs/ft; p = 0.030). The parameters selected in the five outer folds vary widely (for ExtraTrees the maximum depth ranges from 7 to 22 and the number of trees from 100 to 250), which shows that the inner objective is flat and noisy with about 1,000 training samples; the search therefore fits inner-fold noise, the over-fitting of model selection described by Cawley and Talbot (2010). The result agrees with the earlier finding that nested random search and context features did not help (hypothesis H6, Table 4.27) and is consistent with the absence of a significant gap between the best single learner and the hybrid average (H2). All tree ensembles remain significantly better than Ridge (Δ = -14.8 (µs/ft)², p < 0.001) and about 58 % better in RMSE than the Castagna baseline (10.63 µs/ft; Ridge is 45 % better). In Figure 4.26(b) the predictions follow the 1:1 line; the visible departures are a group of samples with measured DTS of 195–200 µs/ft that are over-predicted by roughly 5–10 µs/ft and a few samples near 172 µs/ft that are under-predicted by about 20 µs/ft. Figure 4.26(c) shows that the three learners have almost the same error profile: the largest errors (up to about 24 µs/ft) occur in the first 40 ft of the window (12,795–12,830 ft) and the remainder fluctuates between 0 and about 10 µs/ft for all of them, i.e. they share the same unexplained, spatially structured component (the autocorrelated residuals of Section 4.8), so changing the learner cannot remove it.

## 4.24 Coverage of the software tabs and execution log

**Table 4.42.** Coverage of the 14 application tabs. An automated test loaded the application, clicked every one of its 6 action buttons and recorded exceptions and errors (none occurred).

| Tab(s) | Options available | Scenarios run | Where reported |
|---|---|---|---|
| Guide, Libraries, References | Static guide, library audit (import and version), reference list | Library audit executed on load | Section 4.15 |
| Data & QC | LAS/SEG-Y/.pth upload, curve QC, depth window, null handling | Soku-13 LAS, .pth; QC statistics | Sections 4.2–4.3 |
| Petrophysics | Vsh, porosity, Sw (Archie/Simandoux), net pay cut-offs | Cut-off sweep (Vsh, φ, Sw) | Section 4.3 |
| Rock physics & seismic | Gassmann fluid substitution, Backus, synthetic volume, SEG-Y and ZFP | Fluid and grid sweeps; compression ratio; button executed in test | Section 4.4 |
| ML benchmark, Significance & GOF | Eleven models, random/blocked CV, k, buffer, ablation, Friedman/Holm, residual GOF | Batch grid; button executed in test | Sections 4.5–4.8 |
| Uncertainty & reserves | Conformal intervals, Monte Carlo and Sobol reserves, URI | Scenario table, tornado | Sections 4.10–4.11 |
| Visualisation 1D–9D, Industry benchmark | 1D–9D plots, S-curves, polynomial/non-polynomial fits, benchmark table | Fit comparison; nine-dimensional panel | Sections 4.13–4.14, 4.16 |
| Multi-well & cross-well | Feature set, thinning, LOWO, map, checkshot | 4 input sets × 4 learners × 4 wells; 5 training sizes; Gardner recalibration; button executed | Section 4.19, Tables 4.29–4.31 |
| Probabilistic & Bayesian | MAPIE, GPyTorch, GPy, PyMC, Pyro, Optuna, CVXPY | 5 interval methods × 3 levels × 4 wells; diagnostics; stacking; 2 Optuna studies; button executed | Section 4.20, Tables 4.32–4.36 |
| Geostatistics & VTK | scikit-gstat, GSTools, geostatsmodels, PyKrige, .vtp/.vtm/.vti export | 4 wells × 4–7 models; block-CV kriging; 6 exported files; both buttons executed | Sections 4.21–4.22, Tables 4.39–4.41 |

**Interpretation of Table 4.42.** All 14 tabs were loaded and all 6 action buttons were executed without exceptions or error messages; the number of rendered data tables in the page grew from 7 to 16 as the analyses ran. The application exposes 14 sliders and 7 selection boxes in its initial state, so a full factorial test of every widget combination is not feasible; the factorial scenarios that carry scientific weight were run in batch (Sections 4.5–4.23) and the interface test establishes that each code path executes. Large-file handling (chunked upload, 6 GB limit configured in the server settings) was configured but not stress-tested at that size.

## 4.25 Comparison with recent benchmarks and synthesis of the new results

**Table 4.43.** New results placed against the baseline and a published cross-well benchmark. R² and errors are for different quantities (density and shear slowness) and are not directly comparable between rows.

| Result | Data and validation | R² / coverage | Error | Remark |
|---|---|---|---|---|
| Density from DT + GR, cross-well (ExtraTrees) | Soku wells, leave-one-well-out | 0.36–0.59 | 0.049–0.119 g/cc | Unseen wells |
| Gardner et al. (1974) relation | Soku wells, same protocol | ≤ 0 | 0.092–0.178 g/cc | Industry baseline |
| Recalibrated power law | Soku wells, same protocol | – | 0.081–0.184 g/cc | Local calibration |
| Task A tuned ExtraTrees (nested) | Soku-13, depth-blocked | 0.972 | 4.48 µs/ft | No gain over default |
| Rajabi et al. (2023), CNN on an unseen well | Marun field | 0.97 | 0.068 km/s | Published cross-well test ✓ |
| Conformal coverage under shift | Soku wells, MAPIE at nominal 0.90 | PICP 0.56–0.97 | – | Barber et al. (2023): guarantee lost under shift |

**Interpretation of Table 4.43.** Cross-well density prediction from DT and GR reaches R² of about 0.4–0.6, far below the within-well blocked value (R² = 0.74, Section 4.9) and well below the 0.97 that Rajabi et al. (2023) report for a CNN predicting shear velocity in an unseen well; the comparison is indicative only, since that study targets a different quantity, a different basin and a richer input suite. The industry baseline fails more severely (R² ≤ 0), and its failure is not repaired by local recalibration in the deepest well. Two lessons recur across Sections 4.19–4.23: (i) the dominant uncertainty is between-well shift, so hyper-parameter tuning (Tables 4.36–4.38), stacking (Table 4.35) and more samples (Figure 4.21b) bring no gain, while a physically informative input (GR) does (Table 4.29); and (ii) interval methods calibrated on other wells under-cover the new well (Figure 4.22) unless the target well supplies calibration data.

**Synthesis of the new results.** (1) Gamma ray is the single most valuable addition to compressional slowness for cross-well density (mean RMSE −32 %), raw GR outperforming the per-well-normalised version in three of four wells. (2) Replacing the Gardner relation by a data-driven model significantly reduces squared error in every well (Table 4.30), whereas differences among Ridge, ExtraTrees and the Gaussian process are small and well-dependent. (3) Interval coverage is below nominal for every method (Table 4.32) and collapses in Soku-13; conformal intervals are the best calibrated but still not valid under shift. (4) Bayesian linear regression by NUTS and by variational inference agree, and the NUTS diagnostics indicate convergence (Table 4.34). (5) Optuna tuning and convex stacking do not improve on defaults or on simple averaging. (6) Variograms show hole-effect structure and ranges of tens of feet, so kriging cannot bridge gaps of the order of 100 ft (Table 4.40). (7) The VTK export produces valid, re-readable files, but the lateral structure cannot be modelled from four wells (Table 4.41).

## 4.26 Limitations of the results

1. **Single well for Task A.** Shear-slowness results are within-well and depth-blocked; cross-well Task A is impossible because the other wells have no DTS. Cross-well density (Section 4.18) shows that transfer to new wells is markedly weaker. 2. **Window and sample size.** Complete RHOB/TNPH coverage restricts the analysis to 685 ft (1,338 samples), strongly autocorrelated (n_eff ≈ 100). 3. **Buffer.** The buffers used (≤ 30 ft) are shorter than the estimated practical range (≈ 100 ft); reported errors may be mildly optimistic. 4. **Synthetic components.** The seismic volume, top-structure map and GRV are demonstrations; reserve parameters (area, thickness, Bo, σ scaling) are assumptions. 5. **Compression test.** The ZFP file-size ratio is not informative for the small test volume; nominal ratios and SNR are reported. 6. **File semantics.** The .pth columns were interpreted (z = two-way time) from magnitudes and the checkshot; the format is undocumented. 7. **Statistics.** Several tests assume independence; where residual autocorrelation is present the p-values are optimistic and were supplemented with corrected, blocked or repeated analyses. 8. **Benchmarks.** Published figures are quoted from one verified geophysical study; unit conversion of errors uses a first-order approximation. 9. **Unavailable inputs.** Absent SEG-Y/UNRST and unparsed proprietary IPDB/ROKDOC files prevented the seismic-to-reserve integration with real data. 10. **Cross-well scope (Sections 4.19–4.22).** Only four wells (three LQC logs plus the Soku-13 window) are available, so cross-well results rest on four test units, no across-well significance test is meaningful, and the sample-level block-bootstrap tests quantify within-well uncertainty only. 11. **Probabilistic models.** Intervals are evaluated with calibration data from other wells; coverage is below nominal in every method and the Bayesian models are linear in two inputs. 12. **Geostatistics.** Variograms are one-dimensional along depth; no areal kriging is possible with four wells; library range conventions differ. 13. **VTK paths.** Soku-26, -30 and -32 are drawn as vertical wells because no deviation surveys were supplied; the Soku-13 stub from the surface to 10,561 ft is assumed vertical. 14. **Unverified references.** Entries marked † have not been checked against a bibliographic database.

## References

Verification key: ✓ = bibliographic details checked against Crossref, arXiv or publisher records on 14 December 2026; † = not independently verified (Gassmann, 1951, and the entries marked † in this list remain in this category). Citation *use* (that each source supports the sentence it is attached to) was verified only for Rajabi et al. (2023), Ploton et al. (2020) and Grinsztajn et al. (2022).

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. arXiv. https://arxiv.org/abs/1907.10902 ✓

Ali, A., & Qian, R. (2026). Interpretable and uncertainty-aware machine learning for shear-wave velocity estimation from conventional well logs. *Earth Science Informatics, 19*(8), Article 142. https://doi.org/10.1007/s12145-026-02193-9 ✓ (Crossref record only; content not reviewed)

Anderson, T. W., & Darling, D. A. (1954). A test of goodness of fit. *Journal of the American Statistical Association, 49*(268), 765–769. ✓

Backus, G. E. (1962). Long-wave elastic anisotropy produced by horizontal layering. *Journal of Geophysical Research, 67*(11), 4427–4440. ✓

Bader, S., Wu, X., & Fomel, S. (2019). Missing log data interpolation and semiautomatic seismic well ties using data matching techniques. *Interpretation, 7*(2), T347–T361. https://doi.org/10.1190/INT-2018-0044.1 ✓ (checked against the attached article's front matter)

Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics, 51*(2), 816–845. †

Bingham, E., Chen, J. P., Jankowiak, M., Obermeyer, F., Pradhan, N., Karaletsos, T., Singh, R., Szerlip, P., Horsfall, P., & Goodman, N. D. (2018). *Pyro: Deep universal probabilistic programming*. arXiv. https://arxiv.org/abs/1810.09538 ✓ (title and first authors checked)

Breiman, L. (1996). Stacked regressions. *Machine Learning, 24*(1), 49–64. ✓

Castagna, J. P., Batzle, M. L., & Eastwood, R. L. (1985). Relationships between compressional-wave and shear-wave velocities in clastic silicate rocks. *Geophysics, 50*(4), 571–581. ✓

Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. †

Chilès, J.-P., & Delfiner, P. (2012). *Geostatistics: Modeling spatial uncertainty* (2nd ed.). Wiley. †

Dehghani, M., Jahani, S., & Ranjbar, A. (2024). Comparing the performance of machine learning methods in estimating the shear wave transit time in one of the reservoirs in southwest of Iran. *Scientific Reports, 14*, Article 4744. https://doi.org/10.1038/s41598-024-55535-2 ✓ (bibliographic record and quoted results read; the RMSE inconsistency is in the source)

Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30. ✓ (existence confirmed)

Diamond, S., & Boyd, S. (2016). *CVXPY: A Python-embedded modeling language for convex optimization*. arXiv. https://arxiv.org/abs/1603.00943 ✓

Gardner, G. H. F., Gardner, L. W., & Gregory, A. R. (1974). Formation velocity and density: The diagnostic basics for stratigraphic traps. *Geophysics, 39*(6), 770–780. ✓

Gardner, J. R., Pleiss, G., Bindel, D., Weinberger, K. Q., & Wilson, A. G. (2018). *GPyTorch: Blackbox matrix-matrix Gaussian process inference with GPU acceleration*. arXiv. https://arxiv.org/abs/1809.11165 ✓ (author order as on the arXiv record: Gardner, Pleiss, Bindel, Weinberger, Wilson)

Gassmann, F. (1951). Über die Elastizität poröser Medien. *Vierteljahrsschrift der Naturforschenden Gesellschaft in Zürich, 96*, 1–23. †

Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B, 69*(2), 243–268. †

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems, 35* (Datasets and Benchmarks Track). arXiv:2207.08815 ✓ (arXiv record; proceedings venue per search results)

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. ✓ (existence confirmed; volume and pages not shown by the sources consulted)

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. ✓

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association, 113*(523), 1094–1111. ✓

Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics, 45*(1), 255–268. ✓

Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). *Fourier neural operator for parametric partial differential equations*. arXiv:2010.08895. ✓ (arXiv record, v3; the ICLR 2021 venue was not stated on the page, so it is cited as a preprint)

Matheron, G. (1963). Principles of geostatistics. *Economic Geology, 58*(8), 1246–1266. †

Mavko, G., Mukerji, T., & Dvorkin, J. (2009). *The rock physics handbook* (2nd ed.). Cambridge University Press. ✓ (title, edition, publisher confirmed; page-level use not checked)

Mälicke, M. (2022). SciKit-GStat 1.0: A SciPy-flavored geostatistical variogram estimation toolbox written in Python. *Geoscientific Model Development, 15*(6), 2505–2532. https://doi.org/10.5194/gmd-15-2505-2022 ✓

Müller, S., Schüler, L., Zech, A., & Heße, F. (2022). GSTools v1.3: A toolbox for geostatistical modelling in Python. *Geoscientific Model Development, 15*(7), 3161–3182. https://doi.org/10.5194/gmd-15-3161-2022 ✓

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. ✓

Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A., Gourlet-Fleury, S., & Pélissier, R. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications, 11*, Article 4540. https://doi.org/10.1038/s41467-020-18321-y ✓

Rajabi, M., Hazbeh, O., Davoodi, S., Wood, D. A., Soltani Tehrani, P., Ghorbani, H., Mehrad, M., Mohamadian, N., Rukavishnikov, V. S., & Radwan, A. E. (2023). Predicting shear wave velocity from conventional well logs with deep and hybrid machine learning algorithms. *Journal of Petroleum Exploration and Production Technology, 13*, 19–42. https://doi.org/10.1007/s13202-022-01531-z ✓ (title, ten authors, journal, volume, pages and DOI confirmed)

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., … Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. ✓

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In *Medical Image Computing and Computer-Assisted Intervention* (pp. 234–241). Springer. ✓

Salvatier, J., Wiecki, T. V., & Fonnesbeck, C. (2016). Probabilistic programming in Python using PyMC3. *PeerJ Computer Science, 2*, e55. † (the PeerJ preprint record was found; journal details not verified)

Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for normality (complete samples). *Biometrika, 52*(3–4), 591–611. ✓

Sullivan, C. B., & Kaszynski, A. A. (2019). PyVista: 3D plotting and mesh analysis through a streamlined interface for the Visualization Toolkit (VTK). *Journal of Open Source Software, 4*(37), 1450. https://doi.org/10.21105/joss.01450 ✓

Taquet, V., Blot, V., Morzadec, T., Lacombe, L., & Brunel, N. (2022). *MAPIE: An open-source library for distribution-free uncertainty quantification*. arXiv. https://arxiv.org/abs/2207.12274 ✓

Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019). Conformal prediction under covariate shift. *Advances in Neural Information Processing Systems, 32*. †

Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved R̂ for assessing convergence of MCMC. *Bayesian Analysis, 16*(2), 667–718. https://doi.org/10.1214/20-BA1221 ✓ (title, authors and DOI checked; journal and pages from memory)

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259. ✓

