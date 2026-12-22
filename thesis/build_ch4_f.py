# Part F: merge new references (sorted) into the reference block and update the verification key
i = [k for k, x in enumerate(OUT) if x.startswith("Verification key")][0]; blk = OUT[i]; parts = [p for p in blk.split("\n\n") if p.strip()]; key = parts[0]; ents = parts[1:]
new = """Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. arXiv. https://arxiv.org/abs/1907.10902 ✓
Bader, S., Wu, X., & Fomel, S. (2019). Missing log data interpolation and semiautomatic seismic well ties using data matching techniques. *Interpretation, 7*(2), T347–T361. https://doi.org/10.1190/INT-2018-0044.1 ✓ (checked against the attached article's front matter)
Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics, 51*(2), 816–845. †
Bingham, E., Chen, J. P., Jankowiak, M., Obermeyer, F., Pradhan, N., Karaletsos, T., Singh, R., Szerlip, P., Horsfall, P., & Goodman, N. D. (2018). *Pyro: Deep universal probabilistic programming*. arXiv. https://arxiv.org/abs/1810.09538 ✓ (title and first authors checked)
Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. †
Chilès, J.-P., & Delfiner, P. (2012). *Geostatistics: Modeling spatial uncertainty* (2nd ed.). Wiley. †
Diamond, S., & Boyd, S. (2016). *CVXPY: A Python-embedded modeling language for convex optimization*. arXiv. https://arxiv.org/abs/1603.00943 ✓
Gardner, J. R., Pleiss, G., Bindel, D., Weinberger, K. Q., & Wilson, A. G. (2018). *GPyTorch: Blackbox matrix-matrix Gaussian process inference with GPU acceleration*. arXiv. https://arxiv.org/abs/1809.11165 ✓ (author order as on the arXiv record: Gardner, Pleiss, Bindel, Weinberger, Wilson)
Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B, 69*(2), 243–268. †
Mälicke, M. (2022). SciKit-GStat 1.0: A SciPy-flavored geostatistical variogram estimation toolbox written in Python. *Geoscientific Model Development, 15*(6), 2505–2532. https://doi.org/10.5194/gmd-15-2505-2022 ✓
Matheron, G. (1963). Principles of geostatistics. *Economic Geology, 58*(8), 1246–1266. †
Müller, S., Schüler, L., Zech, A., & Heße, F. (2022). GSTools v1.3: A toolbox for geostatistical modelling in Python. *Geoscientific Model Development, 15*(7), 3161–3182. https://doi.org/10.5194/gmd-15-3161-2022 ✓
Salvatier, J., Wiecki, T. V., & Fonnesbeck, C. (2016). Probabilistic programming in Python using PyMC3. *PeerJ Computer Science, 2*, e55. † (the PeerJ preprint record was found; journal details not verified)
Sullivan, C. B., & Kaszynski, A. A. (2019). PyVista: 3D plotting and mesh analysis through a streamlined interface for the Visualization Toolkit (VTK). *Journal of Open Source Software, 4*(37), 1450. https://doi.org/10.21105/joss.01450 ✓
Taquet, V., Blot, V., Morzadec, T., Lacombe, L., & Brunel, N. (2022). *MAPIE: An open-source library for distribution-free uncertainty quantification*. arXiv. https://arxiv.org/abs/2207.12274 ✓
Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019). Conformal prediction under covariate shift. *Advances in Neural Information Processing Systems, 32*. †
Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved R̂ for assessing convergence of MCMC. *Bayesian Analysis, 16*(2), 667–718. https://doi.org/10.1214/20-BA1221 ✓ (title, authors and DOI checked; journal and pages from memory)""".split("\n")
import re
srt = lambda x: re.sub(r"[^a-z]", "", x.lower())
ents = sorted(ents + new, key=srt); key = key.replace("(only Gassmann, 1951, remains in this category)", "(Gassmann, 1951, and the entries marked † in this list remain in this category)")
OUT[i] = key + "\n\n" + "\n\n".join(ents) + "\n"
