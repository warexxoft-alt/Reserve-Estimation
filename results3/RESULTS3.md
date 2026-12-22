# Multi-well extension: results (density, inputs DT + per-well-normalised GR)

Leave-one-well-out (LOWO), four wells (Soku-26, -30, -32 LQC logs; Soku-13 analysis window). Training thinned x3, test thinned x2. Source: `experiments_multiwell.py` → `LOWO_probabilistic.csv`.

| Held-out | Gardner | Ridge | ET + MAPIE | GP (gpytorch) | Bayes-linear (PyMC) |
|---|---|---|---|---|---|
| Soku-26 | 0.118 | 0.065 | **0.056** | 0.062 | 0.065 |
| Soku-30 | 0.109 | 0.072 | 0.082 | 0.074 | **0.072** |
| Soku-32 | 0.093 | **0.065** | 0.074 | 0.068 | 0.065 |
| Soku-13 | 0.178 | 0.131 | 0.143 | **0.123** | 0.131 |

RMSE in g/cc. Mean 90 % PICP across wells: ET+MAPIE 0.850, PyMC 0.813, GP 0.801 (nominal 0.90).

## Reading
* Every data-driven model beats Gardner in every held-out well (RMSE −25 % to −47 %); Gardner R² ≤ 0 in all four.
* No model wins consistently (4 folds); differences between Ridge, GP and Bayes-linear are ≤0.003 g/cc in three wells. With n = 4 wells no formal significance test is meaningful, so none is claimed.
* Coverage falls below nominal under well-to-well shift: MAPIE reaches 0.96/0.91/0.97 in Soku-26/-30/-32 but only 0.56 in Soku-13 (different depth, GR tool, lithology). Conformal guarantees assume exchangeability, which cross-well transfer violates; this is a limit, not a result to hide.
* Soku-13 is the hardest well (RMSE 0.12–0.14), consistent with its 12,800–13,480 ft window lying 1,000+ ft below the training logs' range.
* DTS exists only in Soku-13, so Task A (shear slowness) remains single-well.
