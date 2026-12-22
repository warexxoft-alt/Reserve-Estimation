"""Metrics and significance tests."""
import numpy as np, pandas as pd
from scipy import stats

def metrics(y, p, k=1):
    y, p = np.asarray(y, float), np.asarray(p, float); e = y - p; n = len(y)
    ss_res, ss_tot = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj = 1 - (1 - r2) * (n - 1) / max(n - k - 1, 1)
    return dict(RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), R2=r2, adjR2=adj, Bias=np.mean(p - y),
                MAPE=100 * np.mean(np.abs(e / np.where(y == 0, np.nan, y))), Pearson=np.corrcoef(y, p)[0, 1] if n > 2 else np.nan,
                CCC=2 * np.cov(y, p)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2) if n > 2 else np.nan,
                NSE=r2, n=n)

def paired_tests(err_a, err_b):
    """Compare two error vectors (same length). Positive mean_diff => A worse than B (larger squared error)."""
    a, b = np.asarray(err_a, float) ** 2, np.asarray(err_b, float) ** 2; d = a - b
    t, pt = stats.ttest_rel(a, b)
    try: w, pw = stats.wilcoxon(a, b)
    except ValueError: w, pw = np.nan, np.nan
    sd = d.std(ddof=1); dz = d.mean() / sd if sd > 0 else np.nan
    return dict(mean_sq_err_diff=d.mean(), t=t, p_t=pt, W=w, p_wilcoxon=pw, cohens_dz=dz)

def corrected_resampled_t(diff, n_train, n_test):
    """Nadeau-Bengio corrected t for k-fold CV score differences (accounts for overlapping training sets)."""
    d = np.asarray(diff, float); k = len(d)
    if k < 2 or d.std(ddof=1) == 0: return np.nan, np.nan
    var = d.var(ddof=1) * (1 / k + n_test / n_train); t = d.mean() / np.sqrt(var)
    return t, 2 * stats.t.sf(abs(t), k - 1)

def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj

def boot_ci(y, p, fn=lambda y, p: np.sqrt(np.mean((y - p) ** 2)), B=500, seed=0, block=20):
    """Moving-block bootstrap CI for autocorrelated residuals (block in samples)."""
    rng = np.random.default_rng(seed); y, p = np.asarray(y), np.asarray(p); n = len(y); vals = []
    nb = max(n // block, 1)
    for _ in range(B):
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in rng.integers(0, max(n - block, 1), nb)])
        vals.append(fn(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])

def gof_residuals(res):
    """Goodness-of-fit diagnostics of residuals: normality, autocorrelation, heteroscedasticity."""
    r = np.asarray(res, float); r = r[np.isfinite(r)]; out = {}
    sh = stats.shapiro(r[:5000]); out["Shapiro_W"], out["Shapiro_p"] = sh.statistic, sh.pvalue
    z = (r - r.mean()) / r.std(ddof=1); ks = stats.kstest(z, "norm"); out["KS_D"], out["KS_p"] = ks.statistic, ks.pvalue
    ad = stats.anderson(z, "norm"); out["AD_stat"] = ad.statistic
    out["Skew"], out["ExcessKurt"] = stats.skew(r), stats.kurtosis(r)
    dw = np.sum(np.diff(r) ** 2) / np.sum(r ** 2); out["DurbinWatson"] = dw
    out["Lag1_autocorr"] = np.corrcoef(r[:-1], r[1:])[0, 1]
    bins = np.quantile(z, np.linspace(0, 1, 11)); obs, _ = np.histogram(z, bins)
    exp = len(z) * np.diff(stats.norm.cdf(bins)); exp *= obs.sum() / exp.sum()
    chi = np.sum((obs - exp) ** 2 / exp); out["Chi2"], out["Chi2_p"] = chi, stats.chi2.sf(chi, 7)
    return out

def ljung_box(res, lags=20):
    r = np.asarray(res, float); r = r - r.mean(); n = len(r)
    ac = np.array([np.sum(r[k:] * r[:-k]) / np.sum(r * r) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(ac ** 2 / (n - np.arange(1, lags + 1)))
    return q, stats.chi2.sf(q, lags)

def regression_ftest(y, X, p=None):
    """Overall F-test and per-coefficient t-tests of an OLS fit (statsmodels)."""
    import statsmodels.api as sm
    m = sm.OLS(np.asarray(y), sm.add_constant(np.asarray(X))).fit()
    return m

def coverage_test(inside, alpha):
    """Binomial test: is empirical coverage consistent with nominal 1-alpha?"""
    inside = np.asarray(inside, bool); res = stats.binomtest(int(inside.sum()), len(inside), 1 - alpha)
    return inside.mean(), res.pvalue
