"""Linear, polynomial, non-polynomial and S-curve fits with information criteria."""
import numpy as np
from scipy.optimize import curve_fit
FORMS = {
 "linear": (lambda x, a, b: a * x + b, lambda x, y: [1, 0]),
 "poly2": (lambda x, a, b, c: a * x ** 2 + b * x + c, lambda x, y: [0, 1, 0]),
 "poly3": (lambda x, a, b, c, d: a * x ** 3 + b * x ** 2 + c * x + d, lambda x, y: [0, 0, 1, 0]),
 "power": (lambda x, a, b, c: a * np.power(np.clip(x, 1e-9, None), b) + c, lambda x, y: [1, 1, 0]),
 "exponential": (lambda x, a, b, c: a * np.exp(b * x) + c, lambda x, y: [1, 0.01, 0]),
 "logarithmic": (lambda x, a, b: a * np.log(np.clip(x, 1e-9, None)) + b, lambda x, y: [1, 0]),
 "S-curve (logistic)": (lambda x, L, k, x0, b: L / (1 + np.exp(-k * (x - x0))) + b, lambda x, y: [np.ptp(y), 4 / max(np.ptp(x), 1e-9), np.median(x), y.min()]),
}
def fit_all(x, y, names=None):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; n = len(x); out = []
    sx = (x - x.mean()) / (x.std() + 1e-12) if False else x
    for nm, (f, p0) in FORMS.items():
        if names and nm not in names: continue
        try:
            p, _ = curve_fit(f, x, y, p0=p0(x, y), maxfev=20000); r = y - f(x, *p); rss = np.sum(r ** 2); k = len(p)
            out.append(dict(form=nm, k=k, R2=1 - rss / np.sum((y - y.mean()) ** 2), RMSE=np.sqrt(rss / n),
                            AIC=n * np.log(rss / n) + 2 * k, BIC=n * np.log(rss / n) + k * np.log(n), params=p))
        except Exception: pass
    import pandas as pd; df = pd.DataFrame(out).sort_values("AIC").reset_index(drop=True); return df
