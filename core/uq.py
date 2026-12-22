"""Probabilistic and optimisation add-ons: MAPIE conformal, Optuna tuning, exact GP (gpytorch / GPy), Bayesian linear regression (PyMC, Pyro),
cvxpy stacking weights. Every function imports its backend lazily and raises ImportError with a clear message if the package is absent."""
import numpy as np
def mapie_intervals(model, Xtr, ytr, Xcal, ycal, Xte, alpha=0.1, score="absolute"):
    """Split-conformal intervals with MAPIE (>=1.0): `model` is fitted on (Xtr,ytr), conformalised on (Xcal,ycal)."""
    try: from mapie.regression import SplitConformalRegressor
    except ImportError:  # MAPIE 0.x (old API): prefit split conformal via MapieRegressor(cv="prefit")
        from mapie.regression import MapieRegressor
        model.fit(Xtr, ytr); mr = MapieRegressor(model, cv="prefit", method="base"); mr.fit(Xcal, ycal); pt, ci = mr.predict(Xte, alpha=alpha); return pt, ci[:, 0, 0], ci[:, 1, 0]
    model.fit(Xtr, ytr); r = SplitConformalRegressor(model, confidence_level=1 - alpha, conformity_score=score, prefit=True); r.conformalize(Xcal, ycal)
    pt, ci = r.predict_interval(Xte); return pt, ci[:, 0, 0], ci[:, 1, 0]
def optuna_tune(X, y, folds, n_trials=25, seed=0, kind="ExtraTrees"):
    """Optuna TPE search minimising blocked-CV RMSE of a tree ensemble. `folds` = list of (train_idx, test_idx)."""
    import optuna; from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def mk(t):
        if kind == "ExtraTrees": return ExtraTreesRegressor(n_estimators=t.suggest_int("n", 100, 400, step=50), max_depth=t.suggest_int("d", 4, 24), min_samples_leaf=t.suggest_int("leaf", 1, 12), max_features=t.suggest_float("mf", .4, 1.0), n_jobs=-1, random_state=seed)
        return GradientBoostingRegressor(n_estimators=t.suggest_int("n", 100, 500, step=50), learning_rate=t.suggest_float("lr", .02, .3, log=True), max_depth=t.suggest_int("d", 2, 6), subsample=t.suggest_float("ss", .5, 1.0), random_state=seed)
    def obj(t):
        m = mk(t); e = []
        for tr, te in folds: m.fit(X[tr], y[tr]); e.append(np.mean((m.predict(X[te]) - y[te]) ** 2))
        return float(np.sqrt(np.mean(e)))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)); st.optimize(obj, n_trials=n_trials)
    return st.best_params, st.best_value, st.trials_dataframe()
def gp_gpytorch(Xtr, ytr, Xte, iters=120, seed=0):
    """Exact GP, ARD-RBF + noise, on standardised data. Returns mean and predictive sd (original units)."""
    import torch, gpytorch; torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = ytr.mean(), ytr.std()
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); b = torch.tensor((ytr - ym) / ys, dtype=torch.float32); C = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    class M(gpytorch.models.ExactGP):
        def __init__(s, x, y, l): super().__init__(x, y, l); s.m = gpytorch.means.ConstantMean(); s.k = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=x.shape[1]))
        def forward(s, x): return gpytorch.distributions.MultivariateNormal(s.m(x), s.k(x))
    lik = gpytorch.likelihoods.GaussianLikelihood(); m = M(A, b, lik); m.train(); lik.train()
    opt = torch.optim.Adam(m.parameters(), lr=0.1); mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, m)
    for _ in range(iters): opt.zero_grad(); l = -mll(m(A), b); l.backward(); opt.step()
    m.eval(); lik.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(): p = lik(m(C))
    return p.mean.numpy() * ys + ym, p.stddev.numpy() * ys
def gp_GPy(Xtr, ytr, Xte, restarts=1):
    import GPy
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = ytr.mean(), ytr.std()
    k = GPy.kern.RBF(Xtr.shape[1], ARD=True); m = GPy.models.GPRegression((Xtr - mu) / sd, ((ytr - ym) / ys)[:, None], k); m.optimize_restarts(restarts, verbose=False)
    p, v = m.predict((Xte - mu) / sd); return p[:, 0] * ys + ym, np.sqrt(v[:, 0]) * ys
def bayes_linear_pymc(Xtr, ytr, Xte, draws=400, tune=400, chains=2, seed=0):
    """Bayesian linear regression with weakly-informative priors, NUTS. Returns posterior-mean prediction, predictive sd, summary dict (R-hat, ESS)."""
    import pymc as pm, arviz as az
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = ytr.mean(), ytr.std(); A = (Xtr - mu) / sd; C = (Xte - mu) / sd; b = (ytr - ym) / ys
    with pm.Model():
        w = pm.Normal("w", 0, 1, shape=A.shape[1]); a = pm.Normal("a", 0, 1); s = pm.HalfNormal("s", 1)
        pm.Normal("y", a + pm.math.dot(A, w), s, observed=b)
        idata = pm.sample(draws, tune=tune, chains=chains, cores=1, random_seed=seed, progressbar=False, compute_convergence_checks=False)
    post = idata.posterior; W = post["w"].values.reshape(-1, A.shape[1]); a_ = post["a"].values.ravel(); s_ = post["s"].values.ravel()
    mean = (a_[:, None] + W @ C.T); pred = mean.mean(0) * ys + ym; ps = np.sqrt(mean.var(0) + (s_ ** 2).mean()) * ys
    sm = az.summary(idata, var_names=["w", "a", "s"]); return pred, ps, {"rhat_max": float(sm["r_hat"].max()), "ess_min": float(sm["ess_bulk"].min()), "w_mean": W.mean(0).tolist()}
def bayes_linear_pyro(Xtr, ytr, Xte, steps=1500, seed=0):
    import torch, pyro, pyro.distributions as D; from pyro.infer import SVI, Trace_ELBO; from pyro.infer.autoguide import AutoNormal; import pyro.optim as po
    pyro.clear_param_store(); pyro.set_rng_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; ym, ys = ytr.mean(), ytr.std()
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); b = torch.tensor((ytr - ym) / ys, dtype=torch.float32); C = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    def model(x, y=None):
        w = pyro.sample("w", D.Normal(torch.zeros(x.shape[1]), 1.).to_event(1)); a = pyro.sample("a", D.Normal(0., 1.)); s = pyro.sample("s", D.HalfNormal(1.))
        with pyro.plate("n", x.shape[0]): pyro.sample("y", D.Normal(a + x @ w, s), obs=y)
    g = AutoNormal(model); svi = SVI(model, g, po.Adam({"lr": 0.03}), Trace_ELBO())
    for _ in range(steps): svi.step(A, b)
    S = g.sample_posterior if hasattr(g, "sample_posterior") else None
    from pyro.infer import Predictive
    pr = Predictive(model, guide=g, num_samples=300, return_sites=("w", "a", "s")); sm = pr(A, b); w = sm["w"].reshape(300, -1); a = sm["a"].reshape(300, 1); s = sm["s"].reshape(300, 1)
    mean = (a + w @ C.T).detach().numpy(); return mean.mean(0) * ys + ym, np.sqrt(mean.var(0) + float((s ** 2).mean())) * ys
def cvx_stack(P, y):
    """Non-negative, sum-to-one stacking weights by convex least squares (cvxpy). P: n x m matrix of out-of-fold predictions."""
    import cvxpy as cp
    w = cp.Variable(P.shape[1], nonneg=True); cp.Problem(cp.Minimize(cp.sum_squares(P @ w - y)), [cp.sum(w) == 1]).solve(); return np.asarray(w.value).ravel()
