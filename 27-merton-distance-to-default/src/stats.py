"""Small, dependency-free statistics used by the evaluation: AUC, logistic regression, scores,
firm-clustered bootstrap and Holm adjustment."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def auc(y, s):
    """Area under the ROC curve via the Mann-Whitney statistic (ties count one half).
    Higher s must mean higher risk."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_logit(X, y, ridge=1e-4, max_iter=50, tol=1e-9, w=None):
    """Logistic regression by Newton-Raphson (IRLS) with a tiny ridge on the slopes for stability.
    X excludes the intercept; returns beta with the intercept first."""
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    beta = np.zeros(X.shape[1])
    pbar = np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6)
    beta[0] = np.log(pbar / (1 - pbar))
    R = np.eye(X.shape[1]) * ridge; R[0, 0] = 0
    def objective(b):
        eta = X @ b
        return float((w * (y * eta - np.logaddexp(0.0, eta))).sum() - 0.5 * b @ R @ b)

    obj = objective(beta)
    for _ in range(max_iter):
        p = expit(X @ beta)
        g = X.T @ (w * (y - p)) - R @ beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + R
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        # step halving: Newton can overshoot when the events are nearly separable
        t = 1.0
        while t > 1e-6:
            new = objective(beta + t * step)
            if new >= obj - 1e-12:
                break
            t *= 0.5
        beta = beta + t * step
        obj = new
        if np.max(np.abs(t * step)) < tol:
            break
    return beta


def predict_logit(beta, X):
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    return expit(X @ beta)


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y, float)) ** 2))


def log_score(y, p):
    """Mean negative log likelihood (lower is better)."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cluster_bootstrap(groups, stat_fn, n_boot=1000, seed=0):
    """Resample whole clusters (firms) with replacement. stat_fn(idx) -> float or array, where idx
    are row indices of the resampled data. Returns an (n_boot, ...) array."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    rows_of = [order[starts[k]:starts[k + 1]] for k in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[k] for k in pick])
        out.append(stat_fn(idx))
    return np.asarray(out)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def boot_p_two_sided(draws, null=0.0):
    """Two-sided bootstrap p-value for H0: statistic = null, from the centred percentile rule."""
    d = np.asarray(draws, float); d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    frac = min((d <= null).mean(), (d >= null).mean())
    return float(min(1.0, 2 * frac + 1 / len(d)))
