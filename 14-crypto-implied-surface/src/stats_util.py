"""Inference helpers: HAC OLS, Diebold-Mariano, Holm, moving-block bootstrap."""
from __future__ import annotations

import numpy as np
from scipy import stats


def ols_hac(y, X, lags):
    """OLS with Newey-West (Bartlett) standard errors. X must include a constant if wanted."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    return b, se, e


def dm_test(loss_a, loss_b, lags):
    """Diebold-Mariano on d = loss_a - loss_b. Negative mean favours a. Two-sided p, HAC variance."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    b, se, _ = ols_hac(d, np.ones((len(d), 1)), lags)
    t = b[0] / se[0]
    return b[0], t, 2 * stats.norm.sf(abs(t)), len(d)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def block_boot_idx(n, block, B, rng):
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
