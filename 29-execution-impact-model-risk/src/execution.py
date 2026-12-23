"""Execution cost of a deterministic buy schedule under a fitted propagator, and optimal schedules.

A schedule v_0..v_{N-1} >= 0 (one entry per minute, units: fraction of ADV) buys X = sum(v).
Under a model with kernel K, exponent delta and liquidity-time exponent gamma, the average fill in
minute t is moved by
    I_t = sum_{s<t} K(t-s) z_s + c0 K(0) z_t,   z_s = f_delta(v_s / w_s**gamma),   c0 = 1/(1+delta)
(c0 is the average of f over a uniform fill inside the minute: 1/2 in the linear case).
Cost in units of daily sigma:  C(v) = sum_t v_t I_t ;  cost per unit traded = C/X.
For a linear model this is the quadratic form C = v' Kmat v / 2 with Kmat_ts = K(|t-s|).
Spread, fees and the market's own drift do not depend on the schedule shape and are added separately.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from impact import f_delta


def _z_and_dz(v, w, delta, gamma):
    s = w ** (-gamma) if gamma != 0 else np.ones_like(v)
    u = v * s
    if delta == 1.0:
        return u, s
    au = np.maximum(np.abs(u), 1e-300)
    z = np.sign(u) * au ** delta
    dz = delta * au ** (delta - 1.0) * s
    dz = np.where(np.abs(u) < 1e-300, 0.0, dz)
    return z, dz


def cost(v, K, delta=1.0, gamma=0.0, w=None, grad=False):
    v = np.asarray(v, float)
    N = len(v)
    w = np.ones(N) if w is None else w
    K = K[:N]
    z, dz = _z_and_dz(v, w, delta, gamma)
    c0 = 1.0 / (1.0 + delta)
    # past impact: P_t = sum_{s<t} K(t-s) z_s
    full = np.convolve(z, K)[:N]           # includes s = t term K(0) z_t
    past = full - K[0] * z
    I = past + c0 * K[0] * z
    C = float(v @ I)
    if not grad:
        return C
    # dC/dv_t = I_t + dz_t * [ sum_{u>t} v_u K(u-t) + c0 K(0) v_t ]
    fut = np.correlate(v, K, mode="full")[N - 1:]   # sum_u v_u K(u-t) for u >= t
    fut = fut - K[0] * v
    g = I + dz * (fut + c0 * K[0] * v)
    return C, g


def twap(X, N):
    return np.full(N, X / N)


def vwap(X, w):
    return X * w / w.sum()


def block(X, N):
    v = np.zeros(N)
    v[0] = X
    return v


def quad_matrix(K, N, gamma=0.0, w=None):
    """Symmetric M with C(v) = v' M v for a linear (delta = 1) model."""
    w = np.ones(N) if w is None else w
    s = w ** (-gamma) if gamma != 0 else np.ones(N)
    t = np.arange(N)
    A = np.where(t[:, None] > t[None, :], K[np.abs(t[:, None] - t[None, :])], 0.0) * s[None, :]
    A[t, t] = 0.5 * K[0] * s
    return 0.5 * (A + A.T)


def qp_simplex(M, X, max_iter=200):
    """min v'Mv s.t. sum v = X, v >= 0 by a primal active-set method (M positive definite).
    Returns None if M is not positive definite on the free set or the method stalls."""
    N = len(M)
    free = np.ones(N, bool)
    for _ in range(max_iter):
        Mf = M[np.ix_(free, free)]
        try:
            u = np.linalg.solve(Mf, np.ones(free.sum()))
        except np.linalg.LinAlgError:
            return None
        if u.sum() <= 0:
            return None
        vf = X * u / u.sum()
        if (vf < -1e-14 * X).any():
            # drop the most negative entries and re-solve
            idx = np.nonzero(free)[0]
            free[idx[vf < 0]] = False
            continue
        v = np.zeros(N)
        v[free] = np.maximum(vf, 0)
        mu = (M @ v)[free].mean()
        grad = M @ v
        viol = (~free) & (grad < mu * (1 - 1e-9))
        if not viol.any():
            return v
        free[np.argmin(np.where(viol, grad, np.inf))] = True
    return None


MAX_VARS = 60   # SLSQP is O(n^3) per iteration: longer schedules trade at a constant rate within blocks


def _blocks(N):
    bs = int(np.ceil(N / MAX_VARS))
    nb = int(np.ceil(N / bs))
    B = np.zeros((N, nb))
    B[np.arange(N), np.arange(N) // bs] = 1.0
    return B / B.sum(axis=0)          # column k spreads one unit evenly over block k


def optimal(X, N, K, delta=1.0, gamma=0.0, w=None, starts=None, risk=0.0, sig_min=0.0):
    """Minimise C(v) (+ risk * sig_min^2 * sum of squared remaining inventory) over v >= 0, sum v = X.
    Linear models (delta = 1, no risk term): exact QP at one-minute resolution. Otherwise SLSQP, with
    the schedule held constant within blocks when N > MAX_VARS (4-minute blocks for N = 240)."""
    w = np.ones(N) if w is None else w
    if delta == 1.0 and risk == 0 and starts is None:
        M = quad_matrix(K[:N], N, gamma, w)
        ev = np.linalg.eigvalsh(M)
        if ev.min() > 1e-12 * ev.max():
            v = qp_simplex(M, X)
            if v is not None:
                return v
    Bm = _blocks(N)
    nb = Bm.shape[1]
    scale = X / nb

    def obj(p):
        v = Bm @ (p * scale)
        C, g = cost(v, K, delta, gamma, w, grad=True)
        if risk > 0:
            rem = X - np.cumsum(v) + v          # inventory still held when minute t's price move happens
            C += risk * sig_min ** 2 * float(rem @ rem)
            # d/dv_t of sum_u rem_u^2 = -2 * sum_{u>t} rem_u
            g = g - 2 * risk * sig_min ** 2 * (np.cumsum(rem[::-1])[::-1] - rem)
        return C / (X * X), (Bm.T @ g) * scale / (X * X)

    cons = [{"type": "eq", "fun": lambda p: p.sum() - nb, "jac": lambda p: np.ones_like(p)}]
    bnds = [(0.0, None)] * nb
    if starts is None:
        u = np.linspace(-1, 1, nb)
        starts = [np.ones(nb), 0.5 + 1.5 * u ** 2]
        if delta < 1:   # concave impact makes C(v) non-convex: also start from front-loaded and block schedules
            starts += [0.7 ** np.arange(nb), np.r_[1.0, np.full(nb - 1, 1e-6)]]
    best = None
    for s0 in starts:
        s0 = np.asarray(s0, float)
        if len(s0) != nb:
            s0 = Bm.T @ s0
        s0 = s0 * nb / s0.sum()
        res = minimize(obj, s0, jac=True, method="SLSQP", bounds=bnds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    v = Bm @ (np.maximum(best.x, 0) * scale)
    return v * X / v.sum()


def robust(X, N, models, w=None, ref_costs=None):
    """Minimax relative regret: min_v max_j C_j(v) / C_j(v_j*), models = list of (K, delta, gamma, w_j)."""
    if ref_costs is None:
        ref_costs = [cost(optimal(X, N, K, d, g, wj), K, d, g, wj) for K, d, g, wj in models]
    Bm = _blocks(N)
    nb = Bm.shape[1]
    scale = X / nb

    def obj(p):
        return p[-1], np.r_[np.zeros(nb), 1.0]

    cons = [{"type": "eq", "fun": lambda p: p[:nb].sum() - nb,
             "jac": lambda p: np.r_[np.ones(nb), 0.0]}]
    for (K, d, g, wj), c in zip(models, ref_costs):
        def fn(p, K=K, d=d, g=g, wj=wj, c=c):
            return p[-1] - cost(Bm @ (p[:nb] * scale), K, d, g, wj) / c

        def jac(p, K=K, d=d, g=g, wj=wj, c=c):
            _, gr = cost(Bm @ (p[:nb] * scale), K, d, g, wj, grad=True)
            return np.r_[-(Bm.T @ gr) * scale / c, 1.0]
        cons.append({"type": "ineq", "fun": fn, "jac": jac})
    p0 = np.r_[np.ones(nb), 2.0]
    res = minimize(obj, p0, jac=True, method="SLSQP", bounds=[(0, None)] * nb + [(1.0, None)],
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    v = Bm @ (np.maximum(res.x[:nb], 0) * scale)
    return v * X / v.sum()


def timing_paths(logp, starts, N):
    """Matrix of log-price moves (bps) relative to the arrival price for each window start.
    logp: (D, 1440) log close; fill in minute t of the window happens at the close of minute
    start+t-1 (the arrival price is the close of minute start-1)."""
    rows = []
    for d, s in starts:
        p0 = logp[d, s - 1]
        rows.append((logp[d, s - 1: s - 1 + N] - p0) * 1e4)
    return np.array(rows)
