"""Price-impact models fitted to minute-level signed order flow.

Notation (per coin, per UTC day, minutes t = 0..1439):
    y_t  = r_t / sigma_d          minute log return divided by the ex-ante daily volatility
    x_t  = eps_t / ADV_d          signed taker flow (buy minus sell, quote currency) over trailing ADV
    w_t                           ex-ante relative volume intensity of that minute (mean 1)
    z_t  = f_delta(x_t / w_t**gamma),   f_delta(u) = sign(u) |u|**delta

Every model is a (possibly nonlinear) propagator:
    y_t = sum_{tau=0}^{L} g(tau) z_{t-tau} + noise,    g(tau) = K(tau) - K(tau-1),  K(-1) = 0
so K(tau) is the price response tau minutes after one unit of (transformed) flow.

Models (amplitudes enter linearly, shape parameters theta are profiled out):
    PERM    K = lam                               (Kyle / permanent-only Almgren-Chriss)
    AC      K(0) = lam + eta, K(tau>=1) = lam     (Almgren-Chriss: permanent + temporary)
    EXP     K = lam + A exp(-tau/tau0)            (Obizhaeva-Wang resilience)
    POW     K = lam + A (1 + tau/tau0)**-beta     (Bouchaud / Gatheral power-law propagator)
    NLPOW   POW with delta free                   (nonlinear transient impact)
    NLPOWLT NLPOW with gamma free                 (impact measured in liquidity time)
    NP      g(0..L) free                          (non-parametric linear propagator, OLS)
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.optimize import minimize
from scipy.signal import fftconvolve

L_DEFAULT = 240
MODELS = ["PERM", "AC", "EXP", "POW", "NLPOW", "NLPOWLT", "NP"]


def f_delta(u, delta):
    if delta == 1.0:
        return u
    return np.sign(u) * np.abs(u) ** delta


def increments(K):
    g = np.empty_like(K)
    g[0] = K[0]
    g[1:] = np.diff(K)
    return g


def shape_kernels(model, theta, L):
    """Return the list of unit-amplitude K-shapes (each length L+1) for a model and shape theta."""
    tau = np.arange(L + 1, dtype=float)
    one = np.ones(L + 1)
    if model == "PERM":
        return [one]
    if model == "AC":
        tmp = np.zeros(L + 1)
        tmp[0] = 1.0
        return [one, tmp]
    if model == "EXP":
        return [one, np.exp(-tau / theta["tau0"])]
    if model in ("POW", "NLPOW", "NLPOWLT"):
        return [one, (1.0 + tau / theta["tau0"]) ** (-theta["beta"])]
    raise ValueError(model)


def free_params(model):
    return {"PERM": [], "AC": [], "EXP": ["tau0"], "POW": ["tau0", "beta"],
            "NLPOW": ["tau0", "beta", "delta"], "NLPOWLT": ["tau0", "beta", "delta", "gamma"],
            "NP": []}[model]


DEFAULT_THETA = {"tau0": 5.0, "beta": 0.4, "delta": 1.0, "gamma": 0.0}
BOUNDS = {"tau0": (0.05, 500.0), "beta": (0.01, 3.0), "delta": (0.1, 1.5), "gamma": (-1.0, 2.0)}


@dataclass
class Panel:
    """Minute panel for one coin over a set of days (rows = days)."""
    y: np.ndarray          # (D, 1440) normalised returns, NaN where missing
    x: np.ndarray          # (D, 1440) normalised signed flow, 0 where missing
    w: np.ndarray          # (D, 1440) relative volume intensity (ex ante)
    valid: np.ndarray      # (D, 1440) bool: usable target minute

    def subset(self, idx):
        return Panel(self.y[idx], self.x[idx], self.w[idx], self.valid[idx])


@dataclass
class Fit:
    model: str
    theta: dict
    amps: np.ndarray
    L: int
    rss: float = np.nan
    n: int = 0
    g_np: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def delta(self):
        return self.theta.get("delta", 1.0)

    @property
    def gamma(self):
        return self.theta.get("gamma", 0.0)

    def K(self, n=None):
        """Response kernel K(0..n-1); beyond the fitted lag window the parametric form is extended
        analytically and the non-parametric one is held flat."""
        n = self.L + 1 if n is None else n
        if self.model == "NP":
            K = np.cumsum(self.g_np)
            if n > len(K):
                K = np.concatenate([K, np.full(n - len(K), K[-1])])
            return K[:n]
        shapes = shape_kernels(self.model, self.theta, max(n - 1, self.L))
        K = sum(a * s for a, s in zip(self.amps, shapes))
        return K[:n]


def transform(panel, delta, gamma):
    u = panel.x if gamma == 0 else panel.x / panel.w ** gamma
    return f_delta(u, delta)


def conv_days(z, g):
    """Causal convolution along minutes, separately for each day: out_t = sum_tau g_tau z_{t-tau}."""
    return fftconvolve(z, g[None, :], mode="full", axes=1)[:, : z.shape[1]]


def _design(panel, model, theta, L):
    z = transform(panel, theta.get("delta", 1.0), theta.get("gamma", 0.0))
    shapes = shape_kernels(model, theta, L)
    cols = [conv_days(z, increments(s)) for s in shapes]
    return cols


def target_mask(panel, L):
    m = panel.valid.copy()
    m[:, :L] = False
    return m


def _ols(cols, y, mask):
    X = np.stack([c[mask] for c in cols], axis=1)
    yy = y[mask]
    XtX = X.T @ X
    beta = np.linalg.solve(XtX + 1e-12 * np.eye(len(cols)) * np.trace(XtX), X.T @ yy)
    resid = yy - X @ beta
    return beta, float(resid @ resid), len(yy)


def fit_np(panel, L=L_DEFAULT):
    """OLS of y_t on z_{t-tau}, tau = 0..L (linear propagator, liquidity in calendar time)."""
    z = panel.x
    mask = target_mask(panel, L)
    D, T = z.shape
    # Build lag sums of X'X and X'y without materialising the full design (D*T x L+1).
    rows_d, rows_t = np.nonzero(mask)
    XtX = np.zeros((L + 1, L + 1))
    Xty = np.zeros(L + 1)
    for d in np.unique(rows_d):
        ts = rows_t[rows_d == d]
        # lag matrix for day d: column k = z[d, t-k]
        idx = ts[:, None] - np.arange(L + 1)[None, :]
        Xd = z[d][idx]
        XtX += Xd.T @ Xd
        Xty += Xd.T @ panel.y[d, ts]
    g = np.linalg.solve(XtX + 1e-10 * np.trace(XtX) / (L + 1) * np.eye(L + 1), Xty)
    yhat = conv_days(z, g)
    resid = panel.y[mask] - yhat[mask]
    return Fit("NP", {"delta": 1.0, "gamma": 0.0}, np.array([]), L, float(resid @ resid), int(mask.sum()), g_np=g)


def fit(panel, model, L=L_DEFAULT, start=None):
    if model == "NP":
        return fit_np(panel, L)
    mask = target_mask(panel, L)
    names = free_params(model)
    theta0 = dict(DEFAULT_THETA)
    if start:
        theta0.update(start)

    def unpack(p):
        th = dict(DEFAULT_THETA)
        for k, v in zip(names, p):
            lo, hi = BOUNDS[k]
            th[k] = float(np.clip(v if k != "tau0" else np.exp(v), lo, hi))
        return th

    def obj(p):
        th = unpack(p)
        cols = _design(panel, model, th, L)
        _, rss, _ = _ols(cols, panel.y, mask)
        return rss

    if names:
        p0s = []
        base = [np.log(theta0["tau0"]) if k == "tau0" else theta0[k] for k in names]
        p0s.append(base)
        if "tau0" in names:   # second start with slow decay
            alt = list(base)
            alt[names.index("tau0")] = np.log(60.0)
            p0s.append(alt)
        best = None
        for p0 in p0s:
            res = minimize(obj, np.array(p0, float), method="Nelder-Mead",
                           options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 600})
            if best is None or res.fun < best.fun:
                best = res
        theta = unpack(best.x)
    else:
        theta = dict(DEFAULT_THETA)
    cols = _design(panel, model, theta, L)
    amps, rss, n = _ols(cols, panel.y, mask)
    return Fit(model, theta, amps, L, rss, n)


def predict(fitobj, panel):
    """In-model prediction yhat_t for every minute (uses only flow at or before t)."""
    z = transform(panel, fitobj.delta, fitobj.gamma)
    g = increments(fitobj.K(fitobj.L + 1))
    return conv_days(z, g)


def oos_scores(fitobj, panel, blocks=(1, 15, 60)):
    """Out-of-sample R^2 of y aggregated over non-overlapping blocks of b minutes (t >= L)."""
    yhat = predict(fitobj, panel)
    L = fitobj.L
    out = {}
    for b in blocks:
        n_blk = (panel.y.shape[1] - L) // b
        ys, yh, ok = [], [], []
        for k in range(n_blk):
            sl = slice(L + k * b, L + (k + 1) * b)
            v = panel.valid[:, sl].all(axis=1)
            ys.append(np.where(v, panel.y[:, sl].sum(axis=1), np.nan))
            yh.append(np.where(v, yhat[:, sl].sum(axis=1), np.nan))
        ys = np.stack(ys, 1)
        yh = np.stack(yh, 1)
        m = np.isfinite(ys)
        e = (ys - yh)[m]
        out[b] = {"sse": float(e @ e), "sst": float(ys[m] @ ys[m]), "n": int(m.sum()),
                  "sse_by_day": np.nansum(np.where(m, (ys - yh) ** 2, np.nan), axis=1),
                  "sst_by_day": np.nansum(np.where(m, ys ** 2, np.nan), axis=1)}
        out[b]["r2"] = 1 - out[b]["sse"] / out[b]["sst"]
    return out
