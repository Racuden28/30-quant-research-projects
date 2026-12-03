"""The three training worlds. Each is built ONLY from S&P 500 data before the fold's test decade.

gbm   textbook world: each path has a constant volatility, drawn from the past EWMA distribution, and
      the option is sold at exactly that volatility. Black-Scholes delta is optimal here at zero cost.
gjr   GJR-GARCH(1,1) with Student-t shocks fitted by maximum likelihood to past returns (the model
      that forecasts best in project 01 and reproduces the hedging floor in project 16). Paths start
      from the fitted conditional variance and EWMA of a randomly drawn past day.
hist  the past itself: every overlapping 21-day window of real returns before the fold, with the
      sample mean return removed (so the policy cannot learn to harvest the equity premium).

All worlds produce (S, E): price paths normalised to 100 and the EWMA volatility the hedger sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

from common import EWMA_LAMBDA, T_DAYS, real_windows

LAM = EWMA_LAMBDA


def _ewma_path(e0: np.ndarray, r: np.ndarray) -> np.ndarray:
    """EWMA vol path (n, T+1) from its starting value and the simulated daily returns (n, T)."""
    v = e0 ** 2 / 252.0
    out = [e0]
    for j in range(r.shape[1]):
        v = LAM * v + (1 - LAM) * r[:, j] ** 2
        out.append(np.sqrt(252.0 * v))
    return np.stack(out, 1)


def _paths(r: np.ndarray) -> np.ndarray:
    return 100.0 * np.exp(np.concatenate([np.zeros((len(r), 1)), np.cumsum(r, 1)], 1))


def gbm_world(dtr: pd.DataFrame, n: int, rng) -> dict:
    ew = dtr.ewma.dropna().to_numpy()
    sig = ew[rng.integers(0, len(ew), n)]
    z = rng.standard_normal((n, T_DAYS))
    r = -0.5 * sig[:, None] ** 2 / 252 + sig[:, None] / np.sqrt(252) * z
    E = _ewma_path(sig, r)
    E[:, 0] = sig
    return dict(S=_paths(r), E=E)


def fit_gjr(dtr: pd.DataFrame) -> dict:
    """GJR-GARCH(1,1)-t on 100 x demeaned log returns. Returns parameters and the per-day state."""
    r = dtr.r.dropna()
    mu = r.mean()
    x = 100.0 * (r - mu)
    res = arch_model(x, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
    p = res.params
    h = res.conditional_volatility.to_numpy() ** 2
    eps = x.to_numpy()
    # variance for the NEXT day, known at today's close
    h_next = p["omega"] + (p["alpha[1]"] + p["gamma[1]"] * (eps < 0)) * eps ** 2 + p["beta[1]"] * h
    state = pd.DataFrame({"h_next": h_next, "ewma": dtr.ewma.reindex(r.index).to_numpy()}, index=r.index)
    return dict(omega=p["omega"], alpha=p["alpha[1]"], gamma=p["gamma[1]"], beta=p["beta[1]"], nu=p["nu"],
                mu=mu, loglik=res.loglikelihood, state=state.dropna())


def gjr_world(fit: dict, n: int, rng) -> dict:
    st = fit["state"]
    j = rng.integers(0, len(st), n)
    h = st.h_next.to_numpy()[j].copy()
    e0 = st.ewma.to_numpy()[j]
    nu = fit["nu"]
    scale = np.sqrt((nu - 2) / nu)
    r = np.empty((n, T_DAYS))
    for t in range(T_DAYS):
        z = rng.standard_t(nu, n) * scale
        eps = np.sqrt(h) * z
        r[:, t] = eps / 100.0
        h = fit["omega"] + (fit["alpha"] + fit["gamma"] * (eps < 0)) * eps ** 2 + fit["beta"] * h
    return dict(S=_paths(r), E=_ewma_path(e0, r))


def hist_world(dtr: pd.DataFrame, demean: bool = True) -> dict:
    """All 21-day windows entirely inside the training data, in date order, mean return removed."""
    d = dtr.copy()
    mu = d.r.mean() if demean else 0.0
    d["close"] = np.exp((d.r - mu).cumsum())
    w = real_windows(d)
    return w


def split_hist(w: dict, val_share: float = 0.15) -> tuple[dict, dict]:
    """Time-ordered split: the last 15% of windows validate, with a 21-window gap (no shared days)."""
    n = len(w["S"])
    cut = int(n * (1 - val_share))
    tr = {k: v[: cut - T_DAYS] for k, v in w.items()}
    va = {k: v[cut:] for k, v in w.items()}
    return tr, va
