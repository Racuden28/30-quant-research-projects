"""Shared pieces of project 30: data, constants, Black-Scholes in torch, and the walk-forward folds.

Conventions follow project 16 (`16-delta-hedging-floor/src/hedgesim.py`) so the two papers are
directly comparable:

* The book is SHORT one European call, struck at the money, 21 trading days to expiry, and LONG `pos`
  units of the underlying. r = q = 0, so the hedge instrument is the forward.
* The option is sold at the EWMA volatility (lambda = 0.94) known at the close of the sale day.
* P&L is divided by the option's vega at inception and multiplied by 100: it is in VOLATILITY POINTS.
* Proportional costs: kappa bps of notional per unit traded, including set-up and unwind trades.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

T_DAYS = 21
DT = 1.0 / 252.0
TAU0 = T_DAYS * DT
EWMA_LAMBDA = 0.94
ETFS = ["SPY", "EEM", "HYG", "USO", "TLT", "GLD", "URA"]
# Cost levels (bps): the policy is trained on all of them at once and takes kappa as an input.
TRAIN_COSTS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
EVAL_COSTS = [0.0, 5.0, 20.0]
KAPPA_SCALE = np.log1p(40.0)
# Walk-forward folds: test decades 1950s ... 2020s (the last one ends with the data, Nov 2026).
FOLD_STARTS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
ALPHA = 0.95  # CVaR level of the training objective and the headline metric


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def ewma_vol(r: np.ndarray, lam: float = EWMA_LAMBDA, warmup: int = 60) -> np.ndarray:
    """Annualised EWMA volatility known at the close of each day (uses that day's return).

    Identical to project 16's estimator: seeded with the variance of the first `warmup` returns,
    which are set to NaN.
    """
    x = np.nan_to_num(np.asarray(r, float))
    v = np.empty_like(x)
    v0 = np.var(x[:warmup])
    for i, xi in enumerate(x):
        v0 = lam * v0 + (1 - lam) * xi * xi
        v[i] = v0
    out = np.sqrt(252 * v)
    out[:warmup] = np.nan
    return out


def spx() -> pd.DataFrame:
    """S&P 500 price index, 1928-01-03 to 2026-11-17, with log return and EWMA vol."""
    d = pd.read_csv(DATA / "gspc_daily.csv", parse_dates=["date"]).set_index("date")
    d["r"] = np.log(d.close).diff()
    d = d.iloc[1:].copy()
    d["ewma"] = ewma_vol(d.r.to_numpy())
    return d


def etf(sym: str) -> pd.DataFrame:
    """Total-return price path of one of project 01's ETFs, rebuilt from its adjusted log returns."""
    lr = pd.read_csv(DATA / "etf_daily_log_returns.csv", parse_dates=["date"]).set_index("date")
    r = lr[sym].dropna()
    d = pd.DataFrame({"r": r})
    d["close"] = 100.0 * np.exp(r.cumsum())
    d["ewma"] = ewma_vol(r.to_numpy())
    return d


def real_windows(d: pd.DataFrame, start=None, end=None):
    """Every overlapping one-month option whose SALE date lies in [start, end).

    Returns dict with S (n, T+1) normalised to 100, E (n, T+1) EWMA vol path, dates (n,).
    The path itself may run past `end` (test paths are allowed to; training paths are cut by
    `train_windows`).
    """
    close = d.close.to_numpy()
    ew = d.ewma.to_numpy()
    T = T_DAYS
    m = len(close) - T
    W = np.lib.stride_tricks.sliding_window_view(close, T + 1)[:m]
    E = np.lib.stride_tricks.sliding_window_view(ew, T + 1)[:m]
    dates = d.index[:m]
    ok = np.isfinite(E).all(1)
    if start is not None:
        ok &= dates >= pd.Timestamp(f"{start}-01-01")
    if end is not None:
        ok &= dates < pd.Timestamp(f"{end}-01-01")
    S = 100.0 * W[ok] / W[ok][:, :1]
    return dict(S=S, E=E[ok].copy(), dates=dates[ok])


def train_cut(d: pd.DataFrame, fold_start: int) -> pd.DataFrame:
    """The data a model for test decade `fold_start` may see: every row strictly before Jan 1 of that year."""
    return d.loc[: pd.Timestamp(f"{fold_start}-01-01") - pd.Timedelta(days=1)]


# ----------------------------------------------------------------------------------------------
# Black-Scholes, r = q = 0, torch (float64 or float32)
# ----------------------------------------------------------------------------------------------
SQRT2PI = float(np.sqrt(2 * np.pi))


def _ncdf(x):
    return 0.5 * torch.erfc(-x / np.sqrt(2.0))


def bs_d1(S, K, tau, sig):
    v = sig * torch.sqrt(tau)
    return torch.log(S / K) / v + 0.5 * v, v


def bs_call(S, K, tau, sig):
    d1, v = bs_d1(S, K, tau, sig)
    return S * _ncdf(d1) - K * _ncdf(d1 - v)


def bs_delta(S, K, tau, sig):
    d1, _ = bs_d1(S, K, tau, sig)
    return _ncdf(d1)


def bs_gamma(S, K, tau, sig):
    d1, v = bs_d1(S, K, tau, sig)
    return torch.exp(-0.5 * d1 * d1) / SQRT2PI / (S * v)


def bs_vega(S, K, tau, sig):
    d1, _ = bs_d1(S, K, tau, sig)
    return S * torch.exp(-0.5 * d1 * d1) / SQRT2PI * torch.sqrt(tau)


# ----------------------------------------------------------------------------------------------
# risk measures
# ----------------------------------------------------------------------------------------------
def cvar(loss, alpha: float = ALPHA):
    """Mean of the worst (1 - alpha) share of losses. Works on numpy arrays and torch tensors."""
    if isinstance(loss, torch.Tensor):
        k = max(1, int(round((1 - alpha) * loss.numel())))
        return torch.topk(loss.flatten(), k).values.mean()
    x = np.sort(np.asarray(loss, float))[::-1]
    k = max(1, int(round((1 - alpha) * len(x))))
    return float(x[:k].mean())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def block_indices(n: int, rng, block: int = 126) -> np.ndarray:
    """Moving-block bootstrap resample of 0..n-1 (blocks of consecutive options, as in project 16)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
