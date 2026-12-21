"""Ingredients of the sticky-rule comparison (H3), shared by the local pipeline and the in-browser
extraction of the 2024-2026 window (browser_extract.py).

For one expiry quoted on consecutive days t and t+1 with 7..120 days left on day t, nine points k'
span the overlap of the two days' quoted log-moneyness ranges (expressed on day t+1's forward).
With y = sigma_{t+1}(k'), sm = sigma_t(k') (sticky moneyness), ss = sigma_t(k'+x) (sticky strike),
x = ln(F_{t+1}/F_t) and psi_t the ATM skew in vol points per unit k, the skew-stickiness rule is
sr(R) = ss + (R-1) psi x, so its mean squared error is a quadratic in R:

    MSE_ssr(R) = A_s - 2 (R-1) B + (R-1)^2 C,
    A_s = mean (y-ss)^2,  B = mean (y-ss) psi x,  C = (psi x)^2.

Storing A_m, A_s, A_o, B, C per slice-day (and their daily means) lets R be chosen later, out of
sample, without refitting anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import YEAR
from surface import svi_w, svi_dw

COLS = ["a", "b", "rho", "m", "s"]


def _vol(p, k, T):
    return np.sqrt(np.maximum(svi_w(p, k), 1e-12) / (T / YEAR)) * 100


def pair_rows(sl_coin):
    """sl_coin: SVI slices of one coin with columns date (Timestamp), T_days, F, kmin, kmax, a..s."""
    s = sl_coin.copy()
    s["expiry"] = s.date + pd.to_timedelta(s.T_days, unit="D")
    s = s.set_index(["expiry", "date"]).sort_index()
    rows = []
    for _, g in s.groupby(level=0):
        g = g.droplevel(0)
        for t0, t1 in zip(g.index[:-1], g.index[1:]):
            if (t1 - t0).days != 1:
                continue
            a, b = g.loc[t0], g.loc[t1]
            if not (7 <= a.T_days <= 120):
                continue
            x = float(np.log(b.F / a.F))
            lo, hi = max(b.kmin, a.kmin - x), min(b.kmax, a.kmax - x)
            if hi - lo < 0.05:
                continue
            k = np.linspace(lo, hi, 9)
            pa = a[COLS].values.astype(float)
            pb = b[COLS].values.astype(float)
            y = _vol(pb, k, b.T_days)
            sm = _vol(pa, k, a.T_days)
            ss = _vol(pa, k + x, a.T_days)
            psi = svi_dw(pa, 0.0) / (2 * np.sqrt(svi_w(pa, 0.0) * a.T_days / YEAR)) * 100
            oracle = sm + (_vol(pb, np.array([0.0]), b.T_days)[0] - _vol(pa, np.array([0.0]), a.T_days)[0])
            rows.append(dict(date=t1, T=a.T_days, x=x, A_m=np.mean((y - sm) ** 2), A_s=np.mean((y - ss) ** 2),
                             A_o=np.mean((y - oracle) ** 2), B=np.mean((y - ss) * psi * x), C=(psi * x) ** 2))
    return pd.DataFrame(rows)


def daily(pairs):
    if pairs.empty:
        return pd.DataFrame(columns=["date", "n", "A_m", "A_s", "A_o", "B", "C", "absx"])
    g = pairs.groupby("date")
    d = g[["A_m", "A_s", "A_o", "B", "C"]].mean()
    d["absx"] = g.x.apply(lambda v: np.abs(v).mean())
    d["n"] = g.size()
    return d.reset_index()
