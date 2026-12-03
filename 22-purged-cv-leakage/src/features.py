"""Features and targets for the FX panel. Every feature at date t uses returns up to and including t.

Targets (label horizon h trading days, label window = returns t+1 .. t+h):
  ret : sum of the next h log returns divided by (63-day vol at t * sqrt(h)), clipped to +/-6
  vol : log of the realised vol over the next h days (annualised, floored at 1%)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FAST = ["mom1", "mom5", "mom21", "lvol5", "lvol21", "xs_mom21"]
SLOW = ["mom63", "mom252", "lvol63", "lvol252", "dist200"]
ALL = FAST + SLOW
VOL_FLOOR = 0.01


def _rv(r: pd.DataFrame, n: int) -> pd.DataFrame:
    return np.sqrt((r ** 2).rolling(n, min_periods=int(0.8 * n)).mean() * 252)


def make_features(R: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r = R.fillna(0.0).where(R.notna().cumsum() > 0)  # zero after the first valid return, NaN before
    v63 = _rv(r, 63).clip(lower=VOL_FLOOR)
    f = {}
    for n in (1, 5, 21, 63, 252):
        f[f"mom{n}"] = r.rolling(n, min_periods=n).sum() / (v63 / np.sqrt(252) * np.sqrt(n))
    for n in (5, 21, 63, 252):
        f[f"lvol{n}"] = np.log(_rv(r, n).clip(lower=VOL_FLOOR))
    lp = r.cumsum()
    f["dist200"] = (lp - lp.rolling(200, min_periods=200).mean()) / (v63 / np.sqrt(252) * np.sqrt(200))
    f["xs_mom21"] = f["mom21"].rank(axis=1, pct=True) - 0.5
    f["_v63"] = v63
    return f


def make_target(R: pd.DataFrame, kind: str, h: int, v63: pd.DataFrame) -> pd.DataFrame:
    r = R.fillna(0.0).where(R.notna().cumsum() > 0)
    fwd_sum = r[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)          # r_{t+1}+...+r_{t+h}
    if kind == "ret":
        y = fwd_sum / (v63 / np.sqrt(252) * np.sqrt(h))
        return y.clip(-6, 6)
    if kind == "vol":
        fwd_sq = (r ** 2)[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1)
        return np.log(np.sqrt(fwd_sq * 252).clip(lower=VOL_FLOOR))
    raise ValueError(kind)


def to_long(feats: dict[str, pd.DataFrame], y: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Stack to a long panel: one row per (date, currency) with all features and the target known."""
    parts = {c: feats[c].stack(future_stack=True) for c in cols}
    parts["y"] = y.stack(future_stack=True)
    df = pd.DataFrame(parts)
    df.index.names = ["date", "ccy"]
    return df.dropna().reset_index()
