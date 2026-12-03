"""Scores and the trading-strategy translation of forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from panel import COST_BP


def ic(pred: np.ndarray, y: np.ndarray) -> float:
    """Pooled rank IC (Spearman correlation) between forecast and realised target."""
    if len(y) < 30 or np.std(pred) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(pred), rankdata(y))[0, 1])


def r2(pred: np.ndarray, y: np.ndarray, ybar_train: float) -> float:
    """Out-of-sample R^2 against the training-set mean (Campbell-Thompson style)."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - ybar_train) ** 2))


def strategy(frame: pd.DataFrame, h: int, cost_mult: float = 1.0) -> dict:
    """Trade the sign of the return forecast. frame: date, ccy, pred, r_next, _v63, g10.
    Each day's signal is sign(pred) sized to 10% annual vol per currency and divided by the
    number of currencies; the book holds the average of the last h days' signals (overlapping
    portfolios, Jegadeesh-Titman), so a forecast of an h-day return is held for h days.
    Costs: one-way bp per unit of notional traded (G10 1.5 bp, EM 5 bp) times cost_mult."""
    f = frame.sort_values("date")
    s = (np.sign(f.pred) * 0.10 / f._v63).to_numpy()
    sig = pd.DataFrame({"date": f.date, "ccy": f.ccy, "s": s}).pivot(index="date", columns="ccy", values="s")
    n = sig.notna().sum(axis=1).replace(0, np.nan)
    sig = sig.div(n, axis=0).fillna(0.0)
    w = sig.rolling(h, min_periods=1).mean()
    rn = f.pivot(index="date", columns="ccy", values="r_next").reindex_like(w).fillna(0.0)
    c = pd.Series({c: COST_BP["G10" if g else "EM"] for c, g in f.groupby("ccy").g10.first().items()})
    c = c.reindex(w.columns).to_numpy() * 1e-4 * cost_mult
    gross = (w * rn).sum(axis=1)
    tc = (w.diff().abs().fillna(w.abs()) * c).sum(axis=1)
    net = gross - tc
    ann = np.sqrt(252)
    return {"sr_gross": float(gross.mean() / gross.std() * ann) if gross.std() > 0 else np.nan,
            "sr_net": float(net.mean() / net.std() * ann) if net.std() > 0 else np.nan,
            "turnover_ann": float(w.diff().abs().sum(axis=1).mean() * 252)}
