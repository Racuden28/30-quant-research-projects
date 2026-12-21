"""Month-end equity features from the survivorship-free S&P 500 price panel.

Source: github.com/Johnbrick123/sp500-data, release snapshot-2026-12, prices.parquet (pinned by SHA-256 in
config.py). It holds every stock that was ever an S&P 500 member, with its history continuing after it left
the index, so firms that later went bankrupt are present until their shares stopped trading.

For each label and month end this module returns:
  close_raw   as-traded close (needed to multiply by shares outstanding from filings)
  sigma_E     annualised st.dev. of daily log total-return changes over the past 252 trading days (>= 126 obs)
  r12         past 12-month total return (adjusted closes)
  n_days      daily observations in the 252-day window
  last_trade  the label's last trading day (to drop months after the shares stop trading)

Split conventions differ by row source: Yahoo rows store split-adjusted closes and a split ratio (0 = none),
Tiingo/CRSP/WIKI rows store as-traded closes. As-traded closes for Yahoo rows are rebuilt by multiplying by
every later Yahoo split ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def raw_close(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("date")
    is_y = g.source.str.startswith("yahoo").values
    ratio = np.where(is_y & (g.stock_splits.values > 0), g.stock_splits.values, 1.0)
    # product of split ratios strictly after each row (a split dated t applies to closes before t)
    after = np.cumprod(ratio[::-1])[::-1] / ratio
    return pd.Series(np.where(is_y, g.close.values * after, g.close.values), index=g.index)


def monthly_features(px: pd.DataFrame, labels=None) -> pd.DataFrame:
    if labels is not None:
        px = px[px.ticker.isin(set(labels))]
    out = []
    for lab, g in px.groupby("ticker", sort=True):
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        g = g[(g.adj_close > 0) & (g.close > 0)]
        if len(g) < 130:
            continue
        cr = raw_close(g)
        lr = np.log(g.adj_close).diff()
        # stale-price guard: a zero return repeated for weeks is a halt, not zero volatility
        sd = lr.rolling(252, min_periods=126).std() * np.sqrt(252)
        n = lr.rolling(252, min_periods=1).count()
        r12 = g.adj_close / g.adj_close.shift(252) - 1
        f = pd.DataFrame({"date": g.date.values, "close_raw": cr.values, "adj_close": g.adj_close.values,
                          "sigma_E": sd.values, "r12": r12.values, "n_days": n.values})
        f["ym"] = f.date.dt.to_period("M")
        m = f.groupby("ym").tail(1).copy()
        m["label"] = lab
        m["last_trade"] = g.date.max()
        out.append(m)
    res = pd.concat(out, ignore_index=True)
    res["month_end"] = res.ym.dt.to_timestamp(how="end").dt.normalize()
    return res.drop(columns="ym")
