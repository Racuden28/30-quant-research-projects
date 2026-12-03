"""Assemble long panels (one per task x horizon x world) and the dev/holdout origins."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from data import G10, load_returns
from features import ALL, FAST, make_features, make_target, to_long

ORIGINS = ["2007-12-31", "2010-12-31", "2013-12-31", "2016-12-31", "2019-12-31", "2022-12-31"]
HOLDOUT_YEARS = 3
FIRST_DATE = "2005-01-03"          # 252-day warm-up for the slow features
TASKS = [("ret", 1), ("ret", 5), ("ret", 21), ("ret", 63), ("vol", 5), ("vol", 21), ("vol", 63)]
COST_BP = {"G10": 1.5, "EM": 5.0}  # one-way, per unit of notional traded


def null_returns(R: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Null world: permute whole dates (all currencies together). Keeps fat tails, the
    cross-currency correlation of each day and each currency's drift and vol level; destroys
    every link between past and future."""
    rng = np.random.default_rng(10_000 + seed)
    vals = R.values.copy()
    ok = ~np.isnan(vals).any(axis=1)          # permute only dates where all 27 trade
    idx = np.where(ok)[0]
    vals[idx] = vals[rng.permutation(idx)]
    vals[~ok] = np.nan
    out = pd.DataFrame(vals, R.index, R.columns)
    return out.loc[out.notna().all(axis=1)]   # drop the incomplete dates


@lru_cache(maxsize=64)
def get_panel(kind: str, h: int, world: int = -1) -> pd.DataFrame:
    """world = -1: real data; world >= 0: null world with that seed."""
    R = load_returns()
    if world >= 0:
        R = null_returns(R, world)
    F = make_features(R)
    y = make_target(R, kind, h, F["_v63"])
    df = to_long(F, y, ALL + ["_v63"])
    df = df[df.date >= FIRST_DATE]
    # next-day return for the trading strategy (ret task)
    nxt = R.shift(-1).stack(future_stack=True).rename("r_next")
    nxt.index.names = ["date", "ccy"]
    df = df.merge(nxt.reset_index(), on=["date", "ccy"], how="left")
    cal = pd.Index(R.index[R.index >= FIRST_DATE])
    df["dpos"] = cal.get_indexer(df.date)
    df["g10"] = df.ccy.isin(G10)
    return df.reset_index(drop=True)


def origin_split(df: pd.DataFrame, origin: str, h: int, null: bool = False):
    """Dev rows: labels end on or before the origin. Holdout rows: dated after the origin, labels
    end within HOLDOUT_YEARS. Returns (dev, holdout) with dpos re-based to 0 in dev."""
    o = pd.Timestamp(origin)
    cal = np.sort(df.date.unique())
    end = o + pd.DateOffset(years=HOLDOUT_YEARS)
    if origin == ORIGINS[-1]:
        end = pd.Timestamp(cal[-1])                 # last holdout runs to the end of the data
    o_pos = np.searchsorted(cal, np.datetime64(o), side="right") - 1
    e_pos = np.searchsorted(cal, np.datetime64(end), side="right") - 1
    dev = df[df.dpos <= o_pos - h].copy()
    ho = df[(df.dpos > o_pos) & (df.dpos <= e_pos - h)].copy()
    dev["dpos"] -= dev.dpos.min()
    return dev, ho
