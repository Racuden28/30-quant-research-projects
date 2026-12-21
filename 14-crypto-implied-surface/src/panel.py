"""Daily panel: spot at 12:00 UTC, constant-maturity surface statistics, DVOL."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, RES, SNAP_HOUR


def spot_daily():
    p = pd.read_csv(DATA / "perp_hourly.csv.gz", parse_dates=["time"], index_col="time")
    p = p[p.index.hour == SNAP_HOUR]
    p.index = p.index.normalize()
    return p


def dvol_daily():
    d = pd.read_csv(DATA / "dvol_hourly.csv.gz", parse_dates=["time"], index_col="time")
    d = d[d.index.hour == SNAP_HOUR]
    d.index = d.index.normalize()
    return d / 100


def panel(coin, tenor=30):
    cm = pd.read_csv(RES / "surface_cm.csv.gz")
    c = cm[(cm.coin == coin) & (cm.tenor == tenor)].copy()
    c["date"] = pd.to_datetime(c.date)
    c = c.set_index("date").sort_index()
    full = pd.date_range(c.index.min(), c.index.max(), freq="D")
    c = c.reindex(full)
    S = spot_daily()[coin].reindex(full)
    c["S"] = S
    c["x"] = np.log(S).diff()                 # daily log return, 12:00 to 12:00 UTC
    c["dsig"] = c.atm.diff()                  # change in 30d ATM vol (NaN if either day missing)
    c["skew_lag"] = c["skew"].shift(1)
    dv = dvol_daily()[coin].reindex(full)
    c["dvol"] = dv
    return c
