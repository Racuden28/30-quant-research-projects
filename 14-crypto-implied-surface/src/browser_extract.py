"""Reduce one window of raw Deribit quotes to the few numbers every later step needs.

Why this file exists: Deribit's history endpoint is reachable only from a browser, and the only way
back from that browser to the analysis machine is through a small text channel. The 2019-2023 raw
quotes came through in full (data/deribit_option_quotes.csv.gz). For 2024-11-21 .. 2026-11-20 this
module ran inside the browser (Pyodide: CPython + numpy/scipy/pandas compiled to WebAssembly) on the
same raw quotes, using the same surface.py and stickycore.py, and returned only:

  S rows  the SVI slices that bracket the 30-day tenor (everything the 30-day constant-maturity
          surface, its statistics, and the 30-day implied grid of premium.py are computed from);
  D rows  per day and coin: slice count, butterfly and calendar violations, forward sources;
  K rows  per day and coin: daily means of the sticky-rule ingredients (stickycore.py).

Run locally on the 2019-2023 quotes it reproduces the corresponding parts of the full pipeline exactly
(tests/test_extract.py).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from surface import day_surfaces, calendar_violations
from stickycore import pair_rows, daily

TENOR = 30
FMT = "{:.6g}".format


def bracket(sdf, tenor=TENOR):
    Ts = sdf.T_days.values
    lo, hi = Ts[Ts <= tenor], Ts[Ts >= tenor]
    if len(lo) == 0 or len(hi) == 0:
        return sdf.iloc[0:0]
    return sdf[sdf.T_days.isin([lo.max(), hi.min()])]


def g5(v):
    return "{:.5g}".format(v)


def extract(quotes: pd.DataFrame) -> str:
    """One line per (date, coin): date,coin|slice|slice|diagnostics|sticky, empty fields when absent.
    slice = T,nq,rmse,kmin,kmax,a,b,rho,m,s for the two expiries bracketing 30 days (one if equal)."""
    return extract_from_slices(fit_slices(quotes))


def fit_slices(quotes: pd.DataFrame):
    allsl = []
    for (date, coin), g in quotes.groupby(["date", "coin"], sort=True):
        sl = day_surfaces(g)
        if sl:
            sdf = pd.DataFrame(sl)
            sdf["date"], sdf["coin"] = date, coin
            allsl.append(sdf)
    return allsl


def extract_from_slices(allsl) -> str:
    lines = {}
    for sdf in allsl:
        date, coin = sdf.date.iloc[0], sdf.coin.iloc[0]
        parts = [",".join([str(int(r.T_days)), str(int(r.nq)), g5(r.rmse), g5(r.kmin), g5(r.kmax),
                           *[g5(r[c]) for c in ["a", "b", "rho", "m", "s"]]]) for _, r in bracket(sdf).iterrows()]
        lines[(date, coin)] = [date + "," + coin, ";".join(parts), "", ""]
    sl = pd.concat(allsl, ignore_index=True)
    cal = calendar_violations(sl)
    cv = cal.groupby(["date", "coin"]).viol.agg(["size", "sum"]) if len(cal) else None
    for (date, coin), sdf in sl.groupby(["date", "coin"]):
        fs = sdf.fsrc.value_counts()
        nc, ncv = (cv.loc[(date, coin)].tolist() if cv is not None and (date, coin) in cv.index else [0, 0])
        lines[(date, coin)][2] = ",".join(map(str, [len(sdf), int(sdf.bfly_viol.sum()), int(nc), int(ncv),
                                                    fs.get("parity", 0), fs.get("interp", 0), fs.get("spot", 0)]))
    sl["date"] = pd.to_datetime(sl.date)
    for coin, s in sl.groupby("coin"):
        for _, r in daily(pair_rows(s)).iterrows():
            key = (r.date.strftime("%Y-%m-%d"), coin)
            if key in lines:
                lines[key][3] = ",".join([str(int(r.n)), *[g5(r[c]) for c in ["A_m", "A_s", "A_o", "B", "C", "absx"]]])
    return "\n".join("|".join(v) for _, v in sorted(lines.items())) + "\n"


SL_COLS = ["T_days", "nq", "rmse", "kmin", "kmax", "a", "b", "rho", "m", "s"]


def read_extract(text: str):
    """Parse extract() output into (slices, diagnostics, sticky_daily) DataFrames."""
    S, D, K = [], [], []
    for line in text.strip().splitlines():
        head, sls, dg, st = line.split("|")
        date, coin = head.split(",")
        for p in filter(None, sls.split(";")):
            S.append([date, coin, *map(float, p.split(","))])
        if dg:
            D.append([date, coin, *map(int, dg.split(","))])
        if st:
            f = st.split(",")
            K.append([date, coin, int(f[0]), *map(float, f[1:])])
    sl = pd.DataFrame(S, columns=["date", "coin"] + SL_COLS)
    sl[["T_days", "nq"]] = sl[["T_days", "nq"]].astype(int)
    dg = pd.DataFrame(D, columns=["date", "coin", "nsl", "nbfly", "ncal", "ncalviol", "parity", "interp", "spot"])
    kd = pd.DataFrame(K, columns=["date", "coin", "n", "A_m", "A_s", "A_o", "B", "C", "absx"])
    return sl, dg, kd
