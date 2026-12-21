"""Informal holdout: the design was written and first run on 2019-04 .. 2022-06 (results_prelim/).
This script re-estimates the two headline statistics only on the days that were NOT in that run
(2022-07-01 onwards, i.e. 2022-07..2023-03 plus 2024-11..2026-11) and puts them next to the
preliminary numbers: the restricted skew-stickiness ratio R (H1) and the MSE of the skew-stickiness
rule relative to sticky strike (H3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import COINS, RES, ROOT
from dynamics import pooled_R
from panel import panel
from stats_util import dm_test

HOLDOUT_START = "2022-07-01"


def main():
    pre = pd.read_csv(ROOT / "results_prelim" / "ssr_pooled.csv")
    pst = pd.read_csv(ROOT / "results_prelim" / "sticky_rules_tests.csv")
    d = pd.read_csv(RES / "sticky_rules_daily.csv.gz", parse_dates=["date"])
    rows = []
    for coin in COINS:
        df = panel(coin)
        m = pd.Series(df.index >= HOLDOUT_START, index=df.index)
        r = pooled_R(df, m)
        p0 = pre[(pre.coin == coin) & (pre["sample"] == "all")].iloc[0]
        g = d[(d.coin == coin) & (d.date >= HOLDOUT_START)]
        _, t, p, n = dm_test(g.mse_ssr, g.mse_strike, 5)
        s0 = pst[(pst.coin == coin) & (pst["sample"] == "all days") & (pst.model == "ssr") & (pst.vs == "strike")].iloc[0]
        rows.append(dict(coin=coin, R_prelim=p0.R_only, R_prelim_se=p0.R_only_se, R_holdout=r["R_only"],
                         R_holdout_se=r["R_only_se"], n_R_holdout=r["n"],
                         ssr_vs_strike_prelim=s0.rel_mse, ssr_vs_strike_holdout=g.mse_ssr.mean() / g.mse_strike.mean() - 1,
                         dm_t_holdout=t, p_holdout=p, n_days_holdout=n))
    o = pd.DataFrame(rows)
    o.to_csv(RES / "holdout_check.csv", index=False, float_format="%.4f")
    print(o.to_string())


if __name__ == "__main__":
    main()
