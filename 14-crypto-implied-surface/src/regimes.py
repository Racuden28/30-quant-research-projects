"""H4: did the crypto skew become equity-like after the US spot bitcoin ETFs (11 Jan 2024)?

Descriptive statistics of the 30-day surface by calendar year, and a pre/post-ETF comparison of the
25-delta risk reversal (call vol minus put vol) with a moving-block bootstrap (block 30 days) for the
difference in means and in the share of days with a put skew. Also the stress windows: surface level
and shape on the day before each window and at its worst point.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import COINS, ETF_DATE, RES, STRESS
from panel import panel
from stats_util import block_boot_idx, holm


def main():
    rng = np.random.default_rng(1414)
    yr, tests, stress = [], [], []
    for coin in COINS:
        d = panel(coin).dropna(subset=["atm", "rr25"])
        g = d.groupby(d.index.year)
        y = pd.DataFrame(dict(days=g.size(), atm=g.atm.mean(), rr25=g.rr25.mean(), skew=g["skew"].mean(),
                              bf25=g.bf25.mean(), put_skew_share=g.rr25.apply(lambda v: (v < 0).mean())))
        y["coin"] = coin
        yr.append(y.reset_index(names="year"))
        pre, post = d[d.index < ETF_DATE], d[d.index >= ETF_DATE]
        if len(post) > 60:
            for col, f in [("rr25", np.mean), ("put_share", None), ("atm", np.mean)]:
                a = (pre.rr25 < 0).astype(float).values if col == "put_share" else pre[col].values
                b = (post.rr25 < 0).astype(float).values if col == "put_share" else post[col].values
                diff = b.mean() - a.mean()
                ba = block_boot_idx(len(a), 30, 2000, rng)
                bb = block_boot_idx(len(b), 30, 2000, rng)
                bd = b[bb].mean(1) - a[ba].mean(1)
                p = 2 * min((bd - diff >= abs(diff)).mean(), (bd - diff <= -abs(diff)).mean())
                tests.append(dict(coin=coin, stat=col, pre=a.mean(), post=b.mean(), diff=diff,
                                  lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p=max(p, 1 / 2000)))
        for name, (a, b) in STRESS.items():
            w = d.loc[a:b]
            if w.empty:
                continue
            before = d.loc[:pd.Timestamp(a) - pd.Timedelta(days=1)].tail(1)
            iw = w.atm.idxmax()
            S = d.S
            stress.append(dict(coin=coin, window=name, atm_before=before.atm.iloc[0] if len(before) else np.nan,
                               atm_peak=w.atm.max(), peak_date=iw.date(), rr25_before=before.rr25.iloc[0] if len(before) else np.nan,
                               rr25_at_peak=w.rr25.loc[iw], rr25_min=w.rr25.min(),
                               spot_drawdown=S.loc[a:b].min() / S.loc[:a].tail(1).iloc[0] - 1))
    Y = pd.concat(yr)
    T = pd.DataFrame(tests)
    if len(T):
        T["p_holm"] = holm(T.p)
    S = pd.DataFrame(stress)
    Y.to_csv(RES / "surface_by_year.csv", index=False, float_format="%.4f")
    T.to_csv(RES / "etf_break_tests.csv", index=False, float_format="%.4f")
    S.to_csv(RES / "stress_windows.csv", index=False, float_format="%.4f")
    print(Y.to_string()); print(T.to_string()); print(S.to_string())


if __name__ == "__main__":
    main()
