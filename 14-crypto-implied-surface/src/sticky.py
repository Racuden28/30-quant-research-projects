"""H3: which rule predicts tomorrow's smile, slice by slice?

For every expiry quoted on consecutive days t and t+1 (7 to 120 days to expiry on day t), nine points
k' span the jointly quoted log-moneyness range of day t+1. Day t+1's SVI vol sigma_{t+1}(k') is
predicted from day t's SVI smile sigma_t and the forward move x = ln(F_{t+1}/F_t):

  sticky moneyness (R = 0, "sticky delta"):  sigma_t(k')
  sticky strike    (R = 1):                  sigma_t(k' + x)
  skew-stickiness  (R = R_hat):              sigma_t(k' + x) + (R_hat - 1) psi_t x
  oracle level                               sigma_t(k') + (sigma_{t+1}(0) - sigma_t(0))  [not a forecast]

The per-day mean losses come from stickycore (A_m, A_s, A_o, B, C), so the skew-stickiness loss for any
R is A_s - 2 (R-1) B + (R-1)^2 C. R_hat is the restricted pooled ratio of dynamics.pooled_R estimated
on data strictly before the month of day t (re-estimated monthly, first 365 usable days are burn-in),
so the rule is out of sample. Before the data gap the ingredients are computed here from the SVI
slices; after it they were computed in the browser with the same code (postgap.py).
Loss: mean squared error in vol points^2 over the nine points, averaged over slices per coin-day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import COINS, RES, GAP
from dynamics import pooled_R, BURN
from panel import panel
from stats_util import dm_test, holm
from stickycore import pair_rows, daily

LAG = 5   # Newey-West lags for the daily DM tests


def expanding_R(coin):
    df = panel(coin)
    usable = df.dropna(subset=["dsig", "x", "skew_lag"])
    out = {}
    for m in pd.date_range(usable.index.min(), usable.index.max() + pd.offsets.MonthBegin(1), freq="MS"):
        h = df.loc[:m - pd.Timedelta(days=1)]
        if len(h.dropna(subset=["dsig", "x", "skew_lag"])) >= BURN:
            out[m] = pooled_R(h)["R_only"]
    return pd.Series(out).sort_index()


def ingredients():
    sl = pd.read_csv(RES / "svi_slices.csv.gz")
    sl = sl[sl.date < GAP[0]].copy()
    sl["date"] = pd.to_datetime(sl.date)
    pre = []
    for coin in COINS:
        d = daily(pair_rows(sl[sl.coin == coin]))
        d["coin"] = coin
        pre.append(d)
    pre = pd.concat(pre)
    pre["window"] = "pre"
    post = pd.read_csv(RES / "sticky_ingredients_post.csv.gz", parse_dates=["date"])
    post["window"] = "post"
    return pd.concat([pre, post], ignore_index=True)


def main():
    ing = ingredients()
    days = []
    for coin in COINS:
        g = ing[ing.coin == coin].sort_values("date").copy()
        Rs = expanding_R(coin)
        month = g.date.dt.to_period("M").dt.to_timestamp()
        g["R"] = month.map(Rs).values
        g = g.dropna(subset=["R"])
        g["mse_moneyness"], g["mse_strike"], g["mse_oracle"] = g.A_m, g.A_s, g.A_o
        g["mse_ssr"] = g.A_s - 2 * (g.R - 1) * g.B + (g.R - 1) ** 2 * g.C
        g["mse_ssr2"] = g.A_s - 2 * g.B + g.C                     # fixed R = 2 ("twice the skew")
        days.append(g)
    d = pd.concat(days, ignore_index=True)
    d.to_csv(RES / "sticky_rules_daily.csv.gz", index=False, float_format="%.6g")

    out = []
    for coin in COINS:
        g = d[d.coin == coin].set_index("date")
        for wname, wmask in [("all", slice(None)), ("pre-gap", g.window == "pre"), ("post-gap", g.window == "post")]:
            gw = g[wmask] if wname != "all" else g
            big = gw.absx >= gw.absx.quantile(0.8)
            for sub, h in [("all days", gw), ("|move| top 20%", gw[big])]:
                for a, b in [("mse_ssr", "mse_strike"), ("mse_ssr", "mse_moneyness"), ("mse_strike", "mse_moneyness")]:
                    m, t, p, n = dm_test(h[a], h[b], LAG)
                    out.append(dict(coin=coin, window=wname, sample=sub, model=a[4:], vs=b[4:],
                                    rmse_a=np.sqrt(h[a].mean()), rmse_b=np.sqrt(h[b].mean()),
                                    rel_mse=h[a].mean() / h[b].mean() - 1, dm_t=t, p=p, n=n,
                                    R_mean=h.R.mean(), R_star_insample=1 + h.B.mean() / h.C.mean()))
    o = pd.DataFrame(out)
    # Holm within the confirmatory family: full sample, both coins, both subsamples, three comparisons
    o["p_holm"] = np.nan
    fam = o.window == "all"
    o.loc[fam, "p_holm"] = holm(o.loc[fam, "p"].values)
    o.to_csv(RES / "sticky_rules_tests.csv", index=False, float_format="%.4f")
    print(o.to_string())


if __name__ == "__main__":
    main()
