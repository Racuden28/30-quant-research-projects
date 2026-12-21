"""H1: does the implied skew tell you how volatility will move with spot?

Bergomi's skew-stickiness ratio R links the two: if the 30-day ATM vol moves by R * psi * dx when the
log spot moves by dx, with psi = dsigma/dk the ATM skew, then R = 1 is "sticky strike", R = 0 is
"sticky moneyness", and short-maturity local vol gives R ~ 2. The tests:

  H1a  pooled R:      dsigma_t = a + c x_t + R (psi_{t-1} x_t) + e_t     (HAC)
  H1b  forecast:      realised spot-vol beta over the next 30 days vs (i) R_hat * psi_t (implied),
                      (ii) the trailing 30-day realised beta (historical), (iii) zero.
  H1c  sign:          does sign(psi_t) call sign(future beta) better than sign(trailing beta)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import COINS, ETF_DATE, RES
from panel import panel
from stats_util import ols_hac, dm_test, holm

H = 30          # forecast window in days
BURN = 365      # days before the first out-of-sample forecast
MIN_OBS = 20    # usable daily pairs needed inside a 30-day window


def rolling_beta(df, start, end):
    w = df.iloc[start:end][["dsig", "x"]].dropna()
    if len(w) < MIN_OBS or w.x.var() == 0:
        return np.nan
    return np.cov(w.dsig, w.x, ddof=1)[0, 1] / w.x.var(ddof=1)


def pooled_R(df, mask=None, skew_col="skew_lag"):
    d = df[["dsig", "x", skew_col]].dropna().rename(columns={skew_col: "skew_lag"})
    if mask is not None:
        d = d[mask.reindex(d.index).fillna(False).astype(bool)]
    if len(d) < 100:
        return dict(n=len(d))
    X = np.column_stack([np.ones(len(d)), d.x, d.skew_lag * d.x])
    b, se, _ = ols_hac(d.dsig.values, X, 5)
    # restricted fit without the x term (beta proportional to skew)
    X1 = np.column_stack([np.ones(len(d)), d.skew_lag * d.x])
    b1, se1, _ = ols_hac(d.dsig.values, X1, 5)
    return dict(n=len(d), c=b[1], c_se=se[1], R=b[2], R_se=se[2], R_only=b1[1], R_only_se=se1[1])


def forecasts(df):
    n = len(df)
    rows = []
    for t in range(n):
        if t + H >= n or t < H:
            continue
        fut = rolling_beta(df, t + 1, t + H + 1)
        past = rolling_beta(df, t - H + 1, t + 1)
        rows.append(dict(date=df.index[t], beta_fut=fut, beta_past=past, skew=df["skew"].iloc[t]))
    f = pd.DataFrame(rows).set_index("date")
    # expanding R estimated only on returns that are already observed at t (no overlap with target)
    Rhat = []
    for t in f.index:
        hist = df.loc[:t]
        if len(hist.dropna(subset=["dsig", "x", "skew_lag"])) < BURN:
            Rhat.append(np.nan)
            continue
        Rhat.append(pooled_R(hist)["R_only"])
    f["R_hat"] = Rhat
    f["pred_implied"] = f.R_hat * f["skew"]
    f["pred_sticky_strike"] = f["skew"]            # R = 1, parameter-free
    f["pred_past"] = f.beta_past
    f["pred_zero"] = 0.0
    return f


def main():
    out_R, out_F, out_S = [], [], []
    for coin in COINS:
        df = panel(coin)
        etf = pd.Series(df.index >= ETF_DATE, index=df.index)
        neg = pd.Series(df["skew"].shift(1) < 0, index=df.index)
        yrs = {str(y): pd.Series(df.index.year == y, index=df.index) for y in sorted(set(df.index.year))}
        for name, m in [("all", None), ("skew<0", neg), ("skew>=0", ~neg), ("pre-ETF", ~etf), ("post-ETF", etf),
                        *yrs.items()]:
            r = pooled_R(df, m)
            r.update(coin=coin, sample=name)
            out_R.append(r)
        # robustness: errors-in-variables in the skew attenuate R; a 3-day mean skew halves that noise
        df["skew_lag3"] = df["skew"].rolling(3, min_periods=2).mean().shift(1)
        r = pooled_R(df, None, "skew_lag3")
        r.update(coin=coin, sample="all, 3-day mean skew")
        out_R.append(r)
        f = forecasts(df)
        f["coin"] = coin
        f.to_csv(RES / f"beta_forecasts_{coin}.csv")
        g = f.dropna(subset=["beta_fut", "beta_past", "pred_implied"])
        res = {}
        for p in ["pred_implied", "pred_sticky_strike", "pred_past", "pred_zero"]:
            res[p] = (g.beta_fut - g[p]) ** 2
        for a, b in [("pred_implied", "pred_past"), ("pred_implied", "pred_zero"),
                     ("pred_sticky_strike", "pred_past")]:
            m, t, p, n = dm_test(res[a], res[b], H)
            out_F.append(dict(coin=coin, model=a, vs=b, mse_a=res[a].mean(), mse_b=res[b].mean(),
                              rel=res[a].mean() / res[b].mean() - 1, dm_t=t, p=p, n=n))
        sg = g[(g["skew"] != 0) & (g.beta_fut != 0)]
        hit_imp = (np.sign(sg["skew"]) == np.sign(sg.beta_fut)).mean()
        hit_past = (np.sign(sg.beta_past) == np.sign(sg.beta_fut)).mean()
        out_S.append(dict(coin=coin, n=len(sg), hit_implied=hit_imp, hit_past=hit_past,
                          corr_implied=np.corrcoef(sg["skew"], sg.beta_fut)[0, 1],
                          corr_past=np.corrcoef(sg.beta_past, sg.beta_fut)[0, 1]))
    R = pd.DataFrame(out_R)
    # equality of R across skew-sign regimes and across the ETF date (restricted model, HAC SEs)
    from scipy.stats import norm
    eq = []
    for coin in COINS:
        g = R[R.coin == coin].set_index("sample")
        for a, b in [("skew<0", "skew>=0"), ("pre-ETF", "post-ETF")]:
            if a in g.index and b in g.index and np.isfinite(g.loc[b, "R_only"]):
                z = (g.loc[a, "R_only"] - g.loc[b, "R_only"]) / np.hypot(g.loc[a, "R_only_se"], g.loc[b, "R_only_se"])
                eq.append(dict(coin=coin, a=a, b=b, R_a=g.loc[a, "R_only"], R_b=g.loc[b, "R_only"], z=z,
                               p=2 * norm.sf(abs(z))))
    pd.DataFrame(eq).to_csv(RES / "ssr_equality_tests.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(eq).to_string())
    F = pd.DataFrame(out_F)
    F["p_holm"] = holm(F.p)
    S = pd.DataFrame(out_S)
    R.to_csv(RES / "ssr_pooled.csv", index=False, float_format="%.4f")
    F.to_csv(RES / "beta_forecast_tests.csv", index=False, float_format="%.4f")
    S.to_csv(RES / "beta_sign_hits.csv", index=False, float_format="%.4f")
    print(R.to_string()); print(F.to_string()); print(S.to_string())


if __name__ == "__main__":
    main()
