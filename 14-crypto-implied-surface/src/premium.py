"""H2: the risk-neutral smile against the physical (break-even) smile, strike by strike.

On every day t with a 30-day constant-maturity smile, strikes are placed at standardised forward
log-moneyness k = x * sigma_ATM * sqrt(30/365) for x in X_GRID. A short option struck there and sold at
the market's implied vol sigma_imp(x) is delta-hedged once a day at 12:00 UTC for 30 days on the
realised path. Its P&L (gamma-theta form, as in project 04):

    P&L = 1/2 * sum_j Gamma_j F_j^2 (sigma^2 dt - R_j^2),  Gamma evaluated at the quoted sigma,

is expressed in units of inception vega * sigma_ATM, so +0.01 means the seller earned one percent of
ATM vol. The physical break-even multiplier m*(x) is the pooled multiplier of sigma_ATM at which the
average seller breaks even (project 04's definition, with the implied ATM vol as reference instead
of trailing realised vol). The risk-neutral multiplier is sigma_imp(x) / sigma_ATM.

Approximations: the hedge instrument is the perpetual at 12:00 UTC (it tracks the index within a few
basis points), and the basis between the 30-day future and spot is held constant over the life of
the option, so the hedged P&L uses spot returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import COINS, RES, YEAR, ETF_DATE, STRESS
from panel import spot_daily
from surface import cm_smile, K_GRID
from stats_util import block_boot_idx

X_GRID = np.round(np.arange(-2.0, 2.0001, 0.25), 2)
M_GRID = np.round(np.arange(0.30, 3.0001, 0.01), 2)
H = 30
TAU = H / YEAR


def npdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def implied_grid(slices, coin):
    rows = []
    for date, sdf in slices[slices.coin == coin].groupby("date"):
        r = cm_smile(sdf, H, K_GRID)
        if r is None:
            continue
        w = r[0]
        sig = np.sqrt(np.maximum(w, 1e-12) / TAU)
        atm = np.interp(0.0, K_GRID, sig)
        k = X_GRID * atm * np.sqrt(TAU)
        rows.append([date, atm] + list(np.interp(k, K_GRID, sig)))
    d = pd.DataFrame(rows, columns=["date", "atm"] + [f"x{x}" for x in X_GRID])
    d["date"] = pd.to_datetime(d.date)
    return d.set_index("date")


def hedged_pnl(lS, lK, sig, sref):
    """lS: (P, H+1) log spot relative to S0; lK: (P, X) log strike; sig: (P, X) quoted vol; sref: (P,).
    Returns (P, X) seller P&L / (vega0 * sref)."""
    n = lS.shape[1] - 1
    tau = (n - np.arange(n)) / YEAR
    dt = 1 / YEAR
    R = np.expm1(np.diff(lS, axis=1))                         # (P, n)
    S = np.exp(lS[:, :-1])                                    # (P, n)
    v = sig[:, :, None] * np.sqrt(tau)[None, None, :]          # (P, X, n)
    d1 = (lS[:, None, :-1] - lK[:, :, None]) / v + 0.5 * v
    cg = S[:, None, :] * npdf(d1) / v                          # Gamma * S^2
    pnl = 0.5 * np.sum(cg * (sig[:, :, None] ** 2 * dt - R[:, None, :] ** 2), axis=2)
    v0 = sig * np.sqrt(H / YEAR)
    vega0 = npdf(-lK / v0 + 0.5 * v0) * np.sqrt(H / YEAR)
    return pnl / (vega0 * sref[:, None])


def run_coin(slices, coin, rng):
    imp = implied_grid(slices, coin)
    S = spot_daily()[coin]
    S = S.reindex(pd.date_range(S.index.min(), S.index.max(), freq="D")).interpolate(limit=2)
    dates, paths = [], []
    for d in imp.index:
        p = S.loc[d:d + pd.Timedelta(days=H)]
        if len(p) == H + 1 and p.notna().all():
            dates.append(d)
            paths.append(np.log(p.values / p.values[0]))
    imp = imp.loc[dates]
    lS = np.array(paths)
    sref = imp.atm.values
    sig_imp = imp[[f"x{x}" for x in X_GRID]].values
    lK = X_GRID[None, :] * sref[:, None] * np.sqrt(TAU)
    pnl_imp = hedged_pnl(lS, lK, sig_imp, sref)                 # (P, X)
    # P&L on the multiplier grid for break-even
    pnl_m = np.stack([hedged_pnl(lS, lK, m * sref[:, None] * np.ones_like(sig_imp), sref) for m in M_GRID], axis=2)
    return imp, lS, pnl_imp, pnl_m


def breakeven(pnl_m_mean):
    """First upward zero crossing of mean P&L along the multiplier axis."""
    out = np.full(pnl_m_mean.shape[0], np.nan)
    for i, f in enumerate(pnl_m_mean):
        j = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
        if len(j):
            j = j[0]
            out[i] = M_GRID[j] + (M_GRID[j + 1] - M_GRID[j]) * (-f[j]) / (f[j + 1] - f[j])
    return out


def summarise(imp, pnl_imp, pnl_m, mask, rng, B=500, block=30):
    idx = np.where(mask)[0]
    P = len(idx)
    mimp = (imp[[f"x{x}" for x in X_GRID]].values / imp.atm.values[:, None])[idx]
    pi, pm = pnl_imp[idx], pnl_m[idx]
    est = dict(m_imp=mimp.mean(0), pnl=pi.mean(0), m_be=breakeven(pm.mean(0)))
    bi = block_boot_idx(P, min(block, P), B, rng)
    boot_pnl = np.stack([pi[b].mean(0) for b in bi])
    boot_be = np.stack([breakeven(pm[b].mean(0)) for b in bi])
    boot_mimp = np.stack([mimp[b].mean(0) for b in bi])
    rows = []
    for j, x in enumerate(X_GRID):
        rows.append(dict(x=x, n=P, m_imp=est["m_imp"][j], m_imp_lo=np.nanpercentile(boot_mimp[:, j], 2.5),
                         m_imp_hi=np.nanpercentile(boot_mimp[:, j], 97.5),
                         m_be=est["m_be"][j], m_be_lo=np.nanpercentile(boot_be[:, j], 2.5),
                         m_be_hi=np.nanpercentile(boot_be[:, j], 97.5),
                         pnl=est["pnl"][j], pnl_lo=np.percentile(boot_pnl[:, j], 2.5),
                         pnl_hi=np.percentile(boot_pnl[:, j], 97.5),
                         p_pnl_le0=float(np.mean(boot_pnl[:, j] - est["pnl"][j] + 0 >= est["pnl"][j]))))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(14)
    slices = pd.read_csv(RES / "svi_slices.csv.gz")
    allrows, path_rows = [], []
    for coin in COINS:
        imp, lS, pnl_imp, pnl_m = run_coin(slices, coin, rng)
        dts = imp.index
        y = dts.year.values
        samples = {"all": np.ones(len(dts), bool),
                   "pre-ETF": dts < ETF_DATE, "post-ETF": dts >= ETF_DATE}
        for yr in sorted(set(y)):
            samples[str(yr)] = y == yr
        skew = imp[f"x{X_GRID[-4]}"].values - imp[f"x{X_GRID[3]}"].values   # +1.25 minus -1.25
        samples["put skew at t"] = skew < 0
        samples["call skew at t"] = skew >= 0
        for name, (a, b) in STRESS.items():
            samples[name] = (dts >= a) & (dts <= b)
        for name, m in samples.items():
            if m.sum() < 20:
                continue
            s = summarise(imp, pnl_imp, pnl_m, m, rng)
            s["coin"], s["sample"] = coin, name
            allrows.append(s)
        pr = pd.DataFrame(pnl_imp, index=dts, columns=[f"x{x}" for x in X_GRID])
        pr["coin"] = coin
        path_rows.append(pr)
    out = pd.concat(allrows, ignore_index=True)
    out.to_csv(RES / "smile_premium.csv", index=False, float_format="%.4f")
    pd.concat(path_rows).to_csv(RES / "hedged_pnl_paths.csv.gz", float_format="%.5f")
    print(out[out["sample"].isin(["all", "put skew at t", "call skew at t"])]
          [["coin", "sample", "x", "n", "m_imp", "m_be", "m_be_lo", "m_be_hi", "pnl", "pnl_lo", "pnl_hi"]].round(3).to_string())


if __name__ == "__main__":
    main()
