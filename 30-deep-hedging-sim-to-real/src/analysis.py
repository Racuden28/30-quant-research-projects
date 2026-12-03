"""Statistics on the walk-forward results: headline table, sim-to-real gap, decades, stress windows,
ETF transfer, seeds and ablations. Reads results/real_pnl_*.csv.gz and results/inworld_summary.csv.

All confidence intervals are moving-block bootstraps over options in date order (blocks of 126
consecutive sale dates, 2,000 resamples), paired across policies. CVaR is the mean of the worst 5%
of losses (loss = -P&L, in vol points).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ALPHA, EVAL_COSTS, ETFS, RES, block_indices, cvar, holm

B = 2000
SEED = 30
WORLDS = ["gbm", "gjr", "hist"]
BENCH = "best@hist"  # the practitioner's benchmark: best classical rule tuned on the real past

STRESS = {
    "Sep-Nov 1987": ("1987-09-01", "1987-11-30"),
    "Sep-Dec 2008": ("2008-09-01", "2008-12-31"),
    "Feb-Apr 2020": ("2020-02-01", "2020-04-30"),
    "Jan-Oct 2022": ("2022-01-01", "2022-10-31"),
}


def cvar_vec(L: np.ndarray, alpha=ALPHA) -> np.ndarray:
    """CVaR of each row of a (B, n) loss matrix."""
    k = max(1, int(round((1 - alpha) * L.shape[1])))
    return -np.sort(-L, axis=1)[:, :k].mean(1)


def paired_test(a: np.ndarray, b: np.ndarray, boots: np.ndarray) -> dict:
    """CVaR(-a) - CVaR(-b) (negative = a is better), block-bootstrap CI and two-sided p-value."""
    d0 = cvar(-a) - cvar(-b)
    da = cvar_vec(-a[boots]) - cvar_vec(-b[boots])
    lo, hi = np.percentile(da, [2.5, 97.5])
    p = max(np.mean(np.abs(da - da.mean()) >= abs(d0)), 1 / B)
    rel = d0 / cvar(-b)
    s0 = a.std() / b.std() - 1
    return dict(diff=d0, lo=lo, hi=hi, p=p, rel=rel, std_ratio_minus1=s0)


def summarise(df: pd.DataFrame, policies) -> pd.DataFrame:
    rows = []
    for k in EVAL_COSTS:
        x = df[df.kappa == k]
        for p in policies:
            v = x[p].to_numpy()
            rows.append(dict(kappa=k, policy=p, n=len(v), cvar=cvar(-v), std=v.std(), mean=v.mean(),
                             q01=np.quantile(v, 0.01)))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    spx = pd.read_csv(RES / "real_pnl_spx.csv.gz", parse_dates=["date"])
    etf = pd.read_csv(RES / "real_pnl_etf.csv.gz", parse_dates=["date"])
    inw = pd.read_csv(RES / "inworld_summary.csv")
    hs = pd.read_csv(RES / "real_hindsight_spx.csv.gz", parse_dates=["date"])
    spx = spx.merge(hs[["kappa", "date", "hindsight"]], on=["kappa", "date"], how="left")
    assert spx.hindsight.notna().all()
    pols = [c for c in spx.columns if c not in ("asset", "fold", "kappa", "date")]

    # ---- 1. headline: every policy on real S&P 500 options, 1950-2026 --------------------------
    summ = summarise(spx, pols)
    summ.to_csv(RES / "real_summary_spx.csv", index=False, float_format="%.4f")

    tests = []
    boots_by_k = {}
    for k in EVAL_COSTS:
        x = spx[spx.kappa == k].sort_values("date")
        n = len(x)
        boots = np.stack([block_indices(n, rng) for _ in range(B)])
        boots_by_k[k] = (x, boots)
        for w in WORLDS:
            for cand, base, family in [(f"deep@{w}", BENCH, "primary"), (f"deep@{w}", f"best@{w}", "own_world"),
                                       (f"deep@{w}", "bs_daily", "vs_bs"), (f"linear@{w}", BENCH, "linear"),
                                       (f"deep@{w}", f"linear@{w}", "depth"),
                                       (f"deep@{w}", "hindsight", "vs_hindsight"),
                                       (f"linear@{w}", "hindsight", "vs_hindsight_linear")]:
                r = paired_test(x[cand].to_numpy(), x[base].to_numpy(), boots)
                tests.append(dict(kappa=k, policy=cand, baseline=base, family=family, **r))
        for cand in [BENCH, "best@gjr", "best@gbm", "leland", "weekly"]:
            r = paired_test(x[cand].to_numpy(), x["bs_daily"].to_numpy(), boots)
            tests.append(dict(kappa=k, policy=cand, baseline="bs_daily", family="classical", **r))
        for abl in ["mlp_novol@gjr", "mlp_novol@hist", "mlp_nomem@gjr", "mlp_nomem@hist", "mlp_s0@hist",
                    "mlp_s0@gjr"]:
            w = abl.split("@")[1]
            r = paired_test(x[abl].to_numpy(), x[f"mlp_s0@{w}"].to_numpy(), boots) if "s0" not in abl else \
                paired_test(x[abl].to_numpy(), x[BENCH].to_numpy(), boots)
            tests.append(dict(kappa=k, policy=abl, baseline=f"mlp_s0@{w}" if "s0" not in abl else BENCH,
                              family="ablation", **r))
        r = paired_test(x["mlp_drift@hist_drift"].to_numpy(), x["mlp_s0@hist"].to_numpy(), boots)
        tests.append(dict(kappa=k, policy="mlp_drift@hist_drift", baseline="mlp_s0@hist", family="ablation", **r))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = np.nan
    for fam, g in tests.groupby("family"):
        tests.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    tests.to_csv(RES / "tests_spx.csv", index=False, float_format="%.4f")

    # ---- 2. sim-to-real gap: in-world gain vs real gain of deep over the world's own best rule ----
    gap = []
    for w in WORLDS:
        for k in EVAL_COSTS:
            g = inw[(inw.world == w) & (inw.kappa == k)]
            iw_deep = g[g.policy == "deep"].set_index("fold").cvar
            iw_best = g[g.policy == "best"].set_index("fold").cvar
            iw_bs = g[g.policy == "bs_daily"].set_index("fold").cvar
            x, boots = boots_by_k[k]
            real = paired_test(x[f"deep@{w}"].to_numpy(), x[f"best@{w}"].to_numpy(), boots)
            realb = paired_test(x[f"deep@{w}"].to_numpy(), x[BENCH].to_numpy(), boots)
            gap.append(dict(world=w, kappa=k,
                            inworld_gain=float(((iw_best - iw_deep) / iw_best).mean()),
                            inworld_gain_volpts=float((iw_best - iw_deep).mean()),
                            inworld_gain_vs_bs=float(((iw_bs - iw_deep) / iw_bs).mean()),
                            inworld_folds_won=int((iw_deep < iw_best).sum()),
                            real_gain=-real["rel"], real_gain_volpts=-real["diff"], real_lo=-real["hi"],
                            real_hi=-real["lo"], real_gain_vs_bench=-realb["rel"],
                            real_gain_vs_bench_volpts=-realb["diff"], real_vs_bench_lo=-realb["hi"],
                            real_vs_bench_hi=-realb["lo"]))
    pd.DataFrame(gap).to_csv(RES / "sim_to_real_gap.csv", index=False, float_format="%.4f")

    # ---- 3. by decade -----------------------------------------------------------------------------
    dec = []
    for (k, f), x in spx.groupby(["kappa", "fold"]):
        row = dict(kappa=k, fold=f, n=len(x))
        for p in ["bs_daily", "leland", BENCH, "hindsight", "deep@gbm", "deep@gjr", "deep@hist", "linear@hist"]:
            row[p] = cvar(-x[p].to_numpy())
        dec.append(row)
    pd.DataFrame(dec).to_csv(RES / "by_decade_spx.csv", index=False, float_format="%.4f")

    # ---- 4. stress windows (descriptive) --------------------------------------------------------
    st = []
    for lab, (a, b) in STRESS.items():
        for k in EVAL_COSTS:
            x = spx[(spx.kappa == k) & (spx.date >= a) & (spx.date <= b)]
            for p in ["bs_daily", "weekly", BENCH, "hindsight", "deep@gbm", "deep@gjr", "deep@hist", "linear@hist"]:
                v = x[p].to_numpy()
                st.append(dict(window=lab, kappa=k, policy=p, n=len(v), mean=v.mean(), std=v.std(),
                               worst=v.min()))
    pd.DataFrame(st).to_csv(RES / "stress_windows.csv", index=False, float_format="%.4f")

    # ---- 5. ETFs: zero-shot transfer of the S&P-trained policies -------------------------------
    et = []
    for (a, k), x in etf.groupby(["asset", "kappa"]):
        x = x.sort_values("date")
        n = len(x)
        boots = np.stack([block_indices(n, rng) for _ in range(B)])
        row = dict(asset=a, kappa=k, n=n, start=x.date.min().date(), **{f"cvar_{p}": cvar(-x[p].to_numpy())
                   for p in ["bs_daily", BENCH, "deep@gbm", "deep@gjr", "deep@hist"]})
        for w in WORLDS:
            r = paired_test(x[f"deep@{w}"].to_numpy(), x[BENCH].to_numpy(), boots)
            row.update({f"d_{w}": r["diff"], f"lo_{w}": r["lo"], f"hi_{w}": r["hi"], f"p_{w}": r["p"]})
        et.append(row)
    et = pd.DataFrame(et)
    for w in WORLDS:
        et[f"p_holm_{w}"] = np.nan
        for k in EVAL_COSTS:
            m = et.kappa == k
            et.loc[m, f"p_holm_{w}"] = holm(et.loc[m, f"p_{w}"].to_numpy())
    et.to_csv(RES / "etf_transfer.csv", index=False, float_format="%.4f")

    # ---- 6. seeds -------------------------------------------------------------------------------
    sd = []
    for k in EVAL_COSTS:
        x = spx[spx.kappa == k]
        for w in WORLDS:
            c = [cvar(-x[f"mlp_s{s}@{w}"].to_numpy()) for s in range(3)]
            sd.append(dict(kappa=k, world=w, seed0=c[0], seed1=c[1], seed2=c[2], ensemble=cvar(-x[f"deep@{w}"].to_numpy()),
                           seed_range=max(c) - min(c)))
    pd.DataFrame(sd).to_csv(RES / "seeds.csv", index=False, float_format="%.4f")

    print(summ[summ.policy.isin(["bs_daily", "weekly", "leland", BENCH, "hindsight", "best@gjr", "deep@gbm", "deep@gjr",
                                 "deep@hist", "linear@hist"])].round(3).to_string())
    print(tests[tests.family.isin(["primary", "own_world", "depth", "vs_hindsight", "vs_hindsight_linear", "ablation"])].round(4).to_string())
    print(pd.DataFrame(gap).round(3).to_string())


if __name__ == "__main__":
    main()
