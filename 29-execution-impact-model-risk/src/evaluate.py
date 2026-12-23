"""Summaries, confidence intervals and hypothesis tests from the walk-forward output.

Inference: coin-years are the resampling unit (cluster bootstrap, 5,000 draws) for anything pooled
across coins; day-level loss differentials are used within a coin (sampled days are six days apart,
so they are treated as independent; a block bootstrap of 5 sampled days gives the same answers).
Holm's step-down correction is applied across the six coins inside each hypothesis family.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import data as D

RNG = np.random.default_rng(2029)
B = 5000
HEAD_N, HEAD_PI = 60, 0.10
FEE_BPS = 10.0                     # Binance spot taker fee, standard tier (schedule-independent)


def cluster_ci(df, value, group=("coin", "year"), stat=np.mean, alpha=0.05):
    g = df.groupby(list(group))[value].mean()
    vals = g.to_numpy()
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    bs = np.array([stat(RNG.choice(vals, len(vals))) for _ in range(B)])
    return float(stat(vals)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def long_days(w):
    """Wide per-day table (sse1_<model>, sst1, sse60_<model>, sst60) -> one row per day and model."""
    models = sorted({c.split("_", 1)[1] for c in w.columns if c.startswith("sse1_")})
    rows = []
    for m in models:
        rows.append(pd.DataFrame({"coin": w.coin, "year": w.year, "day": w.day, "model": m,
                                  "sse_1": w[f"sse1_{m}"], "sst_1": w.sst1, "sse_60": w[f"sse60_{m}"], "sst_60": w.sst60}))
    return pd.concat(rows, ignore_index=True)


def day_test(days, a, b, blk=60):
    """One-sided test that model b has lower day-level SSE than model a, per coin.
    Loss differential per day = (sse_a - sse_b) / mean sst of that coin-year (scale free)."""
    rows = []
    for coin, g in days.groupby("coin"):
        pa = g[g.model == a].set_index(["year", "day"])
        pb = g[g.model == b].set_index(["year", "day"])
        j = pa.join(pb, lsuffix="_a", rsuffix="_b", how="inner")
        scale = j.groupby(level="year")[f"sst_{blk}_a"].transform("mean")
        d = ((j[f"sse_{blk}_a"] - j[f"sse_{blk}_b"]) / scale).to_numpy()
        d = d[np.isfinite(d)]
        bs = np.array([RNG.choice(d, len(d)).mean() for _ in range(B)])
        # p-value of H0: mean <= 0 via the re-centred bootstrap
        p = float(np.mean(bs - d.mean() >= d.mean()))
        rows.append({"coin": coin, "a": a, "b": b, "block": blk, "mean_gain_r2pts": 100 * d.mean(),
                     "ci_lo": 100 * np.quantile(bs, 0.025), "ci_hi": 100 * np.quantile(bs, 0.975),
                     "n_days": len(d), "p_one_sided": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_one_sided)
    return out


def main():
    R = D.RESULTS
    fit = pd.read_csv(R / "fits_oos_fit.csv")
    for b in (1, 15, 60):
        fit[f"r2_{b}"] = 1 - fit[f"sse_{b}"] / fit[f"sst_{b}"]
    days = long_days(pd.read_csv(R / "fits_oos_days.csv.gz"))
    par = pd.read_csv(R / "fits_params.csv.gz")
    par = par[par.kind.isin(["design", "truth"])]
    ex = pd.read_csv(R / "exec_costs.csv.gz")
    tr = pd.read_csv(R / "exec_timing.csv.gz")
    summary = {}

    # ---------------------------------------------------------------- 1. out-of-sample fit
    rows = []
    for m, g in fit.groupby("model"):
        for b in (1, 15, 60):
            est, lo, hi = cluster_ci(g, f"r2_{b}")
            rows.append({"model": m, "block_min": b, "r2_mean": est, "ci_lo": lo, "ci_hi": hi,
                         "share_coin_years_best": np.nan})
    oos = pd.DataFrame(rows)
    piv = fit.pivot_table(index=["coin", "year"], columns="model", values="r2_60")
    best = piv.idxmax(axis=1).value_counts(normalize=True)
    oos.loc[oos.block_min == 60, "share_coin_years_best"] = oos.loc[oos.block_min == 60, "model"].map(best).fillna(0)
    oos.to_csv(R / "summary_oos_fit.csv", index=False)
    by_coin = fit.groupby(["coin", "model"])[["r2_1", "r2_15", "r2_60"]].mean().reset_index()
    by_coin.to_csv(R / "summary_oos_fit_by_coin.csv", index=False)
    # headline cost model: the best time-consistent (linear, delta = 1) model at the 60-minute horizon that
    # execution cares about; the concave models are reported separately (section 5 of the README)
    lin = oos[(oos.block_min == 60) & oos.model.isin(["AC", "EXP", "POW", "NP"])]
    head_truth = lin.sort_values("r2_mean").model.iloc[-1]
    summary["headline_truth"] = head_truth

    tests = pd.concat([
        day_test(days, "PERM", "AC").assign(hypothesis="H1a temporary impact exists (AC beats PERM)"),
        day_test(days, "AC", "POW").assign(hypothesis="H1 impact decays (POW beats AC)"),
        day_test(days, "EXP", "POW").assign(hypothesis="H1b decay is slower than exponential (POW beats EXP)"),
        day_test(days, "POW", "NLPOW").assign(hypothesis="H2 impact is concave (NLPOW beats POW)"),
        day_test(days, "NLPOW", "NLPOWLT").assign(hypothesis="H3 liquidity time (NLPOWLT beats NLPOW)"),
        day_test(days, "POW", "NP").assign(hypothesis="H1c free kernel beats power law (NP beats POW)"),
    ])
    tests.to_csv(R / "hypothesis_tests_fit.csv", index=False)

    # concavity advantage by aggregation horizon (coin-year clusters)
    rows = []
    pv = {b: fit.pivot_table(index=["coin", "year"], columns="model", values=f"r2_{b}") for b in (1, 15, 60)}
    for b in (1, 15, 60):
        for a, c in [("POW", "NLPOW"), ("AC", "POW"), ("EXP", "POW"), ("PERM", "AC")]:
            d = (pv[b][c] - pv[b][a]).rename("d").reset_index()
            e, lo, hi = cluster_ci(d, "d")
            rows.append({"block_min": b, "comparison": f"{c} - {a}", "r2_gain_pts": 100 * e, "ci_lo": 100 * lo,
                         "ci_hi": 100 * hi, "share_coin_years_positive": float((d.d > 0).mean())})
    pd.DataFrame(rows).to_csv(R / "gain_by_horizon.csv", index=False)

    # Gatheral (2010) no-dynamic-arbitrage condition for power-law decay with power-law impact: delta + beta >= 1
    nl = par[par.model.isin(["NLPOW", "NLPOWLT"])].copy()
    nl["delta_plus_beta"] = nl.delta + nl.beta
    nl["violates"] = nl.delta_plus_beta < 1
    gat = nl.groupby(["kind", "model"]).agg(n=("violates", "size"), share_violating=("violates", "mean"),
                                           median_delta=("delta", "median"), median_beta=("beta", "median"),
                                           median_sum=("delta_plus_beta", "median")).reset_index()
    gat.to_csv(R / "gatheral_condition.csv", index=False)
    summary["gatheral_share_violating_design_NLPOW"] = float(gat.query("kind == 'design' and model == 'NLPOW'").share_violating.iloc[0])

    dsgn = par[par.kind == "design"]
    pq = dsgn.groupby("model")[["tau0", "beta", "delta", "gamma"]].quantile([0.25, 0.5, 0.75]).unstack()
    pq.to_csv(R / "summary_params.csv")

    # ---------------------------------------------------------------- 2. execution
    ex["regret"] = ex.cost_sigma / ex.oracle_sigma - 1
    tw = ex[ex.strategy == "TWAP"][["coin", "year", "N", "pi", "hour", "truth", "cost_sigma"]].rename(columns={"cost_sigma": "twap_sigma"})
    ex = ex.merge(tw, on=["coin", "year", "N", "pi", "hour", "truth"])
    ex["save_vs_twap"] = 1 - ex.cost_sigma / ex.twap_sigma
    ex["cost_bps"] = ex.cost_sigma * ex.sigma_bps
    ex["save_bps"] = (ex.twap_sigma - ex.cost_sigma) * ex.sigma_bps

    h = ex[(ex.N == HEAD_N) & (ex.pi == HEAD_PI)]
    rows = []
    for (s, t), g in h.groupby(["strategy", "truth"]):
        e, lo, hi = cluster_ci(g, "regret")
        rows.append({"strategy": s, "truth": t, "regret_mean": e, "ci_lo": lo, "ci_hi": hi})
    regret = pd.DataFrame(rows)
    regret.to_csv(R / "regret_matrix.csv", index=False)

    # worst case over truths, per coin-year (after averaging over start hours)
    cy = h[h.strategy != "BLOCK"].groupby(["strategy", "truth", "coin", "year"]).regret.mean().reset_index()
    wc = cy.groupby(["strategy", "coin", "year"]).regret.max().reset_index()
    rows = []
    for s, g in wc.groupby("strategy"):
        e, lo, hi = cluster_ci(g, "regret")
        rows.append({"strategy": s, "worst_regret_mean": e, "ci_lo": lo, "ci_hi": hi})
    worst = pd.DataFrame(rows).sort_values("worst_regret_mean")
    worst.to_csv(R / "worst_case_regret.csv", index=False)

    # savings vs TWAP under the headline truth, across horizons and sizes
    rows = []
    for (N, pi, s), g in ex[(ex.truth == head_truth)].groupby(["N", "pi", "strategy"]):
        e, lo, hi = cluster_ci(g, "save_vs_twap")
        eb, lob, hib = cluster_ci(g, "save_bps")
        cb = cluster_ci(g, "cost_bps")[0]
        rows.append({"N": N, "pi": pi, "strategy": s, "save_vs_twap": e, "ci_lo": lo, "ci_hi": hi,
                     "save_bps": eb, "save_bps_lo": lob, "save_bps_hi": hib, "cost_bps": cb})
    sav = pd.DataFrame(rows)
    sav.to_csv(R / "savings_vs_twap.csv", index=False)

    # bps by coin for the headline order
    hc = h[h.truth == head_truth].groupby(["coin", "strategy"])[["cost_bps", "save_bps", "save_vs_twap"]].mean().reset_index()
    hc.to_csv(R / "headline_by_coin.csv", index=False)

    # ---------------------------------------------------------------- 3. timing risk vs impact
    t = tr[(tr.N == HEAD_N) & (tr.pi == HEAD_PI)].groupby("strategy")[["timing_sd_bps", "avg_wait_min"]].mean()
    t["impact_bps"] = h[h.truth == head_truth].groupby("strategy").cost_bps.mean()
    t.to_csv(R / "timing_vs_impact.csv")

    summary.update({
        "headline_order": f"N={HEAD_N} min, participation {HEAD_PI:.0%}",
        "twap_impact_bps_median_coinyear": float(h[(h.truth == head_truth) & (h.strategy == "TWAP")].groupby(["coin", "year"]).cost_bps.mean().median()),
        "fee_bps": FEE_BPS,
    })
    with open(R / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    pd.set_option("display.width", 200)
    print(oos.round(4).to_string(index=False))
    print(pd.read_csv(R / "gain_by_horizon.csv").round(3).to_string(index=False))
    print(gat.round(3).to_string(index=False))
    print(tests[["hypothesis", "coin", "mean_gain_r2pts", "ci_lo", "ci_hi", "p_holm"]].round(4).to_string(index=False))
    print(regret.pivot(index="strategy", columns="truth", values="regret_mean").round(4))
    print(worst.round(4).to_string(index=False))
    print(sav[sav.strategy.isin(["OPT_" + head_truth, "ROBUST", "VWAP", "BLOCK"])].round(4).to_string(index=False))
    print(t.round(3))
    print(summary)


if __name__ == "__main__":
    main()
