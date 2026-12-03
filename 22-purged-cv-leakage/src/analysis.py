"""Turn the run files into the paper's tables and hypothesis tests.

Inputs : results/runs_main.csv, runs_null.csv, runs_embargo.csv, runs_fastfeat.csv, holdout_preds_main.parquet
Outputs: results/ladder.csv, decomposition.csv, selection.csv, null_ladder.csv, embargo_curve.csv,
         fast_ablation.csv, neff_check.csv, strategy.csv, hypotheses.csv, stress.csv, holdout_ci.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from data import load_returns
from models import MID
from panel import ORIGINS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LADDER = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "cpcv", "walkforward", "holdout"]
STEPS = [("shuffled", "date_shuffled", "cross-asset same-date"),
         ("date_shuffled", "blocked", "temporal neighbours (shuffling dates)"),
         ("blocked", "purged", "boundary label overlap (purging)"),
         ("purged", "embargoed", "embargo (21 days)"),
         ("embargoed", "walkforward", "training on the future"),
         ("walkforward", "holdout", "out-of-time drift")]
P = 11  # number of features


def mid(df):
    return df[df.cfg == df.family.map(MID)]


def tci(x):
    """Mean and 95% t-interval across origins (the unit of independent-ish replication)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m, s = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = stats.t.ppf(0.975, len(x) - 1)
    return m, m - q * s, m + q * s


def paired_p(x, alternative="greater"):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return stats.ttest_1samp(x, 0.0, alternative=alternative).pvalue


def signflip_p(x):
    """Exact one-sided sign-flip permutation p-value of the mean (2^n flips)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    flips = np.array([[1 if (i >> j) & 1 else -1 for j in range(n)] for i in range(2 ** n)])
    return float(np.mean(flips @ x >= x.sum() - 1e-12))


def ladder(runs, metric="ic"):
    w = mid(runs).pivot_table(index=["kind", "h", "family", "origin"], columns="scheme", values=metric)
    w = w[[c for c in LADDER if c in w.columns]]
    g = w.groupby(level=["kind", "h", "family"]).mean()
    return w, g


def decomposition(w):
    rows = []
    for (kind, h, fam), sub in w.groupby(level=["kind", "h", "family"]):
        tot = sub["shuffled"] - sub["holdout"]
        for a, b, name in STEPS:
            d = sub[a] - sub[b]
            m, lo, hi = tci(d)
            rows.append(dict(kind=kind, h=h, family=fam, step=name, frm=a, to=b, mean=m, lo=lo, hi=hi,
                             share_of_total=m / tot.mean() if tot.mean() != 0 else np.nan,
                             n_pos=int((d > 0).sum()), n=int(d.notna().sum())))
    return pd.DataFrame(rows)


def selection(runs):
    """Within each origin x task, every scheme picks the config with the best CV score among the 9
    (3 families x 3 capacities) and among the 3 capacities of each family. Regret = best holdout
    score available minus the holdout score of the pick."""
    sch = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward"]
    out = []
    for (o, kind, h), g in runs.groupby(["origin", "kind", "h"]):
        ho = g[g.scheme == "holdout"].set_index(["family", "cfg"])["ic"]
        for pool in ["all"] + sorted(g.family.unique()):
            gg = g if pool == "all" else g[g.family == pool]
            hop = ho if pool == "all" else ho.loc[[pool]]
            for s in sch:
                cv = gg[gg.scheme == s].set_index(["family", "cfg"])["ic"]
                pick = cv.idxmax()
                out.append(dict(origin=o, kind=kind, h=h, pool=pool, scheme=s, pick_family=pick[0], pick_cfg=pick[1],
                                cv_ic=cv.max(), ho_ic=hop.loc[pick], best_ho=hop.max(), regret=hop.max() - hop.loc[pick],
                                promise_gap=cv.max() - hop.loc[pick]))
    return pd.DataFrame(out)


def neff_check(runs):
    """Theory for the linear model: under row-shuffled CV a test row's label is (almost) in the
    training set, so the score is an in-sample score. In-sample R^2 of a p-feature regression on
    N_eff effective observations is inflated by about p / N_eff, with N_eff = T * m_eff / h
    (T dates, h-day overlapping labels, m_eff effective independent currencies). Compare the
    predicted inflation with the measured shuffled-minus-purged R^2 gap of ridge (alpha=1)."""
    R = load_returns().dropna()
    ev = np.linalg.eigvalsh(np.corrcoef(R.values.T))
    m_eff = ev.sum() ** 2 / (ev ** 2).sum()          # participation ratio
    r = runs[(runs.family == "ridge") & (runs.cfg == 0) & (runs.kind == "ret")]
    w = r.pivot_table(index=["origin", "h", "n_dev"], columns="scheme", values="r2").reset_index()
    T = w.n_dev / 27.0
    w["m_eff"] = m_eff
    w["pred_inflation"] = P * w.h / (T * m_eff)
    w["meas_inflation"] = w.shuffled - w.purged
    return w[["origin", "h", "n_dev", "m_eff", "pred_inflation", "meas_inflation"]]


def holdout_ci(preds, block=63, B=500):
    """Moving-block bootstrap (over dates) CI of each holdout IC, middle capacity. Ranks are taken
    once on the full holdout (a rank-IC approximation that keeps the bootstrap fast)."""
    from scipy.stats import rankdata
    rows = []
    rng = np.random.default_rng(7)
    for key, g in preds.groupby(["origin", "kind", "h", "family", "cfg"]):
        if g.cfg.iloc[0] != MID[g.family.iloc[0]]:
            continue
        g = g.sort_values("date")
        rp, ry = rankdata(g.pred), rankdata(g.y)
        codes, first = np.unique(g.date.to_numpy(), return_index=True)
        ends = np.append(first[1:], len(g))
        nd = len(codes)
        nb = int(np.ceil(nd / block))
        vals = np.empty(B)
        for i in range(B):
            starts = rng.integers(0, nd - block, nb)
            days = (starts[:, None] + np.arange(block)[None, :]).ravel()
            idx = np.concatenate([np.arange(first[d], ends[d]) for d in days])
            vals[i] = np.corrcoef(rp[idx], ry[idx])[0, 1]
        rows.append(dict(zip(["origin", "kind", "h", "family", "cfg"], key), ic=np.corrcoef(rp, ry)[0, 1],
                         lo=np.quantile(vals, 0.025), hi=np.quantile(vals, 0.975)))
    return pd.DataFrame(rows)


def strategy_table(runs):
    r = mid(runs[(runs.kind == "ret") & (runs.family != "knn")])
    t = r.pivot_table(index=["h", "family", "origin"], columns="scheme", values="sr_net")
    rows = []
    for (h, fam), sub in t.groupby(level=["h", "family"]):
        for s in ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward", "holdout"]:
            m, lo, hi = tci(sub[s])
            rows.append(dict(h=h, family=fam, scheme=s, sr_net=m, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def per_origin_bias(runs):
    """Optimism of each CV scheme relative to the next-3-years holdout, by origin: the 2007 origin's
    holdout is 2008-2010 (GFC), the 2019 origin's is 2020-2022 (Covid crash, 2022 dollar surge)."""
    w = mid(runs).pivot_table(index=["origin", "kind"], columns="scheme", values="ic", aggfunc="mean")
    for s in ["shuffled", "purged", "embargoed", "cpcv", "walkforward"]:
        w[f"bias_{s}"] = w[s] - w["holdout"]
    return w[[c for c in w.columns if c.startswith("bias_")] + ["holdout"]].reset_index()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tost_p(x, margin):
    """Two one-sided tests: p-value for |mean| < margin (equivalence)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    p1 = stats.ttest_1samp(x, -margin, alternative="greater").pvalue
    p2 = stats.ttest_1samp(x, margin, alternative="less").pvalue
    return max(p1, p2)


def hypotheses(main, sel, null=None):
    """Confirmatory family (written before the runs). Unit of replication: the 6 origins (each
    value is an average over families and horizons within an origin). p: one-sided paired t,
    with the exact sign-flip p (smallest possible 1/64) alongside; Holm over the family."""
    w = mid(main).pivot_table(index=["origin", "kind", "h", "family"], columns="scheme", values="ic").reset_index()
    ret, vol = w[w.kind == "ret"], w[w.kind == "vol"]
    by = lambda d, expr: d.assign(v=expr(d)).groupby("origin").v.mean()
    H = []
    x = by(ret[ret.h >= 5], lambda d: d.shuffled - d.purged)
    H.append(("H1", "Row-shuffled k-fold overstates return-forecast IC vs purged k-fold (h>=5)", x, "greater", None))
    x = by(ret[ret.h == 1], lambda d: d.shuffled - d.date_shuffled)
    H.append(("H2", "In a panel, row shuffling leaks across currencies even with 1-day labels", x, "greater", None))
    x = by(w[~((w.kind == "ret") & (w.h == 63))], lambda d: d.blocked - d.purged)
    H.append(("H3", "Once folds are contiguous, purging changes IC by less than 0.01 (equivalence; all tasks except ret h=63)", x, "tost", 0.01))
    x = by(vol, lambda d: d.embargoed - d.walkforward)
    H.append(("H4", "For the persistent target (vol), purged+embargoed k-fold scores above walk-forward", x, "greater", None))
    s = sel[sel.pool == "all"]
    x = s[s.scheme == "shuffled"].groupby("origin").regret.mean() - s[s.scheme == "walkforward"].groupby("origin").regret.mean()
    H.append(("H5", "Selecting models with row-shuffled CV costs more holdout IC (regret) than walk-forward", x, "greater", None))
    rows = []
    for name, text, x, alt, margin in H:
        m, lo, hi = tci(x)
        p = tost_p(x, margin) if alt == "tost" else paired_p(x, alt)
        sf = np.nan if alt == "tost" else signflip_p(x)
        rows.append(dict(id=name, hypothesis=text, mean=m, lo=lo, hi=hi, n_origins=len(x),
                         n_positive=int((x > 0).sum()), p=p, p_signflip=sf))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def null_ladder(null):
    """Null world: no time-series predictability exists, so the null holdout is the true skill.
    Bias of each scheme = scheme IC - holdout IC, averaged over 4 null worlds."""
    w = null.pivot_table(index=["world", "kind", "h", "family"], columns="scheme", values="ic")
    w = w[[c for c in LADDER if c in w.columns]]
    rows = []
    for (kind, h, fam), sub in w.groupby(level=["kind", "h", "family"]):
        for s in LADDER:
            d = sub[s] - sub["holdout"]
            rows.append(dict(kind=kind, h=h, family=fam, scheme=s, ic=sub[s].mean(), bias=d.mean(),
                             bias_sd=d.std(ddof=1), n=len(d)))
    return pd.DataFrame(rows)


def embargo_curve(main, emb):
    base = mid(main)
    e21 = base[base.scheme == "embargoed"].assign(embargo=21)
    e = pd.concat([emb, e21[e21.kind.isin(emb.kind.unique())]])
    e = e.merge(base[base.scheme == "walkforward"][["origin", "kind", "h", "family", "ic"]].rename(columns={"ic": "ic_wf"}),
                on=["origin", "kind", "h", "family"])
    e = e.merge(base[base.scheme == "holdout"][["origin", "kind", "h", "family", "ic"]].rename(columns={"ic": "ic_ho"}),
                on=["origin", "kind", "h", "family"])
    e = e[e.h.isin([5, 21, 63])]
    e = e[[(k, h) in {("ret", 5), ("ret", 21), ("vol", 21), ("vol", 63)} for k, h in zip(e.kind, e.h)]]
    g = e.assign(minus_wf=e.ic - e.ic_wf, minus_ho=e.ic - e.ic_ho).groupby(["kind", "h", "family", "embargo"])
    return g[["ic", "minus_wf", "minus_ho"]].mean().reset_index()


def fast_ablation(main, fast):
    a = mid(main)[["origin", "kind", "h", "family", "scheme", "ic"]].assign(features="all 11")
    b = fast[["origin", "kind", "h", "family", "scheme", "ic"]].assign(features="fast 6")
    ho_b = None
    both = pd.concat([a, b])
    w = both.pivot_table(index=["features", "kind", "h", "family", "origin"], columns="scheme", values="ic")
    w["shuffled_minus_purged"] = w.shuffled - w.purged
    w["embargoed_minus_wf"] = w.embargoed - w.walkforward
    return w.groupby(level=["features", "kind", "h"])[["shuffled_minus_purged", "embargoed_minus_wf"]].mean().reset_index()


if __name__ == "__main__":
    main = pd.read_csv(RES / "runs_main.csv")
    w, g = ladder(main)
    g.round(4).to_csv(RES / "ladder.csv")
    w2, g2 = ladder(main, "r2")
    g2.round(4).to_csv(RES / "ladder_r2.csv")
    dec = decomposition(w)
    dec.round(4).to_csv(RES / "decomposition.csv", index=False)
    sel = selection(main)
    sel.round(4).to_csv(RES / "selection.csv", index=False)
    print(g.round(3).to_string())
    print(dec[dec.family == "rf"].round(3).to_string())
    s = sel[sel.pool == "all"].groupby(["kind", "scheme"]).agg(regret=("regret", "mean"), gap=("promise_gap", "mean"),
                                                              knn_or_rf_flex=("pick_cfg", lambda x: (x == 0).mean()))
    print(s.round(3))
    nf = neff_check(main)
    nf.round(4).to_csv(RES / "neff_check.csv", index=False)
    print(nf.groupby("h")[["pred_inflation", "meas_inflation"]].mean().round(4))
    st = strategy_table(main)
    st.round(3).to_csv(RES / "strategy.csv", index=False)
    print(st.pivot_table(index=["h", "family"], columns="scheme", values="sr_net").round(2))
    pob = per_origin_bias(main)
    pob.round(4).to_csv(RES / "stress.csv", index=False)
    print(pob.round(3).to_string())
    hy = hypotheses(main, sel)
    hy.round(5).to_csv(RES / "hypotheses.csv", index=False)
    print(hy.round(4).to_string())
    preds = pd.read_parquet(RES / "holdout_preds_main.parquet")
    hc = holdout_ci(preds)
    hc.round(4).to_csv(RES / "holdout_ci.csv", index=False)
    if (RES / "runs_null.csv").exists():
        nl = null_ladder(pd.read_csv(RES / "runs_null.csv"))
        nl.round(4).to_csv(RES / "null_ladder.csv", index=False)
        print(nl.pivot_table(index=["kind", "h", "family"], columns="scheme", values="bias").round(3))
    if (RES / "runs_embargo.csv").exists():
        ec = embargo_curve(main, pd.read_csv(RES / "runs_embargo.csv"))
        ec.round(4).to_csv(RES / "embargo_curve.csv", index=False)
        print(ec.pivot_table(index=["kind", "h", "family"], columns="embargo", values="minus_wf").round(3))
    if (RES / "runs_fast.csv").exists():
        fa = fast_ablation(main, pd.read_csv(RES / "runs_fast.csv"))
        fa.round(4).to_csv(RES / "fast_ablation.csv", index=False)
        print(fa.round(3).to_string())
