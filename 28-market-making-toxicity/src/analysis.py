"""Experiment 3: statistics for H1-H6. Reads results/*.csv written by gradient.py and strategies.py.

Unit of resampling: the sample day (regular days are 27 calendar days apart, Amendment 1). IID bootstrap over
days, 10,000 draws, percentile 95% CIs. Holm across the five pairs within each hypothesis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import BURN_IN_END, MAIN_H, PAIRS, RES, SEED

B = 10_000


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_ratio(num, den, rng, b=B):
    """Bootstrap a ratio of day sums (sum num / sum den). Returns est, lo, hi, two-sided p for 0."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    est = num.sum() / den.sum()
    idx = rng.integers(0, n, (b, n))
    bs = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return est, lo, hi, max(p, 1 / b)


def boot_mean(x, rng, b=B, one_sided=False):
    x = np.asarray(x, float)
    n = len(x)
    bs = x[rng.integers(0, n, (b, n))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # centred bootstrap p-value for H0: mean <= 0 (one-sided) or = 0
    c = bs - x.mean()
    p1 = (c >= x.mean()).mean()
    p = p1 if one_sided else min(1.0, 2 * min(p1, (c <= x.mean()).mean()))
    return x.mean(), lo, hi, max(p, 1 / b)


def load_gradient():
    """Per (pair, date, window, world, depth) sums; the browser export already summed the two sides."""
    g = pd.read_csv(RES / "gradient_days.csv.gz", keep_default_na=False, na_values=[""])
    return g[g.window == "w"]


def gradient_table(g, world="real"):
    """Per pair, depth: fills/hour, half-spread, within-second move, post-fill drift at each horizon,
    adverse selection at MAIN_H, P&L per fill, with day-bootstrap CIs (evaluation days, regular)."""
    rng = np.random.default_rng(SEED)
    x = g[(g.world == world) & (g.dtype == "bps") & (~g.full) & (g.date > BURN_IN_END)]
    d = x.groupby(["pair", "depth", "date"]).sum(numeric_only=True).reset_index()
    rows = []
    for (pair, depth), z in d.groupby(["pair", "depth"]):
        if z.n_fills.sum() < 30:
            continue
        adv = -(z.sum_within + z[f"sum_post{MAIN_H}"])
        e, lo, hi, _ = boot_ratio(adv, z.n_fills, rng, 2000)
        pn = z.sum_hs + z.sum_within + z[f"sum_post{MAIN_H}"]
        pe, plo, phi, pp = boot_ratio(pn, z.n_fills, rng, 2000)
        po = z[f"sum_post{MAIN_H}"]
        de, dlo, dhi, dp = boot_ratio(po, z.n_fills, rng, 2000)
        rows.append(dict(pair=pair, depth=depth, days=len(z), fills=int(z.n_fills.sum()),
                         fills_per_hour=z.n_fills.sum() / z.n_seconds.sum() * 3600 / 2,
                         half_spread=z.sum_hs.sum() / z.n_fills.sum(),
                         within=z.sum_within.sum() / z.n_fills.sum(),
                         adverse=e, adverse_lo=lo, adverse_hi=hi,
                         drift=de, drift_lo=dlo, drift_hi=dhi, drift_p=dp,
                         pnl=pe, pnl_lo=plo, pnl_hi=phi,
                         **{f"post{h}": z[f"sum_post{h}"].sum() / z.n_fills.sum()
                            for h in (1, 5, 10, 30, 60, 300)}))
    return pd.DataFrame(rows)


def h1_slopes(g):
    """H1: slope of adverse selection (60 s) on depth, fill-weighted, per pair; CI by day bootstrap."""
    rng = np.random.default_rng(SEED + 1)
    x = g[(g.world == "real") & (g.dtype == "bps") & (~g.full) & (g.date > BURN_IN_END)]
    d = x.groupby(["pair", "date", "depth"]).sum(numeric_only=True).reset_index()
    d["adv"] = -(d.sum_within + d[f"sum_post{MAIN_H}"])
    rows = []
    for pair, z in d.groupby("pair"):
        dates = z.date.unique()
        piv_a = z.pivot(index="date", columns="depth", values="adv").fillna(0)
        piv_n = z.pivot(index="date", columns="depth", values="n_fills").fillna(0)
        dep = piv_a.columns.to_numpy(float)

        def slope(ia):
            A = piv_a.iloc[ia].sum(axis=0).to_numpy()
            N = piv_n.iloc[ia].sum(axis=0).to_numpy()
            ok = N >= 20
            if ok.sum() < 3:
                return np.nan
            y = A[ok] / N[ok]
            w = N[ok]
            X = np.c_[np.ones(ok.sum()), dep[ok]]
            W = np.sqrt(w)
            b, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
            return b[1]

        n = len(dates)
        est = slope(np.arange(n))
        bs = np.array([slope(rng.integers(0, n, n)) for _ in range(2000)])
        bs = bs[np.isfinite(bs)]
        rows.append(dict(pair=pair, slope=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         p_one_sided=max((bs <= 0).mean(), 1 / len(bs)), days=n))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_one_sided)
    return t


def excess_table(g, b=2000):
    """Post-hoc (not pre-registered; added after the referee review): adverse selection of the real
    tape in excess of the sign-randomised null world at the SAME effective half-spread.

    Real quotes are rounded outward to the tick, null quotes sit at the exact depth, so the nominal
    depth is not a like-for-like axis. For each depth d we interpolate the null curve
    adverse_null(h) (linear in log h, h = null half-spread = d) at the real effective half-spread
    h_real(d). excess = adverse_real - adverse_null(h_real), split into the within-second part and the
    post-fill drift part. Only days on which both worlds were computed enter (matched days). Day
    bootstrap, same resampled days for both worlds. Also returns per pair the fill-weighted slope of
    excess on h_real (H1', is the *informational* toll a gradient?) and the pooled toll at depths <= 4 bps."""
    rng = np.random.default_rng(SEED + 7)
    x = g[(g.dtype == "bps") & (~g.full) & (g.date > BURN_IN_END)]
    d = x.groupby(["pair", "world", "date", "depth"]).sum(numeric_only=True).reset_index()
    d["adv"] = -(d.sum_within + d[f"sum_post{MAIN_H}"])
    d["drf"] = -d[f"sum_post{MAIN_H}"]
    rows, srows = [], []
    for pair, z in d.groupby("pair"):
        tot = z.groupby(["world", "date"]).n_fills.sum().unstack(0).fillna(0)
        if "null" not in tot:
            continue
        days = tot.index[(tot["real"] > 0) & (tot["null"] > 0)]
        z = z[z.date.isin(days)]
        P = {}
        for w in ("real", "null"):
            q = z[z.world == w]
            P[w] = {v: q.pivot(index="date", columns="depth", values=v).reindex(days).fillna(0)
                    for v in ("adv", "drf", "sum_hs", "n_fills")}
        dep = P["real"]["n_fills"].columns.to_numpy(float)

        def curves(ia):
            S = {w: {v: P[w][v].iloc[ia].sum(axis=0).to_numpy() for v in P[w]} for w in P}
            Nr, Nn = S["real"]["n_fills"], S["null"]["n_fills"]
            okn = Nn >= 50
            if okn.sum() < 3:
                return None
            hr = S["real"]["sum_hs"] / np.maximum(Nr, 1)
            ar, dr = S["real"]["adv"] / np.maximum(Nr, 1), S["real"]["drf"] / np.maximum(Nr, 1)
            an, dn = S["null"]["adv"][okn] / Nn[okn], S["null"]["drf"][okn] / Nn[okn]
            ln = np.log(dep[okn])
            lr = np.log(np.clip(hr, dep[okn][0], dep[okn][-1]))
            ex = ar - np.interp(lr, ln, an)
            exd = dr - np.interp(lr, ln, dn)
            inside = (hr >= dep[okn][0]) & (hr <= dep[okn][-1]) & (Nr >= 50)
            return hr, ex, exd, inside, Nr

        n = len(days)
        base = curves(np.arange(n))
        if base is None:
            continue
        hr, ex, exd, inside, Nr = base
        BS = [curves(rng.integers(0, n, n)) for _ in range(b)]
        BS = [c for c in BS if c is not None]
        EX = np.array([c[1] for c in BS])
        EXD = np.array([c[2] for c in BS])

        def stat(c):
            h, e, _, ins, N = c
            m = ins & (N >= 200)
            if m.sum() < 3:
                return np.nan, np.nan
            X = np.c_[np.ones(m.sum()), h[m]]
            W = np.sqrt(N[m])
            bb, *_ = np.linalg.lstsq(X * W[:, None], e[m] * W, rcond=None)
            sh = ins & (dep <= 4)
            toll = np.sum(e[sh] * N[sh]) / np.sum(N[sh]) if sh.any() else np.nan
            return bb[1], toll

        s0 = stat(base)
        sb = np.array([stat(c) for c in BS])
        for j, dd in enumerate(dep):
            if not inside[j]:
                continue
            rows.append(dict(pair=pair, depth=dd, matched_days=n, fills=int(Nr[j]), half_spread=hr[j],
                             excess=ex[j], excess_lo=np.nanpercentile(EX[:, j], 2.5),
                             excess_hi=np.nanpercentile(EX[:, j], 97.5),
                             excess_drift=exd[j], excess_within=ex[j] - exd[j]))
        sl, tl = sb[:, 0][np.isfinite(sb[:, 0])], sb[:, 1][np.isfinite(sb[:, 1])]
        srows.append(dict(pair=pair, matched_days=n, slope=s0[0], slope_lo=np.percentile(sl, 2.5),
                          slope_hi=np.percentile(sl, 97.5),
                          p_slope_two_sided=max(min(1, 2 * min((sl <= 0).mean(), (sl >= 0).mean())), 1 / len(sl)),
                          toll=s0[1], toll_lo=np.percentile(tl, 2.5), toll_hi=np.percentile(tl, 97.5),
                          p_toll=max((tl <= 0).mean(), 1 / len(tl))))
    e, s = pd.DataFrame(rows), pd.DataFrame(srows)
    if len(s):
        s["p_slope_holm"] = holm(s.p_slope_two_sided)
        s["p_toll_holm"] = holm(s.p_toll)
    return e, s


def h2_drift(tab):
    """H2: post-fill drift at 60 s, at the depth with most fills >= 1 tick... reported at every depth;
    the test uses the fill-weighted pooled drift across depths <= 8 bps."""
    return tab


def strategy_tables():
    s = pd.read_csv(RES / "strategy_days.csv")
    s = s[~s.full]
    rows = []
    rng = np.random.default_rng(SEED + 2)
    for (pair, strat, fee), z in s.groupby(["pair", "strategy", "fee"]):
        e, lo, hi, p = boot_mean(z.pnl, rng, 4000)
        rows.append(dict(pair=pair, strategy=strat, fee=fee, days=len(z), mean_pnl=e, lo=lo, hi=hi, p=p,
                         fills_per_day=z.n_fills.mean(), mean_abs_q=z.mean_abs_q.mean(),
                         pnl_per_fill=z.pnl.sum() / max(z.n_fills.sum(), 1),
                         hs_per_fill=z.sum_hs.sum() / max(z.n_fills.sum(), 1),
                         adverse_per_fill=-(z.sum_within + z.sum_post60).sum() / max(z.n_fills.sum(), 1),
                         quote_frac=(z.quote_frac_bid.mean() + z.quote_frac_ask.mean()) / 2))
    return pd.DataFrame(rows)


def paired(s, a, b, fee, one_sided=True):
    rng = np.random.default_rng(SEED + 3)
    rows = []
    for pair in PAIRS:
        x = s[(s.pair == pair) & (s.fee == fee)]
        pa = x[x.strategy == a].set_index("date").pnl
        pb = x[x.strategy == b].set_index("date").pnl
        dd = (pa - pb).dropna()
        if len(dd) < 5:
            continue
        e, lo, hi, p = boot_mean(dd, rng, 4000, one_sided=one_sided)
        rows.append(dict(pair=pair, a=a, b=b, fee=fee, days=len(dd), diff=e, lo=lo, hi=hi, p=p,
                         win_rate=(dd > 0).mean()))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t.p)
    return t


def main():
    g = load_gradient()
    tab = gradient_table(g)
    tab.to_csv(RES / "gradient_table.csv", index=False)
    gradient_table(g, "null").to_csv(RES / "gradient_table_null.csv", index=False)
    h1_slopes(g).to_csv(RES / "h1_slopes.csv", index=False)
    ex, exs = excess_table(g)
    ex.to_csv(RES / "excess_table.csv", index=False)
    exs.to_csv(RES / "excess_summary.csv", index=False)
    if (RES / "strategy_days.csv").exists():
        st = strategy_tables()
        st.to_csv(RES / "strategy_summary.csv", index=False)
        s = pd.read_csv(RES / "strategy_days.csv")
        s = s[~s.full]
        tests = pd.concat([paired(s, "TA", "GLFT", f) for f in (0.0, 1.0, 2.0)] +
                          [paired(s, "TA", "FIX", 0.0), paired(s, "GLFT", "GLFT-ns", 0.0, False),
                           paired(s, "TA", "TA-ns", 0.0, False)], ignore_index=True)
        tests.to_csv(RES / "strategy_tests.csv", index=False)
        hypotheses()


def hypotheses():
    """One row per (hypothesis, pair): estimate, CI, raw p, Holm p within the hypothesis."""
    rng = np.random.default_rng(SEED + 10)
    g = load_gradient()
    rows = []
    # H1 slopes
    h1 = h1_slopes(g)
    for _, r in h1.iterrows():
        rows.append(dict(h="H1", pair=r.pair, stat="slope of 60s adverse selection on depth (bps per bp)",
                         est=r.slope, lo=r.lo, hi=r.hi, p=r.p_one_sided))
    # H2 post-fill drift, pooled over depths <= 8 bps (fill-weighted), real vs zero
    x = g[(g.dtype == "bps") & (~g.full) & (g.date > BURN_IN_END) & (g.depth <= 8)]
    for pair in PAIRS:
        for world in ("real", "null"):
            z = x[(x.pair == pair) & (x.world == world)].groupby("date").sum(numeric_only=True)
            if len(z) < 5:
                continue
            e, lo, hi, p = boot_ratio(-z[f"sum_post{MAIN_H}"], z.n_fills, rng, 4000)
            rows.append(dict(h="H2" if world == "real" else "H2-null", pair=pair,
                             stat="adverse post-fill drift 60 s (bps per fill, depths<=8)", est=e, lo=lo, hi=hi, p=p))
    s = pd.read_csv(RES / "strategy_days.csv")
    s = s[~s.full]
    # H3 GLFT gross markout P&L per fill at 60 s
    for pair in PAIRS:
        z = s[(s.pair == pair) & (s.strategy == "GLFT") & (s.fee == 0.0)]
        if len(z) < 5:
            continue
        num = z.sum_hs + z.sum_within + z.sum_post60
        e, lo, hi, p2 = boot_ratio(num, z.n_fills.clip(lower=1), rng, 4000)
        rows.append(dict(h="H3", pair=pair, stat="GLFT gross P&L per fill, 60 s markout (bps)", est=e, lo=lo, hi=hi,
                         p=p2 / 2 if e < 0 else 1 - p2 / 2))
    # H4 TA - GLFT at fee 0
    t = paired(s, "TA", "GLFT", 0.0)
    for _, r in t.iterrows():
        rows.append(dict(h="H4", pair=r.pair, stat="TA minus GLFT, mean P&L per session (bps of a lot), fee 0",
                         est=r["diff"], lo=r.lo, hi=r.hi, p=r.p))
    # H5 best strategy at 10 bp fee
    for pair in PAIRS:
        best = None
        for st in ("FIX", "GLFT", "GLFT-ns", "TA", "TA-ns"):
            z = s[(s.pair == pair) & (s.strategy == st) & (s.fee == 10.0)]
            if len(z) < 5:
                continue
            e, lo, hi, p = boot_mean(z.pnl, rng, 4000, one_sided=True)
            if best is None or e > best[1]:
                best = (st, e, lo, hi, p)
        if best:
            rows.append(dict(h="H5", pair=pair, stat=f"best mean P&L per session at 10 bp fee ({best[0]})",
                             est=best[1], lo=best[2], hi=best[3], p=best[4]))
    # H6 stress vs regular, adverse selection in sigma units at a 1-sigma quote (permutation test)
    for zdep, hname in ((1.0, "H6"), (0.5, "H6r")):
        zz = g[(g.dtype == "z") & (g.world == "real") & (g.depth == zdep) & (g.date > BURN_IN_END)]
        zz = zz.groupby(["pair", "date", "full"]).sum(numeric_only=True).reset_index()
        for pair in PAIRS:
            q = zz[(zz.pair == pair) & (zz.n_fills > 20)]
            v = (q.sum_adv60_over_sig / q.n_sig.where(q.n_sig > 0)).to_numpy()
            lab = q.full.to_numpy().astype(bool)
            ok = np.isfinite(v)
            v, lab = v[ok], lab[ok]
            if lab.sum() < 3:
                continue
            obs = v[lab].mean() - v[~lab].mean()
            perm = np.array([(lambda L: v[L].mean() - v[~L].mean())(rng.permutation(lab)) for _ in range(10000)])
            bs = np.array([rng.choice(v[lab], lab.sum()).mean() - rng.choice(v[~lab], (~lab).sum()).mean()
                           for _ in range(4000)])
            rows.append(dict(h=hname, pair=pair,
                             stat=f"stress minus regular, adverse/σ(1 min) at a {zdep:g}σ quote"
                                  + (" (robustness)" if hname != "H6" else ""),
                             est=obs, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             p=max((perm >= obs).mean(), 1e-4),
                             p_two=max(2 * min((perm >= obs).mean(), (perm <= obs).mean()), 1e-4),
                             n_stress=int(lab.sum()), n_regular=int((~lab).sum())))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for h, z in out.groupby("h"):
        out.loc[z.index, "p_holm"] = holm(z.p.to_numpy())
    out.to_csv(RES / "hypotheses.csv", index=False)
    return out


if __name__ == "__main__":
    main()
