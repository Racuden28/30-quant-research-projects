"""Experiment 1: the toxicity gradient.

For every sample day, pair and quote depth, post a unit bid and ask every second (independent of
inventory) and record fills, the P&L decomposition at each horizon, the same in a sign-randomised
null world, and fill-level samples used later to train the toxicity model (past days only).
Writes results/gradient_days.csv.gz, results/day_stats.csv and data/fill_samples/{PAIR}.parquet.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from config import DATA, DELTA_GRID_BPS, HORIZONS, PAIRS, RES, SEED
from data import day_keys, load_day, window_slice
from mm import features, hypothetical_fills, null_world, pmap

Z_GRID = [0.5, 1.0, 2.0]            # depths in units of trailing 1-minute volatility (H6)
SAMPLE_PER_CELL = 150
FEAT = ["ofi10", "ofi60", "ret10", "ret60", "rv60", "rv300", "act60"]
SAMP = DATA / "fill_samples"


def _agg(r, world, dtype, depth, pair, date, full, window):
    rows = []
    for side in ("bid", "ask"):
        s = r[side]
        row = dict(pair=pair, date=date, full=full, window=window, world=world, dtype=dtype, depth=depth,
                   side=side, n_fills=len(s["idx"]), n_seconds=r["n_seconds"],
                   sum_hs=float(s["half_spread"].sum()), sum_within=float(s["within"].sum()))
        for h in HORIZONS:
            row[f"sum_post{h}"] = float(s["post"][h].sum())
        p60 = s["half_spread"] + s["within"] + s["post"][60]
        row["sum_pnl60_sq"] = float((p60 ** 2).sum())
        rows.append(row)
    return rows


def day_stats(d, sl):
    mid = d.mid[sl]
    sp = (d.askp[sl] - d.bidp[sl]) / mid * 1e4
    lr = np.diff(np.log(mid))
    lr = lr[np.isfinite(lr)]
    return dict(pair=d.pair, date=d.date, full=d.full, mid=float(np.nanmedian(mid)), tick_bps=d.tick / np.nanmedian(mid) * 1e4,
                spread_bps=float(np.nanmedian(sp[sp > 0])) if np.any(sp > 0) else np.nan,
                crossed=float(np.nanmean(sp <= 0)), rv_day_bps=float(np.sqrt((lr ** 2).sum()) * 1e4),
                quote_vol=float(np.nansum((d.vb[sl] + d.vs[sl]) * d.mid[sl])),
                trades=int((d.nb[sl] + d.ns[sl]).sum()), active_sec=float(np.mean((d.nb[sl] + d.ns[sl]) > 0)))


def process(args):
    pair, date, full = args
    d = load_day(pair, date, full)
    out = []
    windows = [("w", window_slice(d))] + ([("full", slice(0, len(d.mid)))] if full else [])
    rng = np.random.default_rng([SEED, PAIRS.index(pair), int(date.replace("-", ""))])
    nd = null_world(d, rng)
    f = features(d)
    sig60 = f["rv300"] * np.sqrt(60.0)                 # trailing 1-minute vol, bps
    samples = []
    stats = []
    for wname, sl in windows:
        stats.append({**day_stats(d, sl), "window": wname})
        for delta in DELTA_GRID_BPS:
            r = hypothetical_fills(d, delta, HORIZONS, sl=sl)
            out += _agg(r, "real", "bps", delta, pair, date, full, wname)
            rn = hypothetical_fills(nd, delta, HORIZONS, sl=sl)
            out += _agg(rn, "null", "bps", delta, pair, date, full, wname)
            if wname == "w" and not full:
                rs = np.random.default_rng([SEED, int(delta * 10), int(date.replace("-", ""))])
                for side, sgn in (("bid", 1), ("ask", -1)):
                    s = r[side]
                    n = len(s["idx"])
                    if n == 0:
                        continue
                    take = rs.choice(n, size=min(n, SAMPLE_PER_CELL), replace=False)
                    idx = s["idx"][take]
                    rec = {k: f[k][idx] for k in FEAT}
                    rec["side"] = np.full(len(idx), sgn)
                    rec["delta"] = np.full(len(idx), delta)
                    rec["adverse60"] = -(s["within"][take] + s["post"][60][take])
                    rec["hs"] = s["half_spread"][take]
                    rec["w"] = np.full(len(idx), n / len(idx))      # weight back to all fills
                    samples.append(pd.DataFrame(rec))
        for z in Z_GRID:
            dz = np.where(np.isfinite(sig60), z * sig60, np.nan)
            r = hypothetical_fills_array(d, dz, sl)
            rows = _agg(r, "real", "z", z, pair, date, full, wname)
            # store also the sum of adverse/σ for vol-unit comparisons
            for side, row in zip(("bid", "ask"), rows):
                s = r[side]
                sg = sig60[s["idx"]]
                adv = -(s["within"] + s["post"][60])
                okz = sg > 0                      # a flat 5-minute window has no volatility unit
                row["sum_adv60_over_sig"] = float(np.sum(adv[okz] / sg[okz]))
                row["n_sig"] = int(okz.sum())
            out += rows
    samp = pd.concat(samples, ignore_index=True) if samples else None
    if samp is not None:
        samp.insert(0, "date", date)
    return out, stats, samp


def hypothetical_fills_array(d, delta_arr, sl):
    """hypothetical_fills with a per-second depth array (used for volatility-scaled depths)."""
    from mm import quote_prices
    S = len(d.mid)
    f = features(d)
    m = f["m"]
    b, a = quote_prices(m, delta_arr, d.tick)
    with np.errstate(invalid="ignore"):
        fb, fa = d.lo < b, d.hi > a
    ok = np.isfinite(m) & np.isfinite(delta_arr)
    w = np.zeros(S, bool)
    w[sl] = True
    ok &= w
    ok[S - max(HORIZONS):] = False
    res = {"n_seconds": int(ok.sum())}
    for side, mask, px, sgn in (("bid", fb & ok, b, 1.0), ("ask", fa & ok, a, -1.0)):
        idx = np.flatnonzero(mask)
        mm = m[idx]
        res[side] = dict(idx=idx, half_spread=sgn * (mm - px[idx]) / mm * 1e4,
                         within=sgn * (d.mid[idx] - mm) / mm * 1e4,
                         post={h: sgn * (d.mid[idx + h] - d.mid[idx]) / mm * 1e4 for h in HORIZONS})
    return res


def main(pairs=None):
    keys = day_keys()
    if pairs:
        keys = keys[keys.pair.isin(pairs)]
    jobs = list(keys[["pair", "date", "full"]].itertuples(index=False, name=None))
    rows, stats, samples = [], [], {p: [] for p in PAIRS}
    for i, (o, s, sm) in enumerate(pmap(process, jobs, chunksize=2)):
        rows += o
        stats += s
        if sm is not None:
            samples[jobs[i][0]].append(sm)
        if i % 100 == 0:
            print(f"{i}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "gradient_days.csv.gz", index=False)
    pd.DataFrame(stats).to_csv(RES / "day_stats.csv", index=False)
    SAMP.mkdir(exist_ok=True)
    for p, lst in samples.items():
        if lst:
            pd.concat(lst, ignore_index=True).to_pickle(SAMP / f"{p}.pkl")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
