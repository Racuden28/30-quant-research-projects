"""Experiment 2: out-of-sample market-making strategies on the real tape.

Strategies (all quote one lot per side, inventory limit 10 lots, refreshed every second):
  FIX       symmetric depth chosen on past days (best inventory-free P&L on the depth grid)
  GLFT      Guéant-Lehalle-Fernandez-Tapia / Avellaneda-Stoikov closed form, A and k fitted on
            past fill intensities, sigma = trailing 5-minute volatility, gamma chosen on burn-in
  GLFT-ns   GLFT without the inventory skew (ablation)
  TA        toxicity-aware: per side, depth = argmax exp(-k d)(d - adverse_hat(d, state) - fee),
            side withdrawn when no depth has positive predicted edge; GLFT inventory skew on top
  TA-ns     TA without the inventory skew (ablation)
Every parameter for day d comes from sample days strictly before d (rolling 8 regular days).
Writes results/strategy_days.csv and results/calibration.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from config import BURN_IN_END, DATA, DELTA_GRID_BPS, FEES_BPS, PAIRS, RES
from data import day_keys, load_day, window_slice
from mm import features, fit_intensity, glft, pmap, simulate

K_ROLL = 8
MIN_PAST = 4
QMAX = 10
GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
TA_GRID = np.arange(0.25, 60.01, 0.25)
FEAT = ["ofi10", "ofi60", "ret10", "ret60", "rv60", "rv300", "act60"]
INTENSITY_MAX_DEPTH = 24.0


def design(df_or_f, side, delta):
    """Regressors for the adverse-selection model. side = +1 bid, -1 ask."""
    g = df_or_f
    s = side
    cols = [np.ones_like(delta), delta, delta ** 2,
            s * g["ofi10"], s * g["ofi60"], s * g["ret10"], s * g["ret60"],
            g["rv60"], g["rv300"], g["act60"],
            delta * g["rv60"], delta * s * g["ofi10"], delta * s * g["ret10"]]
    return np.column_stack([np.broadcast_to(c, np.broadcast(*cols).shape) for c in cols])


def fit_toxicity(samples: pd.DataFrame):
    X = design(samples, samples["side"].to_numpy(), samples["delta"].to_numpy())
    y = samples["adverse60"].to_numpy()
    w = samples["w"].to_numpy()
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    sw = np.sqrt(w[ok])
    beta, *_ = np.linalg.lstsq(X[ok] * sw[:, None], y[ok] * sw, rcond=None)
    return beta


def ta_depths(f, beta, k, fee, side):
    """Per-second optimal depth and on/off flag for one side."""
    S = len(f["m"])
    s = 1.0 if side == "bid" else -1.0
    # adverse_hat(d) = a0 + a1 d + a2 d^2 with state-dependent a0, a1
    a0 = (beta[0] + beta[3] * s * f["ofi10"] + beta[4] * s * f["ofi60"] + beta[5] * s * f["ret10"]
          + beta[6] * s * f["ret60"] + beta[7] * f["rv60"] + beta[8] * f["rv300"] + beta[9] * f["act60"])
    a1 = beta[1] + beta[10] * f["rv60"] + beta[11] * s * f["ofi10"] + beta[12] * s * f["ret10"]
    a2 = beta[2]
    d = TA_GRID[None, :]
    edge = d - (a0[:, None] + a1[:, None] * d + a2 * d ** 2) - fee
    obj = np.exp(-k * d) * edge
    j = np.nanargmax(np.where(np.isfinite(obj), obj, -np.inf), axis=1)
    best = obj[np.arange(S), j]
    depth = TA_GRID[j].astype(float)
    on = np.isfinite(best) & (best > 0)
    depth[~np.isfinite(a0)] = np.nan
    return depth, on


def calibrations(pair: str, grad: pd.DataFrame, samples: pd.DataFrame | None):
    """One row per evaluation day with parameters estimated from strictly earlier regular days."""
    g = grad[(grad.pair == pair) & (grad.world == "real") & (grad.dtype == "bps") & (grad.window == "w")]
    reg = g[~g.full]
    per = reg.groupby(["date", "depth"]).agg(n=("n_fills", "sum"), ns=("n_seconds", "first"),
                                             hs=("sum_hs", "sum"), wi=("sum_within", "sum"),
                                             po=("sum_post60", "sum")).reset_index()
    per["rate"] = per.n / (2 * per.ns)
    per["pnl"] = per.hs + per.wi + per.po
    reg_dates = sorted(per.date.unique())
    all_days = day_keys(pair)
    rows = []
    for _, r in all_days.iterrows():
        past = [d for d in reg_dates if d < r.date][-K_ROLL:]
        if len(past) < MIN_PAST:
            continue
        p = per[per.date.isin(past)].groupby("depth").agg(n=("n", "sum"), ns=("ns", "sum"), pnl=("pnl", "sum"))
        rate = p.n / (2 * p.ns)
        sel = p.index <= INTENSITY_MAX_DEPTH
        A, k = fit_intensity(p.index[sel], rate[sel])
        rows.append(dict(pair=pair, date=r.date, full=r.full, A=A, k=k, past_first=past[0], past_last=past[-1],
                         fix_by_fee={fee: float(((p.pnl - fee * p.n) / p.ns).idxmax()) for fee in FEES_BPS},
                         beta=(fit_toxicity(samples[samples.date.isin(past)]) if samples is not None else None)))
    return rows


def run_strategy(day, f, sl, name, cal, gamma, fee, L=0, strict=True, fee_blind=False):
    S = len(day.mid)
    qfee = 0.0 if fee_blind else fee
    sigma = np.where(np.isfinite(f["rv300"]), f["rv300"], np.nan)
    on = np.zeros(S, bool)
    on[sl] = True
    on &= np.isfinite(f["m"]) & np.isfinite(sigma)
    bid_on, ask_on = on.copy(), on.copy()
    if name == "FIX":
        d0 = np.full(S, cal["fix_by_fee"][qfee])
        db0, da0, om = d0, d0, np.zeros(S)
    elif name.startswith("GLFT"):
        c, om = glft(cal["A"], cal["k"], sigma, gamma)
        db0 = da0 = c + qfee
        if name.endswith("ns"):
            om = np.zeros(S)
    elif name.startswith("TA"):
        _, om = glft(cal["A"], cal["k"], sigma, gamma)
        fw = {k: v[sl] for k, v in f.items()}          # only the evaluation window (memory)
        db0, da0 = np.full(S, np.nan), np.full(S, np.nan)
        bon, aon = np.zeros(S, bool), np.zeros(S, bool)
        db0[sl], bon[sl] = ta_depths(fw, cal["beta"], cal["k"], qfee, "bid")
        da0[sl], aon[sl] = ta_depths(fw, cal["beta"], cal["k"], qfee, "ask")
        bid_on &= bon
        ask_on &= aon
        if name.endswith("ns"):
            om = np.zeros(S)
    else:
        raise ValueError(name)
    db0 = np.where(on, db0, np.nan)
    da0 = np.where(on, da0, np.nan)
    om = np.nan_to_num(np.asarray(om, float) * np.ones(S))
    pnl, fees, inv, ft, fs, fp, fm = simulate(f["m"], day.lo, day.hi, day.mid, db0, da0, om, bid_on, ask_on,
                                             day.tick, QMAX, fee, strict)
    # markout decomposition of the realised fills (60 s)
    end = min(sl.stop, S) - 1
    t60 = np.minimum(ft + 60, end)
    hs = fs * (fm - fp) / fm * 1e4
    wi = fs * (day.mid[ft] - fm) / fm * 1e4
    po = fs * (day.mid[t60] - day.mid[ft]) / fm * 1e4
    return dict(pnl=pnl, fees=fees, n_fills=len(ft), n_bid=int((fs == 1).sum()), n_ask=int((fs == -1).sum()),
                mean_abs_q=float(np.abs(inv[sl]).mean()), max_abs_q=int(np.abs(inv[sl]).max()),
                sum_hs=float(hs.sum()), sum_within=float(wi.sum()), sum_post60=float(po.sum()),
                quote_frac_bid=float(bid_on[sl].mean()), quote_frac_ask=float(ask_on[sl].mean()),
                mean_depth_bid=float(np.nanmean(db0[sl])) if np.isfinite(db0[sl]).any() else np.nan,
                mean_depth_ask=float(np.nanmean(da0[sl])) if np.isfinite(da0[sl]).any() else np.nan)


STRATS = ["FIX", "GLFT", "GLFT-ns", "TA", "TA-ns"]


def configs(main_only=False):
    cfg = [dict(name=n, fee=fee) for n in STRATS for fee in FEES_BPS]
    if not main_only:
        for n in ("GLFT", "TA"):
            cfg += [dict(name=n, fee=0.0, L=1), dict(name=n, fee=0.0, L=5), dict(name=n, fee=0.0, strict=False),
                    dict(name=n, fee=10.0, fee_blind=True)]
    return cfg


def eval_day(args):
    pair, date, full, cal, gamma, cfgs = args
    day = load_day(pair, date, full)
    sl = window_slice(day)
    feats = {}
    out = []
    for c in cfgs:
        L = c.get("L", 0)
        if L not in feats:
            feats[L] = features(day, L)
        r = run_strategy(day, feats[L], sl, c["name"], cal, gamma, c["fee"], L=L, strict=c.get("strict", True),
                         fee_blind=c.get("fee_blind", False))
        tag = c["name"] + ("" if L == 0 else f"|L{L}") + ("" if c.get("strict", True) else "|touch") + \
            ("|feeblind" if c.get("fee_blind") else "")
        out.append(dict(pair=pair, date=date, full=full, strategy=tag, base=c["name"], fee=c["fee"], gamma=gamma,
                        n_seconds=sl.stop - sl.start, **r))
    return out


def choose_gamma(pair, cals):
    """Pre-registered: gamma maximising mean daily GLFT P&L at fee 0 over burn-in days (2019)."""
    burn = [c for c in cals if c["date"] <= BURN_IN_END and not c["full"]]
    if len(burn) < 3:     # pairs listed late: first 6 evaluable regular days
        burn = [c for c in cals if not c["full"]][:6]
    res = {}
    for gm in GAMMAS:
        jobs = [(pair, c["date"], c["full"], c, gm, [dict(name="GLFT", fee=0.0)]) for c in burn]
        res[gm] = np.mean([r[0]["pnl"] for r in pmap(eval_day, jobs)])
    return max(res, key=res.get), res, [c["date"] for c in burn]


def main(pairs=None):
    grad = pd.read_csv(RES / "gradient_days.csv.gz", keep_default_na=False, na_values=[""])
    rows, calrows, gam = [], [], []
    if True:
        for pair in pairs or PAIRS:
            sp = DATA / "fill_samples" / f"{pair}.pkl"
            samples = pd.read_pickle(sp) if sp.exists() else None
            cals = calibrations(pair, grad, samples)
            gamma, gres, burn_dates = choose_gamma(pair, cals)
            gam.append(dict(pair=pair, gamma=gamma, burn_in_days=len(burn_dates), burn_last=burn_dates[-1],
                            **{f"pnl_g{g}": v for g, v in gres.items()}))
            evals = [c for c in cals if c["date"] > max(BURN_IN_END, burn_dates[-1])]
            jobs = [(pair, c["date"], c["full"], c, gamma, configs()) for c in evals]
            for out in pmap(eval_day, jobs, chunksize=2):
                rows += out
            for c in cals:
                calrows.append({k: v for k, v in c.items() if k not in ("beta", "fix_by_fee")} |
                               {"fix0": c["fix_by_fee"][0.0], "fix10": c["fix_by_fee"][10.0]} |
                               ({f"beta{i}": b for i, b in enumerate(c["beta"])} if c["beta"] is not None else {}))
            print(pair, "gamma", gamma, "days", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(RES / "strategy_days.csv", index=False)
    pd.DataFrame(calrows).to_csv(RES / "calibration.csv", index=False)
    pd.DataFrame(gam).to_csv(RES / "gamma_choice.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
