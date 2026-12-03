"""Main experiment: walk-forward deep hedging on the S&P 500, 1950-2026, with three training worlds.

For every test decade (fold) f in 1950, 1960, ..., 2020:
  1. Take S&P 500 data strictly before Jan 1 of year f.
  2. Build the three training worlds from it (worlds.py).
  3. In each world, train the learned policies (linear, MLP x 3 seeds, and ablations) and tune the
     classical ones (band, Whalley-Wilmott, calendar) by the same objective: CVaR95 of the loss,
     averaged over cost levels.
  4. Score every policy on (a) fresh paths from its own world ("in-world"), (b) every real S&P 500
     option sold in the decade, (c) every real ETF option sold in the decade (zero-shot transfer).

Phase A trains in parallel (one task per fold x world x config) and caches the weights in cache/.
Phase B evaluates. Writes results/real_pnl_*.csv.gz, results/inworld_summary.csv, results/tuned.csv,
results/garch_fits.csv, results/training_curves.csv.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402

from common import ETFS, EVAL_COSTS, FOLD_STARTS, RES, ROOT, cvar, etf, real_windows, spx, train_cut  # noqa: E402
from hedger import Ensemble, LearnedPolicy  # noqa: E402
from train import classical_policy, eval_policy, train_policy, tune_classical  # noqa: E402
from worlds import fit_gjr, gbm_world, gjr_world, hist_world, split_hist  # noqa: E402

CACHE = ROOT / "cache"
(CACHE / "models").mkdir(parents=True, exist_ok=True)
WORLDS = ["gbm", "gjr", "hist"]
N_POOL, N_VAL, N_TEST = 200_000, 20_000, 50_000
STEPS = int(os.environ.get("P30_STEPS", 1200))
N_PROC = int(os.environ.get("P30_PROCS", 4))

# (name, hidden, dropped features, seed, worlds it is trained in)
CONFIGS = [
    ("linear", 0, (), 0, WORLDS),
    ("mlp_s0", 64, (), 0, WORLDS),
    ("mlp_s1", 64, (), 1, WORLDS),
    ("mlp_s2", 64, (), 2, WORLDS),
    ("mlp_novol", 64, ("vol_state",), 0, ["gjr", "hist"]),
    ("mlp_nomem", 64, ("deviation",), 0, ["gjr", "hist"]),
    ("mlp_drift", 64, (), 0, ["hist_drift"]),
]


def world_seed(fold: int, world: str, part: str) -> int:
    return (fold * 1000 + {"gbm": 1, "gjr": 2, "hist": 3, "hist_drift": 4}[world] * 10
            + {"pool": 1, "val": 2, "test": 3}[part])


def build_world(fold: int, world: str, d: pd.DataFrame | None = None):
    """(pool, val, test) for a world. Deterministic given (fold, world)."""
    d = spx() if d is None else d
    dtr = train_cut(d, fold)
    if world in ("hist", "hist_drift"):
        tr, va = split_hist(hist_world(dtr, demean=(world == "hist")))
        return tr, va, va
    if world == "gbm":
        f = lambda n, part: gbm_world(dtr, n, np.random.default_rng(world_seed(fold, world, part)))  # noqa: E731
    else:
        fit = fit_gjr(dtr)
        f = lambda n, part: gjr_world(fit, n, np.random.default_rng(world_seed(fold, world, part)))  # noqa: E731
    return f(N_POOL, "pool"), f(N_VAL, "val"), f(N_TEST, "test")


def model_path(fold, world, name):
    return CACHE / "models" / f"{fold}_{world}_{name}.pt"


def _train_task(args):
    fold, world, name, hidden, drop, seed = args
    torch.set_num_threads(1)
    path = model_path(fold, world, name)
    if path.exists():
        return fold, world, name, None
    t = time.time()
    pool, val, _ = build_world(fold, world)
    pol, hist = train_policy(pool, val, hidden=hidden, drop=drop, seed=seed + 7 * fold, steps=STEPS)
    torch.save({"state": pol.state_dict(), "hidden": hidden, "drop": drop}, path)
    print(f"  trained {fold} {world:10s} {name:10s} in {time.time() - t:5.0f}s  val {min(h[2] for h in hist):.3f}",
          flush=True)
    return fold, world, name, hist


def load_policy(fold, world, name):
    ck = torch.load(model_path(fold, world, name), weights_only=False)
    p = LearnedPolicy(hidden=ck["hidden"], drop=tuple(ck["drop"]))
    p.load_state_dict(ck["state"])
    p.eval()
    for q in p.parameters():
        q.requires_grad_(False)
    return p.double()


def phase_a():
    tasks = []
    for name, hidden, drop, seed, worlds in CONFIGS:
        for fold in FOLD_STARTS:
            for w in worlds:
                tasks.append((fold, w, name, hidden, drop, seed))
    tasks = [t for t in tasks if not model_path(t[0], t[1], t[2]).exists()]
    print(f"phase A: {len(tasks)} trainings to run on {N_PROC} processes", flush=True)
    curves = []
    with get_context("fork").Pool(N_PROC) as pool:
        for fold, world, name, hist in pool.imap_unordered(_train_task, tasks):
            if hist:
                curves += [dict(fold=fold, world=world, model=name, step=s, train=tr, val=v) for s, tr, v in hist]
    if curves:
        f = RES / "training_curves.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(curves)]).to_csv(f, index=False, float_format="%.4f")


def fold_policies(fold, tuned_all):
    """Every policy evaluated in a fold: {label: callable or dict kappa->callable}."""
    P = {}
    for base in ["bs_daily", "bs_ewma", "weekly", "leland"]:
        P[base] = {k: classical_policy(base) for k in EVAL_COSTS}
    for w in WORLDS:
        tuned = tuned_all[w]
        for c in ["band", "ww", "cal", "best"]:
            P[f"{c}@{w}"] = {k: classical_policy(c, tuned, k) for k in EVAL_COSTS}
    for name, _, _, _, worlds in CONFIGS:
        for w in worlds:
            p = load_policy(fold, w, name)
            P[f"{name}@{w}"] = {k: p for k in EVAL_COSTS}
    for w in WORLDS:
        ens = Ensemble([load_policy(fold, w, f"mlp_s{s}") for s in range(3)])
        P[f"deep@{w}"] = {k: ens for k in EVAL_COSTS}
    return P


def _eval_fold(fold):
    torch.set_num_threads(1)
    d = spx()
    t0 = time.time()
    tuned_all, inworld, garch = {}, [], None
    worlds = {}
    for w in WORLDS:
        pool, val, test = build_world(fold, w, d)
        worlds[w] = test
        tuned_all[w] = tune_classical(pool, seed=fold)
    fit = fit_gjr(train_cut(d, fold))
    garch = {k: v for k, v in fit.items() if k != "state"}
    garch["fold"] = fold
    P = fold_policies(fold, tuned_all)
    # (a) in-world scores: every policy that belongs to world w (classical untuned ones too)
    for w in WORLDS:
        test = worlds[w]
        for lab, pk in P.items():
            if "@" in lab and lab.split("@")[1] != w:
                continue
            for k in EVAL_COSTS:
                r = eval_policy(pk[k], test["S"], test["E"], k)
                inworld.append(dict(fold=fold, world=w, policy=lab.split("@")[0], kappa=k, n=len(r["pnl"]),
                                    cvar=cvar(-r["pnl"]), std=r["pnl"].std(), mean=r["pnl"].mean(),
                                    cost=r["cost"].mean()))
    # (b) real S&P 500 and (c) ETFs, sale dates inside the decade
    assets = {"SPX": d}
    for e in ETFS:
        assets[e] = etf(e)
    real = []
    for a, da in assets.items():
        w = real_windows(da, fold, fold + 10)
        if len(w["S"]) == 0:
            continue
        for k in EVAL_COSTS:
            cols = {"asset": a, "fold": fold, "kappa": k, "date": w["dates"]}
            for lab, pk in P.items():
                r = eval_policy(pk[k], w["S"], w["E"], k)
                cols[lab] = r["pnl"]
                cols[f"cost:{lab}"] = r["cost"]
            real.append(pd.DataFrame(cols))
    tuned_rows = [dict(fold=fold, world=w, kappa=k, band=v["band"], ww=v["ww"], cal=v["cal"], best=v["best"],
                       **{f"train_cvar_{n}": s for n, s in v["scores"].items()})
                  for w, t in tuned_all.items() for k, v in t.items()]
    print(f"  evaluated fold {fold} in {time.time() - t0:.0f}s", flush=True)
    return fold, pd.concat(real), pd.DataFrame(inworld), pd.DataFrame(tuned_rows), garch


def phase_b():
    reals, inw, tun, gar = [], [], [], []
    with get_context("fork").Pool(N_PROC) as pool:
        for fold, real, inworld, tuned, garch in pool.imap_unordered(_eval_fold, FOLD_STARTS):
            reals.append(real)
            inw.append(inworld)
            tun.append(tuned)
            gar.append(garch)
    real = pd.concat(reals).sort_values(["asset", "kappa", "date"])
    keep = [c for c in real.columns if not c.startswith("cost:")]
    real[keep][real.asset == "SPX"].to_csv(RES / "real_pnl_spx.csv.gz", index=False, float_format="%.4f")
    real[keep][real.asset != "SPX"].to_csv(RES / "real_pnl_etf.csv.gz", index=False, float_format="%.4f")
    costs = real[["asset", "fold", "kappa", "date"] + [c for c in real.columns if c.startswith("cost:")]]
    costs.to_csv(CACHE / "real_cost.csv.gz", index=False, float_format="%.4f")
    pd.concat(inw).sort_values(["world", "kappa", "policy", "fold"]).to_csv(
        RES / "inworld_summary.csv", index=False, float_format="%.4f")
    pd.concat(tun).sort_values(["fold", "world", "kappa"]).to_csv(RES / "tuned.csv", index=False, float_format="%.6g")
    pd.DataFrame(gar).sort_values("fold").to_csv(RES / "garch_fits.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    if "a" in which:
        phase_a()
    if "b" in which:
        phase_b()
    json.dump({"steps": STEPS, "pool": N_POOL}, open(CACHE / "run_info.json", "w"))
