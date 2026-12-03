"""Training of the learned policies and tuning of the classical ones, inside one training world."""
from __future__ import annotations

import copy

import numpy as np
import torch

from common import ALPHA, EVAL_COSTS, TRAIN_COSTS, cvar
from hedger import BSDelta, Band, Calendar, LearnedPolicy, Leland, WhalleyWilmott, simulate

BATCH_PER_COST = 512
STEPS = 1500
EVAL_EVERY = 100
LR = 2e-3


def to_t(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)


def objective(pnl, kappa, costs=TRAIN_COSTS, alpha=ALPHA):
    """Mean over cost levels of CVaR_alpha of the loss (-P&L): each cost level gets its own tail."""
    loss = -pnl
    return torch.stack([cvar(loss[kappa == c], alpha) for c in costs]).mean()


def _kappa_vec(n_per, costs, dtype):
    return torch.cat([torch.full((n_per,), float(c), dtype=dtype) for c in costs])


def train_policy(pool: dict, val: dict, hidden: int = 64, drop=(), seed: int = 0, steps: int = STEPS,
                 log=None):
    """Adam on the CVaR objective, mini-batches drawn from `pool`, early stopping on `val`.

    Each batch holds BATCH_PER_COST paths for every training cost level (the policy takes the cost
    as an input, so one network covers all of them). Returns the best policy on validation.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pol = LearnedPolicy(hidden=hidden, drop=drop)
    opt = torch.optim.Adam(pol.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    S, E = pool["S"], pool["E"]
    n = len(S)
    nc = len(TRAIN_COSTS)
    # fixed validation set: up to 4096 paths, each evaluated at every training cost
    vi = rng.choice(len(val["S"]), min(4096, len(val["S"])), replace=False)
    vS = to_t(np.tile(val["S"][vi], (nc, 1)))
    vE = to_t(np.tile(val["E"][vi], (nc, 1)))
    vk = _kappa_vec(len(vi), TRAIN_COSTS, torch.float32)
    kb = _kappa_vec(BATCH_PER_COST, TRAIN_COSTS, torch.float32)
    best, best_state, hist = np.inf, copy.deepcopy(pol.state_dict()), []
    for step in range(1, steps + 1):
        j = rng.integers(0, n, BATCH_PER_COST * nc)
        out = simulate(to_t(S[j]), to_t(E[j]), kb, pol)
        loss = objective(out["pnl"], kb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % EVAL_EVERY == 0 or step == steps:
            with torch.no_grad():
                v = float(objective(simulate(vS, vE, vk, pol)["pnl"], vk))
            hist.append((step, float(loss.detach()), v))
            if v < best:
                best, best_state = v, copy.deepcopy(pol.state_dict())
            if log:
                log(f"    step {step:5d}  train {float(loss.detach()):7.3f}  val {v:7.3f}")
    pol.load_state_dict(best_state)
    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol, hist


# ----------------------------------------------------------------------------------------------
# classical policies: tuned per cost level on the training pool, same objective (CVaR of loss)
# ----------------------------------------------------------------------------------------------
BAND_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30]
WW_GRID = list(np.geomspace(1e-3, 1e3, 19))
CAL_GRID = [1, 2, 3, 5, 7, 10]


def eval_policy(policy, S, E, kappa_bps: float, dtype=torch.float64):
    n = len(S)
    with torch.no_grad():
        out = simulate(to_t(S, dtype), to_t(E, dtype), torch.full((n,), float(kappa_bps), dtype=dtype),
                       policy)
    return {k: v.numpy() for k, v in out.items()}


def tune_classical(pool: dict, n_max: int = 60000, seed: int = 0):
    """For each evaluation cost, the best band, Whalley-Wilmott and calendar rule on the pool.

    Returns {kappa: {"band": b, "ww": g, "cal": h, "best": name of the best classical rule}}.
    """
    rng = np.random.default_rng(seed)
    j = rng.choice(len(pool["S"]), min(n_max, len(pool["S"])), replace=False)
    S, E = pool["S"][j], pool["E"][j]
    out = {}
    for k in EVAL_COSTS:
        def score(p):
            return cvar(-eval_policy(p, S, E, k)["pnl"])
        sb = {b: score(Band(b)) for b in BAND_GRID}
        sw = {g: score(WhalleyWilmott(g)) for g in WW_GRID} if k > 0 else {np.inf: sb[0.0]}
        sc = {h: score(Calendar(h)) for h in CAL_GRID}
        b, g, h = min(sb, key=sb.get), min(sw, key=sw.get), min(sc, key=sc.get)
        cands = {"bs_daily": score(BSDelta("quote")), "bs_ewma": score(BSDelta("ewma")),
                 "leland": score(Leland()), "band": sb[b], "ww": sw[g], "cal": sc[h]}
        out[k] = dict(band=b, ww=g, cal=h, best=min(cands, key=cands.get), scores=cands)
    return out


def classical_policy(name: str, tuned: dict | None = None, kappa: float | None = None):
    if name == "bs_daily":
        return BSDelta("quote")
    if name == "bs_ewma":
        return BSDelta("ewma")
    if name == "weekly":
        return Calendar(5)
    if name == "leland":
        return Leland()
    t = tuned[kappa]
    if name == "band":
        return Band(t["band"])
    if name == "ww":
        return WhalleyWilmott(t["ww"]) if np.isfinite(t["ww"]) else Band(0.0)
    if name == "cal":
        return Calendar(t["cal"])
    if name == "best":
        return classical_policy(t["best"], tuned, kappa)
    raise KeyError(name)
