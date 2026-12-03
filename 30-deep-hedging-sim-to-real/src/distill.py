"""What did the deep hedger learn? Distil it into an 8-parameter "leaning band" and test the copy.

The leaning band holds the current position unless it falls outside [target - H, target + H], in which
case it trades to the nearest edge (Whalley-Wilmott style), with
    target = BS delta + a . [1, moneyness, vol_state, time_left, bs_delta]       (the lean)
    log H  = h0 + h1 log(gamma_move) + h2 time_left                              (the band)
fitted separately for each cost level.

Protocol (no test data used for fitting):
  1. Run the trained ensemble deep@w closed-loop on its own world's validation paths; record states.
  2. Fit the leaning band to copy the ensemble's decisions (least squares on positions, teacher forcing).
  3. On the REAL test paths of the fold: R^2 of the copy against the network's decisions, and the CVaR
     of the copy when it hedges on its own (closed loop).
Writes results/distill.csv and results/policy_surface.csv (the lean as a function of moneyness).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from common import EVAL_COSTS, FOLD_STARTS, RES, cvar, real_windows, spx  # noqa: E402
from experiment import build_world, load_policy  # noqa: E402
from hedger import FEATURES, Ensemble, simulate  # noqa: E402
from train import to_t  # noqa: E402

IX = {f: i for i, f in enumerate(FEATURES)}


class LeaningBand(nn.Module):
    def __init__(self, lean=True, band=True):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(5, dtype=torch.float64))
        self.h = nn.Parameter(torch.tensor([-3.0, 0.0, 0.0], dtype=torch.float64))
        self.use_lean, self.use_band = lean, band

    def parts(self, f):
        x = torch.stack([torch.ones_like(f[:, 0]), f[:, IX["moneyness"]], f[:, IX["vol_state"]],
                         f[:, IX["time_left"]], f[:, IX["bs_delta"]]], 1)
        lean = x @ self.a if self.use_lean else torch.zeros_like(f[:, 0])
        target = f[:, IX["bs_delta"]] + lean
        logH = self.h[0] + self.h[1] * torch.log(f[:, IX["gamma_move"]] + 1e-6) + self.h[2] * f[:, IX["time_left"]]
        H = torch.exp(logH) if self.use_band else torch.zeros_like(logH)
        return target, H

    def decide(self, f):
        target, H = self.parts(f)
        pos = f[:, IX["deviation"]] + f[:, IX["bs_delta"]]
        return torch.minimum(torch.maximum(pos, target - H), target + H)

    def forward(self, st):  # as a hedging policy
        return self.decide(st["feat"])


def record(policy, S, E, k):
    with torch.no_grad():
        out = simulate(to_t(S, torch.float64), to_t(E, torch.float64),
                       torch.full((len(S),), float(k), dtype=torch.float64), policy, record=True)
    f = out["feat"].reshape(-1, len(FEATURES))
    return f, out["pos"].reshape(-1), out["pnl"].numpy()


def fit(f, y, lean=True, band=True, steps=600):
    m = LeaningBand(lean, band)
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for _ in range(steps):
        loss = ((m.decide(f) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def r2(pred, y, prev, T=21):
    """R^2 of the TRADE (new - previous position) on days 1..T-1. Day 0 (buying the initial hedge)
    is left out: it is almost the whole BS delta and would inflate R^2 for any sensible rule."""
    keep = (torch.arange(len(y)) % T) > 0
    t, tp = (y - prev)[keep], (pred - prev)[keep]
    return float(1 - ((t - tp) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def main():
    torch.manual_seed(0)
    d = spx()
    rows, surf = [], []
    for fold in FOLD_STARTS:
        test = real_windows(d, fold, fold + 10)
        for w in ["gjr", "hist"]:
            _, val, _ = build_world(fold, w, d)
            j = np.random.default_rng(fold).choice(len(val["S"]), min(6000, len(val["S"])), replace=False)
            net = Ensemble([load_policy(fold, w, f"mlp_s{s}") for s in range(3)])
            for k in EVAL_COSTS:
                f_tr, y_tr, _ = record(net, val["S"][j], val["E"][j], k)
                f_te, y_te, pnl_net = record(net, test["S"], test["E"], k)
                prev_te = f_te[:, IX["deviation"]] + f_te[:, IX["bs_delta"]]
                variants = {"leaning_band": (True, True), "band_only": (False, True), "lean_only": (True, False)}
                for name, (le, ba) in variants.items():
                    m = fit(f_tr, y_tr, le, ba)
                    _, _, pnl_copy = record(m, test["S"], test["E"], k)
                    rows.append(dict(fold=fold, world=w, kappa=k, rule=name,
                                     r2_trade=r2(m.decide(f_te), y_te, prev_te),
                                     cvar_net=cvar(-pnl_net), cvar_copy=cvar(-pnl_copy),
                                     lean_net=float((y_te - f_te[:, IX["bs_delta"]]).mean()),
                                     mean_net=pnl_net.mean(), mean_copy=pnl_copy.mean(),
                                     std_net=pnl_net.std(), std_copy=pnl_copy.std(),
                                     **{f"a{i}": float(v) for i, v in enumerate(m.a)},
                                     **{f"h{i}": float(v) for i, v in enumerate(m.h)}))
                # the lean as a function of moneyness, mid-life, at the quote (vol_state = 0)
                if fold in (1990, 2020):
                    mny = np.linspace(-2, 2, 41)
                    for vs in [-0.3, 0.0, 0.3]:
                        n = len(mny)
                        sq = torch.full((n,), 0.16, dtype=torch.float64)
                        tau = torch.full((n,), 10 / 252, dtype=torch.float64)
                        S = 100 * torch.exp(torch.tensor(mny) * sq * torch.sqrt(tau))
                        from hedger import features
                        K = torch.full((n,), 100.0, dtype=torch.float64)
                        E = sq * np.exp(vs)
                        # position = BS delta (deviation 0): what the net would hold if it were on delta
                        from common import bs_delta
                        delta = bs_delta(S, K, tau, sq)
                        f, delta, gamma = features(S, K, tau, sq, E, delta, torch.full((n,), float(k),
                                                                                       dtype=torch.float64))
                        st = dict(i=10, T=21, S=S, K=K, tau=tau, sq=sq, E=E, pos=delta, delta=delta, gamma=gamma,
                                  kappa=torch.full((n,), float(k), dtype=torch.float64), feat=f)
                        with torch.no_grad():
                            out = net(st)
                        for x, dl, o in zip(mny, delta.numpy(), out.numpy()):
                            surf.append(dict(fold=fold, world=w, kappa=k, vol_state=vs, moneyness=x, bs_delta=dl,
                                             net_minus_delta=o - dl))
            print(f"  distilled fold {fold} {w}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "distill.csv", index=False, float_format="%.5g")
    pd.DataFrame(surf).to_csv(RES / "policy_surface.csv", index=False, float_format="%.5g")
    print(out.groupby(["world", "kappa", "rule"])[["r2_trade", "cvar_net", "cvar_copy"]].mean().round(3))


if __name__ == "__main__":
    main()
