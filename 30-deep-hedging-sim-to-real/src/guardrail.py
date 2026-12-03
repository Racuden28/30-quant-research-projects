"""Guardrail ablation: the same trained ensembles, with the position clipped to [0, 1] (the range of a
call's delta). Nothing is retrained. Scored on real S&P 500 and ETF options, sale dates 1950-2026.
Writes results/guardrail.csv (CVaR95 per asset, cost and policy, clipped and unclipped).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from common import ETFS, EVAL_COSTS, FOLD_STARTS, RES, cvar, etf, real_windows, spx
from experiment import load_policy
from hedger import BSDelta, Ensemble
from train import eval_policy


class Clip:
    def __init__(self, p, lo=0.0, hi=1.0):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, st):
        return torch.clamp(self.p(st), self.lo, self.hi)


def main():
    assets = {"SPX": spx(), **{e: etf(e) for e in ETFS}}
    rows = []
    for fold in FOLD_STARTS:
        nets = {w: Ensemble([load_policy(fold, w, f"mlp_s{s}") for s in range(3)]) for w in ["gbm", "gjr", "hist"]}
        for a, d in assets.items():
            w = real_windows(d, fold, fold + 10)
            if len(w["S"]) == 0:
                continue
            for k in EVAL_COSTS:
                pols = {"bs_daily": BSDelta()}
                for wd, n in nets.items():
                    pols[f"deep@{wd}"] = n
                    pols[f"deep_clip@{wd}"] = Clip(n)
                for lab, p in pols.items():
                    pnl = eval_policy(p, w["S"], w["E"], k)["pnl"]
                    rows.append(pd.DataFrame({"asset": a, "fold": fold, "kappa": k, "policy": lab, "pnl": pnl}))
    x = pd.concat(rows)
    out = x.groupby(["asset", "kappa", "policy"]).pnl.agg(cvar=lambda v: cvar(-v.to_numpy()), mean="mean",
                                                         std="std", worst="min").reset_index()
    out.to_csv(RES / "guardrail.csv", index=False, float_format="%.4f")
    print(out[out.kappa == 5].pivot(index="asset", columns="policy", values="cvar").round(2).to_string())


if __name__ == "__main__":
    main()
