"""The strongest classical benchmark possible: the best fixed classical rule chosen IN HINDSIGHT on the
real S&P 500 test options themselves (look-ahead on purpose, an upper bound for classical hedging).

Grid: BS delta at the quote or at today's EWMA, Leland, calendar every h days, band around delta,
Whalley-Wilmott band. One rule per cost level, chosen on the pooled 1950-2026 test options.
Writes results/hindsight_grid.csv and results/real_hindsight_spx.csv.gz (per-option P&L of the winner).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import EVAL_COSTS, FOLD_STARTS, RES, cvar, real_windows, spx
from hedger import Band, BSDelta, Calendar, Leland, WhalleyWilmott
from train import BAND_GRID, CAL_GRID, WW_GRID, eval_policy


def grid():
    g = {"bs_daily": BSDelta("quote"), "bs_ewma": BSDelta("ewma"), "leland": Leland()}
    g.update({f"band_{b}": Band(b) for b in BAND_GRID[1:]})
    g.update({f"cal_{h}": Calendar(h) for h in CAL_GRID[1:]})
    g.update({f"ww_{w:.3g}": WhalleyWilmott(w) for w in WW_GRID})
    return g


def main():
    d = spx()
    w = real_windows(d, FOLD_STARTS[0], None)
    rows, best = [], {}
    for k in EVAL_COSTS:
        res = {n: eval_policy(p, w["S"], w["E"], k)["pnl"] for n, p in grid().items()
               if not (k == 0 and n.startswith("ww"))}
        for n, v in res.items():
            rows.append(dict(kappa=k, rule=n, cvar=cvar(-v), std=v.std(), mean=v.mean()))
        b = min(res, key=lambda n: cvar(-res[n]))
        best[k] = (b, res[b])
    pd.DataFrame(rows).to_csv(RES / "hindsight_grid.csv", index=False, float_format="%.4f")
    out = pd.concat([pd.DataFrame({"kappa": k, "date": w["dates"], "rule": b, "hindsight": v})
                     for k, (b, v) in best.items()])
    out.to_csv(RES / "real_hindsight_spx.csv.gz", index=False, float_format="%.4f")
    print({k: (b, round(cvar(-v), 3)) for k, (b, v) in best.items()})


if __name__ == "__main__":
    main()
