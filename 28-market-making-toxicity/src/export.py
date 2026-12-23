"""Compact copies of the result files (sides summed, rounded) for transfer out of the browser run."""
from __future__ import annotations

import pandas as pd

from config import RES

OUT = RES / "export"


def main():
    OUT.mkdir(exist_ok=True)
    g = pd.read_csv(RES / "gradient_days.csv.gz", keep_default_na=False, na_values=[""])  # keep "null"
    keys = ["pair", "date", "full", "window", "world", "dtype", "depth"]
    agg = {c: "sum" for c in g.columns if c.startswith("sum_") or c in ("n_fills", "n_sig")}
    agg["n_seconds"] = "first"
    c = g.groupby(keys, sort=False, dropna=False).agg(agg).reset_index()
    c.round(2).to_csv(OUT / "gradient.csv", index=False)
    for f in ("day_stats.csv", "strategy_days.csv", "calibration.csv", "gamma_choice.csv"):
        if (RES / f).exists():
            pd.read_csv(RES / f).round(4).to_csv(OUT / f, index=False)


if __name__ == "__main__":
    main()
