"""Small per-day and per-year tables behind fig4 and fig6, so the figures can be redrawn from the
reduced results that leave the browser run (the per-day gradient file stays in the browser)."""
from __future__ import annotations

import pandas as pd

from config import BURN_IN_END, RES


def main():
    g = pd.read_csv(RES / "gradient_days.csv.gz", keep_default_na=False, na_values=[""])
    g = g[(g.world == "real") & (g.window == "w")]
    z = g[(g.dtype == "z") & (g.date > BURN_IN_END)]
    z = z.groupby(["pair", "date", "full", "depth"]).sum(numeric_only=True).reset_index()
    z = z[(z.depth == 1.0) & (z.n_fills > 20)]
    z = z.assign(adv_over_sig=z.sum_adv60_over_sig / z.n_sig.where(z.n_sig > 0))[["pair", "date", "full", "n_fills", "adv_over_sig"]]
    z.round(4).to_csv(RES / "fig_stress_days.csv", index=False)
    x = g[(g.dtype == "bps") & (~g.full) & (g.depth == 4)]
    x = x.groupby(["pair", "date"]).sum(numeric_only=True).reset_index()
    x["year"] = x.date.str[:4].astype(int)
    q = x.groupby(["pair", "year"]).sum(numeric_only=True).reset_index()
    q["adv_over_hs"] = -(q.sum_within + q.sum_post60) / q.sum_hs
    q["fills_per_hour"] = q.n_fills / q.n_seconds * 3600 / 2
    q["days"] = x.groupby(["pair", "year"]).size().to_numpy()
    q[["pair", "year", "days", "n_fills", "adv_over_hs", "fills_per_hour"]].round(4).to_csv(
        RES / "fig_by_year.csv", index=False)


if __name__ == "__main__":
    main()
