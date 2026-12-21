"""Merge the 2024-11-21 .. 2026-11-20 window into the results.

That window was fitted inside the browser (see browser_extract.py) and arrived as
data/postgap_surface_extract.txt.gz. This step:

  * appends its 30-day bracketing SVI slices to results/svi_slices.csv.gz (column `window` = "post"),
  * computes the 30-day constant-maturity surface statistics from them with the same cm_smile /
    smile_stats code and appends them to results/surface_cm.csv.gz (7- and 90-day tenors are not
    available after the gap: only the 30-day bracket was transferred),
  * writes the per-day arbitrage / forward-source diagnostics for both windows
    (results/surface_diagnostics.csv) and the post-gap sticky-rule ingredients
    (results/sticky_ingredients_post.csv.gz).

Run after surface.py. Idempotent: it drops any earlier post-gap rows before appending.
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from common import DATA, RES, GAP
from browser_extract import read_extract
from surface import cm_smile, smile_stats, K_GRID

TENOR = 30


def load_extract():
    with gzip.open(DATA / "postgap_surface_extract.txt.gz", "rt") as f:
        return read_extract(f.read())


def main():
    sl_post, dg_post, kd_post = load_extract()
    sl_post["window"] = "post"
    sl = pd.read_csv(RES / "svi_slices.csv.gz")
    if "window" in sl:
        sl = sl[sl.window != "post"]
    sl = sl[sl.date < GAP[0]].copy()
    sl["window"] = "pre"
    allsl = pd.concat([sl, sl_post], ignore_index=True).sort_values(["coin", "date", "T_days"])
    allsl.to_csv(RES / "svi_slices.csv.gz", index=False, float_format="%.6g")

    cm = pd.read_csv(RES / "surface_cm.csv.gz")
    cm = cm[cm.date < GAP[0]]
    rows = []
    for (date, coin), sdf in sl_post.groupby(["date", "coin"]):
        r = cm_smile(sdf, TENOR, K_GRID)
        if r is None:
            continue
        w, t1, t2 = r
        st = smile_stats(w, TENOR)
        b = sdf[sdf.T_days.isin([t1, t2])]
        st.update(date=date, coin=coin, tenor=TENOR, T_lo=t1, T_hi=t2, nq=int(b.nq.sum()),
                  rmse=float(b.rmse.mean()), F_src="browser")
        rows.append(st)
    cm = pd.concat([cm, pd.DataFrame(rows)], ignore_index=True).sort_values(["coin", "tenor", "date"])
    cm.to_csv(RES / "surface_cm.csv.gz", index=False, float_format="%.6g")

    # diagnostics for both windows in one table
    pre = sl.groupby(["date", "coin"]).agg(nsl=("T_days", "size"), nbfly=("bfly_viol", "sum"))
    fs = sl.groupby(["date", "coin"]).fsrc.value_counts().unstack(fill_value=0)
    pre = pre.join(fs.reindex(columns=["parity", "interp", "spot"], fill_value=0))
    cal = pd.read_csv(RES / "calendar_checks.csv.gz")
    cal = cal[cal.date < GAP[0]].groupby(["date", "coin"]).viol.agg(ncal="size", ncalviol="sum")
    pre = pre.join(cal).fillna(0).astype(int).reset_index()
    pre["window"] = "pre"
    dg_post["window"] = "post"
    dg = pd.concat([pre, dg_post], ignore_index=True)
    dg.to_csv(RES / "surface_diagnostics.csv", index=False)
    kd_post.to_csv(RES / "sticky_ingredients_post.csv.gz", index=False, float_format="%.6g")
    s = dg.groupby(["window", "coin"])[["nsl", "nbfly", "ncal", "ncalviol", "parity", "interp", "spot"]].sum()
    s["days"] = dg.groupby(["window", "coin"]).size()
    s["bfly_rate"] = s.nbfly / s.nsl
    s["cal_rate"] = s.ncalviol / s.ncal
    s["parity_share"] = s.parity / s.nsl
    s.to_csv(RES / "surface_diagnostics_summary.csv", float_format="%.4f")
    print(s.to_string())
    print(len(rows), "post-gap 30d surfaces")


if __name__ == "__main__":
    main()
