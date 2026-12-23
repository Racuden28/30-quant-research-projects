"""Reduce the browser run to the small tables the paper and figures use, and pack them as one text
blob ("@@file" records, 4 significant digits) for copying out of the browser. `unpack` reverses it."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from config import RES

TABLES = ["gradient_table.csv", "gradient_table_null.csv", "h1_slopes.csv", "strategy_summary.csv",
          "strategy_tests.csv", "hypotheses.csv", "gamma_choice.csv", "calibration_summary.csv",
          "sample_summary.csv", "fig_stress_days.csv", "fig_by_year.csv"]


def summaries():
    c = pd.read_csv(RES / "calibration.csv")
    bc = [x for x in c.columns if x.startswith("beta")]
    cs = c.groupby("pair").agg(days=("date", "size"), A_median=("A", "median"), k_median=("k", "median"),
                               k_p10=("k", lambda v: v.quantile(.1)), k_p90=("k", lambda v: v.quantile(.9)),
                               **{b + "_median": (b, "median") for b in bc}).reset_index()
    cs.to_csv(RES / "calibration_summary.csv", index=False)
    d = pd.read_csv(RES / "day_stats.csv")
    d = d[d.window == "w"] if "window" in d else d
    ss = d.groupby(["pair", "full"]).agg(days=("date", "size"), first=("date", "min"), last=("date", "max"),
                                          mid_median=("mid", "median"), tick_bps_median=("tick_bps", "median"),
                                          spread_bps_median=("spread_bps", "median"),
                                          rv_day_bps_median=("rv_day_bps", "median"),
                                          trades_median=("trades", "median"),
                                          quote_vol_median=("quote_vol", "median"),
                                          active_sec_median=("active_sec", "median")).reset_index()
    ss.to_csv(RES / "sample_summary.csv", index=False)


def pack() -> str:
    summaries()
    out = []
    for f in TABLES:
        t = pd.read_csv(RES / f, keep_default_na=False, na_values=[""])
        out.append("@@" + f + "\n" + t.to_csv(index=False, float_format="%.4g"))
    return "".join(out)


def unpack(text: str, dest: Path = RES):
    for rec in text.split("@@")[1:]:
        head, body = rec.split("\n", 1)
        (dest / head.strip()).write_text(body)


if __name__ == "__main__":
    if sys.argv[1:2] == ["summaries"]:
        summaries()
    elif sys.argv[1:2] == ["unpack"]:
        unpack(Path(sys.argv[2]).read_text())
    else:
        s = pack()
        (RES / "packed.txt").write_text(s)
        print(len(s))
