"""Turn the raw browser dumps into tidy CSVs.

Raw source (see README section 3): every BTC and ETH option trade on Deribit between 08:00 and 16:00
UTC of each day, 2019-04-01 to 2026-11-20, from history.deribit.com's public
get_last_trades_by_currency_and_time endpoint. In the browser each day's trades were aggregated to one
row per instrument (median trade IV, median index price, trade count, median trade time, and for
strikes within 6% of spot the median price in coin units) and out-of-the-money filtering was applied
(calls with K >= 0.95 S, puts with K <= 1.05 S). Hourly BTC-/ETH-PERPETUAL closes and the hourly DVOL
index come from Deribit's public chart and volatility-index endpoints.
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pandas as pd

from common import DATA

COLS = ["T_days", "K", "cp", "n", "iv", "S", "px", "tmin"]


def parse_quotes(paths):
    rows = []
    for p in paths:
        key = None
        for line in Path(p).read_text().splitlines():
            if line.startswith("##"):
                key = line[2:]
                continue
            if not line:
                continue
            f = line.split(",")
            rows.append((key[3:], key[:3], *f))
    df = pd.DataFrame(rows, columns=["date", "coin"] + COLS)
    for c in ["T_days", "K", "n", "iv", "S", "px", "tmin"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(["date", "coin", "T_days", "K", "cp"]).sort_values(["coin", "date", "T_days", "K", "cp"])
    return df


def parse_aux(path):
    perp, dvol, cur = {}, {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            kind, coin = line[1:].split()
            cur = (perp if kind == "perp" else dvol).setdefault(coin, [])
            continue
        t, v = line.split(",")
        cur.append((int(float(t)), float(v)))
    out = {}
    for name, d in [("perp", perp), ("dvol", dvol)]:
        frames = []
        for coin, rows in d.items():
            f = pd.DataFrame(rows, columns=["ts", "value"]).drop_duplicates("ts")
            f["coin"] = coin
            frames.append(f)
        f = pd.concat(frames)
        f["time"] = pd.to_datetime(f["ts"], unit="s", utc=True).dt.tz_localize(None)
        out[name] = f.pivot(index="time", columns="coin", values="value").sort_index()
    return out


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    q = parse_quotes(sorted(raw.glob("p*.txt")))
    with gzip.open(DATA / "deribit_option_quotes.csv.gz", "wt") as fh:
        q.to_csv(fh, index=False)
    aux = parse_aux(raw / "aux.txt")
    aux["perp"].to_csv(DATA / "perp_hourly.csv.gz", float_format="%.2f")
    aux["dvol"].to_csv(DATA / "dvol_hourly.csv.gz", float_format="%.2f")
    print(len(q), q.date.min(), q.date.max(), aux["perp"].shape, aux["dvol"].shape)
