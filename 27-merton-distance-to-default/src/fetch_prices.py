"""Rebuild data/raw/monthly_equity.csv.gz and data/raw/split_days.csv.gz from the pinned price snapshot.

The two committed files are enough to reproduce every result; this script shows where they come from.

    python src/fetch_prices.py            # downloads ~237 MB once into data/cache/ (git-ignored)

Source: github.com/Johnbrick123/sp500-data, release tag snapshot-2026-12, asset prices.parquet: daily prices
for every stock that was ever an S&P 500 member, its history continuing after it left the index (CRSP,
Tiingo, Quandl WIKI and Yahoo rows, labelled in column `source`). The file is pinned by SHA-256 because the
`data` tag of the same repository is rebuilt every month.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import urllib.request

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prices  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = pathlib.Path(os.environ.get("P27_CACHE", ROOT / "data" / "cache"))
URL = "https://github.com/Johnbrick123/sp500-data/releases/download/snapshot-2026-12/prices.parquet"
SHA256 = "d078a56d7b1c36ebe5119023adc65dbce778eabf29304529607d8be417e6b395"
START = "2007-01-01"          # 2.5 years of warm-up before the first forecast month (2009-12)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_snapshot() -> pathlib.Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "prices_snapshot-2026-12.parquet"
    if not path.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, path)
    got = sha256(path)
    if got != SHA256:
        raise SystemExit(f"checksum mismatch for {path}: {got}")
    return path


def main():
    labels = pd.read_csv(RAW / "label_cik.csv").ticker.unique()
    px = pd.read_parquet(get_snapshot(), filters=[("ticker", "in", list(labels))])
    # split days: every non-trivial split multiplier, whatever the row source (1 and 0 both mean "no split")
    sp = px[(px.stock_splits > 0) & (px.stock_splits != 1)][["ticker", "date", "stock_splits"]]
    sp = sp.rename(columns={"ticker": "label", "stock_splits": "mult"}).sort_values(["label", "date"])
    sp.to_csv(RAW / "split_days.csv.gz", index=False)
    m = prices.monthly_features(px[px.date >= START])
    m = m[m.month_end >= "2007-06-30"]
    m.to_csv(RAW / "monthly_equity.csv.gz", index=False)
    print(f"{len(m):,} label-months for {m.label.nunique()} labels; {len(sp):,} split days")


if __name__ == "__main__":
    main()
