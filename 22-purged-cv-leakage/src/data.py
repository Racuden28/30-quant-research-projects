"""Build the clean FX panel from the raw Yahoo download.

Raw file: data/raw/yahoo_fx_ohlc.txt.gz (Yahoo chart API, daily, fetched 2026-11-23 through a
browser because Yahoo is blocked from the cloud; see fetch_data.js). Output: data/fx_panel.csv.gz,
log returns of each currency against the US dollar (positive = the foreign currency appreciated).

Cleaning, in order (counts are printed and saved to results/data_checks.csv):
1. date each bar in London time (Yahoo stamps FX bars at 00:00 London, i.e. 23:00 UTC of the
   previous day in summer; read naively, a seventh of the sample lands on Sundays), keep
   Monday-Friday and one close per date;
2. orient every pair as USD per unit of foreign currency (invert the "XXX=X" quotes);
3. remove runs of off-market quotes with a centred Hampel filter (see hampel), then
   remove spike-and-revert bad ticks: a close whose return is |r| > max(6 sigma_local, 3%) AND
   whose next return undoes at least 70% of it is set to missing (iterated until none remain);
4. carry the last price over gaps of at most 3 business days, so returns on those days are 0 and
   a long outage produces missing returns rather than a fake jump.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "yahoo_fx_ohlc.txt.gz"
OUT = ROOT / "data" / "fx_panel.csv.gz"

# 27 currencies vs USD. Dropped: CNY (hard peg until 2005 and 2008-10, 11% zero-return days)
# and the three EUR crosses (not USD-based; they are linear combinations of the others).
DIRECT = ["EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X"]  # already USD per foreign unit
G10 = ["EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF", "SEK", "NOK", "DKK"]
EM = ["MXN", "BRL", "ZAR", "TRY", "INR", "KRW", "SGD", "PLN", "HUF", "CZK", "CLP", "COP", "IDR",
      "THB", "PHP", "TWD", "ILS", "MYR"]
CCYS = G10 + EM
START, END = "2004-01-01", "2026-11-20"


def symbol(ccy: str) -> str:
    return f"{ccy}USD=X" if f"{ccy}USD=X" in DIRECT else f"{ccy}=X"


def parse_raw(path: Path = RAW) -> dict[str, pd.Series]:
    out, cur, rows = {}, None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith("BEGIN_"):
                cur, rows = line[6:], []
            elif line.startswith("END_"):
                df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"])
                c = pd.to_numeric(df["c"].replace("null", np.nan))
                idx = pd.to_datetime(df["t"].astype(np.int64) + 7200, unit="s").dt.normalize()  # bars are stamped at London midnight (23:00 UTC in summer)
                out[cur] = pd.Series(c.values, idx).groupby(level=0).last()
                cur = None
            elif cur:
                rows.append(line.split(","))
    return out


def despike(p: pd.Series, k: float = 6.0, floor: float = 0.03, revert: float = 0.7) -> tuple[pd.Series, int]:
    """Remove isolated bad ticks (a jump that the next day undoes). Returns cleaned prices, count."""
    p = p.copy()
    n_removed = 0
    for _ in range(20):
        s = p.dropna()
        r = np.log(s).diff()
        sig = r.abs().rolling(63, min_periods=20).median().shift(1) * 1.4826
        thr = np.maximum(k * sig.fillna(r.abs().median() * 1.4826), floor)
        nxt = r.shift(-1)
        bad = (r.abs() > thr) & (np.sign(nxt) == -np.sign(r)) & (nxt.abs() >= revert * r.abs())
        if not bad.any():
            break
        p.loc[bad[bad].index] = np.nan
        n_removed += int(bad.sum())
    return p, n_removed


def hampel(p: pd.Series, half: int = 5, k: float = 8.0, floor: float = 0.04) -> tuple[pd.Series, int]:
    """Remove runs of bad quotes that a one-day spike filter misses (e.g. IDR stuck at a stale
    9,612 on 4 of 6 days in Dec-2013 while the market traded near 11,900). A close is bad if its
    log price is more than max(k local sigmas, floor) from the median of the 2*half+1 closes
    centred on it. A genuine permanent jump (CHF, 15-Jan-2015) is not flagged, because the median
    of the centred window sits on the new level from the jump day on."""
    s = np.log(p.dropna())
    med = s.rolling(2 * half + 1, center=True, min_periods=half + 1).median()
    sig = (s.diff().abs().rolling(126, center=True, min_periods=20).median() * 1.4826).bfill().ffill()
    bad = (s - med).abs() > np.maximum(k * sig * np.sqrt(half), floor)
    q = p.copy()
    q.loc[bad[bad].index] = np.nan
    return q, int(bad.sum())


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = parse_raw()
    bdays = pd.bdate_range(START, END)
    prices, checks = {}, []
    for ccy in CCYS:
        s = raw[symbol(ccy)]
        s = s[(s.index.dayofweek < 5) & (s > 0)]
        if symbol(ccy) not in DIRECT:
            s = 1.0 / s
        s, n_ham = hampel(s.loc["2003-06-01":END])
        s, n_spk = despike(s)
        s = s.reindex(bdays)
        n_missing = int(s.isna().sum())
        s = s.ffill(limit=3)
        prices[ccy] = s
        r = np.log(s).diff()
        checks.append(dict(ccy=ccy, group="G10" if ccy in G10 else "EM", first=str(s.first_valid_index().date()),
                           runs_removed=n_ham, spikes_removed=n_spk, missing_closes=n_missing,
                           zero_return_share=round(float((r == 0).mean()), 4),
                           ann_vol=round(float(r.std() * np.sqrt(252)), 4),
                           max_abs_ret=round(float(r.abs().max()), 4),
                           max_abs_date=str(r.abs().idxmax().date())))
    P = pd.DataFrame(prices)
    R = np.log(P).diff().iloc[1:]
    return R, pd.DataFrame(checks)


def load_returns() -> pd.DataFrame:
    return pd.read_csv(OUT, index_col=0, parse_dates=True)


if __name__ == "__main__":
    R, chk = build()
    R.round(8).to_csv(OUT, compression="gzip")
    (ROOT / "results").mkdir(exist_ok=True)
    chk.to_csv(ROOT / "results" / "data_checks.csv", index=False)
    print(chk.to_string(index=False))
    print(R.shape, R.index.min().date(), R.index.max().date())
