"""Load the compact per-second trade tape produced by fetch/fetch_binance.js.

Each day file `data/tape/{PAIR}_{YYYY-MM-DD}_{W|F}.csv.gz` holds one row per second that had at
least one trade (W = 12:00-18:00 UTC window, F = full UTC day). Columns, all prices in integer
ticks relative to the previous row's last print (the first row is relative to `ref0`):

    ds, min_sell, max_buy, last_sell, last_buy, vol_buy, vol_sell, n_buy, n_sell

"sell" = seller-initiated print (the buyer was the resting maker: isBuyerMaker = True), so
min_sell is the lowest price at which resting bids were hit in that second; max_buy is the
highest price at which resting asks were lifted.
"""
from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from config import DATA, PAIRS, STRESS

TAPE = DATA / "tape"
_HDR = re.compile(r"#tick=([0-9.e-]+);d=(\d+);ref0=(-?\d+);s0=(\d+);rows=(\d+)")


@dataclass
class Day:
    pair: str
    date: str
    full: bool
    tick: float            # price tick
    s0: int                # first second of the window (seconds after 00:00 UTC)
    mid: np.ndarray        # mid proxy at the END of each second (price), NaN before first two-sided print
    lo: np.ndarray         # lowest seller-initiated print in the second (inf if none)
    hi: np.ndarray         # highest buyer-initiated print in the second (-inf if none)
    vb: np.ndarray         # buyer-initiated base volume
    vs: np.ndarray         # seller-initiated base volume
    nb: np.ndarray
    ns: np.ndarray
    bidp: np.ndarray       # last seller-initiated print, carried forward (bid proxy)
    askp: np.ndarray       # last buyer-initiated print, carried forward (ask proxy)
    n_trades: int

    @property
    def stress(self) -> bool:
        return self.date in STRESS


def parse_text(txt: str):
    """Parse one encoded day; return header dict and a (n, 9) float array with absolute ticks."""
    first, rest = txt.split("\n", 1) if "\n" in txt else (txt, "")
    m = _HDR.match(first)
    if m is None:
        raise ValueError("bad header: " + first[:80])
    tick, d, ref0, s0, rows = float(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5])
    hdr = dict(tick=round(tick, d), d=d, ref0=ref0, s0=s0, rows=rows)
    if not rest.strip():
        return hdr, np.zeros((0, 9))
    a = pd.read_csv(io.StringIO(rest), header=None, names=list("abcdefghi"), dtype=float).to_numpy()
    sec = np.cumsum(a[:, 0]) - 1
    # rebuild absolute tick prices: ref for row i = last print of row i-1 (last_buy, else last_sell)
    n = len(a)
    out = np.empty((n, 9))
    out[:, 0] = sec
    ref = float(ref0)
    for i in range(n):  # python loop; fine for <=86,400 rows
        r = a[i]
        out[i, 1:5] = r[1:5] + ref
        lb, ls = r[4], r[3]
        ref = (lb + ref) if lb == lb else (ls + ref)
    out[:, 5:] = a[:, 5:]
    return hdr, out


def _fast_parse(txt: str):
    """Vectorised version of parse_text (identical output; tested)."""
    first, rest = txt.split("\n", 1) if "\n" in txt else (txt, "")
    m = _HDR.match(first)
    tick, d, ref0, s0, rows = float(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5])
    hdr = dict(tick=round(tick, d), d=d, ref0=ref0, s0=s0, rows=rows)
    if not rest.strip():
        return hdr, np.zeros((0, 9))
    a = pd.read_csv(io.StringIO(rest), header=None, names=list("abcdefghi"), dtype=float).to_numpy()
    sec = np.cumsum(a[:, 0]) - 1
    step = np.where(np.isnan(a[:, 4]), a[:, 3], a[:, 4])     # ref increment carried by each row
    ref = ref0 + np.concatenate([[0.0], np.cumsum(step)[:-1]])
    out = np.empty_like(a)
    out[:, 0] = sec
    out[:, 1:5] = a[:, 1:5] + ref[:, None]
    out[:, 5:] = a[:, 5:]
    return hdr, out


def build_day(pair: str, date: str, full: bool, txt: str) -> Day:
    hdr, a = _fast_parse(txt)
    S = 86400 if full else 21600
    tick = hdr["tick"]
    lo = np.full(S, np.inf)
    hi = np.full(S, -np.inf)
    ls = np.full(S, np.nan)
    lb = np.full(S, np.nan)
    vb = np.zeros(S)
    vs = np.zeros(S)
    nb = np.zeros(S, dtype=np.int32)
    ns = np.zeros(S, dtype=np.int32)
    if len(a):
        s = a[:, 0].astype(int)
        ok = (s >= 0) & (s < S)
        s, a = s[ok], a[ok]
        lo[s] = np.where(np.isnan(a[:, 1]), np.inf, a[:, 1] * tick)
        hi[s] = np.where(np.isnan(a[:, 2]), -np.inf, a[:, 2] * tick)
        ls[s] = a[:, 3] * tick
        lb[s] = a[:, 4] * tick
        vb[s], vs[s] = a[:, 5], a[:, 6]
        nb[s], ns[s] = a[:, 7], a[:, 8]
    bidp = pd.Series(ls).ffill().to_numpy()
    askp = pd.Series(lb).ffill().to_numpy()
    # last print of each second (buy preferred if both; order inside a second is unknown)
    lastp = np.where(~np.isnan(lb) & ~np.isnan(ls), 0.5 * (lb + ls), np.where(np.isnan(lb), ls, lb))
    lastp = pd.Series(lastp).ffill().to_numpy()
    ok2 = bidp < askp
    mid = np.where(ok2, 0.5 * (bidp + askp), lastp)
    return Day(pair, date, full, tick, hdr["s0"], mid, lo, hi, vb, vs, nb, ns, bidp, askp, hdr["rows"])


def day_keys(pair: str | None = None) -> pd.DataFrame:
    rows = []
    for f in sorted(TAPE.glob("*.csv.gz")):
        p, d, w = f.name[:-7].split("_")
        if pair is None or p == pair:
            rows.append(dict(pair=p, date=d, full=(w == "F"), path=str(f)))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["pair", "date", "full"]).reset_index(drop=True)
    return df


@lru_cache(maxsize=64)
def load_day(pair: str, date: str, full: bool) -> Day:
    f = TAPE / f"{pair}_{date}_{'F' if full else 'W'}.csv.gz"
    with gzip.open(f, "rt") as fh:
        return build_day(pair, date, full, fh.read())


def window_slice(day: Day) -> slice:
    """Full days are cut to the same 12:00-18:00 UTC window for like-for-like comparisons."""
    if day.full:
        return slice(43200, 64800)
    return slice(0, len(day.mid))


if __name__ == "__main__":
    k = day_keys()
    print(k.groupby(["pair", "full"]).size())
    print("pairs:", PAIRS)
