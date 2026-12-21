"""Build the firm-month panel from the raw files in data/raw.

Inputs (all in data/raw):
  monthly_equity.csv.gz     month-end equity features per S&P-ever label (src/prices.py on the pinned parquet)
  split_days.csv.gz         every split day per label with its share multiplier (to roll share counts forward)
  label_cik.csv             label -> SEC CIK
  sec_edgar_compact.txt.gz  EDGAR extract: names/SIC, 8-K items, point-in-time balance sheets and share counts
  ../events_verified.csv    hand-checked bankruptcy filings per CIK (see README, Data)
  fred_dgs3mo_monthend.csv  3-month T-bill yield, month end

Timing rule (no look-ahead): a balance sheet for period end X is usable from the filing date of the FIRST
10-K/10-Q whose report date is X. Values come from the frames API, which keeps the latest filed value for X
(a restated value can therefore leak in; restatements of total assets/liabilities are rare - see Limitations).
Share counts are usable from the filing date of the filing that reports them and are rolled forward through
later splits before being multiplied by the as-traded month-end price.
"""
from __future__ import annotations

import gzip
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STALE_BS_MONTHS = 15          # a balance sheet older than this (period end) is not used
MIN_PRICE_DAYS = 126


def _d6(x: pd.Series) -> pd.Series:
    return pd.to_datetime(x, format="%y%m%d", errors="coerce")


def load_compact():
    """Parse data/raw/sec_edgar_compact.txt.gz (built in the browser from EDGAR, see fetch/README.md).

    Row types (N and E tab-separated, B and S comma-separated):
      N  cik, name, tickers, SIC, former names                       (submissions JSON)
      E  cik, filed, form, items, accession                          (8-Ks with items 1.01-3.01 of interest)
      B  cik, period end, available, TA, TL, LC, equity, debt_cur, debt_lt   ($ millions, XBRL frames)
      S  cik, share date, available, priority (0 = cover page dei, 1 = balance sheet), shares (thousands)
    "available" is the filing date of the first 10-K/10-Q whose report date equals the period end.
    """
    N, E, B, S = [], [], [], []
    with gzip.open(RAW / "sec_edgar_compact.txt.gz", "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("B,"):
                B.append(line.split(",")[1:])
            elif line.startswith("S,"):
                S.append(line.split(",")[1:])
            elif line.startswith("N\t"):
                N.append((line.split("\t") + [""] * 6)[1:6])
            elif line.startswith("E\t"):
                E.append((line.split("\t") + [""] * 6)[1:6])
    N = pd.DataFrame(N, columns=["cik", "name", "tickers", "sic", "former"])
    E = pd.DataFrame(E, columns=["cik", "filed", "form", "items", "accn"])
    B = pd.DataFrame(B, columns=["cik", "end", "avail", "TA", "TL", "LC", "EQ", "debt_cur", "debt_lt"])
    S = pd.DataFrame(S, columns=["cik", "sh_date", "sh_avail", "prio", "shares"])
    for d in (N, E, B, S):
        d["cik"] = d.cik.astype(int)
    N["sic"] = pd.to_numeric(N.sic, errors="coerce")
    E["filed"] = pd.to_datetime(E.filed)
    for c in ["TA", "TL", "LC", "EQ", "debt_cur", "debt_lt"]:
        B[c] = pd.to_numeric(B[c], errors="coerce")
    B["end"], B["avail"] = _d6(B.end), _d6(B.avail)
    S["sh_date"], S["sh_avail"] = _d6(S.sh_date), _d6(S.sh_avail)
    S["shares"] = pd.to_numeric(S.shares, errors="coerce")
    return N, E, B, S


def balance_sheets(B: pd.DataFrame) -> pd.DataFrame:
    """Default points from the point-in-time balance sheets (all amounts in $ millions)."""
    b = B.dropna(subset=["end", "avail"]).copy()
    # a filing-date match that precedes the period end is a matching error, never a usable date
    b = b[b.avail >= b.end]
    b["TL"] = b.TL.fillna(b.TA - b.EQ)
    b["classified"] = b.LC.notna()
    # KMV default point: short-term liabilities + half of the long-term ones; 0.75 TL if unclassified
    b["F"] = np.where(b.classified, b.LC + 0.5 * (b.TL - b.LC), 0.75 * b.TL)
    # robustness: debt-only default point in the Bharath-Shumway (Compustat) convention
    b["F_debt"] = b.debt_cur.fillna(0) + 0.5 * b.debt_lt.fillna(0)
    b = b[(b.TA > 0) & (b.TL > 0) & (b.F > 0)]
    b = b.rename(columns={"end": "bs_end", "avail": "bs_avail"})
    return b[["cik", "bs_end", "bs_avail", "TA", "TL", "LC", "F", "F_debt", "classified"]].sort_values(["cik", "bs_avail"])


def share_counts(S: pd.DataFrame) -> pd.DataFrame:
    s = S.dropna(subset=["sh_date", "sh_avail"]).copy()
    # a count cannot be known before the date it refers to (20 rows have a filing date before the count date)
    s["sh_avail"] = s[["sh_avail", "sh_date"]].max(axis=1)
    s = s[s.shares > 0].sort_values(["cik", "sh_avail", "prio"]).drop_duplicates(["cik", "sh_avail"], keep="first")
    return s[["cik", "sh_date", "sh_avail", "shares"]]


def split_index(splits: pd.DataFrame) -> pd.DataFrame:
    s = splits.sort_values(["label", "date"]).copy()
    s["cum"] = s.groupby("label").mult.cumprod()
    return s


def cum_split(sidx: pd.DataFrame, label_dates: pd.DataFrame) -> np.ndarray:
    """Cumulative split multiplier of each (label, date) row: product of multipliers dated <= date."""
    res = np.ones(len(label_dates))
    if len(sidx) == 0:
        return res
    for lab, idx in label_dates.groupby("label").groups.items():
        s = sidx[sidx.label == lab]
        if len(s) == 0:
            continue
        pos = np.searchsorted(s.date.values, label_dates.loc[idx, "date"].values, side="right")
        cum = np.r_[1.0, s.cum.values]
        res[label_dates.index.get_indexer(idx)] = cum[pos]
    return res


def clean_share_units(p: pd.DataFrame, tol: float = 3.0) -> pd.DataFrame:
    """Drop firm-months whose share count is a unit error (XBRL scale slips: x1000, /1000, single class only).

    Trailing rule, no look-ahead: a split-free share count that differs by more than `tol`x from the median of
    the firm's last 12 accepted months is rejected, unless the previous month already carried the same new
    count (two different filings agreeing = a genuine change, e.g. a merger)."""
    # hard bounds first: an S&P-sized company has between 1 million and 60 billion shares (YRC Worldwide had 48 billion in 2011) (counts in thousands)
    p = p[(p.shares_adj >= 1e3) & (p.shares_adj <= 6e7)]
    p = p.sort_values(["cik", "date"]).reset_index(drop=True)
    keep = np.ones(len(p), bool)
    vals, avs = p.shares_base.values, p.sh_avail.values
    for _, idx in p.groupby("cik").indices.items():
        acc, rej_val, rej_av = [], None, None
        for k in idx:
            v, av = vals[k], avs[k]
            if not acc:
                acc.append(v)
                continue
            med = np.median(acc[-12:])
            dec = abs(np.log10(v / med))
            if 2.7 < dec < 3.3 or 5.7 < dec < 6.3:    # x1000 / x1e6 scale slip: never a genuine change
                keep[k] = False
                continue
            if abs(np.log(v / med)) <= np.log(tol):
                acc.append(v)
                rej_val = rej_av = None
                continue
            if rej_val is not None and av != rej_av and abs(np.log(v / rej_val)) < np.log(1.2):
                acc = [v]                       # a second, later filing confirms the new level
                rej_val = rej_av = None
                continue
            keep[k] = False
            if rej_val is None or av != rej_av:
                rej_val, rej_av = v, av
    return p[keep]


def drop_mismatched_firms(p: pd.DataFrame, lo: float = 0.002, hi: float = 50.0) -> pd.DataFrame:
    """A ticker mapped to the wrong SEC registrant shows up as an absurd lifetime market-to-book of assets."""
    r = (p.E / p.TA).groupby(p.cik).median()
    bad = r[(r < lo) | (r > hi)].index
    return p[~p.cik.isin(bad)]


def build_panel() -> pd.DataFrame:
    N, E, B, S = load_compact()
    bs, sh = balance_sheets(B), share_counts(S)
    eq = pd.read_csv(RAW / "monthly_equity.csv.gz", parse_dates=["date", "month_end", "last_trade"])
    lc = pd.read_csv(RAW / "label_cik.csv")[["ticker", "cik"]].rename(columns={"ticker": "label"})
    eq = eq.merge(lc, on="label", how="inner")
    eq = eq[(eq.month_end >= "2009-12-31") & (eq.n_days >= MIN_PRICE_DAYS)].copy()
    # point-in-time balance sheet and share count (merge_asof on availability date)
    eq = eq.sort_values("date").reset_index(drop=True)
    p = pd.merge_asof(eq, bs.sort_values("bs_avail"), left_on="date", right_on="bs_avail", by="cik", direction="backward")
    p = pd.merge_asof(p.sort_values("date"), sh.sort_values("sh_avail"), left_on="date", right_on="sh_avail", by="cik",
                      direction="backward")
    p = p[(p.month_end - p.bs_end).dt.days <= STALE_BS_MONTHS * 31]
    p = p[(p.date - p.sh_date).dt.days <= STALE_BS_MONTHS * 31]
    # roll the share count forward through splits between its date and the price date
    spl = split_index(pd.read_csv(RAW / "split_days.csv.gz", parse_dates=["date"]))
    p = p.reset_index(drop=True)
    c_now = cum_split(spl, p[["label", "date"]])
    c_then = cum_split(spl, p[["label"]].assign(date=p.sh_date))
    p["shares_adj"] = p.shares * c_now / c_then
    p["shares_base"] = p.shares / c_then                # split-free share count (comparable across time)
    p = clean_share_units(p)
    p["E"] = p.close_raw * p.shares_adj / 1e3          # $ millions (shares are in thousands)
    rf = pd.read_csv(RAW / "fred_dgs3mo_monthend.csv")
    rf["month_end"] = pd.PeriodIndex(rf.month, freq="M").to_timestamp(how="end").normalize()
    p = p.merge(rf[["month_end", "dgs3mo_pct"]], on="month_end", how="left")
    p["rf"] = np.log1p(p.dgs3mo_pct / 100)
    p = p.merge(N[["cik", "name", "sic"]], on="cik", how="left")
    p = drop_mismatched_firms(p)
    # one row per firm-month (a CIK can carry two labels, e.g. a ticker re-used after a rename)
    p = p.sort_values(["cik", "month_end", "n_days"]).drop_duplicates(["cik", "month_end"], keep="last")
    return p.rename(columns={"month_end": "date_m"})


def label_events(p: pd.DataFrame, events: pd.DataFrame, horizons=(3, 6, 12, 24)) -> pd.DataFrame:
    """y_h = 1 if the firm's verified bankruptcy filing falls in (t, t + h months]. Rows on or after the event
    are dropped (a firm leaves the sample at its event)."""
    ev = events.groupby("cik").event_date.min()
    p = p.copy()
    p["event_date"] = p.cik.map(ev)
    p = p[p.event_date.isna() | (p.date_m < p.event_date)]
    for h in horizons:
        lim = p.date_m + pd.DateOffset(months=h)
        p[f"y{h}"] = (p.event_date.notna() & (p.event_date <= lim)).astype(int)
    return p
