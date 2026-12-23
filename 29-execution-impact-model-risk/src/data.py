"""Load the Binance minute sample, build ex-ante normalisations and run data checks.

Everything a model sees at day d is computable at the start of day d:
    ADV_d    mean daily quote volume over days d-30 .. d-1
    sigma_d  EWMA (lambda = 0.94) daily log-return volatility using returns up to day d-1, in bps
Minute series (UTC day, minute 0..1439):
    r_t = 1e4 * log(close_t / close_{t-1})       (t >= 1 only, sampled days are not consecutive)
    eps_t = taker_buy_quote_t - (quote_volume_t - taker_buy_quote_t)
    y_t = r_t / sigma_d ,  x_t = eps_t / ADV_d
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("EXEC_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("EXEC_RESULTS", ROOT / "results"))
COINS = os.environ.get("EXEC_COINS", "BTCUSDT,ETHUSDT,XRPUSDT,LTCUSDT,LINKUSDT,DOGEUSDT").split(",")
STRESS = {"COVID crash": ("2020-03-09", "2020-03-20"), "May-2021 crash": ("2021-05-17", "2021-05-24"),
          "Terra/LUNA": ("2022-05-07", "2022-05-16"), "FTX": ("2022-11-06", "2022-11-14"),
          "Yen carry unwind": ("2024-08-02", "2024-08-07"), "Oct-2025 liquidations": ("2025-10-09", "2025-10-13")}


@dataclass
class Coin:
    sym: str
    days: np.ndarray        # int day index since 1970-01-01
    flag: np.ndarray        # 1 regular sample, 2 stress only, 3 both
    close: np.ndarray       # (D, 1440)
    qv: np.ndarray
    tbq: np.ndarray
    trades: np.ndarray
    hl_e5: np.ndarray       # (high - low)/close in 1e-5 units
    adv: np.ndarray         # (D,)  ex ante, quote currency
    sigma: np.ndarray       # (D,)  ex ante, bps per day
    daily: pd.DataFrame

    @property
    def dates(self):
        return pd.to_datetime(self.days * 86400, unit="s")

    def r_bps(self):
        lp = np.log(self.close.astype(float))
        r = np.full(lp.shape, np.nan)
        r[:, 1:] = 1e4 * np.diff(lp, axis=1)
        return r

    def eps(self):
        return 2 * self.tbq.astype(float) - self.qv.astype(float)


def ex_ante_daily(daily: pd.DataFrame):
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").asfreq("D")
    qv = d["quote_volume"].astype(float)
    adv = qv.rolling(30, min_periods=20).mean().shift(1)
    lr = np.log(d["close"].astype(float)).diff() * 1e4
    var = lr.pow(2).ewm(alpha=0.06, min_periods=20, ignore_na=True).mean().shift(1)
    return pd.DataFrame({"adv": adv, "sigma": np.sqrt(var), "qv": qv, "lr": lr, "close": d["close"]})


REC = 5 + 1440 * 18
RAW_DTYPE = np.dtype([("day", "<i4"), ("flag", "u1"), ("close", "<f4", 1440), ("qv", "<f4", 1440),
                      ("tbq", "<f4", 1440), ("hi", "<u2", 1440), ("lo", "<u2", 1440), ("nt", "<u2", 1440)])
assert RAW_DTYPE.itemsize == REC


def decode(raw: bytes):
    """Split a decompressed transfer blob (see fetch_binance_browser.js) into minute records and daily bars."""
    cut = raw.rfind(b"\n#DAILY\n")
    rec = np.frombuffer(raw[:cut], RAW_DTYPE)
    daily = pd.read_csv(io.StringIO(raw[cut + 8:].decode())).drop_duplicates("date").sort_values("date")
    return rec, daily


def make_coin(sym, rec, daily) -> Coin:
    o = np.argsort(rec["day"], kind="stable")
    rec = rec[o]
    days = rec["day"].astype(np.int64)
    ex = ex_ante_daily(daily)
    dts = pd.to_datetime(days * 86400, unit="s")
    hl = rec["hi"].astype(np.float32) + rec["lo"].astype(np.float32)
    return Coin(sym, days, rec["flag"], rec["close"], rec["qv"], rec["tbq"], rec["nt"], hl,
                ex["adv"].reindex(dts).to_numpy(), ex["sigma"].reindex(dts).to_numpy(), ex)


def load_coin(sym) -> Coin:
    """data/binance_raw_<SYM>.bin.gz is the browser transfer blob, kept verbatim (gzip of packed records)."""
    raw = gzip.decompress((DATA / f"binance_raw_{sym}.bin.gz").read_bytes())
    return make_coin(sym, *decode(raw))


def intraday_shape(coin: Coin, idx, smooth=31):
    """Relative volume intensity by minute of day (mean 1) and day-of-week factor, from days idx."""
    qv = coin.qv[idx].astype(float)
    tot = np.nansum(qv, axis=1, keepdims=True)
    share = np.nanmean(qv / tot, axis=0) * 1440
    k = np.ones(smooth) / smooth
    ext = np.r_[share[-smooth:], share, share[:smooth]]
    s = np.convolve(ext, k, mode="same")[smooth:-smooth]
    s = s / s.mean()
    dow = pd.to_datetime(coin.days[idx] * 86400, unit="s").dayofweek.to_numpy()
    rel = tot[:, 0] / coin.adv[idx]
    f = np.array([np.nanmean(rel[dow == k]) if np.any(dow == k) else np.nan for k in range(7)])
    f = f / np.nanmean(f)
    return s, f


def intensity(coin: Coin, idx, shape, dowf):
    dow = pd.to_datetime(coin.days[idx] * 86400, unit="s").dayofweek.to_numpy()
    return dowf[dow][:, None] * shape[None, :]


def checks(coins=None):
    """Data checks, one row per coin (run where the minute data are; results/data_checks.csv)."""
    rows = []
    for s in coins or COINS:
        c = load_coin(s)
        reg = (c.flag & 1) > 0
        ok = reg & np.isfinite(c.adv) & np.isfinite(c.sigma)
        r = c.r_bps()
        qv = c.qv.astype(float)
        imb = np.where(qv > 0, c.eps() / np.where(qv > 0, qv, 1), np.nan)
        rows.append({"coin": s, "first_day": str(c.dates[0].date()), "last_day": str(c.dates[-1].date()),
                     "days_regular": int(reg.sum()), "days_usable": int(ok.sum()), "days_stress_only": int((c.flag == 2).sum()),
                     "missing_minute_share": float((~np.isfinite(c.close[reg])).mean()),
                     "zero_volume_minute_share": float(np.nanmean(qv[reg] == 0)),
                     "median_ADV_musd": float(np.nanmedian(c.adv[ok]) / 1e6), "median_sigma_bps": float(np.nanmedian(c.sigma[ok])),
                     "abs_minute_return_gt_300bps_per_million": float(np.nanmean(np.abs(r[reg]) > 300) * 1e6),
                     "mean_minute_imbalance": float(np.nanmean(imb[reg])), "median_trades_per_minute": float(np.nanmedian(c.trades[reg]))})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "data_checks.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    checks()
