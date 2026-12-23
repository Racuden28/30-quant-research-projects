"""Synthetic Binance-format data with a known impact kernel, for tests and timing."""
from __future__ import annotations

import numpy as np
import pandas as pd

import impact as I


def make(path, sym="SYNUSDT", start="2020-01-01", end="2021-12-31", K=None, delta=1.0, seed=0,
         adv=1e8, sigma_bps=300.0):
    rng = np.random.default_rng(seed)
    L = I.L_DEFAULT
    if K is None:
        K = 60.0 * (1 + np.arange(L + 1) / 4.0) ** -0.5 + 10.0
    g = I.increments(K)
    days_all = pd.date_range(start, end, freq="D")
    dix = np.asarray((days_all - pd.Timestamp("1970-01-01")).days, dtype=int)
    keep = dix % 6 == 0
    shape = 1 + 0.5 * np.cos(2 * np.pi * (np.arange(1440) - 900) / 1440)
    rows = []
    daily = []
    price = 100.0
    for d, k in zip(dix, keep):
        qv = adv / 1440 * shape * np.exp(0.3 * rng.standard_normal(1440))
        e = np.zeros(1440)
        a = rng.standard_normal(1440)
        for t in range(1440):
            e[t] = (0.4 * e[t - 1] if t else 0) + a[t]
        x = 0.3 * e * qv / adv                       # signed flow as a fraction of ADV
        z = I.f_delta(x, delta)
        y = I.conv_days(z[None, :], g)[0] + (sigma_bps / np.sqrt(1440) / sigma_bps) * rng.standard_normal(1440)
        r = y * sigma_bps / 1e4
        close = price * np.exp(np.cumsum(r))
        eps = x * adv
        tbq = np.clip((qv + eps) / 2, 0, qv)
        daily.append({"date": pd.Timestamp(d * 86400, unit="s").date().isoformat(), "open": price, "high": close.max(),
                      "low": close.min(), "close": close[-1], "volume": qv.sum() / price, "quote_volume": qv.sum(),
                      "trades": 1000, "taker_buy_quote": tbq.sum()})
        if k:
            rows.append(pd.DataFrame({"open_time": (d * 86400 + np.arange(1440) * 60) * 1000, "sample_flag": 1,
                                      "close": close.astype(np.float32), "quote_volume": qv.astype(np.float32),
                                      "taker_buy_quote": tbq.astype(np.float32),
                                      "high_e5": np.full(1440, 5, np.uint16), "low_e5": np.full(1440, 5, np.uint16),
                                      "trades": np.full(1440, 10, np.uint16)}))
        price = close[-1]
    pd.concat(rows).to_parquet(path / f"binance_1m_{sym}.parquet", index=False)
    pd.DataFrame(daily).to_csv(path / f"binance_1d_{sym}.csv", index=False)
    return K
