"""Shared paths, constants and small helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
COINS = ["BTC", "ETH"]
YEAR = 365.0                      # crypto trades every calendar day
TENORS = [7, 30, 90]              # constant-maturity tenors in days
ETF_DATE = "2024-01-11"           # first trading day of US spot bitcoin ETFs
# The surface is a snapshot of trades between 08:00 and 16:00 UTC; spot is sampled at 12:00 UTC.
SNAP_HOUR = 12

STRESS = {
    "Covid crash (Mar 2020)": ("2020-03-05", "2020-04-05"),
    "China mining ban (May 2021)": ("2021-05-10", "2021-06-10"),
    "Luna / 3AC (May-Jun 2022)": ("2022-05-05", "2022-06-30"),
    "FTX collapse (Nov 2022)": ("2022-11-05", "2022-12-05"),
    "Oct 2025 liquidation cascade": ("2025-10-06", "2025-11-06"),
}


def black_otm(k, w):
    """Undiscounted OTM Black price divided by the forward, at log-moneyness k = ln(K/F) and total
    variance w = sigma^2 T. Calls for k >= 0, puts for k < 0."""
    k = np.asarray(k, float)
    v = np.sqrt(np.maximum(w, 1e-300))
    d1 = -k / v + 0.5 * v
    d2 = d1 - v
    call = ndtr(d1) - np.exp(k) * ndtr(d2)
    put = np.exp(k) * ndtr(-d2) - ndtr(-d1)
    return np.where(k >= 0, call, put)


def call_delta(k, w):
    v = np.sqrt(np.maximum(w, 1e-300))
    return ndtr(-k / v + 0.5 * v)

# Deribit's public history API serves option trades only from 2024-11-21 onwards (checked 2026-12-20);
# the 2023-04-01 .. 2024-11-20 trades had been collected only up to 2023-03-31 before that cut.
GAP = ("2023-04-01", "2024-11-20")
