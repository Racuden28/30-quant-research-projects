"""Shared configuration for project 28 (paths, universe, grids)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
for _p in (DATA, RES, FIG):
    _p.mkdir(exist_ok=True)

PAIRS = ["BTCUSDT", "ETHUSDT", "DOGEUSDT", "ETHBTC", "LTCBTC"]
PAIR_LABEL = {"BTCUSDT": "BTC/USDT", "ETHUSDT": "ETH/USDT", "DOGEUSDT": "DOGE/USDT",
              "ETHBTC": "ETH/BTC", "LTCBTC": "LTC/BTC"}
# Stress days (full 24 h UTC). Regular sample days: every 27th day from 2019-01-02, 12:00-18:00 UTC.
STRESS = {
    "2020-03-12": "COVID crash", "2020-03-13": "COVID crash", "2021-05-19": "May-2021 crash",
    "2022-05-09": "LUNA/UST", "2022-05-12": "LUNA/UST", "2022-06-13": "Celsius/3AC",
    "2022-11-08": "FTX", "2022-11-09": "FTX", "2023-03-11": "USDC de-peg (SVB)",
    "2024-08-05": "Yen carry unwind", "2025-04-07": "Tariff shock", "2025-10-10": "Oct-2025 liquidation cascade",
}
# Quote depths (half-spread from the mid, in basis points) for the toxicity gradient.
DELTA_GRID_BPS = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
HORIZONS = [1, 5, 10, 30, 60, 300]          # markout horizons, seconds after the fill second
MAIN_H = 60                                  # pre-registered main horizon
FEES_BPS = [0.0, 1.0, 2.0, 7.5, 10.0]        # maker fee per fill, bps of notional
BURN_IN_END = "2019-12-31"                   # calibration-only period (pre-registered)
SEED = 28
