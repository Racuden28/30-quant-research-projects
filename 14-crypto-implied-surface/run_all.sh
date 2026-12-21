#!/usr/bin/env bash
# Reproduce every number and figure in README.md from the files in data/.
# (Rebuilding data/ itself needs a browser on history.deribit.com: see src/fetch_deribit.js and
#  src/browser_extract.py. data/postgap_surface_extract.txt.gz is the in-browser output for 2024-11..2026-11.)
set -euo pipefail
cd "$(dirname "$0")/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python surface.py        # 2019-04..2023-03 daily SVI slices, constant-maturity surfaces, arbitrage checks (~10 min, 4 cores)
python postgap.py        # merge the 2024-11..2026-11 extract fitted in the browser with the same code
python dynamics.py       # H1: skew-stickiness ratio and spot-vol beta forecasts
python sticky.py         # H3: sticky strike vs sticky moneyness vs skew-stickiness rule
python premium.py        # H2: risk-neutral vs physical (break-even) smile, hedged P&L by strike
python regimes.py        # H4: by-year surface, before/after the ETF date, stress windows
python holdout.py        # headline statistics on the days not used when the design was frozen
python figures.py
cd .. && python -m pytest -q tests
