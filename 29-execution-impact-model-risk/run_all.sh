#!/usr/bin/env bash
# Reproduce every number and figure in README.md from the committed stage-1 fits (about 4 minutes on 4 cores).
#
# Stage 1 (impact-model fits on the raw Binance minute sample) ran in a browser under Pyodide because the
# Binance archive is not reachable from cloud machines; its output is committed in data/browser_fits/.
# With the raw blobs on disk (see src/fetch_binance_browser.js and src/fetch_data.py) replace the first
# step by:  python data.py && python fits.py
set -euo pipefail
cd "$(dirname "$0")/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python load_browser_fits.py   # stage 1 output -> results/fits_*.csv(.gz)
python execute.py 4           # stage 2: schedules x truths x coin-years, stress windows, monthly liquidity
python evaluate.py            # tables, cluster-bootstrap CIs, Holm-adjusted tests
python figures.py
cd .. && python -m pytest -q tests
