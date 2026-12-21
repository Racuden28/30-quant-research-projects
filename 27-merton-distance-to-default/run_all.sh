#!/usr/bin/env bash
# Reproduce every number and figure in README.md from the committed data (about 2 minutes on a laptop).
# Optional: `python src/fetch_prices.py` first rebuilds the two price files from the pinned snapshot (237 MB).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/evaluate.py
python src/figures.py
python -m pytest -q tests -p no:cacheprovider
