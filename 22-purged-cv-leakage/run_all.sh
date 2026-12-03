#!/usr/bin/env bash
# Reproduce every number and figure in README.md from the committed data.
# About 75 minutes on 4 cores (the main ladder is ~40 min). Jobs are checkpointed in
# results/cache, so an interrupted run resumes where it stopped.
# To re-download the raw FX data first, see src/fetch_data.js (needs a desktop browser).
set -euo pipefail
cd "$(dirname "$0")/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python data.py                 # clean panel + data checks
python experiment.py main 4    # 6 origins x 7 tasks x 3 families x 3 capacities, 7 CV schemes + holdout
python experiment.py null 4    # 4 null worlds (dates shuffled), middle capacity
python experiment.py embargo 4 # embargo sweep 0..252 days
python experiment.py fast 4    # ablation: fast features only
python cpcv_check.py           # CPCV pooled vs per-block scoring
python analysis.py             # tables, hypotheses (Holm), stress windows, CIs
python figures.py
cd .. && python -m pytest -q tests
