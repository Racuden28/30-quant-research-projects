#!/usr/bin/env bash
# Reproduce every number and figure in README.md (about 75 minutes on 4 cores; training is most of it)
set -euo pipefail
cd "$(dirname "$0")/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiment.py a   # 136 trainings, cached in ../cache/models (skipped if already there)
python experiment.py b   # tune classical rules, score every policy in-world, on real S&P 500 and on 7 ETFs
export OMP_NUM_THREADS=4
python hindsight.py      # the best classical rule chosen in hindsight on the real test options
python analysis.py       # tables, bootstrap tests, sim-to-real gap, decades, stress, transfer, seeds
python distill.py        # what the network learned: leaning-band copies
python guardrail.py      # positions clipped to [0, 1]
python figures.py
cd .. && python -m pytest -q tests
