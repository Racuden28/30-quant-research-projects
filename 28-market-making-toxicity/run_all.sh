#!/usr/bin/env bash
# Reproduce project 28 from the committed browser-run export (results/export/<PAIR>/*.csv).
#   ./run_all.sh          stage 2: statistics, tables, figures, tests   (~1 min)
#   ./run_all.sh --full   stage 1 too: needs the per-second tapes in data/tape/ (see fetch/README.md)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
if [[ "${1:-}" == "--full" ]]; then
  ( cd src && python3 gradient.py && python3 strategies.py && python3 export.py )
  # export.py writes results/export/ for all pairs at once when run locally
fi
( cd src
  python3 collect.py --combine     # results/export/*  ->  results/gradient_days.csv.gz, strategy_days.csv, ...
  python3 analysis.py              # H1-H6, excess (post-hoc), strategy tables
  python3 figdata.py               # small tables behind figures 4 and 6
  python3 pack.py summaries        # calibration_summary.csv, sample_summary.csv
  python3 figures.py
  python3 report.py                # tables into README.md
)
python3 -m pytest -q tests
echo "done: results/*.csv, figures/*.png"
