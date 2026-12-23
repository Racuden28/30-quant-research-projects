"""Decode the result tables copied out of the browser run (page dumps of one gzip+base64 blob,
split in numbered chunks) into results/export/{PAIR}/ and the combined files analysis.py reads."""
from __future__ import annotations

import base64
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

from config import PAIRS, RES

EXP = RES / "export"


def read_dump(path: str) -> tuple[int, int, str]:
    raw = Path(path).read_text()
    try:
        txt = "".join(x["text"] for x in json.loads(raw))
    except (json.JSONDecodeError, TypeError):
        txt = raw
    m = re.search(r"CHUNK (\d+)/(\d+) \[([A-Za-z0-9+/=\s]*)\]", txt)
    if m is None:
        raise ValueError("no chunk in " + path)
    return int(m[1]), int(m[2]), "".join(m[3].split())


def main(paths):
    parts = {}
    total = None
    for p in paths:
        i, n, b = read_dump(p)
        parts[i] = b
        total = n
    missing = [i for i in range(total) if i not in parts]
    if missing:
        raise SystemExit(f"missing chunks: {missing}")
    blob = gzip.decompress(base64.b64decode("".join(parts[i] for i in range(total)))).decode()
    for rec in blob.split("@@")[1:]:
        head, body = rec.split("\n", 1)
        pair, fname = head.strip().split("/")
        d = EXP / pair
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_text(body)
    combine()


def combine():
    out = {}
    for f in ("gradient.csv", "day_stats.csv", "strategy_days.csv", "calibration.csv", "gamma_choice.csv"):
        frames = [pd.read_csv(EXP / p / f, keep_default_na=False, na_values=[""]) for p in PAIRS if (EXP / p / f).exists()]
        if frames:
            out[f] = pd.concat(frames, ignore_index=True)
    out["gradient.csv"].to_csv(RES / "gradient_days.csv.gz", index=False)
    for f in ("day_stats.csv", "strategy_days.csv", "calibration.csv", "gamma_choice.csv"):
        if f in out:
            out[f].to_csv(RES / f, index=False)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    if sys.argv[1:] == ["--combine"]:
        combine()
    else:
        main(sys.argv[1:])
