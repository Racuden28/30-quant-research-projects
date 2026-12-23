"""Decode the browser transfer produced by fetch_binance_browser.js into the committed data files.

Binance's archive (data.binance.vision) is not reachable from cloud machines, so the raw zips were
fetched and packed in a browser tab (see fetch_binance_browser.js) and moved here as base64 text.
Usage: python fetch_data.py <file-or-dir-with-transfer-text> [...]
Writes data/binance_raw_<SYM>.bin.gz (the gzip blob verbatim), which data.load_coin and fits.py read.

The published run did NOT use this route: in December 2026 the browser tool could move only ~45k
characters per call, too little for ~85 MB of packed minutes. Stage 1 (fits.py) was therefore run
inside the browser under Pyodide on the same blobs, and only its output was moved
(data/browser_fits/, imported by load_browser_fits.py). This decoder is kept for anyone who can
save B.out[sym] from the browser to disk directly (e.g. with a download link) and wants to rerun
stage 1 natively: python fetch_data.py <dir>; python fits.py.

Re-running from scratch on a machine that can reach Binance: the same daily zips are at
https://data.binance.vision/data/spot/daily/klines/<SYM>/1m/<SYM>-1m-<YYYY-MM-DD>.zip and
https://data.binance.vision/data/spot/monthly/klines/<SYM>/1d/<SYM>-1d-<YYYY-MM>.zip ;
the sample of days is: every UTC day whose index since 1970-01-01 is divisible by 6, plus the
STRESS windows listed in fetch_binance_browser.js.
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import re
import sys
from pathlib import Path


DATA = Path(__file__).resolve().parent.parent / "data"
REC = 5 + 1440 * 18


def read_chunks(paths):
    chunks = {}
    pat = re.compile(r"BEGIN_([A-Z]+)_(\d+)\n([A-Za-z0-9+/=\s]*?)\nEND_\1_\2")
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.txt")) + sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in files:
            raw = f.read_text()
            try:
                obj = json.loads(raw)
                text = "".join(o.get("text", "") for o in obj) if isinstance(obj, list) else str(obj)
            except json.JSONDecodeError:
                text = raw
            for m in pat.finditer(text):
                chunks[(m.group(1), int(m.group(2)))] = re.sub(r"\s", "", m.group(3))
    return chunks


def main(paths):
    chunks = read_chunks(paths)
    syms = sorted({s for s, _ in chunks})
    DATA.mkdir(exist_ok=True)
    for s in syms:
        idx = sorted(i for t, i in chunks if t == s)
        assert idx == list(range(len(idx))), (s, idx)
        blob = base64.b64decode("".join(chunks[(s, i)] for i in idx))
        raw = gzip.decompress(blob)
        n = raw.rfind(b"\n#DAILY\n") // REC
        (DATA / f"binance_raw_{s}.bin.gz").write_bytes(blob)       # read by data.load_coin
        print(s, n, "sampled days of minutes")


if __name__ == "__main__":
    main(sys.argv[1:])
