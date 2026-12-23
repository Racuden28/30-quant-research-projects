"""Import the stage-1 output produced in the browser (fits.run_coin under Pyodide, one text blob per coin).

data/browser_fits/<SYM>.txt.gz holds fits.to_text(fits.run_coin(coin)) for that coin, byte for byte as
it left the browser. This writes the same results/fits_*.csv(.gz) files that `python fits.py` writes
when the raw minute data are available locally.
"""
from __future__ import annotations

import gzip

import data as D
import fits

if __name__ == "__main__":
    outs = []
    for sym in D.COINS:
        text = gzip.decompress((D.DATA / "browser_fits" / f"{sym}.txt.gz").read_bytes()).decode()
        outs.append(fits.from_text(text))
        print(sym, len(outs[-1]["params"]), "parameter rows")
    fits.save(outs)
