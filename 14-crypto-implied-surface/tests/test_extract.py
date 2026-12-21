"""The browser extract must reproduce the local pipeline on the same quotes (2019-2023 window)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import DATA  # noqa: E402
from browser_extract import extract, read_extract, bracket  # noqa: E402
from surface import build, cm_smile, smile_stats, K_GRID  # noqa: E402
from stickycore import pair_rows, daily  # noqa: E402


def _quotes():
    q = pd.read_csv(DATA / "deribit_option_quotes.csv.gz")
    return q[q.date.between("2022-11-01", "2022-11-06")]


def test_extract_matches_local_pipeline():
    q = _quotes()
    sl_e, dg_e, kd_e = read_extract(extract(q))
    slices, cm = build(q)
    # 1. bracketing slices identical to 5 significant figures
    ref = pd.concat([bracket(g) for _, g in slices.groupby(["date", "coin"])])
    m = sl_e.merge(ref, on=["date", "coin", "T_days"], suffixes=("_e", ""))
    assert len(m) == len(ref) == len(sl_e)
    for c in ["a", "b", "rho", "m", "s", "kmin", "kmax"]:
        assert np.allclose(m[c + "_e"], m[c], rtol=6e-5, atol=1e-6), c
    # 2. 30-day surface statistics from the extract equal the full pipeline's
    for (date, coin), g in sl_e.groupby(["date", "coin"]):
        w = cm_smile(g, 30, K_GRID)[0]
        st = smile_stats(w, 30)
        r = cm[(cm.date == date) & (cm.coin == coin) & (cm.tenor == 30)].iloc[0]
        assert abs(st["atm"] - r.atm) < 5e-4 and abs(st["rr25"] - r.rr25) < 5e-4
    # 3. sticky ingredients identical
    slices["date"] = pd.to_datetime(slices.date)
    for coin in ["BTC", "ETH"]:
        ref_k = daily(pair_rows(slices[slices.coin == coin]))
        e = kd_e[kd_e.coin == coin]
        assert len(e) == len(ref_k)
        assert np.allclose(e.A_s.values, ref_k.A_s.values, rtol=1e-3)
        assert np.allclose(e.C.values, ref_k.C.values, rtol=1e-3)
    # 4. diagnostics: one line per day-coin with slice counts matching
    assert dg_e.nsl.sum() == len(slices)
