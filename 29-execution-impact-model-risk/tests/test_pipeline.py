"""End-to-end test of the two stages on synthetic Binance-format data with a known power-law kernel."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import data as D  # noqa: E402
import execution as E  # noqa: E402
import synthetic  # noqa: E402


@pytest.fixture(scope="module")
def stage1(tmp_path_factory):
    import fits
    p = tmp_path_factory.mktemp("syn")
    K = synthetic.make(p)
    m = pd.read_parquet(p / "binance_1m_SYNUSDT.parquet")
    n = len(m) // 1440
    rec = np.zeros(n, D.RAW_DTYPE)
    rec["day"] = m.open_time.to_numpy()[::1440] // 86_400_000
    rec["flag"] = 1
    for a, b in [("close", "close"), ("qv", "quote_volume"), ("tbq", "taker_buy_quote"),
                 ("hi", "high_e5"), ("lo", "low_e5"), ("nt", "trades")]:
        rec[a] = m[b].to_numpy().reshape(n, 1440)
    blob = gzip.compress(rec.tobytes() + b"\n#DAILY\n" + (p / "binance_1d_SYNUSDT.csv").read_bytes())
    coin = D.make_coin("SYNUSDT", *D.decode(gzip.decompress(blob)))
    out = fits.from_text(fits.to_text(fits.run_coin(coin)))
    return K, out


def test_text_roundtrip_keeps_tables(stage1):
    _, out = stage1
    assert {"params", "oos_fit", "oos_days", "monthly", "paths"} <= set(out)
    assert len(out["oos_days"]) > 50


def test_power_law_wins_out_of_sample(stage1):
    _, out = stage1
    f = out["oos_fit"].set_index("model")
    r2 = 1 - f.sse_60 / f.sst_60
    assert r2["POW"] > r2["EXP"] > r2["AC"] > r2["PERM"]


def test_truth_kernel_recovered(stage1):
    import execute
    K, out = stage1
    row = out["params"].query("kind == 'truth' and model == 'POW'").iloc[0]
    Kh = execute.to_fit(row).K(241)
    assert np.allclose(Kh[[0, 5, 60]], K[[0, 5, 60]], rtol=0.15)


def test_np_kernel_roundtrip(stage1):
    import execute
    _, out = stage1
    row = out["params"].query("kind == 'design' and model == 'NP'").iloc[0]
    f = execute.to_fit(row)
    assert len(f.g_np) == 241 and np.isfinite(f.K(300)).all()


def test_path_matrix_is_psd(stage1):
    import execute
    _, out = stage1
    r = out["paths"].query("N == 15").iloc[0]
    M = np.zeros((15, 15))
    M[np.triu_indices(15)] = execute._floats(r.m2)
    M = M + np.triu(M, 1).T
    assert np.linalg.eigvalsh(M).min() > -1e-6 * np.abs(M).max()


def test_oracle_regret_nonnegative(stage1):
    import execute
    _, out = stage1
    p = out["params"].query("kind == 'truth'")
    f = execute.to_fit(p[p.model == "NLPOW"].iloc[0])
    X, N = 0.004, 60
    w = np.ones(N)
    vo = E.optimal(X, N, f.K(N), f.delta, f.gamma, w)
    for v in (E.twap(X, N), E.block(X, N)):
        assert E.cost(v, f.K(N), f.delta, f.gamma, w) >= E.cost(vo, f.K(N), f.delta, f.gamma, w) * (1 - 1e-6)
