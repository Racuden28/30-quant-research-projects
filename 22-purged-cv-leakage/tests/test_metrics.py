import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import ic, strategy  # noqa: E402
from panel import null_returns  # noqa: E402


def _frame(n=300, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2012-01-02", periods=n)
    rows = []
    for c, g in (("EUR", True), ("TRY", False)):
        r = rng.normal(0, 0.006, n)
        rows.append(pd.DataFrame({"date": d, "ccy": c, "r_next": r, "_v63": 0.1, "g10": g, "pred": r}))
    return pd.concat(rows)


def test_strategy_costs_and_perfect_foresight():
    f = _frame()
    z = strategy(f, 1, cost_mult=0.0)
    assert np.isclose(z["sr_gross"], z["sr_net"]) and z["sr_gross"] > 10   # clairvoyant 1-day sign
    c = strategy(f, 1, cost_mult=1.0)
    assert c["sr_net"] < c["sr_gross"]
    assert strategy(f, 21)["turnover_ann"] < c["turnover_ann"]             # holding longer trades less


def test_ic_is_rank_correlation():
    x = np.arange(100.0)
    assert np.isclose(ic(x, x ** 3), 1.0) and np.isclose(ic(-x, x), -1.0)


def test_null_world_permutes_whole_dates():
    idx = pd.bdate_range("2010-01-01", periods=200)
    R = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), idx, list("abc"))
    Z = null_returns(R, 0)
    assert sorted(map(tuple, R.values.round(12))) == sorted(map(tuple, Z.values.round(12)))
    assert not np.allclose(R.values, Z.values)
