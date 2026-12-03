"""Unit tests for project 30. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from common import DT, T_DAYS, cvar, ewma_vol, real_windows, spx, train_cut  # noqa: E402
from hedger import (Band, BSDelta, Calendar, LearnedPolicy, Leland, WhalleyWilmott,  # noqa: E402
                    simulate)
from train import eval_policy, objective  # noqa: E402
from worlds import _ewma_path, fit_gjr, gbm_world, gjr_world, hist_world, split_hist  # noqa: E402

P16 = SRC.parents[1] / "16-delta-hedging-floor" / "src"


@pytest.fixture(scope="module")
def d():
    return spx()


@pytest.fixture(scope="module")
def paths(d):
    w = real_windows(d, 2005, 2010)
    return w["S"][:800], w["E"][:800]


def test_matches_project16_engine(paths):
    """Same P&L as project 16's numpy engine for daily, calendar and band rules, with costs."""
    if not (P16 / "hedgesim.py").exists():
        pytest.skip("project 16 not next to this folder")
    sys.path.insert(0, str(P16))
    import hedgesim
    S, E = paths
    for pol, kw in [(BSDelta("quote"), {}), (Calendar(5), {"schedule": hedgesim.every_h_days(T_DAYS, 5)}),
                    (Band(0.1), {"band": 0.1})]:
        for k in [0.0, 5.0]:
            ours = eval_policy(pol, S, E, k)["pnl"]
            ref = hedgesim.hedge_short_call(S, 100.0, E[:, 0], cost_bps=k, **kw).pnl
            np.testing.assert_allclose(ours, ref, atol=1e-8)


def test_untrained_policy_is_bs_delta(paths):
    S, E = paths
    for h in [0, 64]:
        p = LearnedPolicy(hidden=h).double()
        for k in [0.0, 20.0]:
            np.testing.assert_allclose(eval_policy(p, S, E, k)["pnl"], eval_policy(BSDelta(), S, E, k)["pnl"],
                                       atol=1e-10)


def test_zero_cost_limits(paths):
    """Whalley-Wilmott and Leland collapse to the BS delta when trading is free."""
    S, E = paths
    base = eval_policy(BSDelta(), S, E, 0.0)["pnl"]
    np.testing.assert_allclose(eval_policy(WhalleyWilmott(1e-3), S, E, 0.0)["pnl"], base, atol=1e-10)
    np.testing.assert_allclose(eval_policy(Leland(), S, E, 0.0)["pnl"], base, atol=1e-10)


def test_costs_only_lower_pnl(paths):
    S, E = paths
    a, b = eval_policy(BSDelta(), S, E, 0.0), eval_policy(BSDelta(), S, E, 10.0)
    np.testing.assert_allclose(a["pnl"] - b["pnl"], b["cost"], atol=1e-10)
    assert (b["cost"] > 0).all()


def test_ww_band_trades_less(paths):
    S, E = paths
    a = eval_policy(BSDelta(), S, E, 20.0)
    b = eval_policy(WhalleyWilmott(1e-3), S, E, 20.0)
    assert b["turnover"].mean() < a["turnover"].mean()


def test_gradients_flow():
    rng = np.random.default_rng(0)
    w = gbm_world(pd.DataFrame({"ewma": np.full(100, 0.2)}), 256, rng)
    p = LearnedPolicy(hidden=8)
    k = torch.full((256,), 5.0)
    out = simulate(torch.tensor(w["S"], dtype=torch.float32), torch.tensor(w["E"], dtype=torch.float32), k, p)
    objective(out["pnl"], k, costs=[5.0]).backward()
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in p.parameters())


def test_cvar():
    x = np.arange(100.0)
    assert cvar(x, 0.95) == pytest.approx(np.mean([95, 96, 97, 98, 99]))
    assert float(cvar(torch.tensor(x), 0.95)) == pytest.approx(97.0)


def test_no_look_ahead(d):
    """Training data, worlds and historical windows end before the test decade starts."""
    for fold in [1950, 2000, 2020]:
        dtr = train_cut(d, fold)
        assert dtr.index.max() < pd.Timestamp(f"{fold}-01-01")
        h = hist_world(dtr)
        n_rows = len(dtr)
        # the last window's sale date + 21 trading days is still inside dtr
        last_sale = h["dates"].max()
        assert dtr.index.get_loc(last_sale) + T_DAYS <= n_rows - 1
        tr, va = split_hist(h)
        assert tr["dates"].max() < va["dates"].min()
        gap = dtr.index.get_loc(va["dates"].min()) - dtr.index.get_loc(tr["dates"].max())
        assert gap > T_DAYS
        test = real_windows(d, fold, fold + 10)
        assert test["dates"].min() >= pd.Timestamp(f"{fold}-01-01")


def test_ewma_path_matches_estimator(d):
    """Simulated worlds update the EWMA exactly as the real-data estimator does."""
    w = real_windows(d, 1990, 1991)
    r = np.log(w["S"][:, 1:] / w["S"][:, :-1])
    np.testing.assert_allclose(_ewma_path(w["E"][:, 0], r), w["E"], rtol=1e-6)


def test_gjr_world_is_calibrated(d):
    dtr = train_cut(d, 2000)
    fit = fit_gjr(dtr)
    assert 0.9 < fit["alpha"] + fit["gamma"] / 2 + fit["beta"] < 1.0
    w = gjr_world(fit, 40000, np.random.default_rng(1))
    r = np.log(w["S"][:, 1:] / w["S"][:, :-1])
    real_vol = dtr.r.std() * np.sqrt(252)
    assert abs(r.std() * np.sqrt(252) / real_vol - 1) < 0.15
    assert ewma_vol(np.zeros(100))[-1] == 0.0


def test_guardrail_clip_bounds(paths):
    """The guardrail keeps every position inside a call's delta range, whatever the policy says."""
    from guardrail import Clip
    S, E = paths

    class Wild:
        def __call__(self, st):
            return st["delta"] * 50 - 20

    with torch.no_grad():
        out = simulate(torch.tensor(S), torch.tensor(E), torch.full((len(S),), 5.0, dtype=torch.float64),
                       Clip(Wild()), record=True)
    assert out["pos"].min() >= 0.0 and out["pos"].max() <= 1.0
