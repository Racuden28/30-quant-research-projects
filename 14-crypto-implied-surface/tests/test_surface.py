import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import black_otm, call_delta, YEAR  # noqa: E402
from surface import (svi_w, fit_svi, durrleman_g, smile_stats, K_GRID, cm_smile,  # noqa: E402
                     forward_for_slice, day_surfaces)
from premium import hedged_pnl  # noqa: E402
from stats_util import holm, ols_hac, dm_test  # noqa: E402


def bs_call(F, K, T, s):
    d1 = (np.log(F / K) + 0.5 * s * s * T) / (s * np.sqrt(T))
    return F * norm.cdf(d1) - K * norm.cdf(d1 - s * np.sqrt(T))


def test_black_otm_matches_closed_form_and_parity():
    F, T, s = 100.0, 0.25, 0.6
    for K in [60, 90, 100, 120, 180]:
        k, w = np.log(K / F), s * s * T
        c = bs_call(F, K, T, s)
        p = c - (F - K)
        ref = c if K >= F else p
        assert abs(black_otm(k, w) * F - ref) < 1e-10


def test_svi_fit_recovers_known_smile():
    p0 = np.array([0.02, 0.15, -0.4, 0.05, 0.2])
    k = np.linspace(-0.6, 0.6, 25)
    w = svi_w(p0, k)
    p = fit_svi(k, w, np.ones_like(k))
    assert np.max(np.abs(svi_w(p, k) - w)) < 1e-6


def test_durrleman_flags_arbitrage():
    good = np.array([0.04, 0.1, -0.3, 0.0, 0.3])
    assert (durrleman_g(good, np.linspace(-1, 1, 201)) > 0).all()
    # Very steep wing with tiny curvature: a classic butterfly violation (Gatheral-Jacquier example)
    bad = np.array([-0.0410, 0.1331, 0.3060, 0.3586, 0.4153])
    assert (durrleman_g(bad, np.linspace(-1.5, 1.5, 301)) < 0).any()


def test_flat_smile_statistics():
    tenor, s = 30, 0.7
    w = np.full_like(K_GRID, s * s * tenor / YEAR)
    st = smile_stats(w, tenor)
    assert abs(st["atm"] - s) < 1e-12
    assert abs(st["rr25"]) < 1e-9 and abs(st["bf25"]) < 1e-9
    assert abs(st["skew"]) < 1e-9
    # variance-swap vol of a flat smile is the flat vol (within the +-4 sd truncation)
    assert abs(st["vs"] - s) < 2e-3
    # 25-delta call strike for a flat smile: N(d1) = 0.25
    v = s * np.sqrt(tenor / YEAR)
    k_exact = -(norm.ppf(0.25) - 0.5 * v) * v
    assert abs(st["k25c"] - k_exact) < 1e-4


def test_cm_interpolation_is_exact_for_flat_term_structure():
    rows = []
    for T in (14, 45):
        rows.append(dict(T_days=T, a=0.5 ** 2 * T / YEAR, b=1e-6, rho=0.0, m=0.0, s=0.1))
    sl = pd.DataFrame(rows)
    w, t1, t2 = cm_smile(sl, 30, np.array([0.0]))
    assert (t1, t2) == (14, 45)
    assert abs(np.sqrt(w[0] / (30 / YEAR)) - 0.5) < 1e-4
    assert cm_smile(sl, 90, np.array([0.0])) is None   # no extrapolation


def test_parity_forward():
    F, T, s, S = 105.0, 30 / YEAR, 0.8, 100.0
    rows = []
    for K in [96, 100, 104]:
        c, p = bs_call(F, K, T, s), bs_call(F, K, T, s) - (F - K)
        rows += [dict(cp="C", K=K, px=c / S, S=S), dict(cp="P", K=K, px=p / S, S=S)]
    assert abs(forward_for_slice(pd.DataFrame(rows)) - F) < 1e-9


def test_day_surface_on_synthetic_quotes():
    S, T = 100.0, 30
    F = S * np.exp(0.05 * T / YEAR)
    p0 = np.array([0.03, 0.12, -0.3, 0.0, 0.25])
    rows = []
    for K in np.arange(70, 141, 5.0):
        iv = np.sqrt(svi_w(p0, np.log(K / F)) / (T / YEAR)) * 100
        c = bs_call(F, K, T / YEAR, iv / 100)
        for cp, px in (("C", c), ("P", c - (F - K))):
            rows.append(dict(T_days=T, K=K, cp=cp, n=10, iv=iv, S=S,
                             px=px / S if abs(np.log(K / S)) < 0.06 else np.nan))
    out = day_surfaces(pd.DataFrame(rows))
    assert len(out) == 1 and out[0]["fsrc"] == "parity"
    assert abs(out[0]["F"] - F) < 1e-6
    assert out[0]["rmse"] < 0.01


def test_hedged_pnl_is_zero_mean_when_realised_equals_quoted():
    rng = np.random.default_rng(0)
    P, n, s = 4000, 30, 0.6
    dt = 1 / YEAR
    z = rng.standard_normal((P, n))
    lS = np.concatenate([np.zeros((P, 1)), np.cumsum(s * np.sqrt(dt) * z - 0.5 * s * s * dt, axis=1)], axis=1)
    x = np.array([-1.0, 0.0, 1.0])
    sref = np.full(P, s)
    lK = x[None, :] * s * np.sqrt(n / YEAR) * np.ones((P, 1))
    pnl = hedged_pnl(lS, lK, np.full((P, 3), s), sref)
    se = pnl.std(0) / np.sqrt(P)
    assert (np.abs(pnl.mean(0)) < 4 * se + 0.01).all()
    # quoting a higher vol than realised must earn the seller money
    rich = hedged_pnl(lS, lK, np.full((P, 3), 1.2 * s), sref)
    assert (rich.mean(0) > 0.1).all()


def test_holm_and_hac():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    rng = np.random.default_rng(1)
    x = rng.standard_normal(2000)
    y = 2 + 3 * x + rng.standard_normal(2000)
    b, se, _ = ols_hac(y, np.column_stack([np.ones_like(x), x]), 5)
    assert abs(b[1] - 3) < 4 * se[1]
    m, t, p, n = dm_test(np.ones(500) + rng.standard_normal(500) * 0.1, np.ones(500) * 1.0, 5)
    assert p > 0.001
