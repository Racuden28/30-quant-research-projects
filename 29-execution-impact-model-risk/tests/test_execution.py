"""Unit tests: cost functional, optimisers and impact-model fitting (all on synthetic inputs)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import execution as E  # noqa: E402
import impact as I  # noqa: E402

RNG = np.random.default_rng(1)
KPOW = 1.0 * (1 + np.arange(300) / 3.0) ** -0.4


def test_linear_cost_is_quadratic_form():
    v = RNG.random(50)
    M = E.quad_matrix(KPOW, 50)
    assert np.isclose(E.cost(v, KPOW), v @ M @ v)


def test_gamma_cost_matches_matrix():
    v, w = RNG.random(40), RNG.random(40) + 0.5
    M = E.quad_matrix(KPOW, 40, 0.8, w)
    assert np.isclose(E.cost(v, KPOW, 1.0, 0.8, w), v @ M @ v)


@pytest.mark.parametrize("delta,gamma", [(1.0, 0.0), (0.6, 0.0), (0.6, 1.0)])
def test_gradient(delta, gamma):
    N = 30
    v, w = RNG.random(N) + 0.1, RNG.random(N) + 0.5
    C, g = E.cost(v, KPOW, delta, gamma, w, grad=True)
    h = 1e-6
    num = np.array([(E.cost(v + h * e, KPOW, delta, gamma, w) - E.cost(v - h * e, KPOW, delta, gamma, w)) / (2 * h)
                    for e in np.eye(N)])
    assert np.allclose(g, num, rtol=1e-5, atol=1e-8)


def test_permanent_only_cost_is_schedule_free():
    K = np.full(300, 2.0)
    X, N = 1.0, 60
    assert np.isclose(E.cost(E.twap(X, N), K), E.cost(E.block(X, N), K))
    assert np.isclose(E.cost(E.twap(X, N), K), K[0] * X ** 2 / 2)


def test_ac_optimum_is_twap():
    K = np.r_[3.0, np.full(299, 1.0)]          # temporary + permanent
    v = E.optimal(1.0, 60, K)
    assert np.allclose(v, 1 / 60, atol=1e-9)


def test_exponential_optimum_is_bucket_shaped():
    """Obizhaeva-Wang: block trades at both ends, flat in between."""
    K = np.exp(-np.arange(300) / 10.0)
    v = E.optimal(1.0, 60, K)
    mid = v[5:-5]
    assert v[0] > 3 * mid.mean() and v[-1] > 3 * mid.mean()
    assert mid.std() / mid.mean() < 0.05


def test_gatheral_violation_collapses_to_block():
    """Concave per-minute impact rewards large slices; with delta + beta < 1 the optimum is a block trade.
    Slower decay (smaller beta) front-loads more."""
    tau = np.arange(300)
    X = 0.004
    first = []
    for beta in (0.1, 0.6, 0.9):
        K = (1 + tau / 2.0) ** -beta
        v = E.optimal(X, 60, K, delta=0.6)
        assert E.cost(v, K, 0.6) < E.cost(E.twap(X, 60), K, 0.6)
        first.append(v[0] / X)
    assert first[0] > 0.95                      # delta + beta = 0.7 < 1: block trade
    assert first[0] > first[1] > first[2]       # admissible kernels keep splitting part of the order
    assert first[2] < 0.6


def test_qp_matches_slsqp():
    v1 = E.optimal(1.0, 80, KPOW)
    v2 = E.optimal(1.0, 80, KPOW, starts=[np.ones(80)])
    assert E.cost(v1, KPOW) <= E.cost(v2, KPOW) * (1 + 1e-7)
    assert np.isclose(v1.sum(), 1.0) and (v1 >= 0).all()


def test_optimal_beats_twap_and_vwap():
    w = 1 + 0.5 * np.sin(np.linspace(0, 3, 60))
    for d, g in [(1.0, 0.0), (0.6, 0.0), (0.7, 1.0)]:
        v = E.optimal(0.01, 60, KPOW, d, g, w)
        c = E.cost(v, KPOW, d, g, w)
        assert c <= E.cost(E.twap(0.01, 60), KPOW, d, g, w) * (1 + 1e-6)
        assert c <= E.cost(E.vwap(0.01, w), KPOW, d, g, w) * (1 + 1e-6)


def test_robust_bounds_regret():
    K2 = np.exp(-np.arange(300) / 5.0) + 0.2
    mods = [(KPOW[:60], 1.0, 0.0, np.ones(60)), (K2[:60], 1.0, 0.0, np.ones(60))]
    refs = [E.cost(E.optimal(1.0, 60, K), K) for K, *_ in mods]
    v = E.robust(1.0, 60, mods, ref_costs=refs)
    worst = max(E.cost(v, K) / r for (K, *_), r in zip(mods, refs))
    for K_design, *_ in mods:
        vd = E.optimal(1.0, 60, K_design)
        assert worst <= max(E.cost(vd, K) / r for (K, *_), r in zip(mods, refs)) + 1e-6


def _panel(K, delta=1.0, D=40, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((D, 1440))
    e = rng.standard_normal((D, 1440)) * 1e-4
    for t in range(1440):
        x[:, t] = (0.4 * x[:, t - 1] if t else 0) + e[:, t]
    y = I.conv_days(I.f_delta(x, delta), I.increments(K)) + 0.01 * rng.standard_normal((D, 1440))
    return I.Panel(y, x, np.ones_like(x), np.ones_like(x, bool))


def test_fit_recovers_power_law_kernel():
    L = I.L_DEFAULT
    K = 300 * (1 + np.arange(L + 1) / 4.0) ** -0.5 + 50
    P = _panel(K)
    for m in ("POW", "NP"):
        f = I.fit(P, m)
        Kh = f.K(L + 1)
        assert np.allclose(Kh[[0, 10, 60]], K[[0, 10, 60]], rtol=0.05), (m, Kh[[0, 10, 60]])


def test_fit_recovers_concavity():
    L = I.L_DEFAULT
    K = 2.0 * (1 + np.arange(L + 1) / 4.0) ** -0.5
    P = _panel(K, delta=0.5)
    f = I.fit(P, "NLPOW")
    assert abs(f.delta - 0.5) < 0.05


def test_prediction_is_causal():
    """Changing flow after minute t must not change the prediction at t."""
    L = I.L_DEFAULT
    K = 300 * (1 + np.arange(L + 1) / 4.0) ** -0.5
    P = _panel(K, D=3)
    f = I.fit(P, "POW")
    a = I.predict(f, P)
    P.x[:, 900:] = RNG.standard_normal(P.x[:, 900:].shape)
    b = I.predict(f, P)
    assert np.allclose(a[:, :900], b[:, :900])
