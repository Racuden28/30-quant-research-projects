import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import merton as m


def test_call_bounds_and_parity():
    V = np.array([50., 100., 200.]); F = 100.; r = 0.03; s = 0.25
    E = m.bsm_equity(V, F, r, s)
    assert np.all(E <= V) and np.all(E >= np.maximum(V - F * np.exp(-r), 0))
    # put-call parity: debt = V - E = F e^{-rT} - put
    from scipy.stats import norm
    d1 = m.d1_of(V, F, r, s); d2 = d1 - s
    put = F * np.exp(-r) * norm.cdf(-d2) - V * norm.cdf(-d1)
    assert np.allclose(V - E, F * np.exp(-r) - put)


def test_inversion_recovers_V():
    rng = np.random.default_rng(0)
    V = rng.uniform(20, 500, 1000); F = rng.uniform(5, 400, 1000)
    s = rng.uniform(0.05, 1.2, 1000); r = rng.uniform(0, 0.05, 1000)
    E = m.bsm_equity(V, F, r, s)
    keep = E > 1e-6 * V
    Vh = m.invert_call_for_V(E[keep], F[keep], r[keep], s[keep])
    assert np.allclose(Vh, V[keep], rtol=1e-6)


def test_two_equation_solve_recovers_truth():
    rng = np.random.default_rng(1)
    V = rng.uniform(50, 500, 500); F = rng.uniform(10, 300, 500)
    sV = rng.uniform(0.08, 0.6, 500); r = 0.02
    E = m.bsm_equity(V, F, r, sV)
    sE = m.ndtr(m.d1_of(V, F, r, sV)) * sV * V / E
    Vh, sVh, conv = m.solve_two_equation(E, F, r, sE)
    assert np.all(conv[E / V > 0.01])     # every firm with equity > 1% of assets is solved
    assert np.allclose(Vh[conv], V[conv], rtol=1e-8)
    assert np.allclose(sVh[conv], sV[conv], rtol=1e-8)


def test_iterative_kmv_recovers_asset_vol():
    rng = np.random.default_rng(2)
    sV, F, r, n = 0.3, 80.0, 0.02, 252
    lnV = np.log(100) + np.cumsum(np.r_[0, rng.normal(0.05 / 252, sV / np.sqrt(252), n)])
    E = m.bsm_equity(np.exp(lnV), F, r, sV)
    _, sVh, _, conv = m.iterative_kmv(E, F, r)
    assert conv and abs(sVh - sV) < 0.04


def test_naive_dd_formula():
    dd, V, sV = m.naive_dd(60., 40., 0.5, 0.1)
    assert np.isclose(V, 100.)
    assert np.isclose(sV, 0.6 * 0.5 + 0.4 * (0.05 + 0.125))
    assert np.isclose(dd, (np.log(2.5) + 0.1 - 0.5 * sV**2) / sV)


def test_dd_pd_roundtrip_and_monotone():
    dd = np.linspace(-3, 7, 50)
    assert np.allclose(m.dd_from_pd(m.pd_from_dd(dd)), dd, atol=1e-6)
    assert np.all(np.diff(m.pd_from_dd(dd)) < 0)


def test_spread_positive_and_increasing_in_leverage():
    F = np.array([10., 50., 90.])
    s = m.merton_spread(100., F, 0.03, 0.3)
    assert np.all(s >= -1e-12) and np.all(np.diff(s) > 0)
