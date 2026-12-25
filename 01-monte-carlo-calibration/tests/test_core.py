"""Unit tests: simulators against closed forms, scores and backtests against known answers, no look-ahead."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import backtest  # noqa: E402
import evaluate  # noqa: E402
import models  # noqa: E402

N = 400_000


def rng(seed=1):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- simulators against closed forms


def test_gbm_moments_at_both_horizons():
    x = models.GBM.simulate({"mu": 0.001, "sigma": 0.02}, None, (5, 21), N, rng())
    for j, h in enumerate((5, 21)):
        assert abs(x[:, j].mean() - 0.001 * h) < 4 * 0.02 * np.sqrt(h / N)
        assert abs(x[:, j].std() / (0.02 * np.sqrt(h)) - 1) < 0.005


def test_merton_density_integrates_to_one_and_matches_simulated_variance():
    p = dict(mu=0.0005, sigma=0.01, lam=0.08, muJ=-0.01, sJ=0.03)
    theta = [p["mu"], np.log(p["sigma"]), np.log(0.8 / 0.2), p["muJ"], np.log(p["sJ"])]
    f = lambda r: np.exp(-models._merton_negll(theta, np.array([r])))
    assert abs(integrate.quad(f, -0.5, 0.5, points=[0], limit=200)[0] - 1) < 1e-6
    x = models.Merton.simulate(p, None, (1,), N, rng())[:, 0]
    var = p["sigma"] ** 2 + p["lam"] * (p["muJ"] ** 2 + p["sJ"] ** 2)
    assert abs(x.var() / var - 1) < 0.03
    assert abs(x.mean() - (p["mu"] + p["lam"] * p["muJ"])) < 4 * np.sqrt(var / N)


def test_garch_simulated_variance_matches_the_closed_form_forecast():
    p = dict(mu=0.0, omega=2e-6, alpha=0.04, gamma=0.08, beta=0.90, nu=np.inf)
    r = 0.01 * rng(3).standard_normal(300)
    r[-1] = -0.05  # start far above the long-run level
    s2 = models._gjr_filter(r, p["omega"], p["alpha"], p["gamma"], p["beta"], np.var(r))[-1]
    rho = p["alpha"] + p["gamma"] / 2 + p["beta"]
    lr = p["omega"] / (1 - rho)
    want = np.cumsum(lr + rho ** np.arange(21) * (s2 - lr))
    x = models.GARCH.simulate(p, r, (5, 21), N, rng())
    assert abs(x[:, 0].var() / want[4] - 1) < 0.02
    assert abs(x[:, 1].var() / want[20] - 1) < 0.02


def test_ewma_variance_is_the_recursive_filter_and_scales_with_the_horizon():
    r = 0.01 * rng(4).standard_normal(400)
    e2 = r**2
    s2 = e2.mean()
    for v in e2:
        s2 = 0.94 * s2 + 0.06 * v
    x = models.EWMA.simulate({"mu": 0.0}, r, (5, 21), N, rng())
    assert abs(x[:, 0].var() / (5 * s2) - 1) < 0.01
    assert abs(x[:, 1].var() / (21 * s2) - 1) < 0.01


def test_block_bootstrap_keeps_the_mean_and_only_uses_observed_returns():
    r = rng(5).standard_t(4, 600) * 0.01
    x = models.BlockBootstrap.simulate({}, r, (1, 5), 200_000, rng())
    assert np.isin(x[:, 0], r).all()
    assert abs(x[:, 1].mean() - 5 * r.mean()) < 4 * x[:, 1].std() / np.sqrt(200_000)


# ---------------------------------------------------------------- estimation


def test_hmm_likelihood_equals_brute_force_enumeration():
    r = np.array([0.3, -1.2, 0.1, 2.0, -0.4])
    pi0, P = np.array([0.6, 0.4]), np.array([[0.9, 0.1], [0.3, 0.7]])
    mu, sd = np.array([0.1, -0.2]), np.array([0.5, 1.5])
    total = 0.0
    for code in range(2**5):
        s = [(code >> i) & 1 for i in range(5)]
        pr = pi0[s[0]] * np.prod([P[a, b] for a, b in zip(s[:-1], s[1:])])
        total += pr * np.prod(stats.norm.pdf(r, mu[s], sd[s]))
    _, c, _ = models._hmm_forward(r, pi0, P, mu, sd)
    assert abs(np.log(c).sum() - np.log(total)) < 1e-12


def test_em_recovers_a_two_state_model():
    g = rng(6)
    s = np.zeros(6000, int)
    for t in range(1, 6000):
        s[t] = s[t - 1] if g.random() < (0.98, 0.95)[s[t - 1]] else 1 - s[t - 1]
    r = np.array([0.0005, -0.001])[s] + np.array([0.007, 0.02])[s] * g.standard_normal(6000)
    p = models.RegimeSwitching.fit(r)
    assert np.allclose(p["sd"], [0.007, 0.02], rtol=0.08)
    assert np.allclose(np.diag(p["P"]), [0.98, 0.95], atol=0.02)


# ---------------------------------------------------------------- scores and tests


def test_crps_from_samples_matches_the_gaussian_formula():
    x = rng(7).standard_normal(N)
    for y in (-1.5, 0.0, 2.0):
        exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
        assert abs(backtest.crps_from_samples(x, y) - exact) < 0.005


def test_kupiec_matches_the_textbook_statistic():
    hits = np.r_[np.ones(20, bool), np.zeros(980, bool)]
    lr = -2 * (980 * np.log(0.99 / 0.98) + 20 * np.log(0.01 / 0.02))
    assert abs(evaluate.kupiec(hits, 0.01) - stats.chi2.sf(lr, 1)) < 1e-12
    assert evaluate.kupiec(np.r_[np.ones(10, bool), np.zeros(990, bool)], 0.01) == pytest.approx(1.0)


def test_christoffersen_detects_clustering():
    scattered = np.zeros(1000, bool)
    scattered[::50] = True
    clustered = np.zeros(1000, bool)
    clustered[300:320] = True
    assert evaluate.christoffersen_ind(clustered) < 1e-6 < 0.1 < evaluate.christoffersen_ind(scattered)


def test_berkowitz_accepts_uniform_and_rejects_too_narrow():
    z = rng(8).standard_normal(3000)
    assert evaluate.berkowitz(stats.norm.cdf(z))[1] > 0.05
    assert evaluate.berkowitz(stats.norm.cdf(1.3 * z))[1] < 1e-6


def test_newey_west_and_holm():
    d = rng(9).standard_normal(500) + 0.1
    assert abs(evaluate.nw_tstat(d, 0) - d.mean() / (d.std() / np.sqrt(500))) < 1e-12
    assert np.allclose(evaluate.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


# ---------------------------------------------------------------- the backtest itself


def test_no_look_ahead(tmp_path, monkeypatch):
    """Rewriting every return from an origin onwards must not change that origin's forecast."""
    df = pd.read_csv(backtest.DATA, index_col=0, parse_dates=True)
    fut = df.copy()
    s = df["SPY"].dropna()
    cut = backtest.MIN_WINDOW + 2 * backtest.STEP  # the third origin
    fut.loc[s.index[cut:], "SPY"] = -3 * s.iloc[cut:].values
    path = tmp_path / "future.csv"
    fut.to_csv(path)
    a, _ = backtest.run_asset("SPY", n_paths=500, max_origins=3)
    monkeypatch.setattr(backtest, "DATA", path)
    b, _ = backtest.run_asset("SPY", n_paths=500, max_origins=3)
    cols = [c for c in a.columns if c.startswith("q")] + ["sd", "mean", "rv21", "rv_pct"]
    assert np.allclose(a[cols], b[cols], rtol=1e-10)
    last = a["t"] == cut
    assert not np.allclose(a.loc[last, "y"], b.loc[last, "y"])  # the outcomes did change
