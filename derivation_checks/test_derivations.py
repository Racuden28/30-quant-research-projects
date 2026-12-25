"""
Numerical checks of the closed forms derived in the "Appendix A" of each project's README.

    python -m pytest -q derivation_checks

Each test is named after the project and the appendix item it checks. The Monte Carlo tests use fixed
seeds and tolerances of at least four standard errors.
"""
import numpy as np
from scipy import integrate, optimize, special, stats

N = stats.norm
EULER = 0.5772156649015329


def rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------- 01-10


def test_p01_a2_implied_vol_ratio_from_coverage():
    z = N.ppf(0.95)
    cover = lambda x: 2 * N.cdf(z / x) - 1
    calm = optimize.brentq(lambda x: cover(x) - 0.969, 0.3, 3)
    stress = optimize.brentq(lambda x: cover(x) - 0.784, 0.3, 3)
    assert abs(calm - 0.76) < 0.01 and abs(stress - 1.33) < 0.01


def test_p01_a5_crps_decomposition():
    F, G = N(0.3, 1.4), N(0, 1)
    left = integrate.quad(lambda x: (F.cdf(x) - G.cdf(x)) ** 2 + G.cdf(x) * G.sf(x), -15, 15)[0]
    y = G.ppf((np.arange(20000) + 0.5) / 20000)
    s = (y - 0.3) / 1.4
    crps = 1.4 * (s * (2 * N.cdf(s) - 1) + 2 * N.pdf(s) - 1 / np.sqrt(np.pi))
    assert abs(crps.mean() - left) < 1e-4


def _range_moment(p, sigma=1.0):
    return (4 / np.sqrt(np.pi) * special.gamma((p + 1) / 2) * (1 - 2 ** (2 - p))
            * special.zeta(p - 1) * (2 * sigma**2) ** (p / 2))


def test_p02_a1_parkinson_constants():
    assert abs(_range_moment(2 + 1e-7) - 4 * np.log(2)) < 1e-5
    assert abs(_range_moment(4) - 9 * special.zeta(3)) < 1e-12
    rel_var = 9 * special.zeta(3) / (4 * np.log(2)) ** 2 - 1
    assert abs(rel_var - 0.41) < 0.005 and abs(2 / rel_var - 4.9) < 0.05


def test_p02_a2_rogers_satchell_is_drift_free():
    # exact extremes of a Brownian bridge given its end point: no discretisation bias.
    # max and min are used in separate terms, so sampling each marginal is enough for the mean.
    g = rng(2)
    n, mu = 1_000_000, 1.5
    c = mu + g.standard_normal(n)
    u = 0.5 * (c + np.sqrt(c**2 - 2 * np.log(g.random(n))))
    d = 0.5 * (c - np.sqrt(c**2 - 2 * np.log(g.random(n))))
    assert abs((u * (u - c) + d * (d - c)).mean() - 1) < 0.01


def test_p02_a4_qlike_minimised_at_conditional_mean():
    g = rng(3)
    rv = 2.0 * g.standard_normal(200_000) ** 2
    f = optimize.minimize_scalar(lambda F: np.mean(rv / F - np.log(rv / F) - 1), bounds=(0.5, 5), method="bounded").x
    assert abs(f - rv.mean()) < 1e-4


def test_p03_a1_mean_gap_is_sum_of_conditional_covariances():
    g = rng(4)
    n = 50_000
    k = g.integers(0, 10, n)
    x = g.standard_normal(n)
    s = (0.4 * x + g.standard_normal(n) > (k - 5) / 5).astype(float)
    r = 0.1 * x + (1 + k / 5) * g.standard_normal(n)
    p = np.array([s[k == j].mean() for j in range(10)])
    gap = (s * r).mean() - (p[k] * r).mean()
    cov = sum((k == j).mean() * np.cov(s[k == j], r[k == j], bias=True)[0, 1] for j in range(10))
    assert abs(gap - cov) < 1e-12


def test_p04_a1_a4_gamma_pnl_and_erfcx_price():
    # A.4: the erfcx form equals the textbook price where the textbook price is accurate
    F, K, sv = 100.0, 120.0, 0.3
    d1 = np.log(F / K) / sv + sv / 2
    d2 = d1 - sv
    stable = 0.5 * F * np.exp(-d1**2 / 2) * (special.erfcx(-d1 / 2**0.5) - special.erfcx(-d2 / 2**0.5))
    assert abs(stable - (F * N.cdf(d1) - K * N.cdf(d2))) < 1e-10
    # A.1: hedging at the wrong constant volatility earns the gamma-weighted variance gap (with drift)
    g = rng(5)
    n, steps, T, sq, st, mu = 4000, 2000, 1 / 12, 0.25, 0.18, 0.4
    dt = T / steps
    S = np.full(n, 100.0)
    pnl, theory = np.zeros(n), np.zeros(n)
    prem = 200 * N.cdf(sq * np.sqrt(T) / 2) - 100
    for i in range(steps):
        tau = T - i * dt
        d = np.log(S / 100) / (sq * np.sqrt(tau)) + sq * np.sqrt(tau) / 2
        gam = N.pdf(d) / (S * sq * np.sqrt(tau))
        S2 = S * np.exp((mu - st**2 / 2) * dt + st * np.sqrt(dt) * g.standard_normal(n))
        pnl += N.cdf(d) * (S2 - S)
        theory += 0.5 * gam * S**2 * (sq**2 - st**2) * dt
        S = S2
    pnl += prem - np.maximum(S - 100, 0)
    assert abs(pnl.mean() - theory.mean()) < 0.01
    assert np.std(pnl - theory) < 0.05


def test_p05_a2_estimation_loss_of_means_and_covariances():
    g = rng(6)
    n, T = 10, 120
    mu = np.full(n, 0.2 / np.sqrt(n))  # Sigma = I, theta = 0.2 a month
    draws = 20_000
    mh = mu + g.standard_normal((draws, n)) / np.sqrt(T)
    u = mh @ mu - 0.5 * (mh**2).sum(1)
    assert abs(u.mean() - 0.5 * (0.04 - n / T)) < 0.002
    loss_cov = []
    for _ in range(2000):
        X = g.standard_normal((T, n))
        w = np.linalg.solve(np.cov(X.T), mu)
        loss_cov.append(0.02 - (w @ mu - 0.5 * w @ w))
    assert np.mean(loss_cov) < (n / T / 2) / 10  # more than an order of magnitude smaller


def test_p05_a4_long_only_equals_shrunk_unconstrained():
    A = rng(7).standard_normal((40, 6)) @ np.diag([1, 1, 1, 2, 3, 3]) + rng(8).standard_normal((40, 1)) * 2
    S = np.cov(A.T)
    res = optimize.minimize(lambda w: w @ S @ w, np.full(6, 1 / 6), jac=lambda w: 2 * S @ w, method="SLSQP",
                            bounds=[(0, None)] * 6, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                            options={"ftol": 1e-15, "maxiter": 500})
    w = res.x
    lam = w @ S @ w
    nu = np.maximum(S @ w - lam, 0)
    assert nu.max() > 1e-3  # the constraint binds
    one = np.ones(6)
    St = S - np.outer(nu, one) - np.outer(one, nu)
    v = np.linalg.solve(St, one)
    assert np.allclose(v / v.sum(), w, atol=1e-4)


def test_p06_a1_a2_break_even_and_local_tail_index():
    for dist, target in ((N, 0.99), (stats.t(3), 2.23)):
        lam = dist.ppf(1 - 10 / 250) / dist.ppf(0.99)
        assert abs(3 * (1 / lam - 1) - target) < 0.01
    q, qt = N.ppf(0.99), stats.t(3).ppf(0.99)
    assert abs(q * N.pdf(q) / 0.01 - 6.2) < 0.02
    assert qt * stats.t(3).pdf(qt) / 0.01 < 3


def test_p07_kelly_formulas():
    g = rng(9)
    th, T = 0.4, 20
    for c in (0.5, 1.0):
        f = c * (th + g.standard_normal(2_000_000) / np.sqrt(T))  # sigma = 1
        assert abs((f * th - f**2 / 2).mean() - (c * th**2 - c**2 * (th**2 + 1 / T) / 2)) < 5e-4
    assert abs((1.645 / (0.5 * 0.16)) ** 2 - 420) < 5
    # drawdown law: exact running minimum of a Brownian motion with drift over a long horizon
    c, H = 0.5, 400.0
    drift, s = th**2 * (c - c**2 / 2), c * th
    b = np.log(2)
    p = N.cdf((-b - drift * H) / (s * H**0.5)) + np.exp(-2 * drift * b / s**2) * N.cdf((-b + drift * H) / (s * H**0.5))
    assert abs(p - 0.5 ** (2 / c - 1)) < 1e-4


def test_p08_conditional_correlation():
    q = 1.645
    kap = N.pdf(q) / 0.05
    v1, v2 = 1 - kap * (kap - q), 1 + 2 * q * N.pdf(q) / 0.10
    assert abs(v1 - 0.14) < 0.005 and abs(v2 - 4.39) < 0.02
    b2 = (1 + 18 * 0.32) / 19
    rho = (0.32 - (1 - v1) * b2) / (1 - (1 - v1) * b2)
    assert abs(rho - 0.02) < 0.005
    g = rng(10)
    z = np.sqrt(0.32) * g.standard_normal((400_000, 1)) + np.sqrt(0.68) * g.standard_normal((400_000, 19))
    m = z.mean(1)
    C = np.corrcoef(z[m <= np.quantile(m, 0.05)].T)
    assert abs(C[np.triu_indices(19, 1)].mean() - rho) < 0.01


def test_p09_hedge_loss_identity_and_horizon_beta():
    g = rng(11)
    x = g.standard_normal(500_000)
    y = 0.8 * x + g.standard_normal(500_000)
    y[1:] += 0.2 * x[:-1]
    y[2:] += 0.1 * x[:-2]
    bs = (x @ y) / (x @ x)
    assert abs(((y - 1.3 * x) ** 2).sum() - ((y - bs * x) ** 2).sum() - (1.3 - bs) ** 2 * (x @ x)) < 1e-4
    for h in (1, 5, 20):
        X, Y = x[: 500_000 // h * h].reshape(-1, h).sum(1), y[: 500_000 // h * h].reshape(-1, h).sum(1)
        want = 0.8 + 0.2 * max(1 - 1 / h, 0) + 0.1 * max(1 - 2 / h, 0)
        assert abs(np.cov(X, Y)[0, 1] / X.var() - want) < 0.03


def test_p10_a1_cost_of_estimating_a_coefficient():
    g = rng(12)
    n, sims, b = 60, 200_000, 0.1
    x = g.standard_normal((sims, n))
    y = b * x + g.standard_normal((sims, n))
    xm, ym = x.mean(1), y.mean(1)
    bh = ((x - xm[:, None]) * (y - ym[:, None])).sum(1) / ((x - xm[:, None]) ** 2).sum(1)
    x1 = g.standard_normal(sims)
    y1 = b * x1 + g.standard_normal(sims)
    r2 = 1 - np.mean((y1 - ym - bh * (x1 - xm)) ** 2) / np.mean((y1 - ym) ** 2)
    R2 = b**2 / (1 + b**2)
    assert abs(r2 - (R2 - (1 - R2) / n)) < 0.004


# ------------------------------------------------------------------------------------- 11-20


def test_p11_convergence_on_a_random_walk():
    L, tau = 252, 126
    a = 2 * np.sqrt(L / 6)
    assert abs(2 * N.cdf(-a / np.sqrt(tau)) - 0.25) < 0.005
    g = rng(13)
    W = np.cumsum(g.standard_normal((20_000, L)), 1)
    assert abs(W.var(1).mean() / (L / 6) - 1) < 0.05


def test_p12_partial_rebalancing_premium():
    k = np.arange(2000)
    for th, rho in ((0.5, 0.85), (0.25, 0.9)):
        assert abs((th * (1 - th) ** k * rho**k).sum() - th / (1 - (1 - th) * rho)) < 1e-12
    assert abs(0.5 / (1 - 0.5 * 0.85) - 0.87) < 0.005


def test_p13_half_lives_and_moment_condition():
    assert round(np.log(0.5) / np.log(0.99)) == 69 and round(np.log(0.5) / np.log(0.995)) == 138
    assert abs(stats.t(5).stats("k") + 3 - 9) < 1e-9
    assert 9 * 0.08**2 + 2 * 0.08 * 0.91 + 0.91**2 > 1.03


def test_p14_svi_skew_density_and_stickiness():
    a, b, r, m, s, T = 0.01, 0.08, -0.4, 0.02, 0.15, 30 / 365
    w = lambda k: a + b * (r * (k - m) + np.sqrt((k - m) ** 2 + s**2))
    sig = lambda k: np.sqrt(w(k) / T)
    psi = b * (r - m / np.hypot(m, s)) / (2 * sig(0) * T)
    e = 1e-5
    assert abs((sig(e) - sig(-e)) / (2 * e) - psi) < 1e-6
    # g(k) against the density from the second strike derivative of the Black price
    def call(K):
        k = np.log(K)
        sv = np.sqrt(w(k))
        d1 = -k / sv + sv / 2
        return N.cdf(d1) - K * N.cdf(d1 - sv)
    for k in (-0.2, 0.0, 0.25):
        K, h = np.exp(k), 1e-4
        dens = (call(K + h) - 2 * call(K) + call(K - h)) / h**2
        x = k - m
        w1, w2 = b * (r + x / np.hypot(x, s)), b * s**2 / np.hypot(x, s) ** 3
        gk = (1 - k * w1 / (2 * w(k))) ** 2 - w1**2 / 4 * (1 / w(k) + 0.25) + w2 / 2
        d2 = -k / np.sqrt(w(k)) - np.sqrt(w(k)) / 2
        assert abs(dens - gk * N.pdf(d2) / (K * np.sqrt(w(k)))) < 1e-4


def _american_put(S, K, r, q, sig, T, n):
    dt = T / n
    u = np.exp(sig * np.sqrt(dt))
    p = (np.exp((r - q) * dt) - 1 / u) / (u - 1 / u)
    disc = np.exp(-r * dt)
    V = np.maximum(K - S * u ** (n - 2.0 * np.arange(n + 1)), 0)
    E, B = V.copy(), np.empty(n)
    for i in range(n - 1, -1, -1):
        s = S * u ** (i - 2.0 * np.arange(i + 1))
        E = disc * (p * E[:-1] + (1 - p) * E[1:])
        cont = disc * (p * V[:-1] + (1 - p) * V[1:])
        ex = K - s >= cont
        B[i] = s[ex & (s < K)].max(initial=0.0)
        V = np.maximum(cont, K - s)
    return V[0], E[0], B


def test_p15_early_exercise_premium_integral():
    S, K, r, q, sig, T, n = 100, 100, 0.06, 0.02, 0.2, 1.0, 1500
    A, E, B = _american_put(S, K, r, q, sig, T, n)
    t = np.arange(1, n) * T / n
    b = np.maximum(B[1:], 1e-9)
    # the lattice brackets the boundary between two nodes; use the geometric mid
    b = b * np.exp(sig * np.sqrt(T / n))
    d1 = (np.log(S / b) + (r - q + sig**2 / 2) * t) / (sig * np.sqrt(t))
    f = r * K * np.exp(-r * t) * N.cdf(-(d1 - sig * np.sqrt(t))) - q * S * np.exp(-q * t) * N.cdf(-d1)
    prem = integrate.trapezoid(f, t)
    assert abs(prem / (A - E) - 1) < 0.02
    A0, E0, _ = _american_put(S, K, 0.0, 0.03, sig, T, 400)
    assert abs(A0 - E0) < 1e-10  # no interest, no early exercise of a put


def test_p16_kamal_derman_constant():
    val = integrate.quad(lambda x: 1 / np.sqrt(1 - x * x), 0, 1)[0]
    assert abs(val - np.pi / 2) < 1e-8
    g = rng(14)
    n, steps, sig, T = 100_000, 84, 0.2, 1 / 12
    dt = T / steps
    x, pnl = np.zeros(n), np.zeros(n)
    for i in range(steps):
        sv = sig * np.sqrt(T - i * dt)
        dx = -sig**2 * dt / 2 + sig * np.sqrt(dt) * g.standard_normal(n)
        pnl += N.cdf(x / sv + sv / 2) * np.exp(x) * np.expm1(dx)
        x += dx
    pnl -= np.maximum(np.expm1(x), 0)
    vega = np.sqrt(T) * N.pdf(0)
    assert abs(pnl.var() / (np.pi / 4 * (vega * sig) ** 2 / steps) - 1) < 0.05


def test_p17_spanning_alpha_and_sharpe_bias():
    g = rng(15)
    M = g.standard_normal((4, 4))
    S = M @ M.T + np.eye(4)
    mu = g.random(4)
    full, sub = mu @ np.linalg.solve(S, mu), mu[:3] @ np.linalg.solve(S[:3, :3], mu[:3])
    beta = np.linalg.solve(S[:3, :3], S[:3, 3])
    alpha, s2 = mu[3] - beta @ mu[:3], S[3, 3] - beta @ S[:3, 3]
    assert abs(full - sub - alpha**2 / s2) < 1e-12
    T, k, th2 = 60, 5, 0.1
    X = g.standard_normal((40_000, T, k))
    X[:, :, 0] += np.sqrt(th2)
    m = X.mean(1)
    C = np.einsum("sti,stj->sij", X - m[:, None], X - m[:, None]) / T
    est = np.einsum("si,si->s", m, np.linalg.solve(C, m[:, :, None])[:, :, 0])
    assert abs((((T - k - 2) * est - k) / T).mean() - th2) < 0.004


def test_p18_minimum_variance_and_neutral_hedges():
    g = rng(16)
    Y = g.standard_normal((500, 3)) @ g.standard_normal((3, 6)) + 0.1 * g.standard_normal((500, 6))
    S = Y.T @ Y / 500
    w = np.array([1.0, -0.5, -0.5])
    h = -np.linalg.solve(S[3:, 3:], S[3:, :3] @ w)
    ols = np.linalg.lstsq(Y[:, 3:], -Y[:, :3] @ w, rcond=None)[0]
    assert np.allclose(h, ols)
    V = np.linalg.eigh(S)[1][:, -3:]
    hp = -np.linalg.solve(V[3:].T, V[:3].T @ w)
    assert np.allclose(V.T @ np.r_[w, hp], 0)
    smin = np.linalg.svd(V[3:], compute_uv=False).min()
    assert np.linalg.norm(hp) <= np.linalg.norm(V[:3].T @ w) / smin + 1e-12
    res = lambda x: np.mean((Y @ np.r_[w, x]) ** 2)
    assert res(h) <= res(hp)
    assert abs(1 - 0.018 / 0.159 - 0.89) < 0.005


def test_p19_a3_same_day_classification_creates_a_false_edge():
    g = rng(17)
    r = 0.03 + 1.2 * g.standard_t(5, 1_000_000)  # i.i.d.: nothing is predictable
    lr = np.log(1.0 / 2.5) + (r - 0.08) ** 2 / (2 * 1.0**2) - (r + 0.12) ** 2 / (2 * 2.5**2)
    calm = lr + np.log(0.2 / 0.8) < 0
    assert (r * calm).mean() - calm.mean() * r.mean() > 0.01
    lag = np.r_[False, calm[:-1]]
    assert abs((r * lag).mean() - lag.mean() * r.mean()) < 0.006


def test_p20_hurdle():
    sr = lambda k, r, rho: (1 + k * r) / np.sqrt(1 + k * k + 2 * rho * k)
    for a in (0.23, 0.29, 0.34):
        for rho in (-0.5, -0.3, 0.0, 0.5):
            A, B = np.sqrt(2 + 2 * rho), np.sqrt(1 + a * a + 2 * rho * a)
            rs = (A - B) / (B - a * A)
            assert abs(sr(1, rs, rho) - sr(a, rs, rho)) < 1e-12
            assert sr(1, rs + 0.01, rho) > sr(a, rs + 0.01, rho)
    k = optimize.minimize_scalar(lambda k: -sr(k, 0.7, 0.2), bounds=(0, 5), method="bounded").x
    assert abs(k - (0.7 - 0.2) / (1 - 0.2 * 0.7)) < 1e-4


# ------------------------------------------------------------------------------------- 21-30


def test_p21_stale_index_autocorrelation():
    g = rng(18)
    m, pi = g.standard_normal(2_000_000), 0.1
    x = (1 - pi) * m[1:] + pi * m[:-1]
    want = pi * (1 - pi) / ((1 - pi) ** 2 + pi**2)
    assert abs(np.corrcoef(x[1:], x[:-1])[0, 1] - want) < 0.004


def test_p22_effective_sample_and_linear_leak():
    h = 21
    assert abs(1 + 2 * sum(1 - j / h for j in range(1, h)) - h) < 1e-12
    g = rng(19)
    n, p = 300, 11
    r2 = []
    for _ in range(2000):
        Q = np.linalg.qr(np.c_[np.ones(n), g.standard_normal((n, p))])[0]
        y = g.standard_normal(n)
        y -= y.mean()
        r2.append(((Q[:, 1:].T @ y) ** 2).sum() / (y @ y))
    assert abs(np.mean(r2) - p / (n - 1)) < 0.0015
    assert abs(2 * 20 / (2520 / 5) - 0.08) < 0.001


def _emax(n):
    return (1 - EULER) * N.ppf(1 - 1 / n) + EULER * N.ppf(1 - 1 / (n * np.e))


def test_p23_dsr_threshold_and_sidak():
    assert abs(_emax(100) - 2.53) < 0.005 and abs(_emax(1000) - 3.26) < 0.01
    assert abs(1 - N.cdf(4.2) ** 100 - 0.0013) < 1e-4
    z = N.ppf(0.95 ** (1 / 100))
    assert abs(z - 3.28) < 0.01 and abs(1 - N.cdf(z) ** 100 - 0.05) < 1e-12
    assert abs(np.sqrt(0.2) * _emax(1000) - 1.46) < 0.01
    # A.1: standard error of a Sharpe ratio with skewed, fat-tailed returns
    g = rng(20)
    T, mu = 1000, 0.3
    x = g.gamma(4.0, size=(20_000, T))
    x = mu - (x - 4) / 2  # negative skew -1, kurtosis 4.5, unit variance
    sr = x.mean(1) / x.std(1)
    assert abs(T * sr.var() / (1 + 1.0 * mu + 3.5 / 4 * mu**2) - 1) < 0.05


def test_p24_recency_kernel_and_filter_threshold():
    e = rng(21).standard_normal(60)
    e -= e.mean()
    X = np.cumsum(e)
    w = np.arange(60) / 60
    assert abs(X[-1]) < 1e-12 and abs(-X.mean() - w @ e) < 1e-12
    age = np.arange(59, -1, -1)
    assert abs((w @ age) / w.sum() - 20) < 0.7
    assert abs(np.exp(-1 / 30) - 0.967) < 5e-4


def test_p25_steady_state_kalman_is_ewma():
    s2, q = 1.7, 0.003
    P = 1.0
    for _ in range(20_000):
        k = P * s2 / (P * s2 + 1)
        P = (1 - k) * P + q
    assert abs(k**2 / (1 - k) - q * s2) < 1e-10
    lam, S = 1 - k, 0.0
    for _ in range(20_000):
        S = lam * S + s2
    assert abs(s2 / S - k) < 1e-10


def test_p26_short_maturity_skew_bound():
    # Euler simulation of the martingale part with small T
    g = rng(22)
    n, steps, T, v0, sig, rho = 400_000, 40, 0.02, 0.04, 0.4, -0.7
    dt = T / steps
    v, M = np.full(n, v0), np.zeros(n)
    for _ in range(steps):
        z1, z2 = g.standard_normal(n), g.standard_normal(n)
        M += np.sqrt(np.maximum(v, 0) * dt) * z1
        v += sig * np.sqrt(np.maximum(v, 0) * dt) * (rho * z1 + np.sqrt(1 - rho**2) * z2)
    want = 1.5 * rho * sig * np.sqrt(T / v0)
    assert abs(stats.skew(M) - want) < 0.03
    assert abs(1.5 * 0.58 * np.sqrt(30 / 365) / 0.17 - 1.47) < 0.01


def test_p30_cvar_leland_and_band():
    g = rng(23)
    L = np.sort(g.standard_t(4, 200_000))
    al = 0.95
    z = optimize.minimize_scalar(lambda z: z + np.maximum(L - z, 0).mean() / (1 - al), bounds=(0, 10), method="bounded").fun
    assert abs(z - L[int(al * len(L)):].mean()) < 1e-4
    # band: minimise trading cost at the edges plus quadratic risk inside a uniform band
    kap, S, G, gam, sig = 5e-4, 100.0, 0.05, 1.0, 0.01
    cost = lambda H: kap * S * (G * S * sig) ** 2 / (2 * H) + gam / 2 * sig**2 * S**2 * H**2 / 3
    H = optimize.minimize_scalar(cost, bounds=(1e-4, 2), method="bounded", options={"xatol": 1e-10}).x
    assert abs(H - (1.5 * kap * S * G**2 / gam) ** (1 / 3)) < 1e-4
