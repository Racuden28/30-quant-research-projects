"""Merton (1974) distance-to-default engines.

All functions are vectorised over firms. Units: values in USD (any common scale),
volatilities and rates annualised, T in years.

    E = V N(d1) - F e^{-rT} N(d2)                      (equity is a call on assets)
    sigma_E E = N(d1) sigma_V V                        (Ito)
    DD = [ln(V/F) + (mu - sigma_V^2/2) T] / (sigma_V sqrt T),   PD = N(-DD)

Three ways to get the unobserved (V, sigma_V):
  * naive (Bharath & Shumway 2008): V = E + F, sigma_V = E/V sigma_E + F/V (0.05 + 0.25 sigma_E)
  * two-equation solve (Jones, Mason & Rosenfeld 1984; Ronn & Verma 1986): solve both equations at one date
  * iterative KMV (Crosbie & Bohn; Vassalou & Xing 2004): invert the call price on each day of the past year,
    re-estimate sigma_V from the implied asset returns, repeat to convergence
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

_EPS = 1e-12


def bsm_equity(V, F, r, sigma_V, T=1.0):
    """Equity value as a European call on assets (vectorised)."""
    V, F, r, sigma_V = map(np.asarray, (V, F, r, sigma_V))
    s = sigma_V * np.sqrt(T)
    d1 = (np.log(V / F) + (r + 0.5 * sigma_V**2) * T) / s
    d2 = d1 - s
    return V * ndtr(d1) - F * np.exp(-r * T) * ndtr(d2)


def d1_of(V, F, r, sigma_V, T=1.0):
    return (np.log(V / F) + (r + 0.5 * sigma_V**2) * T) / (sigma_V * np.sqrt(T))


def distance_to_default(V, F, mu, sigma_V, T=1.0):
    """Physical-measure distance to default."""
    return (np.log(V / F) + (mu - 0.5 * sigma_V**2) * T) / (sigma_V * np.sqrt(T))


def pd_from_dd(dd):
    return ndtr(-np.asarray(dd))


def naive_dd(E, F, sigma_E, mu, T=1.0):
    """Bharath & Shumway (2008) naive DD. mu is the firm's past 12-month stock return."""
    E, F, sigma_E, mu = map(np.asarray, (E, F, sigma_E, mu))
    V = E + F
    sigma_D = 0.05 + 0.25 * sigma_E
    sigma_V = E / V * sigma_E + F / V * sigma_D
    return distance_to_default(V, F, mu, sigma_V, T), V, sigma_V


def invert_call_for_V(E, F, r, sigma_V, T=1.0, tol=1e-10, max_iter=100):
    """Asset value V such that bsm_equity(V) = E, for given sigma_V. Safeguarded Newton.

    The call price is increasing and convex in V with dE/dV = N(d1) in (0, 1), and E < V < E + F,
    so Newton from V0 = E + F e^{-rT} (an upper bound) converges monotonically from above.
    """
    E, F, r, sigma_V = np.broadcast_arrays(*map(lambda x: np.asarray(x, float), (E, F, r, sigma_V)))
    V = E + F * np.exp(-r * T)          # call >= V - K e^{-rT}, so this V gives call >= E
    lo = E.copy()                          # call <= V, so V >= E
    for _ in range(max_iter):
        f = bsm_equity(V, F, r, sigma_V, T) - E
        g = ndtr(d1_of(V, F, r, sigma_V, T))
        step = f / np.maximum(g, _EPS)
        Vn = np.maximum(V - step, 0.5 * (V + lo))  # never jump below the lower bound
        if np.all(np.abs(Vn - V) <= tol * np.maximum(V, 1.0)):
            V = Vn
            break
        V = Vn
    return V


def solve_two_equation(E, F, r, sigma_E, T=1.0, n_bisect=70, lo=1e-4, hi=5.0):
    """Solve E = C(V, sigma_V) and sigma_E E = N(d1) sigma_V V jointly.

    For each trial sigma_V the call price is inverted for V, which leaves one equation in sigma_V,
    g(sigma_V) = N(d1) sigma_V V - sigma_E E. It is solved by vectorised bisection on log sigma_V,
    which is slower than Newton but cannot diverge for deeply insolvent firms.
    Returns (V, sigma_V, converged); converged means |g| < 1e-6 sigma_E E and E/(E+F) > 0.1%.
    """
    E, F, r, sigma_E = np.broadcast_arrays(*map(lambda x: np.asarray(x, float), (E, F, r, sigma_E)))

    def g(sv):
        V = invert_call_for_V(E, F, r, sv, T)
        return ndtr(d1_of(V, F, r, sv, T)) * sv * V - sigma_E * E, V

    a = np.full(E.shape, np.log(lo)); b = np.full(E.shape, np.log(hi))
    ga, _ = g(np.exp(a))
    for _ in range(n_bisect):
        mid = 0.5 * (a + b)
        gm, _ = g(np.exp(mid))
        same = np.sign(gm) == np.sign(ga)
        a = np.where(same, mid, a); ga = np.where(same, gm, ga)
        b = np.where(same, b, mid)
    sigma_V = np.exp(0.5 * (a + b))
    gv, V = g(sigma_V)
    conv = np.abs(gv) < 1e-6 * np.maximum(sigma_E * E, _EPS)
    # With equity below ~0.1% of firm value the two equations no longer pin down sigma_V
    # (many pairs fit); such firm-months are flagged as not identified.
    conv &= E / (E + F) > 1e-3
    return V, sigma_V, conv


def iterative_kmv(E_path, F, r, T=1.0, dt=1 / 252, tol=1e-4, max_iter=100):
    """KMV iteration for ONE firm on its past-year daily equity values E_path (oldest first).

    F and r are held at their value on the forecast date (the usual implementation).
    Returns (V_last, sigma_V, mu_V, converged), where mu_V is the mean log asset return (annualised).
    """
    E_path = np.asarray(E_path, float)
    lr = np.diff(np.log(E_path))
    sigma_E = lr.std(ddof=1) / np.sqrt(dt)
    sigma_V = sigma_E * E_path[-1] / (E_path[-1] + F)
    conv = False
    for _ in range(max_iter):
        V = invert_call_for_V(E_path, F, r, sigma_V, T)
        a = np.diff(np.log(V))
        new = a.std(ddof=1) / np.sqrt(dt)
        if abs(new - sigma_V) < tol:
            sigma_V = new
            conv = True
            break
        sigma_V = new
    V = invert_call_for_V(E_path, F, r, sigma_V, T)
    a = np.diff(np.log(V))
    mu_V = a.mean() / dt + 0.5 * sigma_V**2
    return V[-1], sigma_V, mu_V, conv


def merton_spread(V, F, r, sigma_V, T=1.0):
    """Risk-neutral credit spread of the zero-coupon debt implied by the model (decimal)."""
    D = V - bsm_equity(V, F, r, sigma_V, T)
    y = -np.log(np.maximum(D, _EPS) / F) / T
    return y - r


def dd_from_pd(pd):
    return -ndtri(np.clip(pd, 1e-15, 1 - 1e-15))
