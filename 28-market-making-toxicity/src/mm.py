"""Core market-making machinery: features, hypothetical fills, null world and the quoting simulator.

Conventions
-----------
* Seconds are indexed t = 0..S-1. `mid[t]` is the mid proxy at the END of second t.
* A quote that is live during second t is set from information up to the end of second t-1-L
  (L = extra latency in seconds, 0 by default).
* Depths δ and P&L are in basis points of the reference mid used to set the quote.
* For a bid filled in second t at price b, the P&L at horizon h is (mid[t+h] - b)/m * 1e4, where m
  is the quoting mid. It splits exactly into
      quoted half-spread   (m - b)/m
    + within-second move   (mid[t] - m)/m            (h = 0 part of the adverse move)
    + post-fill drift      (mid[t+h] - mid[t])/m
  The adverse selection is minus the sum of the last two. Asks mirror this with the sign flipped.
"""
from __future__ import annotations

import numpy as np
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:          # Pyodide (in-browser run): pure-python fallback below
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

BPS = 1e4


# ----------------------------------------------------------------------------- features
def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing sum over the last w seconds INCLUDING the current one."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = c[w:] - c[:-w]
    return np.concatenate([c[1:w], out])


def features(day, L: int = 0) -> dict:
    """State variables known when the quote for second t is set (end of second t-1-L).

    Returned arrays are aligned to t (the live second)."""
    S = len(day.mid)
    mid = day.mid
    lr = np.zeros(S)
    lr[1:] = np.diff(np.log(mid)) * BPS
    lr = np.nan_to_num(lr)
    vb, vs = day.vb * np.nan_to_num(mid), day.vs * np.nan_to_num(mid)   # quote-currency volume
    out = {}
    for w in (10, 60):
        b, s = rolling_sum(vb, w), rolling_sum(vs, w)
        out[f"ofi{w}"] = np.where(b + s > 0, (b - s) / np.maximum(b + s, 1e-12), 0.0)
        out[f"ret{w}"] = rolling_sum(lr, w)
    out["rv60"] = np.sqrt(rolling_sum(lr ** 2, 60) / 60.0)          # bps per sqrt(second)
    out["rv300"] = np.sqrt(rolling_sum(lr ** 2, 300) / 300.0)
    out["act60"] = np.log1p(rolling_sum((day.nb + day.ns).astype(float), 60))
    lag = 1 + L
    for k in list(out):
        v = np.full(S, np.nan)
        v[lag:] = out[k][:-lag]
        out[k] = v
    m = np.full(S, np.nan)
    m[lag:] = mid[:-lag]
    out["m"] = m
    return out


# ----------------------------------------------------------------------------- hypothetical fills
def quote_prices(m: np.ndarray, delta_bps: float, tick: float):
    """Bid/ask prices at depth δ from the quoting mid, rounded away from the mid to the tick."""
    b = np.floor(m * (1 - delta_bps / BPS) / tick + 1e-9) * tick
    a = np.ceil(m * (1 + delta_bps / BPS) / tick - 1e-9) * tick
    return b, a


def hypothetical_fills(day, delta_bps: float, horizons, L: int = 0, rule: str = "strict",
                       sl: slice | None = None):
    """Fills of a unit quote posted at depth δ on both sides, every second, independent of inventory.

    Returns dict with, per side, the fill mask and the P&L decomposition at each horizon."""
    S = len(day.mid)
    f = features(day, L)
    m = f["m"]
    b, a = quote_prices(m, delta_bps, day.tick)
    with np.errstate(invalid="ignore"):
        if rule == "strict":
            fb, fa = day.lo < b, day.hi > a
        else:
            fb, fa = day.lo <= b, day.hi >= a
    ok = np.isfinite(m)
    if sl is not None:
        w = np.zeros(S, bool)
        w[sl] = True
        ok &= w
    H = max(horizons)
    ok[S - H:] = False
    fb &= ok
    fa &= ok
    res = {}
    for side, mask, px, sgn in (("bid", fb, b, 1.0), ("ask", fa, a, -1.0)):
        idx = np.flatnonzero(mask)
        mm = m[idx]
        q = sgn * (mm - px[idx]) / mm * BPS
        w0 = sgn * (day.mid[idx] - mm) / mm * BPS
        post = {h: sgn * (day.mid[idx + h] - day.mid[idx]) / mm * BPS for h in horizons}
        res[side] = dict(idx=idx, half_spread=q, within=w0, post=post)
    res["n_seconds"] = int(ok.sum())
    return res


# ----------------------------------------------------------------------------- null world
def null_world(day, rng: np.random.Generator):
    """Sign-randomised copy of a day: each second's mid move, its intra-second print range and its
    buy/sell volumes are mirrored with probability 1/2. Magnitudes, volatility clustering and the
    joint law of (range, close) inside a second are kept; any predictability of the future sign
    from the past is destroyed, so the post-fill drift has mean zero by construction."""
    import copy

    d = copy.copy(day)
    mid = day.mid
    S = len(mid)
    flip = rng.random(S) < 0.5
    lm = np.log(mid)
    x = np.zeros(S)
    x[1:] = np.diff(lm)
    x = np.nan_to_num(x)
    prev = np.concatenate([[lm[0]], lm[:-1]])
    lo_rel = np.log(day.lo) - prev          # -inf/inf handled below
    hi_rel = np.log(np.where(np.isfinite(day.hi), day.hi, np.nan)) - prev
    with np.errstate(invalid="ignore"):
        lo_rel = np.where(np.isfinite(day.lo), lo_rel, np.nan)
    xs = np.where(flip, -x, x)
    c = np.cumsum(xs)
    ok = np.flatnonzero(np.isfinite(lm))
    k = ok[0] if len(ok) else 0              # anchor on the first second with a price (leading NaNs)
    new_lm = lm[k] + c - c[k]
    new_lm[np.isnan(lm)] = np.nan
    new_prev = np.concatenate([[new_lm[0]], new_lm[:-1]])
    nlo = np.where(flip, -hi_rel, lo_rel)
    nhi = np.where(flip, -lo_rel, hi_rel)
    d.mid = np.exp(new_lm)
    d.lo = np.where(np.isnan(nlo), np.inf, np.exp(new_prev + nlo))
    d.hi = np.where(np.isnan(nhi), -np.inf, np.exp(new_prev + nhi))
    d.vb = np.where(flip, day.vs, day.vb)
    d.vs = np.where(flip, day.vb, day.vs)
    d.nb = np.where(flip, day.ns, day.nb)
    d.ns = np.where(flip, day.nb, day.ns)
    d.tick = day.tick * 1e-6               # null prices are off-grid: quote at the exact depth
    return d


# ----------------------------------------------------------------------------- simulator
@njit(cache=True)
def _simulate_nb(m, lo, hi, mid, db0, da0, omega, bid_on, ask_on, tick, qmax, fee_bps, strict):
    """Sequential one-lot market maker.

    db0/da0: inventory-free bid/ask depths (bps) for each live second; omega: skew per lot (bps);
    bid depth = db0 + q*omega, ask depth = da0 - q*omega (GLFT form). bid_on/ask_on: quoting flags.
    Lot = 1/m0 base units (one unit of quote currency at the first mid), so P&L is in bps of a lot.
    Returns per-second inventory, and fill records (t, side, price, quoting mid)."""
    S = len(m)
    q = 0
    cash = 0.0
    m0 = np.nan
    for t in range(S):
        if m[t] == m[t]:
            m0 = m[t]
            break
    lot = 1.0 / m0
    inv = np.zeros(S, np.int64)
    ft = np.empty(2 * S, np.int64)
    fs = np.empty(2 * S, np.int64)
    fp = np.empty(2 * S)
    fm = np.empty(2 * S)
    nf = 0
    fees = 0.0
    for t in range(S):
        mt = m[t]
        if mt == mt and db0[t] == db0[t]:
            if bid_on[t] and q < qmax:
                d = db0[t] + q * omega[t]
                if d < 0.0:
                    d = 0.0
                b = np.floor(mt * (1.0 - d / 1e4) / tick + 1e-9) * tick
                hit = lo[t] < b if strict else lo[t] <= b
                if hit:
                    q += 1
                    cash -= b * lot
                    fees += b * lot * fee_bps / 1e4
                    ft[nf] = t; fs[nf] = 1; fp[nf] = b; fm[nf] = mt; nf += 1
            if ask_on[t] and q > -qmax:
                d = da0[t] - q * omega[t]
                if d < 0.0:
                    d = 0.0
                a = np.ceil(mt * (1.0 + d / 1e4) / tick - 1e-9) * tick
                hit = hi[t] > a if strict else hi[t] >= a
                if hit:
                    q -= 1
                    cash += a * lot
                    fees += a * lot * fee_bps / 1e4
                    ft[nf] = t; fs[nf] = -1; fp[nf] = a; fm[nf] = mt; nf += 1
        inv[t] = q
    # mark to the last valid mid
    last = np.nan
    for t in range(S - 1, -1, -1):
        if mid[t] == mid[t]:
            last = mid[t]
            break
    pnl = (cash + q * lot * last - fees) * 1e4      # bps of one lot
    return pnl, fees * 1e4, inv, ft[:nf], fs[:nf], fp[:nf], fm[:nf]


# ----------------------------------------------------------------------------- GLFT
def glft(A: float, k: float, sigma: np.ndarray, gamma: float):
    """Guéant (2017) closed-form approximation, infinite horizon, unit lots.

    A: fills per second at zero depth, k: decay per bp, sigma: bps per sqrt(second), gamma: risk
    aversion per (bp * lot). Returns (inventory-free half-spread incl. the half-skew, skew per lot)."""
    c = np.log1p(gamma / k) / gamma
    omega = np.sqrt(sigma ** 2 * gamma / (2 * k * A) * (1 + gamma / k) ** (1 + k / gamma))
    return c + 0.5 * omega, omega


def fit_intensity(deltas, rates):
    """Least squares fit of log(rate) = log A - k δ on the depths with positive fill rates."""
    d = np.asarray(deltas, float)
    r = np.asarray(rates, float)
    ok = r > 0
    X = np.c_[np.ones(ok.sum()), -d[ok]]
    beta, *_ = np.linalg.lstsq(X, np.log(r[ok]), rcond=None)
    return float(np.exp(beta[0])), float(beta[1])


def _simulate_py(m, lo, hi, mid, db0, da0, omega, bid_on, ask_on, tick, qmax, fee_bps, strict):
    """Same algorithm as _simulate_nb on python lists (fast enough without numba)."""
    import math
    S = len(m)
    m_, lo_, hi_, db_, da_, om_ = m.tolist(), lo.tolist(), hi.tolist(), db0.tolist(), da0.tolist(), omega.tolist()
    bo_, ao_ = bid_on.tolist(), ask_on.tolist()
    m0 = next(x for x in m_ if x == x)
    lot = 1.0 / m0
    q = 0
    cash = 0.0
    fees = 0.0
    inv = [0] * S
    ft, fs, fp, fm = [], [], [], []
    fl, ce = math.floor, math.ceil
    for t in range(S):
        mt = m_[t]
        d0 = db_[t]
        if mt == mt and d0 == d0:
            if bo_[t] and q < qmax:
                d = d0 + q * om_[t]
                if d < 0.0:
                    d = 0.0
                b = fl(mt * (1.0 - d / 1e4) / tick + 1e-9) * tick
                if (lo_[t] < b) if strict else (lo_[t] <= b):
                    q += 1
                    cash -= b * lot
                    fees += b * lot * fee_bps / 1e4
                    ft.append(t); fs.append(1); fp.append(b); fm.append(mt)
            if ao_[t] and q > -qmax:
                d = da_[t] - q * om_[t]
                if d < 0.0:
                    d = 0.0
                a = ce(mt * (1.0 + d / 1e4) / tick - 1e-9) * tick
                if (hi_[t] > a) if strict else (hi_[t] >= a):
                    q -= 1
                    cash += a * lot
                    fees += a * lot * fee_bps / 1e4
                    ft.append(t); fs.append(-1); fp.append(a); fm.append(mt)
        inv[t] = q
    mv = mid[np.isfinite(mid)]
    last = float(mv[-1]) if len(mv) else float("nan")
    pnl = (cash + q * lot * last - fees) * 1e4
    return (pnl, fees * 1e4, np.array(inv, np.int64), np.array(ft, np.int64), np.array(fs, np.int64),
            np.array(fp, float), np.array(fm, float))


def simulate(*args):
    """Sequential one-lot market maker (see _simulate_nb for the arguments)."""
    return _simulate_nb(*args) if HAVE_NUMBA else _simulate_py(*args)


def pmap(func, jobs, chunksize=1):
    """Parallel map when multiprocessing is available (NPROC>1), serial otherwise (Pyodide)."""
    import os
    n = int(os.environ.get("NPROC", os.cpu_count() or 1))
    if n <= 1:
        for j in jobs:
            yield func(j)
        return
    from multiprocessing import Pool
    with Pool(n) as pool:
        yield from pool.imap(func, jobs, chunksize=chunksize)
