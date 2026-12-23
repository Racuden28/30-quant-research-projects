import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import Day, _fast_parse, parse_text  # noqa: E402
from mm import fit_intensity, glft, hypothetical_fills, null_world, rolling_sum, simulate  # noqa: E402


def synth_day(S=4000, seed=0, tick=0.01, p0=100.0, vol=2e-4):
    rng = np.random.default_rng(seed)
    lm = np.log(p0) + np.cumsum(rng.normal(0, vol, S))
    mid = np.exp(lm)
    prev = np.r_[mid[0], mid[:-1]]
    rng_lo = np.minimum(prev, mid) * (1 - np.abs(rng.normal(0, vol, S)))
    rng_hi = np.maximum(prev, mid) * (1 + np.abs(rng.normal(0, vol, S)))
    z = np.zeros(S)
    return Day("SYN", "2020-01-01", False, tick, 0, mid, rng_lo, rng_hi, z + 1, z + 1, (z + 1).astype(np.int32),
               (z + 1).astype(np.int32), mid - tick / 2, mid + tick / 2, S)


def test_parsers_agree():
    txt = "#tick=0.01;d=2;ref0=10000;s0=43200;rows=9\n1,-2,1,-2,1,0.5,0.2,2,1\n3,,4,,4,1.0,0,1,0\n1,-1,,-1,,0,2,0,3"
    h1, a1 = parse_text(txt)
    h2, a2 = _fast_parse(txt)
    assert h1 == h2
    np.testing.assert_allclose(np.nan_to_num(a1, nan=-9), np.nan_to_num(a2, nan=-9))
    # second row: ref = 10000 + 1 (last buy of row 1) -> max_buy = 10005
    assert a1[1, 2] == 10005 and a1[2, 1] == 10004


def test_rolling_sum():
    x = np.arange(10.0)
    r = rolling_sum(x, 3)
    assert r[0] == 0 and r[2] == 3 and r[9] == 7 + 8 + 9


def test_pnl_decomposition_is_exact():
    d = synth_day()
    r = hypothetical_fills(d, 1.0, [0, 60])
    b = r["bid"]
    i = b["idx"]
    m = d.mid[i - 1]
    px = np.floor(m * (1 - 1e-4) / d.tick + 1e-9) * d.tick
    direct = (d.mid[i + 60] - px) / m * 1e4
    np.testing.assert_allclose(b["half_spread"] + b["within"] + b["post"][60], direct, atol=1e-9)
    assert np.all(d.lo[i] < px)


def test_martingale_has_no_post_fill_drift_but_has_within_second_loss():
    d = synth_day(S=200000, seed=3)
    r = hypothetical_fills(d, 2.0, [60])
    post = np.r_[r["bid"]["post"][60], r["ask"]["post"][60]]
    within = np.r_[r["bid"]["within"], r["ask"]["within"]]
    se = post.std() / np.sqrt(len(post))
    assert abs(post.mean()) < 4 * se          # no information after the fill second
    assert within.mean() < 0                  # but a mechanical loss inside it


def test_null_world_preserves_magnitudes():
    d = synth_day(S=5000, seed=1)
    n = null_world(d, np.random.default_rng(0))
    x, y = np.abs(np.diff(np.log(d.mid))), np.abs(np.diff(np.log(n.mid)))
    np.testing.assert_allclose(np.sort(x), np.sort(y), rtol=1e-9, atol=1e-12)
    assert np.all(n.lo <= np.maximum(n.mid, np.r_[n.mid[0], n.mid[:-1]]) + 1e-9)


def test_simulator_inventory_limit_and_accounting():
    S = 50
    m = np.full(S, 100.0)
    lo = np.full(S, 50.0)        # every bid fills
    hi = np.full(S, -np.inf)     # no ask fills
    mid = np.full(S, 100.0)
    z = np.zeros(S)
    on = np.ones(S, bool)
    pnl, fees, inv, ft, fs, fp, fm = simulate(m, lo, hi, mid, z + 1.0, z + 1.0, z, on, on, 0.01, 10, 0.0, True)
    assert inv.max() == 10 and len(ft) == 10
    # each fill bought at 99.99 and is marked at 100: +1 bp of a lot each
    assert abs(pnl - 10 * 1.0) < 1e-6


def test_glft_limits():
    c, om = glft(1.0, 0.5, np.array([1.0]), 1e-6)
    assert abs(c[0] - 0.5 * om[0] - 2.0) < 1e-3     # gamma -> 0: half-spread 1/k
    A, k = fit_intensity([1, 2, 3], np.exp(np.log(2.0) - 0.7 * np.array([1, 2, 3])))
    assert abs(A - 2.0) < 1e-9 and abs(k - 0.7) < 1e-9


def test_python_and_numba_simulators_agree():
    import mm
    if not mm.HAVE_NUMBA:
        return
    d = synth_day(S=6000, seed=5)
    m = np.r_[np.nan, d.mid[:-1]]
    S = len(m)
    rng = np.random.default_rng(2)
    db = np.abs(rng.normal(1.5, 0.5, S))
    da = np.abs(rng.normal(1.5, 0.5, S))
    om = np.full(S, 0.2)
    on = rng.random(S) < 0.9
    for strict in (True, False):
        a = mm._simulate_nb(m, d.lo, d.hi, d.mid, db, da, om, on, on, d.tick, 10, 1.0, strict)
        b = mm._simulate_py(m, d.lo, d.hi, d.mid, db, da, om, on, on, d.tick, 10, 1.0, strict)
        assert abs(a[0] - b[0]) < 1e-6 and len(a[3]) == len(b[3]) > 50
        np.testing.assert_array_equal(a[2], b[2])


def test_null_world_survives_leading_missing_prices():
    """Regression: a day whose first seconds have no trade (NaN mid) must still give a usable null world."""
    d = synth_day(S=3000, seed=3)
    d.mid = d.mid.copy()
    d.mid[:25] = np.nan
    n = null_world(d, np.random.default_rng(1))
    assert np.isfinite(n.mid[25:]).all() and np.isnan(n.mid[:25]).all()
    assert abs(n.mid[25] - d.mid[25]) < 1e-12
    r = hypothetical_fills(n, 1.0, [60])
    assert len(r["bid"]["idx"]) + len(r["ask"]["idx"]) > 0
