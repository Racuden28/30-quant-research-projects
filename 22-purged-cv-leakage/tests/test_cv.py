import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cv import splits  # noqa: E402
from data import despike, hampel  # noqa: E402
from features import make_features, make_target  # noqa: E402

T, N = 600, 4
DPOS = np.repeat(np.arange(T), N)


def label_overlap(train_d, test_d, h):
    """Any pair of rows whose label windows [d+1, d+h] intersect."""
    lo, hi = test_d.min(), test_d.max()
    cand = train_d[(train_d > lo - h) & (train_d < hi + h)]
    tset = np.unique(test_d)
    return any(np.any(np.abs(tset - d) < h) for d in np.unique(cand))


@pytest.mark.parametrize("h", [1, 5, 21])
@pytest.mark.parametrize("scheme", ["purged", "embargoed", "cpcv", "walkforward"])
def test_no_label_overlap_after_purge(scheme, h):
    for tr, te, _ in splits(scheme, DPOS, h, k=5, e=10):
        assert not label_overlap(DPOS[tr], DPOS[te], h)
        assert not (tr & te).any()


@pytest.mark.parametrize("h", [5, 21])
def test_blocked_without_purge_does_overlap(h):
    assert any(label_overlap(DPOS[tr], DPOS[te], h) for tr, te, _ in splits("blocked", DPOS, h, k=5))


def test_embargo_removes_rows_after_each_test_block():
    h, e = 5, 30
    for tr, te, blocks in splits("embargoed", DPOS, h, k=5, e=e):
        (a, b), = blocks
        d = DPOS[tr]
        assert not ((d > b) & (d <= b + h - 1 + e)).any()
        if b + h + e < T:
            assert (d == b + h + e).any()        # first row after the embargo is kept


def test_walkforward_trains_only_on_the_past():
    h, e = 21, 7
    for tr, te, _ in splits("walkforward", DPOS, h, k=5, e=e):
        assert DPOS[tr].max() <= DPOS[te].min() - h - e


def test_date_shuffled_keeps_dates_together():
    for tr, te, _ in splits("date_shuffled", DPOS, 1, k=5, seed=3):
        assert not set(DPOS[tr]) & set(DPOS[te])


def test_row_shuffled_splits_dates():
    tr, te, _ = next(splits("shuffled", DPOS, 1, k=5, seed=3))
    assert set(DPOS[tr]) & set(DPOS[te])


def test_blocked_partitions_and_cpcv_paths():
    seen = np.zeros(len(DPOS), int)
    for _, te, _ in splits("blocked", DPOS, 1, k=5):
        seen += te
    assert (seen == 1).all()
    cnt = np.zeros(len(DPOS), int)
    S = list(splits("cpcv", DPOS, 1, cpcv_n=6, cpcv_k=2))
    for _, te, _ in S:
        cnt += te
    assert len(S) == 15 and (cnt == 5).all()     # C(6,2) splits, 5 backtest paths


def _toy_returns(seed=0, n=400):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(rng.standard_t(4, (n, 3)) * 0.006, idx, ["A", "B", "C"])


def test_features_have_no_look_ahead():
    R = _toy_returns()
    F = make_features(R)
    t = R.index[300]
    R2 = R.copy()
    R2.loc[R.index > t] = R2.loc[R.index > t].to_numpy()[::-1] * 3   # scramble the future
    F2 = make_features(R2)
    for k in F:
        if k == "xs_mom21":
            continue
        pd.testing.assert_series_equal(F[k].loc[t], F2[k].loc[t])


def test_target_alignment():
    R = _toy_returns()
    F = make_features(R)
    y = make_target(R, "ret", 5, F["_v63"])
    t = 200
    expect = R.iloc[t + 1:t + 6, 0].sum() / (F["_v63"].iloc[t, 0] / np.sqrt(252) * np.sqrt(5))
    assert np.isclose(y.iloc[t, 0], np.clip(expect, -6, 6))
    v = make_target(R, "vol", 5, F["_v63"])
    assert np.isclose(v.iloc[t, 0], np.log(np.sqrt((R.iloc[t + 1:t + 6, 0] ** 2).mean() * 252)))
    assert y.iloc[-5:].isna().all().all()


def test_despike_and_hampel():
    idx = pd.bdate_range("2015-01-01", periods=300)
    p = pd.Series(100 * np.exp(np.cumsum(np.full(300, 1e-4))), idx)
    p.iloc[100] *= 1.2                          # one-day spike, undone next day
    p.iloc[200:] *= 0.8                         # permanent jump (like CHF in 2015)
    q, n = despike(p)
    assert n == 1 and np.isnan(q.iloc[100]) and not q.iloc[200:].isna().any()
    p2 = p.copy()
    p2.iloc[[150, 151, 154, 156]] = p2.iloc[150] * 0.8   # stale off-market run
    q2, n2 = hampel(p2)
    assert n2 == 5 and q2.iloc[[100, 150, 151, 154, 156]].isna().all()   # the run and the old spike
    assert q2.iloc[200:].notna().all()
