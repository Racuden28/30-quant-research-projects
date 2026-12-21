"""Data-cleaning rules that guard against look-ahead and XBRL unit errors."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import data as dt  # noqa: E402


def _panel(shares, avail=None):
    n = len(shares)
    d = pd.date_range("2015-01-31", periods=n, freq="ME")
    av = avail if avail is not None else list(d)
    s = np.asarray(shares, float)
    return pd.DataFrame({"cik": 1, "date": d, "sh_avail": av, "shares_adj": s, "shares_base": s})


def test_scale_slip_is_always_rejected():
    p = _panel([5e5] * 6 + [5e8] + [5e5] * 3)          # one filing with shares x1000
    out = dt.clean_share_units(p)
    assert len(out) == 9 and (out.shares_base == 5e5).all()


def test_genuine_change_needs_a_second_filing():
    d = pd.date_range("2015-01-31", periods=10, freq="ME")
    avail = list(d[:6]) + [d[6], d[7], d[7], d[7]]   # new level filed at month 6, confirmed by a later filing at month 7
    p = _panel([1e5] * 6 + [4e5] * 4, avail)
    out = dt.clean_share_units(p)
    # month 6 is rejected (nothing confirms it yet: no look-ahead); from month 7 on the new level is accepted
    assert d[6] not in set(out.date)
    assert set(d[7:]) <= set(out.date)


def test_repeated_rows_of_one_filing_do_not_confirm():
    d = pd.date_range("2015-01-31", periods=10, freq="ME")
    avail = list(d[:6]) + [d[6]] * 4                 # the same filing carried forward is not a confirmation
    p = _panel([1e5] * 6 + [4e5] * 4, avail)
    out = dt.clean_share_units(p)
    assert len(out) == 6


def test_label_events_drops_rows_from_the_event_on():
    p = pd.DataFrame({"cik": 7, "date_m": pd.date_range("2019-01-31", periods=24, freq="ME")})
    ev = pd.DataFrame({"cik": [7], "event_date": [pd.Timestamp("2020-03-15")]})
    out = dt.label_events(p, ev)
    assert out.date_m.max() < pd.Timestamp("2020-03-15")
    assert out.loc[out.date_m == pd.Timestamp("2019-03-31"), "y12"].item() == 1   # event within (t, t+12m]
    assert out.loc[out.date_m == pd.Timestamp("2019-02-28"), "y12"].item() == 0   # 2020-02-28 < event
    assert out.loc[out.date_m == pd.Timestamp("2019-02-28"), "y24"].item() == 1


def test_compact_file_parses_and_counts():
    N, E, B, S = dt.load_compact()
    assert (len(N), len(E), len(B), len(S)) == (894, 1084, 49250, 42764)
    bs = dt.balance_sheets(B)
    assert (bs.bs_avail >= bs.bs_end).all()          # a balance sheet is never usable before its period ends
    sh = dt.share_counts(S)
    assert (sh.sh_avail >= sh.sh_date).all()
