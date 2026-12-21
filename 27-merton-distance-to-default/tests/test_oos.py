import sys, pathlib
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import oos
import stats as st


def test_fast_auc_equals_auc_on_duplicated_rows():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1; s = np.round(rng.normal(size=500) + y, 1)
    w = rng.integers(0, 4, 500)
    rep = np.repeat(np.arange(500), w)
    assert np.isclose(oos.FastAUC(y, s)(w), st.auc(y[rep], s[rep]))
    assert np.isclose(oos.FastAUC(y, s)(), st.auc(y, s))


def _toy_panel(seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", "2016-12-31", freq="ME")
    rows = []
    for f in range(300):
        risk = rng.normal()
        for d in dates:
            rows.append((f, d, risk + rng.normal(scale=0.3)))
    p = pd.DataFrame(rows, columns=["cik", "date", "x"])
    p["y"] = rng.random(len(p)) < 1 / (1 + np.exp(-(-5 + 1.5 * p.x)))
    return p


def test_refit_never_uses_unresolved_labels():
    p = _toy_panel()
    seen = {}
    orig = st.fit_logit

    def spy(X, y, **k):
        seen.setdefault("n", []).append(len(y))
        return orig(X, y, **k)
    st.fit_logit = spy
    try:
        f = oos.expanding_logit_forecasts(p, "y", 12, 2013, "2016-12-31", models={"m": ["x"]})
    finally:
        st.fit_logit = orig
    # fitted in Jan 2013 with a 12-month label -> rows dated <= 2011-12-31 only (24 months x 300 firms)
    assert seen["n"][0] == 24 * 300
    assert set(f.fit_year) == {2013, 2014, 2015, 2016}
    assert np.all(p.loc[f.index, "date"].dt.year == f.fit_year)


def test_placebo_keeps_monthly_distribution():
    rng = np.random.default_rng(3)
    n = 400
    p = pd.DataFrame({"cik": np.arange(n) % 100, "date": np.repeat(pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"]), 100),
                      "E": rng.uniform(1e7, 1e9, n), "F": rng.uniform(1e6, 1e9, n), "sigma_E": rng.uniform(0.2, 1.0, n),
                      "r12": rng.normal(0, 0.3, n), "rf": 0.02})
    q = oos.add_dd_columns(p)
    for d, g in q.groupby("date"):
        assert np.allclose(np.sort(g.F_placebo), np.sort(g.F))
    assert q.dd_solved.notna().all()
