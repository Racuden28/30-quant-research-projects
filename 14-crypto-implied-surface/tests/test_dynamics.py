import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dynamics import pooled_R, rolling_beta  # noqa: E402


def synthetic(R_true, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    skew = np.clip(0.2 * np.sin(np.arange(n) / 90) + 0.05 * rng.standard_normal(n), -0.6, 0.6)
    x = 0.03 * rng.standard_normal(n)
    dsig = np.r_[np.nan, R_true * skew[:-1] * x[1:] + 0.01 * rng.standard_normal(n - 1)]
    df = pd.DataFrame(dict(x=x, dsig=dsig, skew=skew), index=pd.date_range("2020-01-01", periods=n))
    df["skew_lag"] = df["skew"].shift(1)
    return df


def test_pooled_R_recovers_stickiness_ratio():
    for R_true in (0.0, 1.0, 1.7):
        r = pooled_R(synthetic(R_true))
        assert abs(r["R_only"] - R_true) < 4 * r["R_only_se"] + 0.05
        assert abs(r["c"]) < 4 * r["c_se"]          # no beta left over beyond the skew


def test_rolling_beta_matches_ols_slope():
    df = synthetic(1.0, n=200, seed=3)
    b = rolling_beta(df, 50, 80)
    w = df.iloc[50:80].dropna()
    assert abs(b - np.polyfit(w.x, w.dsig, 1)[0]) < 1e-10
