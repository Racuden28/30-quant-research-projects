"""Out-of-sample machinery: feature construction, expanding-window refits with label-resolution lag,
and a fast weighted AUC for the firm-clustered bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

import merton as mm
import stats as st

DD_CLIP = (-10.0, 20.0)
# ridge on standardised slopes = a N(0, 1) prior; with 4-13 training bankruptcies plain MLE can separate
RIDGE = 1.0


def add_dd_columns(p: pd.DataFrame, placebo_seed: int | None = 0) -> pd.DataFrame:
    """Naive DD, solved DD and placebo DD (F shuffled across firms within each month)."""
    p = p.copy()
    p["dd_naive"], _, p["sigV_naive"] = mm.naive_dd(p.E, p.F, p.sigma_E, p.r12)
    V, sV, conv = mm.solve_two_equation(p.E.values, p.F.values, p.rf.values, p.sigma_E.values)
    p["V_solved"], p["sigV_solved"], p["solved_ok"] = V, sV, conv
    # physical drift for the solved DD: the firm's own past-year asset return is noisy, so use rf plus
    # the naive model's choice (past stock return) only in a robustness variant; main = rf (risk-neutral DD)
    p["dd_solved"] = mm.distance_to_default(V, p.F.values, p.rf.values, sV)
    if placebo_seed is not None:
        p["F_placebo"], p["dd_placebo"] = placebo_dd(p, placebo_seed)
    for c in [c for c in p.columns if c.startswith("dd_")]:
        p[c] = p[c].clip(*DD_CLIP)
    return p


def placebo_dd(p: pd.DataFrame, seed: int):
    """DD after shuffling F across firms within each month. The shuffle keeps each month's distribution of F
    but breaks its link to the firm's own E and sigma_E. Rows are put in (date, cik) order before shuffling so
    that a seed always gives the same draw, whatever the input row order."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((p.cik.values, p.date.values))
    F = p.F.values[order]
    dates = p.date.values[order]
    Fp_sorted = F.copy()
    starts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(F)]
    for a, b in zip(starts[:-1], starts[1:]):
        Fp_sorted[a:b] = rng.permutation(F[a:b])
    Fp = np.empty_like(F)
    Fp[order] = Fp_sorted
    Vp, sVp, _ = mm.solve_two_equation(p.E.values, Fp, p.rf.values, p.sigma_E.values)
    return Fp, mm.distance_to_default(Vp, Fp, p.rf.values, sVp)


FEATURES = {
    # model name: (list of columns used by a logit) ; raw-score models are handled separately
    "market_only": ["log_sigma_E", "r12c", "log_E"],
    "sigma_only": ["log_sigma_E"],
    "balance_only": ["lev_book", "log_TA"],
    "same_inputs": ["log_E", "log_F", "log_sigma_E", "r12c"],
    "market_plus_dd": ["log_sigma_E", "r12c", "log_E", "dd_solved"],
    "market_plus_naive_dd": ["log_sigma_E", "r12c", "log_E", "dd_naive"],
    "dd_logit": ["dd_solved"],
}

RAW_SCORES = {  # higher score = riskier
    "dd_naive": lambda p: -p.dd_naive,
    "dd_solved": lambda p: -p.dd_solved,
    "dd_placebo": lambda p: -p.dd_placebo,
    "sigma_E": lambda p: p.sigma_E,
    "lev_book": lambda p: p.lev_book,
}


def add_features(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["log_sigma_E"] = np.log(p.sigma_E.clip(0.03, 5.0))
    p["r12c"] = p.r12.clip(-1.0, 3.0)
    p["log_E"] = np.log(p.E.clip(lower=1.0))         # amounts in $ millions
    p["log_F"] = np.log(p.F.clip(lower=1.0))
    p["log_TA"] = np.log(p.TA.clip(lower=1.0))
    p["lev_book"] = (p.F / p.TA).clip(0, 3)
    return p


def expanding_logit_forecasts(p: pd.DataFrame, label: str, horizon_m: int, first_oos_year: int,
                              last_date, models=FEATURES, min_event_firms: int = 4) -> pd.DataFrame:
    """Refit every January on forecasts whose labels were fully observed by then.

    A forecast made at month end d with an h-month label is resolved at d + h months, so a model fitted on
    1 January of year Y may only use rows with d + h <= 31 December of Y-1. This lag is the easy-to-miss
    look-ahead in default-prediction backtests.
    """
    out = []
    years = range(first_oos_year, pd.Timestamp(last_date).year + 1)
    for Y in years:
        fit_cut = pd.Timestamp(f"{Y - 1}-12-31") - pd.DateOffset(months=horizon_m)
        tr = p[p.date <= fit_cut]
        te = p[(p.date >= pd.Timestamp(f"{Y}-01-01")) & (p.date <= pd.Timestamp(f"{Y}-12-31"))
               & (p.date <= pd.Timestamp(last_date))]
        if len(te) == 0 or tr.loc[tr[label] == 1, "cik"].nunique() < min_event_firms:
            continue
        res = pd.DataFrame(index=te.index)
        for name, cols in models.items():
            mu = tr[cols].mean(); sd = tr[cols].std().replace(0, 1)
            b = st.fit_logit(((tr[cols] - mu) / sd).values, tr[label].values, ridge=RIDGE)
            res[name] = st.predict_logit(b, ((te[cols] - mu) / sd).values)
        res["fit_year"] = Y
        res["n_train_events"] = int(tr.loc[tr[label] == 1, "cik"].nunique())
        out.append(res)
    return pd.concat(out) if out else pd.DataFrame()


class FastAUC:
    """AUC with row weights, computed in O(n) after one sort. Used for the clustered bootstrap, where a
    resample is just an integer weight per firm."""

    def __init__(self, y, s):
        self.y = np.asarray(y, bool)
        s = np.asarray(s, float)
        self.order = np.argsort(s, kind="mergesort")
        ss = s[self.order]
        # group ties: id of each sorted position's tie block
        self.block = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]
        self.nblock = self.block[-1] + 1
        self.ys = self.y[self.order]

    def __call__(self, w=None):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, float)
        ws = w[self.order]
        pos = np.bincount(self.block, weights=ws * self.ys, minlength=self.nblock)
        neg = np.bincount(self.block, weights=ws * (~self.ys), minlength=self.nblock)
        neg_below = np.cumsum(neg) - neg
        n1, n0 = pos.sum(), neg.sum()
        if n1 == 0 or n0 == 0:
            return np.nan
        return float((pos * (neg_below + 0.5 * neg)).sum() / (n1 * n0))


def firm_weights(groups, n_boot, seed=0):
    """Yield per-row weights for a firm-clustered bootstrap (multiplicity of each firm in the resample)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield cnt[inv].astype(float)
