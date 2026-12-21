"""Run the pre-registered evaluation and the exploratory analyses; write everything to results/.

python src/evaluate.py            (about two minutes on a laptop; 1,000 firm-clustered bootstrap draws)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import data as dt  # noqa: E402
import merton as mm  # noqa: E402
import oos  # noqa: E402
import stats as st  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
N_BOOT = 1000
SEED = 27
DATA_END = pd.Timestamp("2026-11-30")       # last month end with prices; events are known to 2026-12-21
FIRST_LOGIT_YEAR = 2016                     # first January with >= 4 resolved event firms (12-month label)
H_EQUIV = 0.01
N_PLACEBO = 20


def is_financial(p):
    return p.sic.between(6000, 6999)


def build():
    p = dt.build_panel()
    ev = pd.read_csv(ROOT / "data" / "events_verified.csv", parse_dates=["event_date"])
    ev = ev[ev.status == "event"]
    p = dt.label_events(p, ev)
    p["date"] = p.date_m
    p = p[p.sigma_E.notna() & p.r12.notna() & (p.E > 0)]
    p = oos.add_features(p)
    p = oos.add_dd_columns(p, placebo_seed=SEED)
    # robustness inputs
    pd_ = p[p.F_debt > 0]
    p["dd_solved_Fdebt"] = np.nan
    V, sV, _ = mm.solve_two_equation(pd_.E.values, pd_.F_debt.values, pd_.rf.values, pd_.sigma_E.values)
    p.loc[pd_.index, "dd_solved_Fdebt"] = np.clip(mm.distance_to_default(V, pd_.F_debt.values, pd_.rf.values, sV),
                                                 *oos.DD_CLIP)
    p["dd_solved_mu"] = np.clip(mm.distance_to_default(p.V_solved.values, p.F.values, p.r12c.values,
                                                       p.sigV_solved.values), *oos.DD_CLIP)
    p["pd_naive"] = mm.pd_from_dd(p.dd_naive)
    p["pd_solved"] = mm.pd_from_dd(p.dd_solved)
    return p.reset_index(drop=True), ev


def resolved(p, h):
    return p[p.date <= DATA_END - pd.DateOffset(months=h)]


def boot_aucs(y, groups, scores: dict, n_boot=N_BOOT, seed=SEED):
    """Point AUCs and firm-clustered bootstrap draws for several scores on the same rows."""
    fa = {k: oos.FastAUC(y, s) for k, s in scores.items()}
    point = {k: f() for k, f in fa.items()}
    draws = {k: [] for k in scores}
    for w in oos.firm_weights(groups, n_boot, seed):
        for k, f in fa.items():
            draws[k].append(f(w))
    return point, {k: np.array(v) for k, v in draws.items()}


def ci(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def main():
    RES.mkdir(exist_ok=True)
    p, ev = build()
    summary = {}
    nf = p[~is_financial(p)]
    summary["panel_rows"] = int(len(p)); summary["firms"] = int(p.cik.nunique())
    summary["rows_nonfin"] = int(len(nf)); summary["firms_nonfin"] = int(nf.cik.nunique())
    summary["solved_converged_share"] = float(p.solved_ok.mean())
    summary["first_month"] = str(p.date.min().date()); summary["last_month"] = str(p.date.max().date())

    # ---------------------------------------------------------------- events used
    used = (p[p.y24 == 1].groupby(["cik", "name"]).agg(event_date=("event_date", "first"),
                                                        first_row=("date", "min"), last_row=("date", "max"),
                                                        rows_y12=("y12", "sum"), sic=("sic", "first"))
            .reset_index().sort_values("event_date"))
    used["financial"] = used.sic.between(6000, 6999)
    last = p.groupby("cik").date.max()
    used["last_dd_solved"] = [p[(p.cik == c) & (p.date == last[c])].dd_solved.iloc[0] for c in used.cik]
    used.to_csv(RES / "events_used.csv", index=False)
    lost = ev[~ev.cik.isin(used.cik)][["cik", "name", "event_date"]].copy()
    lost["reason"] = "no priced firm-month in the 24 months before the event (prices end 2018-03 for this label, " \
                     "or no XBRL balance sheet before the event)"
    lost.to_csv(RES / "events_not_scorable.csv", index=False)

    # ---------------------------------------------------------------- main OOS sample (12-month horizon)
    m = resolved(nf, 12)
    fc = oos.expanding_logit_forecasts(m, "y12", 12, FIRST_LOGIT_YEAR, m.date.max())
    common = m.loc[fc.index].join(fc)
    summary["common_rows"] = int(len(common)); summary["common_firms"] = int(common.cik.nunique())
    summary["common_event_firms"] = int(common.loc[common.y12 == 1, "cik"].nunique())
    summary["common_event_rows"] = int(common.y12.sum())
    summary["common_first"] = str(common.date.min().date()); summary["common_last"] = str(common.date.max().date())

    score_cols = {
        "dd_naive": -common.dd_naive, "dd_solved": -common.dd_solved, "dd_placebo": -common.dd_placebo,
        "sigma_E": common.sigma_E, "lev_book": common.lev_book,
        "logit_market_only": common.market_only, "logit_sigma_only": common.sigma_only,
        "logit_balance_only": common.balance_only, "logit_same_inputs": common.same_inputs,
        "logit_market_plus_dd": common.market_plus_dd, "logit_dd_only": common.dd_logit,
    }
    point, draws = boot_aucs(common.y12.values, common.cik.values, {k: v.values for k, v in score_cols.items()})
    probs = {"dd_naive": common.pd_naive, "dd_solved": common.pd_solved,
             "logit_market_only": common.market_only, "logit_balance_only": common.balance_only,
             "logit_same_inputs": common.same_inputs, "logit_market_plus_dd": common.market_plus_dd,
             "logit_dd_only": common.dd_logit, "logit_sigma_only": common.sigma_only}
    rows = []
    for k in score_cols:
        lo, hi = ci(draws[k])
        r = {"model": k, "auc": point[k], "ci_lo": lo, "ci_hi": hi}
        if k in probs:
            pr = np.clip(probs[k].values, 1e-6, 1 - 1e-6)
            r["brier"] = st.brier(common.y12.values, pr)
            r["log_score"] = st.log_score(common.y12.values, pr)
            r["mean_pd"] = float(pr.mean())
        rows.append(r)
    auc_main = pd.DataFrame(rows)
    auc_main["base_rate"] = common.y12.mean()
    auc_main.to_csv(RES / "auc_main.csv", index=False)

    # ---------------------------------------------------------------- placebo: 20 more shuffles
    # The confirmatory placebo is one pre-registered draw (seed 27); these draws show how much it depends on
    # the luck of the shuffle. Each AUC is on the same rows as the main table and the 2010-2025 table.
    full12 = resolved(nf, 12)
    prow = []
    for seed in range(1, N_PLACEBO + 1):
        _, ddp = oos.placebo_dd(p, seed)
        ddp = pd.Series(np.clip(ddp, *oos.DD_CLIP), index=p.index)
        prow.append({"seed": seed,
                     "auc_common_2016_2025": st.auc(common.y12.values, -ddp.loc[common.index].values),
                     "auc_nonfin_2010_2025": st.auc(full12.y12.values, -ddp.loc[full12.index].values)})
    pdraw = pd.DataFrame(prow)
    pdraw.to_csv(RES / "placebo_draws.csv", index=False)
    summary["placebo_draws_common_mean"] = float(pdraw.auc_common_2016_2025.mean())
    summary["placebo_draws_common_min_max"] = [float(pdraw.auc_common_2016_2025.min()),
                                               float(pdraw.auc_common_2016_2025.max())]
    summary["placebo_draws_full_mean"] = float(pdraw.auc_nonfin_2010_2025.mean())
    summary["placebo_draws_full_min_max"] = [float(pdraw.auc_nonfin_2010_2025.min()),
                                             float(pdraw.auc_nonfin_2010_2025.max())]

    # ---------------------------------------------------------------- confirmatory hypotheses (Holm)
    d = draws
    H = []
    dl = d["dd_naive"] - d["dd_solved"]; est = point["dd_naive"] - point["dd_solved"]
    p1 = max(np.mean(dl >= H_EQUIV), np.mean(dl <= -H_EQUIV))
    H.append(("H1", "naive and solved DD rank equally (|dAUC| < 0.01, TOST)", est, *ci(dl), p1))
    a = d["dd_solved"] - d["logit_sigma_only"]; b = d["dd_solved"] - d["logit_balance_only"]
    est = min(point["dd_solved"] - point["logit_sigma_only"], point["dd_solved"] - point["logit_balance_only"])
    p2 = max(np.mean(a <= 0), np.mean(b <= 0))
    H.append(("H2", "DD beats each leg alone (sigma-only and balance-sheet-only logits); min of the two gaps",
              est, *ci(np.minimum(a, b)), p2))
    c = d["logit_market_plus_dd"] - d["logit_market_only"]
    H.append(("H3", "balance sheet adds information: AUC(market + DD) - AUC(market only) > 0",
              point["logit_market_plus_dd"] - point["logit_market_only"], *ci(c), np.mean(c <= 0)))
    e = d["logit_same_inputs"] - d["dd_solved"]
    H.append(("H4", "formula adds nothing over its inputs: AUC(same-inputs logit) >= AUC(DD) - 0.01",
              point["logit_same_inputs"] - point["dd_solved"], *ci(e), np.mean(e <= -H_EQUIV)))
    ratio = (d["dd_placebo"] - 0.5) / (d["dd_solved"] - 0.5)
    est = (point["dd_placebo"] - 0.5) / (point["dd_solved"] - 0.5)
    H.append(("H5", "placebo DD keeps at most 2/3 of DD's skill above 0.5 (ratio <= 2/3)", est, *ci(ratio),
              np.mean(ratio > 2 / 3)))
    hyp = pd.DataFrame(H, columns=["id", "claim", "estimate", "ci_lo", "ci_hi", "p_raw"])
    hyp["p_holm"] = st.holm(hyp.p_raw.values)
    hyp["supported_at_5pct"] = hyp.p_holm < 0.05
    hyp.to_csv(RES / "hypotheses.csv", index=False)

    # ---------------------------------------------------------------- full period, raw scores (no fitting)
    full_rows = []
    for name, sub in [("nonfin_2010_2025", m), ("nonfin_2010_2018m3_full_coverage", m[m.date <= "2018-03-31"]),
                      ("nonfin_2018m4_2025", m[m.date > "2018-03-31"]), ("all_incl_financials", resolved(p, 12))]:
        sc = {"dd_naive": -sub.dd_naive, "dd_solved": -sub.dd_solved, "dd_placebo": -sub.dd_placebo,
              "sigma_E": sub.sigma_E, "lev_book": sub.lev_book, "dd_solved_Fdebt": -sub.dd_solved_Fdebt.fillna(20),
              "dd_solved_drift_r12": -sub.dd_solved_mu}
        pt, dr = boot_aucs(sub.y12.values, sub.cik.values, {k: v.values for k, v in sc.items()}, n_boot=N_BOOT)
        for k in sc:
            lo, hi = ci(dr[k])
            full_rows.append({"sample": name, "model": k, "auc": pt[k], "ci_lo": lo, "ci_hi": hi,
                              "rows": len(sub), "event_firms": int(sub.loc[sub.y12 == 1, "cik"].nunique())})
        dd = dr["dd_solved"] - dr["sigma_E"]
        full_rows.append({"sample": name, "model": "gap_dd_solved_minus_sigma_E", "auc": pt["dd_solved"] - pt["sigma_E"],
                          "ci_lo": ci(dd)[0], "ci_hi": ci(dd)[1], "rows": len(sub),
                          "event_firms": int(sub.loc[sub.y12 == 1, "cik"].nunique())})
    pd.DataFrame(full_rows).to_csv(RES / "auc_full_period.csv", index=False)

    # ---------------------------------------------------------------- horizon profile (raw scores)
    hrows = []
    for h in (3, 6, 12, 24):
        sub = resolved(nf, h)
        sc = {"dd_solved": -sub.dd_solved, "sigma_E": sub.sigma_E, "lev_book": sub.lev_book, "dd_placebo": -sub.dd_placebo}
        pt, dr = boot_aucs(sub[f"y{h}"].values, sub.cik.values, {k: v.values for k, v in sc.items()})
        for k in sc:
            lo, hi = ci(dr[k])
            hrows.append({"horizon_m": h, "model": k, "auc": pt[k], "ci_lo": lo, "ci_hi": hi,
                          "event_firms": int(sub.loc[sub[f"y{h}"] == 1, "cik"].nunique())})
        g = dr["dd_solved"] - dr["dd_placebo"]
        hrows.append({"horizon_m": h, "model": "balance_sheet_value_dd_minus_placebo",
                      "auc": pt["dd_solved"] - pt["dd_placebo"], "ci_lo": ci(g)[0], "ci_hi": ci(g)[1],
                      "event_firms": int(sub.loc[sub[f"y{h}"] == 1, "cik"].nunique())})
    pd.DataFrame(hrows).to_csv(RES / "horizon_profile.csv", index=False)

    # ---------------------------------------------------------------- stress windows
    srows = []
    for name, lo_, hi_ in [("covid_2019m7_2020m12", "2019-07-01", "2020-12-31"),
                           ("rates_banks_2022m1_2023m12", "2022-01-01", "2023-12-31")]:
        for fin_label, base in [("nonfin", resolved(nf, 12)), ("all", resolved(p, 12))]:
            sub = base[(base.date >= lo_) & (base.date <= hi_)]
            k = int(sub.loc[sub.y12 == 1, "cik"].nunique())
            row = {"window": name, "sample": fin_label, "rows": len(sub), "event_firms": k,
                   "event_names": "; ".join(sorted(sub.loc[sub.y12 == 1, "name"].unique()))}
            if k >= 2:
                sc = {"dd_solved": -sub.dd_solved, "sigma_E": sub.sigma_E, "lev_book": sub.lev_book}
                pt, dr = boot_aucs(sub.y12.values, sub.cik.values, {kk: v.values for kk, v in sc.items()})
                for kk in sc:
                    row[f"auc_{kk}"] = pt[kk]; row[f"auc_{kk}_lo"], row[f"auc_{kk}_hi"] = ci(dr[kk])
            elif k == 1:
                # a single event: report where the defaulter's forecasts ranked among all firms that month
                pos = sub[sub.y12 == 1]
                pct = [sub[sub.date == r.date].dd_solved.rank(pct=True).loc[i] for i, r in pos.iterrows()]
                # percentile of DD within the month: 0.03 = only 3% of firms had a lower (riskier) DD
                row["single_event_median_dd_percentile"] = float(np.median(pct))
                fin = sub[is_financial(sub)]
                if pos.index.isin(fin.index).all():
                    pf = [fin[fin.date == r.date].dd_solved.rank(pct=True).loc[i] for i, r in pos.iterrows()]
                    sf = [fin[fin.date == r.date].sigma_E.rank(pct=True, ascending=False).loc[i]
                          for i, r in pos.iterrows()]
                    row["single_event_median_dd_percentile_among_financials"] = float(np.median(pf))
                    row["single_event_median_sigmaE_percentile_among_financials"] = float(np.median(sf))
            srows.append(row)
    pd.DataFrame(srows).to_csv(RES / "stress_windows.csv", index=False)

    # ---------------------------------------------------------------- calibration of N(-DD)
    sub = resolved(nf, 12)
    bins = [-np.inf, 0, 1, 2, 3, 4, 6, 8, np.inf]
    cal = []
    for col in ["dd_naive", "dd_solved"]:
        b = pd.cut(sub[col], bins)
        g = sub.groupby(b, observed=True).agg(rows=("y12", "size"), events=("y12", "sum"),
                                              realised=("y12", "mean"),
                                              model_pd=("pd_naive" if col == "dd_naive" else "pd_solved", "mean"),
                                              event_firms=("cik", lambda s: s[sub.loc[s.index, "y12"] == 1].nunique()))
        g = g.reset_index().rename(columns={col: "dd_bucket"}); g["dd"] = col
        cal.append(g)
    cal = pd.concat(cal); cal["dd_bucket"] = cal.dd_bucket.astype(str)
    cal.to_csv(RES / "calibration.csv", index=False)
    summary["mean_pd_solved"] = float(sub.pd_solved.mean()); summary["realised_rate_y12"] = float(sub.y12.mean())
    summary["expected_defaults_solved"] = float(sub.pd_solved.sum() / 12)
    summary["expected_defaults_naive"] = float(sub.pd_naive.sum() / 12)
    summary["realised_event_firms_y12"] = int(sub.loc[sub.y12 == 1, "cik"].nunique())

    # ---------------------------------------------------------------- event time: percentile rank of risk
    pr = nf.copy()
    for col, sgn in [("dd_solved", -1), ("sigma_E", 1), ("lev_book", 1), ("dd_placebo", -1)]:
        pr[f"pct_{col}"] = (sgn * pr[col]).groupby(pr.date).rank(pct=True)
    evn = pr[pr.event_date.notna()].copy()
    evn["k"] = ((evn.event_date.dt.year - evn.date.dt.year) * 12 + evn.event_date.dt.month - evn.date.dt.month)
    evn = evn[(evn.k >= 1) & (evn.k <= 36)]
    et = evn.groupby("k")[[c for c in evn.columns if c.startswith("pct_")]].agg(["median", "count"])
    et.columns = ["_".join(c) for c in et.columns]
    et.reset_index().to_csv(RES / "event_time.csv", index=False)
    evn[["cik", "name", "date", "k", "pct_dd_solved", "pct_sigma_E", "pct_lev_book", "pct_dd_placebo"]] \
        .to_csv(RES / "event_time_firms.csv", index=False)

    # ---------------------------------------------------------------- logit coefficients (last refit) & data
    last_fit = m[m.date <= pd.Timestamp(f"{int(fc.fit_year.max()) - 1}-12-31") - pd.DateOffset(months=12)]
    coefs = []
    for name, cols in oos.FEATURES.items():
        mu, sd = last_fit[cols].mean(), last_fit[cols].std()
        bvec = st.fit_logit(((last_fit[cols] - mu) / sd).values, last_fit.y12.values, ridge=oos.RIDGE)
        for cname, val in zip(["const"] + cols, bvec):
            coefs.append({"model": name, "term": cname, "coef_std": val})
    pd.DataFrame(coefs).to_csv(RES / "logit_coefficients_last_refit.csv", index=False)
    fc[["fit_year", "n_train_events"]].drop_duplicates().to_csv(RES / "logit_refits.csv", index=False)
    yearly = nf.groupby(nf.date.dt.year).agg(rows=("cik", "size"), firms=("cik", "nunique"))
    yearly["event_firms_y12"] = nf[nf.y12 == 1].groupby(nf[nf.y12 == 1].date.dt.year).cik.nunique()
    yearly.fillna(0).astype(int).to_csv(RES / "panel_by_year.csv")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    p.to_pickle(RES / "_panel_cache.pkl")
    print(json.dumps(summary, indent=2))
    print(auc_main.round(3).to_string())
    print(hyp.round(4).to_string())


if __name__ == "__main__":
    main()
