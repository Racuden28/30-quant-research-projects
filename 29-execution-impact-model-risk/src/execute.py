"""Stage 2: execution experiments. Needs only the fitted kernels from stage 1 (results/fits_*.csv),
not the minute data.

Walk-forward (each coin x test year y):
  schedules designed with the year-(y-1) fits  ->  costed under every year-y ('truth') fit,
  next to that truth's oracle schedule (the best the truth itself allows).
Orders: buy pi x expected volume over N minutes, pi in {1, 5, 10, 25}%, N in {15, 60, 240} minutes,
starting at 00, 04, ..., 20 UTC (240-minute orders: 00, 08, 16).
Strategies: TWAP, VWAP, BLOCK (all at once), OPT_<model> (optimal under that design fit), ROBUST
(minimax relative regret across the AC and the five design fits).
Timing risk: standard deviation of the schedule's average fill against the arrival price, from the
pooled second-moment matrix of real minute price paths (stage 1), in bps of the test year's sigma.
Stress windows: TWAP cost under the window's own fit vs the pre-window fit, and the regrets.
Monthly: TWAP cost of the headline order under the month's refitted amplitudes (descriptive).
Outputs: results/exec_costs.csv.gz, exec_timing.csv, exec_stress.csv, exec_monthly.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import data as D
import execution as E
import impact as I

HORIZONS = {15: [0, 4, 8, 12, 16, 20], 60: [0, 4, 8, 12, 16, 20], 240: [0, 8, 16]}
PARTICIPATION = [0.01, 0.05, 0.10, 0.25]
DESIGN_MODELS = ["EXP", "POW", "NLPOW", "NLPOWLT", "NP"]
TRUTHS = ["AC", "EXP", "POW", "NLPOW", "NLPOWLT", "NP"]
HEAD_N, HEAD_PI = 60, 0.10


def _floats(s):
    return np.array([float(v) for v in str(s).split(";")]) if isinstance(s, str) and s else np.array([])


def to_fit(row) -> I.Fit:
    theta = {k: float(row[k]) for k in ("tau0", "beta", "delta", "gamma") if pd.notna(row[k])}
    if row["model"] == "NP":
        return I.Fit("NP", {"delta": 1.0, "gamma": 0.0}, np.array([]), I.L_DEFAULT, g_np=_floats(row["g_np"]))
    return I.Fit(row["model"], theta, _floats(row["amps"]), I.L_DEFAULT)


def shape_1440(s5):
    v = _floats(s5)
    return np.interp(np.arange(1440), np.arange(288) * 5 + 2, v, period=1440)


def load_fits():
    p = pd.read_csv(D.RESULTS / "fits_params.csv.gz")
    p["period"] = p["period"].astype(str)
    fits, shapes, sig = {}, {}, {}
    for _, r in p.iterrows():
        key = (r.coin, r.period, r.kind)
        fits[key + (r.model,)] = to_fit(r)
        if r.model == "PERM" or r.kind == "pooled":
            shapes[key] = shape_1440(r.shape5) if isinstance(r.shape5, str) and r.shape5 else np.ones(1440)
            sig[key] = float(r.sigma_bps)
    return fits, shapes, sig


def load_paths():
    out = {}
    for _, r in pd.read_csv(D.RESULTS / "fits_paths.csv").iterrows():
        N = int(r.N)
        M = np.zeros((N, N))
        M[np.triu_indices(N)] = _floats(r.m2)
        out[(r.coin, N)] = M + np.triu(M, 1).T
    return out


def tcost(v, f, w, X, N):
    return E.cost(v, f.K(N), f.delta, f.gamma, w) / X


def run_year(args):
    coin, year, F, S, sig, paths = args
    p = str(year)
    design = {m: F[(coin, p, "design", m)] for m in ["AC"] + DESIGN_MODELS}
    truth = {m: F[(coin, p, "truth", m)] for m in TRUTHS}
    shape, shape_t = S[(coin, p, "design")], S[(coin, p, "truth")]
    sig_te = sig[(coin, p, "truth")]
    erow, trow = [], []
    for N, hours in HORIZONS.items():
        cache = {}
        for pi in PARTICIPATION:
            for h in hours:
                sl = slice(60 * h, 60 * h + N)
                w_d, w_t = shape[sl], shape_t[sl]
                X = pi * w_d.sum() / 1440.0
                S_ = {"TWAP": E.twap(X, N), "VWAP": E.vwap(X, w_d), "BLOCK": E.block(X, N)}
                for m in DESIGN_MODELS:
                    f = design[m]
                    key = (m, pi if f.delta != 1 else None, h if f.gamma != 0 else None)
                    if key not in cache:
                        cache[key] = E.optimal(X, N, f.K(N), f.delta, f.gamma, w_d) / X
                    S_["OPT_" + m] = cache[key] * X
                mods = [(design[m].K(N), design[m].delta, design[m].gamma, w_d) for m in ["AC"] + DESIGN_MODELS]
                refs = [E.cost(S_["TWAP"] if m == "AC" else S_["OPT_" + m], *mods[k][:3], w_d)
                        for k, m in enumerate(["AC"] + DESIGN_MODELS)]
                S_["ROBUST"] = E.robust(X, N, mods, ref_costs=refs)
                for tm in TRUTHS:
                    f = truth[tm]
                    okey = ("oracle", tm, pi if f.delta != 1 else None, h if f.gamma != 0 else None)
                    if okey not in cache:
                        cache[okey] = (E.twap(X, N) if tm == "AC" else E.optimal(X, N, f.K(N), f.delta, f.gamma, w_t)) / X
                    cs = {s: tcost(v, f, w_t, X, N) for s, v in S_.items()}
                    # oracle = best schedule found for this truth (its own optimum, or any candidate if cheaper:
                    # with concave impact the cost is not convex and the optimiser can stop at a local minimum)
                    c_or = min(tcost(cache[okey] * X, f, w_t, X, N), min(cs.values()))
                    for s in S_:
                        erow.append({"coin": coin, "year": year, "N": N, "pi": pi, "hour": h, "strategy": s, "truth": tm,
                                     "cost_sigma": cs[s], "oracle_sigma": c_or, "sigma_bps": sig_te})
                if (coin, N) in paths:
                    M = paths[(coin, N)]
                    for s, v in S_.items():
                        u = v / X
                        trow.append({"coin": coin, "year": year, "N": N, "pi": pi, "hour": h, "strategy": s,
                                     "timing_sd_bps": float(np.sqrt(u @ M @ u)) * sig_te,
                                     "avg_wait_min": float((np.arange(N) * u).sum())})
    print(coin, year, flush=True)
    return erow, trow


def run_stress(coin, window, F, S, sig):
    rows = []
    sd, st = S[(coin, window, "stress_design")], S[(coin, window, "stress_truth")]
    sig_pre, sig_real = sig[(coin, window, "stress_design")], sig[(coin, window, "stress_truth")]
    N = HEAD_N
    for m in ["AC", "POW", "NLPOW", "NLPOWLT", "NP"]:
        fd, ft = F[(coin, window, "stress_design", m)], F[(coin, window, "stress_truth", m)]
        acc = {k: [] for k in ("twap_design", "twap_truth", "opt_design_truth", "oracle_truth")}
        for h in HORIZONS[N]:
            sl = slice(60 * h, 60 * h + N)
            X = HEAD_PI * sd[sl].sum() / 1440
            vt = E.twap(X, N)
            vd = vt if m == "AC" else E.optimal(X, N, fd.K(N), fd.delta, fd.gamma, sd[sl])
            vo = vt if m == "AC" else E.optimal(X, N, ft.K(N), ft.delta, ft.gamma, st[sl])
            acc["twap_design"].append(tcost(vt, fd, sd[sl], X, N))
            acc["twap_truth"].append(tcost(vt, ft, st[sl], X, N))
            acc["opt_design_truth"].append(tcost(vd, ft, st[sl], X, N))
            acc["oracle_truth"].append(tcost(vo, ft, st[sl], X, N))
        c = {k: float(np.mean(v)) for k, v in acc.items()}
        rows.append({"coin": coin, "window": window, "model": m, **c, "sigma_pre_bps": sig_pre, "sigma_real_bps": sig_real,
                     "multiplier_sigma": c["twap_truth"] / c["twap_design"],
                     "twap_bps_design": c["twap_design"] * sig_pre, "twap_bps_truth": c["twap_truth"] * sig_real,
                     "regret_twap": c["twap_truth"] / c["oracle_truth"] - 1,
                     "regret_opt_design": c["opt_design_truth"] / c["oracle_truth"] - 1})
    return rows


def run_monthly(F):
    mon = pd.read_csv(D.RESULTS / "fits_monthly.csv")
    X = HEAD_PI * HEAD_N / 1440
    out = []
    for coin, g in mon.groupby("coin"):
        fp = F[(coin, "all", "pooled", "POW")]
        for _, r in g.iterrows():
            f = I.Fit("POW", fp.theta, np.array([r.lam, r.A]), I.L_DEFAULT)
            out.append({**r.to_dict(), "cost_sigma": E.cost(E.twap(X, HEAD_N), f.K(HEAD_N)) / X})
    df = pd.DataFrame(out)
    df["cost_bps"] = df.cost_sigma * df.sigma_bps
    return df


def main(workers=4):
    F, S, sig, = load_fits()
    paths = load_paths()
    years = sorted({(k[0], int(k[1])) for k in F if k[2] == "design"})
    jobs = [(c, y, {k: v for k, v in F.items() if k[0] == c and k[1] == str(y)},
             {k: v for k, v in S.items() if k[0] == c and k[1] == str(y)}, sig, paths) for c, y in years]
    E_, T_ = [], []
    with ProcessPoolExecutor(workers) as ex:
        for e, t in ex.map(run_year, jobs):
            E_ += e
            T_ += t
    pd.DataFrame(E_).to_csv(D.RESULTS / "exec_costs.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(T_).to_csv(D.RESULTS / "exec_timing.csv.gz", index=False, float_format="%.6g")
    windows = sorted({(k[0], k[1]) for k in F if k[2] == "stress_design"})
    pd.DataFrame([r for c, w in windows for r in run_stress(c, w, F, S, sig)]).to_csv(
        D.RESULTS / "exec_stress.csv", index=False, float_format="%.6g")
    run_monthly(F).to_csv(D.RESULTS / "exec_monthly.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
