"""Stage 1: everything that needs the minute data. Fits every impact model, scores it out of sample,
and summarises the price paths. Its output (a few MB of CSV) is all that stage 2 (execute.py) needs.

Binance cannot be reached from the cloud machine this study was built on, so stage 1 was run where the
data were: inside the browser tab that downloaded them, under Pyodide (CPython compiled to WebAssembly)
with these same modules. `python fits.py` runs it locally from data/binance_raw_<SYM>.bin.gz.

Per coin:
  walk-forward   design fit = sampled days of year y-1, truth fit = sampled days of year y, for every y
  out of sample  design-fit predictions on year y (ex-ante thresholds and intraday shape), day-level SSE
  stress         design fit = 365 days before each stress window, truth fit = the window itself
  monthly        pooled power-law shape, amplitudes refitted month by month (descriptive)
  paths          second-moment matrix of the minute price path after a start time, in daily-sigma units
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import data as D
import impact as I

L = I.L_DEFAULT
WINSOR_Q = 0.9999
HOURS = [0, 4, 8, 12, 16, 20]
PATH_N = (15, 60)


def make_panel(coin, idx, thr=None, shape=None, dowf=None):
    y = coin.r_bps()[idx] / coin.sigma[idx][:, None]
    x = coin.eps()[idx] / coin.adv[idx][:, None]
    valid = np.isfinite(y) & np.isfinite(x)
    if thr is None:
        thr = (np.quantile(np.abs(y[valid]), WINSOR_Q), np.quantile(np.abs(x[valid]), WINSOR_Q))
    y = np.clip(np.where(valid, y, np.nan), -thr[0], thr[0])
    x = np.clip(np.where(np.isfinite(x), x, 0.0), -thr[1], thr[1])
    if shape is None:
        shape, dowf = D.intraday_shape(coin, idx)
    return I.Panel(y, x, D.intensity(coin, idx, shape, dowf), valid), thr, shape, dowf


def fit_all(panel, models=I.MODELS):
    fits, prev = {}, None
    for m in models:
        start = dict(prev.theta) if (m in ("NLPOW", "NLPOWLT") and prev is not None) else None
        fits[m] = I.fit(panel, m, L, start=start)
        if m in ("POW", "NLPOW"):
            prev = fits[m]
    return fits


def g4(a):
    return ";".join(f"{v:.5g}" for v in np.atleast_1d(a))


def param_rows(sym, period, kind, fits, panel, sigma_bps, shape):
    sst = float(np.nansum(np.where(I.target_mask(panel, L), panel.y, 0.0) ** 2))
    out = []
    for m, f in fits.items():
        out.append({"coin": sym, "period": period, "kind": kind, "model": m,
                    "tau0": f.theta.get("tau0"), "beta": f.theta.get("beta"), "delta": f.theta.get("delta", 1.0),
                    "gamma": f.theta.get("gamma", 0.0), "amps": g4(f.amps) if len(f.amps) else "",
                    "g_np": g4(f.g_np) if f.g_np is not None else "", "r2_in": 1 - f.rss / sst, "n": f.n,
                    "sigma_bps": sigma_bps, "shape5": g4(shape.reshape(288, 5).mean(axis=1)) if m == "PERM" else ""})
    return out


def run_coin(coin):
    sym, dates = coin.sym, coin.dates
    ok = np.isfinite(coin.adv) & np.isfinite(coin.sigma)
    reg = ((coin.flag & 1) > 0) & ok
    params, fitrows, dayrows, stress, monthly, paths = [], [], [], [], [], []

    # ---------------------------------------------------------------- walk-forward years
    for year in range(dates[0].year + 1, 2027):
        tr = np.nonzero(reg & (dates.year == year - 1))[0]
        te = np.nonzero(reg & (dates.year == year))[0]
        if len(tr) < 40 or len(te) < 20:
            continue
        ptr, thr, shape, dowf = make_panel(coin, tr)
        pex, _, _, _ = make_panel(coin, te, thr, shape, dowf)
        ptt, _, shape_t, _ = make_panel(coin, te)
        design, truth = fit_all(ptr), fit_all(ptt)
        params += param_rows(sym, year, "design", design, ptr, float(np.nanmedian(coin.sigma[tr])), shape)
        params += param_rows(sym, year, "truth", truth, ptt, float(np.nanmedian(coin.sigma[te])), shape_t)
        per_day = {"coin": sym, "year": year, "day": coin.days[te]}
        for m, f in design.items():
            sc = I.oos_scores(f, pex)
            fitrows.append({"coin": sym, "year": year, "model": m, "n_days": len(te),
                            **{f"{k}_{b}": sc[b][k] for b in sc for k in ("sse", "sst", "n")}})
            for b in (1, 60):
                per_day[f"sse{b}_{m}"] = sc[b]["sse_by_day"]
                per_day[f"sst{b}"] = sc[b]["sst_by_day"]
        dayrows.append(pd.DataFrame(per_day))
        print(sym, year, flush=True)

    # ---------------------------------------------------------------- stress windows
    for name, (a, b) in D.STRESS.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        st = np.nonzero(((coin.flag & 2) > 0) & ok & (dates >= a) & (dates <= b))[0]
        tr = np.nonzero(reg & (dates >= a - pd.Timedelta(days=365)) & (dates < a))[0]
        if len(st) < 3 or len(tr) < 40:
            continue
        ptr, thr, shape, dowf = make_panel(coin, tr)
        pex, _, _, _ = make_panel(coin, st, thr, shape, dowf)
        pst, _, shape_s, _ = make_panel(coin, st)
        design, truth = fit_all(ptr), fit_all(pst)
        lr = coin.daily["lr"]
        sig_real = float(np.sqrt((lr[(lr.index >= a) & (lr.index <= b)] ** 2).mean()))
        params += param_rows(sym, name, "stress_design", design, ptr, float(np.nanmedian(coin.sigma[tr])), shape)
        params += param_rows(sym, name, "stress_truth", truth, pst, sig_real, shape_s)
        for m, f in design.items():
            sc = I.oos_scores(f, pex)
            stress.append({"coin": sym, "window": name, "model": m, "days": len(st),
                           "r2_1": sc[1]["r2"], "r2_15": sc[15]["r2"], "r2_60": sc[60]["r2"],
                           "sigma_pre_bps": float(np.nanmedian(coin.sigma[tr])),
                           "sigma_exante_bps": float(np.nanmedian(coin.sigma[st])), "sigma_realised_bps": sig_real})
        print(sym, name, flush=True)

    # ---------------------------------------------------------------- monthly amplitudes (descriptive)
    ri = np.nonzero(reg)[0]
    P, _, _, _ = make_panel(coin, ri)
    fp = I.fit(P, "POW")
    params += param_rows(sym, "all", "pooled", {"POW": fp}, P, float(np.nanmedian(coin.sigma[ri])), np.ones(1440))
    mask = I.target_mask(P, L)
    cols = I._design(P, "POW", fp.theta, L)
    months = dates[ri].to_period("M")
    for mth in months.unique():
        j = np.nonzero(months == mth)[0]
        if len(j) < 3:
            continue
        amps, rss, n = I._ols([c[j] for c in cols], P.y[j], mask[j])
        monthly.append({"coin": sym, "month": str(mth), "days": len(j), "lam": amps[0], "A": amps[1],
                        "sigma_bps": float(np.nanmedian(coin.sigma[ri[j]])),
                        "adv_musd": float(np.nanmedian(coin.adv[ri[j]]) / 1e6)})

    # ---------------------------------------------------------------- price paths (timing risk)
    lp = np.log(coin.close[ri].astype(float)) * 1e4 / coin.sigma[ri][:, None]
    for N in PATH_N:
        rows = []
        for h in HOURS:
            s = 60 * h if h else 1
            seg = lp[:, s - 1: s - 1 + N] - lp[:, [s - 1]]
            rows.append(seg[np.isfinite(seg).all(axis=1)])
        Pm = np.concatenate(rows)
        M = Pm.T @ Pm / len(Pm)
        paths.append({"coin": sym, "N": N, "n": len(Pm), "m2": g4(M[np.triu_indices(N)])})

    return {"params": pd.DataFrame(params), "oos_fit": pd.DataFrame(fitrows),
            "oos_days": pd.concat(dayrows, ignore_index=True), "stress_fit": pd.DataFrame(stress),
            "monthly": pd.DataFrame(monthly), "paths": pd.DataFrame(paths)}


def to_text(out):
    """All tables of one coin as one text blob: '##name' header lines followed by CSV."""
    return "".join(f"##{k}\n{v.to_csv(index=False, float_format='%.6g')}" for k, v in out.items())


def from_text(text):
    import io
    parts = text.split("##")[1:]
    out = {}
    for p in parts:
        body = p[p.index("\n") + 1:]
        out[p[:p.index("\n")]] = pd.read_csv(io.StringIO(body)) if body.strip() else pd.DataFrame()
    return out


def save(outs):
    """Merge per-coin outputs into results/fits_*.csv(.gz)."""
    D.RESULTS.mkdir(exist_ok=True)
    for k in outs[0]:
        df = pd.concat([o[k] for o in outs], ignore_index=True)
        name = f"fits_{k}.csv" + (".gz" if k in ("params", "oos_days") else "")
        df.to_csv(D.RESULTS / name, index=False, float_format="%.6g")


if __name__ == "__main__":
    coins = sys.argv[1:] or D.COINS
    save([run_coin(D.load_coin(s)) for s in coins])
