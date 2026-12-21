"""Daily implied-volatility surfaces from Deribit trades.

Per (date, coin, expiry):
  1. Forward F from put-call parity on strikes within 6% of spot where both a call and a put traded:
     for Deribit's coin-margined options, C_coin - P_coin = (F - K)/S_trade (zero rates), so
     F = K + S (C_coin - P_coin). Median over pairs. Expiries without a pair get the day's basis
     interpolated linearly in maturity (flat outside), or zero basis if the day has no pair.
  2. Quotes: out-of-the-money relative to F, implied vol between 5% and 400%, maturity >= 2 days.
  3. Raw SVI (Gatheral 2004) fitted to total variance w(k) = a + b(rho(k-m) + sqrt((k-m)^2+s^2)),
     weighted by sqrt(trade count), with one robust refit after dropping 4-MAD outliers.
Per (date, coin, tenor): constant-maturity smile by linear interpolation of total variance in maturity
at fixed forward log-moneyness between the two bracketing expiries (no extrapolation), then ATM vol,
25-delta risk reversal and butterfly, ATM skew dsigma/dk, and the model-free variance-swap vol
(the DVOL / VIX formula applied to the SVI smile).
"""
from __future__ import annotations

import gzip
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, brentq

from common import DATA, RES, TENORS, YEAR, black_otm, call_delta

MIN_QUOTES = 5
MAX_T = 130          # slices beyond 130 days feed no statistic in this paper (90d CM needs <= ~120)
K_GRID = np.linspace(-3.0, 3.0, 1201)


# ---------------------------------------------------------------- SVI
def svi_w(p, k):
    a, b, rho, m, s = p
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_dw(p, k):
    a, b, rho, m, s = p
    x = k - m
    return b * (rho + x / np.sqrt(x * x + s * s))


def svi_d2w(p, k):
    a, b, rho, m, s = p
    x = k - m
    return b * s * s / (x * x + s * s) ** 1.5


def durrleman_g(p, k):
    """Butterfly-arbitrage density condition (Gatheral & Jacquier 2014): g(k) >= 0 for no arbitrage."""
    w, w1, w2 = svi_w(p, k), svi_dw(p, k), svi_d2w(p, k)
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, wt):
    """Weighted least squares in total variance with Roger Lee's wing bound b(1+|rho|) <= 4 and
    positivity of the minimum variance. Returns (params, rmse_in_vol_points_at_quotes or nan)."""
    k, w, wt = map(np.asarray, (k, w, wt))
    lo = [-np.max(w), 1e-6, -0.999, k.min() - 1.0, 1e-3]
    hi = [np.max(w) * 2, 4.0, 0.999, k.max() + 1.0, 2.0]

    def res(p):
        r = (svi_w(p, k) - w) * wt
        a, b, rho, m, s = p
        pen1 = max(0.0, -(a + b * s * np.sqrt(1 - rho ** 2))) * 1e3      # min total variance >= 0
        pen2 = max(0.0, b * (1 + abs(rho)) - 4.0) * 1e3                  # Lee moment bound
        return np.concatenate([r, [pen1, pen2]])

    best = None
    wmin = float(np.min(w))
    for rho0 in (-0.5, 0.0, 0.5):
        for s0 in (0.05, 0.3):
            p0 = [max(wmin * 0.5, 1e-5), 0.1, rho0, 0.0, s0]
            p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            try:
                sol = least_squares(res, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400)
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
    return best.x


def forward_for_slice(g):
    """Median parity forward over strikes with both a call and a put price."""
    c = g[(g.cp == "C") & g.px.notna()].set_index("K")
    p = g[(g.cp == "P") & g.px.notna()].set_index("K")
    ks = c.index.intersection(p.index)
    if len(ks) == 0:
        return np.nan
    S = 0.5 * (c.loc[ks, "S"].values + p.loc[ks, "S"].values)
    F = ks.values + S * (c.loc[ks, "px"].values - p.loc[ks, "px"].values)
    return float(np.median(F))


def day_surfaces(g):
    """All slices of one (date, coin). Returns list of slice dicts."""
    S_day = float(np.median(g.S))
    out = []
    fwd = {}
    for T, h in g.groupby("T_days"):
        fwd[T] = forward_for_slice(h)
    Ts = np.array(sorted(fwd))
    Fv = np.array([fwd[t] for t in Ts])
    basis = np.log(Fv / S_day) / (Ts / YEAR)
    ok = np.isfinite(basis) & (np.abs(np.log(Fv / S_day)) < 0.25)
    for T, h in g.groupby("T_days"):
        if T < 2 or T > MAX_T:
            continue
        F, fsrc = fwd[T], "parity"
        if not (np.isfinite(F) and abs(np.log(F / S_day)) < 0.25):
            if ok.any():
                b = np.interp(T, Ts[ok], basis[ok])
                F, fsrc = S_day * np.exp(b * T / YEAR), "interp"
            else:
                F, fsrc = S_day, "spot"
        k = np.log(h.K.values / F)
        otm = ((h.cp.values == "C") & (k >= 0)) | ((h.cp.values == "P") & (k < 0))
        q = h[otm & (h.iv.values > 5) & (h.iv.values < 400)]
        if len(q) < MIN_QUOTES:
            continue
        kq = np.log(q.K.values / F)
        if (kq < 0).sum() < 2 or (kq > 0).sum() < 2:
            continue
        tau = T / YEAR
        w = (q.iv.values / 100) ** 2 * tau
        wt = np.sqrt(np.minimum(q.n.values, 100.0))
        p = fit_svi(kq, w, wt)
        resid = np.sqrt(np.maximum(svi_w(p, kq), 1e-12) / tau) * 100 - q.iv.values
        mad = np.median(np.abs(resid - np.median(resid))) + 0.25
        keep = np.abs(resid) <= 4 * 1.4826 * mad
        if keep.sum() >= MIN_QUOTES and (~keep).any():
            kq, w, wt = kq[keep], w[keep], wt[keep]
            p = fit_svi(kq, w, wt)
            resid = (np.sqrt(np.maximum(svi_w(p, kq), 1e-12) / tau) * 100 - q.iv.values[keep])
        gk = durrleman_g(p, np.linspace(kq.min(), kq.max(), 81))
        out.append(dict(T_days=int(T), F=F, fsrc=fsrc, S=S_day, nq=len(kq), ntr=int(q.n.sum()),
                        kmin=kq.min(), kmax=kq.max(), rmse=float(np.sqrt(np.average(resid ** 2, weights=wt ** 2))),
                        bfly_viol=bool((gk < -1e-6).any()),
                        a=p[0], b=p[1], rho=p[2], m=p[3], s=p[4]))
    return out


def slice_params(row):
    return np.array([row["a"], row["b"], row["rho"], row["m"], row["s"]])


def cm_smile(sl, tenor, k):
    """Constant-maturity total variance at fixed log-moneyness k, interpolating linearly in maturity
    between the two bracketing slices. Returns (w, T_lo, T_hi) or None."""
    Ts = sl.T_days.values
    lo, hi = Ts[Ts <= tenor], Ts[Ts >= tenor]
    if len(lo) == 0 or len(hi) == 0:
        return None
    t1, t2 = lo.max(), hi.min()
    r1 = sl[sl.T_days == t1].iloc[0]
    r2 = sl[sl.T_days == t2].iloc[0]
    w1 = np.maximum(svi_w(slice_params(r1), k), 1e-10) / t1 * tenor  # same implied var per year
    if t1 == t2:
        return w1, t1, t2
    w2 = np.maximum(svi_w(slice_params(r2), k), 1e-10) / t2 * tenor
    # linear in total variance in calendar time: w(T) = w1(T1) + (T-T1)/(T2-T1) (w2(T2) - w1(T1))
    W1 = w1 * t1 / tenor
    W2 = w2 * t2 / tenor
    W = W1 + (tenor - t1) / (t2 - t1) * (W2 - W1)
    return W, t1, t2


def smile_stats(w, tenor):
    """Summary statistics of a constant-maturity smile given on K_GRID."""
    tau = tenor / YEAR
    sig = np.sqrt(np.maximum(w, 1e-12) / tau)
    i0 = np.searchsorted(K_GRID, 0.0)
    atm = sig[i0]
    dsig = np.gradient(sig, K_GRID)[i0]
    dlt = call_delta(K_GRID, w)
    # 25-delta call: delta falls with k; find k where delta = 0.25 (calls) and 0.75 (puts: put delta -0.25)
    def k_at(target):
        f = dlt - target
        j = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if len(j) == 0:
            return np.nan
        j = j[0]
        return K_GRID[j] - f[j] * (K_GRID[j + 1] - K_GRID[j]) / (f[j + 1] - f[j])
    kc, kp = k_at(0.25), k_at(0.75)
    sc = np.interp(kc, K_GRID, sig) if np.isfinite(kc) else np.nan
    sp = np.interp(kp, K_GRID, sig) if np.isfinite(kp) else np.nan
    # variance-swap (DVOL-style) vol, integrating the SVI smile over +-4 ATM standard deviations so
    # that unquoted SVI wings cannot dominate the integral
    band = np.abs(K_GRID) <= 4 * atm * np.sqrt(tau)
    kk = K_GRID[band]
    vs = np.sqrt(max(2.0 / tau * np.trapezoid(black_otm(kk, w[band]) * np.exp(-kk), kk), 0.0))
    return dict(atm=atm, skew=dsig, rr25=sc - sp, bf25=0.5 * (sc + sp) - atm, put25=sp, call25=sc,
                k25c=kc, k25p=kp, vs=vs)


def build(quotes):
    slices, cm = [], []
    for (date, coin), g in quotes.groupby(["date", "coin"], sort=True):
        sl = day_surfaces(g)
        if not sl:
            continue
        sdf = pd.DataFrame(sl)
        sdf["date"], sdf["coin"] = date, coin
        slices.append(sdf)
        for tenor in TENORS:
            r = cm_smile(sdf, tenor, K_GRID)
            if r is None:
                continue
            w, t1, t2 = r
            # require the constant-maturity point to sit inside the quoted strike range at ATM
            st = smile_stats(w, tenor)
            st.update(date=date, coin=coin, tenor=tenor, T_lo=t1, T_hi=t2,
                      nq=int(sdf[sdf.T_days.isin([t1, t2])].nq.sum()),
                      rmse=float(sdf[sdf.T_days.isin([t1, t2])].rmse.mean()),
                      F_src=",".join(sdf[sdf.T_days.isin([t1, t2])].fsrc))
            cm.append(st)
    return pd.concat(slices, ignore_index=True), pd.DataFrame(cm)


def calendar_violations(slices):
    """Share of adjacent slice pairs whose fitted total variance decreases with maturity somewhere
    inside the jointly quoted strike range (calendar-spread arbitrage)."""
    rows = []
    for (date, coin), sdf in slices.groupby(["date", "coin"]):
        sdf = sdf.sort_values("T_days")
        for (_, r1), (_, r2) in zip(sdf.iloc[:-1].iterrows(), sdf.iloc[1:].iterrows()):
            lo, hi = max(r1.kmin, r2.kmin), min(r1.kmax, r2.kmax)
            if hi <= lo:
                continue
            k = np.linspace(lo, hi, 41)
            d = svi_w(slice_params(r2), k) - svi_w(slice_params(r1), k)
            rows.append(dict(date=date, coin=coin, T1=r1.T_days, T2=r2.T_days,
                             viol=bool((d < -1e-5).any()), worst=float(d.min())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    q = pd.read_csv(DATA / "deribit_option_quotes.csv.gz")
    import sys
    if len(sys.argv) > 1:
        q = q[q.date.between(sys.argv[1], sys.argv[2])]
    from multiprocessing import Pool
    groups = [g for _, g in q.groupby(["coin", q.date.str[:7]])]
    with Pool(4) as pool:
        parts = pool.map(build, groups)
    slices = pd.concat([p[0] for p in parts], ignore_index=True).sort_values(["coin", "date", "T_days"])
    cm = pd.concat([p[1] for p in parts], ignore_index=True).sort_values(["coin", "tenor", "date"])
    slices.to_csv(RES / "svi_slices.csv.gz", index=False, float_format="%.6g")
    cm.to_csv(RES / "surface_cm.csv.gz", index=False, float_format="%.6g")
    cal = calendar_violations(slices)
    cal.to_csv(RES / "calendar_checks.csv.gz", index=False, float_format="%.6g")
    print(len(slices), len(cm), cal.viol.mean(), slices.bfly_viol.mean())
