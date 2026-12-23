"""Publication figures for project 29. Run after execute.py and evaluate.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402
import execution as E  # noqa: E402
import impact as I  # noqa: E402
from execute import load_fits  # noqa: E402

R = D.RESULTS
FIG = D.ROOT / "figures"
FIG.mkdir(exist_ok=True)

# design tokens shared with projects 01, 09 and 12 (validated categorical order: blue, orange, green)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
SHADE = "#f6d9cb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})
SHORT = {c: c.replace("USDT", "") for c in D.COINS}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def title(fig, t, sub, y=1.0):
    fig.text(0.01, y + 0.045, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.035, sub, fontsize=10, color=INK2, ha="left", va="top")


def fig1_star():
    """Concave impact wins the forecast at one minute; its schedules lose the trade."""
    gain = pd.read_csv(R / "gain_by_horizon.csv")
    reg = pd.read_csv(R / "regret_matrix.csv").set_index(["strategy", "truth"])
    gat = pd.read_csv(R / "gatheral_condition.csv")
    viol = float(gat[(gat.kind == "truth") & (gat.model == "NLPOW")].share_violating.iloc[0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.28})

    for comp, col, lab in [("NLPOW - POW", BLUE, "Concave impact\n(NLPOW minus POW)"),
                           ("POW - AC", ORANGE, "Decaying impact\n(POW minus Almgren-Chriss)")]:
        g = gain[gain.comparison == comp].sort_values("block_min")
        x = np.arange(len(g))
        a.fill_between(x, g.ci_lo, g.ci_hi, color=col, alpha=0.15, lw=0)
        a.plot(x, g.r2_gain_pts, color=col, lw=2, marker="o", ms=8, mec=SURFACE, mew=2)
        for xi, v in zip(x, g.r2_gain_pts):
            a.annotate(f"{v:+.1f}", (xi, v), xytext=(0, 9), textcoords="offset points", ha="center",
                       fontsize=9, color=INK)
        a.annotate(lab, (x[-1], g.r2_gain_pts.iloc[-1]), xytext=(14, 0), textcoords="offset points",
                   va="center", fontsize=9, color=INK2)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(range(3), ["1 minute", "15 minutes", "60 minutes"])
    a.set_xlim(-0.3, 3.3)
    a.set_xlabel("Forecast horizon (returns aggregated over blocks of this length)")
    a.set_ylabel("Out-of-sample R² gain (percentage points)")
    a.set_title("A. Forecasting: what each feature adds to R²", loc="left")

    groups = [("POW", "If true impact is linear\n(power-law propagator)"),
              ("NLPOW", "If true impact is concave\n(NLPOW, the best 1-min forecaster)")]
    strat = [("TWAP", MUTED, "TWAP"), ("OPT_POW", BLUE, "Optimal under POW"),
             ("OPT_NLPOW", ORANGE, "Optimal under NLPOW")]
    w = 0.26
    for gi, (truth, glab) in enumerate(groups):
        for si, (s, col, lab) in enumerate(strat):
            v = 100 * reg.loc[(s, truth), "regret_mean"]
            lo, hi = 100 * reg.loc[(s, truth), "ci_lo"], 100 * reg.loc[(s, truth), "ci_hi"]
            xx = gi + (si - 1) * w
            hatch = "///" if truth == "NLPOW" else None
            b.bar(xx, v, w * 0.92, color=col, alpha=0.55 if truth == "NLPOW" else 1.0, hatch=hatch,
                  edgecolor=SURFACE, lw=0, label=lab if gi == 0 else None)
            b.errorbar(xx, v, [[v - lo], [hi - v]], color=INK2, lw=1, capsize=3)
            b.annotate(f"{v:.1f}%" if v < 10 else f"{v:.0f}%", (xx, hi), xytext=(0, 4),
                       textcoords="offset points", ha="center", fontsize=9)
    b.set_xticks([0, 1], [g[1] for g in groups])
    b.set_ylabel("Extra impact cost over the best schedule (%)")
    b.set_title("B. Trading: cost of scheduling with the wrong model", loc="left")
    b.legend(loc="upper left", fontsize=9)
    fig.text(0.01, -0.06, "A: band = 95% cluster-bootstrap CI over 44 coin-years (6 coins, 2019-2026; fit on year y-1, "
             "score on year y).   B: 60-minute order, 10% participation, schedules designed on y-1, costed with "
             "kernels fitted on y; whiskers = 95% CI.\n"
             f"Hatched bars are model-implied only: the fitted concave kernels break Gatheral's no-arbitrage condition "
             f"δ+β ≥ 1 in {viol:.0%} of fits, so their cost is not a credible price for your own order.",
             fontsize=8, color=MUTED, ha="left", va="top")
    title(fig, "The best impact forecaster is the worst execution model",
          "Concave impact predicts minute returns best, but scheduling with it costs ~46% more than a linear "
          "power-law schedule; TWAP is within 2% of optimal.")
    save(fig, "fig1_star_forecast_vs_trade")


def _linear_kernels():
    p = pd.read_csv(R / "fits_params.csv.gz")
    p = p[p.kind == "truth"]
    out = {}
    for m in ["AC", "EXP", "POW", "NP"]:
        Ks = []
        for _, r in p[p.model == m].iterrows():
            from execute import to_fit
            K = to_fit(r).K(241)
            if K[0] > 0:
                Ks.append(K / K[0])
        out[m] = np.median(np.array(Ks), axis=0)
    return out


def fig2_kernels():
    Ks = _linear_kernels()
    tau = np.arange(241)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    style = {"POW": (BLUE, "-", "Power law (POW)"), "EXP": (ORANGE, "-", "Exponential (EXP)"),
             "NP": (GREEN, "-", "Free 241-lag kernel (NP)"), "AC": (MUTED, "--", "Almgren-Chriss (AC)")}
    for m, (c, ls, lab) in style.items():
        ax.plot(tau + 1, Ks[m], color=c, ls=ls, lw=2, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Minutes after the trade, τ + 1 (log scale)")
    ax.set_ylabel("Price response K(τ) / K(0)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left")
    ax.set_title("Impact decays like a power law, and the free kernel agrees", loc="left")
    ax.text(0, -0.2, "Median over 44 test-year fits (6 coins). K(τ) = price move τ minutes after one unit of signed "
                     "taker flow, in units of ex-ante daily σ.", transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "fig2_kernels")


def fig3_regret():
    reg = pd.read_csv(R / "regret_matrix.csv")
    rows = ["TWAP", "VWAP", "OPT_EXP", "OPT_POW", "OPT_NP", "ROBUST", "OPT_NLPOW", "OPT_NLPOWLT", "BLOCK"]
    cols = ["AC", "EXP", "POW", "NP", "NLPOW", "NLPOWLT"]
    M = reg.pivot(index="strategy", columns="truth", values="regret_mean").loc[rows, cols] * 100
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.grid(False)
    Z = np.log10(1 + M.values)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f3ef", "#9cc3ee", BLUE, "#123f78"])
    ax.imshow(Z, cmap=cmap, aspect="auto", vmin=0, vmax=np.log10(1 + 200))
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color=SURFACE if Z[i, j] > 1.3 else INK)
    ax.set_xticks(range(len(cols)), [f"{c}\n{'(concave)' if c.startswith('NL') else '(linear)'}" for c in cols])
    ax.set_yticks(range(len(rows)), rows)
    ax.axvline(3.5, color=SURFACE, lw=4)
    ax.set_xlabel("Impact model assumed to be true (fitted on the test year)")
    ax.set_ylabel("Schedule (designed on the training year)")
    ax.set_title("Extra impact cost over the best schedule, % (mean over coin-years)", loc="left")
    ax.text(0, -0.2, "60-minute order at 10% participation, 6 start hours x 44 coin-years. Darker = worse. "
                     "Colour on a log scale.", transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "fig3_regret_matrix")


def fig4_schedules():
    F, S, _ = load_fits()
    coin, per, N, pi, h = "BTCUSDT", "2025", 60, 0.10, 12
    w = S[(coin, per, "design")][60 * h: 60 * h + N]
    X = pi * w.sum() / 1440
    f = {m: F[(coin, per, "design", m)] for m in ["AC", "EXP", "POW", "NLPOW", "NLPOWLT", "NP"]}
    sch = {"TWAP": E.twap(X, N), "Optimal under POW": E.optimal(X, N, f["POW"].K(N), 1.0, 0.0, w),
           "Optimal under NLPOW": E.optimal(X, N, f["NLPOW"].K(N), f["NLPOW"].delta, 0.0, w)}
    mods = [(f[m].K(N), f[m].delta, f[m].gamma, w) for m in ["AC", "EXP", "POW", "NLPOW", "NLPOWLT", "NP"]]
    sch["Robust (minimax regret)"] = E.robust(X, N, mods)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sty = {"TWAP": (MUTED, "--"), "Optimal under POW": (BLUE, "-"), "Optimal under NLPOW": (ORANGE, "-"),
           "Robust (minimax regret)": (GREEN, "-")}
    t = np.arange(N + 1)
    for k, v in sch.items():
        ax.step(t, np.r_[0, np.cumsum(v) / X] * 100, where="post", color=sty[k][0], ls=sty[k][1], lw=2, label=k)
    ax.set_xlabel("Minutes since the order arrived")
    ax.set_ylabel("Share of the order executed (%)")
    ax.set_xlim(0, N)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    ax.set_title("Concave impact tells you to trade almost everything at once", loc="left")
    ax.text(0, -0.2, f"BTC, kernels fitted on 2024 (design for 2025), 60-minute order from 12:00 UTC at "
                     f"{pi:.0%} participation.", transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "fig4_schedules")


def fig5_gatheral():
    p = pd.read_csv(R / "fits_params.csv.gz")
    p = p[(p.kind.isin(["design", "truth"])) & (p.model == "NLPOW")]
    fig, ax = plt.subplots(figsize=(6.8, 5))
    d = np.linspace(0.1, 1.2, 50)
    ax.fill_between(d, 0, np.clip(1 - d, 0, None), color=SHADE, lw=0)
    ax.plot(d, np.clip(1 - d, 0, None), color=ORANGE, lw=1.5)
    ax.scatter(p.delta, p.beta, s=40, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=3)
    share = float((p.delta + p.beta < 1).mean())
    ax.annotate(f"Dynamic-arbitrage region: δ + β < 1\n({share:.0%} of fits)", (0.42, 0.45), xytext=(0.72, 0.75),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    off = int((p.beta > 1.0).sum())
    ax.set_xlim(0.3, 1.1)
    ax.set_ylim(0, 1.0)
    if off:
        ax.text(1.08, 0.97, f"{off} fits with β > 1 not shown\n(all satisfy the condition)", ha="right", va="top",
                fontsize=8, color=MUTED)
    ax.set_xlabel("Concavity δ  (impact ∝ |flow|^δ)")
    ax.set_ylabel("Decay exponent β  (K ∝ (1 + τ/τ₀)^−β)")
    ax.set_title("Fitted concave propagators violate Gatheral's condition", loc="left")
    ax.text(0, -0.17, "One dot per coin-year fit (training and test years, 6 coins). Gatheral (2010): power-law "
                      "decay with\nconcave impact admits price manipulation unless δ + β ≥ 1.",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "fig5_gatheral")


def fig6_liquidity():
    m = pd.read_csv(R / "exec_monthly.csv")
    m["date"] = pd.to_datetime(m.month)
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, (coin, g) in zip(axs.flat, m.groupby("coin", sort=False)):
        for a_, b_ in D.STRESS.values():
            ax.axvspan(pd.Timestamp(a_) - pd.Timedelta(days=12), pd.Timestamp(b_) + pd.Timedelta(days=12),
                       color=SHADE, lw=0)
        ax.plot(g.date, g.cost_bps, color=BLUE, lw=1.5)
        ax.set_yscale("log")
        ax.set_title(SHORT.get(coin, coin), loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    for ax in axs[:, 0]:
        ax.set_ylabel("Impact cost (bps, log)")
    fig.suptitle("")
    title(fig, "Impact cost is a moving target: it jumps in crashes and drifts with each coin's liquidity",
          "Monthly impact cost of a 60-minute TWAP at 10% participation (pooled power-law kernel, monthly "
          "amplitudes). Shaded: stress windows.", y=0.95)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig6_liquidity_monthly")


def fig7_stress():
    s = pd.read_csv(R / "exec_stress.csv")
    order = list(D.STRESS)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, (m, col, lab) in enumerate([("POW", BLUE, "Linear power law (POW)"),
                                       ("NLPOW", ORANGE, "Concave (NLPOW)")]):
        g = s[s.model == m]
        for i, wdw in enumerate(order):
            v = g[g.window == wdw].multiplier_sigma.values
            xx = i + (k - 0.5) * 0.3
            ax.scatter(np.full(len(v), xx), v, s=22, color=col, alpha=0.5, lw=0)
            ax.plot([xx - 0.11, xx + 0.11], [np.median(v)] * 2, color=col, lw=3,
                    label=lab + " (bar = median, dots = coins)" if i == 0 else None)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), [w.replace(" ", "\n", 1) for w in order])
    ax.set_ylabel("Impact cost in stress / before\n(σ units, log scale)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Crashes: the linear model sees impact per unit of risk rise, the concave one often sees it fall",
                 loc="left")
    ax.text(0, -0.24, "Cost of a 60-minute TWAP at 10% participation in σ units: kernel fitted on the stress window "
                      "vs on the sampled days of the year before it. 1 = unchanged.", transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "fig7_stress_multiplier")


def main():
    fig1_star()
    fig2_kernels()
    fig3_regret()
    fig4_schedules()
    fig5_gatheral()
    fig6_liquidity()
    fig7_stress()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
