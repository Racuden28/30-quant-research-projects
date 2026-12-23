"""Publication figures for project 28. Run after analysis.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import BURN_IN_END, FIG, PAIR_LABEL, PAIRS, RES, STRESS  # noqa: E402

# ---- design tokens shared with projects 01, 04 and 16 ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, GOLD, PINK, DKGREEN, PURPLE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                     "#008300", "#7b5bd6")
PAIR_COLOR = {"BTCUSDT": BLUE, "ETHUSDT": PURPLE, "DOGEUSDT": GOLD, "ETHBTC": GREEN, "LTCBTC": PINK}
STRAT_COLOR = {"FIX": MUTED, "GLFT": BLUE, "GLFT-ns": "#9cc0ea", "TA": ORANGE, "TA-ns": "#f3b293"}
STRAT_LABEL = {"FIX": "Fixed depth (best on past days)", "GLFT": "Avellaneda-Stoikov / GLFT",
               "GLFT-ns": "GLFT without inventory skew", "TA": "Toxicity-aware", "TA-ns": "Toxicity-aware, no skew"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


FIG3_TITLE = "Out of sample, knowing the toxicity curve did not help"
FIG4_TITLE = "Crash days are not more toxic per unit of volatility"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def title(fig, t, sub, y=1.0):
    fig.text(0.01, y, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y - 0.035, sub, fontsize=10, color=INK2, ha="left", va="bottom")


def fig1_star():
    """Star chart. Left: adverse selection per fill against the effective half-spread, real tape vs
    sign-randomised null world. Right: the part the null world cannot produce (information toll)."""
    t = pd.read_csv(RES / "gradient_table.csv")
    n = pd.read_csv(RES / "gradient_table_null.csv")
    e = pd.read_csv(RES / "excess_table.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    title(fig, "Most of the toxicity gradient is mechanics; the information toll is flat",
          "Binance spot, 2020-2026 evaluation days, 12:00-18:00 UTC, a one-lot quote each second. "
          "Adverse selection = mid move against the maker from quote time to 60 s after the fill.", y=1.04)
    for pair in PAIRS:
        c = PAIR_COLOR[pair]
        z = t[(t.pair == pair) & (t.fills >= 200)].sort_values("depth")
        if z.empty:
            continue
        ax.plot(z.half_spread, z.adverse, "-o", ms=3.5, lw=1.8, color=c, label=PAIR_LABEL[pair])
        ax.fill_between(z.half_spread, z.adverse_lo, z.adverse_hi, color=c, alpha=0.15, lw=0)
        zn = n[(n.pair == pair) & (n.fills >= 200)].sort_values("depth")
        ax.plot(zn.half_spread, zn.adverse, ":", lw=1.4, color=c)
        q = e[(e.pair == pair) & (e.fills >= 1000)].sort_values("half_spread")
        bx.plot(q.half_spread, q.excess, "-o", ms=3.5, lw=1.8, color=c, label=PAIR_LABEL[pair])
        bx.fill_between(q.half_spread, q.excess_lo, q.excess_hi, color=c, alpha=0.15, lw=0)
    lim = np.array([0.4, 40])
    ax.plot(lim, lim, color=INK, lw=1)
    ax.text(9, 6.2, "break-even:\nadverse = half-spread", fontsize=8.5, color=INK2, ha="left", va="top")
    for a_ in (ax, bx):
        a_.set_xscale("log")
        a_.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
        a_.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
        a_.set_xlabel("effective half-spread earned per fill (bps, log scale)")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
    ax.set_ylabel("adverse selection per fill (bps, log scale)")
    ax.set_title("Real tape (solid, 95% CI) vs null world without information (dotted)", loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    bx.axhline(0, color=INK, lw=0.8)
    bx.set_ylabel("real minus null adverse selection (bps per fill)")
    bx.set_title("Information toll: what the null world cannot produce", loc="left")
    fig.tight_layout()
    save(fig, "fig1_star_toxicity_gradient")


def fig2_markout_curves():
    t = pd.read_csv(RES / "gradient_table.csv")
    n = pd.read_csv(RES / "gradient_table_null.csv")
    H = [0, 1, 5, 10, 30, 60, 300]
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(15, 3.8), sharey=False)
    title(fig, "After the fill: the drift is informational, not mechanical",
          "Mid move against the maker after a fill (bps, positive = adverse), from the quote time. "
          "Solid: real tape. Dotted: null world with the same volatility but no predictability.", y=1.08)
    for ax, pair in zip(axes, PAIRS):
        for depth, col in ((1, BLUE), (4, PURPLE), (16, ORANGE)):
            for tab, ls in ((t, "-"), (n, ":")):
                z = tab[(tab.pair == pair) & (tab.depth == depth)]
                if z.empty or z.fills.iloc[0] < 100:
                    continue
                z = z.iloc[0]
                y = [-z.within] + [-(z.within + z[f"post{h}"]) for h in H[1:]]
                ax.plot(range(len(H)), y, ls, color=col, lw=1.7 if ls == "-" else 1.2,
                        label=f"{depth:g} bps" if ls == "-" else None)
        ax.set_xticks(range(len(H)))
        ax.set_xticklabels(["fill"] + [f"{h}s" for h in H[1:]], fontsize=8)
        ax.set_title(PAIR_LABEL[pair], loc="left")
        ax.axhline(0, color=INK, lw=0.7)
    axes[0].set_ylabel("adverse move (bps)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, lw=1.7) for c in (BLUE, PURPLE, ORANGE)] + [Line2D([], [], color=MUTED, ls=":")]
    fig.legend(hs, ["quote depth 1 bp", "4 bps", "16 bps", "null world (dotted)"], loc="upper right", ncol=4,
               fontsize=8.5, bbox_to_anchor=(1.0, 1.08))
    fig.tight_layout()
    save(fig, "fig2_markout_curves")


def fig3_strategies():
    s = pd.read_csv(RES / "strategy_summary.csv")
    strats = ["FIX", "GLFT", "TA"]
    fees = [0.0, 10.0]
    fig, axes = plt.subplots(1, len(fees), figsize=(13, 4.8), sharey=False)
    title(fig, FIG3_TITLE,
          "Mean P&L per 6-hour session (bps of one lot), evaluation days 2020-2026, 95% day-bootstrap CI. "
          "Every parameter fitted on earlier sample days only.", y=1.08)
    for ax, fee in zip(axes, fees):
        for j, st in enumerate(strats):
            z = s[(s.strategy == st) & (s.fee == fee)].set_index("pair").reindex(PAIRS)
            x = np.arange(len(PAIRS)) + (j - 1) * 0.22
            ax.errorbar(x, z.mean_pnl, yerr=[z.mean_pnl - z.lo, z.hi - z.mean_pnl], fmt="o", ms=5,
                        color=STRAT_COLOR[st], capsize=2.5, lw=1.3, label=STRAT_LABEL[st])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(np.arange(len(PAIRS)))
        ax.set_xticklabels([PAIR_LABEL[p] for p in PAIRS], fontsize=9)
        ax.set_title(f"maker fee {fee:g} bps per fill" + (" (Binance default retail)" if fee == 10 else
                                                         " (large market makers)"), loc="left")
        ax.set_yscale("symlog", linthresh=10)
    axes[0].set_ylabel("P&L per session (bps of a lot, symlog)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig3_strategies")


def fig4_stress():
    z = pd.read_csv(RES / "fig_stress_days.csv")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    title(fig, FIG4_TITLE,
          "Adverse selection per fill in units of trailing 1-minute volatility, quote at 1σ from the mid, "
          "12:00-18:00 UTC. Dots: stress days. Box: regular days.", y=1.04)
    for i, pair in enumerate(PAIRS):
        q = z[z.pair == pair]
        reg = q[~q.full]
        st = q[q.full]
        v = reg.adv_over_sig.dropna()
        ax.boxplot([v], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=PAIR_COLOR[pair], alpha=0.25, color=PAIR_COLOR[pair]),
                   medianprops=dict(color=INK), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        ax.scatter(np.full(len(st), i) + 0.32, st.adv_over_sig, color=ORANGE, s=18, zorder=3,
                   label="stress day" if i == 0 else None)
    ax.set_xticks(range(len(PAIRS)))
    ax.set_xticklabels([PAIR_LABEL[p] for p in PAIRS])
    ax.set_ylabel("adverse selection / σ(1 min)")
    ax.axhline(0, color=INK, lw=0.7)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig4_stress")


def fig5_ablations():
    s = pd.read_csv(RES / "strategy_summary.csv")
    rows = [("GLFT", "GLFT", 0.0), ("GLFT, quotes 1 s late", "GLFT|L1", 0.0), ("GLFT, quotes 5 s late", "GLFT|L5", 0.0),
            ("GLFT, fill on touch", "GLFT|touch", 0.0), ("GLFT, no inventory skew", "GLFT-ns", 0.0),
            ("Toxicity-aware", "TA", 0.0), ("TA, quotes 1 s late", "TA|L1", 0.0), ("TA, quotes 5 s late", "TA|L5", 0.0),
            ("TA, fill on touch", "TA|touch", 0.0), ("TA, no inventory skew", "TA-ns", 0.0),
            ("TA at 10 bp fee, fee-aware", "TA", 10.0), ("TA at 10 bp fee, fee-blind", "TA|feeblind", 10.0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    title(fig, "What the result depends on",
          "Mean P&L per session (bps of a lot) by design choice, BTC/USDT and ETH/BTC, 95% CI.", y=1.04)
    for ax, pair in zip(axes, ["BTCUSDT", "ETHBTC"]):
        for i, (lab, st, fee) in enumerate(rows):
            z = s[(s.pair == pair) & (s.strategy == st) & (s.fee == fee)]
            if z.empty:
                continue
            z = z.iloc[0]
            col = BLUE if lab.startswith("GLFT") else ORANGE
            ax.errorbar(z.mean_pnl, -i, xerr=[[z.mean_pnl - z.lo], [z.hi - z.mean_pnl]], fmt="o", color=col,
                        capsize=2)
        ax.set_yticks([-i for i in range(len(rows))])
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_title(PAIR_LABEL[pair], loc="left")
        ax.set_xlabel("P&L per session (bps of a lot, symlog)")
    fig.tight_layout()
    save(fig, "fig5_ablations")


def fig6_through_time():
    x = pd.read_csv(RES / "fig_by_year.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.4))
    title(fig, "Eight years of the same 4-bp quote", "Regular sample days, 12:00-18:00 UTC; each year pools the fills of its sample days (2019 is the burn-in).", y=1.05)
    for pair in PAIRS:
        q = x[x.pair == pair].sort_values("year")
        ax.plot(q.year, q.adv_over_hs, "-o", color=PAIR_COLOR[pair], ms=4, label=PAIR_LABEL[pair])
        bx.plot(q.year, q.fills_per_hour, "-o", color=PAIR_COLOR[pair], ms=4)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_title("Adverse selection / half-spread at 4 bps", loc="left")
    bx.set_title("Fills per hour per side at 4 bps", loc="left")
    bx.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_through_time")


if __name__ == "__main__":
    for f in (fig1_star, fig2_markout_curves, fig3_strategies, fig4_stress, fig5_ablations, fig6_through_time):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going; report
            print("FAILED", f.__name__, repr(e))
