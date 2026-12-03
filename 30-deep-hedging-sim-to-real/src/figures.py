"""Publication figures for project 30. Run after experiment.py, analysis.py and distill.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG, RES  # noqa: E402

# ---- design tokens shared with projects 01, 04 and 16 ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, GOLD, PINK, DKGREEN, PURPLE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                     "#008300", "#7b5bd6")
WCOL = {"gbm": MUTED, "gjr": ORANGE, "hist": BLUE}
WLAB = {"gbm": "Trained in a textbook world (GBM)", "gjr": "Trained in a fitted GARCH world (GJR-t)",
        "hist": "Trained on the real past (historical windows)"}
KLAB = {0.0: "no cost", 5.0: "5 bps", 20.0: "20 bps"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def title(fig, t, sub, y=1.0):
    fig.text(0.01, y, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y - 0.04, sub, fontsize=10, color=INK2, ha="left", va="bottom")


def fig1_star():
    """Sim-to-real: gain in the training world vs gain on real options against the best classical rule."""
    g = pd.read_csv(RES / "sim_to_real_gap.csv")
    t = pd.read_csv(RES / "tests_spx.csv")
    t = t[t.family == "vs_hindsight"]
    hs = pd.read_csv(RES / "real_summary_spx.csv")
    hs = hs[hs.policy == "hindsight"].set_index("kappa").cvar
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), sharey=True)
    title(fig, "Deep hedging's edge lives in the simulator, not in the market",
          "CVaR95 reduction of the deep hedger (one-month S&P 500 calls, 8 walk-forward decades 1950-2026). "
          "Above zero = deep hedger better.", y=1.03)
    for ax, k in zip(axes, [0.0, 5.0, 20.0]):
        x = g[g.kappa == k].set_index("world").loc[["gbm", "gjr", "hist"]]
        pos = np.arange(3)
        cols = [WCOL[w] for w in x.index]
        ax.bar(pos - 0.2, 100 * x.inworld_gain, 0.38, color=cols, alpha=0.3, edgecolor=cols, hatch="//", lw=1)
        r = t[t.kappa == k].set_index("policy").loc[[f"deep@{w}" for w in x.index]]
        base = hs.loc[k]
        val = -100 * r["diff"].to_numpy() / base
        lo, hi = -100 * r["hi"].to_numpy() / base, -100 * r["lo"].to_numpy() / base
        ax.bar(pos + 0.2, val, 0.38, color=cols)
        ax.errorbar(pos + 0.2, val, yerr=[val - lo, hi - val], fmt="none", ecolor=INK, capsize=4, lw=1.2)
        for p, v, ph in zip(pos, val, r.p_holm):
            ax.text(p + 0.2, -15.5, f"Holm p\n{ph:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylim(-16, 24)
        ax.set_xticks(pos, ["GBM\nworld", "GARCH\nworld", "Real\npast"])
        ax.set_title("No cost" if k == 0 else f"Cost {KLAB[k]}")
        if k == 0.0:
            ax.set_ylabel("CVaR95 reduction (%)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="white", edgecolor=INK2, hatch="//",
                                  label="In its training world, vs best classical rule tuned there"),
                            Patch(facecolor=INK2, label="On real options, vs best classical rule (95% CI)")],
                   loc="upper left", fontsize=8.3)
    save(fig, "fig1_sim_to_real")


def fig2_decades():
    d = pd.read_csv(RES / "by_decade_spx.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    title(fig, "Decade by decade, the learned hedgers swing around Leland's 1985 rule",
          "CVaR95 of the hedging loss minus that of Leland's rule (the best classical rule in hindsight at these costs), "
          "real S&P 500 options, vol points. Below zero = better than Leland.", y=1.03)
    for ax, k in zip(axes, [5.0, 20.0]):
        x = d[d.kappa == k].sort_values("fold")
        for w in ["gbm", "gjr", "hist"]:
            ax.plot(x.fold + 5, x[f"deep@{w}"] - x["leland"], marker="o", color=WCOL[w], lw=2, label=WLAB[w])
        ax.plot(x.fold + 5, x["bs_daily"] - x["leland"], color=INK2, ls="--", lw=1.4,
                label="Daily Black-Scholes delta")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(x.fold + 5, [f"{f}s" for f in x.fold])
        ax.set_title(f"Cost {KLAB[k]}")
    axes[0].set_ylabel("ΔCVaR95 vs Leland (vol points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig2_by_decade")


def fig3_surface():
    s = pd.read_csv(RES / "policy_surface.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    title(fig, "What the network learned: less stock than delta in the money, more out of the money",
          "Position chosen minus Black-Scholes delta, mid-life (10 days left), when the hedge currently sits on "
          "delta. Trained on 1928-2019 history (2020 fold).", y=1.03)
    for ax, k in zip(axes, [0.0, 5.0, 20.0]):
        for w, ls in [("hist", "-"), ("gjr", "--")]:
            for vs, c in [(-0.3, GREEN), (0.0, INK2), (0.3, PINK)]:
                x = s[(s.fold == 2020) & (s.world == w) & (s.kappa == k) & (np.isclose(s.vol_state, vs))]
                ax.plot(x.moneyness, x.net_minus_delta, color=c, ls=ls, lw=2 if w == "hist" else 1.3,
                        label=f"{'real past' if w == 'hist' else 'GARCH world'}, EWMA {'below' if vs < 0 else 'above' if vs > 0 else 'at'} quote"
                        if k == 0.0 else None)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title("No cost" if k == 0 else f"Cost {KLAB[k]}")
        ax.set_xlabel("Standardised moneyness ln(S/K)/(σ√τ)")
    axes[0].set_ylabel("Net position − BS delta")
    axes[0].legend(fontsize=8, loc="lower left")
    save(fig, "fig3_policy_surface")


def fig4_distill():
    d = pd.read_csv(RES / "distill.csv")
    g = d.groupby(["world", "kappa", "rule"])[["r2_trade", "cvar_net", "cvar_copy"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    title(fig, "Simple rules copy the network's results, not its trades",
          "Fitted on the training world only, scored on real S&P 500 options, mean over 8 decades.", y=1.03)
    rules = ["band_only", "lean_only", "leaning_band"]
    rl = {"band_only": "band around delta", "lean_only": "lean, no band", "leaning_band": "leaning band"}
    cols = {"band_only": GOLD, "lean_only": PURPLE, "leaning_band": GREEN}
    ax, bx = axes
    xs = []
    lab = []
    i = 0
    for w in ["gjr", "hist"]:
        for k in [0.0, 5.0, 20.0]:
            for j, r in enumerate(rules):
                v = g[(g.world == w) & (g.kappa == k) & (g.rule == r)]
                ax.bar(i + 0.27 * (j - 1), v.r2_trade.iloc[0], 0.26, color=cols[r], label=rl[r] if i == 0 else None)
                bx.bar(i + 0.27 * (j - 1), v.cvar_copy.iloc[0] - v.cvar_net.iloc[0], 0.26, color=cols[r])
            xs.append(i)
            lab.append(f"{'past' if w == 'hist' else 'GARCH'}\n{KLAB[k]}")
            i += 1
    for a in axes:
        a.set_xticks(xs, lab, fontsize=8.5)
        a.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("R² of the copy's trades, days 1-20")
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1)
    bx.set_ylabel("CVaR95 of the copy − CVaR95 of the network")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig4_distillation")


def fig5_etf():
    e = pd.read_csv(RES / "etf_transfer.csv")
    order = ["SPY", "EEM", "HYG", "USO", "TLT", "GLD", "URA"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    title(fig, "Trained on the real past, the network breaks on crude oil and uranium",
          "S&P-trained policies hedging ETF options sold 2006-2026. CVaR95 difference vs the best classical rule "
          "tuned on the S&P past (95% CI). Points above the top are off scale; their value is printed.", y=1.03)
    for ax, k in zip(axes, [5.0, 20.0]):
        x = e[e.kappa == k].set_index("asset").loc[order]
        pos = np.arange(len(order))
        for j, w in enumerate(["gbm", "gjr", "hist"]):
            dd = x[f"d_{w}"].to_numpy()
            lo_, hi_ = x[f"lo_{w}"].to_numpy(), x[f"hi_{w}"].to_numpy()
            cap = 9.0
            show = np.clip(dd, -cap, cap)
            ax.errorbar(pos + 0.22 * (j - 1), show, yerr=[show - np.clip(lo_, -cap, cap), np.clip(hi_, -cap, cap) - show],
                        fmt="o", color=WCOL[w], capsize=3, label=WLAB[w])
            for p, v in zip(pos, dd):
                if v > cap:
                    ax.annotate(f"+{v:.0f}", (p + 0.22 * (j - 1), cap), xytext=(0, 6), textcoords="offset points",
                                ha="center", fontsize=8, color=WCOL[w], fontweight="bold")
        ax.set_ylim(-6, 11)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(pos, order)
        ax.set_title(f"Cost {KLAB[k]}")
    axes[0].set_ylabel("ΔCVaR95 (vol points; below 0 = deep better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig5_etf_transfer")


def fig6_stress():
    s = pd.read_csv(RES / "stress_windows.csv")
    s = s[s.kappa == 5.0]
    wins = list(dict.fromkeys(s.window))
    pols = ["bs_daily", "best@hist", "deep@gbm", "deep@gjr", "deep@hist"]
    pl = {"bs_daily": "Daily BS delta", "best@hist": "Best classical (tuned on past)", "deep@gbm": "Deep, GBM world",
          "deep@gjr": "Deep, GARCH world", "deep@hist": "Deep, real past"}
    pc = {"bs_daily": INK2, "best@hist": GOLD, "deep@gbm": MUTED, "deep@gjr": ORANGE, "deep@hist": BLUE}
    fig, ax = plt.subplots(figsize=(12, 4.4))
    title(fig, "In the crashes every hedger loses about the same",
          "Mean P&L of one-month S&P 500 calls sold in each window, 5 bps cost (vol points; descriptive, "
          "few overlapping options).", y=1.03)
    for j, p in enumerate(pols):
        v = s[s.policy == p].set_index("window").loc[wins]
        ax.bar(np.arange(len(wins)) + 0.16 * (j - 2), v["mean"], 0.15, color=pc[p], label=pl[p])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(wins)), wins)
    ax.set_ylabel("Mean P&L (vol points)")
    ax.legend(fontsize=8.5, ncol=3, loc="lower left")
    save(fig, "fig6_stress_windows")


def fig7_training():
    c = pd.read_csv(RES / "training_curves.csv")
    c = c[c.model == "mlp_s0"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    title(fig, "Training curves (seed 0, every fold)",
          "Objective: mean over 7 cost levels of CVaR95 of the hedging loss, vol points. Solid: validation.", y=1.04)
    for ax, w in zip(axes, ["gbm", "gjr", "hist"]):
        for f, g in c[c.world == w].groupby("fold"):
            ax.plot(g.step, g.val - g.val.iloc[0], color=WCOL[w], alpha=0.35 + 0.08 * ((f - 1950) / 10), lw=1.3)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(WLAB[w], fontsize=10)
        ax.set_xlabel("step")
    axes[0].set_ylabel("Validation objective − value at step 100")
    save(fig, "fig7_training")


if __name__ == "__main__":
    for f in [fig1_star, fig2_decades, fig3_surface, fig4_distill, fig5_etf, fig6_stress, fig7_training]:
        f()
        print("  ", f.__name__)
