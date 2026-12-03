"""Publication figures for project 22. Run after experiment.py (all modes) and analysis.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# design tokens shared with earlier projects of the series
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
FAM_COLOR = {"ridge": BLUE, "rf": ORANGE, "knn": GREEN}
FAM_LABEL = {"ridge": "Ridge regression", "rf": "Random forest", "knn": "k-nearest neighbours"}
SCH_LABEL = {"shuffled": "Shuffle\nrows", "date_shuffled": "Shuffle\ndates", "blocked": "Blocked\nfolds",
             "purged": "+Purge", "embargoed": "+Embargo", "cpcv": "CPCV", "walkforward": "Walk-\nforward",
             "holdout": "Holdout\n(truth)"}
LADDER = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward", "holdout"]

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
    fig.text(0.01, y + 0.06, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.05, sub, fontsize=10, color=INK2, ha="left", va="top")


def fig1_ladder(lad):
    """Star chart: the leakage ladder for three tasks."""
    panels = [("ret", 1, "Next-day return"), ("ret", 21, "Next-month (21-day) return"),
              ("vol", 21, "Next-month realised volatility")]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=False)
    x = np.arange(len(LADDER))
    for ax, (kind, h, name) in zip(axes, panels):
        for fam in ["ridge", "rf", "knn"]:
            y = lad.loc[(kind, h, fam), LADDER].to_numpy(float)
            ax.plot(x[:-1], y[:-1], "-o", color=FAM_COLOR[fam], lw=2, ms=5, label=FAM_LABEL[fam])
            ax.plot([x[-2], x[-1]], y[-2:], ":", color=FAM_COLOR[fam], lw=1.5)
            ax.plot(x[-1], y[-1], "D", color=FAM_COLOR[fam], ms=8, mec=INK, mew=0.8)
        ax.axvspan(-0.4, 1.4, color=ORANGE, alpha=0.07, lw=0)
        ax.text(0.5, 0.03, "same months in\ntrain and test", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5, color=ORANGE)
        ax.set_xticks(x, [SCH_LABEL[s] for s in LADDER], fontsize=7.5)
        ax.set_title(name, loc="left")
        ax.set_ylabel("Rank IC (forecast vs outcome)" if ax is axes[0] else "")
        if kind == "ret":
            ax.axhline(0, color=AXIS, lw=1)
    axes[0].legend(loc="upper right", fontsize=8.5, bbox_to_anchor=(1.0, 0.82))
    title(fig, "Shuffling does the damage; purging and embargo barely move the score",
          "Mean cross-validated IC over 6 dev/holdout origins (2007-2022), 27 currencies vs USD. Moving right removes one "
          "leakage channel at a time.\nDiamond = the same model refit on all dev data and scored on the next, untouched 3 years (the truth to match).")
    save(fig, "fig1_leakage_ladder")


def fig2_decomposition(dec):
    steps = ["cross-asset same-date", "temporal neighbours (shuffling dates)", "boundary label overlap (purging)",
             "embargo (21 days)", "training on the future"]
    lab = ["Same date, other currency", "Neighbouring dates", "Label overlap at fold edges (purge)",
           "Embargo (21 days)", "k-fold → walk-forward (smaller training sets)"]
    cols = [ORANGE, "#f2a07c", BLUE, "#8fb9ea", GREEN]
    d = dec.groupby(["kind", "h", "step"])["mean"].mean().unstack("step")[steps]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    tasks = list(d.index)
    y = np.arange(len(tasks))
    left_pos = np.zeros(len(tasks))
    left_neg = np.zeros(len(tasks))
    for st, lb, c in zip(steps, lab, cols):
        v = d[st].to_numpy()
        l = np.where(v >= 0, left_pos, left_neg)
        ax.barh(y, v, left=l, color=c, label=lb, height=0.65, edgecolor=SURFACE, lw=0.5)
        left_pos += np.where(v >= 0, v, 0)
        left_neg += np.where(v < 0, v, 0)
    ax.set_yticks(y, [f"{'Return' if k == 'ret' else 'Volatility'}, h = {h} days" for k, h in tasks])
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("IC points of optimism removed by each step (mean of ridge, random forest, kNN)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.subplots_adjust(top=0.86)
    title(fig, "Where the optimism of naive cross-validation comes from",
          "Each segment is the IC lost when one leakage channel is closed, moving from row-shuffled k-fold to "
          "walk-forward.\nMean over 6 origins and 3 model families. Segments left of zero: that step raised the score.", y=0.86)
    save(fig, "fig2_decomposition")


def fig3_selection(sel):
    s = sel[sel.pool == "all"]
    order = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, kind, name in zip(axes, ["ret", "vol"], ["Return forecasts (4 horizons)", "Volatility forecasts (3 horizons)"]):
        g = s[s.kind == kind].groupby("scheme")
        reg = g.regret.mean().reindex(order)
        flex = g.pick_cfg.apply(lambda x: (x == 0).mean()).reindex(order)
        x = np.arange(len(order))
        ax.bar(x, reg, color=[ORANGE if o in ("shuffled", "date_shuffled") else BLUE for o in order], width=0.6)
        for xi, r, f in zip(x, reg, flex):
            ax.text(xi, r, f"{r:.3f}\n{f:.0%} flexible", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(x, [SCH_LABEL[o] for o in order], fontsize=8)
        ax.set_ylim(0, reg.max() * 1.35)
        ax.set_title(name, loc="left")
        ax.set_ylabel("Holdout IC given up by the pick (regret)" if kind == "ret" else "")
    title(fig, "Naive CV picks the model that memorises, and pays for it out of sample",
          "Each scheme picks 1 of 9 models (3 families x 3 capacities) per origin and task. Regret = best holdout IC "
          "minus the pick's holdout IC. '% flexible' = share of picks that are the most flexible capacity.")
    save(fig, "fig3_model_selection")


def fig4_null(nl):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=False)
    order = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "cpcv", "walkforward"]
    for ax, (kind, h, name) in zip(axes, [("ret", 1, "Null world, 1-day return"), ("ret", 21, "Null world, 21-day return"),
                                          ("vol", 21, "Null world, 21-day volatility")]):
        sub = nl[(nl.kind == kind) & (nl.h == h)]
        x = np.arange(len(order))
        for j, fam in enumerate(["ridge", "rf", "knn"]):
            f = sub[sub.family == fam].set_index("scheme").reindex(order)
            ax.bar(x + (j - 1) * 0.26, f.bias, width=0.26, color=FAM_COLOR[fam], label=FAM_LABEL[fam])
            ax.errorbar(x + (j - 1) * 0.26, f.bias, yerr=1.96 * f.bias_sd / np.sqrt(f.n), fmt="none", ecolor=INK2, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [SCH_LABEL[o] for o in order], fontsize=8)
        ax.set_title(name, loc="left")
        ax.set_ylabel("CV IC minus true skill" if ax is axes[0] else "")
    axes[0].legend(fontsize=8.5, loc="upper right")
    title(fig, "In a world with nothing to predict, only shuffled CV finds something",
          "4 null worlds: the real 2004-2026 days in random order (all currencies move together), so the past says nothing "
          "about the future. True skill = IC on the null holdout. Bars: mean bias, whiskers: 95% interval over worlds.")
    save(fig, "fig4_null_world")


def fig5_embargo(ec):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, kind, name in zip(axes, ["ret", "vol"], ["Return forecasts", "Volatility forecasts"]):
        sub = ec[ec.kind == kind]
        for (h, fam), g in sub.groupby(["h", "family"]):
            g = g.sort_values("embargo")
            ax.plot(g.embargo, g.minus_wf, "-o", ms=4, color=FAM_COLOR[fam], alpha=1.0 if h == 21 else 0.55,
                    ls="-" if h == 21 else "--", label=f"{FAM_LABEL[fam]}, h = {h}")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("symlog", linthresh=5)
        ax.set_xticks([0, 5, 21, 63, 126, 252], ["0", "5", "21", "63", "126", "252"])
        ax.set_xlabel("Embargo after each test fold (trading days)")
        ax.set_ylabel("Purged k-fold IC minus walk-forward IC" if kind == "ret" else "")
        ax.set_title(name, loc="left")
        ax.legend(fontsize=7.5, ncol=1)
    title(fig, "A longer embargo buys almost nothing",
          "Purged 5-fold CV with embargoes from 0 to a full year, relative to walk-forward on the same dev data. "
          "Mean over 6 origins. The usual 1%-of-sample rule is about 8-45 days here.")
    save(fig, "fig5_embargo")


def fig6_neff(nf):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for h, c in zip([1, 5, 21, 63], [MUTED, GREEN, BLUE, ORANGE]):
        g = nf[nf.h == h]
        ax.scatter(g.pred_inflation, g.meas_inflation, color=c, s=40, label=f"h = {h} days", zorder=3)
    lim = max(nf.pred_inflation.max(), nf.meas_inflation.max()) * 1.1
    ax.plot([0, lim], [0, lim], color=AXIS, lw=1, label="measured = predicted")
    b = np.sum(nf.pred_inflation * nf.meas_inflation) / np.sum(nf.pred_inflation ** 2)
    ax.plot([0, lim], [0, b * lim], color=INK2, lw=1, ls="--", label=f"fit through origin: slope {b:.2f}")
    ax.set_xlabel("Predicted in-sample inflation  p·h / (T·m_eff)")
    ax.set_ylabel("Measured R² inflation (shuffled − purged)")
    ax.legend(fontsize=8.5)
    title(fig, "Even a linear model leaks", "Ridge (alpha = 1), return task, 6 origins x 4 horizons.", y=0.93)
    save(fig, "fig6_linear_leak_theory")


def fig7_strategy(st):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    order = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward", "holdout"]
    sub = st[(st.family == "rf")]
    x = np.arange(len(order))
    for j, (h, c) in enumerate(zip([1, 5, 21, 63], [MUTED, GREEN, BLUE, ORANGE])):
        f = sub[sub.h == h].set_index("scheme").reindex(order)
        ax.bar(x + (j - 1.5) * 0.2, f.sr_net, width=0.2, color=c, label=f"h = {h} days")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [SCH_LABEL[o] for o in order], fontsize=8)
    ax.set_ylabel("Net Sharpe ratio of the forecast's sign")
    ax.legend(fontsize=8.5, ncol=4, loc="upper right")
    title(fig, "A Sharpe of 3 in the backtest, about zero in the holdout",
          "Random forest return forecasts traded across 27 currencies (10% vol per position, held h days, costs 1.5 bp G10 "
          "and 5 bp EM one-way). Mean over 6 origins.")
    save(fig, "fig7_promised_vs_delivered_sharpe")


if __name__ == "__main__":
    lad = pd.read_csv(RES / "ladder.csv", index_col=[0, 1, 2])
    fig1_ladder(lad)
    fig2_decomposition(pd.read_csv(RES / "decomposition.csv"))
    fig3_selection(pd.read_csv(RES / "selection.csv"))
    fig6_neff(pd.read_csv(RES / "neff_check.csv"))
    fig7_strategy(pd.read_csv(RES / "strategy.csv")) if (RES / "strategy.csv").exists() else None
    if (RES / "null_ladder.csv").exists():
        fig4_null(pd.read_csv(RES / "null_ladder.csv"))
    if (RES / "embargo_curve.csv").exists():
        fig5_embargo(pd.read_csv(RES / "embargo_curve.csv"))
