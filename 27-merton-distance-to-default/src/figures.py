"""Publication figures for project 27. Run after evaluate.py (reads results/*.csv only)."""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

# ---- design tokens shared with projects 01-26 ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
DD, SIG, LEV, PLA, NAIVE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#7a4fd0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def title(fig, t, sub, y=1.0):
    fig.text(0.01, y + 0.05, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.005, sub, fontsize=10, color=INK2, ha="left", va="bottom")


def fig1_star():
    """(a) Where bankrupt firms rank in the cross-section before filing; (b) the balance sheet's value by horizon."""
    firms = pd.read_csv(RES / "event_time_firms.csv")
    hp = pd.read_csv(RES / "horizon_profile.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.22})

    series = [("pct_dd_solved", "Merton distance to default (solved)", DD, "-", 2.4),
              ("pct_sigma_E", "Equity volatility alone", SIG, (0, (4, 2)), 2.0),
              ("pct_dd_placebo", "Placebo DD (debt shuffled across firms)", PLA, (0, (1, 1.5)), 2.0),
              ("pct_lev_book", "Book leverage alone", LEV, "-", 1.8)]
    ks = np.arange(1, 37)
    for col, lab, c, ls, lw in series:
        g = firms[firms.k <= 36].assign(riskier=lambda d: 100 * (1 - d[col])).groupby("k").riskier
        med = g.median().reindex(ks).clip(lower=0.1)
        a.plot(ks, med, color=c, ls=ls, lw=lw, label=lab)
        if col == "pct_dd_solved":
            q1, q3 = g.quantile(0.25).reindex(ks).clip(lower=0.1), g.quantile(0.75).reindex(ks).clip(lower=0.1)
            a.fill_between(ks, q1, q3, color=c, alpha=0.12, lw=0, label="DD, interquartile range across firms")
    a.set_yscale("log")
    a.set_ylim(60, 0.1)
    a.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    a.set_yticklabels(["0.1%", "0.3%", "1%", "3%", "10%", "30%"])
    a.set_xlim(36.5, 0.5)
    a.set_xticks([36, 30, 24, 18, 12, 6, 1])
    a.set_xlabel("Months before the Chapter 11 filing")
    a.set_ylabel("Share of the universe ranked riskier (median firm, log)")
    a.set_title(f"(a) Where the {firms.cik.nunique()} bankrupt fallen giants rank before filing", loc="left")
    a.legend(loc="upper left", fontsize=8.6, facecolor=SURFACE, framealpha=0.9, frameon=True, edgecolor=SURFACE)

    hs = sorted(hp.horizon_m.unique())
    x = np.arange(len(hs))
    gap = hp[hp.model == "balance_sheet_value_dd_minus_placebo"].set_index("horizon_m").loc[hs]
    b.bar(x, 100 * gap.auc, width=0.55, color=DD, alpha=0.85)
    b.errorbar(x, 100 * gap.auc, yerr=[100 * (gap.auc - gap.ci_lo), 100 * (gap.ci_hi - gap.auc)],
               fmt="none", ecolor=INK, elinewidth=1.1, capsize=4)
    for i, (h, r) in enumerate(gap.iterrows()):
        b.text(i, 100 * r.ci_hi + 0.35, f"+{100 * r.auc:.1f}", ha="center", fontsize=9.5, fontweight="bold")
        b.text(i, -0.9, f"{int(r.event_firms)} firms", ha="center", fontsize=8, color=MUTED)
    b.set_xticks(x)
    b.set_xticklabels([f"{h} m" for h in hs])
    b.set_xlabel("Forecast horizon")
    b.set_ylabel("AUC points: real DD minus placebo DD")
    b.set_ylim(-1.5, 14)
    b.axhline(0, color=AXIS, lw=1)
    b.set_title("(b) What the firm's own debt adds, by horizon", loc="left")
    b.text(0.02, 0.97, "Bars: AUC gain from using the firm's own default point\ninstead of a random firm's. "
           "Whiskers: 95% firm-cluster\nbootstrap interval.", transform=b.transAxes, fontsize=8.4,
           color=INK2, va="top")
    title(fig, "Distance to default is mostly a volatility signal; the balance sheet earns its keep at long horizons",
          "Every stock ever in the S&P 500, followed after it leaves the index, 2010–2025 · non-financial firms · "
          "point-in-time SEC balance sheets")
    save(fig, "fig1_star_event_time_and_horizon")


FAMILY = {
    "dd_naive": ("Naive DD (Bharath–Shumway)", "structural"),
    "dd_solved": ("Merton DD, solved", "structural"),
    "logit_dd_only": ("Logit on DD only", "structural"),
    "dd_placebo": ("Placebo DD (debt shuffled)", "placebo"),
    "sigma_E": ("Equity volatility", "market"),
    "logit_sigma_only": ("Logit: volatility only", "market"),
    "logit_market_only": ("Logit: vol + return + size", "market"),
    "lev_book": ("Book leverage", "balance"),
    "logit_balance_only": ("Logit: leverage + size", "balance"),
    "logit_same_inputs": ("Logit on DD's own inputs", "logit"),
    "logit_market_plus_dd": ("Logit: market + DD", "logit"),
}
FAMC = {"structural": DD, "placebo": PLA, "market": SIG, "balance": LEV, "logit": NAIVE}


def fig2_forest():
    m = pd.read_csv(RES / "auc_main.csv")
    m = m[m.model.isin(FAMILY)].sort_values("auc")
    s = __import__("json").loads((RES / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    y = np.arange(len(m))
    for i, r in enumerate(m.itertuples()):
        lab, fam = FAMILY[r.model]
        c = FAMC[fam]
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=2.2, alpha=0.55, solid_capstyle="round")
        ax.plot(r.auc, i, "o", color=c, ms=8, mec=SURFACE, mew=1.2)
        ax.text(1.003, i, f"{r.auc:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([FAMILY[k][0] for k in m.model])
    ax.set_xlim(0.35, 1.03)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_xlabel("Out-of-sample AUC for Chapter 11 within 12 months (dot) and 95% firm-cluster bootstrap CI")
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMC[f], label=lab) for f, lab in
               [("structural", "Structural (Merton)"), ("market", "Market data only"),
                ("balance", "Balance sheet only"), ("logit", "Logits mixing both"), ("placebo", "Placebo")]]
    ax.legend(handles=handles, loc="upper left", fontsize=8.6)
    title(fig, "Same horse race, one common sample",
          f"{s['common_first'][:7]} to {s['common_last'][:7]} · {s['common_rows']:,} firm-months · "
          f"{s['common_firms']} firms · {s['common_event_firms']} bankrupt firms · logits refit each January "
          "on past data only", y=0.99)
    save(fig, "fig2_auc_forest")


def fig3_calibration():
    c = pd.read_csv(RES / "calibration.csv")
    s = __import__("json").loads((RES / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    lim = (1e-7, 1.0)
    ax.plot(lim, lim, color=AXIS, lw=1.2, zorder=0)
    ax.text(3e-7, 6e-7, "perfect calibration", rotation=40, color=MUTED, fontsize=8.5)
    for dd, lab, col in (("dd_solved", "Merton DD, solved", DD), ("dd_naive", "Naive DD", NAIVE)):
        g = c[(c.dd == dd) & (c.events > 0) & (c.model_pd > 1e-7)]
        ax.scatter(g.model_pd, g.realised, s=12 + g.rows / 60, color=col, alpha=0.75, label=lab,
                   edgecolor=SURFACE, lw=0.8)
        ax.plot(g.model_pd, g.realised, color=col, lw=1.0, alpha=0.6)
    tail = c[(c.dd == "dd_solved") & (c.dd_bucket == "(4.0, 6.0]")]
    if len(tail) and tail.event_firms.iloc[0] == 1:
        r = tail.iloc[0]
        ax.annotate("one firm: PG&E, whose 2019 filing\nfollowed wildfire liabilities that\nno balance sheet showed",
                    (r.model_pd, r.realised), xytext=(1.3e-6, 6e-3), fontsize=8.4, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Textbook 12-month PD, N(−DD), bucket mean (log)")
    ax.set_ylabel("Realised Chapter 11 rate within 12 months (log)")
    ax.legend(loc="upper left", fontsize=9, title="Bubble area ∝ firm-months", title_fontsize=8.5)
    ax.text(0.98, 0.04, f"Expected bankruptcies (sum of PDs): solved {s['expected_defaults_solved']:.0f}, "
            f"naive {s['expected_defaults_naive']:.0f}\nRealised: {s['realised_event_firms_y12']} firms",
            transform=ax.transAxes, ha="right", fontsize=8.6, color=INK2)
    title(fig, "Ranks well, prices badly",
          "N(−DD) overstates default risk where it matters (DD < 2) and understates it in the tail", y=0.97)
    save(fig, "fig3_calibration")


def fig4_subperiods():
    f = pd.read_csv(RES / "auc_full_period.csv")
    samples = [("nonfin_2010_2018m3_full_coverage", "2010 to 2018-03\n(9 bankruptcies)"),
               ("nonfin_2018m4_2025", "2018-04 to 2025\n(6 bankruptcies)"),
               ("nonfin_2010_2025", "Full 2010–2025\n(14 bankruptcies)")]
    models = [("dd_naive", "Naive DD (drift = past return)", NAIVE), ("dd_solved", "Merton DD, solved", DD),
              ("dd_solved_drift_r12", "Merton DD, drift = past return", "#5aa0e8"),
              ("sigma_E", "Equity volatility", SIG), ("dd_placebo", "Placebo DD", PLA),
              ("dd_solved_Fdebt", "Merton DD, default point = debt only", "#c9a227"),
              ("lev_book", "Book leverage", LEV)]
    fig, ax = plt.subplots(figsize=(11, 5.0))
    w = 0.11
    for j, (m, lab, col) in enumerate(models):
        for i, (smp, _) in enumerate(samples):
            r = f[(f["sample"] == smp) & (f.model == m)].iloc[0]
            x = i + (j - (len(models) - 1) / 2) * w
            ax.plot([x, x], [r.ci_lo, r.ci_hi], color=col, lw=1.6, alpha=0.5)
            ax.plot(x, r.auc, "o", color=col, ms=6.5, mec=SURFACE, mew=1, label=lab if i == 0 else None)
    ax.set_xticks(range(len(samples)))
    ax.set_xticklabels([s[1] for s in samples])
    ax.set_ylim(0.4, 1.01)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_ylabel("AUC, Chapter 11 within 12 months (95% CI)")
    ax.legend(ncol=4, fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    title(fig, "Robustness: sub-periods and ablations",
          "Naive DD's recent edge is its momentum drift: give the solved model the same drift and the gap closes",
          y=0.97)
    save(fig, "fig4_subperiods_ablations")


if __name__ == "__main__":
    fig1_star()
    fig2_forest()
    fig3_calibration()
    fig4_subperiods()
    print("figures written to", FIG)
