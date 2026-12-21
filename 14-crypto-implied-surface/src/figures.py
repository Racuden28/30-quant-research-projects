"""Publication figures for project 14. Run after surface.py, dynamics.py, sticky.py, premium.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RES, FIG, ETF_DATE, STRESS, COINS, GAP  # noqa: E402
from panel import panel  # noqa: E402

FIG.mkdir(exist_ok=True)
# ---- design tokens shared with projects 01 and 04 ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, AMBER, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
COL = {"BTC": BLUE, "ETH": ORANGE}
NAME = {"BTC": "Bitcoin", "ETH": "Ether"}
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
    fig.text(0.01, y + 0.045, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.005, sub, fontsize=10, color=INK2, ha="left", va="bottom")


def fig1_star():
    """Left: the skew flips sign. Right: whatever its sign, vol follows the skew with R ~ 1.7."""
    R = pd.read_csv(RES / "ssr_pooled.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]
    for coin in COINS:
        d = panel(coin)
        rr = (d.rr25 * 100).rolling(7, min_periods=4).mean()
        ax.plot(rr.index, rr, color=COL[coin], lw=1.1, label=f"{NAME[coin]} 30-day 25Δ risk reversal (7-day mean)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvspan(pd.Timestamp(GAP[0]), pd.Timestamp(GAP[1]), color=GRID, alpha=0.6, lw=0)
    ax.text(pd.Timestamp(GAP[0]) + pd.Timedelta(days=20), ax.get_ylim()[0] * 0.55,
            "no option data\n(Deribit history\nnow starts 2024-11-21)", color=INK2, fontsize=8)
    ax.axvline(pd.Timestamp(ETF_DATE), color=MUTED, lw=0.8, ls="--")
    ax.text(pd.Timestamp(ETF_DATE), ax.get_ylim()[1] * 0.92, " US spot ETFs", color=MUTED, fontsize=8.5)
    ax.set_ylabel("Call vol minus put vol (vol points)")
    ax.text(0.01, 0.97, "calls dearer ↑", transform=ax.transAxes, color=INK2, fontsize=9, va="top")
    ax.text(0.01, 0.03, "puts dearer ↓", transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("A. The crypto skew changes sign", loc="left")

    ax = axes[1]
    for i, coin in enumerate(COINS):
        d = panel(coin).dropna(subset=["dsig", "x", "skew_lag"])
        # bin days by yesterday's skew; slope of dsigma on x within each bin = realised spot-vol beta
        q = pd.qcut(d.skew_lag, 8, labels=False)
        xs, ys, es = [], [], []
        for b in range(8):
            g = d[q == b]
            c = np.polyfit(g.x, g.dsig, 1)
            resid = g.dsig - np.polyval(c, g.x)
            se = np.sqrt(resid.var() / ((g.x - g.x.mean()) ** 2).sum())
            xs.append(g.skew_lag.mean()); ys.append(c[0]); es.append(1.96 * se)
        ax.errorbar(np.array(xs) + 0.004 * (i - 0.5), ys, yerr=es, fmt="o", color=COL[coin], ms=5, capsize=2,
                    lw=1, label=f"{NAME[coin]}: realised beta in each skew octile (95% CI)")
    lim = np.array(ax.get_xlim())
    r_btc = R[(R.coin == "BTC") & (R["sample"] == "all")].R_only.iloc[0]
    ax.plot(lim, 0 * lim, color=MUTED, lw=1, ls=":", label="R = 0  sticky moneyness (vol ignores spot)")
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="R = 1  sticky strike")
    ax.plot(lim, r_btc * lim, color=INK, lw=1.3, label=f"R = {r_btc:.2f}  fitted (BTC, pooled)")
    ax.set_xlim(lim)
    ax.set_xlabel("Yesterday's 30-day ATM skew  ψ = ∂σ/∂ln K")
    ax.set_ylabel("Today's ∂σ_ATM / ∂ln S  (realised)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("B. …but ATM vol moves with spot as the skew says, R ≈ 1.7", loc="left")
    title(fig, "Does the smile know where volatility goes?",
          "Deribit BTC and ETH options, daily surfaces fitted from trades, 2019–2026")
    fig.tight_layout()
    save(fig, "fig1_skew_sign_and_stickiness")


def fig2_rn_vs_physical():
    P = pd.read_csv(RES / "smile_premium.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, coin in zip(axes, COINS):
        g = P[(P.coin == coin) & (P["sample"] == "all")]
        ax.plot(g.x, g.m_imp, color=COL[coin], lw=2, label="Risk-neutral: implied σ(x) / σ_ATM")
        ax.fill_between(g.x, g.m_be_lo, g.m_be_hi, color=INK, alpha=0.1, lw=0)
        ax.plot(g.x, g.m_be, color=INK, lw=1.5, ls="--", label="Physical: break-even σ*(x) / σ_ATM (95% CI)")
        ax.axhline(1, color=MUTED, lw=0.7)
        ax.set_title(f"{NAME[coin]}  ({int(g.n.iloc[0])} start dates)", loc="left")
        ax.set_xlabel("Strike in ATM standard deviations,  x = ln(K/F) / (σ_ATM √T)")
    axes[0].set_ylabel("Volatility as a multiple of 30-day ATM implied")
    axes[0].legend(fontsize=8.5, loc="upper center")
    title(fig, "The market's smile against the smile that realised paths charged",
          "30-day options, daily delta hedge; physical smile = vol at which the average seller broke even")
    fig.tight_layout()
    save(fig, "fig2_riskneutral_vs_physical_smile")


def fig3_pnl_by_regime():
    P = pd.read_csv(RES / "smile_premium.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, coin in zip(axes, COINS):
        for s, c in [("put skew at t", BLUE), ("call skew at t", ORANGE)]:
            g = P[(P.coin == coin) & (P["sample"] == s)]
            ax.fill_between(g.x, g.pnl_lo, g.pnl_hi, color=c, alpha=0.12, lw=0)
            ax.plot(g.x, g.pnl, color=c, lw=1.8, label=f"days when the market priced a {s.split()[0]} skew (n={int(g.n.iloc[0])})")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(NAME[coin], loc="left")
        ax.set_xlabel("Strike in ATM standard deviations")
    axes[0].set_ylabel("Seller's hedged P&L, in units of vega × σ_ATM")
    axes[0].legend(fontsize=8.5, loc="lower center")
    title(fig, "Where on the smile the option seller got paid",
          "Mean delta-hedged P&L of a short 30-day option sold at the market's implied vol, 95% block-bootstrap bands")
    fig.tight_layout()
    save(fig, "fig3_seller_pnl_by_skew_regime")


def fig4_dvol():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, coin in zip(axes, COINS):
        full = panel(coin)
        full = full[full.index >= full.dvol.first_valid_index()]
        d = full.dropna(subset=["vs", "dvol"])
        ax.axvspan(pd.Timestamp(GAP[0]), pd.Timestamp(GAP[1]), color="#e9e9e4", lw=0, zorder=0)
        ax.text(pd.Timestamp(GAP[0]) + pd.Timedelta(days=20), 0.97, "no option trades\n(DVOL only)",
                transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color="#555")
        # DVOL is published through the gap; our series is left blank there (NaN breaks the line)
        ax.plot(full.index, full.dvol * 100, color=MUTED, lw=1.6, label="Deribit DVOL (published, 12:00 UTC)")
        ax.plot(full.index, full.vs * 100, color=COL[coin], lw=0.8, label="This paper: variance-swap vol of the fitted 30d smile")
        e = (d.vs - d.dvol) * 100
        ax.set_title(f"{NAME[coin]}: corr {np.corrcoef(d.vs, d.dvol)[0,1]:.3f}, median error {e.median():+.2f}, "
                     f"MAE {e.abs().mean():.2f} vol pts", loc="left", fontsize=10)
        ax.set_ylabel("Vol (%)")
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    title(fig, "Validation: the fitted surfaces reproduce Deribit's own volatility index",
          "DVOL is computed by the exchange from its live order book; ours from trades only")
    fig.tight_layout()
    save(fig, "fig4_dvol_validation")


def fig5_sticky():
    """MSE of each rule relative to sticky strike, by coin and window (all days)."""
    S = pd.read_csv(RES / "sticky_rules_tests.csv")
    S = S[S["sample"] == "all days"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    groups = [(c, w) for c in COINS for w in ["pre-gap", "post-gap"]]
    x = np.arange(len(groups))
    for j, (lab, c, key) in enumerate([("Sticky moneyness (R = 0)", MUTED, "moneyness"),
                                       ("Skew-stickiness, R estimated out of sample", INK, "ssr")]):
        vals, stars = [], []
        for coin, w in groups:
            g = S[(S.coin == coin) & (S.window == w)].set_index(["model", "vs"])
            mse_strike = g.loc[("ssr", "strike")].rmse_b ** 2
            if key == "ssr":
                r = g.loc[("ssr", "strike")]
                vals.append(r.rmse_a ** 2 / mse_strike - 1); stars.append(r.p)
            else:
                r = g.loc[("strike", "moneyness")]
                vals.append(r.rmse_b ** 2 / mse_strike - 1); stars.append(r.p)
        xx = x + (j - 0.5) * 0.36
        ax.bar(xx, np.array(vals) * 100, 0.34, color=c, label=lab)
        for xi, v, p in zip(xx, vals, stars):
            t = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            ax.text(xi, v * 100 + (0.6 if v >= 0 else -0.6), t, ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, [f"{NAME[c]}\n{'2019-04 to 2023-03' if w == 'pre-gap' else '2024-11 to 2026-11'}" for c, w in groups])
    ax.set_ylabel("MSE vs sticky strike (%)\nbelow 0 = better than sticky strike")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    title(fig, "Predicting tomorrow's smile from today's: which rule wins?",
          "Next-day SVI vol at nine strikes per expiry (7-120 days). Stars: Diebold-Mariano vs sticky strike, * 5%, ** 1%, *** 0.1% (unadjusted)")
    fig.tight_layout()
    save(fig, "fig5_sticky_rules")


def fig6_stress():
    P = pd.read_csv(RES / "smile_premium.csv")
    names = [n for n in STRESS if n in set(P["sample"])]
    fig, axes = plt.subplots(1, len(COINS), figsize=(12, 3.8), sharey=True)
    for ax, coin in zip(axes, COINS):
        for i, n in enumerate(names):
            g = P[(P.coin == coin) & (P["sample"] == n)]
            if g.empty:
                continue
            ax.plot(g.x, g.pnl, lw=1.5, color=[BLUE, ORANGE, GREEN, PINK, AMBER][i % 5], label=n)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(NAME[coin], loc="left")
        ax.set_xlabel("Strike in ATM standard deviations")
    axes[0].set_ylabel("Seller's hedged P&L (vega × σ_ATM)")
    axes[0].legend(fontsize=7.5)
    title(fig, "Stress windows: which wing the crash hit", "Options started inside each window, held 30 days")
    fig.tight_layout()
    save(fig, "fig6_stress_windows")


if __name__ == "__main__":
    fig1_star(); fig2_rn_vs_physical(); fig3_pnl_by_regime(); fig4_dvol(); fig5_sticky(); fig6_stress()
    print("figures done")
