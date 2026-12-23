"""Write the result tables into README.md between <!--T:name--> ... <!--/T:name--> markers, so every
number in the paper's tables comes straight from results/*.csv. Run after analysis.py."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import PAIR_LABEL, PAIRS, RES, ROOT


def f(x, d=2):
    return "–" if pd.isna(x) else f"{x:,.{d}f}".replace("-", "−")


def ci(e, lo, hi, d=2):
    return f"{f(e, d)} [{f(lo, d)}, {f(hi, d)}]"


def p_(p):
    if pd.isna(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pairs_in(df):
    return [p for p in PAIRS if p in set(df.pair)]


def t_sample():
    s = pd.read_csv(RES / "sample_summary.csv")
    g = pd.read_csv(RES / "gamma_choice.csv").set_index("pair")
    rows = ["| Pair | Regular days | Stress days | Median tick (bps) | Median spread proxy (bps) | Trades per session | Active seconds | Daily RV (bps) | γ (burn-in) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for p in pairs_in(s):
        r = s[(s.pair == p) & (~s.full)].iloc[0]
        st = s[(s.pair == p) & (s.full)]
        rows.append(f"| {PAIR_LABEL[p]} | {int(r.days)} | {int(st.days.iloc[0]) if len(st) else 0} | {f(r.tick_bps_median)} | "
                    f"{f(r.spread_bps_median)} | {r.trades_median:,.0f} | {r.active_sec_median:.0%} | {f(r.rv_day_bps_median, 0)} | "
                    f"{g.loc[p, 'gamma']:g} |")
    return "\n".join(rows)


def t_hyp():
    h = pd.read_csv(RES / "hypotheses.csv")
    name = {"H1": "H1 slope of AS on depth (bps/bp)", "H2": "H2 post-fill drift, real (bps/fill)",
            "H2-null": "H2 post-fill drift, null world", "H3": "H3 GLFT gross P&L per fill (bps)",
            "H4": "H4 TA − GLFT, fee 0 (bps of a lot/session)", "H5": "H5 best strategy at 10-bp fee (bps/session)",
            "H6": "H6 stress − regular, AS/σ at a 1σ quote", "H6r": "H6 robustness: at a 0.5σ quote"}
    ps = pairs_in(h)
    rows = ["| | " + " | ".join(PAIR_LABEL[p] for p in ps) + " |", "|---|" + "---|" * len(ps)]
    for k in ["H1", "H2", "H2-null", "H3", "H4", "H5", "H6", "H6r"]:
        cells = []
        for p in ps:
            z = h[(h.h == k) & (h.pair == p)]
            if z.empty:
                cells.append("–")
                continue
            z = z.iloc[0]
            extra = ""
            if k == "H5":
                extra = " " + z.stat.split("(")[-1].rstrip(")")
            if k.startswith("H6"):
                extra = f" (n={int(z.n_stress)})<br>two-sided p {p_(z.p_two)}"
                cells.append(f"{ci(z.est, z.lo, z.hi)}{extra}")
                continue
            cells.append(f"{ci(z.est, z.lo, z.hi)}{extra}<br>p<sub>Holm</sub> {p_(z.p_holm)}")
        rows.append(f"| {name[k]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def t_toll():
    e = pd.read_csv(RES / "excess_summary.csv")
    t = pd.read_csv(RES / "gradient_table.csv")
    x = pd.read_csv(RES / "excess_table.csv")
    rows = ["| Pair | AS per fill at 1-bp quote (bps) | of which information toll | Toll, depths ≤ 4 bps (bps/fill) | Slope of toll on half-spread (bps/bp) | p<sub>Holm</sub> (slope) |",
            "|---|---|---|---|---|---|"]
    for p in pairs_in(e):
        r = e[e.pair == p].iloc[0]
        a = t[(t.pair == p) & (t.depth == 1.0)].iloc[0]
        xx = x[(x.pair == p) & (x.depth == 1.0)]
        share = xx.excess.iloc[0] / a.adverse if len(xx) else np.nan
        rows.append(f"| {PAIR_LABEL[p]} | {f(a.adverse)} | {share:.0%} | {ci(r.toll, r.toll_lo, r.toll_hi)} | "
                    f"{ci(r.slope, r.slope_lo, r.slope_hi, 3)} | {p_(r.p_slope_holm)} |")
    return "\n".join(rows)


def t_strat():
    s = pd.read_csv(RES / "strategy_summary.csv")
    rows = ["| Pair | Fee (bps) | FIX | GLFT | TA | GLFT fills/day | TA fills/day | GLFT gross edge: half-spread − AS (bps/fill) |",
            "|---|---|---|---|---|---|---|---|"]
    for p in pairs_in(s):
        for fee in (0.0, 10.0):
            z = s[(s.pair == p) & (s.fee == fee)].set_index("strategy")
            c = [ci(z.loc[k, "mean_pnl"], z.loc[k, "lo"], z.loc[k, "hi"], 0) for k in ("FIX", "GLFT", "TA")]
            gl = z.loc["GLFT"]
            rows.append(f"| {PAIR_LABEL[p]} | {fee:g} | " + " | ".join(c) +
                        f" | {gl.fills_per_day:,.0f} | {z.loc['TA', 'fills_per_day']:,.0f} | {f(gl.hs_per_fill - gl.adverse_per_fill)} |")
    return "\n".join(rows)


def t_abl():
    s = pd.read_csv(RES / "strategy_summary.csv")
    var = [("GLFT", 0.0, "GLFT (baseline)"), ("GLFT-ns", 0.0, "no inventory skew"), ("GLFT|L1", 0.0, "quotes 1 s stale"),
           ("GLFT|L5", 0.0, "quotes 5 s stale"), ("GLFT|touch", 0.0, "touch fill rule"),
           ("GLFT|feeblind", 10.0, "fee-blind at 10-bp fee"), ("TA", 0.0, "TA (baseline)"), ("TA-ns", 0.0, "TA, no skew"),
           ("TA|L1", 0.0, "TA, 1 s stale"), ("TA|touch", 0.0, "TA, touch fill rule")]
    ps = pairs_in(s)
    rows = ["| Variant | " + " | ".join(PAIR_LABEL[p] for p in ps) + " |", "|---|" + "---|" * len(ps)]
    for st, fee, lab in var:
        cells = []
        for p in ps:
            z = s[(s.pair == p) & (s.strategy == st) & (s.fee == fee)]
            cells.append("–" if z.empty else ci(z.mean_pnl.iloc[0], z.lo.iloc[0], z.hi.iloc[0], 0))
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def t_tests():
    t = pd.read_csv(RES / "strategy_tests.csv")
    rows = ["| Comparison | Fee | " + " | ".join(PAIR_LABEL[p] for p in pairs_in(t)) + " |",
            "|---|---|" + "---|" * len(pairs_in(t))]
    for (a, b, fee), z in t.groupby(["a", "b", "fee"], sort=False):
        z = z.set_index("pair")
        cells = [f"{f(z.loc[p, 'diff'], 0)} (win {z.loc[p, 'win_rate']:.0%})" for p in pairs_in(t)]
        rows.append(f"| {a} − {b} | {fee:g} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def t_stress():
    z = pd.read_csv(RES / "fig_stress_days.csv")
    rows = ["| Pair | Regular days: median AS/σ | Stress days: median AS/σ | Stress days below the regular median |",
            "|---|---|---|---|"]
    for p in pairs_in(z):
        q = z[z.pair == p]
        r, s = q[~q.full].adv_over_sig.dropna(), q[q.full].adv_over_sig.dropna()
        rows.append(f"| {PAIR_LABEL[p]} | {f(r.median())} | {f(s.median())} | {(s < r.median()).sum()} of {len(s)} |")
    return "\n".join(rows)


TABLES = dict(sample=t_sample, hyp=t_hyp, toll=t_toll, strat=t_strat, abl=t_abl, tests=t_tests, stress=t_stress)


def main():
    path = ROOT / "README.md"
    txt = path.read_text()
    for k, fn in TABLES.items():
        pat = re.compile(rf"(<!--T:{k}-->\n)(?:.*?\n)?(<!--/T:{k}-->)", re.S)
        if pat.search(txt):
            body = fn()
            txt = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), txt)
    path.write_text(txt)
    print("tables written")


if __name__ == "__main__":
    main()
