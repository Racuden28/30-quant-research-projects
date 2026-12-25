"""
Build the GitHub Pages site in docs/ from the project READMEs.

    python docs/build.py

* docs/index.html                      programme landing page (all 30 projects)
* docs/<project>/index.html            one article per published project, rendered from its README.md
* docs/assets/katex/                   KaTeX 0.16.11 (MIT), self-hosted, renders the LaTeX
* docs/<project>/figures/*.png         copied from the project folder

Requires: pip install markdown
"""
from __future__ import annotations

import re
import shutil
from html import escape
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/Racuden28/30-quant-research-projects"  # edit once

PROJECTS = [
    # (number, folder or None, title, one-line question)
    (1, "01-monte-carlo-calibration", "Which Monte Carlo Tells the Truth?",
     "Five return simulators, 112,626 out-of-sample forecasts, seven asset classes: whose probabilities come true in calm and in crisis?"),
    (2, "02-volatility-dashboard-audit", "What Your Volatility Dashboard Gets Wrong",
     "120 versions of the textbook volatility number on SPY and nine sector ETFs: which hidden dashboard choice actually matters out of sample?"), (3, "03-moving-average-volatility", "Not a Volatility Filter: What the 200-Day Moving Average Actually Knows",
     "Is the 200-day rule just a volatility filter, or does the trend know something today's volatility does not?"),
    (4, "04-black-scholes-breakeven-smile", "The Smile History Would Have Charged",
     "At what volatility would a daily delta-hedged option seller have broken even, strike by strike, on seven ETFs from 2007 to 2026?"), (5, "05-efficient-frontier", "Where Does the Efficient Frontier Break?",
     "When mean-variance fails out of sample, is it the expected returns or the covariances? A clairvoyance experiment on 12 and 49 industries and 19 stocks."),
    (6, "06-var-backtesting-incentives", "Is It Cheaper to Be Wrong?",
     "Does the Basel traffic light reward understating VaR? Closed form, Monte Carlo and 216,552 out-of-sample forecasts: with fat tails, yes."), (7, "07-kelly-estimation-risk", "The Kelly Fraction You Cannot Know",
     "With 20 years of data, can you even know the sign of the Kelly bet, and what should you size by instead?"),
    (8, "08-correlation-crash-illusion", "Do Correlations Really Go to One in a Crash?",
     "Once the bias from how crash days are picked is removed, do correlations really rise in crises, and is it crash-specific?"), (9, "09-beta-horse-race", "The Beta You Hedge With",
     "Nine beta estimators, 49 industries, 1929–2026, scored by hedge loss: which beta should you hedge with, and over what horizon?"),
    (10, "10-market-terminal", "What on a Market Screen Is Worth Looking At?",
     "Fourteen terminal widgets, seven ETFs and 122 years of S&P 500: which numbers on a market screen forecast anything out of sample?"), (11, "11-pairs-trading", "Convergence Is Not Evidence",
     "Is pairs-trading convergence evidence of mean reversion, or what a market with no mean reversion also produces?"),
    (12, "12-momentum-trading-costs", "The Last Trade Is the Cheapest to Skip",
     "Does momentum's average break-even cost tell you how fast to trade it, or do its last trades earn far less?"), (13, "13-garch-shock-half-life", "How Long Does a Volatility Shock Last?",
     "Does GARCH's α+β describe how long a volatility shock really lasts, and if not, where does its persistence come from?"),
    (14, "14-crypto-implied-surface", "Does the Crypto Smile Know Where Volatility Goes?",
     "Is the crypto smile a forecast of how volatility moves with price?"), (15, "15-american-early-exercise", "When Is an American Option Worth More Than a European One?",
     "When is an American option worth more than a European one, and can a tree tell you when to exercise?"),
    (16, "16-delta-hedging-floor", "The Floor Under Delta Hedging",
     "How much of an option's hedging risk can rebalancing more often remove, and what removes the rest?"), (17, "17-five-factor-holdout", "The Five-Factor Model's Holdout Exam",
     "Does the five-factor model's 2013 verdict survive 13 years of data that did not exist when it was chosen?"),
    (18, "18-yield-curve-pca", "Three Factors Explain the Curve. They Don't Hedge It.",
     "Does yield-curve PCA actually hedge better than a desk's model-free bucketing out of sample?"), (19, "19-hmm-regime-hindsight", "The Regime You Only See Afterwards",
     "How much of an HMM regime-timing backtest is hindsight, and what is left once only past data is used?"),
    (20, "20-risk-parity-bond-bull", "Was Risk Parity Just a Bond Bull Market?",
     "Did risk parity beat 60/40 because of a structural premium or because of the 40-year fall in bond yields?"), (21, "21-backtest-engine-fills", "The Day After the Signal",
     "Does the day you assume a trade fills change what a backtest concludes?"),
    (22, "22-purged-cv-leakage", "Purging Is Not the Point",
     "How much of cross-validation's optimism does each fix remove, and how much is out-of-time error no fix can see?"), (23, "23-deflated-sharpe", "The Deflated Sharpe Ratio Is Not a p-Value",
     "Is \"DSR > 0.95\" really a 5% test, and which of this portfolio's own claims survive one that is?"),
    (24, "24-pca-stat-arb", "The Filter That Lets Noise Through",
     "Does the OU machinery in PCA stat arb find mean reversion that noise would not?"), (25, "25-kalman-hedge-ratio", "The Kalman Hedge Ratio Is an EWMA in Disguise",
     "Does a Kalman-filter hedge ratio beat rolling and EWMA betas out of sample, or is it an EWMA in disguise?"),
    (26, "26-heston-public-indices", "Heston From Six Public Numbers",
     "Can Heston be calibrated from free CBOE indices, and does it agree with itself?"), (27, "27-merton-distance-to-default", "Fallen Giants",
     "How much of Merton's distance to default comes from the balance sheet rather than the stock market?"),
    (28, "28-market-making-toxicity", "The Toxicity Gradient Is Mostly Mechanics",
     "How much of a market maker's adverse selection by quote depth is information rather than mechanics?"), (29, "29-execution-impact-model-risk", "The Best Impact Forecaster Is the Worst Execution Model",
     "If you pick your impact model by how well it forecasts, what does it cost your execution?"),
    (30, "30-deep-hedging-sim-to-real", "Deep Hedging Outside the Simulator",
     "How much of a deep hedger's edge survives on 76 years of real S&P 500 options, and what has it learned?"),
]
# extra folders inside a project that the site serves as-is (e.g. an interactive page)
STATIC_DIRS = ("terminal", "dashboard")
TIERS = {range(1, 11): "Foundations", range(11, 21): "Intermediate", range(21, 31): "Advanced"}

CSS = """
:root{
  /* Layout: single reading column (~68ch) with full-bleed figures; landing = tiered index of 30 rows */
  --bg:#f6f7f9; --surface:#ffffff; --fg:#12151a; --fg2:#4a5160; --muted:#7a8291; --rule:#dde1e7;
  --accent:#1c5cab; --accent-soft:#e3edf9; --figure:#fcfcfb; --code:#eef1f5;
  --display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0f1216; --surface:#161a20; --fg:#e6e8ec; --fg2:#b4bac5; --muted:#8a92a0; --rule:#2a303a;
  --accent:#6da7ec; --accent-soft:#16263b; --figure:#fcfcfb; --code:#1c2129; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f1216; --surface:#161a20; --fg:#e6e8ec; --fg2:#b4bac5; --muted:#8a92a0; --rule:#2a303a;
  --accent:#6da7ec; --accent-soft:#16263b; --figure:#fcfcfb; --code:#1c2129; color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 var(--body);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:46rem;margin:0 auto;padding-block:2.5rem 4rem}
.wide{max-width:64rem}
a{color:var(--accent);text-underline-offset:2px}
a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
h1,h2,h3{font-family:var(--display);line-height:1.15;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(2rem,5vw,3rem);margin:.2rem 0 .6rem;font-weight:700}
h2{font-size:1.55rem;margin:2.8rem 0 .8rem;padding-top:1.2rem;border-top:1px solid var(--rule);font-weight:700}
h3{font-size:1.15rem;margin:2rem 0 .5rem;font-weight:600}
p,li{color:var(--fg)}
.eyebrow{font:500 .75rem/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.lede{font-size:1.15rem;color:var(--fg2)}
nav.top{display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;
  font:500 .8rem var(--mono);color:var(--muted);padding-bottom:1rem;border-bottom:1px solid var(--rule)}
nav.top a{text-decoration:none}
img{max-width:100%;height:auto;display:block;margin:1.5rem auto;background:var(--figure);
  border:1px solid var(--rule);border-radius:6px;padding:.5rem}
.math.display{display:block;overflow-x:auto;overflow-y:hidden;margin:1.2rem 0;padding:.2rem 0}
.table-scroll{overflow-x:auto;margin:1.2rem 0}
table{border-collapse:collapse;font-size:.86rem;min-width:100%}
th,td{padding:.45rem .65rem;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--fg2);background:var(--surface)}
td{font-variant-numeric:tabular-nums}
code{font:.85em var(--mono);background:var(--code);padding:.1em .35em;border-radius:3px}
pre{background:var(--code);padding:1rem;border-radius:6px;overflow-x:auto;font-size:.82rem;line-height:1.5}
pre code{background:none;padding:0}
blockquote{margin:1rem 0;padding:.2rem 1rem;border-left:3px solid var(--accent);color:var(--fg2)}
hr{border:0;border-top:1px solid var(--rule);margin:2rem 0}
hr + h2{border-top:0;padding-top:0;margin-top:1rem}
footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--rule);font-size:.85rem;color:var(--muted)}
/* landing */
.hero{padding-block:2rem 1rem}
.tier{margin-top:2.5rem}
.tier h2{border:0;padding:0;margin:0 0 .8rem;font-size:1rem;font-family:var(--mono);font-weight:500;
  letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.rows{display:grid;gap:0;border-top:1px solid var(--rule)}
.row{display:grid;grid-template-columns:3.2rem minmax(0,1fr) auto;gap:1rem;align-items:baseline;
  padding:.85rem 0;border-bottom:1px solid var(--rule);text-decoration:none;color:inherit}
.row .n{font:600 1rem var(--mono);color:var(--muted);font-variant-numeric:tabular-nums}
.row .t{font-weight:600;min-width:0}
.row .q{display:block;font-weight:400;color:var(--fg2);font-size:.92rem;margin-top:.2rem}
.row .s{font:500 .72rem var(--mono);text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
a.row:hover .t{color:var(--accent)}
a.row .s{color:var(--accent);background:var(--accent-soft);padding:.2rem .45rem;border-radius:3px}
.principles{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));gap:1rem 2rem;margin-top:1rem}
.principles div{font-size:.92rem;color:var(--fg2)}
.principles b{display:block;color:var(--fg);font-family:var(--display);font-size:1rem}
@media (max-width:480px){.row{grid-template-columns:2.4rem minmax(0,1fr)}.row .s{grid-column:2}}
"""

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600'
         '&family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:ital,wght@0,400;0,600;1,400'
         '&display=swap">')


# --- LaTeX -----------------------------------------------------------------------------------------
# GitHub renders $...$ and $$...$$ in the READMEs by itself. The site uses a self-hosted KaTeX.
# Math is taken out before Markdown runs, so that underscores and asterisks inside it survive.
MATH = re.compile(
    r"(?P<code>^```.*?^```|`[^`\n]+`)"                               # code is left alone
    r"|\$\$(?P<block>.+?)\$\$"                                       # display math
    r"|(?<![\w$\\])\$(?=\S)(?P<inline>(?:\\.|[^$\\\n]|\n(?!\n))+?)(?<=\S)\$(?![\w$])",  # inline; "$1 long, $1 short" is not math
    re.S | re.M)
KATEX_HEAD = '<link rel="stylesheet" href="../assets/katex/katex.min.css">\n'
KATEX_RUN = """<script src="../assets/katex/katex.min.js"></script>
<script>document.querySelectorAll(".math").forEach(function(e){
katex.render(e.textContent,e,{displayMode:e.classList.contains("display"),throwOnError:false})})</script>"""


def protect_math(src: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def take(m: re.Match) -> str:
        if m.group("code"):
            return m.group(0)
        tag, cls, tex = ("div", "math display", m.group("block")) if m.group("block") else \
                        ("span", "math", m.group("inline"))
        found.append(f'<{tag} class="{cls}">{escape(tex.strip(), quote=False)}</{tag}>')
        return f"MATHTOKEN{len(found) - 1}X"
    return MATH.sub(take, src), found


def restore_math(html: str, found: list[str]) -> str:
    html = re.sub(r"<p>\s*MATHTOKEN(\d+)X\s*</p>", lambda m: found[int(m.group(1))], html)
    return re.sub(r"MATHTOKEN(\d+)X", lambda m: found[int(m.group(1))], html)


def page(title: str, body: str, description: str, standalone: bool = True) -> str:
    head = (f"<title>{escape(title)}</title>\n"
            '<meta name="claude:viewport-fit-sides" content="cover">\n'
            f'<meta name="description" content="{escape(description)}">\n{FONTS}\n<style>{CSS}</style>\n')
    if not standalone:  # fragment form (no document skeleton)
        return head + body
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            f"{head}</head>\n<body>\n{body}\n</body>\n</html>\n")


def rewrite_links(src: str, folder: str) -> str:
    """Point relative Markdown links that the site does not serve to the file on GitHub.

    Served on the site: figures/, the STATIC_DIRS, and ../NN-slug/ project folders (other articles).
    Everything else relative (PREREGISTRATION.md, results/*.csv, src/...) goes to the repository.
    """
    def fix(m: re.Match) -> str:
        bang, text, target = m.group(1), m.group(2), m.group(3)
        if bang or re.match(r"^(https?:|mailto:|#|/)", target):
            return m.group(0)
        if target.startswith("figures/") or target.split("/")[0] in STATIC_DIRS:
            return m.group(0)
        if target in ("../", "./") or re.match(r"^\.\./\d\d-[^/]+/?$", target):  # site home or another article
            return m.group(0)
        path = target[3:] if target.startswith("../") else f"{folder}/{target}"
        kind = "tree" if path.endswith("/") else "blob"
        return f"[{text}]({REPO_URL}/{kind}/main/{path})"
    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", fix, src)


def render_article(folder: str, standalone: bool = True, home_href: str = "../") -> tuple[str, str]:
    src = (ROOT / folder / "README.md").read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", src, re.M).group(1).strip()
    src = re.sub(r"^# .+\n", "", src, count=1, flags=re.M)
    src = src.replace("](../README.md)", f"]({home_href})")
    src = rewrite_links(src, folder)
    src, math = protect_math(src)
    html = restore_math(markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists"]), math)
    html = re.sub(r"<table>", '<div class="table-scroll"><table>', html)
    html = html.replace("</table>", "</table></div>")
    html = re.sub(r'<img alt="([^"]*)" src="([^"]+)"', r'<img alt="\1" loading="lazy" src="\2"', html)
    num = int(folder[:2])
    body = (f'<div class="wrap">\n<nav class="top"><a href="{home_href}">← 30 Quant Research Projects</a>'
            f'<span>Project {num:02d} / 30</span></nav>\n'
            f'<p class="eyebrow" style="margin-top:2rem">Working paper · Project {num:02d}</p>\n'
            f"<h1>{escape(title)}</h1>\n{html}\n"
            f'<footer>Code, data and every number in this article: '
            f'<a href="{REPO_URL}/tree/main/{folder}">{folder} on GitHub</a>.</footer>\n</div>')
    if math:
        body = KATEX_HEAD + body + KATEX_RUN
    desc = next(d for n, f, t, d in PROJECTS if f == folder)
    return page(title, body, desc, standalone), title


def render_index() -> str:
    tiers = []
    for rng, label in TIERS.items():
        rows = []
        for n, folder, title, q in PROJECTS:
            if n not in rng:
                continue
            if folder:
                rows.append(f'<a class="row" href="{folder}/"><span class="n">{n:02d}</span>'
                            f'<span class="t">{escape(title)}<span class="q">{escape(q)}</span></span>'
                            f'<span class="s">Read</span></a>')
            else:
                rows.append(f'<div class="row"><span class="n">{n:02d}</span><span class="t">{escape(title)}</span>'
                            f'<span class="s">Planned</span></div>')
        tiers.append(f'<section class="tier"><h2>{label} · {rng.start:02d}–{rng.stop - 1:02d}</h2>'
                     f'<div class="rows">{"".join(rows)}</div></section>')
    done = sum(1 for p in PROJECTS if p[1])
    body = f"""<div class="wrap wide">
<header class="hero">
<p class="eyebrow">Self-directed research programme · {done} of 30 published</p>
<h1>30 Quant Research Projects</h1>
<p class="lede">Thirty questions in quantitative finance, from Monte Carlo and portfolio construction to
stochastic volatility, statistical arbitrage, market making and deep hedging. Each one is answered out of
sample, against honest baselines, with reproducible code and a section on what does not work.</p>
<div class="principles">
<div><b>A question, not a tutorial</b>Every project states a falsifiable question and answers it with a number.</div>
<div><b>Out of sample only</b>Rolling or walk-forward estimation, no look-ahead, fixed seeds.</div>
<div><b>Proper statistics</b>Formal tests, effect sizes and the textbook baseline in every comparison.</div>
<div><b>One command to reproduce</b>Every table and figure rebuilds from the repository.</div>
</div>
</header>
{"".join(tiers)}
<footer>Source: <a href="{REPO_URL}">{REPO_URL.split("github.com/")[1]}</a>. Not investment advice.</footer>
</div>"""
    return page("30 Quant Research Projects", body,
                "A self-directed programme of 30 out-of-sample research projects in quantitative finance.")


def main():
    (DOCS / "index.html").write_text(render_index(), encoding="utf-8")
    for n, folder, *_ in PROJECTS:
        if not folder:
            continue
        out = DOCS / folder
        out.mkdir(parents=True, exist_ok=True)
        html, _ = render_article(folder)
        (out / "index.html").write_text(html, encoding="utf-8")
        if (out / "figures").exists():
            shutil.rmtree(out / "figures")
        shutil.copytree(ROOT / folder / "figures", out / "figures")
        for d in STATIC_DIRS:
            if (ROOT / folder / d).is_dir():
                if (out / d).exists():
                    shutil.rmtree(out / d)
                shutil.copytree(ROOT / folder / d, out / d)
    (DOCS / ".nojekyll").write_text("")
    print("site built in", DOCS)


if __name__ == "__main__":
    main()
