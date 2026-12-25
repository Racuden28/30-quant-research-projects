# 30 Quant Research Projects

A self-directed research programme in quantitative finance: thirty projects, from Monte Carlo and
portfolio construction to stochastic volatility, statistical arbitrage, market making and deep hedging.

Every project starts from a **research question**, not a tutorial. Each one is evaluated strictly out
of sample, compared against honest baselines, and published with its code, data pipeline, every number
in the write-up as CSV, and a section on what does *not* work.

**Website:** https://racuden28.github.io/30-quant-research-projects/ (served from `docs/`)

## Projects

| # | Project | Research question | Status |
|---|---|---|---|
| 01 | [Which Monte Carlo Tells the Truth?](01-monte-carlo-calibration/) | Do the probabilities from five standard return simulators come true out of sample, in calm and in crisis? | ✅ Published |
| 02 | [What Your Volatility Dashboard Gets Wrong](02-volatility-dashboard-audit/) | Which hidden choice in a volatility dashboard (estimator, window, √t scaling) matters out of sample? | ✅ Published |
| 03 | [Not a Volatility Filter: What the 200-Day Moving Average Actually Knows](03-moving-average-volatility/) | Is the 200-day rule just a volatility filter, or does the trend know something today's volatility does not? | ✅ Published |
| 04 | [The Smile History Would Have Charged](04-black-scholes-breakeven-smile/) | What Black–Scholes volatility, strike by strike, would have made a delta-hedged option seller break even, and where does the smile come from? | ✅ Published |
| 05 | [Where Does the Efficient Frontier Break?](05-efficient-frontier/) | When mean-variance fails out of sample, is it the expected returns or the covariances? | ✅ Published |
| 06 | [Is It Cheaper to Be Wrong?](06-var-backtesting-incentives/) | Does the Basel VaR traffic light reward banks for understating risk when tails are fat? | ✅ Published |
| 07 | [The Kelly Fraction You Cannot Know](07-kelly-estimation-risk/) | How many years of data does it take to know the Kelly bet, and what survives out of sample when you don't? | ✅ Published |
| 08 | [Do Correlations Really Go to One in a Crash?](08-correlation-crash-illusion/) | Once the bias from how crash days are picked is removed, do correlations really rise in crises, and is it crash-specific? | ✅ Published |
| 09 | [The Beta You Hedge With](09-beta-horse-race/) | Which of nine beta estimators hedges best out of sample, and does any of them rescue the CAPM security market line? | ✅ Published |
| 10 | [What on a Market Screen Is Worth Looking At?](10-market-terminal/) | Which of fourteen terminal widgets forecast returns, volatility or drawdowns out of sample, beyond realised volatility? | ✅ Published |
| 11 | [Convergence Is Not Evidence](11-pairs-trading/) | Is pairs-trading convergence evidence of mean reversion, or what a market with no mean reversion also produces? | ✅ Published |
| 12 | [The Last Trade Is the Cheapest to Skip](12-momentum-trading-costs/) | Does momentum's average break-even cost tell you how fast to trade it, or do its last trades earn far less? | ✅ Published |
| 13 | [How Long Does a Volatility Shock Last?](13-garch-shock-half-life/) | Does GARCH's α+β describe how long a volatility shock really lasts, and if not, where does its persistence come from? | ✅ Published |
| 14 | [Does the Crypto Smile Know Where Volatility Goes?](14-crypto-implied-surface/) | Is the crypto smile a forecast of how volatility moves with price? | ✅ Published |
| 15 | [When Is an American Option Worth More Than a European One?](15-american-early-exercise/) | When is an American option worth more than a European one, and can a tree tell you when to exercise? | ✅ Published |
| 16 | [The Floor Under Delta Hedging](16-delta-hedging-floor/) | How much of an option's hedging risk can rebalancing more often remove, and what removes the rest? | ✅ Published |
| 17 | [The Five-Factor Model's Holdout Exam](17-five-factor-holdout/) | Does the five-factor model's 2013 verdict survive 13 years of data that did not exist when it was chosen? | ✅ Published |
| 18 | [Three Factors Explain the Curve. They Don't Hedge It.](18-yield-curve-pca/) | Does yield-curve PCA actually hedge better than a desk's model-free bucketing out of sample? | ✅ Published |
| 19 | [The Regime You Only See Afterwards](19-hmm-regime-hindsight/) | How much of an HMM regime-timing backtest is hindsight, and what is left once only past data is used? | ✅ Published |
| 20 | [Was Risk Parity Just a Bond Bull Market?](20-risk-parity-bond-bull/) | Did risk parity beat 60/40 because of a structural premium or because of the 40-year fall in bond yields? | ✅ Published |
| 21 | [The Day After the Signal](21-backtest-engine-fills/) | Does the day you assume a trade fills change what a backtest concludes? | ✅ Published |
| 22 | [Purging Is Not the Point](22-purged-cv-leakage/) | How much of cross-validation's optimism does each fix remove, and how much is out-of-time error no fix can see? | ✅ Published |
| 23 | [The Deflated Sharpe Ratio Is Not a p-Value](23-deflated-sharpe/) | Is "DSR > 0.95" really a 5% test, and which of this portfolio's own claims survive one that is? | ✅ Published |
| 24 | [The Filter That Lets Noise Through](24-pca-stat-arb/) | Does the OU machinery in PCA stat arb find mean reversion that noise would not? | ✅ Published |
| 25 | [The Kalman Hedge Ratio Is an EWMA in Disguise](25-kalman-hedge-ratio/) | Does a Kalman-filter hedge ratio beat rolling and EWMA betas out of sample, or is it an EWMA in disguise? | ✅ Published |
| 26 | [Heston From Six Public Numbers](26-heston-public-indices/) | Can Heston be calibrated from free CBOE indices, and does it agree with itself? | ✅ Published |
| 27 | [Fallen Giants](27-merton-distance-to-default/) | How much of Merton's distance to default comes from the balance sheet rather than the stock market? | ✅ Published |
| 28 | [The Toxicity Gradient Is Mostly Mechanics](28-market-making-toxicity/) | How much of a market maker's adverse selection by quote depth is information rather than mechanics? | ✅ Published |
| 29 | [The Best Impact Forecaster Is the Worst Execution Model](29-execution-impact-model-risk/) | If you pick your impact model by how well it forecasts, what does it cost your execution? | ✅ Published |
| 30 | [Deep Hedging Outside the Simulator](30-deep-hedging-sim-to-real/) | How much of a deep hedger's edge survives on 76 years of real S&P 500 options, and what has it learned? | ✅ Published |

## Standards every project follows

1. **A falsifiable question** stated up front, and a headline answer with a number attached.
2. **Out-of-sample only.** Rolling or walk-forward estimation, no look-ahead, fixed seeds.
3. **Honest baselines.** The textbook method is always in the comparison.
4. **Proper statistics.** Formal tests with stated assumptions, and effect sizes rather than p-values alone.
5. **Limitations section.** What would change the conclusion, and what was not tested.
6. **One command to reproduce** every figure and table.
7. **Derivations, checked.** Every paper has a mathematical appendix, and the closed forms in it are tested
   numerically (`python -m pytest -q derivation_checks`).

## Repository layout

```
30-quant-research-projects/
├── README.md                  this index
├── docs/                      GitHub Pages site (one article per project)
├── derivation_checks/         numerical tests of the formulas derived in the appendices
├── 01-monte-carlo-calibration/
│   ├── README.md              the paper
│   ├── src/  tests/  data/  results/  figures/
│   └── requirements.txt  run_all.sh
└── ...
```

## License

Code: MIT. Text and figures: CC BY 4.0. Market data belongs to its providers and is used for research only.
