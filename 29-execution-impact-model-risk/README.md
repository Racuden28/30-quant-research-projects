# The Best Impact Forecaster Is the Worst Execution Model

**Impact-model risk in optimal execution, tested out of sample on Binance minute order flow (2018–2026)**

Project 29 of *30 Quant Research Projects*. Code, data, results and figures in this folder; one command (`./run_all.sh`) reproduces every number below.

![Star chart](figures/fig1_star_forecast_vs_trade.png)

## Abstract

Optimal-execution schedules are only as good as the price-impact model they are optimised against, yet practitioners usually pick that model by how well it *fits* or *forecasts* prices. I test whether that choice rule is safe. On a walk-forward panel of 1-minute Binance spot data for six coins (BTC, ETH, XRP, LTC, LINK, DOGE; 3,029 sampled days, 2,618 coin-days in 44 coin-years of out-of-sample tests from 2019 to October 2026, plus six stress windows), I fit seven propagator models of signed taker flow, from Kyle's permanent impact to a concave power-law propagator, and use each one both to forecast returns and to schedule a 15-, 60- or 240-minute order. The concave model is the best forecaster at one minute (out-of-sample R² +6.6 points over the linear power law, 95% CI [5.8, 7.4], better in 44 of 44 coin-years), but its edge disappears by 60 minutes (−1.2 [−2.5, 0.0]) while impact *decay* becomes what matters (+5.2 [2.4, 8.3]). Used for trading, the concave model is the worst choice: its fitted kernels break Gatheral's no-dynamic-arbitrage condition δ+β ≥ 1 in 82% of test-year fits, its "optimal" schedule is close to one block trade, and it costs 39–46% more impact than the best schedule under the three decaying linear models (and 12% more even under Almgren-Chriss), while TWAP is within 0–2.1%. The robust (minimax-regret) schedule does not rescue it out of sample (worst-case regret 68% vs 47%). The gain from optimising against the right linear model is real but tiny: 1.2% [0.7%, 1.5%] of impact, about 0.15 bps on a 12.8 bps order, next to a 10 bps exchange fee. In crashes, the linear model sees impact per unit of volatility rise 2.9–3.5× (COVID, May 2021, October 2025), while the concave model reads the October 2025 liquidations as an 8× *improvement* in liquidity. **Forecast with curvature, trade with a linear decaying kernel, and treat model choice as a risk.**

## 1. Question and hypotheses

The literature has two largely separate threads. One estimates impact: the propagator of Bouchaud et al. (2004), concave "square-root" impact of metaorders (Tóth et al. 2011; Donier and Bonart 2015 for Bitcoin; [project 12](../12-momentum-trading-costs/) in this portfolio), and the crossover from concave to linear aggregate impact as the time scale grows (Patzelt and Bouchaud 2018). The other optimises schedules given a model: Almgren and Chriss (2000), Obizhaeva and Wang (2013), Alfonsi, Schied and Slynko (2012), Gatheral (2010), Curato, Gatheral and Lillo (2017). Papers in the second thread rarely ask what happens when the schedule is optimised against one model and the world follows another, and papers in the first rarely ask whether the best-fitting model is a usable cost model.

**Question.** If you choose your impact model by out-of-sample forecasting accuracy, how much does the resulting execution schedule cost you when another plausible model is true, and does a robust schedule fix it?

Pre-registered hypotheses (design fixed in November 2026 before the data were downloaded; deviations in §9):

| | Hypothesis | Test |
|---|---|---|
| H1a | Temporary impact exists: Almgren-Chriss (AC) beats permanent-only (PERM) | Δ OOS R², day-level block bootstrap, Holm across coins |
| H1 | Impact decays: power-law propagator (POW) beats AC | same |
| H1b | Decay is slower than exponential: POW beats EXP | same |
| H1c | A free 241-lag kernel (NP) beats POW (POW is misspecified) | same |
| H2 | Impact is concave in flow: NLPOW beats POW | same, and by horizon |
| H3 | Concavity is in liquidity time: NLPOWLT beats NLPOW | same |
| H4 | Among linear models, schedule regret from model error is small (< 5% of impact); misjudging curvature costs much more | regret matrix with cluster-bootstrap CIs |
| H5 | A minimax-regret schedule over all models cuts worst-case regret out of sample | worst-case regret, train-year design |

## 2. Data

**Source.** Binance public archive (`data.binance.vision`), spot 1-minute klines (close, quote volume, taker-buy quote volume, high, low, trade count) and daily klines, USDT pairs. Binance blocks cloud machines, so the archive was read in a normal browser tab (`src/fetch_binance_browser.js`); see *Reproducibility*.

**Universe.** BTC, ETH (deep), XRP, DOGE (retail-heavy, mid depth), LTC, LINK (thin: median ADV 38–48 M$, 3–9% zero-volume minutes). The spread of liquidity is the point: a schedule rule must work in a thin book too. [Project 28](../28-market-making-toxicity/) (market making) uses the same exchange's trade tape (aggTrades), not this minute sample; no other project uses this sample.

**Sample.** Every UTC day whose index since 1970-01-01 is divisible by 6 (the weekday rotates), from 2018-01-01 (or listing + 1 day) to 2026-10-28, plus every day of six stress windows, flagged and excluded from the walk-forward panel:

| Window | Dates | Event |
|---|---|---|
| COVID crash | 2020-03-09 to 03-20 | cross-asset liquidity crisis |
| May-2021 crash | 2021-05-17 to 05-24 | China mining ban, leverage flush |
| Terra/LUNA | 2022-05-07 to 05-16 | algorithmic stablecoin collapse |
| FTX | 2022-11-06 to 11-14 | exchange failure |
| Yen carry unwind | 2024-08-02 to 08-07 | cross-asset deleveraging |
| Oct-2025 liquidations | 2025-10-09 to 10-13 | record perpetual-futures liquidations |

2008 is not available (Bitcoin did not trade); 2020 and 2022 are covered three times over.

**Data checks** (`results/data_checks.csv`): 442–534 usable regular days per coin (3,029 in all; 2,618 coin-days fall in test years), 41 stress days each, missing minutes 0.05%, last day 2026-10-28. Days without an ex-ante ADV or σ (the first 30 days of each coin) are dropped; missing minutes are excluded from the targets.

| Coin | Usable days | Median ADV (M$) | Median daily σ (bps) | Zero-volume minutes |
|---|---|---|---|---|
| BTC | 534 | 1,544 | 288 | 0.02% |
| ETH | 534 | 758 | 386 | 0.02% |
| XRP | 514 | 165 | 389 | 0.14% |
| LTC | 534 | 38 | 419 | 0.37% |
| LINK | 471 | 48 | 460 | 3.3% |
| DOGE | 442 | 99 | 415 | 9.2% |

## 3. Model

For coin *i*, UTC day *d*, minute *t* = 0…1439, with information set 𝓕_{d−1} (everything up to the end of day *d*−1):

* σ_d: EWMA (λ = 0.94) daily volatility of daily log returns up to *d*−1, in bps (𝓕_{d−1}-measurable).
* ADV_d: mean daily quote volume over days *d*−30…*d*−1.
* y_t = 10⁴ log(P_t / P_{t−1}) / σ_d: the minute return in units of ex-ante daily σ.
* x_t = (2·TBQ_t − QV_t) / ADV_d: signed taker flow (buyer-initiated minus seller-initiated quote volume) as a fraction of ADV.
* w_t: ex-ante intraday volume intensity (training-year mean profile, 31-minute smoothing, day-of-week factor), mean 1.
* z_t = f_δ(x_t / w_t^γ), with f_δ(u) = sign(u)|u|^δ.

Every model is a propagator

  y_t = Σ_{τ=0}^{L} g(τ) z_{t−τ} + e_t,  K(τ) = Σ_{s≤τ} g(s), L = 240 minutes,

so K(τ) is the price response τ minutes after one unit of transformed flow:

| Model | K(τ) | δ | γ | Free shape |
|---|---|---|---|---|
| PERM (Kyle) | λ | 1 | 0 | – |
| AC (Almgren-Chriss) | λ + η·1{τ=0} | 1 | 0 | – |
| EXP (Obizhaeva-Wang) | λ + A e^{−τ/τ₀} | 1 | 0 | τ₀ |
| POW (Bouchaud / Gatheral) | λ + A (1+τ/τ₀)^{−β} | 1 | 0 | τ₀, β |
| NLPOW | as POW | free | 0 | τ₀, β, δ |
| NLPOWLT | as POW | free | free | τ₀, β, δ, γ |
| NP | free g(0…240) | 1 | 0 | 241 lags |

**Estimation.** Amplitudes (λ, η, A) enter linearly and are profiled out by OLS; shape parameters are found by Nelder-Mead on the profiled residual sum of squares (bounds τ₀ ∈ [0.05, 500], β ∈ [0.01, 3], δ ∈ [0.1, 1.5], γ ∈ [−1, 2]), started from a grid. Flow is winsorised at the 99.99% training quantile. Convolutions run within a day only (sampled days are not consecutive), so the first 240 minutes of each day use truncated history and are scored only from minute 240 on.

**Execution cost.** An order of size X (fraction of ADV) is split into v_1…v_N ≥ 0, Σv_t = X, one slice per minute, traded uniformly within the minute. The expected impact cost in σ units is

  C(v) = Σ_t v_t [ Σ_{s<t} K(t−s) z_s + c₀ K(0) z_t ],  z_t = f_δ(v_t / w_t^γ),  c₀ = 1/(1+δ),

where c₀ is the average of f_δ(s·v)/f_δ(v) over s ∈ [0,1] (a slice pays on average 1/(1+δ) of its own instantaneous impact; Appendix A). For δ = 1 this is a quadratic form vᵀMv with M_{ts} = ½K(|t−s|) off the diagonal; it is positive definite when K is convex and decreasing (Alfonsi, Schied and Slynko 2012), and the optimum is an exact QP on the simplex (active-set solver, `execution.qp_simplex`). For δ < 1 the cost is not convex; I use SLSQP with an analytic gradient from four starts (flat, U-shaped, front-loaded, block), schedules held constant within 4-minute blocks when N = 240.

**No-dynamic-arbitrage.** With K(τ) ∝ τ^{−β} and f(v) ∝ v^δ, Gatheral (2010) shows that a round trip can have negative expected cost (price manipulation) unless δ + β ≥ 1. A fitted model that breaks this condition cannot be a consistent cost model for one's own order, whatever its forecasting skill.

## 4. Method

**Walk-forward.** For each coin and calendar year y ≥ first full year: fit all seven models on the sampled regular days of year y−1 (*design* fit), then score them on year y without refitting (OOS R² of y at 1-, 15- and 60-minute aggregation of predicted and realised returns). Separately fit all models on year y (*truth* fits), used only as candidate "true" worlds for costing schedules. 44 coin-years in total (BTC, ETH, LTC 2019–2026; XRP, LINK 2020–2026; DOGE 2021–2026; 2026 runs to 28 October).

**Execution backtest.** For each coin-year, horizon N ∈ {15, 60, 240} minutes, participation π ∈ {1%, 5%, 10%, 25%} of window volume (X = π · Σ w_t / 1440) and start hours (00, 04, …, 20 UTC; 00/08/16 for N = 240): build TWAP, VWAP (∝ w_t), BLOCK (all in minute 1), the optimum under each design model (OPT_EXP, OPT_POW, OPT_NLPOW, OPT_NLPOWLT, OPT_NP), and ROBUST = argmin_v max_j C_j(v)/C_j(v_j*) over the six design models. Each schedule is costed under each of the six truth models; regret = C_truth(v)/C_truth(oracle) − 1, where the oracle is the best schedule found for that truth (its own optimum, or any candidate if cheaper, because the concave cost is non-convex). 142,560 schedule-truth evaluations. Headline order: 60 minutes, 10% participation.

**Timing risk.** For each coin and horizon, the pooled second-moment matrix of minute price paths relative to the arrival price gives the standard deviation of each schedule's implementation shortfall from price moves alone.

**Stress.** For each window, design fit = sampled days of the 365 days before; truth fit = the window itself. Multiplier = TWAP cost under the window kernel / TWAP cost under the pre-window kernel (both in σ units, so it measures impact per unit of risk).

**Liquidity through time.** One pooled POW shape per coin with monthly amplitudes gives the monthly cost of the headline TWAP.

**Inference.** Pooled CIs are cluster bootstraps over coin-years (5,000 draws, seed 2029). Per-coin tests use day-level loss differentials of 60-minute-block SSE with a day block bootstrap, Holm-adjusted across the six coins within each hypothesis.

## 5. Results

### 5.1 Forecasting: concavity wins the minute, decay wins the hour

Mean OOS R² across 44 coin-years (95% cluster-bootstrap CI):

| Model | 1 min | 15 min | 60 min |
|---|---|---|---|
| PERM | 17.4% | 20.7% | 15.5% |
| AC | 17.7% | 22.4% | 19.7% |
| EXP | 17.9% | 23.8% | 23.5% |
| POW | 17.9% | 24.4% | **24.8%** [22.1, 27.7] |
| NP | 17.3% | 23.9% | 24.7% |
| NLPOW | **24.5%** [22.9, 26.3] | **28.2%** | 23.6% |
| NLPOWLT | 24.5% | 28.2% | 23.6% |

Signed taker flow explains a quarter of minute returns, as in order-flow-imbalance studies (Cont, Kukanov and Stoikov 2014). The feature comparisons (figure 1A, `results/gain_by_horizon.csv`):

| Gain in R² points | 1 min | 15 min | 60 min |
|---|---|---|---|
| Concavity (NLPOW − POW) | **+6.58** [5.75, 7.42], 100% of coin-years | +3.85 [2.91, 4.84] | −1.21 [−2.48, 0.05] |
| Decay (POW − AC) | +0.21 [0.15, 0.27] | +1.97 [0.93, 3.14] | **+5.19** [2.45, 8.27] |
| Slow vs exponential decay (POW − EXP) | +0.04 | +0.56 [0.31, 0.84] | +1.31 [0.44, 2.30] |
| Temporary impact (AC − PERM) | +0.33 | +1.67 | +4.16 [2.32, 6.32] |

Per-coin tests at 60 minutes, Holm-adjusted (`results/hypothesis_tests_fit.csv`):

* **H1a (temporary impact)**: supported in BTC, ETH, XRP, LTC (p_Holm ≤ 0.006); positive but p_Holm = 0.054 in DOGE and LINK.
* **H1 (decay)**: positive in all six coins (+1.1 to +12.1 points), significant after Holm in BTC and XRP; ETH 0.08.
* **H1b (slower than exponential)**: positive in all six (+0.5 to +1.7 points); significant after Holm only in XRP (p = 0.02), the others 0.06–0.10.
* **H1c (free kernel beats POW)**: rejected; NP is never significantly better (largest gain +0.03 points, DOGE) and is significantly worse in XRP. The two-parameter power law is not the bottleneck (figure 2).
* **H2 (concavity)** at the 60-minute horizon: supported only in DOGE (+3.2 points, p = 0.005); significantly *negative* in BTC (−4.0) and XRP (−3.7).
* **H3 (liquidity time)**: rejected in every coin; γ is negative in most fits, the opposite sign to the liquidity-time hypothesis.

This is the concave-to-linear crossover of aggregate impact reported for equities and futures by Patzelt and Bouchaud (2018), reproduced out of sample on crypto spot: curvature describes how the *next minute* reacts to a burst of flow, not where the price settles an hour later.

![Figure 2. Fitted impact kernels: decay follows a power law, and the free kernel agrees](figures/fig2_kernels.png)

### 5.2 The concave model is not an admissible cost model

Median fitted parameters (`results/summary_params.csv`): NLPOW δ = 0.59 (IQR 0.54–0.64), β = 0.23 (0.05–0.39), τ₀ = 2.6 minutes; POW β = 0.19, τ₀ = 1.4 minutes. **δ + β < 1 in 77% of training-year and 82% of test-year NLPOW fits** (figure 5; `results/gatheral_condition.csv`). About a quarter of the fits (23%) sit at the lower bound of β, i.e. the curvature is bought by making the transient part almost permanent. Per-minute concavity makes every large slice cheap per unit, and slow decay means the price displaced by that slice barely recovers anyway, so the optimiser trades almost everything at once (figure 4: about all of a 60-minute BTC order in the first minute). On synthetic kernels with δ = 0.6 the first-minute share is 99% when β = 0.1 (inadmissible), 69% at β = 0.6 and 48% at β = 0.9 (`tests/test_execution.py`): curvature alone front-loads, and the violation of δ + β ≥ 1 turns front-loading into a block trade. Curato, Gatheral and Lillo (2017) study optimal execution in exactly this class of models and stress that the no-arbitrage constraint must bind for the optimum to be meaningful; here the fitted parameters fall outside it in 75–86% of fits in every coin.

![Figure 5. Most fitted concave propagators break the no-dynamic-arbitrage condition](figures/fig5_gatheral.png)

![Figure 4. The schedule each model asks for: the concave one trades almost everything at once](figures/fig4_schedules.png)

### 5.3 What choosing the wrong model costs

Extra impact over the best schedule, 60-minute order at 10% participation, mean over 44 coin-years × 6 start hours (figure 3; `results/regret_matrix.csv`):

![Figure 3. Regret matrix: schedule designed under one model, costed under another](figures/fig3_regret_matrix.png)

| Schedule ↓ / truth → | AC | EXP | POW | NP | NLPOW | NLPOWLT |
|---|---|---|---|---|---|---|
| TWAP | 0.0% | 0.5% | 1.6% | 2.1% | 197% | 199% |
| VWAP | 0.0% | 0.6% | 1.6% | 2.2% | 195% | 197% |
| OPT_EXP | 0.2% | 0.4% | 0.9% | 1.4% | 182% | 185% |
| OPT_POW | 0.2% | 0.6% | **0.4%** | 0.8% | 174% | 177% |
| OPT_NP | 0.5% | 1.4% | 1.1% | 1.4% | 111% | 113% |
| ROBUST | 1.4% | 16% | 20% | 21% | 65% | 67% |
| OPT_NLPOW | 12% | 39% | **46%** | 46% | 1.6% | 1.7% |
| OPT_NLPOWLT | 12% | 40% | 47% | 47% | 1.6% | 1.7% |
| BLOCK | 14% | 46% | 55% | 55% | 3.1% | 3.1% |

**H4 is supported.** Among the four linear models every linear schedule is within 2.2% of the best; choosing among linear kernels hardly matters. Misjudging curvature is a different order of magnitude, and it is asymmetric in credibility: the right-hand columns are the costs *the concave model claims*, and §5.2 shows that model is not a consistent price for one's own trades. A desk that picked NLPOW for its R² would pay 39–47% more impact if impact is linear and decays, and 12% more even if it does not decay.

**H5 is rejected.** ROBUST, designed on the training year, has worst-case regret 68% [60, 75] in the test year, worse than simply trading OPT_NLPOW (47% [42, 52]); OPT_POW and TWAP have worst cases of 178% and 201% because their worst case is always a concave truth (`results/worst_case_regret.csv`). Hedging against an inadmissible model buys 20% of extra cost in every admissible one.

**The value of optimisation is small.** Against TWAP under the POW truth (`results/savings_vs_twap.csv`), OPT_POW saves 1.2% [0.7, 1.5] of impact at 60 minutes (0.15 bps on 12.8 bps at 10% participation; 0.38 bps at 25%), 1.1% at 15 minutes and 1.0% at 240 minutes, positive in every coin (0.5–2.1%). The median headline TWAP costs 11.2 bps of impact, close to the 10 bps standard taker fee. BLOCK costs 52% [47, 57] more than TWAP.

**Timing risk dwarfs the impact differences.** The standard deviation of a 60-minute TWAP's shortfall from price moves alone is 51 bps, four times its expected impact (12.9 bps). OPT_NLPOW cuts timing risk to 4 bps by trading early (`results/timing_vs_impact.csv`). A sufficiently risk-averse trader would therefore also front-load, but for the right reason, and should do it explicitly on the cost-risk frontier ([project 16](../16-delta-hedging-floor/)) with a linear cost model, not by accident through a mis-fitted kernel.

### 5.4 Stress windows

TWAP cost multiplier in σ units, stress kernel / pre-window kernel, median across coins (figure 7; `results/exec_stress.csv`):

![Figure 7. Impact cost in stress relative to the year before](figures/fig7_stress_multiplier.png)

| Window | POW | NLPOW | POW cost in bps, before → during (median) |
|---|---|---|---|
| COVID crash | 3.5× | 1.2× | 11 → 157 |
| May-2021 crash | 2.9× | 1.5× | 16 → 223 |
| Terra/LUNA | 0.7× | 1.1× | 23 → 28 |
| FTX | 1.0× | 0.7× | 19 → 50 |
| Yen carry unwind | 1.1× | 1.1× | 9 → 20 |
| Oct-2025 liquidations | 3.0× | **0.12×** | 10 → 82 |

In the three liquidation-driven crashes impact per unit of risk roughly tripled on top of the jump in volatility, so dollar impact rose 8–14×. In the two crypto-specific credit events (Terra, FTX) it did not: volatility, not depth per unit of volatility, carried the cost. The concave model reads the October 2025 cascade as an eightfold *fall* in impact, because it attributes the extreme flows to the flat part of |x|^δ: another sign that its curvature is a fitting device, not a cost. OPT_POW designed on the pre-window year stays within 0.4% (median) of the stress-window optimum; the exception is October 2025 (39%), when impact decayed much faster than in the preceding year. In stress the concave model still forecasts better at 1–15 minutes (median R² 17% vs 12% at one minute) and ties at 60 minutes, so the forecasting/trading split of §5.1 survives stress.

### 5.5 Liquidity through time

Monthly impact cost of the headline TWAP (figure 6, `results/exec_monthly.csv`) fell for BTC from a 2022 median of 23 bps to 4.7 bps in 2026, and for every coin to 4–7 bps in 2026. Crash months show up as spikes in every coin. Kernels fitted on one year are therefore always somewhat stale, which is why the regret matrix is computed with design and truth from different years.

![Figure 6. Monthly impact cost of the headline order, by coin](figures/fig6_liquidity_monthly.png)

## 6. Robustness and ablations

* **Horizon and size.** The savings of OPT_POW over TWAP (1.0–1.2%) and the cost of BLOCK (28% at 15 min, 52% at 60 min, 86% at 240 min) are stable across N and do not depend on π in relative terms (linear models are scale-free in v; `results/savings_vs_twap.csv`).
* **Coins.** Every headline sign holds in every coin (`results/headline_by_coin.csv`, `results/summary_oos_fit_by_coin.csv`); NLPOW's one-minute edge ranges from +3.6 (XRP) to +8.1 (LINK) points.
* **Ablations.** Each feature is isolated by a nested pair: temporary impact (AC vs PERM), decay (POW vs AC), decay shape (POW vs EXP, NP vs POW), curvature (NLPOW vs POW), liquidity time (NLPOWLT vs NLPOW). Only decay helps at the horizons that matter for scheduling.
* **Non-convexity.** A first run with two optimiser starts gave negative "regret" under concave truths (BLOCK beat the optimiser). Adding front-loaded and block starts and defining the oracle as the best candidate fixed it; all regrets are now ≥ 0 up to 10⁻⁴.
* **Regime.** Stress windows (§5.4) are excluded from the walk-forward panel and analysed separately.

## 7. Limitations

* **Aggregate flow, not own metaorders.** The kernels are estimated from all takers' signed flow. Order flow is long-memory (Lillo and Farmer 2004), so the propagator mixes the impact of a trade with the predictable flow that follows it; the impact of one's own order may differ. No public metaorder data exist for Binance.
* **Taker flow only, one venue.** Maker-side information and cross-venue flow (other exchanges, perpetual futures) are omitted; impact here is Binance-spot impact.
* **Minute bars.** Within-minute dynamics and the spread are not modelled (c₀ assumes uniform trading within the minute); costs exclude half-spread and fees, which are schedule-independent at this granularity.
* **Sampled days.** One day in six (plus stress windows) to fit the browser budget; convolutions cannot cross day boundaries, so the first 240 minutes of each day are not scored and kernels beyond four hours are extrapolated.
* **Identification.** Many concave fits sit at the β lower bound: δ and β trade off. The Gatheral argument does not depend on the exact split, but individual parameter values should not be over-read.
* **No 2008.** Crypto did not trade; 2020 and 2022 stress is covered by four windows.
* **Expected cost only.** Schedules minimise expected impact; risk enters only descriptively (§5.3).
* **Reproduction route.** Stage 1 ran in a browser under Pyodide (identical code, `src/fits.py`); the cloud run starts from its output (§Reproducibility).

## 8. Conclusion

Choosing an impact model by forecasting accuracy is unsafe for execution. The model that best predicts minute returns from order flow is concave, and its curvature lives at the one-minute scale; at the hour scale what matters is that impact decays, as a power law. Concave propagators fitted to aggregate crypto flow break the no-dynamic-arbitrage condition four times in five, and their optimal schedules are close to block trades that cost about 40–50% more impact if impact is linear and decaying. Among admissible linear models the choice hardly matters (≤ 2%), TWAP is within 2% of optimal, and the main risk in a one-hour crypto order is the price moving, not impact. The practical rule: use curvature for short-horizon alpha and flow signals; schedule with a linear decaying kernel; check every fitted cost model against δ + β ≥ 1 before trusting its optimum.

## Reproducibility

```
./run_all.sh          # about 4 minutes on 4 cores; ends with the test suite
```

Two stages:

1. **Fits (stage 1)**: `src/fits.py` on the raw minute sample. The Binance archive is not reachable from cloud machines, and in December 2026 the browser tool could move only about 45k characters per call, too little for ~85 MB of packed minutes. So the raw files were downloaded and packed in a browser tab (`src/fetch_binance_browser.js`), and `fits.py` itself ran inside that tab under Pyodide (CPython compiled to WebAssembly, one Web Worker per coin, about 25 minutes). Only its output, 1.4 MB of text, was moved: `data/browser_fits/<SYM>.txt.gz`, imported by `src/load_browser_fits.py`. With the raw blobs on disk, `python fetch_data.py <dir> && python data.py && python fits.py` reruns stage 1 natively (the same route as [project 14](../14-crypto-implied-surface/)).
2. **Execution and evaluation (stage 2)**: `execute.py`, `evaluate.py`, `figures.py`, from the committed fits.

`tests/` (21 tests) check the cost function against its quadratic form, closed-form optima (TWAP under AC, schedule-free cost under PERM, bucket shape under EXP), the QP against SLSQP, the gradient against finite differences, the regret bound of the robust schedule, recovery of known kernels and concavity by the estimator, causality of predictions, the block-trade degeneracy when δ + β < 1, and the full two-stage pipeline on synthetic Binance-format data with a known power-law kernel. Versions are pinned in `requirements.txt`.

| File | Content |
|---|---|
| `src/data.py` | decoding, ex-ante σ/ADV, intraday intensity, data checks |
| `src/impact.py` | the seven propagator models, profiled estimation, OOS scores |
| `src/fits.py` | stage 1: walk-forward, stress and monthly fits, price paths |
| `src/execution.py` | cost and gradient, TWAP/VWAP/BLOCK, QP, SLSQP optimum, minimax-regret schedule |
| `src/execute.py` | stage 2 backtest |
| `src/evaluate.py` | tables, bootstrap CIs, Holm |
| `src/figures.py` | figures |

## Appendix A. Cost of a slice

Let slice v_t be traded at a constant rate over minute t, so that after a fraction s ∈ [0,1] of the minute the executed amount is s·v_t. Holding the past fixed, the instantaneous impact from the slice itself is K(0) f_δ(s v_t / w_t^γ), and the average price paid above the pre-minute level is

  ∫₀¹ K(0) f_δ(s v_t / w_t^γ) ds = K(0) f_δ(v_t / w_t^γ) ∫₀¹ s^δ ds = K(0) z_t / (1+δ).

Adding the price displacement left by earlier slices, Σ_{s<t} K(t−s) z_s, and multiplying by v_t gives C(v). For δ = 1 and γ = 0, C(v) = Σ_t v_t² K(0)/2 + Σ_{s<t} v_t v_s K(t−s) = vᵀMv with M_{tt} = K(0)/2 and M_{ts} = K(|t−s|)/2, so the first-order conditions on the simplex are linear (KKT: Mv = μ1 on the support). For the AC kernel K = λ + η 1{τ=0}, vᵀMv = λX²/2 + η Σv_t²/2, minimised by TWAP, which is why TWAP is the AC oracle. For δ < 1 the own-slice term v·f_δ(v) = v^{1+δ} grows more slowly than the v² of the linear case, so concentrating volume is rewarded; when β is small the cross terms K(t−s)z_s hardly fall as the schedule is spread out, so nothing offsets that reward and the minimiser puts nearly all mass in the first minute (figure 4). With δ + β < 1 a round trip can even have negative expected cost (Gatheral 2010).

## References

* Alfonsi, A., Schied, A. and Slynko, A. (2012). Order book resilience, price manipulation, and the positive portfolio problem. *SIAM J. Financial Math.* 3, 511–533.
* Almgren, R. and Chriss, N. (2000). Optimal execution of portfolio transactions. *J. Risk* 3, 5–39.
* Bouchaud, J.-P., Gefen, Y., Potters, M. and Wyart, M. (2004). Fluctuations and response in financial markets: the subtle nature of "random" price changes. *Quant. Finance* 4, 176–190.
* Bouchaud, J.-P., Bonart, J., Donier, J. and Gould, M. (2018). *Trades, Quotes and Prices*. Cambridge University Press.
* Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. *J. Financial Econometrics* 12, 47–88.
* Curato, G., Gatheral, J. and Lillo, F. (2017). Optimal execution with non-linear transient market impact. *Quant. Finance* 17, 41–54.
* Donier, J. and Bonart, J. (2015). A million metaorder analysis of market impact on the Bitcoin. *Market Microstructure and Liquidity* 1, 1550008.
* Gatheral, J. (2010). No-dynamic-arbitrage and market impact. *Quant. Finance* 10, 749–759.
* Kyle, A. (1985). Continuous auctions and insider trading. *Econometrica* 53, 1315–1335.
* Lillo, F. and Farmer, J. D. (2004). The long memory of the efficient market. *Studies in Nonlinear Dynamics & Econometrics* 8(3).
* Obizhaeva, A. and Wang, J. (2013). Optimal trading strategy and supply/demand dynamics. *J. Financial Markets* 16, 1–32.
* Patzelt, F. and Bouchaud, J.-P. (2018). Universal scaling and nonlinearity of aggregate price impact in financial markets. *Phys. Rev. E* 97, 012304.
* Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud, J.-P. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. *Phys. Rev. X* 1, 021006.

Related projects in this portfolio: [12](../12-momentum-trading-costs/) (square-root impact and trading costs of momentum), [16](../16-delta-hedging-floor/) (cost-risk frontier), [21](../21-backtest-engine-fills/) (implementation shortfall), [28](../28-market-making-toxicity/) (market making on the same exchange's trade tape), [14](../14-crypto-implied-surface/) (the browser/Pyodide data route).
