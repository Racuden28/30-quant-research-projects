# The Toxicity Gradient Is Mostly Mechanics

**Adverse selection by quote depth on the Binance trade tape, a sign-randomised null world, and why the textbook market maker loses (2019–2026)**

Project 28 of *30 Quant Research Projects*. Code, results and figures are in this folder; `./run_all.sh` rebuilds every number below from the committed per-day results.

![Star chart](figures/fig1_star_toxicity_gradient.png)

## Abstract

A market maker who quotes deeper earns more per fill, but is filled only when the price is already running at her. How much of that "toxicity gradient" is information, and how much is the mechanics of being filled? I measure it second by second on the Binance spot trade tape for five pairs on a liquidity ladder (BTC/USDT, ETH/USDT, DOGE/USDT, ETH/BTC, LTC/BTC), on 107 sample days from 2019 to November 2026 plus 12 crash days, with a conservative trade-through fill rule and a pre-registered design. The control is a **sign-randomised null world** that keeps every second's move, range and volume but mirrors their sign at random, so nothing in it is predictable. Three results. **(1)** Adverse selection per fill rises steeply with depth on every pair (slope 0.60–0.82 bps per bp of depth, all Holm p < 0.01), but most of that rise is mechanical: with a continuous martingale mid a passive fill is a fair bet at every depth (optional stopping), and the null world reproduces most of the curve. **(2)** What the null cannot produce, the **information toll**, is a nearly flat 0.3–3.3 bps per fill, smallest in the deepest market (BTC/USDT 0.33 [0.19, 0.47]) and largest in the thinnest (LTC/BTC 3.26 [2.81, 3.82]); its slope on the half-spread is indistinguishable from zero on four of five pairs. It is 18–63% of all adverse selection at a 1-bp quote, and it decides whether the textbook quoter makes money: an Avellaneda-Stoikov/GLFT quoter calibrated out of sample loses *gross* on the four pairs with a toll above 0.5 bps (−0.30 to −2.40 bps per fill) and only breaks even on BTC/USDT (−0.03 [−0.33, 0.27]). **(3)** A quoter that predicts the toxicity of each depth from order flow does *worse*, not better (−51 to −813 bps of a lot per session against GLFT at zero fee), and crash days are not more toxic per unit of volatility (if anything less). Only deep, rarely filled quotes break even, and nothing survives a 10-bp retail maker fee after multiple-testing correction. **For a passive trader the information cost is a flat per-fill toll set by the market, not a gradient she can quote around.**

## 1. Question and hypotheses

A market maker posts a bid below the mid and an ask above it, and earns the half-spread when a trader crosses it. The textbook model of this business, Avellaneda and Stoikov (2008) and its closed-form infinite-horizon version by Guéant, Lehalle and Fernandez-Tapia (2013, "GLFT"), has three ingredients: the mid follows a random walk, fills arrive at a rate A·e^(−kδ) that falls with the quote's distance δ from the mid, and inventory is penalised by a risk aversion γ. One assumption is buried in the first ingredient: **the fill tells you nothing about the next move of the mid.** In real markets it does (Glosten and Milgrom 1985; Kyle 1985).

Much less documented is **how adverse selection changes with the quote's depth.** A quote at the touch is hit by everyone, including noise traders. A quote 10 bps away is reached only when the price is already moving fast. If the traders who reach deep quotes are better informed (Glosten 1994), then GLFT's intensity curve counts the wrong thing, and "quote wider to be safe" can be the opposite of safe.

**Research question.** On a real trade tape, how does the adverse selection of a passive fill depend on the quote's depth; how much of it is mechanical (it would appear if prices were unpredictable) and how much informational; how much of a textbook market maker's P&L does it explain; and does a quoter that predicts the toxicity of each depth beat GLFT out of sample, before and after fees?

The design was pre-registered on 2026-11-23 ([PREREGISTRATION.md](PREREGISTRATION.md)), with three dated amendments (thinner day sample, wider γ grid, a null-world bug fix plus one labelled post-hoc analysis):

| | Hypothesis | Test |
|---|---|---|
| H1 | Adverse selection (AS) at 60 s rises with quote depth on every pair | fill-weighted slope, day bootstrap, one-sided, Holm |
| H2 | Post-fill drift at 60 s ≠ 0 on the real tape (it is 0 in the null world by construction) | day bootstrap, two-sided, Holm |
| H3 | GLFT calibrated out of sample has negative gross P&L per fill (BTC/USDT, ETH/USDT; others reported) | day bootstrap, Holm |
| H4 | The toxicity-aware quoter (TA) beats GLFT at zero fee | paired by day, one-sided, Holm |
| H5 | At a 10-bp maker fee no strategy has positive mean P&L | day bootstrap, Holm |
| H6 | At a depth fixed in units of volatility, AS is higher on stress days | permutation of the stress label |
| H1′ | *(post-hoc)* the information toll (real − null AS at the same effective half-spread) rises with the half-spread | paired day bootstrap, Holm |

## 2. Related work

**Market-making models.** Ho and Stoll (1981) and Avellaneda and Stoikov (2008) derive the optimal quotes of a dealer who faces Poisson order arrivals with intensity A·e^(−kδ) and a Brownian mid; Guéant, Lehalle and Fernandez-Tapia (2013) give the closed-form infinite-horizon approximation used here ("GLFT"), and Guéant (2017) the general framework. Cartea, Jaimungal and Ricci (2014) and Cartea, Donnelly and Jaimungal (2017) add short-term alpha and adverse selection by letting the mid jump after market orders; Cartea and Jaimungal's book (Cartea, Jaimungal and Penalva 2015) is the standard reference. In all of these, the depth at which a quote rests changes *how often* it is filled, not *who* fills it.

**Adverse selection.** Glosten and Milgrom (1985) and Kyle (1985) explain the spread as compensation for trading with the informed; Glosten (1994) shows that in a limit-order book the marginal unit at a deeper price level is filled only by larger, more informed orders, so the expected loss is increasing in the depth of the level. Empirically, markouts (price moves after fills) are the standard tool (Hasbrouck 1991; Sandås 2001 for Stockholm book depth; Menkveld 2013 for an HFT market maker; Brogaard, Hendershott and Riordan 2014). For crypto, Makarov and Schoar (2020) document cross-exchange arbitrage and order-flow price impact; and project [#12](../12-momentum-trading-costs/) of this portfolio measures spreads and square-root impact on the same exchange.

**The gap.** Three things are missing in this literature: (i) a direct measurement of how adverse selection per fill varies with the *quote depth* on a real tape across a liquidity ladder; (ii) a separation of the part of that variation that is pure mechanics of the fill condition (it would be there in a martingale world) from the informational part; and (iii) an out-of-sample test of whether a quoter that knows the toxicity curve beats the textbook one once fees are charged. This study does all three, with a sign-randomised null world as the control.

## 3. Data

### 3.1 The tape

Binance spot **aggregated trades** (every print, with its aggressor side) for five pairs that
span a liquidity ladder: BTC/USDT and ETH/USDT (the two deepest crypto markets in the world),
DOGE/USDT (a retail-driven meme coin), and ETH/BTC and LTC/BTC (crypto-crypto crosses quoted in
BTC, much thinner). The sample is every 27th calendar day from 2019-01-02 to 2026-11-03 (107
days per pair, weekday rotating; DOGE/USDT from its July-2019 listing, 100 days), 12:00-18:00 UTC (the European afternoon and the US morning, the
busiest six hours), plus twelve stress days taken whole (24 h):

| Stress day(s) | Event |
|---|---|
| 2020-03-12, 2020-03-13 | COVID crash ("Black Thursday") |
| 2021-05-19 | May-2021 crypto crash |
| 2022-05-09, 2022-05-12 | LUNA/UST collapse |
| 2022-06-13 | Celsius freeze, 3AC |
| 2022-11-08, 2022-11-09 | FTX collapse |
| 2023-03-11 | USDC de-peg (Silicon Valley Bank) |
| 2024-08-05 | Yen carry-trade unwind |
| 2025-04-07 | US tariff shock |
| 2025-10-10 | October-2025 liquidation cascade |

2019 is calibration-only burn-in. Evaluation days run from 2020-01 to 2026-11. The project
overlaps on purpose with [project 29](../29-execution-impact-model-risk/), which models the *taker's* side (execution impact) from Binance 1-minute signed flow; here the unit is the second and the individual print, and the trader is the *maker*. Spreads and square-root impact on the same exchange are in [project 12](../12-momentum-trading-costs/); fill conventions for backtests in [project 21](../21-backtest-engine-fills/); the option market maker's hedging floor in [project 16](../16-delta-hedging-floor/).

### 3.2 What can and cannot be seen

The public tape has trades, not the order book. Every second we keep the lowest price at which a
resting bid was hit, the highest price at which a resting ask was lifted, the last print on each
side and the signed volume (`src/data.py`). The **mid** is the midpoint of the last seller- and
buyer-initiated prints (a trade-based quote; when the two cross, the last print).

**Fill rule.** A one-lot bid at price b, set from information up to the end of second t−1, is
filled in second t only if a seller-initiated trade in t prints *strictly below* b. A trade that
went through our price must have consumed every order resting at it, including ours, whatever our
queue position. This is conservative: it misses fills at exactly b, so it understates fill rates
at the touch, and it is the standard way to backtest passive orders without book data. The
"touch" rule (≤) is an ablation.

### 3.3 Sample characteristics

<!--T:sample-->
| Pair | Regular days | Stress days | Median tick (bps) | Median spread proxy (bps) | Trades per session | Active seconds | Daily RV (bps) | γ (burn-in) |
|---|---|---|---|---|---|---|---|---|
| BTC/USDT | 106 | 12 | 0.00 | 0.00 | 292,752 | 98% | 132 | 0.3 |
| ETH/USDT | 107 | 12 | 0.05 | 0.06 | 170,289 | 87% | 160 | 0.3 |
| DOGE/USDT | 100 | 12 | 0.77 | 1.50 | 34,168 | 52% | 198 | 3 |
| ETH/BTC | 107 | 12 | 0.47 | 1.62 | 31,080 | 43% | 83 | 0.3 |
| LTC/BTC | 107 | 12 | 3.38 | 4.48 | 4,539 | 13% | 125 | 10 |
<!--/T:sample-->

Medians over regular days, 12:00–18:00 UTC. The spread proxy is the gap between the last buyer- and seller-initiated prints; the tick in bps is what makes LTC/BTC special (a quote at 0.5 bps is rounded out to about 2 bps).

## 4. Model

### 4.1 Notation

Time is discrete, t = 1, …, T seconds within a session (12:00–18:00 UTC, T = 21,600; full 24 h on stress days). Let 𝓕_t be the information in the public tape up to the end of second t. For each second the tape gives the lowest seller-initiated print L_t, the highest buyer-initiated print H_t, the last print on each side and the signed volumes. The reference price is the trade-based mid

  m_t = ½ (last seller-initiated print + last buyer-initiated print),

carried forward when a side does not trade. A maker quoting at depth δ (bps) at time t posts, from 𝓕_{t−1},

  b_t = ⌊ m_{t−1}(1 − δ·10⁻⁴) ⌋_tick,  a_t = ⌈ m_{t−1}(1 + δ·10⁻⁴) ⌉_tick,

so the *effective* half-spread h_t = (m_{t−1} − b_t)/m_{t−1} ≥ δ (rounding is outward). The bid is filled in second t iff L_t < b_t (**strict trade-through**: every order at b must have been consumed, whatever the queue position); the ask iff H_t > a_t.

### 4.2 P&L decomposition (exact)

For a bid filled in t, its P&L per unit at horizon τ, in bps of m_{t−1}, is

  π_τ = (m_{t+τ} − b_t)/m_{t−1} = h_t + w_t + d_{t,τ},

  w_t = (m_t − m_{t−1})/m_{t−1}  (move inside the fill second),  d_{t,τ} = (m_{t+τ} − m_t)/m_{t−1}  (post-fill drift).

(Asks mirror with signs flipped.) **Adverse selection** is AS_τ = −(w_t + d_{t,τ}); the fill is profitable gross iff h_t > AS_τ. The identity holds fill by fill (unit test `test_pnl_decomposition_is_exact`). The main horizon is τ = 60 s (pre-registered).

### 4.3 Mechanical versus informational adverse selection

If m were a martingale with respect to 𝓕, E[d_{t,τ} | fill at t] = 0 (the fill event is 𝓕_t-measurable). But E[w_t | fill] < 0 even for a martingale: L_t < b_t can only happen in a second whose prints went below the quote. How large is this **mechanical** part? Proposition A.2 (appendix) answers it exactly for a continuous martingale mid that fills the bid when it first touches b: by optional stopping the mid at the fill *is* b, so E[m_{t+τ} − b | fill] = 0 and

  AS_τ = h  for every depth:  a passive fill in a world without information is a fair bet, and the adverse move rises one for one with the half-spread.

So a "toxicity gradient" with slope ≈ 1 on the half-spread is what pure mechanics predicts; the pre-registered H1 (slope > 0) cannot by itself show that fills carry information. On a discrete tape the identity holds only approximately (prints are not a continuous path, the mid is a trade-based proxy), which is why we measure the mechanical curve empirically.

To separate the two parts on the real tape we build a **null world** (`mm.null_world`): with i.i.d. Rademacher signs ε_t, every second's log-move, intra-second print range and buy/sell volumes are mirrored when ε_t = −1:

  log m̃_t = log m̃_{t−1} + ε_t (log m_t − log m_{t−1}),  (L̃_t, H̃_t) mirrored accordingly.

The null keeps every magnitude, the volatility clustering and the joint law of (range, close) within a second, but E[d̃_{t,τ} | 𝓕̃_t] = 0 up to a convexity term below 0.01 bps (Proposition A.1). Null quotes sit at the exact depth (off-grid), so we compare the two worlds at the same **effective** half-spread h, not the same nominal δ. The **information toll** is

  E(h) = AS_real(h) − AS_null(h),

estimated by interpolating AS_null in log h at each real h (post-hoc, see Amendment 3).

### 4.4 The textbook quoter (GLFT)

Fills arrive at Poisson intensity λ(δ) = A e^(−kδ) per side; the mid is Brownian with volatility σ (bps/√s); the maker has CARA utility with risk aversion γ. In the infinite-horizon limit (Guéant, Lehalle and Fernandez-Tapia 2013; Guéant 2017) the optimal depths for inventory q are

  δ^b(q) = (1/γ) ln(1 + γ/k) + (2q + 1) ω/2,  δ^a(q) = (1/γ) ln(1 + γ/k) − (2q − 1) ω/2,

  ω = √( σ²γ / (2kA) · (1 + γ/k)^(1 + k/γ) ).

A and k are fitted each day by least squares of log fill-rate on δ over the 13-point grid on the eight previous sample days; σ is the trailing 5-minute realised volatility; γ is chosen once on the 2019 burn-in from {0.001, …, 10} (Amendment 2). Derivation sketch in Appendix A.3. In the model fills arrive independently of the price path, so it expects to keep the whole half-spread on every fill (AS = 0 for every δ). Both parts of real adverse selection, the mechanical one (fills are *triggered* by the path, Proposition A.2) and the informational one, are missing from it; only the second is something a better model of the order flow could hope to predict.

### 4.5 The toxicity-aware quoter (TA)

Per side and per second, TA chooses

  δ* = argmax_δ e^(−kδ) [ δ − ÂS(δ, x_{t−1}) − fee ],  δ on a 0.25-bp grid in [0.25, 60],

and withdraws the side if the maximum is ≤ 0. ÂS is a weighted least-squares regression, fitted on fills of the eight previous sample days, of realised 60-s adverse selection on (1, δ, δ², s·ofi₁₀, s·ofi₆₀, s·r₁₀, s·r₆₀, rv₆₀, rv₃₀₀, act₆₀, δ·rv₆₀, δ·s·ofi₁₀, δ·s·r₁₀), with s = +1 for the bid and −1 for the ask, ofi the signed volume imbalance, r past returns, rv realised volatility and act the share of active seconds. GLFT's inventory skew is added on top.

## 5. Method

* **Out of sample.** 2019 is burn-in. On each evaluation day d (2020-01 to 2026-11) every parameter (A, k, ÂS, FIX depth) is fitted on the K = 8 previous regular sample days (≥ 4 required); γ comes from 2019. No parameter ever sees day d or later.
* **Simulator.** One-lot quotes refreshed every second from 𝓕_{t−1}; strict trade-through fills; inventory capped at ±10 lots (the side that would breach it is pulled); positions marked to the trade-based mid at the end of the session; fees per fill in bps of notional. A Python and a numba implementation give identical fills (test).
* **Inference.** Days are the resampling unit (27 calendar days apart). Percentile 95% CIs from an IID day bootstrap (10,000 draws for the hypothesis table, 2,000 for curves); ratios of sums are bootstrapped as ratios. Holm's correction across pairs within each hypothesis. H6 uses a permutation of the stress label across days.
* **Ablations** (pre-registered): inventory skew off; quotes 1 s and 5 s stale; touch fill rule (L_t ≤ b_t); fee-blind quoting at a 10-bp fee; the null world.

## 6. Results

### 6.1 Hypothesis table

<!--T:hyp-->
| | BTC/USDT | ETH/USDT | DOGE/USDT | ETH/BTC | LTC/BTC |
|---|---|---|---|---|---|
| H1 slope of AS on depth (bps/bp) | 0.79 [0.65, 0.90]<br>p<sub>Holm</sub> 0.003 | 0.82 [0.74, 0.88]<br>p<sub>Holm</sub> 0.003 | 0.72 [0.65, 0.83]<br>p<sub>Holm</sub> 0.003 | 0.60 [0.52, 0.67]<br>p<sub>Holm</sub> 0.003 | 0.69 [0.58, 0.83]<br>p<sub>Holm</sub> 0.003 |
| H2 post-fill drift, real (bps/fill) | 0.34 [0.22, 0.48]<br>p<sub>Holm</sub> 0.001 | 0.53 [0.44, 0.64]<br>p<sub>Holm</sub> 0.001 | 1.28 [0.97, 1.63]<br>p<sub>Holm</sub> 0.001 | 0.77 [0.64, 0.95]<br>p<sub>Holm</sub> 0.001 | 2.37 [2.01, 2.82]<br>p<sub>Holm</sub> 0.001 |
| H2 post-fill drift, null world | 0.01 [−0.03, 0.05]<br>p<sub>Holm</sub> 1.000 | −0.01 [−0.05, 0.04]<br>p<sub>Holm</sub> 1.000 | 0.01 [−0.05, 0.07]<br>p<sub>Holm</sub> 1.000 | 0.01 [−0.02, 0.04]<br>p<sub>Holm</sub> 1.000 | 0.03 [−0.02, 0.08]<br>p<sub>Holm</sub> 1.000 |
| H3 GLFT gross P&L per fill (bps) | −0.03 [−0.33, 0.26]<br>p<sub>Holm</sub> 0.403 | −0.40 [−0.68, −0.13]<br>p<sub>Holm</sub> 0.006 | −0.60 [−1.21, 0.19]<br>p<sub>Holm</sub> 0.105 | −0.30 [−0.53, −0.11]<br>p<sub>Holm</sub> 0.002 | −2.40 [−3.18, −1.67]<br>p<sub>Holm</sub> <0.001 |
| H4 TA − GLFT, fee 0 (bps of a lot/session) | −440.29 [−669.16, −265.78]<br>p<sub>Holm</sub> 1.000 | −213.08 [−513.42, 22.71]<br>p<sub>Holm</sub> 1.000 | −813.00 [−1,168.15, −506.68]<br>p<sub>Holm</sub> 1.000 | −51.28 [−137.78, 19.66]<br>p<sub>Holm</sub> 1.000 | −90.40 [−159.77, −30.89]<br>p<sub>Holm</sub> 1.000 |
| H5 best strategy at 10-bp fee (bps/session) | 116.85 [2.97, 239.42] GLFT-ns<br>p<sub>Holm</sub> 0.156 | 26.65 [−139.96, 183.03] GLFT-ns<br>p<sub>Holm</sub> 0.502 | 56.34 [−12.30, 144.52] FIX<br>p<sub>Holm</sub> 0.271 | 9.05 [−16.40, 41.13] FIX<br>p<sub>Holm</sub> 0.502 | 48.97 [6.73, 104.83] FIX<br>p<sub>Holm</sub> 0.170 |
| H6 stress − regular, AS/σ at a 1σ quote | −9.74 [−23.80, −1.42] (n=8)<br>two-sided p 0.228 | −0.36 [−1.45, 1.02] (n=7)<br>two-sided p 0.570 | −0.46 [−1.15, 0.39] (n=7)<br>two-sided p 0.375 | −0.54 [−1.17, 0.34] (n=12)<br>two-sided p 0.110 | −0.53 [−0.90, −0.15] (n=12)<br>two-sided p 0.008 |
| H6 robustness: at a 0.5σ quote | −2.87 [−5.65, −0.68] (n=12)<br>two-sided p 0.115 | −0.33 [−0.51, −0.13] (n=12)<br>two-sided p 0.154 | −0.17 [−0.44, 0.19] (n=12)<br>two-sided p 0.232 | −0.63 [−0.92, −0.27] (n=12)<br>two-sided p 0.005 | −0.48 [−0.77, −0.18] (n=12)<br>two-sided p 0.002 |
<!--/T:hyp-->

Estimates with 95% day-bootstrap intervals; evaluation days 2020-01 to 2026-11 (93 per pair, 92 for BTC/USDT), regular 12:00–18:00 UTC sessions. Holm across pairs within each hypothesis. H4 is one-sided (TA better), so a large negative estimate has p ≈ 1. H6 rows show the number of stress days with enough fills and the two-sided permutation p-value, because the sign came out opposite to the hypothesis.

**Verdicts.** H1 supported on every pair, but see §6.2: it is mostly mechanics. H2 supported on every pair: after a passive fill the mid keeps moving against the maker for at least a minute (0.3–2.4 bps per fill at 60 s), while the null world's drift is zero to two decimals, as Proposition A.1 says it must be. H3 split where pre-registered: supported on ETH/USDT (−0.40 bps per fill) but not on BTC/USDT, where GLFT breaks even gross (−0.03, interval covering zero); also supported on ETH/BTC and LTC/BTC, while DOGE/USDT is negative but not significant after correction. H4 rejected: the toxicity-aware quoter loses to GLFT on every pair. H5 not rejected: at a 10-bp fee the best strategy (a deep fixed quote, or GLFT without skew on the USDT majors) has a positive mean on every pair but none survives Holm (BTC/USDT +117 bps per session, raw p = 0.03; LTC/BTC +49, raw p = 0.04; Holm 0.16 for both). H6 rejected, with the opposite sign: in units of trailing one-minute volatility, crash days are *less* toxic than ordinary days.

### 6.2 The gradient is mostly mechanics; the information toll is flat

![Markouts](figures/fig2_markout_curves.png)

The star chart (top of the page, left panel) puts adverse selection per fill against the half-spread actually earned per fill. The real curves (solid) rise with the half-spread almost as steeply as the null curves (dotted), and both sit near the diagonal, which is what pure mechanics predicts (Proposition A.2: with a continuous martingale mid, a fill gives back exactly its half-spread). The right panel subtracts the null from the real curve at the same effective half-spread:

<!--T:toll-->
| Pair | AS per fill at 1-bp quote (bps) | of which information toll | Toll, depths ≤ 4 bps (bps/fill) | Slope of toll on half-spread (bps/bp) | p<sub>Holm</sub> (slope) |
|---|---|---|---|---|---|
| BTC/USDT | 1.70 | 18% | 0.33 [0.19, 0.47] | 0.019 [−0.125, 0.114] | 1.000 |
| ETH/USDT | 2.23 | 26% | 0.58 [0.49, 0.68] | −0.015 [−0.131, 0.077] | 1.000 |
| DOGE/USDT | 3.25 | 55% | 1.81 [1.37, 2.29] | 0.081 [−0.035, 0.222] | 0.616 |
| ETH/BTC | 2.18 | 47% | 1.03 [0.86, 1.25] | 0.011 [−0.050, 0.101] | 1.000 |
| LTC/BTC | 4.67 | 63% | 3.26 [2.81, 3.82] | 0.227 [0.130, 0.347] | 0.003 |
<!--/T:toll-->

The information toll is 0.3 bps per fill on BTC/USDT, 0.6 on ETH/USDT, 1.0 on ETH/BTC, 1.8 on DOGE/USDT and 3.3 on LTC/BTC, ranked exactly by liquidity, and it is flat in depth on four of the five pairs (slopes within ±0.1 bps per bp, intervals covering zero). Only LTC/BTC, the thinnest market with a 3.4-bp tick, has a toll that rises with depth (0.23 bps per bp). Where the curves do bend, they bend the other way: on BTC/USDT, ETH/USDT and ETH/BTC the toll fades to zero, and turns slightly negative, beyond about 8 bps, where fills come mostly from sweeps that revert. Deep quotes are not where the informed traders are; they are where the forced ones are. One bias works against this finding rather than for it: the trade-based mid bounces back toward the maker after a fill (the fill print itself drags the mid toward the quote), so the real post-fill drift, and hence the toll, is if anything understated. The markout curves (figure 2) show the same thing in time: in the null world the adverse move is complete at the fill second and flat afterwards; on the real tape it keeps growing for 5–60 seconds, by roughly the same amount at 1 bp and at 4 bps.

The decomposition explains the economics. At a 1-bp quote, 18% (BTC/USDT) to 63% (LTC/BTC) of all adverse selection is information; the rest is the price having to move to reach the quote. A quote is profitable gross only where the half-spread exceeds both: from about 6 bps (ETH/BTC) and 8 bps (BTC/USDT, ETH/USDT) to 12 bps (DOGE/USDT, LTC/BTC), where a quote is filled 1–15 times an hour.

### 6.3 Why GLFT loses, and why knowing the curve did not help

![Strategies](figures/fig3_strategies.png)

<!--T:strat-->
| Pair | Fee (bps) | FIX | GLFT | TA | GLFT fills/day | TA fills/day | GLFT gross edge: half-spread − AS (bps/fill) |
|---|---|---|---|---|---|---|---|
| BTC/USDT | 0 | 149 [5, 294] | −14 [−147, 163] | −455 [−625, −288] | 519 | 1,351 | −0.03 |
| BTC/USDT | 10 | 43 [3, 98] | −59 [−94, −29] | −91 [−197, −23] | 12 | 13 | 4.13 |
| ETH/USDT | 0 | 61 [−180, 292] | −321 [−465, −129] | −534 [−734, −367] | 822 | 744 | −0.40 |
| ETH/USDT | 10 | 2 [−54, 55] | −152 [−222, −97] | −109 [−208, −38] | 17 | 11 | 1.44 |
| DOGE/USDT | 0 | 223 [−74, 624] | −25 [−48, −5] | −838 [−1,179, −541] | 17 | 892 | −0.60 |
| DOGE/USDT | 10 | 56 [−9, 142] | −27 [−48, −12] | −432 [−881, −149] | 3 | 44 | 2.37 |
| ETH/BTC | 0 | 34 [−57, 121] | −62 [−93, −26] | −113 [−184, −53] | 217 | 207 | −0.30 |
| ETH/BTC | 10 | 9 [−16, 41] | −33 [−48, −20] | −36 [−68, −12] | 5 | 5 | 3.90 |
| LTC/BTC | 0 | 144 [4, 303] | −24 [−37, −13] | −114 [−184, −58] | 5 | 74 | −2.59 |
| LTC/BTC | 10 | 49 [6, 104] | −14 [−28, −3] | −39 [−66, −17] | 1 | 5 | 0.13 |
<!--/T:strat-->

GLFT is calibrated honestly out of sample and still loses gross on four of five pairs: its fill-intensity curve correctly predicts *how often* it is filled at each depth, but its model has no term for the information toll, so it quotes where the half-spread (0.3–2.6 bps short of the realised adverse selection per fill) cannot pay for it. The exception confirms the rule: on BTC/USDT, where the toll is only 0.3 bps, GLFT's half-spread and its adverse selection are equal to within 0.03 bps. In the null world the same half-spreads would be profitable (null gross P&L per fill is positive from about 1.5–2 bps of half-spread up), so it is the information toll, not the mechanics, that turns GLFT's book from a small gain into a loss.

The toxicity-aware quoter was supposed to fix this by quoting wider where it predicted more toxicity, and withdrawing when no depth paid. At zero fee it does worse on every pair: it often quotes *tighter* than GLFT (BTC/USDT: 1,351 fills a day against GLFT's 519; DOGE/USDT: 892 against 17) at half-spreads its model believes are safe, and the realised adverse selection per fill exceeds the half-spread by 0.5–1 bp. Its model therefore under-predicts toxicity exactly where it chooses to quote. The most likely mechanism is a winner's curse in the quote choice: picking, every second, the depth with the highest *predicted* edge selects the states in which the regression's error is most favourable, so realised edge falls short of predicted edge; a flat toll that the regression tries to explain with order-flow features leaves mostly noise to select on. With a 1–2 bp fee, which makes TA withdraw more often, it beats GLFT on 76–84% of days for ETH/USDT and ETH/BTC and on average (+19 to +75 bps per session), but not on BTC/USDT, DOGE/USDT or LTC/BTC (§7).

A fixed quote chosen on past days (FIX) is the only strategy with a positive point estimate on every pair, with very wide intervals. It settles on deep quotes (filled 24–354 times a day at zero fee, one to four times a day at 10 bps), where per-fill P&L is positive because the fills come mostly from sweeps through deep levels that revert within the second (the wick effect of Appendix A.2, present in the null world too).

### 6.4 Crashes

![Stress](figures/fig4_stress.png)

<!--T:stress-->
| Pair | Regular days: median AS/σ | Stress days: median AS/σ | Stress days below the regular median |
|---|---|---|---|
| BTC/USDT | 1.40 | 0.71 | 7 of 8 |
| ETH/USDT | 1.35 | 1.10 | 5 of 7 |
| DOGE/USDT | 1.58 | 0.76 | 6 of 7 |
| ETH/BTC | 2.04 | 0.92 | 11 of 12 |
| LTC/BTC | 1.95 | 1.25 | 9 of 12 |
<!--/T:stress-->

Measured in units of trailing one-minute volatility, a quote at 1σ (or 0.5σ) is filled by *less* toxic flow on crash days than on ordinary days: the point estimate is negative on every pair, significantly so for LTC/BTC (and ETH/BTC at 0.5σ). In bps the losses on crash days are of course larger, but volatility rises more than toxicity. A plausible reading, not tested here, is that during a crash a larger share of the extreme prints are forced sweeps (liquidations) that revert, which is what a resting order wants to meet. This contradicts the common intuition, and H6 as pre-registered, but it agrees with the broader pattern of this portfolio that crash-day costs scale with volatility rather than jumping beyond it ([project 29](../29-execution-impact-model-risk/) finds the *taker's* impact per unit of volatility rising 2.9–3.5× in the same windows, consistent with a maker being paid by takers who sweep the book).

![Through time](figures/fig6_through_time.png)

Year by year (figure 6), adverse selection at a 4-bp quote stays at or above the half-spread on every pair from 2022 on, with one telling exception: BTC/USDT in 2022–2023 (0.85 and 0.98 of the half-spread), the period in which Binance charged no trading fee on BTC spot pairs and the tape filled with fee-free, uninformed volume; while fills at that depth fell by an order of magnitude on ETH/BTC and LTC/BTC: the business of resting orders a few bps away has become both rarer and no more profitable.

## 7. Robustness and ablations

![Ablations](figures/fig5_ablations.png)

<!--T:abl-->
| Variant | BTC/USDT | ETH/USDT | DOGE/USDT | ETH/BTC | LTC/BTC |
|---|---|---|---|---|---|
| GLFT (baseline) | −14 [−147, 163] | −321 [−465, −129] | −25 [−48, −5] | −62 [−93, −26] | −24 [−37, −13] |
| no inventory skew | 171 [−66, 420] | −218 [−540, 91] | 86 [−44, 208] | 78 [−69, 218] | 9 [−22, 43] |
| quotes 1 s stale | −731 [−887, −585] | −1,582 [−1,953, −1,278] | −55 [−80, −34] | −211 [−268, −161] | −27 [−40, −15] |
| quotes 5 s stale | −1,794 [−2,141, −1,472] | −3,166 [−3,780, −2,606] | −134 [−168, −103] | −458 [−576, −344] | −34 [−49, −21] |
| touch fill rule | 88 [−49, 273] | −115 [−276, 100] | 12 [−20, 48] | 70 [24, 121] | 61 [23, 101] |
| fee-blind at 10-bp fee | −5,214 [−6,474, −4,123] | −8,584 [−10,864, −6,604] | −194 [−240, −151] | −2,236 [−2,979, −1,559] | −71 [−96, −50] |
| TA (baseline) | −455 [−625, −288] | −534 [−734, −367] | −838 [−1,179, −541] | −113 [−184, −53] | −114 [−184, −58] |
| TA, no skew | −749 [−1,211, −324] | −1,198 [−1,888, −666] | −621 [−1,022, −252] | −178 [−358, −23] | 3 [−141, 142] |
| TA, 1 s stale | −968 [−1,223, −744] | −1,089 [−1,687, −683] | −1,244 [−1,794, −790] | −186 [−288, −103] | −137 [−211, −78] |
| TA, touch fill rule | −354 [−494, −203] | −438 [−612, −294] | −73 [−569, 524] | −8 [−60, 42] | 1 [−52, 49] |
<!--/T:abl-->

Mean P&L per session (bps of one lot), zero fee unless stated, 95% CIs.

* **Latency.** Quoting from information one or five seconds old multiplies GLFT's loss by up to 5× and 10× (ETH/USDT: −321 → −1,582 → −3,166; LTC/BTC, where the tape is slow, only 1.1× and 1.4×). Stale quotes are picked off: the information toll grows with the age of the quote, which is the classic latency-arbitrage channel and a second, independent sign that fills carry information.
* **Fill rule.** Counting a fill when the price only *touches* the quote (queue-optimistic) turns GLFT's loss into a small gain on four of five pairs. The touch rule credits fills that a real resting order at the back of the queue would not get, so this is an upper bound; the strict rule is the honest one, and the headline conclusions do not depend on it (TA still loses or ties).
* **Inventory skew.** Removing GLFT's inventory skew *raises* mean P&L on every pair (GLFT − GLFT-ns is negative on every pair; see the paired tests below): the skew makes the quoter lean against the order flow, which is precisely the toxic direction. Inventory risk at ±10 lots for six hours is small compared to the toll.
* **Fees.** A quoter that ignores a 10-bp fee loses 70–8,600 bps per session; fee-aware quoting reduces it to −14 to −152 by withdrawing most of the time.
* **Null world.** By construction it removes all predictability; the null post-fill drift is 0.00–0.03 bps on every pair (§6.1), a direct check of the null's implementation.
* **Time.** Figure 6 shows the toll and the break-even depth are not a feature of one regime: AS at a 4-bp quote is at or above the half-spread in every year from 2022 on, except BTC/USDT during its zero-fee period.

Paired strategy tests (difference in mean P&L per session, share of days the first beats the second):

<!--T:tests-->
| Comparison | Fee | BTC/USDT | ETH/USDT | DOGE/USDT | ETH/BTC | LTC/BTC |
|---|---|---|---|---|---|---|
| TA − GLFT | 0 | −440 (win 37%) | −213 (win 59%) | −813 (win 20%) | −51 (win 70%) | −90 (win 34%) |
| TA − GLFT | 1 | −293 (win 52%) | 51 (win 80%) | −937 (win 27%) | 19 (win 76%) | −92 (win 41%) |
| TA − GLFT | 2 | −187 (win 65%) | 75 (win 80%) | −931 (win 33%) | 39 (win 84%) | −84 (win 42%) |
| TA − FIX | 0 | −604 (win 17%) | −595 (win 22%) | −1,061 (win 12%) | −147 (win 28%) | −258 (win 20%) |
| GLFT − GLFT-ns | 0 | −186 (win 34%) | −103 (win 38%) | −111 (win 32%) | −140 (win 42%) | −33 (win 26%) |
| TA − TA-ns | 0 | 294 (win 47%) | 664 (win 55%) | −217 (win 40%) | 65 (win 39%) | −117 (win 23%) |
<!--/T:tests-->

## 8. Limitations

* **No order book.** The public archive has trades, not quotes, so the mid is a trade-based proxy and queue position is unknown. The strict trade-through rule is conservative for fill *rates*; whether it is conservative for adverse selection is less clear (fills at exactly the quote, which it drops, are probably less toxic than fills by trades going through it), so absolute AS levels may be overstated by a fraction of a bp at the touch. The real-minus-null comparison is robust to this because both worlds use the same rule.
* **One-lot, one-second, price-taker maker.** Quotes are small, refresh once a second, and do not affect the tape. Real market makers quote size, refresh in microseconds, and their own quotes change who trades. The latency ablation shows the direction of the error: faster quoting reduces the toll.
* **Sampling.** Every 27th day, six hours per day (Amendment 1), because the data had to be processed inside a browser tab. One BTC/USDT day (2022-11-06, about 60 MB) failed to download and is missing; DOGE/USDT starts at its July-2019 listing. 93 evaluation days per pair give tight intervals for per-fill quantities (hundreds of thousands of fills) but wide ones for per-session P&L. Days are treated as independent; with 27 days between them this is reasonable but unverified for slow regime changes.
* **Null world.** The sign flip destroys predictability *and* every other dependence across seconds (including the bid-ask bounce of the trade-based mid), and null quotes are off-grid. We compare at the same effective half-spread to deal with the tick, but the interpolation in log half-spread is an assumption, and on LTC/BTC the real curve starts at 2 bps, so the comparison there rests on the null curve above 2 bps only.
* **Post-hoc toll.** The information toll and its slope (H1′) were added after the referee review, to explain H1–H2; they are labelled as such and not used to claim new confirmatory results.
* **Strategy design.** TA uses one linear regression family; a better toxicity model could do better, and the winner's-curse explanation of its failure is a hypothesis, not tested here. GLFT's γ for LTC/BTC is at the top of the grid (10) because GLFT lost at every γ in the 2019 burn-in.
* **Stress window.** For comparability H6 uses the same 12:00–18:00 UTC window on stress days as on regular days, and the most violent hour of some crashes fell outside it; with few fills at a 1σ quote, four or five stress days of each USDT pair drop out at that depth (the 0.5σ row keeps all twelve). The BTC/USDT *means* are distorted by a few days on which the trailing one-minute σ is near zero; the medians in §6.4 are the robust summary.
* **"Best strategy" in H5** is picked after the fact among all strategies, which biases its mean upward; this makes the failure to reject H5 conservative.
* **Crypto, not equities; no 2008.** Binance spot starts in 2017, so the stress set covers 2020–2025 crypto crashes (COVID, May 2021, LUNA, FTX, SVB/USDC, August 2024, April and October 2025) but no 2008. Maker fees, tick sizes and the share of retail flow differ across venues; the numbers are specific to this exchange.
* **Data not redistributed.** The raw tape is free at data.binance.vision; the repository ships the per-day sums from which every table is rebuilt, and the code that produced them.

## 9. Conclusion

Quote depth changes *how much* a market maker loses per fill to a price that moves against her, but most of that change is the arithmetic of being filled: in a world without information a passive fill is a fair bet at every depth. The part that is information, measured against a sign-randomised null world at the same effective half-spread, is a nearly flat toll of 0.3–3.3 bps per fill on Binance spot, ranked by liquidity. That toll is what the Avellaneda-Stoikov/GLFT model leaves out, and wherever it exceeds about half a basis point it makes the textbook quoter lose gross out of sample; in the deepest market, BTC/USDT, the quoter only breaks even. Trying to quote around it with an order-flow toxicity model made things worse, crash days were no more toxic per unit of volatility, and nothing survived a retail maker fee. The practical reading for anyone building a market-making bot: the edge is not in choosing depth cleverly, it is in what sets the toll (latency, fees and rebates, and which flow you are allowed to meet).

## References

* Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance* 8(3), 217–224.
* Brogaard, J., Hendershott, T. and Riordan, R. (2014). High-frequency trading and price discovery. *Review of Financial Studies* 27(8), 2267–2306.
* Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
* Cartea, Á., Jaimungal, S. and Ricci, J. (2014). Buy low, sell high: a high frequency trading perspective. *SIAM Journal on Financial Mathematics* 5(1), 415–444.
* Glosten, L. R. (1994). Is the electronic open limit order book inevitable? *Journal of Finance* 49(4), 1127–1161.
* Glosten, L. R. and Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics* 14(1), 71–100.
* Guéant, O. (2017). Optimal market making. *Applied Mathematical Finance* 24(2), 112–154.
* Guéant, O., Lehalle, C.-A. and Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the market making problem. *Mathematics and Financial Economics* 7(4), 477–507.
* Hasbrouck, J. (1991). Measuring the information content of stock trades. *Journal of Finance* 46(1), 179–207.
* Ho, T. and Stoll, H. R. (1981). Optimal dealer pricing under transactions and return uncertainty. *Journal of Financial Economics* 9(1), 47–73.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
* Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica* 53(6), 1315–1335.
* Makarov, I. and Schoar, A. (2020). Trading and arbitrage in cryptocurrency markets. *Journal of Financial Economics* 135(2), 293–319.
* Menkveld, A. J. (2013). High frequency trading and the new market makers. *Journal of Financial Markets* 16(4), 712–740.
* Sandås, P. (2001). Adverse selection and competitive market making: empirical evidence from a limit order market. *Review of Financial Studies* 14(3), 705–734.

## Appendix A. Derivations

**A.1 The null world has no post-fill drift.** Condition on the real path (so the moves x_s = log m_s − log m_{s−1}, ranges and volumes are fixed) and let ε_s be i.i.d. Rademacher signs, independent of it. The null filtration 𝓕̃_t is generated by (ε_u x_u, mirrored ranges and volumes)_{u ≤ t}; ε_s for s > t is independent of 𝓕̃_t. Hence E[log m̃_{t+τ} − log m̃_t | 𝓕̃_t] = Σ_{s=t+1}^{t+τ} x_s E[ε_s] = 0. Any fill event in the null world is 𝓕̃_t-measurable (it uses the quote set from 𝓕̃_{t−1} and the mirrored prints of second t), so the expected log post-fill drift conditional on a fill is zero. In price terms E[e^Y] − 1 ≈ ½Var(Y) with Y the 60-s log move: for a 60-s volatility of 5–20 bps this is below 0.01 bps. ∎

**A.2 With a continuous martingale mid, a passive fill is a fair bet at every depth.** Let M be a continuous martingale started at m_0 (the mid when the bid b = m_0(1 − δ) is posted) and let the bid be filled at the first passage time T_b = inf{s : M_s ≤ b}. On {T_b ≤ Δ}, M_{T_b} = b by continuity. For any bounded horizon u ≥ T_b, optional stopping gives E[M_u − b | 𝓕_{T_b}] = M_{T_b} − b = 0, so E[π | fill] = 0, i.e. the expected adverse move equals the half-spread exactly, whatever δ. For a Brownian mid over a one-second window the reflection principle makes it explicit: with a = m_0 − b and s = σ√Δ, P(fill) = 2Φ(−a/s) and E[M_Δ − m_0 ; fill] = −sφ(a/s) + [sφ(a/s) − 2aΦ(−a/s)] = −2aΦ(−a/s), so E[M_Δ − m_0 | fill] = −a: the within-second move alone takes back the whole half-spread. Three features of the real tape break the identity, and they are the reason the mechanical curve is measured in the null world rather than taken as the diagonal: prints are discrete (the path is observed only through trades), the mid is a trade-based proxy (bid-ask bounce), and the price can trade through b in a brief sweep and close the second well above it (a *wick*), which favours the maker. The null world keeps the joint law of each second's range and close, so it keeps the wicks; that is why the empirical null curve lies below the diagonal at deep quotes (a deep resting order mostly gets filled by sweeps that revert). ∎

**A.3 GLFT closed form (sketch).** With mid dS = σ dW, Poisson fills at λ(δ) = A e^(−kδ), CARA utility −e^(−γ(X+qS)) and an infinite horizon with inventory penalty, the value function u(t, x, q, s) = −e^(−γ(x+qs)) θ_q(t) reduces the HJB equation to a system of ODEs for θ_q. Guéant, Lehalle and Fernandez-Tapia (2013) show that its asymptotic solution gives δ^b(q) = (1/γ)ln(1+γ/k) + (2q+1)ω/2 with ω as in §4.4 (Guéant 2017, eq. 4.6 with ξ = γ); the first term is the risk-neutral monopolist's half-spread 1/k when γ → 0, and ω is the per-lot inventory skew. The only place where information could enter is λ(δ); the mid's dynamics are independent of the fills, so the model's expected adverse selection is zero by construction, in contrast with A.2, where the fill is triggered by the path itself.

**A.4 Bootstrap of ratios.** For a pair and depth, with per-day sums (N_d fills, X_d = Σ adverse), the estimate is θ̂ = Σ X_d / Σ N_d; a bootstrap draw resamples days with replacement and recomputes the ratio, so days with more fills get more weight exactly as in the point estimate. The two-sided p-value is 2·min(P*(θ* ≤ 0), P*(θ* ≥ 0)) floored at 1/B. For the information toll, real and null curves are recomputed on the *same* resampled days in every draw (paired bootstrap).

## Appendix B. Referee self-review (issues found and what was done)

1. *"H1 is trivially true."* Yes: Proposition A.2 shows that a martingale mid already produces AS ≈ half-spread. H1 is reported as pre-registered, the post-hoc information toll is the quantity that carries the message, and the title says so.
2. *"The null world is broken on some days."* It was: a missing price in the first second wiped out the null path for about half the days of three pairs. Fixed (Amendment 3), regression test added, the null recomputed for all pairs, real-tape sums verified identical.
3. *"Real and null quotes are not comparable at the same depth."* Real quotes are rounded out to the tick, null quotes are not; all real-vs-null comparisons are made at the same *effective* half-spread (star chart x-axis, toll table).
4. *"H6 divides by the wrong count."* The volatility-scaled AS summed over fills with a defined σ was divided by all fills; corrected to the fills with σ > 0 (changes in the third decimal).
5. *"The TA result could be a fee artefact."* Reported at fees 0, 1, 2, 7.5, 10 and fee-blind; at zero fee TA loses on every pair.
6. *"Touch fills flatter the maker."* Strict trade-through is the headline; touch is an ablation and an upper bound.
7. *"Bootstrap over days ignores intraday dependence."* Days are the resampling unit precisely so that all within-day dependence (fills, inventory) is kept inside a block.
8. *"Figure titles oversell."* Every figure title was rewritten after the results to state what the data show (including the ones that contradict the pre-registered hypotheses).
9. *"Raw data are not in the repository."* They are free and public; the repository ships the per-day sums and the code, `run_all.sh` rebuilds every table and figure from them, and `fetch/` documents the in-browser pipeline.

## Appendix C. Reproducibility

Layout: `src/` (data parsing, simulator, gradient and strategy experiments, statistics, figures, report), `tests/` (9 unit tests: parser equivalence, rolling sums, exact P&L decomposition, martingale benchmark, null-world invariants, simulator accounting, GLFT limits, numba/Python equivalence), `results/export/` (per-day sums from the browser run, the input of stage 2), `results/*.csv` (every table), `figures/`, `fetch/` (the browser pipeline), [PREREGISTRATION.md](PREREGISTRATION.md).


`./run_all.sh` rebuilds every table and figure from `results/export/` (the compact per-day sums written by the browser run) in about 30 seconds and runs the tests. `./run_all.sh --full` reruns stage 1 (gradient and strategy simulations) when the per-second tapes are in `data/tape/`; `fetch/` documents how they were built from the Binance archive inside a browser tab (Pyodide), and why. The raw tape is not redistributed (it is free at data.binance.vision). Seeds are fixed (SEED = 28); the null world uses its own random stream, so fixing it did not change any real-tape number (checked: identical sums on all 11,194 real-tape rows of the three recomputed pairs).
