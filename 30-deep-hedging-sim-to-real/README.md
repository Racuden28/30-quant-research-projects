# Deep Hedging Outside the Simulator

**A neural hedger trained in three worlds and tested on 76 years of real S&P 500 options: what it learns, what survives, and where it breaks**

*Project 30 of [30 Quant Research Projects](../README.md) · Working paper, November 2026*

![Sim-to-real](figures/fig1_sim_to_real.png)

---

## Abstract

Deep hedging (Buehler, Gonon, Teichmann and Wood 2019) replaces the Black–Scholes delta with a neural
network that chooses the hedge position by minimising a risk measure of the final P&L, back-propagated
through a simulated market. The papers that introduced it show large gains over classical rules, but
almost always inside the same simulator the network was trained in. A desk does not hedge simulated
paths. This paper asks how much of the edge survives on real prices, and what the network has actually
learned.

I sell a one-month at-the-money call on every trading day of the S&P 500 from 1950 to 2026 (19,321
options) at the EWMA volatility known that day, and hedge it daily with proportional costs of 0, 5 and
20 bps. The setup is the same as in [project 16](../16-delta-hedging-floor/), whose engine this one
reproduces exactly. In a walk-forward over eight decades, each network is trained only on data before
its test decade, in one of three worlds: a textbook GBM world, a GJR-GARCH-t world fitted by maximum
likelihood, and the real past itself. The same objective, the CVaR95 of the hedging loss, is used to
tune six classical rules: Black–Scholes delta at a fixed or a floating volatility, Leland (1985), calendar,
band and Whalley–Wilmott (1997).

**Main findings**

1. **In its own world, the deep hedger always wins.** It beats the best classical rule tuned in the same
   world in all 8 decades, at every cost, in both simulated worlds. It cuts CVaR95 by 5.6–7.7% (0.8–2.0
   vol points).
2. **On real options most of that edge disappears.** Against the same rules, the real-data gain is
   −1% to +5%. Against the strongest classical benchmark there is, the best rule picked *in hindsight*
   on the test options themselves (it turns out to be Leland's 1985 formula), no deep hedger is
   significantly better after Holm correction, at any cost, from any world. The best point estimate
   is −0.39 vol points (−3%, CI −0.68 to −0.08, Holm p = 0.11), and the GARCH-trained network's point
   estimates are worse than Leland's at 5 and 20 bps.
3. **Depth buys nothing on real data.** No network is significantly better than a linear policy
   trained in the same way. In the GARCH world the network is significantly *worse* than its linear
   twin at 5 and 20 bps (+0.63 and +0.82 vol points of CVaR, Holm p = 0.03). The best real-data
   policy in the study is the linear one trained on history: 13.34 at 5 bps and 16.45 at 20 bps,
   against 13.76 and 17.00 for Leland.
4. **What the network learns is a lean, not a better delta.** It holds 0.04–0.06 less stock than
   Black–Scholes on average, the same sign and size as the leverage-effect correction of the
   minimum-variance delta in project 16, rediscovered from prices alone (with a different shape: less
   stock in the money, more far out of the money). A five-parameter linear lean, traded daily, matches the history-trained
   network's real-data CVaR to within 0.01–0.18 vol points (Section 6), although it copies only about
   two thirds of its daily trades. The lean is a bet on crashes: options
   sold in Sep–Dec 2008 and Feb–Apr 2020 earned about 9 vol points more each than with the daily delta,
   while the CVaR was 2–3 vol points worse than Leland's in the 1960s, 1970s and 1980s. The lean never lowers
   the spread. At zero cost every learned policy has a *higher* standard deviation than the daily delta
   (+2% to +9%), so none of them gets under the floor measured in project 16.
5. **Trained on the real past, it breaks out of distribution.** Applied with no retraining to crude
   oil options sold in March 2020, at a quoted volatility of 121% (the S&P's highest ever is 96%),
   the history-trained network held up to 537 units of the underlying per option. Its CVaR on USO is
   504 vol points, against 29 for the daily delta. The networks trained in simulated worlds saw the
   same range of quotes but far more varied paths; they stay within 0.34 of delta on every ETF and decade
   and transfer without incident.
   Clipping the position to [0, 1] cuts the damage on USO from 504 to 49 vol points but does not
   remove it.
6. **Tuning classical rules on the past is not safe either.** The classical rule picked on the real
   training windows of each decade (a floating-vol delta or a Whalley–Wilmott band before 2000) does worse out of sample than the untuned daily delta
   (15.16 against 13.92 at 5 bps). Comparing a network against that benchmark would show a "significant"
   11% gain (Holm p = 0.0045 for the GBM network, 0.09 for the history one) that is really the benchmark's
   selection error.

The verdict for a practitioner is narrow. On the S&P 500, with one hedge instrument, deep hedging is a
data-hungry way to arrive at Leland's cost-adjusted delta plus a linear lean below it, and it needs guardrails
outside its training range.

---

## 1. Motivation and question

[Project 16](../16-delta-hedging-floor/) showed that about 80% of the risk of a daily delta hedge on the
S&P 500 is a floor that rebalancing cannot remove: the volatility the option was sold at was not the one
the month delivered, plus jumps. Two levers remained: which delta to use (a minimum-variance delta cut
terminal variance by 23%) and how to trade around costs (a band beat calendar rules). Deep hedging
promises to pull both levers at once, optimally, without a model: give a network the state, a cost and a
risk measure, and let it find the policy.

The evidence for that promise is almost entirely simulated. Buehler et al. (2019) train and test in Heston
and Black–Scholes worlds. Later work adds GANs or market generators to make the simulator more realistic,
but the test set is still drawn from the generator. A hedger that has learned the quirks of its simulator
will look excellent on more paths from that simulator. That is the same failure as in-sample
overfitting, one level up. Robotics calls it the **sim-to-real gap**.

**Question.** How much of deep hedging's advantage over the best classical rules survives on real price
paths, out of sample, with costs? And what does the network learn that a classical rule does not
already do?

### Hypotheses (written down before the real-data evaluation)

* **H1** In its own training world, the deep hedger beats the best classical rule tuned in that world.
* **H2** On real S&P 500 options the gain is smaller than in the training world, for every world.
* **H3** At zero cost, no hedging policy in the underlying gets below project 16's floor: the deep
  hedger cannot materially lower the standard deviation of the daily-delta P&L.
* **H4** The network's decisions can be copied by a simple rule (a no-trade band around a shifted delta)
  that loses little when it hedges on its own.
* **H5** Policies trained on the S&P 500 hedge other asset classes no worse than classical rules.

---

## 2. Design

### 2.1 The book and the engine

Same contract as project 16. The desk sells one 21-trading-day at-the-money European call at the EWMA
volatility (λ = 0.94) known at the close of the sale day and holds `pos` units of the underlying. Rates
and dividends are set to zero, so the hedge instrument is the forward. Every day at the close the policy
chooses a new position. Costs are κ bps of notional per unit traded, including the set-up and unwind trades. P&L is
divided by the option's vega at inception and multiplied by 100, so it is in **vol points**.

`src/hedger.py` is a torch re-implementation of project 16's engine. A test checks that it gives the same
P&L to 1e-8 for daily, calendar and band rules, with and without costs (`tests/test_hedger.py`). The
same loop serves every policy, classical or learned, so the gradient of the final P&L can flow back
through all 21 decisions.

### 2.2 Policies

| Policy | What it does | Tuned? |
|---|---|---|
| BS daily | Black–Scholes delta at the sold-at vol, every day | no |
| BS floating | BS delta at today's EWMA vol | no |
| Weekly | BS delta every 5 days | no |
| Leland (1985) | BS delta at σ√(1 + √(2/π)·2κ/(σ√Δt)) | no |
| Calendar | BS delta every h ∈ {1,2,3,5,7,10} days | h |
| Band | Back to delta when \|delta − pos\| > b, b ∈ [0, 0.3] | b |
| Whalley–Wilmott | No-trade band of half-width (1.5·κSΓ²/γ)^⅓, trade to the edge | γ (19 values, 10⁻³–10³) |
| **Linear** | pos = BS delta + w·x | learned |
| **Deep** | pos = BS delta + MLP(x), 2 × 64 SiLU, ensemble of 3 seeds | learned |

The learned policies see eight inputs x, all known at today's close: standardised moneyness, share of
life left, the sold-at vol, log(today's EWMA / sold-at vol), the distance of the current position from
delta, delta itself, the cost level, and the expected one-day move of delta (Γ·S·σ√Δt). The output
layer starts at zero, so every learned policy starts as the daily BS delta. The cost is an input, so one
network covers all costs. It is trained on κ ∈ {0, 1, 2, 5, 10, 20, 40} bps simultaneously.

**Objective.** Mean over the seven cost levels of the CVaR95 of the loss (−P&L), each level with its own
tail. Adam, learning rate 2·10⁻³ with cosine decay, 1,000 steps, batches of 512 paths per cost level,
gradient clipping at 5. The weights kept are those with the best validation objective (checked every
100 steps). Every classical rule is tuned on the same objective, on the same training data, at each
evaluation cost.

### 2.3 Training worlds

Each is built **only from S&P 500 data before January 1 of the test decade** (`src/worlds.py`).

* **GBM.** Each path has a constant volatility drawn from the past EWMA distribution, and the option
  is sold at exactly that volatility. It is the textbook world, where BS delta is optimal at zero cost.
* **GJR-GARCH(1,1)-t,** fitted by maximum likelihood to the demeaned past returns (`results/garch_fits.csv`:
  α ≈ 0.03–0.04, γ ≈ 0.08–0.10, β ≈ 0.91–0.92, ν rising from 4.5 to 6.2 across folds). Paths start from
  the fitted conditional variance and the EWMA of a randomly drawn past day. This is the model that
  forecasts best in [project 01](../01-monte-carlo-calibration/) and reproduces the hedging floor in
  project 16. 200,000 training paths, 20,000 validation paths and 50,000 test paths per fold.
* **History.** Every overlapping 21-day window of real returns before the fold (5,400 to 23,000),
  with the sample mean return removed so the network cannot learn to harvest the equity premium. The
  last 15% of windows, after a gap of 21 windows, validate (time-ordered, no shared days).

### 2.4 Walk-forward and evaluation

Eight folds, test decades 1950s, 1960s, …, 2010s and 2020–2026. For fold f, training uses rows dated
before Jan 1 of year f, and testing uses every real option sold in [f, f+10). A test checks that no
training window touches the test decade (`test_no_look_ahead`). 3 worlds × 8 folds × (linear + 3 seeds
+ ablations) = 136 trainings.

Each policy is scored on (a) fresh paths of its own world ("in-world"), (b) real S&P 500 options and
(c) real options on seven ETFs from [project 01](../01-monte-carlo-calibration/) (SPY, EEM, HYG, USO,
TLT, GLD, URA, total-return prices, sale dates 2006–2026, same folds). Inference uses the S&P-trained
networks with no retraining.

**Statistics.** The headline metric is CVaR95 of the loss in vol points (lower is better). Differences
between policies are paired, on the same options, with moving-block bootstrap CIs (126-day blocks,
2,000 resamples), as in project 16. p-values are two-sided from the recentred bootstrap distribution. Holm
corrections are applied within each family of comparisons (`results/tests_spx.csv`, column `p_holm`).

### 2.5 Data

| Series | Period | Source |
|---|---|---|
| S&P 500 price index (^GSPC) | 1928-01 to 2026-11-17 | Yahoo, same file as projects 03 and 16 |
| SPY, EEM, HYG, USO, TLT, GLD, URA total-return log returns | 2006-04 to 2026-11-20 | Yahoo, same file as projects 01 and 16 |

Reusing the universe is deliberate. These are the same options whose hedging floor project 16 measured.
The 1928–1949 data is used only for training (the first test decade is the 1950s), so the 1929 crash
is in every training set and in no test set.

---

## 3. Result 1: the sim-to-real gap (H1, H2)

Gain of the deep hedger over the best classical rule tuned in the same world, CVaR95 of the loss
(`results/sim_to_real_gap.csv`):

| World | Cost | In-world gain | Decades won (of 8) | Real S&P gain (95% CI, vol points) |
|---|---|---|---|---|
| GBM | 0 | 7.7% | 8 | 3.2% (0.10 to 0.71) |
| GBM | 5 bps | 7.3% | 8 | 1.9% (−0.11 to 0.60) |
| GBM | 20 bps | 6.6% | 8 | −0.7% (−0.54 to 0.27) |
| GJR-t | 0 | 5.6% | 8 | 4.6% (−0.15 to 1.38) |
| GJR-t | 5 bps | 6.2% | 8 | 0.9% (−0.67 to 0.90) |
| GJR-t | 20 bps | 6.7% | 8 | 0.2% (−1.30 to 1.32) |
| History | 0 | 11.3% | 6 | 3.1% (−0.71 to 1.79) |
| History | 5 bps | 21.1% | 8 | 11.1% (0.40 to 2.98) |
| History | 20 bps | 15.4% | 7 | 8.9% (0.33 to 2.99) |

**H1 holds** in both simulated worlds without exception (8 of 8 decades at every cost). **H2 holds**
for all nine cells. In the simulated worlds the real-data gain is a fifth to a half of the in-world gain at zero cost, and
close to zero at 20 bps. The "history" world looks better, but its benchmark is the classical rule
tuned on the real past, and that benchmark is itself poor out of sample (Result 2).

The fair question is therefore not "does the network beat a rule tuned the way it was trained" but "does
it beat the best classical rule there is". Section 4 answers it.

---

## 4. Result 2: against the best classical rule, nothing is significant

The hardest benchmark I can build is the classical rule with the lowest CVaR **on the real test options
themselves**, chosen from the whole grid (34 rules) after seeing the results. It uses look-ahead on
purpose, so it is an upper bound on what classical tuning could do. It picks a 0.02 band at zero cost
and Leland's formula at 5 and 20 bps (`results/hindsight_grid.csv`).

All real S&P 500 options sold 1950–2026, 19,321 per cost (`results/real_summary_spx.csv`):

| Policy | CVaR95, 0 | CVaR95, 5 bps | CVaR95, 20 bps | Std, 5 bps | Mean, 5 bps |
|---|---|---|---|---|---|
| BS daily | 12.66 | 13.92 | 17.84 | 5.77 | −0.77 |
| Weekly | 19.36 | 20.24 | 22.95 | 7.93 | −1.18 |
| **Leland (best in hindsight at 5/20 bps)** | 12.66 | **13.76** | **17.00** | 5.77 | −0.78 |
| Best classical, tuned on the real past | 12.72 | 15.16 | 18.26 | 6.25 | −1.21 |
| Deep, GBM world | **12.25** | 13.50 | 17.11 | 6.10 | −0.82 |
| Deep, GJR-t world | 12.78 | 14.38 | 17.50 | 6.56 | −1.13 |
| Deep, history | 12.33 | 13.48 | 16.64 | 6.13 | −1.15 |
| Linear, history | 12.38 | **13.34** | **16.45** | 6.00 | −1.12 |

Paired differences against the hindsight-best rule, vol points of CVaR (`results/tests_spx.csv`, family
`vs_hindsight`, Holm over 9):

| Deep hedger trained in | 0 | 5 bps | 20 bps |
|---|---|---|---|
| GBM | −0.39 (−0.68 to −0.08), Holm p 0.11 | −0.26 (−0.60 to 0.11), 1.00 | +0.12 (−0.27 to 0.53), 1.00 |
| GJR-t | +0.14 (−0.57 to 0.92), 1.00 | +0.62 (−0.21 to 1.61), 1.00 | +0.51 (−0.39 to 1.47), 1.00 |
| History | −0.31 (−1.78 to 0.98), 1.00 | −0.28 (−1.67 to 1.20), 1.00 | −0.36 (−1.78 to 1.07), 1.00 |

None survives Holm. The only unadjusted p below 0.05 is the GBM network at zero cost (p = 0.013). It is
the cell where a GBM-trained network should be identical to the BS delta, and its gain comes from a small
lean below delta (Section 6). The linear policy trained on history has the lowest point estimates
at 5 and 20 bps (−0.41 and −0.55, unadjusted p 0.25 and 0.09).

**Tuning on the past backfires.** The classical rule that wins on the training windows of each decade
loses out of sample. At 5 bps it is 1.2 vol points worse than the untuned daily delta: in the 1960s–80s
folds it picked floating-vol deltas or wide Whalley–Wilmott bands. Against *that* benchmark, the
GBM network looks 11% better with Holm p = 0.0045 (`family = primary`). Anyone comparing a deep hedger to
"classical rules calibrated on the same data" can report a significant win that is only the benchmark's
own selection error.

**Depth.** The linear policy matches the network in every world (`family = depth`, no difference
significant except in the GJR world at 5 and 20 bps, where the network is worse by 0.63 and 0.82 vol
points, Holm p 0.032 and 0.027). The extra capacity fits the GARCH simulator's quirks and those do not
carry over to real prices.

**Seeds.** CVaR on real data varies by 0.04–0.19 vol points across three seeds in the simulated worlds,
and by 0.41–0.51 in the history world, where training data is scarce (`results/seeds.csv`). The
ensembles are within 0.03 of their best member.

---

## 5. Result 3: decade by decade, and in the crashes

![By decade](figures/fig2_by_decade.png)

Against Leland at 5 bps (`results/by_decade_spx.csv`), the history-trained network is better by 3.2 vol
points in the 2000s, 1.8 in the 2020s and 1.9 in the 1950s, and worse by 2.1 in the 1960s, 3.1 in the 1970s
and 2.6 in the 1980s. The pooled difference is small because two opposite bets cancel. The GBM network
is the most stable, within ±1.6 of Leland in every decade.

![Stress windows](figures/fig6_stress_windows.png)

Mean P&L of options sold in each window, 5 bps (`results/stress_windows.csv`; descriptive, 62–209
heavily overlapping options, no tests):

| Window | BS daily | Leland/hindsight | Deep GBM | Deep GJR-t | Deep history |
|---|---|---|---|---|---|
| Sep–Nov 1987 | 16.8 | 16.7 | 19.4 | 12.7 | 11.3 |
| Sep–Dec 2008 | 4.3 | 4.3 | 4.9 | 4.8 | **13.2** |
| Feb–Apr 2020 | 8.3 | 8.1 | 9.0 | 4.2 | **17.3** |
| Jan–Oct 2022 | −2.4 | −2.4 | −2.6 | −2.5 | −1.9 |

In 2008 and 2020 the history network earned about 9 vol points more per option than every classical
rule, with less spread (25.3 against 26.8 in 2008, 21.9 against 28.9 in 2020). In 1987 it earned 5 less. The pattern is what a lean below delta does: a short
call hedged with less stock loses less when the index collapses, and gives up drift when it rises.

---

## 6. Result 4: what the network learned (H3, H4)

![Policy surface](figures/fig3_policy_surface.png)

**The lean.** On real test options the history network holds 0.04–0.08 less stock than BS delta depending
on the decade (0.05–0.06 on average), and the GARCH network 0.02–0.06 less (`results/distill.csv`, column `lean_net`). Figure 3 shows its shape: with the hedge sitting on delta,
the network holds 0.05–0.14 *less* stock than delta when the option is in the money and up to 0.05 (history)
or 0.11 (GARCH world) *more* when it is far out of the money. Averaged over the real paths the lean is
negative. Project 16 found the same sign and order of magnitude (−0.1 at the money) for the
minimum-variance delta, which corrects delta for the leverage effect using VIX. The network finds a
similar correction from prices alone, though its shape differs: the minimum-variance correction is
largest at the money, the network's in the money. Removing today's EWMA volatility from the inputs changes nothing (−0.09 to +0.03 vol points,
not significant), so the network does not use the volatility state beyond what the moneyness and delta
already carry.

**The copy.** I fitted three simple rules to imitate the network's decisions on its own world's
validation paths (no test data), then let each copy hedge the real test options on its own
(`src/distill.py`, Figure 4):

![Figure 4. What a simple rule can copy from the network](figures/fig4_distillation.png)

| Copy of the network trained in | Cost | Rule | R² of daily trades (days 1–20) | CVaR network | CVaR copy, hedging alone |
|---|---|---|---|---|---|
| History | 0 | lean only (5 parameters, trades daily) | 0.66 | 12.28 | **12.29** |
| History | 5 bps | lean only | 0.65 | 13.42 | **13.46** |
| History | 20 bps | lean only | 0.64 | 16.58 | **16.76** |
| History | 5 bps | band around delta (3 parameters) | 0.70 | 13.42 | 14.51 |
| History | 5 bps | leaning band (8 parameters) | 0.80 | 13.42 | 14.11 |
| GJR-t | 0 | band around delta | 0.64 | 12.84 | 13.14 |
| GJR-t | 5 bps | band around delta | 0.60 | 14.46 | **14.40** |
| GJR-t | 20 bps | band around delta | 0.56 | 17.58 | **17.11** |
| GJR-t | 5 bps | leaning band | 0.79 | 14.46 | 15.72 |

Means over the eight decades. Full grid in `results/distill.csv`.

**H4 holds for results, not for decisions.** No simple rule copies the network's day-to-day trades
well: the best R² is 0.75–0.84, for the 8-parameter leaning band. But the network's *performance* can be
copied. Five numbers (a linear lean below delta, traded daily) reproduce the history network's real-data
CVaR to within 0.01, 0.04 and 0.18 vol points at 0, 5 and 20 bps. A plain 3-parameter band around delta
does slightly *better* than the GARCH network at 5 and 20 bps. The leaning band, which imitates the
trades best, hedges worst on its own: copying errors pile up over 21 days when the copy, not the
network, sets the position it will see tomorrow. What matters for the result is the lean, and at high
costs the band. Everything else the network does adds risk.

**H3 holds.** At zero cost, every learned policy has a higher standard deviation than the daily BS delta:
+2% (linear, GBM) to +9% (deep, GJR-t). The CVaR improvements come from moving the tail, not from
shrinking the spread. No policy in the underlying gets below the floor measured in project 16. Breaking it
would take a second instrument that carries volatility risk, such as another option or a variance swap,
and that is outside this paper.

**Drift.** A network trained on history *without* removing the mean return is indistinguishable from the
demeaned one (differences of 0.00–0.01 vol points). Over 21 days the equity premium is too small to change the
hedge.

---

## 7. Result 5: transfer to other asset classes and the out-of-distribution failure (H5)

![ETF transfer](figures/fig5_etf_transfer.png)

CVaR95 at 5 bps on ETF options sold 2006–2026 (`results/etf_transfer.csv`, `results/guardrail.csv`):

| ETF | BS daily | Best classical (S&P past) | Deep GBM | Deep GJR-t | Deep history | Deep history, clipped to [0,1] |
|---|---|---|---|---|---|---|
| SPY | 17.91 | 17.76 | 17.15 | 18.05 | **15.44** | 15.45 |
| EEM | 26.59 | 26.37 | 25.93 | 24.97 | 33.14 | **19.80** |
| HYG | 9.78 | 9.71 | 9.96 | 11.32 | 10.33 | 10.58 |
| USO | 29.83 | 29.67 | 29.26 | 29.12 | **504.15** | 49.35 |
| TLT | 13.63 | 13.43 | 13.27 | 13.33 | 12.60 | 13.26 |
| GLD | 18.61 | 18.43 | 17.95 | **16.90** | 19.25 | 17.79 |
| URA | 28.65 | 28.57 | 27.55 | 30.36 | **56.30** | 32.83 |

**H5 holds for the networks trained in simulated worlds and fails for the one trained on history.**
The GBM and GJR-t networks never move more than 0.28 and 0.34 from delta on any ETF in any decade. After Holm over the seven ETFs no
difference against the benchmark is significant except one: the GBM network is worse on HYG at 20 bps.
The history network is the best of all on SPY (−2.3 vol points) and catastrophic on crude oil and uranium.

The mechanism is extrapolation in one input. The highest quote in the S&P 500's history is an EWMA of
96%. In March 2020, USO options were sold at 121%. On the worst of them, moneyness and the relative vol
state stayed inside the range the history network was trained on; only the quote was new. The network
held up to 537 units of the underlying per option and lost 28,000 vol points. The GJR-t network was trained
on the same quotes (its paths start from real past days) but on 200,000 simulated months whose EWMA went
as high as 334%. It learned a flat response to the quote and stays near delta. The history network fitted
about 20,000 heavily overlapping real windows and learned a steep one. Clipping positions
to a call's delta range [0, 1] is the obvious guardrail. It turns EEM into the best result in the table
but leaves USO at 49 vol points, still 1.7 times the daily delta.

---

## 8. Ablations

| Ablation | What changes | Effect on real CVaR (vol points) |
|---|---|---|
| Linear instead of MLP | no hidden layers | none (GBM, history); MLP *worse* in GJR-t at 5/20 bps (Holm p 0.03) |
| No vol-state input | log(EWMA/quote) hidden | −0.09 to +0.03, n.s. |
| No position input | network cannot see its current hedge, so it cannot form a band | +0.25 at 20 bps in GJR-t (Holm p 0.01); n.s. elsewhere |
| Mean return kept in the history world | could learn to harvest drift | 0.00 to +0.01, n.s. |
| 3 seeds vs ensemble | | seed range 0.04–0.19 (sim), 0.41–0.51 (history) |
| Training world | GBM / GJR-t / history | Table in Section 4 |
| Position clipped to [0, 1] | post-hoc guardrail | S&P −0.01 to −0.18 at 5 bps; USO 504 → 49 |

---

## 9. Validation

* `tests/test_hedger.py` (11 tests): the torch engine matches project 16's numpy engine to 1e-8 for daily,
  calendar and band rules with costs. Untrained learned policies equal BS delta exactly. Whalley–Wilmott
  and Leland collapse to BS delta at zero cost. Costs reduce P&L by exactly the reported cost.
  Gradients flow through the 21 decisions. Training data never touches the test decade, and the
  validation split has a gap. The simulated EWMA path equals the real-data estimator. The GJR world has
  the volatility of the data it was fitted to.
* Under GBM with no cost, the GBM-trained network should equal BS delta. In-world its CVaR is 0.76 vol points
  better than BS delta (7.7%). That is the CVaR objective trading a little mean for tail with a small lean, not
  a better variance hedge: its in-world std is higher than delta's (`results/inworld_summary.csv`).
* Training curves (Figure 7). The best validation step is 700–1,000 of 1,000 in the GBM world and 500–1,000
  in the GJR-t world, so longer training could still improve the in-world numbers (which would only widen
  the gap). In the history world it is 100–1,000 and early stopping does real work.

![Figure 7. Training curves](figures/fig7_training.png)

---

## 10. Referee self-review: what it changed

1. *"Your benchmark is weak."* It was. The first draft compared against the classical rule tuned on
   the training world, which in the history world was worse than the untuned daily delta. I added the
   hindsight-best classical rule as the main benchmark (Section 4) and report the tuned-on-past benchmark
   only to show how it misleads.
2. *"Whalley–Wilmott is mis-tuned."* In the first run the risk-aversion grid (10⁻⁵ to 10⁻¹) put every
   optimum on the edge, giving bands far too wide. The grid now spans 10⁻³ to 10³ (19 values) and no
   optimum lies on an edge except at 5 bps in 2020 (γ = 1000, which is a band close to zero width). The tuned
   rules were re-evaluated, and the trained networks were not touched.
3. *"Your R² flatters the copy."* The first version included day 0, where the trade is the whole
   delta and any sensible rule gets it right. R² is now on days 1–20 only.
4. *"The networks may be harvesting the equity premium."* The history world removes the mean, and the
   ablation that keeps it shows no difference.
5. *"One seed is anecdotal."* Three seeds per configuration and world, ensemble reported, seed range given.
6. *"CVaR differences on 19,321 overlapping options have no real sample size."* That is why every CI is a
   moving-block bootstrap with 6-month blocks, paired across policies.
7. *"You ran many comparisons."* Holm within each family. The headline claim, that nothing beats the
   hindsight benchmark, is the conservative direction: multiple testing can only make it stronger.
8. *"The USO blow-up is a bug."* It is not. The same policy on the S&P is well behaved, the worst path's
   other inputs are inside the training range, and the simulated-world networks stay bounded on the
   same paths. It is extrapolation, and it is exactly what an unguarded
   model would do.

9. *"You say the network rediscovers the minimum-variance delta. Does it?"* Only in sign and size. Its
   correction peaks in the money, while the leverage correction peaks at the money. The claim was
   softened to "a similar correction".
10. *"The decade swings could be drift, not hedging."* The history network was trained on demeaned
    returns, and the drift ablation changes nothing. The swings line up with crashes (2000s, 2020s) and
    calm bull decades (1960s–80s), which is what a lean below delta implies. They are reported as
    descriptive, not tested.

---

## 11. Limitations

* **No traded option prices.** As in project 16, options are priced at an EWMA quote with Black–Scholes.
  The paper measures hedging error of a book, not the P&L of real SPX options.
* **One hedging instrument.** Deep hedging's main selling point in the literature is hedging with several
  instruments at once (options, variance swaps). With only the underlying, the floor of project 16 cannot be broken
  by any policy. Real option-surface data ([project 14](../14-crypto-implied-surface/) for crypto) would be needed to test that.
* **One risk measure.** CVaR95 trades mean for tail. A variance or entropic objective would give different
  policies and possibly a different verdict on the lean.
* **Small networks, short training.** 2 × 64 units, 1,000 steps. Larger networks or recurrent
  architectures could fit more, but the depth ablation suggests the extra capacity fits the simulator,
  not the market.
* **Daily decisions.** Nothing intraday.
* **Before 1952 Saturdays were trading days.** That affects training only (the first test decade is the 1950s).
* **The 2020s fold is short** (Jan 2020 – Oct 2026 sale dates, 1,708 options).
* **ETF prices are total return and rounded to 4 decimals,** the S&P is a price index. The ETF test reuses
  2006–2026, which overlaps the S&P test decades. It tests transfer across assets, not across time.

---

## 12. Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh          # about 75 minutes on 4 cores (training dominates); writes results/, figures/, runs tests
```

| Script | Produces |
|---|---|
| `src/common.py`, `src/hedger.py`, `src/worlds.py`, `src/train.py` | data, engine, policies, worlds, training (no outputs) |
| `src/experiment.py a` | 136 trained policies in `cache/models/` and `results/training_curves.csv` |
| `src/experiment.py b` | real_pnl_spx/etf.csv.gz, inworld_summary, tuned, garch_fits |
| `src/hindsight.py` | hindsight_grid, real_hindsight_spx.csv.gz |
| `src/analysis.py` | real_summary_spx, tests_spx, sim_to_real_gap, by_decade_spx, stress_windows, etf_transfer, seeds |
| `src/distill.py` | distill, policy_surface |
| `src/guardrail.py` | guardrail |
| `src/figures.py` | figures/fig1–fig7 |

Seeds are fixed (training seed + 7·fold per configuration, world seeds by fold and world).

---

## 13. Connections to other projects

* [16 Delta-hedging floor](../16-delta-hedging-floor/): same book, same engine, same paths. 16 measured the floor and
  found two levers (the minimum-variance delta, bands). This paper shows that a network pulls exactly those two
  levers and no third one.
* [01 Monte Carlo](../01-monte-carlo-calibration/) and [13 GARCH](../13-garch-shock-half-life/): the GJR-GARCH-t model
  that forecasts well there is the training world whose network is the *worst* on real data here. A good
  forecasting model is not automatically a good training simulator.
* [12 Momentum with costs](../12-momentum-trading-costs/): calendar vs band rules and no-trade regions in a trading
  context.
* [22 Purged cross-validation](../README.md) and [23 Deflated Sharpe](../README.md): the tuned-on-past benchmark
  that loses out of sample is the same selection problem.
* [29 Optimal execution](../29-execution-impact-model-risk/): linear costs here. Impact would penalise the
  large re-hedges the network makes.

---

## Appendix A. Derivations

*The closed forms below are checked numerically in [`derivation_checks/test_derivations.py`](../derivation_checks/test_derivations.py) (tests `test_p30_*`).*

**Setting.** One option sold, positions $h_0,\dots,h_{n-1}$ in the underlying, proportional cost rate $\kappa$. $L$ is the final loss per unit of vega.

**A.1 The objective is convex in the positions.** Rockafellar and Uryasev (2000) write

$$\mathrm{CVaR}_\alpha(L)=\min_z\left\{z+\frac{1}{1-\alpha}E\left[(L-z)^+\right]\right\}.$$

*Proof.* The derivative in $z$ is $1-P(L>z)/(1-\alpha)$, zero at $z=\mathrm{VaR}_\alpha$. Substituting gives $E[L\mid L>\mathrm{VaR}_\alpha]$. ∎ The loss is $L=\text{payoff}-\sum_th_t\Delta S_{t+1}+\kappa\sum_tS_t\lvert h_t-h_{t-1}\rvert$, which is convex in $h$. CVaR is convex and increasing, so the objective is convex in the positions and in the weights of a *linear* policy with position-independent inputs. It is not convex in the weights of a network. The gradient of the empirical CVaR is the average gradient of $L$ over the worst 5% of paths, so a batch of 512 paths carries information from about 26 of them.

**A.2 Leland's volatility.** Between hedges the expected cost is $\kappa S\,E\lvert\Delta h\rvert\approx\kappa S\,\Gamma S\sigma\sqrt{\Delta t}\sqrt{2/\pi}$. The hedger's gamma cost per step is $\tfrac12\Gamma S^2\sigma^2\Delta t$. Adding the two and writing the sum as $\tfrac12\Gamma S^2\hat\sigma^2\Delta t$ gives

$$\hat\sigma^2=\sigma^2\left(1+\sqrt{\frac2\pi}\,\frac{2\kappa}{\sigma\sqrt{\Delta t}}\right).$$

A short option is hedged at a higher volatility, which smooths the delta and saves trades.

**A.3 The no-trade band.** Near the frictionless delta, a deviation $y$ costs risk at rate $\tfrac\gamma2\sigma^2S^2y^2$, and the target delta diffuses at rate $\Gamma S\sigma$. Balancing the risk of a wide band against the frequency of trades at its edge gives a half-width

$$H=\left(\frac{3\,\kappa\,S\,\Gamma^2}{2\gamma}\right)^{1/3}$$

(Whalley and Wilmott 1997). Small costs therefore justify wide bands: the width grows with the cube root of the cost.

**A.4 Why the network leans.** Holding $\Delta_{BS}-\ell$ adds $-\ell\,(S_T-S_0)$ to the P&L. In the worst 5% of outcomes for a short at-the-money call, the leverage effect makes volatility and losses arrive with falling prices. Then $E[S_T-S_0\mid\text{tail}]<0$, and the derivative of CVaR with respect to $\ell$ at zero is $E[S_T-S_0\mid\text{tail}]$ in the same units, which is negative. Any policy trained on such paths lowers its CVaR by holding less stock, whatever its architecture.

**A.5 Why it fails outside its training range.** Beyond its data a SiLU network extrapolates close to linearly in its inputs, and nothing in the loss restrains the slope there. The true delta lies in $[0,1]$. An unconstrained output is therefore a modelling error, and clipping is part of the model rather than a repair.

**Where it breaks.** Costs are proportional and there is no market impact. CVaR estimated from overlapping options has a wide standard error, which is why most of the differences in §4 are not significant.

---

## References

Buehler, H., Gonon, L., Teichmann, J. and Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8). ·
Föllmer, H. and Schweizer, M. (1991). Hedging of contingent claims under incomplete information. · Glosten, L.,
Jagannathan, R. and Runkle, D. (1993). *JF*. · Holm, S. (1979). *Scand. J. Stat.* · Hull, J. and White, A. (2017).
Optimal delta hedging for options. *J. Banking & Finance*. · Kingma, D. and Ba, J. (2015). Adam. *ICLR*. ·
Künsch, H. (1989). *Ann. Stat.* · Leland, H. (1985). Option pricing and replication with transaction costs. *JF*. ·
Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *J. Risk*. · Whalley, A. E.
and Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction
costs. *Math. Finance*. · Zhao, W., Queralta, J. P. and Westerlund, T. (2020). Sim-to-real transfer in deep
reinforcement learning for robotics: a survey. *IEEE SSCI*.

---

Code: MIT. Text and figures: CC BY 4.0.
