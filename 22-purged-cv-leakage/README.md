# Purging Is Not the Point

**Where cross-validation really leaks in a currency panel: 27 currencies vs the dollar, 2004–2026, three model families, seven ways to split the data, six untouched holdouts**

*Project 22 of [30 Quant Research Projects](../README.md) · Working paper, November 2026*

![The leakage ladder](figures/fig1_leakage_ladder.png)

---

## Abstract

Financial machine learning has one rule everyone knows: plain k-fold cross-validation (CV) leaks,
so you must **purge** training rows whose labels overlap the test labels, and add an **embargo**
after each test fold (López de Prado, 2018). The rule is usually stated as a single fix. In
practice it bundles several separate mechanisms, and nobody measures how much each one matters on
real data. This project does. It takes a realistic setting (a pooled panel of 27 currencies
against the US dollar, daily from 2004 to November 2026, 11 standard price features, return and
volatility targets at horizons of 1 to 63 days) and three model families of increasing capacity
(ridge regression, random forest, k-nearest neighbours). It then removes one leakage channel at a
time, in a **ladder** of seven CV schemes: row-shuffled k-fold, k-fold with whole dates shuffled,
contiguous (blocked) folds, + purging, + a 21-day embargo, combinatorial purged CV (CPCV) and
walk-forward. Each CV estimate is compared with the **truth**: the same model refit on all the
development data and scored on the next three years, which the CV never saw. Six such
development/holdout splits (origins at the end of 2007, 2010, 2013, 2016, 2019 and 2022) give six
replications, two of them with the 2008 and 2020–2022 stress windows in the holdout. A null world
(the real days in random order, so that nothing is predictable) gives a second, exact truth.

**Main findings**

1. **The damage comes from shuffling, not from overlapping labels at fold edges.** Row-shuffled
   5-fold CV reports a rank IC of **0.36** for random-forest 21-day return forecasts. Contiguous
   folds without any purging report **0.034**, purged folds 0.030, and the untouched holdout
   delivers **0.024**. Across all three families and return horizons of 5–63 days, shuffled CV
   overstates the IC of purged CV by **0.24** (95% CI 0.20–0.29, 6 of 6 origins, Holm p = 0.0001).
   Keeping dates in contiguous blocks removes **87%** of the optimism at h = 1 and **98–100%** at
   h = 5–63 days (for volatility, slightly more than all of it). Purging the
   fold edges then removes **0.0006 IC** on average (CI −0.0001 to 0.0013; equivalent to zero
   within ±0.01 at p < 0.0001). The only place purging matters is the longest label
   (63 days), where it removes 0.014 IC, still small next to the 0.30 that shuffling adds. A
   21-day embargo changes the score by less than 0.002 in every task.
2. **In a panel, one-day labels leak too.** The folklore says that leakage needs overlapping
   labels, so a one-day horizon is safe. In a pooled panel it is not. EUR and DKK (or CZK, HUF and
   PLN) move together on the same day, so a model that sees DKK's return on day t can "predict"
   EUR's. Row shuffling inflates the 1-day IC by **0.034** (CI 0.022–0.046, Holm p = 0.001), which
   is **85%** of the whole optimism at that horizon. Per-asset purging does not catch this. Only
   splitting by date does.
3. **Even ridge regression leaks, and a one-line formula predicts how much.** Under row-shuffled
   CV a test row's label is almost in the training set, so the score is an in-sample score. With
   p = 11 features, T dates, h-day overlapping labels and m_eff ≈ 6.0 effectively independent
   currencies, the expected in-sample R² inflation is about p·h / (T·m_eff). The measured
   shuffled-minus-purged R² gap of ridge tracks it (correlation 0.89 over 24 cells, measured/predicted
   ratio 1.5 at h = 63 rising to 2.9 at h = 1): it grows linearly with the horizon, not with model
   complexity.
4. **For volatility, walk-forward is the biased one.** Purged and embargoed k-fold scores
   **0.015 IC** above walk-forward on volatility (CI 0.008–0.023, Holm p = 0.003, 6 of 6
   origins), as expected if k-fold profits from training on both sides of each test block. But
   the null world, which has no regimes at all, shows a gap of the same size (0.003–0.016), so
   most of it is simply that walk-forward's early folds are trained on a few years of data. The
   holdout, trained on all of it, lands above walk-forward too. For volatility, purged k-fold is
   the closest of all schemes to the truth (mean error −0.010 IC, against −0.025 for
   walk-forward). CPCV looks better still at first sight
   (0.76 vs 0.74), but that is a scoring artefact: each CPCV test set joins two separate periods,
   and a pooled IC also ranks the difference in volatility *level* between them. Scored block by
   block, CPCV gives 0.74, the same as purged k-fold.
5. **What naive CV costs you is a bad model choice and a fantasy Sharpe ratio.** When each
   scheme picks 1 of 9 models (3 families × 3 capacities), row-shuffled CV picks the most
   flexible capacity 83% of the time for returns and **100%** for volatility (walk-forward: 8% and
   0%). It promises an IC 0.41 higher than the pick delivers (walk-forward: 0.017). The holdout IC
   it gives up (regret) is 0.039 vs 0.023 for returns and **0.084 vs 0.010** for volatility, an
   8-fold difference (H5: CI 0.018–0.064, Holm p = 0.003). Traded across the 27 currencies after
   costs, random-forest 5-day forecasts have a shuffled-CV Sharpe ratio of **3.7** (CI 2.3–5.0) and
   a holdout Sharpe ratio of **0.1** (CI −0.4 to 0.5).
6. **The truth moves more than any CV fix.** The gap between the best CV estimate and the
   next three years' result changes sign from origin to origin and spans about ±0.05 IC for
   returns and ±0.08 for volatility, ten to a hundred times the effect of purging or embargo.
   With the 2008–2010 crisis in the holdout, purged CV over-promised the volatility IC by 0.034.
   With 2020–2022 in the holdout it under-promised by 0.039. These gaps are about the size of a
   single 3-year holdout's own sampling error (95% CI ±0.09 IC for 21-day returns), so a
   holdout is itself a noisy truth.

The practical rule that comes out of this: **split by date into contiguous blocks, always;
purge when the label is long relative to a fold; skip the embargo unless your features are
built from the future of other rows; and treat walk-forward as a record of real-time
decisions, not as a better estimator: with a short history it is pessimistic.** None of this removes the out-of-time error, which is the
real reason a backtest disappoints.

---

## 1. Why this question

Cross-validation estimates how well a model will do on data it has not seen. It works when rows
are independent. Financial panels break that in at least four ways, and the textbook fix
(purging + embargo, López de Prado 2018, ch. 7) is often taught as if it handled all four:

| Channel | What leaks | Which scheme closes it |
|---|---|---|
| **Same date, other asset** | In a pooled panel, the test row (EUR, day t) has a near-twin (DKK, day t) in training | Split by date, not by row |
| **Neighbouring dates** | Rows a few days apart share most of their h-day label and almost all their features; a flexible model just looks the answer up | Contiguous blocks of dates |
| **Fold-edge overlap** | Training rows just before or after a test block have labels that overlap the test labels | Purging |
| **Features built on the test labels** | A training row dated after the test block has, in its 21–252-day features, the very returns the test labels are made of | Embargo |
| **Training on the future** | k-fold trains on later data than it tests on; if the target drifts slowly, the model has seen the regime | Walk-forward (which also shrinks the training sets, see §5.7) |
| **Out-of-time drift** | The future is not like the past | Nothing; only a real holdout reveals it |

The question here is **how much each channel contributes on real data, for which targets and
which models, and whether closing it brings the CV estimate closer to what the model then
delivers.** The answer decides how much a practitioner should care about each fix. It also says
which of the CV numbers in the rest of this portfolio can be trusted
([#02](../02-volatility-dashboard-audit/), [#10](../10-market-terminal/) and
[#19](../19-hmm-regime-hindsight/) all choose between models on past data).

Project [#10](../10-market-terminal/) already used walk-forward with an embargo and a
Clark–West test to show that none of 14 screen widgets forecast returns. This project does not
repeat that. It asks what would have happened with the shortcuts instead, and how big each
shortcut's error is.

**Why currencies?** No other project in the series uses FX, and an FX panel is a hard case for
CV: 27 series that share a common dollar factor and regional blocs (the Danish krone is pegged to
the euro; the Czech, Hungarian and Polish currencies track it), volatility that clusters for
months, and very little return predictability. It is also a market where pooled ML models are
common.

## 2. Data

* **Source.** Yahoo Finance daily FX closes, downloaded on 2026-11-23 through a desktop browser
  (Yahoo is blocked from the cloud machine; the exact script is
  [`src/fetch_data.js`](src/fetch_data.js)). Raw file: `data/raw/yahoo_fx_ohlc.txt.gz`.
* **Universe.** 27 currencies against the US dollar: the 9 other G10 currencies plus DKK, and 17
  emerging-market currencies (MXN, BRL, ZAR, TRY, INR, KRW, SGD, PLN, HUF, CZK, CLP, COP, IDR, THB,
  PHP, TWD, ILS, MYR). Every series is oriented as dollars per unit of foreign currency, so a
  positive return means the foreign currency rose. CNY was dropped (hard peg until 2005 and again
  in 2008–2010; 11% zero-return days).
* **Sample.** 2 January 2004 to 20 November 2026, 5,971 business days. AUD starts in May 2006,
  TRY in January 2005 and BRL has a gap in 2005; the panel is unbalanced.
* **Cleaning** ([`src/data.py`](src/data.py), counts in `results/data_checks.csv`).
  (i) Yahoo stamps FX bars at London midnight, which is 23:00 UTC of the previous day in summer;
  read naively, a seventh of the sample lands on Sundays and the matching weekdays look missing.
  Dates are taken in London time. (ii) Runs of off-market quotes (for example IDR stuck at a stale
  9,612 on 4 of 6 days in December 2013 while it traded near 11,900) are removed with a centred
  Hampel filter (|log price − 11-day median| > max(8 local σ, 4%)): 35 closes in total.
  (iii) Single spikes that the next day undoes are removed: 137 closes, mostly CLP, COP, KRW and TWD.
  (iv) Gaps of up to 3 days are carried forward. Genuine large moves stay in (log moves of 17.6% for CHF on
  15 January 2015, 20.5% for TRY on 13 August 2018 and 7.9% for GBP after the Brexit vote).
* **Features** (all known at the close of day t; [`src/features.py`](src/features.py)).
  Fast: returns over 1, 5 and 21 days (scaled by 63-day volatility), log realised volatility over
  5 and 21 days, the cross-sectional rank of the 21-day return. Slow: returns over 63 and 252 days,
  log realised volatility over 63 and 252 days, and the distance from the 200-day average.
* **Targets.** Return: the sum of the next h log returns divided by (63-day vol × √h), clipped
  at ±6, for h = 1, 5, 21, 63. Volatility: log realised volatility over the next h days, for
  h = 5, 21, 63. One row per (date, currency): about 158,000 rows per task.

## 3. Design

**Origins.** Six development/holdout splits. Development data run from January 2005 (after a
one-year feature warm-up) to the origin, with every label ending on or before the origin. The
holdout is the next three years (the last one runs to November 2026, 3.9 years):

| Origin | Development | Holdout | Stress in the holdout |
|---|---|---|---|
| 2007-12-31 | 2005–2007 | 2008–2010 | Global financial crisis |
| 2010-12-31 | 2005–2010 | 2011–2013 | Euro crisis, taper tantrum |
| 2013-12-31 | 2005–2013 | 2014–2016 | CHF floor removal, Brexit |
| 2016-12-31 | 2005–2016 | 2017–2019 | TRY crisis 2018 |
| 2019-12-31 | 2005–2019 | 2020–2022 | Covid crash 2020, dollar surge 2022 |
| 2022-12-31 | 2005–2022 | 2023–Nov 2026 | — |

**The ladder** ([`src/cv.py`](src/cv.py), every scheme has unit tests in
[`tests/test_cv.py`](tests/test_cv.py)). All schemes use 5 folds (CPCV: 6 groups, 2 test groups
per split, 15 splits). Row d's label covers days d+1…d+h, so two rows' labels overlap when they
are fewer than h days apart.

1. **Shuffled rows**: `KFold(shuffle=True)` on the pooled panel. What most people write first.
2. **Shuffled dates**: all 27 rows of a date go to the same fold; dates are assigned at random.
3. **Blocked folds**: 5 contiguous blocks of dates. `KFold(shuffle=False)` on a date-sorted panel.
4. **+ Purge**: drop training rows dated within h−1 days before or after a test block.
5. **+ Embargo**: also drop training rows dated within 21 more days after each test block
   (about 1% of a 9-year sample, the usual rule of thumb; a sweep from 0 to 252 days is in §6.5).
6. **CPCV**: combinatorial purged CV with the same purge and embargo.
7. **Walk-forward**: 6 contiguous blocks; for each of the last 5, train on everything whose label
   ends before the block starts (minus the 21-day gap).

Then the **holdout**: refit on all development rows, score the next three years once.

**Models** ([`src/models.py`](src/models.py)), each at three capacities, from most flexible to
least: ridge (α = 1, 100, 10,000, on standardised features), random forest (25 trees, 10,000-row
bootstrap samples, 50% of features per split, minimum leaf 5, 50, 500), and k-nearest neighbours
(k = 5, 50, 500, standardised features). The middle capacity runs all seven schemes; the other
two run the six non-combinatorial ones, which is what the model-selection test needs. That is
6 origins × 7 tasks × 3 families × 3 capacities = 378 jobs and about 13,000 model fits.

**Score.** The primary score is the pooled **rank IC** (Spearman correlation between forecast and
outcome over all test rows), averaged over folds. The out-of-sample R² against the training mean
is reported as well (`results/ladder_r2.csv`). For kNN, prediction is O(n_train × n_test), so each
fold scores a random 4,000 of its test rows and the holdout 8,000; the training sets are complete.

**Trading the forecasts** ([`src/metrics.py`](src/metrics.py)). For ridge and random forest
return forecasts, the sign of each forecast is traded at 10% annual volatility per currency,
divided by the number of currencies, and held for h days with overlapping portfolios. Costs are
1.5 bp (G10) and 5 bp (EM) one-way per unit traded, typical institutional spot half-spreads.

**Null world** ([`src/panel.py`](src/panel.py)). The real 2004–2026 days are put in random order,
all currencies together. That keeps fat tails, each day's cross-currency correlation, and each
currency's drift and volatility level, but it breaks every link between past and future. Four such
worlds, origin 2016, the middle capacity, tasks ret-1, ret-21 and vol-21. In a null world the
holdout is drawn from the same distribution as the development data, so it measures the true skill
without any regime drift.

**Inference.** The unit of replication is the origin (6). Each hypothesis is a mean over
families and horizons within an origin, tested with a one-sided paired t-test across origins;
the exact sign-flip p-value is reported next to it (its smallest possible value with 6 origins
is 1/64 = 0.016). The five confirmatory hypotheses (§4) are corrected with Holm. Holdout ICs get
95% moving-block bootstrap intervals (63-day blocks, 500 draws, `results/holdout_ci.csv`).
The development windows are nested, so the six origins are not independent; the t-intervals are
therefore a lower bound on the true uncertainty, which is why the sign counts are always shown.

## 4. Hypotheses (written before the main run)

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Row-shuffled CV overstates the return IC of purged k-fold (h ≥ 5) | shuffled − purged > 0 |
| H2 | In a panel, row shuffling leaks across currencies even with 1-day labels | shuffled − shuffled-dates > 0, h = 1 |
| H3 | Once folds are contiguous, purging changes the IC by less than 0.01 (all tasks except the 63-day return) | equivalence (TOST), margin 0.01 |
| H4 | For the persistent target (volatility), purged + embargoed k-fold scores above walk-forward | embargoed − walk-forward > 0 |
| H5 | Choosing a model with row-shuffled CV gives up more holdout IC than choosing with walk-forward | regret(shuffled) − regret(walk-forward) > 0 |

The 63-day return was left out of H3 in advance because a 63-day label is a third of a 1-year
test fold in the shortest development sample, so purging was expected to matter there.

## 5. Results

### 5.1 The ladder

Mean IC over the six origins, middle capacity ([`results/ladder.csv`](results/ladder.csv)):

| Task | Model | Shuffled rows | Shuffled dates | Blocked | + Purge | + Embargo | CPCV | Walk-forward | **Holdout** |
|---|---|---|---|---|---|---|---|---|---|
| Return 1d | Ridge | 0.066 | 0.057 | 0.058 | 0.058 | 0.058 | 0.056 | 0.056 | **0.053** |
| | Random forest | 0.088 | 0.056 | 0.049 | 0.049 | 0.052 | 0.049 | 0.046 | **0.046** |
| | kNN | 0.097 | 0.037 | 0.039 | 0.039 | 0.040 | 0.038 | 0.038 | **0.032** |
| Return 5d | Ridge | 0.059 | 0.050 | 0.018 | 0.019 | 0.018 | 0.018 | 0.021 | **0.019** |
| | Random forest | 0.204 | 0.178 | 0.037 | 0.038 | 0.036 | 0.034 | 0.036 | **0.033** |
| | kNN | 0.243 | 0.202 | 0.034 | 0.034 | 0.033 | 0.032 | 0.034 | **0.030** |
| Return 21d | Ridge | 0.086 | 0.079 | −0.023 | −0.022 | −0.020 | −0.013 | 0.004 | **0.001** |
| | Random forest | 0.362 | 0.353 | 0.034 | 0.030 | 0.029 | 0.032 | 0.034 | **0.024** |
| | kNN | 0.391 | 0.357 | 0.024 | 0.022 | 0.021 | 0.019 | 0.014 | **0.014** |
| Return 63d | Ridge | 0.148 | 0.142 | 0.038 | 0.032 | 0.033 | 0.022 | 0.070 | **0.058** |
| | Random forest | 0.456 | 0.452 | 0.044 | 0.024 | 0.023 | 0.015 | 0.059 | **0.027** |
| | kNN | 0.456 | 0.436 | 0.044 | 0.030 | 0.029 | 0.014 | 0.038 | **0.018** |
| Vol 5d | Ridge | 0.677 | 0.677 | 0.634 | 0.634 | 0.635 | 0.658 | 0.628 | **0.645** |
| | Random forest | 0.704 | 0.703 | 0.643 | 0.643 | 0.642 | 0.666 | 0.628 | **0.649** |
| | kNN | 0.713 | 0.708 | 0.625 | 0.625 | 0.624 | 0.648 | 0.598 | **0.628** |
| Vol 21d | Ridge | 0.779 | 0.778 | 0.738 | 0.737 | 0.738 | 0.759 | 0.732 | **0.750** |
| | Random forest | 0.811 | 0.811 | 0.743 | 0.740 | 0.741 | 0.762 | 0.725 | **0.747** |
| | kNN | 0.814 | 0.815 | 0.729 | 0.728 | 0.727 | 0.748 | 0.705 | **0.734** |
| Vol 63d | Ridge | 0.782 | 0.781 | 0.722 | 0.722 | 0.722 | 0.751 | 0.722 | **0.738** |
| | Random forest | 0.825 | 0.825 | 0.724 | 0.721 | 0.720 | 0.746 | 0.698 | **0.731** |
| | kNN | 0.830 | 0.826 | 0.710 | 0.710 | 0.709 | 0.735 | 0.686 | **0.726** |

Read across a row: the score collapses at "Blocked" and then barely moves until the holdout.
The two shuffled schemes are the only ones that are far from the truth.

### 5.2 Where the optimism comes from

![Decomposition](figures/fig2_decomposition.png)

The step-by-step IC differences ([`results/decomposition.csv`](results/decomposition.csv)),
mean over families and origins:

| Task | Same date, other currency | Neighbouring dates | Purge | Embargo (21d) | k-fold → walk-forward | Out-of-time drift |
|---|---|---|---|---|---|---|
| Return 1d | **0.034** | 0.001 | 0.000 | −0.002 | 0.004 | 0.003 |
| Return 5d | 0.026 | **0.113** | −0.001 | 0.001 | −0.001 | 0.003 |
| Return 21d | 0.017 | **0.251** | 0.002 | −0.000 | −0.007 | 0.005 |
| Return 63d | 0.010 | **0.301** | 0.014 | −0.000 | −0.027 | 0.021 |
| Vol 5d | 0.002 | **0.062** | 0.000 | 0.000 | 0.016 | −0.023 |
| Vol 21d | 0.000 | **0.065** | 0.001 | −0.000 | 0.014 | −0.023 |
| Vol 63d | 0.001 | **0.092** | 0.001 | 0.001 | 0.015 | −0.030 |

Two patterns stand out. For returns, the neighbouring-dates channel is the whole story once
h ≥ 5, and it grows with the horizon because longer labels share more of their returns with the
rows next to them. For volatility, it is large even at h = 5, because volatility is persistent:
the rows next to a test row have almost the same target whatever the label length. That is the
same persistence that project [#13](../13-garch-shock-half-life/) measured as a shock half-life
of months.

The purge column is near zero because, with five contiguous folds, only the rows within h days of
the four internal fold edges are affected. For h = 21 in a 14-year sample, that is about 1.5% of the
training rows. Leakage from 2% of the rows cannot move a pooled IC much, even for a
nearest-neighbour model. At h = 63 in the 3-year development sample of the first origin, the share
is about a fifth, and that is where purging starts to matter.

### 5.3 Hypothesis tests

([`results/hypotheses.csv`](results/hypotheses.csv))

| | Mean | 95% CI | Origins > 0 | p (t) | p (sign-flip) | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| H1 shuffled − purged, returns h ≥ 5 | +0.244 | 0.200 to 0.289 | 6/6 | <0.0001 | 0.016 | **0.0001** | Supported |
| H2 cross-currency leak at h = 1 | +0.034 | 0.022 to 0.046 | 6/6 | 0.0003 | 0.016 | **0.001** | Supported |
| H3 purge effect within ±0.01 | +0.0006 | −0.0001 to 0.0013 | — | <0.0001 (TOST) | — | **<0.0001** | Supported (equivalent to zero) |
| H4 embargoed − walk-forward, vol | +0.015 | 0.008 to 0.023 | 6/6 | 0.002 | 0.016 | **0.003** | Supported |
| H5 regret, shuffled − walk-forward | +0.041 | 0.018 to 0.064 | 6/6 | 0.003 | 0.016 | **0.003** | Supported |

All five survive Holm with the t-test. With only six origins the exact sign-flip test cannot go
below 0.016, so on that test alone none would survive Holm at 5%; every effect has the same sign
in 6 of 6 origins.

### 5.4 Even a linear model leaks

![Linear leak theory](figures/fig6_linear_leak_theory.png)

Ridge regression cannot memorise rows, yet shuffled CV still inflates its 21-day return IC from
−0.022 to 0.086. The reason is that, under row shuffling, every test row has near-copies in the
training set, so the fold score is close to an in-sample score. The in-sample R² of a regression
with p features is inflated by about p / N_eff, and with overlapping h-day labels on T dates and
m_eff effectively independent currencies, N_eff ≈ T·m_eff / h. Here m_eff = 6.0 (the participation
ratio of the eigenvalues of the 27 × 27 correlation matrix: the dollar factor and a few regional
blocs carry most of the variance). The prediction is p·h / (T·m_eff). Across 6 origins × 4 horizons
([`results/neff_check.csv`](results/neff_check.csv)) the measured shuffled-minus-purged R² gap
correlates 0.89 with it, scales linearly with h, and is 1.5 (h = 63) to 2.9 (h = 1) times the
prediction. The theory gets the shape right and the level within a factor of three; the factor is
plausibly the features, which are themselves overlapping sums and so lower N_eff further.

The point for practice: **leakage is not only a flexible-model problem.** The more the labels
overlap and the more the assets co-move, the smaller the effective sample, and the more even
an 11-parameter linear model overfits it.

### 5.5 Is the embargo worth it?

![Embargo sweep](figures/fig5_embargo.png)

Purged 5-fold CV with embargoes of 0, 5, 21, 63, 126 and 252 trading days after each test block
([`results/embargo_curve.csv`](results/embargo_curve.csv); mean over 6 origins, middle capacity):

| Mean IC over 3 families | e = 0 | 5 | 21 | 63 | 126 | 252 |
|---|---|---|---|---|---|---|
| Return 5d | 0.030 | 0.031 | 0.029 | 0.031 | 0.030 | 0.026 |
| Return 21d | 0.010 | 0.011 | 0.010 | 0.014 | 0.014 | 0.010 |
| Vol 21d | 0.735 | 0.735 | 0.735 | 0.735 | 0.734 | 0.733 |
| Vol 63d | 0.718 | 0.718 | 0.717 | 0.716 | 0.715 | 0.713 |

The usual rule of thumb (1% of the sample, 8–45 days here) changes nothing. Even a full year of
embargo moves the volatility IC by 0.002–0.005, and it closes at most about a quarter of the
k-fold-over-walk-forward gap of the flexible models (kNN at 63 days: 0.024 → 0.017; random
forest at 21 days: 0.015 → 0.013). The embargo removes the rows just *after* each test block, but
the k-fold model still trains on everything further in the future, so the two-sided channel of
§5.7 survives it. For return forecasts the changes are noise (±0.004). The embargo targets a
leak that needs features built from the test block's returns, and a model that can map those
features back to the test labels. With strictly backward-looking features that leak is
negligible here.

### 5.6 The null world

![Null world](figures/fig4_null_world.png)

In the null world nothing in the past predicts the future, so any return IC that a CV scheme
reports is either noise or leakage ([`results/null_ladder.csv`](results/null_ladder.csv); 4 worlds,
origin 2016, middle capacity). The real-data finding repeats almost exactly:

| Null world, mean IC over 4 worlds | Shuffled rows | Shuffled dates | Blocked | + Purge | CPCV | Walk-forward | Null holdout |
|---|---|---|---|---|---|---|---|
| Return 1d, random forest | 0.018 | −0.006 | −0.006 | −0.006 | −0.003 | −0.002 | 0.012 |
| Return 1d, kNN | 0.025 | −0.000 | −0.005 | −0.005 | 0.001 | 0.000 | −0.000 |
| Return 21d, random forest | **0.331** | **0.321** | −0.003 | −0.006 | −0.007 | 0.021 | 0.017 |
| Return 21d, kNN | **0.329** | **0.311** | −0.004 | −0.006 | −0.001 | 0.004 | 0.004 |
| Return 21d, ridge | 0.063 | 0.057 | −0.038 | −0.039 | −0.021 | 0.014 | 0.048 |
| Vol 21d, random forest | **0.720** | **0.719** | 0.665 | 0.663 | 0.663 | 0.650 | 0.649 |

A random forest that shuffled CV credits with a 21-day IC of 0.33 on data in which there is
nothing to find: that is the same 0.36 it reported on the real data. **Essentially all of the
skill that shuffled CV shows on real FX returns is leakage.** Every contiguous scheme reports
about zero (−0.04 to +0.02, against a spread of about ±0.05 across the four worlds). The
volatility target keeps a genuine IC of about 0.65 in the null world, because currencies differ
in their *average* volatility (TRY is always more volatile than SGD) and a pooled IC ranks that.
Above that level, shuffled CV adds 0.07, purged k-fold 0.014 (within one standard deviation of
zero across worlds) and walk-forward 0.001. The paired gap between purged-and-embargoed k-fold
and walk-forward is 0.016 (kNN), 0.012 (random forest) and 0.003 (ridge) in the null world,
about the same as on the real data. A world without regimes has nothing to leak through
two-sided training, so this gap is the cost of walk-forward's smaller training sets (§5.7).

Two smaller points. With one-day labels and no time structure at all, row shuffling still
inflates the IC of the flexible models (0.018–0.025 against about 0), which is the cross-currency
channel of H2 in its pure form. And contiguous CV is slightly *pessimistic* under the null
(ridge −0.04 at 21 days): removing a block shifts the training mean of the target away from the
test block's, which turns into a small negative correlation (a known property of CV with no
signal; Arlot and Celisse, 2010).

### 5.7 k-fold versus walk-forward, and why walk-forward is not the answer for volatility

For volatility, every family scores higher under purged k-fold than under walk-forward
(+0.006 to +0.025 IC in 6 of 6 origins, H4). The hypothesis was written with one mechanism in
mind: a k-fold model has seen the volatility regime that follows the test block, and volatility
regimes last months. The step from k-fold to walk-forward changes two things at once, though:
it removes the future from training, and it shrinks the training sets (walk-forward's first fold
trains on a fifth of the data, k-fold's folds on four fifths). The null world separates the two.
It has no regimes, yet the gap is about as large there (0.012 for the random forest against
0.016 on real data; 0.016 against 0.022 for kNN; 0.003 against 0.006 for ridge). So H4 holds as
stated, but **most of the gap is training-set size, not leakage**, and a year-long embargo
(§5.5) barely touches it. The consequence is that walk-forward is *pessimistic* for this target.
The holdout, trained on all the development data, sits above walk-forward in every volatility
row of the table in §5.1, and closest to purged k-fold:

| Volatility tasks, mean of 3 families × 3 horizons | Error vs holdout (IC) |
|---|---|
| Purged k-fold | −0.010 |
| + 21-day embargo | −0.010 |
| CPCV (pooled IC) | +0.014 |
| CPCV (scored block by block) | −0.007 (vol-21, ridge and random forest; `results/cpcv_check.csv`) |
| Walk-forward | −0.025 |

CPCV's apparent advantage is a scoring artefact. A CPCV test set joins two non-adjacent periods.
A rank IC pooled over two periods also ranks the difference in the average volatility level
between them, which is easy. Scored within each block and then averaged, CPCV's volatility IC
falls from 0.763 to 0.743 (random forest) and from 0.759 to 0.740 (ridge), the same as purged
k-fold. For returns, whose level does not drift, the two ways of scoring agree (0.032 vs 0.033).
Anyone comparing CPCV with k-fold should score both the same way.

FAST_PARAGRAPH

### 5.8 What leakage costs: model choice and Sharpe ratio

![Model selection](figures/fig3_model_selection.png)

([`results/selection.csv`](results/selection.csv)) In each origin and task, each scheme picks the
model with the best CV score among nine (three families × three capacities). Row-shuffled CV
picks the most flexible capacity (kNN with k = 5 or random forest with leaf 5) in 83% of return
tasks and in 100% of volatility tasks. Walk-forward picks it in 8% and 0%, and it chooses ridge
most often. The gap between what the chosen model promises in CV and what it delivers in the
holdout is 0.41 IC for shuffled CV and 0.02 or less for every contiguous scheme. The regret
(holdout IC given up relative to the best of the nine) is:

| | Shuffled rows | Shuffled dates | Blocked | + Purge | + Embargo | Walk-forward |
|---|---|---|---|---|---|---|
| Return tasks | 0.039 | 0.036 | 0.026 | 0.032 | 0.027 | 0.023 |
| Volatility tasks | **0.084** | 0.070 | 0.010 | 0.007 | 0.008 | 0.010 |

Among the contiguous schemes the differences are noise: for returns the true ICs of the nine
models are all within a few hundredths of each other, so every scheme's choice is close to a coin
flip there.

![Promised vs delivered Sharpe](figures/fig7_promised_vs_delivered_sharpe.png)

The trading version ([`results/strategy.csv`](results/strategy.csv); net of costs, mean over
origins, 95% t-intervals):

| Random forest | Shuffled-CV Sharpe | Purged-CV Sharpe | Walk-forward Sharpe | **Holdout Sharpe** |
|---|---|---|---|---|
| h = 1 | 0.68 (0.11 to 1.25) | −0.55 | −0.44 | **−0.54 (−1.93 to 0.84)** |
| h = 5 | 3.66 (2.30 to 5.02) | 0.05 | 0.05 | **0.09 (−0.35 to 0.53)** |
| h = 21 | 3.05 (2.04 to 4.07) | −0.10 | −0.10 | **−0.04 (−0.59 to 0.51)** |
| h = 63 | 1.99 (1.39 to 2.60) | −0.13 | −0.13 | **0.16 (−0.35 to 0.67)** |

A shuffled-CV backtest of a random forest on currency momentum and volatility features shows a
Sharpe ratio of 3 to 4 after costs. Every contiguous scheme, and the holdout, says the true
figure is about zero. The 1-day forecasts have a real holdout IC of about 0.05 (§5.1), but daily
turnover costs more than they earn.

### 5.9 Stress windows: the truth moves more than any fix

([`results/stress.csv`](results/stress.csv)) Error of each scheme against its own holdout, by origin
(mean over families and horizons):

| Origin (holdout) | Returns: shuffled | Returns: purged | Returns: walk-forward | Vol: purged | Vol: walk-forward |
|---|---|---|---|---|---|
| 2007 (2008–2010, GFC) | +0.221 | −0.023 | −0.016 | +0.034 | +0.014 |
| 2010 (2011–2013) | +0.247 | +0.033 | +0.029 | +0.002 | −0.008 |
| 2013 (2014–2016) | +0.139 | −0.060 | −0.045 | −0.012 | −0.036 |
| 2016 (2017–2019) | +0.222 | +0.050 | +0.055 | −0.079 | −0.086 |
| 2019 (2020–2022, Covid and 2022) | +0.156 | −0.006 | +0.004 | −0.039 | −0.060 |
| 2022 (2023–2026) | +0.167 | +0.004 | +0.021 | +0.036 | +0.026 |

Two things show. First, shuffled CV over-promises in every period, stress or not. Second, the
honest schemes miss the holdout by up to 0.06 IC for returns and 0.08 for volatility, in both
directions, and purged k-fold and walk-forward miss together. Part of that is the holdout's own
sampling noise: a 3-year holdout pins down its IC only to about ±0.03 (1-day returns), ±0.09
(21-day returns), ±0.14 (63-day returns) and ±0.06 (21-day volatility), 95% moving-block
bootstrap half-widths ([`results/holdout_ci.csv`](results/holdout_ci.csv)). The rest is what the
next three years did differently from the past. Either way, no splitting rule can see it. In the 2008–2010 holdout
the volatility forecasts were *harder* than the 2005–2007 data suggested (purged CV
over-promised by 0.034). In 2017–2019, a calm period with stable volatility rankings, they were
much easier (under-promise by 0.079).

## 6. What this means in practice

1. **Never shuffle rows of a time-series panel.** Not even with a one-day label, if the panel
   has co-moving assets. Splitting by contiguous blocks of dates removes 87–100% of the optimism
   by itself.
2. **Purge when h is not small relative to a fold.** The leak is roughly proportional to
   2h × (number of internal fold edges) / (rows per fold). With 5 folds over 10+ years and
   h ≤ 21 days, it is invisible. With 63-day labels, short samples or many folds (CPCV) it is not.
   Purging costs almost nothing, so do it anyway.
3. **The embargo is insurance against a different bug.** In this setup it never mattered. It
   protects against features that contain future returns of other rows. If your features are
   strictly backward-looking, its value is small.
4. **Use walk-forward for decisions that must be made in real time, not as a better
   estimator.** For a target whose predictability grows with the amount of training data, it
   under-estimates what a model trained on the full sample will do.
5. **Score CPCV and k-fold the same way.** Pooled ICs over non-contiguous test sets reward
   level differences between periods.
6. **Budget for the out-of-time error.** Across six honest holdouts, the CV estimate was off
   by ±0.05–0.08 IC, about the size of the whole return predictability. That is the haircut a
   deflated Sharpe ratio (project [#23](../23-deflated-sharpe/)) should be applied on top of.

## 7. Limitations

* **One asset class, one feature set.** FX has weak return predictability and very strong
  volatility predictability, which made the two targets a natural pair. Equities with
  fundamental features updated quarterly, or labels built from events (triple-barrier labels,
  López de Prado's main use case), could make purging and the embargo matter more. The FAST
  ablation (§5.7) shows the result does not hinge on the slow features.
* **Six nested origins.** The development windows share their early years, so the origins are
  not independent. The t-intervals are therefore too narrow, and the exact sign-flip test cannot
  reach Holm significance with six units. The effects in H1–H5 have the same sign in 6 of 6
  origins and are large next to their own spread; the near-zero purge and embargo effects are
  bounded tightly enough to call them negligible, not just "not significant".
* **The holdout is not a perfect truth.** It is trained on more data than any CV fold, and each
  one is a single three-year path. The null world (§5.6) is the check that does not suffer from
  drift.
* **Model and hyperparameter grid.** Three families at three capacities is a small, deliberate
  grid. The random forest is small (25 trees, 10,000-row samples) to keep 13,000 fits tractable.
  kNN folds are scored on a random 4,000 test rows (the IC's sampling error at that size is about
  0.016, small next to the effects reported).
* **Yahoo FX data.** Closes are London-midnight snapshots, not a fixing, and some EM series have
  stale stretches (PHP has 7.6% zero-return days). Part of the 1-day return IC of about 0.05 in
  the holdout is probably stale-quote reversal rather than a tradable signal; it does not survive
  costs in any case. Bad ticks were filtered (§2) but a few doubtful large moves remain
  (a 15.6% log move in ZAR on 15 October 2008).
* **Costs** are flat half-spreads, not time-varying, and there is no carry (spot returns only).
  The strategy is a translation of the forecasts into Sharpe ratios, not a proposed trading system.
* **Data only to 20 November 2026**; the last holdout is 3.9 years long.

## 8. Referee notes (self-review)

I reviewed the draft as a hostile referee would. The points, and what was done about each:

1. **"Your holdout is not the estimand of k-fold."** True: the holdout model is trained on all the
   development data, each k-fold model on 80% of it, each walk-forward model on less. That is
   part of the comparison, not a flaw: the question a practitioner asks is "how well will the
   model I am about to train do?". The difference is reported separately (walk-forward's
   pessimism in §5.7) and the null world (§5.6) gives a truth without regime drift.
2. **"Pooled IC mixes levels and timing."** For volatility it does (the null world keeps an IC of
   0.65 from average volatility levels alone). Fix applied: the CPCV comparison was re-scored
   block by block (`src/cpcv_check.py`), which reversed the apparent CPCV advantage. A
   per-date cross-sectional IC would remove the level component altogether; it is not computed
   here and is listed as future work.
3. **"A data bug could fake a leak."** The first pass found that a seventh of all Yahoo FX
   bars carried Sunday dates (London-midnight stamps read in UTC), which made the matching
   weekdays look missing and turned 12% of returns into zeros. Fixed before any result was
   produced; there is a unit test for every cleaning filter.
4. **"Six nested origins do not support a t-test."** Agreed that they are not independent. Fix
   applied: the exact sign-flip p is reported next to every t-test p, with the statement that on
   its own it cannot pass Holm at 5% with six units, and every effect is shown with its sign
   count (6/6 for all five).
5. **"The hypotheses were written after peeking."** They were written into `src/analysis.py`
   before the 378-job main run, but after two pilot jobs at the 2022 origin (21-day return with
   ridge and random forest, 21-day volatility with kNN). The 63-day exclusion in H3 was decided
   at that point from the fold arithmetic, not from a result. Stated here rather than hidden.
6. **"H4's gap may not be leakage at all."** It mostly is not. The first draft read the
   k-fold-over-walk-forward gap on volatility as "training on the future". The null world, which
   has no regimes, shows a gap of the same size, so the draft's mechanism was wrong. Fix applied:
   §5.7 now attributes most of the gap to walk-forward's smaller training sets, the
   decomposition column is labelled "k-fold → walk-forward" instead of "training on the future",
   and H4 is reported as supported in its stated form only.
7. **"21 days of embargo is an arbitrary choice."** Fix applied: the 0–252-day sweep (§5.5).
8. **"kNN was scored on a subsample."** Each kNN fold scores 4,000 random test rows (sampling
   error of an IC ≈ 0.016). Training sets are complete, so the leak itself is not diluted. The
   headline kNN effects are 10–25 times that error.
9. **"Is the ridge formula fitted to the data?"** No parameter is fitted: m_eff comes from the
   correlation matrix, p, h and T from the design. The measured/predicted ratio of 1.5–2.9 is
   reported as is, with a candidate reason (overlapping features).
10. **"The trading Sharpe ratios are cherry-picked."** All four horizons and both tradable
    families are in `results/strategy.csv`; the table shows the random forest because it is the
    family that shuffled CV picks. Costs are flat and spot-only, and the figures are presented
    as a translation of IC into Sharpe ratios, not as a strategy.
11. **"Is a 1-day IC of 0.05 in FX real?"** Probably partly not: Yahoo's London-midnight closes
    include stale EM quotes, which produce mechanical reversal. It does not survive costs, and
    it does not affect any comparison between CV schemes, which all see the same data.

## 9. Connections to other projects

* [#10 Market terminal](../10-market-terminal/) used walk-forward with an embargo and Clark–West
  tests; this project shows its design choice was the conservative one, and that for return
  forecasts it would have reached the same verdict with purged k-fold.
* [#02 Volatility dashboard](../02-volatility-dashboard-audit/) chose volatility estimators with a
  walk-forward selection; §5.7 shows that, for persistent volatility targets, walk-forward is
  pessimistic about the level but ranks models correctly.
* [#13 GARCH half-life](../13-garch-shock-half-life/) measured how long volatility shocks last; that
  persistence is why the neighbouring-dates leak is large for volatility even at h = 5.
* [#09 Beta horse race](../09-beta-horse-race/) introduced overlapping windows; §5.4 turns their
  cost into a formula for the effective sample.
* [#08 Correlations](../08-correlation-crash-illusion/) and its random-matrix tools are behind the
  m_eff of §5.4.
* [#19 HMM regimes](../19-hmm-regime-hindsight/) built a ladder of information for regime
  detection; this project builds the same kind of ladder for cross-validation.
* [#21 Backtest engine](../21-backtest-engine-fills/) and [#23 Deflated Sharpe](../23-deflated-sharpe/):
  the promise gap of §5.8 is the kind of inflation a backtest engine cannot catch and a deflated
  Sharpe ratio has to absorb.

## 10. Reproduce

```bash
pip install -r requirements.txt
./run_all.sh        # about 75 minutes on 4 cores; resumes from results/cache if interrupted
```

`run_all.sh` rebuilds the panel from the raw file, runs every experiment, the analysis, the
figures and the tests. The per-prediction holdout files (`results/holdout_preds_*.parquet`, about 115 MB) are
regenerated by `experiment.py` and are not committed; every CSV quoted in this paper is. (25 unit tests: the purge, embargo and walk-forward splitters never let an
overlapping label through, the features never look ahead, the targets line up, the null world
permutes whole dates, the cleaning filters remove bad ticks but keep the CHF jump).

## 11. Repository layout

```
22-purged-cv-leakage/
├── README.md                  this paper
├── LINKEDIN_POST.md           draft post (not published)
├── run_all.sh, requirements.txt
├── data/raw/yahoo_fx_ohlc.txt.gz   raw Yahoo download (32 symbols)
├── data/fx_panel.csv.gz       clean log returns, 27 currencies
├── src/
│   ├── fetch_data.js          browser download script
│   ├── data.py                cleaning (London dates, Hampel, spike filter)
│   ├── features.py            11 features, return and volatility targets
│   ├── panel.py               long panel, origins, null world
│   ├── cv.py                  the seven splitters
│   ├── models.py              ridge / random forest / kNN at three capacities
│   ├── metrics.py             rank IC, R², trading translation with costs
│   ├── experiment.py          all runs (main, null, embargo, fast), checkpointed
│   ├── cpcv_check.py          CPCV pooled vs per-block scoring
│   ├── analysis.py            tables, hypotheses, Holm, stress, bootstrap CIs
│   └── figures.py
├── tests/                     25 unit tests
├── results/                   every CSV quoted above
└── figures/                   7 figures
```

## Appendix A. Derivations

*The closed forms below are checked numerically in [`derivation_checks/test_derivations.py`](../derivation_checks/test_derivations.py) (tests `test_p22_*`).*

**Setting.** A panel of $M$ assets and $T$ dates. The label $y_{i,t}$ is an $h$-day forward return. $p$ is the number of features.

**A.1 Overlapping labels.** If daily returns are i.i.d., labels $j$ days apart share $h-j$ of their $h$ returns, so $\mathrm{Corr}(y_t,y_{t+j})=(1-j/h)^+$. The variance of a mean of $T$ labels is inflated by

$$1+2\sum_{j=1}^{h-1}\left(1-\tfrac jh\right)=h,$$

so $T$ overlapping dates carry the information of $T/h$ independent ones.

**A.2 Correlated assets.** With eigenvalues $\lambda_i$ of the correlation matrix, the variance of a sum of squares of $M$ correlated Gaussians equals that of $m_{\mathrm{eff}}=(\sum\lambda_i)^2/\sum\lambda_i^2$ independent ones. That is the participation ratio. Together, $N_{\mathrm{eff}}\approx T\,m_{\mathrm{eff}}/h$.

**A.3 The linear leak.** Regressing pure noise on $p$ features with $N$ independent rows gives an in-sample $R^2$ with mean $p/(N-1)$, because the fitted values are a projection on a random $p$-dimensional subspace. Under row shuffling almost every test row has near-duplicates in training, so its score behaves like an in-sample one. Replacing $N$ by $N_{\mathrm{eff}}$ gives

$$\text{leak}\approx\frac{p\,h}{T\,m_{\mathrm{eff}}} .$$

**A.4 Why shuffling leaks so much more than fold edges.** With 5 random folds, the probability that at least one adjacent date is in training is $1-(1/5)^2=96\%$. By A.1 that neighbour's label has correlation $1-1/h$ with the test label (0.95 at $h=21$). A flexible model only has to find the neighbour. With contiguous folds, the rows whose labels overlap a training label are the $h-1$ at each inner edge of a test block, a share of about $2(h-1)/(T/5)$. For ten years and $h=21$ that is 8% of the rows, each with a partial overlap. Purging acts on this small group only.

**A.5 Leakage without overlap.** At $h=1$ labels on different dates are uncorrelated, but labels of two assets on the *same* date have correlation $\rho_{ij}$. Shuffling rows puts EUR in the test fold and DKK, same day, in training. Splitting by date is the only cure.

**Where it breaks.** Features are themselves overlapping sums, so rows are more alike than A.1 suggests and the true $N_{\mathrm{eff}}$ is lower. The measured leak is 1.5 to 2.9 times the formula.

## References

* Arlot, S. and Celisse, A. (2010). A survey of cross-validation procedures for model selection. *Statistics Surveys* 4.
* Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). The probability of backtest overfitting. *Journal of Computational Finance* 20(4).
* Bergmeir, C. and Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences* 191.
* Bergmeir, C., Hyndman, R. and Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis* 120.
* Burman, P., Chow, E. and Nolan, D. (1994). A cross-validatory method for dependent data. *Biometrika* 81(2).
* López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7 (cross-validation in finance) and ch. 12 (CPCV). Wiley.
* Racine, J. (2000). Consistent cross-validatory model-selection for dependent data: hv-block cross-validation. *Journal of Econometrics* 99.
* Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40.
* Tashman, L. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting* 16.
