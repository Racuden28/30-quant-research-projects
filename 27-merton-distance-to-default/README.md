# Fallen Giants: How Much of Merton's Distance to Default Is the Balance Sheet?

**A placebo decomposition of the Merton credit model on every stock ever in the S&P 500, with point-in-time SEC balance sheets, 2010–2025**

*Project 27 of [30 Quant Research Projects](../README.md) · Working paper, December 2026*

![Distance to default is mostly a volatility signal; the balance sheet earns its keep at long horizons](figures/fig1_star_event_time_and_horizon.png)

---

## Abstract

Merton's distance to default (DD) is the textbook structural measure of credit risk. It combines two kinds of
information: what the stock market says (equity value and equity volatility) and what the balance sheet
says (the face value of debt). How much of DD's well-documented power to rank firms by bankruptcy risk
comes from the balance sheet? I answer with a placebo. I recompute DD after shuffling the debt across firms
within each month, which keeps every market input and every month's distribution of debt but breaks the
link between a firm and its own liabilities. The universe is every stock that was ever in the S&P 500,
followed after it leaves the index ("fallen giants"). Balance sheets come from SEC XBRL filings, each one
usable only from its filing date. Events are Chapter 11 filings read one by one from Form 8-K.

From 2010 to 2025, with 14 non-financial bankruptcies in 93,772 firm-months, the solved Merton DD reaches an
AUC of 0.971 for a filing within 12 months. **The placebo DD, which uses another firm's debt, still reaches
0.928** (0.933 on average over 20 more shuffles), and equity volatility alone reaches 0.940. Roughly 90% of
DD's skill above chance survives without the firm's own balance sheet. The balance sheet's contribution
grows with the horizon, **from 2.2 AUC points at 3 months to 5.1 points at 24 months** (95% firm-cluster
bootstrap interval 2.1 to 9.2). The structural formula is also not the best way to combine its own inputs. A
logit refit each January on the same four inputs beats the solved DD out of sample (+2.6 points, interval
0.3 to 6.8), and so does the "naive" DD of Bharath and Shumway (+3.1 points, 0.4 to 7.9). Its edge comes
from its momentum-like drift term: the solved DD given the same drift closes the gap after 2018. The
textbook PD = N(−DD) ranks well and prices badly. It implies 38.5 expected bankruptcies against 14 realised
(the naive version implies 247). The one bankruptcy it missed outright, PG&E's, came from wildfire
liabilities that no balance sheet carried. The sample is small (10 to 15 bankrupt firms depending on the
test), and the Limitations section says exactly where that bites.

---

## Headline numbers

| | Value | 95% interval | Where |
|---|---|---|---|
| AUC of the solved Merton DD, 12-month horizon, 2010–2025 | 0.971 | 0.932–0.990 | `results/auc_full_period.csv` |
| AUC of the placebo DD (debt shuffled across firms), same rows | 0.928 | 0.820–0.983 | same |
| AUC of equity volatility alone, same rows | 0.940 | 0.862–0.981 | same |
| Share of DD's skill above 0.5 kept by the placebo (common sample, H5) | 88% | 59%–99% | `results/hypotheses.csv` |
| Balance-sheet value (DD − placebo AUC) at 3 / 24 months | +2.2 / +5.1 pts | 0.1–6.2 / 2.1–9.2 | `results/horizon_profile.csv` |
| Same-inputs logit minus solved DD (common sample, H4) | +2.6 pts | 0.3–6.8 | `results/hypotheses.csv` |
| Expected vs realised bankruptcies under N(−DD), solved / naive | 38.5 / 247 vs 14 | | `results/summary.json` |
| Median rank of a bankrupt firm 12 months before filing, by DD / volatility / book leverage | riskiest 0.6% / 1.3% / 22% | | `results/event_time_firms.csv` |

---

## 1. Question

Merton (1974) treats a firm's equity as a call option on its assets with a strike equal to its debt. Two
equations, the option price and Itô's lemma, turn the observable equity value *E* and equity volatility
*σ_E* into the unobservable asset value *V* and asset volatility *σ_V*. The distance to default is then the
number of standard deviations by which *V* exceeds the default point *F* one year ahead. Moody's KMV built a
commercial product on it, and an academic literature has tested it for twenty years (Section 1.1).

That literature mostly asks whether DD is a *sufficient statistic* for default, that is, whether it beats or
subsumes accounting ratios. It rarely asks where DD's power comes from. DD is a nonlinear function of four
inputs: *E*, *σ_E*, *F* and the drift. Three of them come from the stock market. If most of DD's ranking
power came from *σ_E*, then DD would be a volatility signal dressed up as a structural model, and the
balance-sheet half of the model, the part that makes it "structural", would be decoration.

**Research question.** How much of the Merton DD's out-of-sample power to rank firms by bankruptcy risk
comes from the firm's own balance sheet, how does that share change with the forecast horizon, and does the
structural formula combine its inputs better than a statistical model of the same inputs?

**Why it is not the usual exercise.** Three design choices separate this from the standard DD-versus-Altman
horse race:

1. **A placebo that isolates the balance sheet.** Shuffling *F* across firms within a month keeps
   everything else, including each month's distribution of debt levels, the solver and the clipping. Any
   skill the placebo keeps cannot come from the firm's own liabilities. This is a cleaner counterfactual than
   dropping *F*, which would change the functional form.
2. **A universe of fallen giants.** Every stock ever in the S&P 500, followed after it leaves the index.
   These are large, liquid, well-covered firms whose debt is mostly public, which is where a structural model
   should work best and where risk managers actually use it. It also avoids the micro-cap and penny-stock
   bankruptcies that dominate CRSP-wide studies and make almost any distress signal look good.
3. **Truly point-in-time inputs.** Each balance sheet enters on the filing date of the first 10-K/10-Q that
   reported it, never at the fiscal period end, and every bankruptcy was checked by hand against the 8-K text.

### 1.1 Related work

* **The model.** Merton (1974); Black and Scholes (1973). The two-equation solution is due to Jones, Mason and
  Rosenfeld (1984) and Ronn and Verma (1986). The KMV implementation, with default point = short-term debt
  plus half of long-term debt and an iterative estimate of *σ_V*, is described by Crosbie and Bohn (2003) and
  Vassalou and Xing (2004).
* **Is DD a sufficient statistic?** Hillegeist, Keating, Cram and Lundstedt (2004) find a Black–Scholes–Merton
  probability beats Altman's Z and Ohlson's O. Bharath and Shumway (2008) show that a "naive" DD, built with
  no solving at all, predicts as well as the solved one, and that DD is not a sufficient statistic in a hazard
  model. Campbell, Hilscher and Szilagyi (2008) find DD adds little once market-based variables such as
  volatility, past returns and market leverage are in a logit. Duffie, Saita and Wang (2007) use DD as the
  main covariate of a dynamic intensity model. Afik, Arad and Galil (2016) compare simplified specifications.
* **Hazard and logit models.** Shumway (2001) argues for multi-period logit (discrete hazard) models over
  static ones, which is the form used here.

The gap this paper fills: none of these isolates the *firm-specific* balance-sheet content of DD with a
placebo, measures how that content changes with the horizon, or uses filing-date-timed XBRL data on a
survivorship-free large-cap universe.

### 1.2 Pre-registered hypotheses

The design was written down on 2026-11-23 in [`PREREGISTRATION.md`](PREREGISTRATION.md), before any
balance-sheet or price data was merged with the event list. The confirmatory family, Holm-adjusted:

* **H1.** Naive and solved DD rank equally well: |ΔAUC| < 0.01 (equivalence, TOST).
* **H2.** DD beats each leg alone: a volatility-only and a balance-sheet-only model.
* **H3.** The balance sheet adds information: AUC(market variables + DD) > AUC(market variables).
* **H4.** The formula adds nothing over its own inputs: AUC(logit on DD's inputs) ≥ AUC(DD) − 0.01.
* **H5.** The placebo DD keeps at most two thirds of DD's skill above chance: (AUC_placebo − 0.5)/(AUC_DD − 0.5) ≤ 2/3.

Secondary, exploratory analyses (no multiple-testing claim): calibration of N(−DD), the horizon profile of the
balance sheet's value, the COVID and 2022–23 stress windows, and financial firms apart.

---

## 2. Data

| Item | Source | Notes |
|---|---|---|
| Daily prices | `github.com/Johnbrick123/sp500-data`, release `snapshot-2026-12`, `prices.parquet`, pinned by SHA-256 | every stock ever in the S&P 500 since 1970, history continuing after exit; CRSP, Tiingo, Quandl WIKI and Yahoo rows |
| Balance sheets | SEC XBRL frames API | total assets, total liabilities, current liabilities, equity, current and long-term debt; 49,250 firm-quarters |
| Timing of balance sheets | SEC submissions JSON | usable from the filing date of the first 10-K/10-Q whose report date equals the period end |
| Shares outstanding | SEC XBRL (cover page `dei` and balance sheet) | rolled forward through later splits; unit errors filtered without look-ahead |
| Bankruptcy events | Form 8-K Item 1.03, EDGAR full-text search and submissions JSON | each filing read by hand (`data/events_verified.csv`) |
| Risk-free rate | FRED `DGS3MO` | month end |

How each file was produced, including the browser route used for SEC data, is documented in
[`fetch/README.md`](fetch/README.md). `src/fetch_prices.py` rebuilds the price files from the pinned
snapshot. I re-ran it and the result matched the committed files to the fourth decimal.

**Universe.** 931 price labels that were ever S&P 500 members and are alive at some point after mid-2009, mapped
to 894 SEC registrants (CIKs). Dead labels (for example `AAMRQ-201312`) were matched to their CIK by hand. Two
mappings proved wrong (a recycled ticker pointing at a different registrant). They show up as a lifetime
median market-to-assets ratio above 50 and are dropped together with Fannie Mae and Freddie Mac, whose
equity is below 0.2% of assets under conservatorship. None of the four is a scored event. The panel has
**122,580 firm-months for 814 firms**, December 2009 to November 2026. 671 of the firms are non-financial
(SIC outside 6000–6999).

**Market inputs.** *E* = month-end as-traded close × latest filed share count, in $ millions. *σ_E* = annualised
standard deviation of daily total-return log changes over the past 252 trading days (at least 126). Past
return *r₁₂* = 12-month total return. A month enters only if the stock traded at least 126 days in the past
year.

**Default point.** KMV convention, *F* = current liabilities + ½ (total liabilities − current liabilities).
For firms that do not classify liabilities (banks, insurers, some utilities), *F* = 0.75 × total liabilities.
Robustness: *F*_debt = current debt + ½ long-term debt, the Bharath–Shumway (Compustat) convention. A balance
sheet older than 15 months is not used.

**Events.** Every 8-K tagged Item 1.03 by a universe CIK was read. The 47 that matter for the study are
listed in `data/events_verified.csv`: 29 events, 10 excluded and 8 before the sample. A filing counts as an event
only if the registrant itself, or its holding company, filed under Chapter 11. A subsidiary's filing (for
example EchoStar's 2026 filing by Hughes Satellite Systems), an emergence or plan-confirmation notice, and a
mis-tagged item do not count (`status = excluded`, with a note). JCPenney's 2014 Item 1.03 tag is an example
of the last kind. Filings before the first scorable month (Charter 2009, Fannie Mae 2008 and others) are
kept as `pre_sample`. **29 verified bankruptcies** remain, 2010–2024. A firm leaves the sample at its first
event, so post-reorganisation equity never enters.

**The data gap.** In the price snapshot, the post-exit history of many dead labels comes from Quandl's WIKI
file, which ends on 2018-03-27. **13 of the 29 events cannot be scored** because the firm has no priced
month in the 24 months before its filing: Ambac, A&P, Frontier, Diamond Offshore, Valaris, JCPenney,
Mallinckrodt, Endo, Bed Bath & Beyond, Yellow, Rite Aid, Big Lots and Tupperware
(`results/events_not_scorable.csv`). Their earlier months stay in the panel with correct labels. Sixteen events
are scorable at 24 months, 15 at 12 months (14 non-financial plus SVB). This is the binding constraint of
the study, and Section 7 discusses what it does and does not bias.

---

## 3. Models and method

### 3.1 Notation and the Merton model

On a filtered probability space (Ω, 𝓕, (𝓕_t), P), the firm's asset value follows a geometric Brownian motion
under the physical measure P,

  dV_t = μ V_t dt + σ_V V_t dW_t,

and under the risk-neutral measure Q the drift μ is replaced by the risk-free rate r. The firm has issued
zero-coupon debt with face value F maturing at T (one year here). Equity holders receive max(V_T − F, 0), so
equity is a European call on V with strike F:

  E = V N(d₁) − F e^{−rT} N(d₂),  d₁ = [ln(V/F) + (r + σ_V²/2)T] / (σ_V √T),  d₂ = d₁ − σ_V √T.   (1)

By Itô's lemma, equity volatility and asset volatility are linked through the option's delta, ∂E/∂V = N(d₁):

  σ_E E = N(d₁) σ_V V.   (2)

Default happens if V_T < F. Under P,

  DD = [ln(V/F) + (μ − σ_V²/2)T] / (σ_V √T),  PD = P(V_T < F) = N(−DD).   (3)

Derivations are in Appendix A.

### 3.2 The seven scores

| Score | Definition | Fitted? |
|---|---|---|
| **Solved DD** | solve (1)–(2) for (V, σ_V) at each firm-month; DD from (3) with μ = r | no |
| **Naive DD** | Bharath–Shumway: V = E + F, σ_D = 0.05 + 0.25 σ_E, σ_V = (E/V)σ_E + (F/V)σ_D, μ = r₁₂ | no |
| **Placebo DD** | solved DD after shuffling F across firms within each month (seed 27; 20 more seeds as robustness) | no |
| Equity volatility | σ_E | no |
| Book leverage | total liabilities / total assets | no |
| Logits | market-only (ln σ_E, r₁₂, ln E); volatility-only; balance-only (leverage, ln assets); same-inputs (ln E, ln F, ln σ_E, r₁₂); market + DD; DD only | yes, out of sample |

The pre-registration left the drift of the solved DD open. The main specification uses μ = r, which makes the
solved DD a pure function of (E, σ_E, F, r). The naive model's past-return drift is applied to the solved DD
as an ablation, and it turns out to matter (Section 4.5).

### 3.3 Out-of-sample protocol

* **Forecast dates** are month ends. **Target** y_h = 1 if the firm's verified Chapter 11 filing falls in
  (t, t + h months], for h = 3, 6, 12 (main) and 24. Rows on or after the event are dropped.
* **Labels are used only once resolved.** A row dated t is scored only if t + h ≤ November 2026.
* **Logits** are refit every January on all earlier rows whose label had resolved by that date (date ≤ 31 Dec of
  the previous year − h). Features are standardised on the training rows, and the slopes carry a ridge penalty
  of 1.0, which is a N(0, 1) prior. Each refit needs at least 4 distinct bankrupt firms in its training set.
  The first refit with that many is January 2016, which fixes the **common sample: January 2016 to
  November 2025, 57,851 firm-months, 604 firms, 10 bankrupt firms**. All H1–H5 tests use this sample, so
  every score is compared on identical rows. Raw scores (the DDs, σ_E, leverage) need no fitting and are
  also scored on the longer 2010–2025 sample.
* **Metric.** The AUC is the probability that a randomly chosen firm-month that precedes a bankruptcy is ranked
  riskier than a randomly chosen one that does not. It is the pre-registered main metric because DD is used
  in practice to rank. Brier and log scores are reported for the scores that produce probabilities.

### 3.4 Inference

All intervals and p-values come from a **firm-clustered bootstrap** with 1,000 draws (seed 27). Each draw
resamples firms with replacement and keeps all of a firm's months, since one firm's months are strongly
dependent. Differences between scores are computed draw by draw on the same resample, so they are paired.
The weighted AUC is computed exactly in O(n) per draw from firm multiplicity weights
(`src/oos.py:FastAUC`, tested against the plain AUC on duplicated rows). One-sided p-values are the share of
draws on the wrong side of the null. H1 is a TOST equivalence test with a ±0.01 margin. The five p-values are
Holm-adjusted.

---

## 4. Results

### 4.1 The horse race on one common sample

![Same horse race, one common sample](figures/fig2_auc_forest.png)

| Score (2016–2025, 10 bankrupt firms) | AUC | 95% CI | Brier ×10³ | Log score ×10³ |
|---|---|---|---|---|
| Naive DD | **0.986** | 0.969–0.997 | 21.0 | 66.9 |
| Logit on DD's own inputs | 0.981 | 0.958–0.996 | 1.2 | 5.8 |
| Logit: market variables + DD | 0.965 | 0.908–0.996 | 1.2 | 6.6 |
| Solved Merton DD | 0.955 | 0.890–0.993 | 2.2 | 11.5 |
| Logit on DD only | 0.952 | 0.880–0.993 | 1.5 | 8.1 |
| Logit: volatility + return + size | 0.947 | 0.855–0.995 | 1.4 | 7.1 |
| Equity volatility | 0.913 | 0.785–0.986 | | |
| Logit: volatility only | 0.906 | 0.765–0.987 | 1.8 | 9.6 |
| Placebo DD (debt shuffled) | 0.899 | 0.730–0.989 | | |
| Book leverage | 0.718 | 0.570–0.888 | | |
| Logit: leverage + size | 0.599 | 0.393–0.806 | 1.4 | 10.8 |

Base rate: 0.14% of firm-months precede a filing within 12 months.

Everything built on market data ranks bankrupt firms extremely well, and the balance sheet on its own is
weak. A logit on leverage and size is barely better than chance. The ordering within the top group is not
the one theory suggests: the naive DD, which solves nothing, comes first.

### 4.2 The pre-registered hypotheses

| | Claim | Estimate | 95% CI | p (raw) | p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| H1 | naive and solved DD rank equally (\|ΔAUC\| < 0.01) | naive − solved = +0.031 | 0.004 to 0.079 | 0.686 | 1.000 | **not supported**: the naive DD is better |
| H2 | DD beats each leg alone (smaller of the two gaps) | +0.049 | 0.006 to 0.124 | <0.001 | <0.005 | supported |
| H3 | adding DD to market variables helps | +0.018 | 0.001 to 0.052 | <0.001 | <0.005 | supported |
| H4 | the formula adds nothing over its inputs | same-inputs logit − DD = +0.026 | 0.003 to 0.068 | <0.001 | <0.005 | supported, and more: the logit is better |
| H5 | placebo keeps ≤ 2/3 of DD's skill | ratio 0.88 | 0.59 to 0.99 | 0.951 | 1.000 | **not supported**: the placebo keeps most of it |

p-values below 0.001 mean no bootstrap draw fell on the wrong side. With 1,000 draws that is the resolution
of the test, not an exact zero.

Read together, the five verdicts give a consistent picture. The balance sheet does carry information beyond
the market variables (H2, H3), but not much (H5). And the Merton formula is not the best way to use it (H1,
H4).

### 4.3 How much of DD is the balance sheet? The placebo

The placebo keeps 88% of the solved DD's skill above chance in the common sample. On the longer 2010–2025
sample, with 14 bankrupt firms, it keeps 91% (AUC 0.928 against 0.971). Twenty more shuffles give placebo AUCs
of 0.923 to 0.941 there (mean 0.933) and 0.899 to 0.922 in the common sample (mean 0.911), so the
pre-registered draw is, if anything, on the unlucky side for the placebo (`results/placebo_draws.csv`).

Why does someone else's debt work almost as well? Because DD's cross-sectional variation is dominated by
σ_V ≈ σ_E E/V. A firm whose equity is very volatile has a low DD whatever its debt. The shuffle also keeps
each month's distribution of F, so a random F still places each firm's equity at a typical level of
leverage. The balance sheet decides the order *among* volatile firms, and that is where its 3–5 AUC points
come from.

Panel (a) of the star chart shows the same thing in event time. Twelve months before filing, the median
bankrupt firm was among the riskiest 0.6% of the universe by DD, 1.3% by volatility alone, 2.4% by the
placebo and 22% by book leverage. Two years before filing the ordering is the same, but all market signals
are near the riskiest 5–8%. Book leverage barely moves until the final quarter.

### 4.4 The balance sheet's value grows with the horizon

| Horizon | Bankrupt firms | Solved DD | Placebo DD | σ_E alone | Book leverage | DD − placebo (95% CI) |
|---|---|---|---|---|---|---|
| 3 months | 12 | 0.988 | 0.965 | 0.974 | 0.795 | +0.022 (0.001 to 0.062) |
| 6 months | 12 | 0.982 | 0.946 | 0.960 | 0.778 | +0.035 (0.002 to 0.101) |
| 12 months | 14 | 0.971 | 0.928 | 0.940 | 0.772 | +0.043 (0.007 to 0.113) |
| 24 months | 15 | 0.931 | 0.880 | 0.881 | 0.747 | +0.051 (0.021 to 0.092) |

Non-financial firms, all resolved months 2010–2025. Near the filing, the stock price has already done the
work and the balance sheet adds about 2 points. Two years out, the market's signal is weaker (σ_E alone falls
from 0.974 to 0.881) and the firm's own debt adds 5 points, the only horizon where the interval is clearly
away from zero. This is the economically interesting result: **the structural half of the structural model
is a long-horizon signal**. The rise is monotone, but the four intervals overlap, so the slope itself is not
statistically established.

### 4.5 The formula is not the best aggregator

The same-inputs logit, which sees exactly ln E, ln F, ln σ_E and r₁₂, beats the solved DD by 2.6 points. Its
coefficients at the last refit (standardised) are −2.19 on ln E and +2.52 on ln F, close to equal and opposite,
so the logit has learned market leverage ln(F/E). The weight on ln σ_E is +0.30 and on the past return −0.90.
Relative to Merton, the data put more weight on leverage and on recent returns and less on volatility.
Campbell, Hilscher and Szilagyi (2008) report the same pattern on a CRSP-wide sample.

The naive DD's win over the solved DD (H1) has a specific source. Its drift is the past 12-month stock return,
which makes it partly a momentum signal. Giving the solved DD the same drift:

| Sample | Naive DD | Solved DD (μ = r) | Solved DD (μ = r₁₂) |
|---|---|---|---|
| 2010 to 2018-03 (9 firms) | 0.976 | **0.982** | 0.952 |
| 2018-04 to 2025 (6 firms) | **0.986** | 0.957 | 0.985 |
| 2010–2025 (14 firms) | 0.979 | 0.971 | 0.965 |

In the first half the solved DD is slightly better and the drift hurts. In the second half the drift is the
whole difference. With 6 and 9 bankrupt firms per half, I read this as "the drift matters and its sign is not
stable", not as a rule.

### 4.6 Ranks well, prices badly

![Calibration](figures/fig3_calibration.png)

On all resolved non-financial firm-months from 2010 to 2025, the sum of the monthly 12-month PDs divided by 12
(each firm-year is forecast twelve times) implies **38.5 bankruptcies for the solved DD and 247 for the naive
DD, against 14 bankrupt firms**. The overstatement sits where it matters. Among firm-months with solved DD below
0, the model says 64% and 22% filed within a year. Between 0 and 1 the model says 27% and 7.5% filed. Deep in
the safe tail the model is too confident. One firm, PG&E, filed in January 2019 from a solved DD above 4 for
nine of its last twelve months. Its liabilities from the 2017–18 California wildfires were not on any balance
sheet until shortly before the filing.

This is the usual finding that N(−DD) is not a probability (Crosbie and Bohn 2003 map DD to empirical default
frequencies for this reason). The logits, fitted on realised frequencies, have far better Brier and log
scores than either DD.

### 4.7 Stress windows

| Window (forecast dates) | Bankrupt firms | Solved DD | σ_E alone | Book leverage |
|---|---|---|---|---|
| COVID, 2019-07 to 2020-12 | 4: McDermott, Chesapeake, Briggs & Stratton, Denbury | 0.968 (0.948–0.993) | 0.947 (0.909–0.990) | 0.651 (0.431–0.959) |
| Rates and banks, 2022–23 | non-financial: none scorable; financial: SVB | SVB in the riskiest 3.7% of all firms and 1.7% of ~120 financials by DD (median month) | riskiest 2% of financials | |
| 2008 | not scorable: XBRL balance sheets start in 2009–2011 | | | |

In the COVID window, DD keeps its edge over volatility alone. SVB, the only scorable event of 2022–23, is
more interesting than a single data point suggests. In the twelve months before the March 2023 run, its
solved DD sat around 1.4 to 1.9 and ranked it among the riskiest 2% of financial firms in the median month. That
was not because of its balance sheet: its book liabilities, mostly deposits, looked like any bank's.
Its equity volatility was in the riskiest 2% of financials, as the market priced the unrealised losses on its
bond portfolio. The model flagged SVB through the market leg, which is this paper's main result in a single
case. One event cannot validate DD for banks, which is why financials stay out of the main test, as
pre-registered.

---

## 5. Robustness and ablations

![Robustness: sub-periods and ablations](figures/fig4_subperiods_ablations.png)

| Check | Result |
|---|---|
| Including financials (15 firms, 2010–2025) | DD 0.968, placebo 0.926, σ_E 0.941: the same picture |
| Debt-only default point (F = current debt + ½ long-term debt) | DD falls to 0.767 (0.552–0.936). XBRL debt tags are missing or inconsistent for many firms, so total liabilities are the more reliable default point here |
| Drift of the solved DD = past return | 0.965 vs 0.971 over 2010–2025; better after 2018, worse before (Section 4.5) |
| 20 placebo seeds | placebo AUC 0.923–0.941 over 2010–2025; the H5 conclusion holds for every seed |
| DD minus σ_E, by sub-period | +0.020 (0.006–0.054) before 2018-04, +0.041 (0.007–0.114) after: positive in both |
| Solver | the two-equation solve converged for 100% of firm-months (|residual| < 10⁻⁶ σ_E E) |

---

## 6. What drives the results

Why does a random firm's debt work almost as well as the firm's own? The placebo removes the firm's own F,
but it keeps the two market signals of distress. **Volatility**: a firm heading for Chapter 11 has equity
volatility in the top 1–2% of the universe a year before filing (Section 4.3), and DD divides by
σ_V ≈ σ_E E/V. **Collapsed equity**: the placebo keeps E. A firm whose market value has fallen by 80% looks
highly levered against *any* typical debt level drawn from the month's distribution, because ln(V/F) is low
when E is small relative to F, whoever's F it is. Between them, these two inputs reproduce most of the ranking.
The firm's own F adds information only where its debt is unusual for its equity value. That matters more at
long horizons, before the stock price has fully reacted, and the debt load is a slow-moving state variable
that the market has not yet priced in full.

---

## 7. Limitations

1. **Few events.** 10 bankrupt firms in the common sample, 14 over 2010–2025. Every interval is wide, the
   horizon profile's slope is not significant, and the sub-period comparisons rest on 6 and 9 firms. The
   firm-cluster bootstrap is itself unreliable with this few event clusters (each draw has a different
   number of bankrupt firms, and some have very few), so the intervals should be read as approximate.
2. **The 2018 data gap is not random.** The 13 unscorable events are concentrated in 2020–2024 retail,
   pharma and offshore drilling, and those firms' last pre-filing years are missing from the panel as non-events
   too. This shrinks the second-half sample and removes the slow-burn retail bankruptcies (JCPenney, Bed Bath &
   Beyond, Rite Aid, Big Lots), whose balance sheets were heavy with lease liabilities. If the balance sheet
   mattered more for those, the placebo share reported here is an upper bound.
3. **Restatements can leak.** The XBRL frames API stores the latest filed value for a period. A balance sheet
   restated after its first filing enters with the restated value from the original filing date. Restatements
   of total assets and liabilities are rare and usually small, but this is a known look-ahead channel.
4. **Selection by the S&P 500.** Firms entered the universe by being large. The conclusions are about large
   firms that fall, not about the small-cap bankruptcies that dominate CRSP-wide counts.
5. **Event definition.** Chapter 11 by the registrant. Distressed exchanges, out-of-court restructurings and
   payment defaults that never reached a filing are not events, so the target is bankruptcy, not default.
6. **No 2008.** XBRL begins in 2009 for the largest filers and 2011 for the rest. The study cannot say how DD
   behaved in the financial crisis.
7. **Financials.** Shown apart, as pre-registered. One financial event (SVB, which DD did flag, through its
   volatility) is not evidence about banks in general.
8. **Pre-registration deviations**, all made before the results they affect were seen, and all listed here:
   (i) universe restricted to S&P-ever firms, because no free source prices small bankrupt firms;
   (ii) XBRL frames instead of company facts, for speed, with the same timing rule;
   (iii) the hand check of each Item 1.03 filing excludes subsidiaries and emergence notices;
   (iv) the logit ridge (1.0), the minimum of 4 training bankruptcies and therefore the 2016 start of the
   common sample, which the pre-registration did not anticipate;
   (v) the solved-DD drift (μ = r), which the pre-registration did not specify;
   (vi) 20 extra placebo shuffles, added as robustness after the referee review (Section 8).

---

## 8. Referee-style self-review: what it changed

| Objection | Response |
|---|---|
| "One placebo shuffle is one random draw; the result may be luck." | Added 20 more seeds. The pre-registered draw is at the low end of the placebo distribution, so H5's rejection is conservative. The shuffle is now ordered by (date, firm) before permuting, so a seed always gives the same draw. |
| "Can a balance sheet ever enter before its period ended?" | A new unit test checks it. It found one firm-quarter whose matched filing date preceded the period end by 237 days. Such matches are now discarded, and 20 share counts dated after their filing are now usable only from the later date. Results changed in the fourth decimal. |
| "The share-count filter could be using the future." | The unit-error filter is trailing: a jump is accepted only once a *later, different* filing confirms it. Three unit tests cover scale slips, confirmation, and a single filing carried forward. |
| "Dropping firms with absurd market-to-assets uses the full sample." | It removes four firms: two wrong ticker-to-CIK maps, plus Fannie Mae and Freddie Mac. None is a scored event, and the rule uses market-to-assets, not outcomes. |
| "The 2022–23 window says SVB was 'missed'." | An early draft read the stored percentile the wrong way round (a low DD percentile means *riskier*). The stress table now reports SVB's rank among all firms and among financials, and the text was corrected: DD flagged SVB, through volatility. |
| "The naive DD's win contradicts Bharath–Shumway's equivalence." | Bharath and Shumway also found the naive DD slightly better in some specifications. Here the source is isolated: the drift (Section 4.5). |
| "AUC on 10 events is fragile." | Stated in Limitations. Every headline is also given on the 14-event 2010–2025 sample and per sub-period, and the qualitative conclusions agree. |
| "Is the price snapshot really what was used?" | `src/fetch_prices.py` downloads the pinned file, checks its SHA-256 and regenerates the two price files. The regenerated files match the committed ones to the fourth decimal. |
| "The textbook PD is a straw man." | Agreed. It is reported because it is still quoted as a probability in practice. The ranking results do not depend on it. |

---

## 9. Conclusion

On large US firms that fall from the S&P 500, the Merton distance to default is an excellent bankruptcy
ranker, but most of its skill is the stock market's. Replacing a firm's own debt with a random firm's
keeps about 90% of DD's skill above chance. The firm's own balance sheet adds 2 AUC points three months
before filing and 5 points two years before. The formula is not the best use of its inputs either: a refit
logit of the same four variables, or the naive DD with its momentum drift, ranks better, and N(−DD) overstates
bankruptcy frequencies roughly threefold. For a credit desk, the practical reading is to use DD for
long-horizon screening, where the balance sheet earns its place. At short horizons, equity volatility and
recent returns carry almost all of the information, and a calibrated logit should translate them into
probabilities.

---

## Appendix A. Derivations

**A.1 Equity as a call.** With a single zero-coupon debt issue of face F due at T, at maturity the debt holders
receive min(V_T, F) and the equity holders receive the residual, V_T − min(V_T, F) = max(V_T − F, 0). Under
Q, V_T = V exp[(r − σ_V²/2)T + σ_V √T Z] with Z ~ N(0, 1). Then

E = e^{−rT} E^Q[max(V_T − F, 0)] = e^{−rT} [E^Q(V_T 1{V_T > F}) − F Q(V_T > F)].

Q(V_T > F) = Q(Z > −d₂) = N(d₂). For the first term, change measure with dQ*/dQ = V_T/(V e^{rT}), under which
Z has mean σ_V √T, so E^Q[V_T 1{V_T > F}] = V e^{rT} Q*(V_T > F) = V e^{rT} N(d₁). This gives (1).

**A.2 The volatility link.** E_t = C(V_t, t) is a smooth function of V_t. By Itô's lemma the diffusion term of dE
is C_V σ_V V dW, so the instantaneous volatility of E satisfies σ_E E = C_V σ_V V, and C_V = N(d₁) (the call's
delta). This gives (2). It holds instantaneously. Using it with a 252-day σ_E assumes σ_E is roughly
constant over the window, which it is not for firms approaching default (σ_E rises as leverage rises). This is
the motivation for the iterative KMV estimator (A.5).

**A.3 Distance to default and PD.** Under P, ln V_T = ln V + (μ − σ_V²/2)T + σ_V √T Z. Default V_T < F occurs iff
Z < −[ln(V/F) + (μ − σ_V²/2)T]/(σ_V √T) = −DD, so PD = N(−DD). With μ = r, N(−DD) = N(−d₂) is the
risk-neutral default probability, which overstates the physical one when μ > r. This is one of the reasons
the textbook PD is badly calibrated.

**A.4 Solving the two equations.** For fixed σ_V, the call price is strictly increasing and convex in V, with
∂E/∂V = N(d₁) ∈ (0, 1) and bounds V − F e^{−rT} ≤ C ≤ V. So V lies in [E, E + F e^{−rT}], and Newton's method
started at the upper bound decreases monotonically to the root (convexity). The implementation
(`src/merton.py:invert_call_for_V`) adds a safeguard that never steps below the midpoint to the lower bound.
That leaves one equation in σ_V, g(σ_V) = N(d₁)σ_V V(σ_V) − σ_E E = 0. I solve it by bisection on ln σ_V over
[10⁻⁴, 5], which cannot diverge for deeply insolvent firms. A root is accepted if |g| < 10⁻⁶ σ_E E and
E/(E + F) > 0.1% (below that the system is close to unidentified). I do not prove the root is unique. On this
panel every firm-month met the tolerance, and the unit tests recover (V, σ_V) from synthetic (E, σ_E) to 10⁻⁸.

**A.5 Naive DD.** Bharath and Shumway (2008) skip the solve: V = E + F, debt volatility σ_D = 0.05 + 0.25σ_E
(debt of risky firms is riskier), σ_V = (E/V)σ_E + (F/V)σ_D (a weighted average, ignoring correlation),
and μ = the firm's past-year stock return. The iterative KMV estimator, which inverts (1) on each day of
the past year and re-estimates σ_V from implied asset returns until convergence, is implemented and
unit-tested (`iterative_kmv`). As pre-registered, it is not run on the panel, because Bharath and Shumway
find it ranks like the solved DD and it needs a year of daily share counts per forecast.

**A.6 AUC and its clustered bootstrap.** For scores s and labels y, AUC = P(s_i > s_j | y_i = 1, y_j = 0) + ½
P(s_i = s_j | ·), the Mann–Whitney statistic divided by n₁n₀. In a bootstrap draw firm k appears w_k times. The
weighted AUC is Σ_{i:y=1} Σ_{j:y=0} w_i w_j [1{s_i > s_j} + ½ 1{s_i = s_j}] / (Σ_{y=1} w_i Σ_{y=0} w_j),
computed in one pass over pre-sorted scores. Paired differences use the same w for both scores.

**A.7 Penalised logit.** For standardised features x and labels y, the fitted β maximises
Σ_i [y_i x_iᵀβ − ln(1 + e^{x_iᵀβ})] − (λ/2)‖β_{−0}‖², with λ = 1 and the intercept unpenalised. That is the
posterior mode under independent N(0, 1) priors on the slopes. Newton steps are halved until the objective
increases. With 4–14 training bankruptcies an unpenalised fit can separate the data, and its coefficients then
diverge.

**A.8 TOST and Holm.** H1 rejects non-equivalence at 5% if the bootstrap 90% interval of ΔAUC lies inside
(−0.01, 0.01). Its p-value is the larger of the two one-sided p-values. Holm (1979): sort the five p-values,
multiply the k-th smallest by (5 − k + 1), and enforce monotonicity.

---

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh          # about 5 minutes: evaluation, figures, 19 unit tests
python src/fetch_prices.py   # optional: rebuild the price files from the pinned 237 MB snapshot
```

`src/data.py` builds the point-in-time panel; `src/merton.py` holds the naive, solved and iterative DD
engines; `src/oos.py` the features, placebo, expanding-window logits and fast clustered AUC;
`src/stats.py` the logit, scores and multiple-testing helpers; `src/evaluate.py` writes every table in
`results/`; `src/figures.py` draws the four figures. The tests cover the Merton engines against closed-form
round trips, the AUC and bootstrap, the logit, the share-count filter, event labelling and the
balance-sheet timing rule.

## References

* Afik, Z., Arad, O. and Galil, K. (2016). Using Merton model for default prediction: an empirical assessment of
  selected alternatives. *Journal of Empirical Finance* 35.
* Bharath, S. and Shumway, T. (2008). Forecasting default with the Merton distance to default model. *Review of
  Financial Studies* 21(3).
* Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political
  Economy* 81(3).
* Campbell, J., Hilscher, J. and Szilagyi, J. (2008). In search of distress risk. *Journal of Finance* 63(6).
* Crosbie, P. and Bohn, J. (2003). Modeling default risk. Moody's KMV.
* Duffie, D., Saita, L. and Wang, K. (2007). Multi-period corporate default prediction with stochastic
  covariates. *Journal of Financial Economics* 83(3).
* Hillegeist, S., Keating, E., Cram, D. and Lundstedt, K. (2004). Assessing the probability of bankruptcy.
  *Review of Accounting Studies* 9(1).
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
  Statistics* 6(2).
* Jones, E. P., Mason, S. and Rosenfeld, E. (1984). Contingent claims analysis of corporate capital structures:
  an empirical investigation. *Journal of Finance* 39(3).
* Merton, R. (1974). On the pricing of corporate debt: the risk structure of interest rates. *Journal of
  Finance* 29(2).
* Ronn, E. and Verma, A. (1986). Pricing risk-adjusted deposit insurance: an option-based model. *Journal of
  Finance* 41(4).
* Schuirmann, D. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing
  the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics* 15(6).
* Shumway, T. (2001). Forecasting bankruptcy more accurately: a simple hazard model. *Journal of Business*
  74(1).
* Vassalou, M. and Xing, Y. (2004). Default risk in equity returns. *Journal of Finance* 59(2).
