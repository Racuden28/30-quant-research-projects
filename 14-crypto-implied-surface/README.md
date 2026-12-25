# Does the Crypto Smile Know Where Volatility Goes?

*Project 14 of 30 · Implied volatility surfaces · Bitcoin and Ether options on Deribit, 2019–2026*

![Star chart](figures/fig1_skew_sign_and_stickiness.png)

*Figure 1 (star chart). A: the 30-day 25-delta risk reversal (call vol minus put vol) of Bitcoin and Ether.
Unlike equity indices, the crypto skew changes sign, so it can be tested as a forecast. The shaded band is
the data gap (section 2). B: the realised reaction of 30-day ATM vol to a 1% spot move, by octile of the
previous day's skew, against three rules. The fitted line is R = 1.66 for Bitcoin. It sits above sticky strike
(R = 1) and below the "two times the skew" rule of local volatility (R = 2).*

## Abstract

Equity index skews have pointed the same way every day since 1987, so a claim like "the skew predicts how
volatility moves with spot" can never fail there. Bitcoin and Ether options can: their 25-delta risk reversal
changes sign by tens of volatility points several times a year. I build a daily implied-volatility surface for
both coins from every Deribit option trade printed between 08:00 and 16:00 UTC: 6.4 million trades from April
2019 to March 2023 and every trade from November 2024 to November 2026. Each expiry gets a robust SVI fit with
the forward taken from coin-margined put–call parity. The surfaces reproduce Deribit's own order-book DVOL
index with a correlation of 0.997 (Bitcoin) and 0.988 (Ether). Four pre-registered questions follow.

1. **Skew-stickiness (H1).** At-the-money vol moves with spot at **R = 1.66 ± 0.17 times the skew for Bitcoin
   and 1.55 ± 0.15 for Ether**. The ratio is the same whether the day starts with a put skew or a call skew
   (p = 0.79 and 0.84), and nothing is left once the skew is known. Sticky strike (R = 1) and sticky moneyness
   (R = 0) are both rejected. But the ratio is not stable. On the days the design never saw (July 2022 onwards) it
   falls to **1.22 ± 0.17 (Bitcoin) and 1.16 ± 0.26 (Ether)**, and Bitcoin's ratio after the ETF launch
   is lower than before it (1.26 vs 1.71, p = 0.043 before multiple-testing adjustment).
2. **Forecasting the spot–vol beta (H1b).** The skew does *not* forecast the next 30 days' realised spot–vol
   beta better than the trailing 30-day beta. All six Diebold–Mariano tests have Holm-adjusted p ≥ 0.82.
3. **Tomorrow's smile (H3).** Shifting today's smile by the out-of-sample R beats sticky strike by **8.3% of MSE for
   Bitcoin (Holm p = 0.008) and 6.0% for Ether (Holm p = 0.04)**, and by 14% on the days with the largest moves.
   It does not beat sticky moneyness over the full sample. In 2024–26 sticky moneyness wins outright, because the
   smile's curvature, not just its slope, moves with spot.
4. **Risk-neutral vs physical smile (H2).** Strike by strike, the market's 30-day smile lies inside the 95% band of
   the volatility at which a daily delta-hedged seller broke even, except Bitcoin's upside calls. There the seller
   earned **+7.9% of ATM vega-vol (CI +2.0 to +13.4) at one standard deviation**. In 2024–26 both wings of both
   coins were overpriced at two standard deviations.

The pre/post-ETF comparison (H4) is weak by construction, because the option data have a 20-month gap
around the launch. The share of days with a put skew rose from 59% to 78% for Bitcoin (Holm p = 0.07), but
the mean risk reversal did not change significantly.

## 1. Motivation and question

An implied-volatility surface is usually treated as a price list: one number per strike and expiry, used to quote and
to mark. It is also a forecast. Its slope across strikes, the skew, is the market's statement about how volatility
will move when the price moves. In a stochastic-volatility world, the short-dated ATM skew is to first order the
risk-neutral covariance between returns and volatility changes (Bergomi 2016, ch. 8). If that statement is right, the
skew should tell you in advance how ATM vol will react to spot. This matters for anyone who hedges options. The
delta of an option depends on how the smile moves with spot (project 16 measured the cost of getting this wrong).

**Research question.** Is the crypto smile a forecast of how volatility moves with price, or only a price?

- **H1 (skew-stickiness).** The day-t skew predicts the day-(t+1) co-movement of ATM vol and spot, with one stable
  skew-stickiness ratio R in both put-skew and call-skew regimes (H1a). It also predicts the next 30 days' realised
  spot–vol beta better than the trailing 30-day beta does (H1b).
- **H2 (risk-neutral vs physical smile).** Strike by strike, the market's 30-day smile sits above the volatility at
  which a daily delta-hedged seller would have broken even. Project 04 built that *physical* smile for seven ETFs
  without any option data. Here the risk-neutral smile is observed, so the gap between the two is a strike-resolved
  volatility risk premium.
- **H3 (sticky rules).** Out of sample, a rule that shifts today's smile by the estimated R predicts tomorrow's
  smile better than sticky strike and sticky moneyness.
- **H4 (structural break).** The crypto skew became more equity-like after the US spot bitcoin ETFs began trading on
  11 January 2024.

**Preregistration.** The hypotheses, data pipeline and every test were written and first run on April 2019 to June 2022,
before any later data were downloaded. Those numbers are frozen in `results_prelim/`. Section 6 re-estimates the two
headline statistics on the days that run never saw: an informal holdout.

**Related work.** The skew-stickiness ratio and its local-vol value of 2 come from Bergomi (2009, 2016). The sticky-strike /
sticky-delta taxonomy is Derman (1999). Daily-vs-skew regressions on equity indices are in Vähämaa (2004) and
Daglish, Hull and Suo (2007). On crypto, Alexander and Imeraj (2021, 2023) document Deribit's skew and DVOL, and
Hou et al. (2020) fit SVCJ models to Bitcoin options. To my knowledge no paper uses the crypto skew's sign changes to
test whether a single R holds in both put- and call-skew regimes, or compares the observed crypto smile with a
break-even physical smile strike by strike.

## 2. Data

**Options.** Every BTC and ETH option trade on Deribit between 08:00 and 16:00 UTC on each day of two windows:
1 April 2019 to 31 March 2023 and 21 November 2024 to 20 November 2026. The source is Deribit's public, key-free history
API (`history.deribit.com`, `get_last_trades_by_currency_and_time`). Deribit carried roughly 85–90% of crypto option
volume over the period, so this is close to the whole market. Each trade record carries the instrument, price in coin,
the exchange's implied volatility of the trade, and the index price at the time.

**Spot and DVOL.** Hourly BTC-PERPETUAL and ETH-PERPETUAL closes (the hedge instrument and the spot series, sampled at
12:00 UTC) and Deribit's DVOL index (hourly, from its March 2021 launch) come from the same exchange's public endpoints.

**Why trades and not quotes.** Free historical order-book snapshots of Deribit do not exist; trades do. Trade IVs are
noisier than mid quotes, so the fit is weighted by trade count and robustified (section 3), and the result is validated
against DVOL, which the exchange computes from its live order book (section 4).

**How the data were moved.** Deribit is not reachable from the cloud machine this was built on, so the trades were pulled
in a browser. For 2019–2023 they were reduced there to one row per instrument and day (median trade IV, median index
price, trade count, and for strikes within 6% of spot the median coin price). Only the out-of-the-money side is kept,
plus both sides near the money for put–call parity. This is `data/deribit_option_quotes.csv.gz` (412,427 rows from
6.42 million trades). For 2024–2026 the transfer channel had become too narrow for raw rows. The surfaces were
therefore **fitted inside the browser** with the same Python code (`surface.py`, `stickycore.py`), compiled to
WebAssembly with Pyodide. Only the numbers the analysis needs came back: the two SVI slices that bracket 30 days, the
arbitrage diagnostics, and the sticky-rule ingredients (`data/postgap_surface_extract.txt.gz`, `src/browser_extract.py`).
`tests/test_extract.py` checks that the extract reproduces the local pipeline on 2022 data.

**The gap.** Between the two passes, Deribit's history endpoint stopped serving older option trades. On 20 December 2026 it
returns trades from 21 November 2024 onwards and an empty list for every earlier date (checked day by day around
the boundary, for both coins). April 2023 to 20 November 2024 is therefore missing, and no free source with the same
content was reachable. No return, beta, P&L path or forecast is computed across the gap. DVOL, which needs no trades,
covers it, and shows that the gap is not an unusual volatility period (Figure 4). The gap has two costs. The ETF
date (January 2024) falls inside it, so H4 compares two windows rather than the days around an event. And after the
gap only the 30-day tenor is available; the 7- and 90-day tenors exist only for 2019–2023.

**Stress windows.** Listed crypto options with usable liquidity start in 2019, so there is no 2008. The stress
windows are the crypto crashes in the sample: the Covid crash (March 2020), the China mining ban (May 2021),
Luna / Three Arrows (May–June 2022), the FTX collapse (November 2022) and the October 2025 liquidation cascade.
The August 2024 yen-carry unwind falls in the gap.

## 3. Building a daily surface from trades

For each day, coin and expiry (2 to 130 days):

1. **Forward.** Deribit options are coin-margined: their price is in BTC or ETH, not dollars. Put–call parity
   in coin units reads C − P = (F − K)/S, so each strike near the money where both a call and a put traded gives
   F = K + S·(C − P). The slice forward is the median over such strikes. That covers 89% (BTC) and 82% (ETH) of
   slices before the gap, and 96% and 91% after it. Slices without a pair take the day's annualised basis
   interpolated in maturity. A day with no pair at all uses spot (49 ETH days in 2019).
2. **Quotes.** Out of the money relative to F, IV between 5% and 400%, at least five strikes with two on each side of
   the forward.
3. **SVI.** Gatheral's raw SVI, w(k) = a + b(ρ(k−m) + √((k−m)² + s²)), with k = ln(K/F) and w = σ²T the total variance.
   It is fitted by weighted least squares (weights √(trade count), capped at 100) from six starting points, with Roger
   Lee's wing bound b(1+|ρ|) ≤ 4 and a non-negative minimum variance. Quotes more than 4 robust standard deviations from the first
   fit are dropped and the slice is refitted once. The median fit error is 0.9 vol points (BTC) and 1.1 (ETH) on all
   slices before the gap, and 0.44 on the liquid 30-day bracketing slices after it.
4. **Arbitrage checks.** Butterfly: Durrleman's density condition g(k) ≥ 0 across each slice's quoted range. It fails
   on 2.7% / 2.8% of slices before the gap and 2.2% / 1.3% after it. Calendar: total variance must not fall with
   maturity at any strike inside the jointly quoted range of two adjacent slices. It fails on 1.6% / 1.7% of pairs
   before the gap and 6.5% / 3.3% after it. The later rate is higher because there are many more weekly and daily
   expiries a few days apart.
5. **Constant maturity.** For 30 days (and 7 and 90 before the gap), total variance at fixed forward log-moneyness is
   interpolated linearly in maturity between the two bracketing expiries. There is no extrapolation.
6. **Summary statistics** of each constant-maturity smile:
   - ATM vol σ_ATM = σ(k = 0)
   - ATM skew ψ = ∂σ/∂k at k = 0
   - 25-delta risk reversal RR = σ(25Δ call) − σ(25Δ put), and the butterfly
   - model-free variance-swap vol: the VIX/DVOL formula applied to the SVI smile, integrated over ±4 ATM standard deviations

The result is 2,184 Bitcoin and 2,029 Ether daily 30-day surfaces.

## 4. Validation against DVOL

![DVOL validation](figures/fig4_dvol_validation.png)

DVOL is Deribit's 30-day model-free volatility index, computed from its live order book. The variance-swap vol of the
surfaces built here from trades alone tracks it closely:

| | correlation | median error | mean absolute error |
|---|---:|---:|---:|
| Bitcoin | 0.997 | +1.4 vol pts | 1.6 vol pts |
| Ether | 0.988 | +2.1 vol pts | 2.5 vol pts |

The small positive bias is expected. Trades lift offers more often than they hit bids, so trade IVs sit slightly
above mid quotes. The SVI wings also add a little variance where DVOL's strike grid stops. Neither affects the tests
below, which use slopes, changes and ratios of the same surface.

## 5. Methods

Notation: σ_t is the 30-day constant-maturity ATM vol on day t, x_t = ln(S_t/S_{t−1}) the 12:00-to-12:00 UTC log
return of the perpetual, and ψ_t = ∂σ/∂ln K the 30-day ATM skew. Calendar days, 365 per year: crypto trades every day.
Probabilities are under the physical measure P except where implied vols (measure Q) are named.

**H1, the skew-stickiness ratio.**
- If the smile were *sticky strike*, ATM vol would slide along today's smile when spot moves: Δσ = ψ·x, so R = 1.
- If it were *sticky moneyness* (sticky delta), the smile would move with spot and ATM vol would not react: R = 0.
- Short-dated local volatility gives R ≈ 2 (Derman's "two times the skew" rule).

The pooled regression is

  Δσ_t = a + c·x_t + R·(ψ_{t−1} x_t) + e_t.

It estimates R and tests c = 0, that is, whether the realised spot–vol beta is proportional to yesterday's skew with
nothing left over. The restricted version (c = 0) gives the headline R. Standard errors are Newey–West with 5 lags. Equality of R
across regimes is a z-test on the two HAC standard errors. Errors in the measured skew attenuate R, so a robustness
check uses a 3-day mean skew.

For H1b the target is the realised spot–vol beta over the *next* 30 days, β_{t+1:t+30} = Cov(Δσ, x)/Var(x), from at
least 20 daily pairs. The competitors are all known at t:
- the implied forecast R̂_t·ψ_t, with R̂ re-estimated on an expanding window ending at t (first forecast after 365 days)
- the parameter-free sticky-strike forecast ψ_t
- the trailing realised beta over t−29..t
- zero

Losses are squared errors. Diebold–Mariano tests use Newey–West variance with 30 lags, because the targets overlap.

**H3, sticky rules.** For every expiry quoted on two consecutive days with 7–120 days left, nine log-moneyness points k′
span the overlap of the two days' quoted ranges. Three rules predict day t+1's SVI vol at k′ from day t's smile and the
forward move x = ln(F_{t+1}/F_t):
- sticky moneyness: σ_t(k′)
- sticky strike: σ_t(k′ + x)
- skew-stickiness: σ_t(k′ + x) + (R̂ − 1)·ψ_t·x

The loss of the third rule is a quadratic in R: MSE(R) = A_s − 2(R−1)B + (R−1)²C, with A_s, B and C computed per slice-day
(`stickycore.py`). So R can be chosen afterwards without refitting. R̂ is the restricted pooled ratio estimated on all
data before the month of day t (re-estimated monthly), so the rule is out of sample. Losses are averaged into one number
per day and compared by Diebold–Mariano (5 lags) on all days and on the 20% of days with the largest moves.

**H2, the risk-neutral and the physical smile.** On every day with a 30-day smile, strikes are placed at
x = −2, −1.75, …, +2 ATM standard deviations, k = x·σ_ATM·√(30/365). A short option at each strike is sold at the
market's own implied vol σ_imp(x) and delta-hedged once a day at 12:00 UTC with the perpetual for 30 days. Its P&L uses
the gamma–theta identity of project 04, ½ Σ Γ_j S_j² (σ² dt − r_j²) with Γ at the quoted vol. It is reported in units of
inception vega × σ_ATM, so +0.05 means the seller kept 5% of ATM vol. The *physical break-even multiplier* m\*(x) is the
multiple of σ_ATM at which the average hedged seller breaks even (project 04's construction, with today's implied ATM
vol as the reference). The *risk-neutral multiplier* is σ_imp(x)/σ_ATM. Confidence intervals come from a moving-block
bootstrap over start dates (blocks of 30 days, 500 resamples), which respects the overlap of 30-day paths.

**H4, the ETF break.** The window before the gap (2019-04 to 2023-03, all pre-ETF) is compared with the window after it
(2024-11 to 2026-11, all post-ETF). The statistics are the mean 25-delta risk reversal, the share of days with a put
skew, and ATM vol, with block-bootstrap intervals (blocks of 30 days, 2,000 resamples), plus R in each window. In the
code and CSVs these two windows are labelled "pre-ETF" and "post-ETF".

**Multiple testing.** Holm adjustment within each family: the six beta-forecast tests, the twelve full-sample
sticky-rule tests and the six ETF tests. Window splits, years, regimes and stress windows are descriptive and labelled as such.

## 6. Results

### 6.1 H1: one skew-stickiness ratio for both skew regimes, but not a constant one

| sample | Bitcoin R (HAC se) | Ether R (HAC se) |
|---|---:|---:|
| all days | **1.66** (0.17) | **1.55** (0.15) |
| days starting with a put skew (ψ < 0) | 1.68 (0.20) | 1.57 (0.17) |
| days starting with a call skew (ψ ≥ 0) | 1.59 (0.26) | 1.49 (0.35) |
| equality, put vs call skew | p = 0.79 | p = 0.84 |
| 3-day mean skew (errors-in-variables check) | 1.63 (0.17) | 1.61 (0.16) |
| 2019-04 to 2023-03 | 1.71 (0.19) | 1.57 (0.16) |
| 2024-11 to 2026-11 | 1.26 (0.12) | 1.35 (0.15) |
| equality, before vs after the gap | p = 0.043 | p = 0.32 |
| **informal holdout: 2022-07 onwards** (`results/holdout_check.csv`) | **1.22** (0.17) | **1.16** (0.26) |
| preliminary run, 2019-04 to 2022-06 (`results_prelim/`) | 1.79 (0.21) | 1.68 (0.18) |

In the unrestricted regression the extra spot term c is −0.03 (se 0.08) for Bitcoin and −0.10 (0.09) for Ether.
Once the skew is known, spot carries no further information about ATM vol, which supports H1a's functional form.
The ratio is the same in put-skew and call-skew regimes (Figure 1B). That is the test equity data cannot run: when
calls are dear, ATM vol rises with spot, by the amount the skew says.

The *level* of R is less stable. On the days not used when the design was frozen, R falls from 1.7–1.8 to about 1.2,
and the 95% intervals (Bitcoin 0.88–1.55, Ether 0.66–1.66) include sticky strike. By calendar year, R ranges from 0.5
(2019) to 2.2 (2020) for Bitcoin. **Read: the crypto smile is not sticky moneyness, and it is closer to sticky strike than to
local volatility's 2. The exact ratio drifts and should be re-estimated, not assumed.**

**H1b is rejected** (`results/beta_forecast_tests.csv`):

| | Bitcoin: MSE vs trailing beta | Ether | Holm p |
|---|---:|---:|---:|
| implied forecast R̂·ψ | +6% (worse) | −14% | 1.00 / 1.00 |
| sticky-strike forecast ψ | −19% | −27% | 0.82 / 0.82 |

The skew and the trailing beta call the *sign* of next month's spot–vol beta about equally well (74% vs 76% of days
for Bitcoin, 74% vs 77% for Ether). The skew does describe how vol reacts to spot from one day to the next. It is not a
better forecast of a month of such reactions than the last month's realised beta.

### 6.2 H3: predicting tomorrow's smile

![Sticky rules](figures/fig5_sticky_rules.png)

| full sample, all days | Bitcoin | Ether |
|---|---:|---:|
| RMSE, sticky strike (vol pts) | 4.53 | 5.42 |
| RMSE, sticky moneyness | 4.41 | 5.38 |
| RMSE, skew-stickiness with out-of-sample R̂ | **4.34** | **5.26** |
| skew-stickiness vs sticky strike, MSE | **−8.3%** (Holm p = 0.008) | **−6.0%** (Holm p = 0.041) |
| same, days with the 20% largest moves | −14.3% (Holm p = 0.017) | −9.2% (Holm p = 0.056) |
| skew-stickiness vs sticky moneyness, MSE | −3.2% (Holm p = 1.0) | −4.4% (Holm p = 1.0) |

H3 is supported against sticky strike and not against sticky moneyness. The window split explains why (Figure 5). In
2019–23 the skew-stickiness rule is best for both coins. In 2024–26 sticky moneyness beats both other rules (Bitcoin
−13% vs sticky strike, p < 0.001; Ether −24%, p = 0.001). The skew-stickiness rule corrects only the slope of the
smile: to first order in x, sticky moneyness is the R = 0 member of the same family. When the smile is strongly curved,
the higher-order terms matter, and moving the whole smile with spot captures them. The R that minimises each window's
smile error in hindsight is 2.0–2.4, larger than the ATM regression's 1.6. Expiries other than 30 days and strikes
away from the money react more strongly than the ATM point.

### 6.3 H2: the market's smile against the smile realised paths charged

![RN vs physical](figures/fig2_riskneutral_vs_physical_smile.png)

| strike (ATM std devs) | −2 | −1 | 0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|
| Bitcoin, implied σ/σ_ATM | 1.32 | 1.11 | 1.00 | 1.03 | 1.17 |
| Bitcoin, break-even σ\*/σ_ATM (95% CI) | 1.25 (1.13–1.36) | 1.07 (0.99–1.15) | 0.95 (0.89–1.01) | 0.96 (0.89–1.02) | 1.09 (0.96–1.17) |
| Bitcoin, seller P&L (CI) | +0.055 (−0.06, 0.15) | +0.038 (−0.04, 0.11) | +0.052 (−0.01, 0.10) | **+0.079 (0.02, 0.13)** | **+0.115 (0.02, 0.21)** |
| Ether, implied σ/σ_ATM | 1.29 | 1.10 | 1.00 | 1.03 | 1.16 |
| Ether, break-even σ\*/σ_ATM (95% CI) | 1.22 (1.13–1.30) | 1.08 (1.01–1.16) | 0.99 (0.93–1.06) | 1.02 (0.95–1.09) | 1.15 (1.02–1.25) |
| Ether, seller P&L (CI) | +0.064 (−0.01, 0.13) | +0.016 (−0.06, 0.08) | +0.007 (−0.06, 0.07) | +0.018 (−0.06, 0.08) | +0.084 (−0.02, 0.19) |

**H2 is mostly rejected.** The crypto smile is about the smile realised paths charged. Ether's implied smile is inside
the physical band at every strike. Bitcoin's is inside it on the put side and at the money, and above it on the call
side. A seller of one-standard-deviation Bitcoin calls kept 7.9% of ATM vol a month after hedging (CI excludes zero; 17
strikes are shown, so one or two unadjusted exclusions could be chance). The premium sits in the wings and is recent.
In 2024–26 both wings of both coins were overpriced at ±2 standard deviations (Bitcoin calls +0.127 [0.064, 0.200], puts
+0.101 [0.015, 0.162]; Ether calls +0.170 [0.090, 0.266], puts +0.101 [0.029, 0.142]).

![P&L by skew regime](figures/fig3_seller_pnl_by_skew_regime.png)

The skew regime matters for the put wing (descriptive). On days that start with a put skew, the market's −2σ put vol was
above the physical one (Bitcoin 1.35 vs 1.24; Ether 1.32 vs 1.21), and put sellers earned about +0.10. On days that start
with a call skew it was below (1.22 vs 1.31; 1.19 vs 1.26), and put sellers lost on average, with wide intervals. The
market's skew swings further than the realised skew it prices.

### 6.4 H4: after the ETFs, and the stress windows

| | 2019-04 to 2023-03 | 2024-11 to 2026-11 | difference (95% CI) | Holm p |
|---|---:|---:|---:|---:|
| Bitcoin, share of days with a put skew | 59% | 78% | +19 pp (+3, +35) | 0.07 |
| Ether, share of days with a put skew | 58% | 75% | +17 pp (0, +34) | 0.13 |
| Bitcoin, mean 25Δ risk reversal | −1.6 | −2.8 vol pts | −1.2 (−3.3, +0.9) | 0.54 |
| Bitcoin, ATM vol | 73% | 43% | −30 pp | 0.003 |
| Ether, ATM vol | 88% | 62% | −26 pp | 0.003 |

After the ETFs, crypto volatility is much lower and the skew points to puts more often: 96% of Bitcoin days in 2026.
But 2022 was already a put-skew year (99% of days), and the mean risk reversal has not moved significantly. With
a 20-month gap and a bear market just before it, the data cannot attribute the change to the ETFs. **H4 is not
supported at conventional levels.** It is a description of two regimes, not an event study.

![Stress windows](figures/fig6_stress_windows.png)

| window | Bitcoin: ATM vol before → peak | 25Δ RR at peak | spot drawdown |
|---|---:|---:|---:|
| Covid crash (Mar 2020) | 57% → 187% | −40 vol pts | −48% |
| China mining ban (May 2021) | 75% → 143% | −27 | −44% |
| Luna / 3AC (May–Jun 2022) | 58% → 107% | −23 (min −36) | −52% |
| FTX collapse (Nov 2022) | 50% → 83% | −22 (min −26) | −26% |
| Oct 2025 liquidation cascade | 37% → 47% | −7 | −18% |

In every crash the skew flips to puts within days, whatever its sign beforehand. The hedged seller's P&L by strike
(Figure 6) shows which wing paid. In March 2020 the put wing lost 0.6 of vega-vol. In November 2022 sellers made money
at every strike, because implied vol had already jumped. The October 2025 cascade is the mildest: a −18% drawdown moved
ATM vol by only 10 points, consistent with the lower post-ETF level of volatility.

## 7. Robustness

- **Errors in the skew.** A 3-day mean skew, which halves measurement noise, changes R by less than 0.06 (section 6.1).
- **Arbitrage.** 1–3% of slices fail Durrleman's butterfly condition somewhere in their quoted range, and 2–7% of
  adjacent pairs fail the calendar condition. The 30-day statistics interpolate between the two bracketing expiries, so
  a violation elsewhere on the surface does not reach them.
- **Forward.** Most slices use a parity forward (82–96% by coin and window). The 2019 Ether days on spot are kept but
  are a negligible share.
- **Sub-periods.** R, the sticky rules and the smile premium are reported for each window, by year and by skew regime
  (`results/ssr_pooled.csv`, `results/sticky_rules_tests.csv`, `results/smile_premium.csv`).
- **Ablation.** The skew-stickiness rule with R fixed at 2 (the local-vol value) is also scored
  (`mse_ssr2` in `results/sticky_rules_daily.csv.gz`). The out-of-sample R̂ beats it in both windows.

## 8. Referee self-review: what it changed

1. *"Your 'ETF break' is a before/after with a 20-month hole and a bear market in between."* Agreed. H4 is now reported
   as a regime comparison and called unsupported, and the windows are named by dates throughout.
2. *"An R of 1.7 from the same data used to design the test is optimistic."* The informal holdout was added (section 6.1).
   It cut the headline R to about 1.2, and the abstract leads with that drift instead of the in-sample number.
3. *"Sticky moneyness wins after 2024; why is your rule still the headline?"* The full-sample result is kept because it
   was the pre-registered test. The window split is shown next to it, with the curvature explanation.
4. *"Trade IVs are not mid quotes."* The DVOL check quantifies the resulting bias (+1.4 / +2.1 vol pts), and the tests
   use changes, slopes and ratios that the bias does not touch.
5. *"Fitting in the browser could silently differ."* The same files run in both places, and `tests/test_extract.py`
   checks the extract against the local pipeline on 2022 data (slice parameters to 5 significant figures, surface
   statistics to 0.05 vol points, sticky ingredients to 0.1%).
6. *"Figure 4 joined the two windows with a straight line across the gap."* Fixed: the gap is shaded and our series is blank there.

## 9. Limitations

- **The gap.** April 2023 to November 2024 is missing. That includes the ETF launch and the August 2024 unwind. Every
  result is for two windows, not a continuous sample.
- **Trades, not quotes.** Thinly traded strikes enter only on days they trade, and trade IVs carry the bid–ask side of the
  aggressor. Robust weighting and the DVOL check limit, but do not remove, this noise.
- **One tenor after the gap.** Only the 30-day surface could be brought back for 2024–26, so term-structure results
  (7 and 90 days) are 2019–23 only.
- **Daily snapshots.** The surface is a 08:00–16:00 UTC snapshot and spot is sampled at 12:00 UTC. Intraday dynamics, and
  hedging more often than daily, are out of scope.
- **Hedged P&L approximations.** The hedge is the perpetual, and the 30-day future's basis is held constant over the
  option's life. Funding rates and transaction costs are not charged. With them, the small call-wing premium would
  shrink.
- **Holdout is informal.** The holdout days were not fully unseen. The data collection had stopped at 2022-06 when
  the design was frozen, but the same person built both runs.
- **Multiple comparisons in H2.** Per-strike intervals are unadjusted across 17 strikes and many sub-samples.

## 10. Reproduce

```bash
pip install -r requirements.txt
./run_all.sh        # ~10 minutes on 4 cores; rewrites results/ and figures/, then runs the 12 tests
```

`data/` holds everything needed. Rebuilding `data/` from Deribit needs a browser on `history.deribit.com`:
`src/fetch_deribit.js` (collector) and `src/browser_extract.py` (in-browser fit for 2024–26). Deribit's history
endpoint no longer serves trades before 21 November 2024.

| file | contents |
|---|---|
| `src/surface.py` | forward from parity, SVI fit, arbitrage checks, constant-maturity smile statistics |
| `src/browser_extract.py`, `src/postgap.py` | in-browser reduction of 2024–26 and its merge |
| `src/stickycore.py`, `src/sticky.py` | H3 sticky rules |
| `src/dynamics.py` | H1 skew-stickiness ratio and beta forecasts |
| `src/premium.py` | H2 hedged P&L and break-even smile |
| `src/regimes.py`, `src/holdout.py` | H4, stress windows, informal holdout |
| `results/*.csv` | every number in this README |

## 11. Connections to other projects

- **[04 · The Smile History Would Have Charged](../04-black-scholes-breakeven-smile/)** built the physical break-even smile
  without option data. H2 here puts the observed crypto smile next to it.
- **[16 · The Floor Under Delta Hedging](../16-delta-hedging-floor/)** measured the hedging cost of a wrong spot–vol
  slope. R is that slope in units of the skew.
- **[26 · Heston From Six Public Numbers](../26-heston-public-indices/)**: in Heston the short-dated skew comes from
  ρ·σ_v. A stable R ≈ 1.5 is a model-free statement about the same correlation.
- **[13 · How Long Does a Volatility Shock Last?](../13-garch-shock-half-life/)** and
  **[02 · volatility dashboard](../02-volatility-dashboard-audit/)**: the realised-volatility side of the same markets.

## Appendix A. Derivations

*The closed forms below are checked numerically in [`derivation_checks/test_derivations.py`](../derivation_checks/test_derivations.py) (tests `test_p14_*`).*

**Setting.** $\sigma(k)$ is the implied volatility at log-moneyness $k=\ln(K/F)$ for a fixed maturity $T$, $\psi=\sigma'(0)$ the at-the-money skew, and $x$ the log move of the forward. Deribit prices are quoted in coin.

**A.1 Parity in coin units.** In dollars, $C_{usd}-P_{usd}=e^{-rT}(F-K)$. Dividing by spot gives the coin prices, $C-P=e^{-rT}(F-K)/S$. For strikes near the money $F-K$ is small, so replacing $e^{-rT}$ by 1 changes the implied forward by at most $(1-e^{-rT})|F-K|$, a second-order amount. This gives $F=K+S(C-P)$.

**A.2 The three rules as values of R.** Let volatility react to the move as $\Delta\sigma_{ATM}=R\,\psi\,x$.

* *Sticky moneyness:* the function $\sigma(k)$ does not change, so $R=0$.
* *Sticky strike:* the volatility of each fixed strike does not change. After the move the new at-the-money strike sits at old moneyness $x$, so $\Delta\sigma_{ATM}=\sigma(x)-\sigma(0)\approx\psi x$ and $R=1$.
* *Local volatility at short maturity:* implied volatility is approximately the average of local volatility between spot and strike, $\sigma(K)\approx\tfrac12[\ell(S)+\ell(K)]$. Then $\psi=\tfrac12\ell'$, while the at-the-money volatility moves with $\ell$ itself: $\Delta\sigma_{ATM}\approx\ell'x=2\psi x$, so $R=2$.

An estimate of $R$ between 1 and 2 means that volatility reacts more than a fixed smile implies and less than a deterministic function of price would.

**A.3 Skew from SVI.** With $w(k)=\sigma^2(k)T=a+b\left(\rho(k-m)+\sqrt{(k-m)^2+s^2}\right)$,

$$\psi=\frac{w'(0)}{2\,\sigma(0)\,T},\qquad w'(0)=b\left(\rho-\frac{m}{\sqrt{m^2+s^2}}\right).$$

**A.4 No butterfly arbitrage.** The risk-neutral density is proportional to

$$g(k)=\left(1-\frac{k\,w'}{2w}\right)^2-\frac{w'^2}{4}\left(\frac1w+\frac14\right)+\frac{w''}{2},$$

obtained by differentiating the Black–Scholes price twice in strike. The slice is free of butterfly arbitrage where $g\ge0$.

**A.5 The best R in hindsight.** The skew-stickiness rule's error is $e-(R-1)\psi x$, where $e$ is the sticky-strike error. Its mean square is $A-2(R-1)B+(R-1)^2C$ with $B=E[e\,\psi x]$ and $C=E[(\psi x)^2]$, so the minimiser is $R^*=1+B/C$: one plus the slope of sticky-strike errors on $\psi x$.

**Where it breaks.** A.2 is first order in $x$; on large moves the curvature of the smile matters, which is why sticky moneyness wins in 2024–26. A measured skew has noise, and noise in a regressor pulls $R$ towards zero.

## References

- Alexander, C. and Imeraj, A. (2021). The Bitcoin VIX and its variance risk premium. *Journal of Alternative Investments* 23(4).
- Alexander, C., Imeraj, A. et al. (2023). Delta hedging bitcoin options with a smile. *Quantitative Finance* 23(5).
- Bergomi, L. (2009). Smile dynamics IV. *Risk*, December.
- Bergomi, L. (2016). *Stochastic Volatility Modeling*. Chapman & Hall/CRC.
- Daglish, T., Hull, J. and Suo, W. (2007). Volatility surfaces: theory, rules of thumb, and empirical evidence. *Quantitative Finance* 7(5).
- Derman, E. (1999). Regimes of volatility. *Risk*, April.
- Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *JBES* 13(3).
- Durrleman, V. (2005). From implied to spot volatilities. PhD thesis, Princeton.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization. Global Derivatives.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scand. J. Statistics* 6(2).
- Hou, A., Wang, W., Chen, C. and Härdle, W. (2020). Pricing cryptocurrency options. *J. Financial Econometrics* 18(2).
- Lee, R. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance* 14(3).
- Newey, W. and West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).
- Vähämaa, S. (2004). Delta hedging with the smile. *Financial Markets and Portfolio Management* 18(3).
