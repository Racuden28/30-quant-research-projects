# Pre-registration (written 2026-11-23, before any result was computed)

Only one development day (ETH/USDT, 2019-01-02, burn-in period) had been decoded when this file
was written; it was used to check the decoder, nothing else. All hypotheses, horizons, grids, fee
levels and decision rules below are fixed now and are reported whatever they show.

## Data and design
* Binance spot trade tape (aggTrades), five pairs on a liquidity ladder: BTC/USDT, ETH/USDT,
  DOGE/USDT, ETH/BTC, LTC/BTC.
* Regular sample: every 14th calendar day from 2019-01-02 to 2026-11-18 (the weekday rotates),
  12:00-18:00 UTC. Stress sample: 12 named crisis days, full 24 h UTC.
* 2019 is burn-in (calibration only). Evaluation: 2020-01-01 onward. Every parameter used on day d
  is estimated only from sample days strictly before d.
* Quotes are refreshed once per second using information up to the end of the previous second.
  A resting bid at b is filled in second t only if a seller-initiated print in t is strictly
  below b (trade-through; no queue optimism). Mirror rule for asks. One lot per fill, inventory
  limit 10 lots. Positions are marked to the trade-based mid proxy.
* Main markout horizon: 60 s after the fill second. Others (0, 1, 5, 10, 30, 300 s) are secondary.
* Maker fees evaluated: 0, 1, 2, 7.5, 10 bps per fill.
* Inference: days are the unit of resampling (IID bootstrap over sample days, which are 14 days
  apart; 10,000 draws); 95% percentile CIs; Holm correction across the five pairs within each
  hypothesis.

## Hypotheses
* **H1 (toxicity gradient).** The adverse move after a passive fill grows with the quote depth:
  the slope of the 60 s adverse selection on depth δ is positive on every pair.
* **H2 (mechanical vs informational).** In a sign-randomised null world (each second's move and
  range flipped with probability 1/2, so the future is unpredictable from the past), the post-fill
  drift is zero by construction. On real data the post-fill drift at 60 s is different from zero
  (two-sided; the sign is reported, not predicted).
* **H3 (the textbook quote).** A Guéant-Lehalle-Fernandez-Tapia (GLFT, the infinite-horizon
  Avellaneda-Stoikov) market maker calibrated out-of-sample to the observed fill intensity
  A·exp(-kδ) has a negative mean gross P&L per fill at the 60 s horizon on BTC/USDT and ETH/USDT.
* **H4 (toxicity-aware quoting).** Replacing the GLFT depth with the depth that maximises
  exp(-kδ)·(δ − predicted adverse selection(δ, state) − fee), with withdrawal when no depth has
  positive predicted edge, raises mean daily P&L relative to GLFT at fee 0 (paired, one-sided,
  Holm across pairs).
* **H5 (fees).** At the default retail maker fee (10 bps) no strategy has a positive mean daily
  P&L on any pair.
* **H6 (stress).** At a fixed depth measured in units of trailing volatility, adverse selection
  per fill is higher on stress days than on regular days.

## Ablations fixed in advance
Inventory skew on/off; quote latency 0, 1, 5 s; fill rule strict vs touch (≤); fee-aware vs
fee-blind quoting; the null world.

## Amendment 1 (2026-12-23, before any day beyond the development day was downloaded)
The regular sample is thinned from every 14th to every **27th** calendar day (2019-01-02,
2019-01-29, ..., about 107 days per pair). Reason: the browser that downloads the tape can no
longer hand large files to the analysis machine, so the whole pipeline now runs inside the browser
tab (Pyodide, the same Python modules) and the download volume (several GB of daily zip files) had
to be roughly halved. A 27-day step makes the weekday rotate (27 = 6 mod 7), as the 14-day step
did not. Nothing else changes, except that the toxicity model is fitted on a random 150 fills per
(day, depth, side) cell, weighted back to all fills.

## Amendment 2 (2026-12-23, after a 9-day pipeline test on ETH/BTC 2019-2020, before the full run)
The test showed the burn-in choice of the GLFT risk aversion γ landing on the edge of the grid
(0.3). The grid is extended to {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}. The choice rule
(best mean burn-in P&L at fee 0) is unchanged. The test also printed one test-period day (2020-01-15) to check the output format; the change concerns only the burn-in grid.

## Amendment 3 (2026-12-23, after the first three pairs were analysed): a bug fix and one post-hoc analysis
*Bug fix, not a design change.* The null world anchored its price path on the first second of the
window; when that second had no trade (missing mid) the whole null path became missing and the
day produced no null fills. About half of the regular days of the first three pairs were affected.
The anchor is now the first second with a price (regression test
`test_null_world_survives_leading_missing_prices`), and the null world was recomputed for all pairs.
The real-tape numbers are unaffected (the null uses its own random stream).

*Post-hoc analysis, labelled as such everywhere it is reported.* Real quotes are rounded outward to
the tick while null quotes sit at the exact depth, so comparing the two worlds at the same nominal
depth is not like for like. We therefore add the "excess adverse selection" (real minus null at the
same *effective* half-spread) and its slope on the half-spread (H1'). It was not pre-registered; it
is reported as an explanation of H1/H2, not as a confirmatory test.
