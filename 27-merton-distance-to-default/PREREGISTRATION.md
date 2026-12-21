# Pre-registration — Project 27

Written on 2026-11-23, after the bankruptcy event list was downloaded but **before any balance-sheet or
price data was downloaded or merged with it**. Nothing below has been changed after seeing results; any
later deviation is listed at the end with its reason.

## Question

The Merton distance to default (DD) combines two kinds of information: the stock market's (equity value
*E*, equity volatility *σ_E*, past return) and the balance sheet's (the face value of debt *F*). How much of
DD's ability to rank firms by bankruptcy risk comes from each, and does the structural formula combine them
better than a plain statistical model of the same inputs?

## Data (fixed in advance)

* **Events:** first SEC Form 8-K Item 1.03 ("Bankruptcy or Receivership") filing by a registrant, from EDGAR
  full-text search, 2008–2026. Event date = filing date.
* **Balance sheet:** SEC XBRL company facts, used only from their **filing date** (point in time).
* **Prices:** daily closes for the same firms, including firms that later went bankrupt or were delisted.
* **Forecast dates:** month ends. **Target:** an Item 1.03 filing within the next 12 months (3, 6 and 24 months
  as secondary horizons). A firm leaves the sample after its event.

## Models compared (all out of sample)

1. **Naive DD** (Bharath & Shumway 2008).
2. **Solved DD**: the two Merton equations solved at each date (the iterative KMV variant needs a year of
   daily firm values per forecast and is left out; Bharath & Shumway find it ranks like the solved one).
3. **Market-only**: logit on *σ_E*, past 12-month return and log market cap.
4. **Balance-sheet-only**: logit on book leverage *F/A* and log total assets.
5. **Same-inputs logit**: logit on ln *E*, ln *F*, *σ_E*, past return (the DD ingredients, no formula).
6. **Market-only + DD**.
7. **Placebo DD**: DD recomputed after shuffling *F* across firms within each month (keeps every market
   input, destroys the balance-sheet link).

Logits are refitted each January on all earlier years only (expanding window) and scored on the next 12
months. Raw DD is scored by its rank, so it needs no fitting.

## Metrics and inference

AUC (main), Brier score and log score. 95% intervals and p-values from a firm-clustered bootstrap
(1,000 draws). The confirmatory family below is Holm-adjusted.

## Hypotheses (confirmatory family)

* **H1.** Naive and solved DD rank equally well: |ΔAUC| < 0.01 (equivalence, Bharath–Shumway out of sample).
* **H2.** DD beats each leg alone: AUC(DD) > AUC(market-only *σ_E* alone) and > AUC(balance-sheet-only).
* **H3.** The balance sheet adds information: AUC(market-only + DD) − AUC(market-only) > 0.
* **H4.** The formula adds nothing over its own inputs: AUC(same-inputs logit) ≥ AUC(DD) − 0.01.
* **H5.** The placebo DD loses at least a third of the real DD's skill above 0.5 (AUC − 0.5).

## Secondary (exploratory, reported with no multiple-testing claim)

* Calibration of the textbook PD = N(−DD) against realised frequencies by DD bucket.
* Horizon profile: the balance sheet's added value at 3, 6, 12 and 24 months.
* Stress windows: forecasts made in 2019-07…2020-12 (COVID) and 2022-01…2023-12 (rate shock and bank failures).
  2008 cannot be scored because XBRL balance sheets start in 2009–2011; this is stated as a limitation.
* Financials (SIC 6000–6999) are excluded from the main test (their debt is their raw material) and shown apart.
