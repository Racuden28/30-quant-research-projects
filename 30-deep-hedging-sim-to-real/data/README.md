# Data

Both files are copied unchanged from project 16 (`../../16-delta-hedging-floor/data/`), on purpose: this paper hedges the same options.

* `gspc_daily.csv`: S&P 500 price index (^GSPC) daily close, 1927-12-30 to 2026-11-17, from Yahoo Finance (same series as project 03). Before 1952 the exchange also traded on Saturdays; every row is treated as one trading day. Data before 1950 is used for training only.
* `etf_daily_log_returns.csv`: daily total-return log returns (adjusted close) for SPY, EEM, TLT, GLD, USO, URA and HYG, 2006-04 to 2026-11-20, from Yahoo Finance, rounded to 4 decimals (same file as projects 01 and 16).

No option prices are used. Options are priced with Black-Scholes at an EWMA volatility quote, so the study measures hedging error, not option-market mispricing. Market data belongs to its providers and is used here for research only.
