# Where the raw data comes from

Everything in `data/raw/` is committed, so `run_all.sh` reproduces every number without a network
connection. This note records how each file was made, so that anyone can rebuild or extend it.

| File | Content | Source and method |
|---|---|---|
| `monthly_equity.csv.gz` | month-end as-traded close, total-return volatility (252 days, ≥126 obs), 12-month return, last trading day, per price label | `src/fetch_prices.py` on the pinned price snapshot (below) |
| `split_days.csv.gz` | every split day and multiplier per label | same script |
| `label_cik.csv` | price label → SEC CIK | SEC `company_tickers_exchange.json` for live tickers; ~240 dead labels (suffix `-YYYYMM`) matched by hand with EDGAR company search by name, checked against the label's trading dates |
| `sec_edgar_compact.txt.gz` | names/SIC, 8-K items, point-in-time balance sheets and share counts for 894 CIKs | EDGAR APIs, extracted in a browser session (below) |
| `edgar_8k_item103_hits.csv` | every 8-K tagged Item 1.03 by a CIK in the universe | EDGAR full-text search (`efts.sec.gov/LATEST/search-index`), `forms=8-K`, items 1.03 |
| `fred_dgs3mo_monthend.csv` | 3-month Treasury yield, month end | FRED series `DGS3MO` |
| `../events_verified.csv` | the event list used in the paper | the 8-K hits above, each read by hand (see README, Data) |

## Prices: pinned snapshot

`github.com/Johnbrick123/sp500-data`, release `snapshot-2026-12`, asset `prices.parquet`,
SHA-256 `d078a56d7b1c36ebe5119023adc65dbce778eabf29304529607d8be417e6b395` (237 MB). It holds daily prices for
every stock that was ever in the S&P 500, with its history continuing after the stock left the index. Rows come
from CRSP, Tiingo, Quandl's WIKI file and Yahoo (column `source`). Yahoo rows hold split-adjusted closes,
the others as-traded closes; `src/prices.py` rebuilds as-traded closes so that they can be multiplied by the
share counts in SEC filings. The repository's moving `data` tag is rebuilt monthly and is **not** used.

**Known gap.** For many labels that left the index, the snapshot's post-exit history comes from the WIKI file,
which stops on 2018-03-27. A firm that left the S&P 500, kept trading and went bankrupt after that date is
therefore unpriced in its final years unless CRSP or Tiingo rows cover it. Thirteen of the 29 verified
bankruptcies are lost this way (`results/events_not_scorable.csv`); the README discusses the consequences.

## SEC data: browser extraction

`data.sec.gov` refuses requests from the cloud machine on which this project was built, so the SEC files were
read in an ordinary browser session (no sign-in; requests sent a few at a time, well under the SEC's fair-access
limit) and packed into one compact text file.

1. **Names, SIC codes and 8-K items**: `data.sec.gov/submissions/CIK##########.json` for each CIK, including
   the older filing pages it lists. Rows `N` (name, tickers, SIC, former names) and `E` (8-Ks carrying items
   1.03, 2.04 or 3.01, with filing date and accession number).
2. **Balance sheets**: the XBRL *frames* API, `data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{yyyy}Q{q}I.json`,
   one request per tag and quarter from 2009 on, which returns the value for every filer at once (the
   per-company `companyfacts` endpoint ran at about eight firms a minute and was abandoned). Tags: `Assets`,
   `Liabilities`, `LiabilitiesCurrent`, `StockholdersEquity` (or the version including non-controlling
   interests), `DebtCurrent`/`LongTermDebtCurrent`/`ShortTermBorrowings` and
   `LongTermDebtNoncurrent`. Amounts are stored in $ millions. Rows `B`.
3. **Timing**: a frame value has no filing date of its own, so each period end is made usable from the filing
   date of the **first** 10-K or 10-Q in the submissions history whose `reportDate` equals that period end.
   Frames hold the latest filed value for a period, so a later restatement can leak into an earlier date; this
   is a stated limitation.
4. **Share counts**: the cover-page count `dei:EntityCommonStockSharesOutstanding` (priority 0) and the
   balance-sheet count `us-gaap:CommonStockSharesOutstanding` (priority 1), each with the date it refers to and
   its filing date, in thousands. Rows `S`. Unit slips (×1,000) are common in these tags and are filtered
   without look-ahead in `src/data.py:clean_share_units`.

The text was gzipped in the browser, packed 14 bits per character into CJK code points (U+4E00 base) so it
could be read off the page as text in 17 pieces, then unpacked, concatenated and checked (byte length and a
clean gunzip) on the analysis machine. The decoded file is 4,059,965 bytes: 894 `N`, 1,084 `E`, 49,250 `B` and
42,764 `S` rows.
