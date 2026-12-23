# How the data were obtained

Binance publishes its full spot trade tape (aggregated trades, every print with its aggressor side)
as daily zip files at https://data.binance.vision/. That host could not be reached from the cloud
machine used to write this study, and the bridge to a desktop browser that could reach it moves only
about 50,000 characters per call. So the pipeline was run where the data were: `browser_run.js`
starts one Web Worker per pair in a Chrome tab on data.binance.vision; each worker loads Pyodide
(CPython compiled to WebAssembly), downloads the daily zips, compresses each day to one row per
second and runs the same `src/` modules that run locally. Only the compact result tables in
`results/export/` were copied out. No account or API key is involved.

`fetch_binance.js` holds the stand-alone download and compression helpers (`unzip1`, `enc1`; `enc1s` in `browser_run.js` is the streaming equivalent, tested to give identical output); with
the per-second files in `data/tape/`, `run_all.sh` reproduces everything locally (numba is used
when available; the pure-Python simulator gives identical fills, see tests).

## Moving results out of the browser

`get_page_text`-style bridges return at most about 50,000 characters per call, truncated at line
boundaries. The export (`results/export/<PAIR>/*.csv`, a few hundred kB per pair) is therefore
gzip-compressed, base64-encoded and shown in the tab in chunks of 49,024 characters, broken into
64-character lines and wrapped as `CHUNK i/N [ ... ]` (`showC(i)` in the page). `src/collect.py`
reassembles the chunks, checks that none is missing, decodes them into `results/export/` and
rebuilds the combined tables. `stage2.js` documents an alternative that runs `analysis.py` in the
browser and moves only the final tables.

## Null-world fix (Amendment 3)

The first run of LTC/BTC, ETH/BTC and DOGE/USDT used a `null_world` that lost days whose first
second had no trade. Those three pairs' gradient sums were recomputed in the browser with the fixed
`src/mm.py` (gradient stage only, same seeds); the real-tape rows came out identical. ETH/USDT and
BTC/USDT ran with the fixed code from the start.
