// How data/raw/yahoo_fx_ohlc.txt.gz was downloaded (2026-11-23).
// Yahoo Finance is blocked from the cloud machine this project was built on, so the download ran
// in a desktop browser. Open https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X?range=5d
// (same origin, so no CORS problem), paste this into the developer console, and save the text
// that appears in the page as data/raw/yahoo_fx_ohlc.txt, then gzip it.
// Format: one block per symbol, BEGIN_<sym> / END_<sym>, lines "unix_time,open,high,low,close".
const syms = ["EURUSD=X", "JPY=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "CAD=X", "CHF=X", "SEK=X",
  "NOK=X", "DKK=X", "MXN=X", "BRL=X", "ZAR=X", "TRY=X", "INR=X", "KRW=X", "SGD=X", "PLN=X", "HUF=X",
  "CZK=X", "CLP=X", "COP=X", "IDR=X", "THB=X", "PHP=X", "TWD=X", "ILS=X", "CNY=X", "MYR=X",
  "EURJPY=X", "EURGBP=X", "EURCHF=X"];
const out = [];
for (const s of syms) {
  const r = await fetch(`/v8/finance/chart/${encodeURIComponent(s)}?period1=0&period2=1800000000&interval=1d`);
  const res = (await r.json()).chart.result[0];
  const q = res.indicators.quote[0];
  const lines = [`BEGIN_${s}`];
  res.timestamp.forEach((t, i) => lines.push(`${t},${q.open[i]},${q.high[i]},${q.low[i]},${q.close[i]}`));
  lines.push(`END_${s}`);
  out.push(lines.join("\n"));
}
document.body.innerHTML = "";
const pre = document.createElement("pre");
pre.textContent = out.join("\n");
document.body.appendChild(pre);
