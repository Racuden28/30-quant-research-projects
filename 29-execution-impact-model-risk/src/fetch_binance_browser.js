// Browser downloader for the Binance public-data archive (https://data.binance.vision).
// Binance blocks cloud machines, so the committed data were produced by running this file in a
// normal browser tab open on https://data.binance.vision/ (same origin, so no CORS issue).
//
// What it fetches, per symbol:
//   * 1-minute klines for a deterministic sample of UTC days: every day whose index since
//     1970-01-01 is divisible by 6 (so the weekday rotates), plus every day of six stress windows
//     (flagged separately so the main analysis can exclude them);
//   * daily klines for every day (for trailing ADV and volatility).
// Output: one gzip+base64 blob per symbol in window.B.out[sym]: packed binary minute records
// (layout = data.RAW_DTYPE: int32 day, uint8 flag, float32 close/quote_volume/taker_buy_quote x1440,
// uint16 high/low in 1e-5 of close and trade count x1440) followed by "\n#DAILY\n" and a daily CSV.
//
// Usage in the console:  await B.build("BTCUSDT");
// Published run: the blobs were kept in IndexedDB and src/fits.py ran on them inside the tab under
// Pyodide (one Web Worker per coin); fits.to_text() output was moved out in 45k-character pages and
// is committed in data/browser_fits/. B.page() writes a slice of a blob for the raw route (fetch_data.py).
window.B = window.B || { out: {}, daily: {}, log: [] };
B.START = { BTCUSDT: "2018-01-01", ETHUSDT: "2018-01-01", LTCUSDT: "2018-01-01", XRPUSDT: "2018-05-05",
            LINKUSDT: "2019-01-17", DOGEUSDT: "2019-07-06" };
B.END = "2026-10-31";
B.STRESS = [["2020-03-09", "2020-03-20"], ["2021-05-17", "2021-05-24"], ["2022-05-07", "2022-05-16"],
            ["2022-11-06", "2022-11-14"], ["2024-08-02", "2024-08-07"], ["2025-10-09", "2025-10-13"]];
B.dayIdx = s => Math.round(Date.parse(s + "T00:00:00Z") / 864e5);
B.dayStr = d => new Date(d * 864e5).toISOString().slice(0, 10);

B.unzip = async function (buf) {           // single-entry zip -> text
  const u8 = new Uint8Array(buf), dv = new DataView(buf);
  let e = u8.length - 22;
  while (e >= 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
  const cd = dv.getUint32(e + 16, true);
  const method = dv.getUint16(cd + 10, true), csize = dv.getUint32(cd + 20, true), lho = dv.getUint32(cd + 42, true);
  const n = dv.getUint16(lho + 26, true), m = dv.getUint16(lho + 28, true);
  const data = u8.subarray(lho + 30 + n + m, lho + 30 + n + m + csize);
  if (method === 0) return new TextDecoder().decode(data);
  const s = new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return await new Response(s).text();
};

B.get = async function (path) {
  for (let k = 0; k < 4; k++) {
    try {
      const r = await fetch(path);
      if (r.status === 404) return null;
      if (r.ok) return await B.unzip(await r.arrayBuffer());
    } catch (err) { }
    await new Promise(z => setTimeout(z, 500 * (k + 1)));
  }
  B.log.push("FAILED " + path);
  return null;
};

// Record per day: int32 day, uint8 flag (1 = regular sample, 2 = stress-only, 3 = both),
// then 1440 x float32 close, 1440 x float32 quote volume, 1440 x float32 taker-buy quote volume,
// 1440 x uint16 (high/close-1) in 0.1 bp, 1440 x uint16 (1-low/close) in 0.1 bp, 1440 x uint16 trades (capped).
B.REC = 5 + 1440 * (4 * 3 + 2 * 3);
B.packDay = function (text, day, flag, view, off) {
  view.setInt32(off, day, true); view.setUint8(off + 4, flag);
  const base = off + 5, c = base, qv = c + 5760, tb = qv + 5760, hi = tb + 5760, lo = hi + 2880, nt = lo + 2880;
  for (let i = 0; i < 1440; i++) { view.setFloat32(c + 4 * i, NaN, true); view.setFloat32(qv + 4 * i, NaN, true); view.setFloat32(tb + 4 * i, NaN, true); }
  const t0 = day * 864e5;
  for (const line of text.split("\n")) {
    const f = line.split(",");
    if (f.length < 11 || isNaN(+f[0])) continue;   // skips header rows
    let ts = +f[0]; if (ts > 1e14) ts = ts / 1000;   // microsecond timestamps since 2025
    const i = Math.round((ts - t0) / 6e4);
    if (i < 0 || i >= 1440) continue;
    const close = +f[4];
    view.setFloat32(c + 4 * i, close, true);
    view.setFloat32(qv + 4 * i, +f[7], true);
    view.setFloat32(tb + 4 * i, +f[10], true);
    view.setUint16(hi + 2 * i, Math.min(65535, Math.round((+f[2] / close - 1) * 1e5)), true);
    view.setUint16(lo + 2 * i, Math.min(65535, Math.round((1 - +f[3] / close) * 1e5)), true);
    view.setUint16(nt + 2 * i, Math.min(65535, +f[8]), true);
  }
};

B.build = async function (sym, conc = 8) {
  const d0 = B.dayIdx(B.START[sym]), d1 = B.dayIdx(B.END);
  const flags = new Map();
  for (let d = d0; d <= d1; d++) if (d % 6 === 0) flags.set(d, 1);
  for (const [a, b] of B.STRESS) for (let d = B.dayIdx(a); d <= B.dayIdx(b); d++) if (d >= d0) flags.set(d, (flags.get(d) || 0) | 2);
  const days = [...flags.keys()].sort((x, y) => x - y);
  const texts = new Array(days.length);
  let next = 0;
  async function worker() {
    while (next < days.length) {
      const j = next++, ds = B.dayStr(days[j]);
      texts[j] = await B.get(`/data/spot/daily/klines/${sym}/1m/${sym}-1m-${ds}.zip`);
    }
  }
  await Promise.all(Array.from({ length: conc }, worker));
  const ok = days.map((d, j) => texts[j] ? j : -1).filter(j => j >= 0);
  const buf = new ArrayBuffer(ok.length * B.REC), view = new DataView(buf);
  ok.forEach((j, k) => B.packDay(texts[j], days[j], flags.get(days[j]), view, k * B.REC));
  // daily bars, monthly files
  const rows = ["date,open,high,low,close,volume,quote_volume,trades,taker_buy_quote"];
  const y0 = +B.START[sym].slice(0, 4), m0 = +B.START[sym].slice(5, 7);
  const months = [];
  for (let y = y0, m = m0; y < 2026 || (y === 2026 && m <= 10); m === 12 ? (y++, m = 1) : m++) months.push(`${y}-${String(m).padStart(2, "0")}`);
  const mt = await Promise.all(months.map(mm => B.get(`/data/spot/monthly/klines/${sym}/1d/${sym}-1d-${mm}.zip`)));
  for (const t of mt) if (t) for (const line of t.split("\n")) {
    const f = line.split(","); if (f.length < 11 || isNaN(+f[0])) continue;
    let ts = +f[0]; if (ts > 1e14) ts = ts / 1000;
    rows.push([new Date(ts).toISOString().slice(0, 10), f[1], f[2], f[3], f[4], f[5], f[7], f[8], f[10]].join(","));
  }
  const gz = await new Response(new Blob([buf, "\n#DAILY\n", rows.join("\n")]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer();
  const u8 = new Uint8Array(gz); let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  B.out[sym] = btoa(s);
  return { sym, requested: days.length, got: ok.length, minuteBytes: buf.byteLength, b64: B.out[sym].length, failed: B.log.length };
};

B.page = function (sym, i, size) {
  const s = B.out[sym].slice(i * size, (i + 1) * size);
  document.body.innerHTML = "";
  const pre = document.createElement("pre");
  pre.textContent = `BEGIN_${sym}_${i}\n${s}\nEND_${sym}_${i}`;
  document.body.appendChild(pre);
  return s.length;
};
