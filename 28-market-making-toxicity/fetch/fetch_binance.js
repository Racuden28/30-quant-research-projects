// Run in the console of a tab on https://data.binance.vision/ . Results accumulate in window.MM.
window.unzip1 = async (buf) => {
  const dv = new DataView(buf); let e = buf.byteLength - 22;
  while (e > 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
  const cd = dv.getUint32(e + 16, true), csize = dv.getUint32(cd + 20, true), lho = dv.getUint32(cd + 42, true);
  const start = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
  const ds = new Blob([buf.slice(start, start + csize)]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return await new Response(ds).text();
};
window.gzb64 = async (str) => {
  const cs = new Blob([str]).stream().pipeThrough(new CompressionStream('gzip'));
  const b = new Uint8Array(await new Response(cs).arrayBuffer()); let s = '';
  for (let k = 0; k < b.length; k += 0x8000) s += String.fromCharCode.apply(null, b.subarray(k, k + 0x8000));
  return btoa(s);
};
// One row per second with >=1 trade; prices in integer ticks relative to the previous row's last print.
window.enc1 = (txt, day0ms, s0, s1) => {
  let d = 0, cnt = 0, i = 0;
  while (cnt < 20000 && i < txt.length) {
    const j = txt.indexOf('\n', i); const line = txt.substring(i, j < 0 ? txt.length : j); i = (j < 0 ? txt.length : j + 1);
    const f = line.split(','); if (f.length < 7 || line.charCodeAt(0) > 57) continue;
    let p = f[1]; if (p.indexOf('.') >= 0) { p = p.replace(/0+$/, ''); const k = p.length - p.indexOf('.') - 1; if (k > d) d = k; } cnt++;
  }
  const tick = Math.pow(10, -d), inv = Math.pow(10, d), S = s1 - s0;
  const mn = new Float64Array(S).fill(Infinity), mx = new Float64Array(S).fill(-Infinity), ls = new Float64Array(S).fill(NaN),
    lb = new Float64Array(S).fill(NaN), vb = new Float64Array(S), vs = new Float64Array(S), nb = new Uint32Array(S), ns = new Uint32Array(S);
  i = 0; const L = txt.length; let rows = 0;
  while (i < L) {
    let j = txt.indexOf('\n', i); if (j < 0) j = L; const line = txt.substring(i, j); i = j + 1;
    if (!line || line.charCodeAt(0) > 57) continue;
    const f = line.split(','); let ts = +f[5]; if (ts > 1e14) ts = ts / 1000;   // 2025+ files use microseconds
    const s = Math.floor((ts - day0ms) / 1000) - s0; if (s < 0 || s >= S) continue;
    const p = Math.round(+f[1] * inv), q = +f[2], c = f[6][0]; const bm = (c === 'T' || c === 't'); rows++;
    if (bm) { if (p < mn[s]) mn[s] = p; ls[s] = p; vs[s] += q; ns[s]++; } else { if (p > mx[s]) mx[s] = p; lb[s] = p; vb[s] += q; nb[s]++; }
  }
  const out = []; let ref = null, prev = -1, first = null;
  for (let s = 0; s < S; s++) {
    if (nb[s] + ns[s] === 0) continue; if (ref === null) { ref = isNaN(lb[s]) ? ls[s] : lb[s]; first = ref; }
    out.push([s - prev, isFinite(mn[s]) ? mn[s] - ref : '', isFinite(mx[s]) ? mx[s] - ref : '', isNaN(ls[s]) ? '' : ls[s] - ref,
      isNaN(lb[s]) ? '' : lb[s] - ref, vb[s] ? +vb[s].toPrecision(3) : 0, vs[s] ? +vs[s].toPrecision(3) : 0, nb[s], ns[s]].join(','));
    prev = s; ref = isNaN(lb[s]) ? ls[s] : lb[s];
  }
  return `#tick=${tick};d=${d};ref0=${first};s0=${s0};rows=${rows}\n` + out.join('\n');
};
const pairs = ['BTCUSDT', 'ETHUSDT', 'DOGEUSDT', 'ETHBTC', 'LTCBTC'];
const stress = ['2020-03-12', '2020-03-13', '2021-05-19', '2022-05-09', '2022-05-12', '2022-06-13', '2022-11-08', '2022-11-09',
  '2023-03-11', '2024-08-05', '2025-04-07', '2025-10-10'];
const reg = []; for (let t = Date.UTC(2019, 0, 2); t <= Date.UTC(2026, 10, 18); t += 14 * 86400000) reg.push(new Date(t).toISOString().slice(0, 10));
const jobs = []; for (const d of reg) for (const p of pairs) jobs.push([p, d, 0]); for (const d of stress) for (const p of pairs) jobs.push([p, d, 1]);
window.MM = window.MM || {}; window.MMerr = {}; window.MMp = { done: 0, total: jobs.length };
const work = async () => {
  while (jobs.length) {
    const [p, d, full] = jobs.shift(); const key = `${p}_${d}_${full ? 'F' : 'W'}`;
    if (MM[key]) { MMp.done++; continue; }
    try {
      const r = await fetch(`/data/spot/daily/aggTrades/${p}/${p}-aggTrades-${d}.zip`); if (!r.ok) { MMerr[key] = r.status; MMp.done++; continue; }
      const txt = await unzip1(await r.arrayBuffer()); const [Y, M, D] = d.split('-').map(Number);
      MM[key] = await gzb64(enc1(txt, Date.UTC(Y, M - 1, D), full ? 0 : 43200, full ? 86400 : 64800));
    } catch (err) { MMerr[key] = String(err).slice(0, 80); }
    MMp.done++;
  }
};
window.MMjob = Promise.all([work(), work(), work()]);
