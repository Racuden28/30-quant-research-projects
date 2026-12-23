// In-browser run of the whole pipeline (version used for the published results).
// Binance's data host cannot be reached from the machine this study was written on, and the browser
// bridge moves only ~50k characters per call, so the computation runs where the data are: a Chrome
// tab on https://data.binance.vision/. Usage, in that tab's console:
//   1. paste this file;
//   2. window.P28_SRC = {"config.py": "...", "data.py": "...", "mm.py": "...", "gradient.py": "...",
//      "strategies.py": "...", "export.py": "..."}   (the src/ modules; the run used their
//      docstring-free ast.unparse form, checked by SHA-256 against src/);
//   3. window.P28_DAYS = [[date, 0], ...] (107 regular days, every 27th day from 2019-01-02) +
//      [[date, 1], ...] (the 12 stress days of src/config.py);
//   4. P28_run().
// Stage 1: NPF download workers fetch each daily aggTrades zip, decompress it as a stream,
// compress the day to one row per second (enc1s; same output as enc1 in fetch_binance.js, the
// format src/data.py reads) and cache it in IndexedDB "p28cache" (resumable).
// Stage 2: when a pair's days are cached, a worker loads Pyodide (CPython on WebAssembly) and runs
// gradient.py, strategies.py, export.py on them. Results: RUN.R[pair] and IndexedDB "p28".
window.enc1s = async (buf, day0ms, s0, s1) => {
  const dv = new DataView(buf); let e = buf.byteLength - 22;
  while (e > 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
  const cd = dv.getUint32(e + 16, true), csize = dv.getUint32(cd + 20, true), lho = dv.getUint32(cd + 42, true);
  const start = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
  const reader = new Blob([buf.slice(start, start + csize)]).stream().pipeThrough(new DecompressionStream('deflate-raw')).pipeThrough(new TextDecoderStream()).getReader();
  const S = s1 - s0;
  const mn = new Float64Array(S).fill(Infinity), mx = new Float64Array(S).fill(-Infinity), ls = new Float64Array(S).fill(NaN),
    lb = new Float64Array(S).fill(NaN), vb = new Float64Array(S), vs = new Float64Array(S), nb = new Uint32Array(S), ns = new Uint32Array(S);
  let d = 0, inv = 1, ready = false, pend = [], rows = 0, rest = '';
  const handle = (line) => {
    if (!line || line.charCodeAt(0) > 57) return;
    const f = line.split(','); if (f.length < 7) return;
    let ts = +f[5]; if (ts > 1e14) ts = ts / 1000;
    const s = Math.floor((ts - day0ms) / 1000) - s0; if (s < 0 || s >= S) return;
    const p = Math.round(+f[1] * inv), q = +f[2], c = f[6][0]; const bm = (c === 'T' || c === 't'); rows++;
    if (bm) { if (p < mn[s]) mn[s] = p; ls[s] = p; vs[s] += q; ns[s]++; } else { if (p > mx[s]) mx[s] = p; lb[s] = p; vb[s] += q; nb[s]++; }
  };
  const finishWarmup = () => {
    for (const line of pend) { const f = line.split(','); let p = f[1]; if (p.indexOf('.') >= 0) { p = p.replace(/0+$/, ''); const k = p.length - p.indexOf('.') - 1; if (k > d) d = k; } }
    inv = Math.pow(10, d); ready = true; for (const line of pend) handle(line); pend = [];
  };
  for (;;) {
    const {value, done} = await reader.read();
    const chunk = done ? rest : rest + value;
    const lines = chunk.split('\n'); rest = done ? '' : lines.pop();
    for (const line of lines) {
      if (ready) handle(line);
      else { const f = line.split(','); if (f.length >= 7 && line.charCodeAt(0) <= 57) pend.push(line); if (pend.length >= 20000) finishWarmup(); }
    }
    if (done) break;
  }
  if (!ready) finishWarmup();
  const tick = Math.pow(10, -d);
  const out = []; let ref = null, prev = -1, first = null;
  for (let s = 0; s < S; s++) {
    if (nb[s] + ns[s] === 0) continue; if (ref === null) { ref = isNaN(lb[s]) ? ls[s] : lb[s]; first = ref; }
    out.push([s - prev, isFinite(mn[s]) ? mn[s] - ref : '', isFinite(mx[s]) ? mx[s] - ref : '', isNaN(ls[s]) ? '' : ls[s] - ref,
      isNaN(lb[s]) ? '' : lb[s] - ref, vb[s] ? +vb[s].toPrecision(3) : 0, vs[s] ? +vs[s].toPrecision(3) : 0, nb[s], ns[s]].join(','));
    prev = s; ref = isNaN(lb[s]) ? ls[s] : lb[s];
  }
  return `#tick=${tick};d=${d};ref0=${first};s0=${s0};rows=${rows}\n` + out.join('\n');
};

const IDB = `const idb = () => new Promise((res, rej) => { const q = indexedDB.open('p28cache', 1); q.onupgradeneeded = () => q.result.createObjectStore('tape'); q.onsuccess = () => res(q.result); q.onerror = rej; });
const cget = async (k) => { const db = await idb(); return await new Promise((res) => { const r = db.transaction('tape').objectStore('tape').get(k); r.onsuccess = () => res(r.result); r.onerror = () => res(undefined); }); };
const cput = async (k, v) => { const db = await idb(); return await new Promise((res) => { const t = db.transaction('tape', 'readwrite'); t.objectStore('tape').put(v, k); t.oncomplete = () => res(true); t.onerror = () => res(false); }); };`;
window.PF_SRC = IDB + '\nconst enc1s = ' + enc1s.toString() + `;
const gz = async (str) => new Uint8Array(await new Response(new Blob([str]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
onmessage = async (ev) => { const [pair, date, full] = ev.data; const key = pair+'_'+date+'_'+(full?'F':'W'); let status = 'ok';
  try { if (await cget(key) === undefined) { const r = await fetch('https://data.binance.vision/data/spot/daily/aggTrades/'+pair+'/'+pair+'-aggTrades-'+date+'.zip');
    if (r.status === 404) { await cput(key, new Uint8Array(0)); status = '404'; } else if (r.ok) { const [Y,M,D] = date.split('-').map(Number);
      await cput(key, await gz(await enc1s(await r.arrayBuffer(), Date.UTC(Y,M-1,D), full?0:43200, full?86400:64800))); } else status = 'http' + r.status; } else status = 'cached';
  } catch (e) { status = 'err ' + String(e).slice(0, 120); } postMessage({key, status}); };`;
window.CW_SRC = `importScripts('https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js');
` + IDB + `
onmessage = async (ev) => {
  const {pair, days, src} = ev.data; const log = (m) => postMessage({type:'log', pair, m});
  try {
    const py = await loadPyodide(); await py.loadPackage(['numpy','pandas']);
    py.setStdout({batched: (s) => log(s)}); py.setStderr({batched: (s) => log('ERR '+s)});
    for (const d of ['/p28','/p28/src','/p28/data','/p28/data/tape','/p28/results']) py.FS.mkdir(d);
    for (const [k,v] of Object.entries(src)) py.FS.writeFile('/p28/src/'+k, v);
    let missing = 0;
    for (const [date, full] of days) { const key = pair+'_'+date+'_'+(full?'F':'W'); const v = await cget(key);
      if (v === undefined || !v.length) { missing++; continue; } py.FS.writeFile('/p28/data/tape/'+key+'.csv.gz', v); }
    postMessage({type:'progress', pair, stage:'compute', missing});
    await py.runPythonAsync("import os, sys\\nos.environ['NPROC'] = '1'\\nsys.path.insert(0, '/p28/src'); os.chdir('/p28/src')\\nimport gradient, strategies, export\\ngradient.main(['" + pair + "'])\\nprint('gradient done', flush=True)\\nstrategies.main(['" + pair + "'])\\nexport.main()\\nprint('all done', flush=True)");
    const files = {}; for (const f of py.FS.readdir('/p28/results/export')) if (f.endsWith('.csv')) files[f] = py.FS.readFile('/p28/results/export/'+f, {encoding:'utf8'});
    postMessage({type:'done', pair, files});
  } catch (err) { postMessage({type:'error', pair, m: String(err).slice(0, 2000)}); }
};`;
window.P28_run = (NPF = 6, NCW = 2) => {
  const pairs = ['LTCBTC', 'ETHBTC', 'DOGEUSDT', 'ETHUSDT', 'BTCUSDT'];
  const queue = []; for (const p of pairs) for (const [d, f] of P28_DAYS) queue.push([p, d, f]);
  window.RUN = {left: Object.fromEntries(pairs.map(p => [p, P28_DAYS.length])), stat: {}, errs: [], cw: {}, cwq: [], cwActive: 0, t0: Date.now(), R: {}};
  const pfurl = URL.createObjectURL(new Blob([PF_SRC], {type: 'text/javascript'}));
  const cwurl = URL.createObjectURL(new Blob([CW_SRC], {type: 'text/javascript'}));
  const saveRes = async (pair, files) => { const db = await new Promise((res) => { const q = indexedDB.open('p28', 1); q.onupgradeneeded = () => q.result.createObjectStore('r'); q.onsuccess = () => res(q.result); }); db.transaction('r', 'readwrite').objectStore('r').put(files, pair + '_v3'); };
  const nextCW = () => { while (RUN.cwActive < NCW && RUN.cwq.length) { const pair = RUN.cwq.shift(); RUN.cwActive++; const w = new Worker(cwurl); RUN.cw[pair] = {stage: 'start', log: []};
    w.onmessage = (ev) => { const m = ev.data; const c = RUN.cw[pair];
      if (m.type === 'log') { c.log.push(m.m); if (c.log.length > 30) c.log.shift(); }
      else if (m.type === 'progress') { c.stage = 'compute'; c.missing = m.missing; }
      else if (m.type === 'error') { c.stage = 'error'; c.m = m.m; RUN.cwActive--; w.terminate(); nextCW(); }
      else if (m.type === 'done') { c.stage = 'done'; RUN.R[pair] = m.files; saveRes(pair, m.files); RUN.cwActive--; w.terminate(); nextCW(); } };
    w.postMessage({pair, days: P28_DAYS, src: P28_SRC}); } };
  window.PFW = [];
  for (let i = 0; i < NPF; i++) { const w = new Worker(pfurl); PFW.push(w);
    const feed = () => { const j = queue.shift(); if (j) w.postMessage(j); else w.terminate(); };
    w.onmessage = (ev) => { const {key, status} = ev.data; const pair = key.split('_')[0]; RUN.stat[status.split(' ')[0]] = (RUN.stat[status.split(' ')[0]] || 0) + 1;
      if (status.startsWith('err') || status.startsWith('http')) RUN.errs.push(key + ' ' + status);
      RUN.left[pair]--; if (RUN.left[pair] === 0) { RUN.cwq.push(pair); nextCW(); } feed(); };
    feed(); }
  return 'started';
};
