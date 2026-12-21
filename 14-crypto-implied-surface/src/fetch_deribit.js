// Data collection, run in a browser console on https://history.deribit.com (Deribit's public,
// key-free historical API; deribit.com was not reachable from the cloud machine this was built on).
// For each calendar day 2019-04-01 .. 2026-11-20 and each coin it pulls every option trade between
// 08:00 and 16:00 UTC and reduces it to one row per instrument:
//   T_days, strike, C/P, trade count, median trade IV, median index price,
//   median price in coin units (only for strikes within 6% of spot, used for the parity forward),
//   median trade time in minutes after 00:00 UTC.
// Out-of-the-money filter at the trade's index price: calls with K >= 0.95 S, puts with K <= 1.05 S.
// The output text (one "##COINYYYY-MM-DD" header per day) is what src/parse.py reads.
const MON = {JAN:0,FEB:1,MAR:2,APR:3,MAY:4,JUN:5,JUL:6,AUG:7,SEP:8,OCT:9,NOV:10,DEC:11};
const parseExp = s => { const m = s.match(/^(\d{1,2})([A-Z]{3})(\d{2})$/); return Date.UTC(2000 + +m[3], MON[m[2]], +m[1], 8); };
const med = a => { a = a.slice().sort((x, y) => x - y); const n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; };

async function fetchWin(cur, t0, t1) {
  let all = [];
  while (true) {
    const u = `/api/v2/public/get_last_trades_by_currency_and_time?currency=${cur}&kind=option` +
              `&start_timestamp=${t0}&end_timestamp=${t1}&count=1000&sorting=asc`;
    let j;
    for (let a = 0; a < 6; a++) {
      try { j = await (await fetch(u)).json(); if (j.result) break; } catch (e) {}
      await new Promise(r => setTimeout(r, 1000 * (a + 1)));
    }
    const tr = j.result.trades; all.push(...tr);
    if (!j.result.has_more || tr.length == 0) break;
    t0 = tr[tr.length - 1].timestamp + 1;
  }
  return all;
}

function aggDay(day, trades) {
  const g = {};
  for (const t of trades) {
    const p = t.instrument_name.split('-'); const e = parseExp(p[1]); const T = (e - day) / 86400e3;
    if (T < 1.2 || T > 370) continue;
    const K = +p[2], S = t.index_price;
    if (p[3] == 'C' && K < 0.95 * S) continue;
    if (p[3] == 'P' && K > 1.05 * S) continue;
    const key = p[1] + '|' + p[2] + '|' + p[3];
    const o = (g[key] = g[key] || {e, K, cp: p[3], iv: [], px: [], S: [], tm: []});
    o.iv.push(t.iv); o.px.push(t.price); o.S.push(S); o.tm.push(t.timestamp);
  }
  const lines = [];
  for (const k in g) {
    const o = g[k]; const Sm = med(o.S); const near = Math.abs(Math.log(o.K / Sm)) < 0.06;
    lines.push([Math.round((o.e - day) / 86400e3), o.K, o.cp, o.iv.length, med(o.iv).toFixed(1), Math.round(Sm),
                near ? med(o.px).toFixed(4) : '', Math.round((med(o.tm) - day) / 60e3)].join(','));
  }
  return lines.join('\n');
}

async function collect(fromISO, toISO, workers = 4) {
  const res = {}, tasks = [];
  for (let d = Date.parse(fromISO); d <= Date.parse(toISO); d += 86400e3) { tasks.push(['BTC', d]); tasks.push(['ETH', d]); }
  tasks.reverse();
  async function worker() {
    while (tasks.length) {
      const [c, d] = tasks.pop();
      const tr = await fetchWin(c, d + 8 * 3600e3, d + 16 * 3600e3);
      res[c + new Date(d).toISOString().slice(0, 10)] = aggDay(d, tr);
    }
  }
  await Promise.all(Array.from({length: workers}, worker));
  return Object.keys(res).sort().map(k => '##' + k + '\n' + res[k]).join('\n');
}

// Hourly perpetual closes and the DVOL index (aux.txt):
//   /api/v2/public/get_tradingview_chart_data?instrument_name=BTC-PERPETUAL&resolution=60&start_timestamp=..&end_timestamp=..
//   https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&resolution=3600&start_timestamp=..&end_timestamp=..
