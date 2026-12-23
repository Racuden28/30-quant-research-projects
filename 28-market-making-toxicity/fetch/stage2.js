// Stage 2 (same tab, after P28_run): analysis + reduction to the small tables that leave the browser.
window.P28_SRC2 = {
'analysis.py': String.raw`from __future__ import annotations
import numpy as np
import pandas as pd
from config import BURN_IN_END, MAIN_H, PAIRS, RES, SEED
B = 10000

def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj

def boot_ratio(num, den, rng, b=B):
    num, den = (np.asarray(num, float), np.asarray(den, float))
    n = len(num)
    est = num.sum() / den.sum()
    idx = rng.integers(0, n, (b, n))
    bs = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return (est, lo, hi, max(p, 1 / b))

def boot_mean(x, rng, b=B, one_sided=False):
    x = np.asarray(x, float)
    n = len(x)
    bs = x[rng.integers(0, n, (b, n))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    c = bs - x.mean()
    p1 = (c >= x.mean()).mean()
    p = p1 if one_sided else min(1.0, 2 * min(p1, (c <= x.mean()).mean()))
    return (x.mean(), lo, hi, max(p, 1 / b))

def load_gradient():
    g = pd.read_csv(RES / 'gradient_days.csv.gz', keep_default_na=False, na_values=[''])
    return g[g.window == 'w']

def gradient_table(g, world='real'):
    rng = np.random.default_rng(SEED)
    x = g[(g.world == world) & (g.dtype == 'bps') & ~g.full & (g.date > BURN_IN_END)]
    d = x.groupby(['pair', 'depth', 'date']).sum(numeric_only=True).reset_index()
    rows = []
    for (pair, depth), z in d.groupby(['pair', 'depth']):
        if z.n_fills.sum() < 30:
            continue
        adv = -(z.sum_within + z[f'sum_post{MAIN_H}'])
        e, lo, hi, _ = boot_ratio(adv, z.n_fills, rng, 2000)
        pn = z.sum_hs + z.sum_within + z[f'sum_post{MAIN_H}']
        pe, plo, phi, pp = boot_ratio(pn, z.n_fills, rng, 2000)
        po = z[f'sum_post{MAIN_H}']
        de, dlo, dhi, dp = boot_ratio(po, z.n_fills, rng, 2000)
        rows.append(dict(pair=pair, depth=depth, days=len(z), fills=int(z.n_fills.sum()), fills_per_hour=z.n_fills.sum() / z.n_seconds.sum() * 3600 / 2, half_spread=z.sum_hs.sum() / z.n_fills.sum(), within=z.sum_within.sum() / z.n_fills.sum(), adverse=e, adverse_lo=lo, adverse_hi=hi, drift=de, drift_lo=dlo, drift_hi=dhi, drift_p=dp, pnl=pe, pnl_lo=plo, pnl_hi=phi, **{f'post{h}': z[f'sum_post{h}'].sum() / z.n_fills.sum() for h in (1, 5, 10, 30, 60, 300)}))
    return pd.DataFrame(rows)

def h1_slopes(g):
    rng = np.random.default_rng(SEED + 1)
    x = g[(g.world == 'real') & (g.dtype == 'bps') & ~g.full & (g.date > BURN_IN_END)]
    d = x.groupby(['pair', 'date', 'depth']).sum(numeric_only=True).reset_index()
    d['adv'] = -(d.sum_within + d[f'sum_post{MAIN_H}'])
    rows = []
    for pair, z in d.groupby('pair'):
        dates = z.date.unique()
        piv_a = z.pivot(index='date', columns='depth', values='adv').fillna(0)
        piv_n = z.pivot(index='date', columns='depth', values='n_fills').fillna(0)
        dep = piv_a.columns.to_numpy(float)

        def slope(ia):
            A = piv_a.iloc[ia].sum(axis=0).to_numpy()
            N = piv_n.iloc[ia].sum(axis=0).to_numpy()
            ok = N >= 20
            if ok.sum() < 3:
                return np.nan
            y = A[ok] / N[ok]
            w = N[ok]
            X = np.c_[np.ones(ok.sum()), dep[ok]]
            W = np.sqrt(w)
            b, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
            return b[1]
        n = len(dates)
        est = slope(np.arange(n))
        bs = np.array([slope(rng.integers(0, n, n)) for _ in range(2000)])
        bs = bs[np.isfinite(bs)]
        rows.append(dict(pair=pair, slope=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_one_sided=max((bs <= 0).mean(), 1 / len(bs)), days=n))
    t = pd.DataFrame(rows)
    t['p_holm'] = holm(t.p_one_sided)
    return t

def h2_drift(tab):
    return tab

def strategy_tables():
    s = pd.read_csv(RES / 'strategy_days.csv')
    s = s[~s.full]
    rows = []
    rng = np.random.default_rng(SEED + 2)
    for (pair, strat, fee), z in s.groupby(['pair', 'strategy', 'fee']):
        e, lo, hi, p = boot_mean(z.pnl, rng, 4000)
        rows.append(dict(pair=pair, strategy=strat, fee=fee, days=len(z), mean_pnl=e, lo=lo, hi=hi, p=p, fills_per_day=z.n_fills.mean(), mean_abs_q=z.mean_abs_q.mean(), pnl_per_fill=z.pnl.sum() / max(z.n_fills.sum(), 1), hs_per_fill=z.sum_hs.sum() / max(z.n_fills.sum(), 1), adverse_per_fill=-(z.sum_within + z.sum_post60).sum() / max(z.n_fills.sum(), 1), quote_frac=(z.quote_frac_bid.mean() + z.quote_frac_ask.mean()) / 2))
    return pd.DataFrame(rows)

def paired(s, a, b, fee, one_sided=True):
    rng = np.random.default_rng(SEED + 3)
    rows = []
    for pair in PAIRS:
        x = s[(s.pair == pair) & (s.fee == fee)]
        pa = x[x.strategy == a].set_index('date').pnl
        pb = x[x.strategy == b].set_index('date').pnl
        dd = (pa - pb).dropna()
        if len(dd) < 5:
            continue
        e, lo, hi, p = boot_mean(dd, rng, 4000, one_sided=one_sided)
        rows.append(dict(pair=pair, a=a, b=b, fee=fee, days=len(dd), diff=e, lo=lo, hi=hi, p=p, win_rate=(dd > 0).mean()))
    t = pd.DataFrame(rows)
    if len(t):
        t['p_holm'] = holm(t.p)
    return t

def main():
    g = load_gradient()
    tab = gradient_table(g)
    tab.to_csv(RES / 'gradient_table.csv', index=False)
    gradient_table(g, 'null').to_csv(RES / 'gradient_table_null.csv', index=False)
    h1_slopes(g).to_csv(RES / 'h1_slopes.csv', index=False)
    if (RES / 'strategy_days.csv').exists():
        st = strategy_tables()
        st.to_csv(RES / 'strategy_summary.csv', index=False)
        s = pd.read_csv(RES / 'strategy_days.csv')
        s = s[~s.full]
        tests = pd.concat([paired(s, 'TA', 'GLFT', f) for f in (0.0, 1.0, 2.0)] + [paired(s, 'TA', 'FIX', 0.0), paired(s, 'GLFT', 'GLFT-ns', 0.0, False), paired(s, 'TA', 'TA-ns', 0.0, False)], ignore_index=True)
        tests.to_csv(RES / 'strategy_tests.csv', index=False)
        hypotheses()

def hypotheses():
    rng = np.random.default_rng(SEED + 10)
    g = load_gradient()
    rows = []
    h1 = h1_slopes(g)
    for _, r in h1.iterrows():
        rows.append(dict(h='H1', pair=r.pair, stat='slope of 60s adverse selection on depth (bps per bp)', est=r.slope, lo=r.lo, hi=r.hi, p=r.p_one_sided))
    x = g[(g.dtype == 'bps') & ~g.full & (g.date > BURN_IN_END) & (g.depth <= 8)]
    for pair in PAIRS:
        for world in ('real', 'null'):
            z = x[(x.pair == pair) & (x.world == world)].groupby('date').sum(numeric_only=True)
            if len(z) < 5:
                continue
            e, lo, hi, p = boot_ratio(-z[f'sum_post{MAIN_H}'], z.n_fills, rng, 4000)
            rows.append(dict(h='H2' if world == 'real' else 'H2-null', pair=pair, stat='adverse post-fill drift 60 s (bps per fill, depths<=8)', est=e, lo=lo, hi=hi, p=p))
    s = pd.read_csv(RES / 'strategy_days.csv')
    s = s[~s.full]
    for pair in PAIRS:
        z = s[(s.pair == pair) & (s.strategy == 'GLFT') & (s.fee == 0.0)]
        if len(z) < 5:
            continue
        num = z.sum_hs + z.sum_within + z.sum_post60
        e, lo, hi, p2 = boot_ratio(num, z.n_fills.clip(lower=1), rng, 4000)
        rows.append(dict(h='H3', pair=pair, stat='GLFT gross P&L per fill, 60 s markout (bps)', est=e, lo=lo, hi=hi, p=p2 / 2 if e < 0 else 1 - p2 / 2))
    t = paired(s, 'TA', 'GLFT', 0.0)
    for _, r in t.iterrows():
        rows.append(dict(h='H4', pair=r.pair, stat='TA minus GLFT, mean P&L per session (bps of a lot), fee 0', est=r['diff'], lo=r.lo, hi=r.hi, p=r.p))
    for pair in PAIRS:
        best = None
        for st in ('FIX', 'GLFT', 'GLFT-ns', 'TA', 'TA-ns'):
            z = s[(s.pair == pair) & (s.strategy == st) & (s.fee == 10.0)]
            if len(z) < 5:
                continue
            e, lo, hi, p = boot_mean(z.pnl, rng, 4000, one_sided=True)
            if best is None or e > best[1]:
                best = (st, e, lo, hi, p)
        if best:
            rows.append(dict(h='H5', pair=pair, stat=f'best mean P&L per session at 10 bp fee ({best[0]})', est=best[1], lo=best[2], hi=best[3], p=best[4]))
    zz = g[(g.dtype == 'z') & (g.world == 'real') & (g.depth == 1.0) & (g.date > BURN_IN_END)]
    zz = zz.groupby(['pair', 'date', 'full']).sum(numeric_only=True).reset_index()
    for pair in PAIRS:
        q = zz[(zz.pair == pair) & (zz.n_fills > 20)]
        v = (q.sum_adv60_over_sig / q.n_fills).to_numpy()
        lab = q.full.to_numpy().astype(bool)
        ok = np.isfinite(v)
        v, lab = (v[ok], lab[ok])
        if lab.sum() < 3:
            continue
        obs = v[lab].mean() - v[~lab].mean()
        perm = np.array([(lambda L: v[L].mean() - v[~L].mean())(rng.permutation(lab)) for _ in range(10000)])
        bs = np.array([rng.choice(v[lab], lab.sum()).mean() - rng.choice(v[~lab], (~lab).sum()).mean() for _ in range(4000)])
        rows.append(dict(h='H6', pair=pair, stat='stress minus regular, adverse/σ(1 min) at a 1σ quote', est=obs, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=max((perm >= obs).mean(), 0.0001)))
    out = pd.DataFrame(rows)
    out['p_holm'] = np.nan
    for h, z in out.groupby('h'):
        out.loc[z.index, 'p_holm'] = holm(z.p.to_numpy())
    out.to_csv(RES / 'hypotheses.csv', index=False)
    return out
if __name__ == '__main__':
    main()`,
'figdata.py': String.raw`from __future__ import annotations
import pandas as pd
from config import BURN_IN_END, RES

def main():
    g = pd.read_csv(RES / 'gradient_days.csv.gz', keep_default_na=False, na_values=[''])
    g = g[(g.world == 'real') & (g.window == 'w')]
    z = g[(g.dtype == 'z') & (g.date > BURN_IN_END)]
    z = z.groupby(['pair', 'date', 'full', 'depth']).sum(numeric_only=True).reset_index()
    z = z[(z.depth == 1.0) & (z.n_fills > 20)]
    z = z.assign(adv_over_sig=z.sum_adv60_over_sig / z.n_fills)[['pair', 'date', 'full', 'n_fills', 'adv_over_sig']]
    z.round(4).to_csv(RES / 'fig_stress_days.csv', index=False)
    x = g[(g.dtype == 'bps') & ~g.full & (g.depth == 4)]
    x = x.groupby(['pair', 'date']).sum(numeric_only=True).reset_index()
    x['year'] = x.date.str[:4].astype(int)
    q = x.groupby(['pair', 'year']).sum(numeric_only=True).reset_index()
    q['adv_over_hs'] = -(q.sum_within + q.sum_post60) / q.sum_hs
    q['fills_per_hour'] = q.n_fills / q.n_seconds * 3600 / 2
    q['days'] = x.groupby(['pair', 'year']).size().to_numpy()
    q[['pair', 'year', 'days', 'n_fills', 'adv_over_hs', 'fills_per_hour']].round(4).to_csv(RES / 'fig_by_year.csv', index=False)
if __name__ == '__main__':
    main()`,
'pack.py': String.raw`from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from config import RES
TABLES = ['gradient_table.csv', 'gradient_table_null.csv', 'h1_slopes.csv', 'strategy_summary.csv', 'strategy_tests.csv', 'hypotheses.csv', 'gamma_choice.csv', 'calibration_summary.csv', 'sample_summary.csv', 'fig_stress_days.csv', 'fig_by_year.csv']

def summaries():
    c = pd.read_csv(RES / 'calibration.csv')
    bc = [x for x in c.columns if x.startswith('beta')]
    cs = c.groupby('pair').agg(days=('date', 'size'), A_median=('A', 'median'), k_median=('k', 'median'), k_p10=('k', lambda v: v.quantile(0.1)), k_p90=('k', lambda v: v.quantile(0.9)), **{b + '_median': (b, 'median') for b in bc}).reset_index()
    cs.to_csv(RES / 'calibration_summary.csv', index=False)
    d = pd.read_csv(RES / 'day_stats.csv')
    d = d[d.window == 'w'] if 'window' in d else d
    ss = d.groupby(['pair', 'full']).agg(days=('date', 'size'), first=('date', 'min'), last=('date', 'max'), mid_median=('mid', 'median'), tick_bps_median=('tick_bps', 'median'), spread_bps_median=('spread_bps', 'median'), rv_day_bps_median=('rv_day_bps', 'median'), trades_median=('trades', 'median'), quote_vol_median=('quote_vol', 'median'), active_sec_median=('active_sec', 'median')).reset_index()
    ss.to_csv(RES / 'sample_summary.csv', index=False)

def pack() -> str:
    summaries()
    out = []
    for f in TABLES:
        t = pd.read_csv(RES / f, keep_default_na=False, na_values=[''])
        out.append('@@' + f + '\n' + t.to_csv(index=False, float_format='%.4g'))
    return ''.join(out)

def unpack(text: str, dest: Path=RES):
    for rec in text.split('@@')[1:]:
        head, body = rec.split('\n', 1)
        (dest / head.strip()).write_text(body)
if __name__ == '__main__':
    if sys.argv[1:2] == ['unpack']:
        unpack(Path(sys.argv[2]).read_text())
    else:
        s = pack()
        (RES / 'packed.txt').write_text(s)
        print(len(s))`};
window.S2_SRC = String.raw`importScripts('https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js');
onmessage = async (ev) => { const {src, files} = ev.data;
  try { const py = await loadPyodide(); await py.loadPackage(['numpy', 'pandas']);
    py.FS.mkdirTree('/p28/src'); py.FS.mkdirTree('/p28/results/export');
    for (const [k, v] of Object.entries(src)) py.FS.writeFile('/p28/src/' + k, v);
    for (const [pair, fs] of Object.entries(files)) { py.FS.mkdirTree('/p28/results/export/' + pair);
      for (const [k, v] of Object.entries(fs)) py.FS.writeFile('/p28/results/export/' + pair + '/' + k, v); }
    const out = await py.runPythonAsync(['import sys; sys.path.insert(0, "/p28/src")',
      'import pandas as pd', 'from config import RES', 'E = RES / "export"',
      'pairs = sorted(p.name for p in E.iterdir())',
      'for f in ("gradient.csv", "day_stats.csv", "strategy_days.csv", "calibration.csv", "gamma_choice.csv"):',
      '    t = pd.concat([pd.read_csv(E / p / f, keep_default_na=False, na_values=[""]) for p in pairs if (E / p / f).exists()], ignore_index=True)',
      '    t.to_csv(RES / ("gradient_days.csv.gz" if f == "gradient.csv" else f), index=False)',
      'import analysis, figdata, pack', 'analysis.main()', 'figdata.main()', 'pack.pack()'].join('\n'));
    postMessage({ok: true, text: out});
  } catch (e) { postMessage({ok: false, text: String(e).slice(-3000)}); } };`;
window.P28_stage2 = (pairs) => new Promise((res) => {
  const w = new Worker(URL.createObjectURL(new Blob([S2_SRC], {type: 'text/javascript'})));
  const files = {}; for (const p of pairs) files[p] = RUN.R[p];
  w.onmessage = (ev) => { window.S2 = ev.data; w.terminate(); res(ev.data.ok); };
  w.postMessage({src: Object.assign({}, P28_SRC, P28_SRC2), files}); });
window.showText = (s, i, n) => { let pre = document.getElementById('p28out'); if (!pre) { pre = document.createElement('pre'); pre.id = 'p28out'; document.body.prepend(pre); }
  const N = Math.ceil(s.length / n); pre.textContent = 'PART ' + i + '/' + N + '\n' + s.slice(i * n, (i + 1) * n) + '\nENDPART'; return N; };
