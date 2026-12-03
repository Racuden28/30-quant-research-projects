"""Run the leakage ladder: every CV scheme versus the true holdout, on real and null worlds.

Usage: python experiment.py main  [n_jobs]   -> results/runs_main.csv     (real data, 3 configs)
       python experiment.py embargo [n_jobs] -> results/runs_embargo.csv  (embargo sweep, mid config)
       python experiment.py null  [n_jobs]   -> results/runs_null.csv     (4 null worlds, mid config)
       python experiment.py fast  [n_jobs]   -> results/runs_fastfeat.csv (ablation: fast features only)
"""
from __future__ import annotations

import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cv import SCHEMES, splits
from features import ALL, FAST
from metrics import ic, r2, strategy
from models import GRID, MID, make_model
from panel import ORIGINS, TASKS, get_panel, origin_split

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
K, EMBARGO = 5, 21
KNN_TEST_ROWS = 4000   # test rows scored per kNN fold (rows are drawn at random)


def seed_of(*parts) -> int:
    return crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def fit_predict(fam, cfg, Xtr, ytr, Xte, seed):
    m = make_model(fam, cfg, seed)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def run_job(world, origin, kind, h, fam, cfg, cols, schemes, embargo=EMBARGO, tag="", holdout=True):
    df = get_panel(kind, h, world)
    dev, ho = origin_split(df, origin, h)
    X, y, dpos = dev[cols].to_numpy(np.float32), dev.y.to_numpy(), dev.dpos.to_numpy()
    base = dict(world=world, origin=origin, kind=kind, h=h, family=fam, cfg=cfg, tag=tag,
                n_dev=len(dev), n_ho=len(ho))
    rows = []
    seed = seed_of(world, origin, kind, h, fam, cfg)
    for sch in schemes:
        t0 = time.time()
        fold_ic, fold_r2, oos = [], [], np.full(len(dev), np.nan)
        for j, (tr, te, _) in enumerate(splits(sch, dpos, h, k=K, e=embargo, seed=seed)):
            if fam == "knn":   # kNN prediction is O(n_train x n_test): score a random subset of test rows
                te = te & (np.random.default_rng(seed + j).random(len(te)) < KNN_TEST_ROWS / max(te.sum(), 1))
            p = fit_predict(fam, cfg, X[tr], y[tr], X[te], seed + j)
            fold_ic.append(ic(p, y[te]))
            fold_r2.append(r2(p, y[te], y[tr].mean()))
            if sch != "cpcv":
                oos[te] = p
        row = dict(base, scheme=sch, ic=np.nanmean(fold_ic), r2=np.nanmean(fold_r2),
                   ic_sd=np.nanstd(fold_ic), n_folds=len(fold_ic), embargo=embargo, secs=time.time() - t0)
        if kind == "ret" and sch != "cpcv" and fam != "knn":
            ok = ~np.isnan(oos)
            fr = dev.loc[ok, ["date", "ccy", "r_next", "_v63", "g10"]].assign(pred=oos[ok])
            row.update(strategy(fr, h))
        rows.append(row)
    if not holdout:
        return rows, None
    # the truth: fit on all dev rows, score the next years
    if fam == "knn":
        ho = ho.sample(n=min(len(ho), 8000), random_state=seed % 1000)
    p = fit_predict(fam, cfg, X, y, ho[cols].to_numpy(np.float32), seed + 99)
    row = dict(base, scheme="holdout", ic=ic(p, ho.y.to_numpy()), r2=r2(p, ho.y.to_numpy(), y.mean()),
               ic_sd=np.nan, n_folds=1, embargo=np.nan, secs=np.nan)
    if kind == "ret" and fam != "knn":
        row.update(strategy(ho[["date", "ccy", "r_next", "_v63", "g10"]].assign(pred=p), h))
    rows.append(row)
    # keep holdout predictions for the bootstrap CIs
    hp = ho[["date", "ccy", "y"]].assign(pred=p.astype(np.float32), **{k: v for k, v in base.items() if k in
                                                                         ("world", "origin", "kind", "h", "family", "cfg", "tag")})
    return rows, hp


SEL_SCHEMES = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "walkforward"]
SWEEP_TASKS = [("ret", 5), ("ret", 21), ("vol", 21), ("vol", 63)]
NULL_TASKS = [("ret", 1), ("ret", 21), ("vol", 21)]


def cached_job(**j):
    """Checkpoint each job to results/cache so an interrupted run resumes where it stopped."""
    import pickle
    key = crc32(repr(sorted((k, v if not isinstance(v, list) else tuple(v)) for k, v in j.items())).encode())
    f = RES / "cache" / f"{key:010d}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = run_job(**j)
    f.parent.mkdir(exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.rename(f)
    return out


def jobs(mode):
    """main: every origin x task x family; the middle configuration runs all 7 schemes, the other
    two capacities run the 6 non-combinatorial schemes (enough for the model-selection test)."""
    if mode == "main":
        for o in ORIGINS:
            for kind, h in TASKS:
                for fam in GRID:
                    for cfg in range(3):
                        yield dict(world=-1, origin=o, kind=kind, h=h, fam=fam, cfg=cfg, cols=ALL,
                                   schemes=SCHEMES if cfg == MID[fam] else SEL_SCHEMES)
    elif mode == "embargo":
        for o in ORIGINS:
            for kind, h in SWEEP_TASKS:
                for fam in GRID:
                    for e in (0, 5, 63, 126, 252):   # 21 is in the main run
                        yield dict(world=-1, origin=o, kind=kind, h=h, fam=fam, cfg=MID[fam], cols=ALL,
                                   schemes=["embargoed"], embargo=e, tag=f"e{e}", holdout=False)
    elif mode == "null":
        for w in range(4):
            for kind, h in NULL_TASKS:
                for fam in GRID:
                    yield dict(world=w, origin="2016-12-31", kind=kind, h=h, fam=fam, cfg=MID[fam], cols=ALL,
                               schemes=SCHEMES)
    elif mode == "fast":
        for o in ORIGINS:
            for kind, h in TASKS:
                for fam in GRID:
                    yield dict(world=-1, origin=o, kind=kind, h=h, fam=fam, cfg=MID[fam], cols=FAST,
                               schemes=["shuffled", "purged", "embargoed", "walkforward"], tag="fast")


if __name__ == "__main__":
    mode = sys.argv[1]
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    J = list(jobs(mode))
    # longest jobs first (late origins, kNN/RF) for better load balance
    J.sort(key=lambda d: (-ORIGINS.index(d["origin"]), d["fam"] == "ridge"))
    t0 = time.time()
    out = Parallel(n_jobs=nj, verbose=5)(delayed(cached_job)(**j) for j in J)
    rows = [r for rs, _ in out for r in rs]
    pd.DataFrame(rows).to_csv(RES / f"runs_{mode}.csv", index=False)
    if mode in ("main", "null", "fast"):
        pd.concat([hp for _, hp in out if hp is not None]).to_parquet(RES / f"holdout_preds_{mode}.parquet", index=False)
    print(mode, len(J), "jobs", round(time.time() - t0), "s")
