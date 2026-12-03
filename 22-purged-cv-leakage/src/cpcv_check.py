"""Why does CPCV score higher than purged k-fold on the volatility task? Hypothesis: a CPCV test
set is two separate blocks, and a pooled rank IC over two periods also ranks the difference in the
vol *level* between the periods, which is easy. Check: score each CPCV test block separately.
Output: results/cpcv_check.csv"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cv import splits
from experiment import RES, fit_predict
from features import ALL
from metrics import ic
from panel import ORIGINS, get_panel, origin_split

rows = []
for kind, h in [("vol", 21), ("ret", 21)]:
    df = get_panel(kind, h)
    for o in ORIGINS:
        dev, _ = origin_split(df, o, h)
        X, y, d = dev[ALL].to_numpy(np.float32), dev.y.to_numpy(), dev.dpos.to_numpy()
        for fam in ("ridge", "rf"):
            pooled, per_block = [], []
            for j, (tr, te, blocks) in enumerate(splits("cpcv", d, h, e=21)):
                p = fit_predict(fam, 1, X[tr], y[tr], X[te], j)
                pooled.append(ic(p, y[te]))
                dt = d[te]
                per_block.append(np.mean([ic(p[(dt >= a) & (dt <= b)], y[te][(dt >= a) & (dt <= b)]) for a, b in blocks]))
            rows.append(dict(kind=kind, h=h, origin=o, family=fam, cpcv_pooled=np.mean(pooled),
                             cpcv_per_block=np.mean(per_block)))
out = pd.DataFrame(rows)
out.round(4).to_csv(RES / "cpcv_check.csv", index=False)
print(out.groupby(["kind", "family"])[["cpcv_pooled", "cpcv_per_block"]].mean().round(3))
