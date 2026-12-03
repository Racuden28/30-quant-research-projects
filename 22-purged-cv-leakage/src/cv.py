"""Cross-validation splitters for a (date x asset) panel with h-day forward labels.

All splitters work on integer *date positions* d (0..T-1 over the trading-day calendar) and return,
for each split, boolean masks (train_rows, test_rows) over the long panel's rows.

Label of a row at date position d covers returns d+1 .. d+h. Two rows' labels overlap iff
|d - d'| < h. Purging removes training rows whose label overlaps any test row's label;
the embargo additionally removes training rows dated within e positions after each test block,
whose features (up to 252 days of past returns) contain the test labels' returns.

Schemes (the "leakage ladder"):
  shuffled      row-level KFold(shuffle=True): what sklearn does by default with shuffle on
  date_shuffled all rows of a date fall in the same fold, dates assigned at random
  blocked       contiguous date blocks, no purge (KFold(shuffle=False) on a date-sorted panel)
  purged        blocked + purge
  embargoed     blocked + purge + embargo e
  cpcv          combinatorial purged CV (N groups, k test groups per split) + purge + embargo
  walkforward   expanding window, train only on dates before the test block (+ purge, + embargo gap)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def _blocks(T: int, n: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, T, n + 1).round().astype(int)
    return [(edges[i], edges[i + 1] - 1) for i in range(n)]


def purge_mask(dpos: np.ndarray, test_blocks: list[tuple[int, int]], h: int, e: int) -> np.ndarray:
    """True for rows that must be dropped from training given contiguous test blocks [a, b]."""
    drop = np.zeros(dpos.shape, bool)
    for a, b in test_blocks:
        drop |= (dpos >= a - h + 1) & (dpos <= b + h - 1 + e)
    return drop


def splits(scheme: str, dpos: np.ndarray, h: int, k: int = 5, e: int = 0, seed: int = 0,
           cpcv_n: int = 6, cpcv_k: int = 2):
    """Yield (train_mask, test_mask, test_blocks) for one scheme."""
    T = int(dpos.max()) + 1
    rng = np.random.default_rng(seed)
    if scheme == "shuffled":
        fold = rng.integers(0, k, size=dpos.shape[0])
        for j in range(k):
            yield fold != j, fold == j, None
        return
    if scheme == "date_shuffled":
        fd = rng.integers(0, k, size=T)[dpos]
        for j in range(k):
            yield fd != j, fd == j, None
        return
    if scheme in ("blocked", "purged", "embargoed"):
        for a, b in _blocks(T, k):
            test = (dpos >= a) & (dpos <= b)
            train = ~test
            if scheme != "blocked":
                train &= ~purge_mask(dpos, [(a, b)], h, e if scheme == "embargoed" else 0)
            yield train, test, [(a, b)]
        return
    if scheme == "cpcv":
        blocks = _blocks(T, cpcv_n)
        for combo in combinations(range(cpcv_n), cpcv_k):
            tb = [blocks[i] for i in combo]
            test = np.zeros(dpos.shape, bool)
            for a, b in tb:
                test |= (dpos >= a) & (dpos <= b)
            train = ~test & ~purge_mask(dpos, tb, h, e)
            yield train, test, tb
        return
    if scheme == "walkforward":
        blocks = _blocks(T, k + 1)
        for a, b in blocks[1:]:
            test = (dpos >= a) & (dpos <= b)
            train = dpos <= a - h - e   # labels end before the test block starts, plus the gap
            yield train, test, [(a, b)]
        return
    raise ValueError(scheme)


SCHEMES = ["shuffled", "date_shuffled", "blocked", "purged", "embargoed", "cpcv", "walkforward"]
