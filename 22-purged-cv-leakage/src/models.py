"""Three model families at three capacities each. Capacity index 0 = most flexible (memorises most)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = {
    "ridge": [1.0, 100.0, 10000.0],      # alpha
    "knn": [5, 50, 500],                 # neighbours
    "rf": [5, 50, 500],                  # min_samples_leaf
}
MID = {"ridge": 1, "knn": 1, "rf": 1}    # index of the middle configuration


def make_model(family: str, i: int, seed: int = 0):
    p = GRID[family][i]
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p))
    if family == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p, algorithm="brute"))
    if family == "rf":
        return RandomForestRegressor(n_estimators=25, max_samples=10000, max_features=0.5,
                                     min_samples_leaf=p, n_jobs=1, random_state=seed)
    raise ValueError(family)
