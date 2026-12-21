import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import stats as st


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.2; s = rng.normal(size=300) + y
    s[:20] = np.round(s[:20])  # some ties
    pos, neg = s[y], s[~y]
    brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert np.isclose(st.auc(y, s), brute)


def test_logit_recovers_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 2)); b = np.array([-3.0, 1.0, -0.5])
    y = rng.random(20000) < 1 / (1 + np.exp(-(b[0] + X @ b[1:])))
    bh = st.fit_logit(X, y)
    assert np.allclose(bh, b, atol=0.12)


def test_holm():
    assert np.allclose(st.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_cluster_bootstrap_keeps_clusters_whole():
    g = np.repeat(np.arange(10), 3)
    draws = st.cluster_bootstrap(g, lambda idx: len(idx) % 3, n_boot=50)
    assert np.all(draws == 0)
