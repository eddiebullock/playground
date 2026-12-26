"""Tests for research/scripts/icml_e40_posthoc.py on synthetic data only."""

import numpy as np

import icml_e40_posthoc as ph


def test_partial_spearman_matches_residual_definition():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    x = z + rng.normal(size=200)
    y = z + rng.normal(size=200)
    got = ph.partial_spearman_rows(x[None, :], y[None, :], z[None, :])[0]
    from scipy.stats import rankdata
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    want = np.corrcoef(res(rx), res(ry))[0, 1]
    assert abs(got - want) < 1e-10
    assert abs(got) < 0.25 and np.corrcoef(rx, ry)[0, 1] > 0.3


def test_partial_spearman_rows_vectorised():
    rng = np.random.default_rng(1)
    x, y, z = (rng.normal(size=(5, 50)) for _ in range(3))
    rows = ph.partial_spearman_rows(x, y, z)
    one = [ph.partial_spearman_rows(x[i:i + 1], y[i:i + 1], z[i:i + 1])[0] for i in range(5)]
    assert np.allclose(rows, one)
