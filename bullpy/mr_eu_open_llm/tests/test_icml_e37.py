"""Exploratory E37 (dissociation sweep on natural crops): the diagnostic, the subsets and E30's restored settings."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e37_dissociation_sweep as e37  # noqa: E402


def test_lambda_min():
    tied = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0]])
    assert e37.lambda_min(tied) == 0.0
    rng = np.random.default_rng(0)
    free = rng.integers(0, 2, size=(4000, 3))
    assert 0.9 < e37.lambda_min(free) <= 1.0
    assert e37.lambda_min(np.array([[1, 0, 1], [1, 1, 0], [1, 0, 0]])) == 0.0   # a constant code


def test_subsets_keep_every_other_crop_and_vary_only_k():
    diss, others = np.arange(17), np.arange(17, 93)
    got = list(e37.subsets(diss, others, np.random.default_rng(1)))
    counts = {k: sum(1 for kk, _, _ in got if kk == k) for k in e37.KS}
    assert counts == {0: 200, 2: 200, 5: 200, 10: 200, 17: 1}
    for k, _, idx in got:
        assert set(others) <= set(idx) and len(idx) == 76 + k and len(set(idx)) == len(idx)


def test_e30_settings_restored():
    import icml_e30_metric_table as e30

    before = (dict(e30.PAIRS), e30.DRAWS)
    with e37.e30_for_sweep() as m:
        assert set(m.PAIRS) == set(e37.PAIRS) and m.DRAWS == e37.SUBSET_DRAWS
    assert (dict(e30.PAIRS), e30.DRAWS) == before
