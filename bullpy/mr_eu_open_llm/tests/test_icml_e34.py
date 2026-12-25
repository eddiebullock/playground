"""Exploratory E34 (ideal-observer copies): the learner, the inputs and the folders E30 reads."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e34_ideal_observers as e34  # noqa: E402


def test_features_are_amplitudes_presence_and_gender():
    cols = e34.au_columns()
    x = e34.features({"AU12L": 0.4, "AU17": 1.0}, 0.5, cols)
    assert len(x) == 2 * len(cols) + 1 == 67
    assert x[cols.index("AU12L")] == 0.4 and x[len(cols) + cols.index("AU12L")] == 1.0
    assert x[len(cols) + cols.index("AU06L")] == 0.0 and x[-1] == 0.5


def test_natural_config_sets_both_sides_of_present_flags():
    cfg = e34.natural_config({"au06": "1", "au12": "0", "au17": "1"})
    assert cfg == {"AU06L": 1.0, "AU06R": 1.0, "AU17": 1.0}


def test_draw_labels_follows_counts_and_seed():
    counts = [np.array([0, 0, 3.0]), np.array([1.0, 0, 0])]
    y = e34.draw_labels(counts, np.random.default_rng(1))
    assert y.tolist() == [2, 2, 2, 2, 0, 0, 0, 0]
    soft = [np.array([1.0, 1.0])] * 50
    a = e34.draw_labels(soft, np.random.default_rng(7))
    b = e34.draw_labels(soft, np.random.default_rng(7))
    assert (a == b).all() and 0.3 < a.mean() < 0.7


def test_fit_softmax_learns_a_single_cue_rule():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(800, 3)).astype(float)
    y = np.where(X[:, 1] > 0, 2, rng.integers(0, 2, size=800))
    fit = e34.fit_softmax(X, y, 3, np.ones(3), penalty=1.0)
    assert fit["converged"]
    P = e34.predict(fit["W"], np.array([[0, 1, 0], [1, 0, 1]], float))
    assert P[0, 2] > 0.95 and P[1, 2] < 0.05
    assert np.allclose(P.sum(1), 1)


def test_copies_are_the_ones_e30_needs_and_seeds_are_fixed():
    import icml_e30_metric_table as e30

    assert sorted(e34.COPIES) == e30.models_needed()
    assert e34.SEEDS["human"] == 3401 and e34.SEEDS["smile6"] == 3409 and len(set(e34.SEEDS.values())) == 9


def test_folders_are_pointed_and_restored():
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    before = (e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR)
    with e34.pointed_at_ideal_observers():
        assert e26.OUT_DIR == e34.CELL_DIR / "e26" and e28.E27_DIR == e34.CELL_DIR / "e27"
        assert e27.proto_path("human").parent.parent == e34.CELL_DIR / "e27"
        assert e28.natural_path("smile12").parent.parent == e34.CELL_DIR / "e28"
    assert (e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR) == before
