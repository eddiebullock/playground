"""Tests for research/scripts/icml_e41_many_classifiers.py (no download, no model run)."""

import numpy as np

import icml_e41_many_classifiers as e41


def test_model_list_is_fixed_and_resolvable():
    assert len(e41.MODELS) == 42
    assert not set(e41.MODELS) & set(e41.e38.MODELS)
    specs = [tuple(v) for v in e41.MODELS.values()]
    assert len(set(specs)) == 42
    for name in e41.MODELS:                      # enum lookups only, nothing is downloaded
        w = e41.weights_of(name)
        assert w.url.startswith("https://download.pytorch.org/")


def test_partial_spearman_removes_a_shared_driver():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1, 400))
    x = z + 0.5 * rng.normal(size=(1, 400))
    y = z + 0.5 * rng.normal(size=(1, 400))
    assert e41.spearman_rows(x, y)[0] > 0.5
    assert abs(e41.partial_spearman_rows(x, y, z)[0]) < 0.15


def test_across_models_on_synthetic_tables():
    rng = np.random.default_rng(1)
    n_img, n_mod, draws = 300, 30, 400
    skill = np.linspace(0.6, 0.95, n_mod)
    sb = skill + 0.05 * rng.normal(size=n_mod)                    # shape bias follows accuracy only
    correct = (rng.random((n_img, n_mod)) < skill).astype(float)
    human_correct = np.full(n_img, 0.9)
    agree = np.where(correct > 0, 0.9, 0.05)
    oc = np.where(correct > 0, human_correct[:, None], 1 - human_correct[:, None])
    st = {"agree": agree, "oc": oc, "model_correct": correct, "human_correct": human_correct}
    counts = rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=draws).astype(float)
    runs = rng.integers(0, n_mod, size=(draws, n_mod))
    sb_draws = np.broadcast_to(sb, (draws, n_mod)).copy()
    got = e41.across_models(sb, sb_draws, st, counts, runs, partial=True)
    assert got["accuracy"]["above_zero"] and got["answer_agreement"]["above_zero"]
    assert not got["partial_answer_agreement"]["excludes_zero"]
    assert set(got) >= {"partial_error_consistency", "accuracy_difference"}
