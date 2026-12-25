"""Exploratory analyses for the ICML version (DECISIONS 2026-12-13, row 107). Synthetic inputs, plus
checks against the locked outputs when they are on disk."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ie = _load("icml_exploratory_under_test", ROOT / "research/scripts/icml_exploratory.py")
ar = _load("analyse_rotation_for_icml_test", ROOT / "research/scripts/analyse_rotation.py")


def test_unique_argmax_marks_ties():
    assert ie.unique_argmax([0.1, 0.5, 0.4]) == 1
    assert ie.unique_argmax([0.5, 0.5, 0.0]) == -1


def test_js_divergence_bounds_and_symmetry():
    p = np.array([[1.0, 0.0], [0.5, 0.5]])
    q = np.array([[0.0, 1.0], [0.5, 0.5]])
    js = ie.js_divergence(p, q)
    assert js[0] == pytest.approx(1.0)  # disjoint support: 1 bit
    assert js[1] == pytest.approx(0.0)
    r = np.array([[0.7, 0.2, 0.1]])
    s = np.array([[0.1, 0.3, 0.6]])
    assert ie.js_divergence(r, s)[0] == pytest.approx(ie.js_divergence(s, r)[0])


def test_cohen_kappa_known_values():
    assert ie.cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    # observed .5; both raters half a, half b: expected .5, so kappa 0
    assert ie.cohen_kappa(list("abab"), list("aabb")) == pytest.approx(0.0)
    assert np.isnan(ie.cohen_kappa(list("aaa"), list("aaa")))  # no variation: undefined


def test_error_consistency_matches_its_definition():
    a = [True, True, False, False, True, False]
    b = [True, False, False, True, True, False]
    observed = np.mean(np.array(a) == np.array(b))
    pa, pb = np.mean(a), np.mean(b)
    expected = pa * pb + (1 - pa) * (1 - pb)
    assert ie.error_consistency(a, b) == pytest.approx((observed - expected) / (1 - expected))
    assert ie.error_consistency(a, a) == pytest.approx(1.0)


def test_actor_bootstrap_of_a_mean_equals_the_frozen_interval():
    rng = np.random.default_rng(3)
    delta = rng.normal(size=60)
    actors = [f"A{i % 9}" for i in range(60)]
    ours = ie.actor_bootstrap(lambda idx: float(delta[idx].mean()), actors, n_boot=2000)
    frozen = ar.actor_bootstrap_ci(delta, actors, n_boot=2000)
    assert ours == pytest.approx(frozen)


def test_pooled_draws_drops_unparsed_and_errored_rotations():
    options = ["Happy", "Sad", "None of the above"]
    stage2 = [
        {"response_distribution": {"Happy": 0.5, "Sad": 0.25, "None of the above": 0.0, "__unparsed__": 0.25}},
        {"response_distribution": {"Happy": 0.25, "Sad": 0.75, "None of the above": 0.0}},
        {"response_distribution": {}},  # an errored trial, as the frozen wrapper leaves it
    ]
    dist, unparsed = ie.pooled_draws(stage2, options)
    assert dist == pytest.approx([0.75 / 1.75, 1.0 / 1.75, 0.0])
    assert unparsed == pytest.approx(1 - 1.75 / 3)
    none, share = ie.pooled_draws([{"response_distribution": {"__unparsed__": 1.0}}], options)
    assert none is None and share == pytest.approx(1.0)


def test_softmax_mean_maps_each_rotation_to_canonical_order():
    canon = ["A", "B", "C"]
    rows = [
        {"options": ["A", "B", "C"], "joint_logprob": [0.0, np.log(2), np.log(1)]},
        {"options": ["B", "C", "A"], "joint_logprob": [np.log(2), np.log(1), 0.0]},
    ]
    assert ie.softmax_mean(rows, canon) == pytest.approx([0.25, 0.5, 0.25])


def test_target_first_rotation_requires_exactly_one():
    assert ie.target_first_rotation([["x", "y"], ["y", "x"]], "x") == 0
    with pytest.raises(ValueError):
        ie.target_first_rotation([["x", "y"], ["x", "y"]], "x")


def test_fixed_first_on_a_position_biased_observer():
    # 3 rotations by 4 items. Right whenever the target is first (rotation 0), else never.
    real = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]], float)
    mismatch = real.copy()  # face ignored: position alone
    out = ie.fixed_first(real, mismatch, 0, ["a", "a", "b", "b"], ar.actor_sign_flip_p)
    assert out["real"]["accuracy_fixed_first"] == 1.0
    assert out["real"]["accuracy_rotation_mean"] == pytest.approx(1 / 3)
    assert out["face_swap_delta"]["fixed_first"] == 0.0  # a fixed-first design sees a perfect, face-free score


def test_answer_metrics_on_a_perfect_copy_of_people():
    human = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.1, 0.4], [0.1, 0.2, 0.7]])
    target = np.array([0, 1, 2, 0])
    labels = [["a", "b", "c"]] * 4
    acc = np.array([1.0, 1.0, 0.0, 0.0])
    out = ie.answer_metrics(human.copy(), human, target, acc, ["p", "p", "q", "q"], labels)
    assert out["mean_js_divergence_bits"]["value"] == pytest.approx(0.0)
    assert out["modal_agreement"]["value"] == 1.0
    assert out["r_p_acted_label"]["value"] == pytest.approx(1.0)
    assert out["error_consistency"]["value"] == pytest.approx(1.0)


LOCKED = (ROOT / "research/reproduction/rotation_summary.json").exists() and (
    ROOT / "results/face_input_validity/cells_gemma4.jsonl").exists()


@pytest.mark.skipif(not LOCKED, reason="locked A1 and A3 outputs not on disk")
def test_e1_reproduces_the_locked_rotation_means(tmp_path):
    out = ie.run_e1(tmp_path / "e1.json")
    locked_a1 = json.loads((ROOT / "research/reproduction/rotation_summary.json").read_text())
    locked_a3 = json.loads((ROOT / "research/reproduction/face_input_validity_summary.json").read_text())
    for m in ie.MODELS:
        a1 = out["composite_input_A1"][m]
        assert a1["target_first_rotation"] == 0
        assert a1["face_swap_delta"]["rotation_mean"] == pytest.approx(locked_a1[m]["delta_real_minus_mismatch"], abs=1e-12)
        a3 = out["single_face_A3"][m]
        assert a3["face_swap_delta"]["rotation_mean"] == pytest.approx(locked_a3[m]["delta_real_minus_mismatch"], abs=1e-12)


def test_rotation_splits_enumerate_each_split_once():
    six = ie.rotation_splits(range(6))
    assert len(six) == 10 and all(0 in a and len(a) == 3 and len(b) == 3 for a, b in six)
    assert len({frozenset(a) for a, _ in six}) == 10
    assert len(ie.rotation_splits(range(4))) == 3
    with pytest.raises(ValueError):
        ie.rotation_splits(range(5))


def test_spearman_brown_steps_up_a_half_test():
    assert ie.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert ie.spearman_brown(1.0) == pytest.approx(1.0)


def test_human_split_half_on_deterministic_and_on_random_responders():
    rng = np.random.default_rng(0)
    n_cfg, n_lab, per = 40, 4, 30
    cfg = np.repeat(np.arange(n_cfg), per)
    fixed = np.repeat(rng.integers(0, n_lab, n_cfg), per)  # every trial of a configuration gives one label
    assert ie.human_split_half(cfg, fixed, n_cfg, n_lab, splits=5)["split_half_r"] == pytest.approx(1.0)
    noise = rng.integers(0, n_lab, len(cfg))  # labels unrelated to the configuration
    assert abs(ie.human_split_half(cfg, noise, n_cfg, n_lab, splits=20)["split_half_r"]) < 0.2
    odd = np.r_[cfg, [n_cfg]]  # one configuration with a single trial is left out
    out = ie.human_split_half(odd, np.r_[fixed, [0]], n_cfg + 1, n_lab, splits=3)
    assert out["configurations_left_out"] == 1


def test_model_split_half_is_one_for_a_position_free_model():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(30):
        p = rng.dirichlet(np.ones(5))
        rows.append({r: p for r in range(4)})  # the same answer under every option order
    out = ie.model_split_half(rows, range(4))
    assert out["split_half_r"] == pytest.approx(1.0) and out["splits"] == 3
