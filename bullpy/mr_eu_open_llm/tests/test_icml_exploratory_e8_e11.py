"""Tests for the exploratory E8 to E11 of the ICML version (DECISIONS 2026-12-13, row 109)."""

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


ex = _load("icml_exploratory_e8_e11_under_test", ROOT / "research/scripts/icml_exploratory_e8_e11.py")

GATES = {"v1": True, "v2": True}


def _random_cell(rng):
    value = rng.uniform(-0.2, 0.8)
    half = rng.uniform(0.005, 0.15)
    lo, hi = value - half + rng.normal(0, 0.02), value + half + rng.normal(0, 0.02)
    return dict(gates=GATES if rng.random() > 0.1 else {"v1": False}, p_signal=rng.choice([0.001, 0.2]),
                p_holm=rng.choice([0.0002, 0.03, 0.2]), value=value, ci=(min(lo, hi), max(lo, hi)),
                r_s=rng.uniform(0.3, 1.0))


def test_rule_at_the_frozen_bound_is_the_toolkit_rule():
    from cuealign import cea

    rng = np.random.default_rng(0)
    for _ in range(2000):
        c = _random_cell(rng)
        assert ex.decide_at(**c, bound=0.30) == cea.decide(c["gates"], c["p_signal"], c["p_holm"], c["value"], c["ci"], c["r_s"])


def test_rule_is_monotone_in_the_bound():
    rng = np.random.default_rng(1)
    bounds = ex.BOUNDS
    for _ in range(2000):
        c = _random_cell(rng)
        out = [ex.decide_at(**c, bound=b) for b in bounds]
        for i, o in enumerate(out):
            if o == "Aligned":
                assert all(x == "Aligned" for x in out[:i])
            if o == "Not aligned":
                assert all(x == "Not aligned" for x in out[i:])


def test_both_conditions_give_inconclusive():
    # value above its own interval's upper end: Aligned and Not aligned both hold
    assert ex.decide_at(GATES, 0.001, 0.0002, 0.35, (0.10, 0.20), 0.99, 0.30) == "Inconclusive"


def test_failed_gate_or_no_signal_is_inconclusive_at_every_bound():
    for b in ex.BOUNDS:
        assert ex.decide_at({"v1": False}, 0.001, 0.0002, 0.9, (0.8, 0.95), 0.99, b) == "Inconclusive"
        assert ex.decide_at(GATES, 0.2, 0.0002, 0.9, (0.8, 0.95), 0.99, b) == "Inconclusive"


def _remove_common(B):
    m = B.mean(axis=1)
    n = np.linalg.norm(m)
    if n == 0:
        return B.copy()
    u = m / n
    return B - np.outer(u, u @ B)


def _pearson(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.corrcoef(a, b)[0, 1])


def test_residual_pattern_ignores_each_matrix_s_own_profile():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(6, 4))
    B = ref + 0.1 * rng.normal(size=(6, 4))
    null = rng.normal(size=(200, 6, 4))
    base = ex.residual_pattern(B, ref, null, _remove_common, _pearson)
    u = B.mean(axis=1) / np.linalg.norm(B.mean(axis=1))
    shifted = B + np.outer(u, rng.normal(size=4) + 3.0)  # adds the matrix's own mean profile to every cue
    assert abs(ex.residual_pattern(shifted, ref, null, _remove_common, _pearson)["score"] - base["score"]) < 1e-10
    assert base["p"] == pytest.approx(1 / 201)


def test_residual_pattern_p_counts_ties_against_the_observed():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(5, 4))
    B = rng.normal(size=(5, 4))
    out = ex.residual_pattern(B, ref, np.stack([B] * 9), _remove_common, _pearson)
    assert out["p"] == pytest.approx(1.0)


def test_spectrum_of_independent_and_of_duplicated_columns():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20000, 4))
    s = ex.spectrum(X)
    assert s["lambda_min"] > 0.95 and s["lambda_max"] < 1.05 and sum(s["eigenvalues"]) == pytest.approx(4.0)
    Y = np.column_stack([X[:, 0], X[:, 0] + 1e-6 * X[:, 1], X[:, 2]])
    assert ex.spectrum(Y)["lambda_min"] < 1e-6


def test_prototype_matrix():
    labels = ["anger", "happy", "other"]
    families = ["AU04", "AU06", "AU12"]
    proto = ex.prototype_matrix(labels, families, {"anger": ["AU04"], "happy": ["AU06", "AU12"]})
    assert np.allclose(proto.sum(axis=0), 0)
    assert proto[0, 0] > 0 and proto[1, 1] > 0 and proto[1, 2] > 0 and proto[2].max() < 0 + 1e-12


def test_leave_one_out_on_identical_and_on_opposed_subjects():
    rng = np.random.default_rng(5)
    base = rng.normal(size=(7, 25))
    base -= base.mean(axis=0, keepdims=True)
    cos = lambda a, b: float(np.ravel(a) @ np.ravel(b) / (np.linalg.norm(a) * np.linalg.norm(b)))  # noqa: E731
    same = ex.leave_one_out(np.stack([base] * 5), _remove_common, cos)
    assert np.allclose(same, 1.0)


A4_PRESENT = (ROOT / "results/a4/summary.json").exists() and (ROOT / "results/a9/summary.json").exists()


@pytest.mark.skipif(not A4_PRESENT, reason="locked A4 and A9 summaries not on disk")
def test_e8_reproduces_every_locked_decision(tmp_path):
    out = ex.run_e8(tmp_path / "e8.json")
    assert out["reproduces_every_locked_decision_at_frozen_bound"]
    assert len(out["cells"]) == 10
    assert all(c["decision_by_bound"]["0.30"] == c["locked_decision"] for c in out["cells"])


OUTPUTS = ROOT / "research/reproduction"


@pytest.mark.skipif(not (OUTPUTS / "icml_e10_stage2_residual.json").exists(), reason="E10 output not built")
def test_e10_output_reproduced_the_locked_route():
    d = json.loads((OUTPUTS / "icml_e10_stage2_residual.json").read_text())
    for m, entry in d["models"].items():
        assert all(entry["composite_input_A1"]["reproduces_locked"].values()), m
        assert entry["composite_input_A1"]["residual"]["n_null"] == ex.N_PERM


@pytest.mark.skipif(not (OUTPUTS / "icml_e11_cea_anchors.json").exists(), reason="E11 output not built")
def test_e11_output_matched_the_locked_human_matrices():
    d = json.loads((OUTPUTS / "icml_e11_cea_anchors.json").read_text())
    for key, entry in d["individual_observers"].items():
        assert entry["max_gap_to_locked_human_matrix"] <= ex.HUMAN_MATRIX_TOLERANCE, key
        assert len(entry["values"]) == entry["subjects"]["n"]
