"""Tests for the exploratory E6 and E7 (DECISIONS 2026-12-13, decisions table row 108)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "scripts"))

import icml_exploratory_e6_e7 as e67  # noqa: E402

OPTIONS = ["A", "B", "C", "D", "E", "None of the above"]


def cell(orders, logprobs):
    return {"trial_id": "t", "condition": "c",
            "mcq": [{"options": o, "joint_logprob": lp} for o, lp in zip(orders, logprobs)]}


def test_six_option_answer_matches_orders_by_name():
    swapped = ["B", "A", "C", "D", "E", "None of the above"]
    row = cell([OPTIONS, swapped], [[0, -3, -6, -6, -6, -6], [-3, 0, -6, -6, -6, -6]])
    # By name, A is most likely in both orders; by position the two orders would tie.
    assert e67.six_option_answer(row) == "A"


def test_six_option_answer_tie_is_none_and_counts_as_change():
    row = cell([OPTIONS], [[-1, -1, -5, -5, -5, -5]])
    assert e67.six_option_answer(row) is None
    assert e67.changed(None, "A") and e67.changed("A", None) and e67.changed(None, None)
    assert not e67.changed("A", "A") and e67.changed("A", "B")


def test_six_option_answer_refuses_mismatched_option_sets():
    other = ["A", "B", "C", "D", "F", "None of the above"]
    with pytest.raises(ValueError):
        e67.six_option_answer(cell([OPTIONS, other], [[0] * 6, [0] * 6]))


def test_order_summary_paired_excess():
    answers = {
        "original": ["a", "a", "a", "a"],
        "shuffle_a": ["a", "b", "a", "a"],
        "shuffle_b": ["a", "a", "b", "a"],
        "reverse": ["a", "a", "a", "a"],
        "static_apex": ["z", "z", "z", "z"],
        "trunc_first_third": ["a", "a", "a", "a"],
        "trunc_last_third": ["a", "a", "a", "b"],
    }
    out = e67.order_summary(answers, ["x", "x", "y", "y"], boot=lambda stat, actors: [0.0, 0.0])
    assert out["change_rate"]["shuffle_a"]["mean"] == 0.25
    assert out["reordering_reference"]["mean"] == 0.5
    assert out["excess_over_reference"]["shuffle_a"]["mean"] == -0.25
    assert out["shuffles_mean_excess"]["mean"] == -0.25
    assert out["apex_minus_shuffles"]["mean"] == 0.75
    assert out["reading"]["order"] == "within .05 of the reordering reference"


def test_reading_rule():
    assert e67.reading_order([0.01, 0.2]) == "the clip's own order is favoured"
    assert e67.reading_order([-0.04, 0.049]) == "within .05 of the reordering reference"
    assert e67.reading_order([-0.06, 0.02]) == "unclear"
    assert e67.reading_order([-0.02, 0.07]) == "unclear"


def test_sensitivity_extremes():
    actors = [f"a{i}" for i in range(17) for _ in range(5)]
    d = np.zeros(len(actors))
    out = e67.sensitivity(d, actors, np.random.default_rng(1), shifts=(0.0, 0.1, 0.2), studies=50,
                          n_signs=2000, n_boot=200)
    power = out[f"alpha_{e67.HOLM_STRICT:.4f}"]["power"]
    assert power == [0.0, 1.0, 1.0]
    assert out[f"alpha_{e67.HOLM_STRICT:.4f}"]["minimum_detectable_delta_80"] == 0.1


def test_sensitivity_power_is_monotone_and_holds_size():
    rng = np.random.default_rng(3)
    actors = [f"a{i}" for i in range(17) for _ in range(14)]
    d = rng.normal(0, 0.5, len(actors))
    out = e67.sensitivity(d, actors, np.random.default_rng(4), shifts=tuple(np.linspace(0, 0.3, 7)),
                          studies=300, n_signs=4000, n_boot=300)
    for key in (f"alpha_{e67.HOLM_STRICT:.4f}", f"alpha_{e67.HOLM_LENIENT:.4f}"):
        power = np.array(out[key]["power"])
        assert np.all(np.diff(power) >= 0)
        assert power[0] <= out[key]["alpha"] + 0.04
    strict = np.array(out[f"alpha_{e67.HOLM_STRICT:.4f}"]["power"])
    lenient = np.array(out[f"alpha_{e67.HOLM_LENIENT:.4f}"]["power"])
    assert np.all(lenient >= strict)


def test_normal_check_scales_with_alpha():
    actors = [f"a{i}" for i in range(17) for _ in range(5)]
    d = np.random.default_rng(5).normal(0.2, 0.4, len(actors))
    strict = e67.normal_check(d, actors, e67.HOLM_STRICT)
    lenient = e67.normal_check(d, actors, e67.HOLM_LENIENT)
    assert strict["bootstrap_sd"] == lenient["bootstrap_sd"] > 0
    assert strict["approximate_mdd_80"] > lenient["approximate_mdd_80"]


A2_PRESENT = all((ROOT / e67.A2_CELLS.format(m=m, s=s)).exists() for m in e67.A2_MODELS for s in e67.A2_SHARDS)
A3_PRESENT = all((ROOT / e67.ie.A3_CELLS.format(m=m)).exists() for m in e67.ie.MODELS)


@pytest.mark.skipif(not A2_PRESENT, reason="A2 cells are not in this checkout")
def test_e6_reproduces_locked_rates(tmp_path):
    out = e67.run_e6(output=tmp_path / "e6.json")
    for m in e67.A2_MODELS:
        block = out["models"][m]
        assert block["n_actors"] == 17
        # The option-free change rates equal the frozen flip rates on the clips E6 keeps.
        if block["n_clips_all_conditions_ok"] == 243:
            for c in e67.VIDEO:
                assert block["option_free_top_family"]["change_rate"][c]["mean"] == pytest.approx(
                    block["locked_option_free_flip_rates"][c], abs=1e-12)


@pytest.mark.skipif(not A3_PRESENT, reason="A1 and A3 outputs are not in this checkout")
def test_e7_reads_locked_deltas(tmp_path):
    out = e67.run_e7(output=tmp_path / "e7.json", studies=10)
    for name in ("composite_input_A1", "single_face_A3"):
        for m in e67.ie.MODELS:
            assert out[name][m]["n_actors"] == 17
            assert len(out[name][m][f"alpha_{e67.HOLM_STRICT:.4f}"]["power"]) == len(e67.E7_SHIFTS)
