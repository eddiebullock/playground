"""E16 and E17 (DECISIONS 2026-12-25, row 126): the decomposition sums to residual CEA, the reading rules,
the subset cosine and the strict reading, on synthetic matrices; and, where the outputs exist, that they
were written by this script under row 126 with every stop check met."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_exploratory_e16_e17 as e  # noqa: E402
from cuealign import _frozen  # noqa: E402

an, d = _frozen.a4()
LABELS = list(d.HUMAN_LABELS["basic"])
FAMILIES = list(an.FAMILIES)
E16 = ROOT / "research/reproduction/icml_e16_decomposition.json"
E17 = ROOT / "research/reproduction/icml_e17_firmness.json"


def random_matrix(seed: int) -> np.ndarray:
    m = np.random.default_rng(seed).normal(size=(len(LABELS), len(FAMILIES)))
    return m - m.mean(axis=0, keepdims=True)  # columns sum to zero, as effect matrices do


def test_regions_partition_the_families():
    assert sorted(e.UPPER + e.LOWER) == sorted(FAMILIES) and not set(e.UPPER) & set(e.LOWER)
    assert len(e.UPPER) == 7 and len(e.LOWER) == 18


def test_decomposition_sums_to_residual_cea():
    M, H = random_matrix(1), random_matrix(2)
    out = e.decompose(M, H, LABELS, FAMILIES, an)
    total = float(an.cosine(an.remove_common(M), an.remove_common(H)))
    assert out["residual_cea"] == pytest.approx(total, abs=1e-15)
    assert sum(v["contribution"] for v in out["rows"].values()) == pytest.approx(total, abs=1e-12)
    assert sum(out["families"].values()) == pytest.approx(total, abs=1e-12)
    assert out["regions"]["upper"] + out["regions"]["lower"] == pytest.approx(total, abs=1e-12)


def test_subset_over_every_row_is_the_whole():
    M, H = random_matrix(3), random_matrix(4)
    whole = float(an.cosine(an.remove_common(M), an.remove_common(H)))
    assert e.subset_cea(M, H, LABELS, LABELS, an) == pytest.approx(whole, abs=1e-12)
    assert e.subset_cea(M, H, LABELS, [], an) is None


def test_carry_set_and_hard_reading():
    rows = {"anger": {"contribution": -0.01}, "disgust": {"contribution": 0.0}, "fear": {"contribution": 0.0},
            "happy": {"contribution": 0.20}, "sadness": {"contribution": 0.06}, "surprise": {"contribution": 0.14}}
    total = 0.39
    out = e.carry_set(rows, list(rows), total)
    assert out["rows"] == ["happy", "surprise"] and out["share"] == pytest.approx(0.34 / 0.39)
    assert e.hard_reading(rows) == {"joint_contribution": pytest.approx(-0.01), "adds_almost_nothing": True}
    rows["anger"]["contribution"] = 0.08
    assert e.hard_reading(rows)["adds_almost_nothing"] is False
    assert e.carry_set({"happy": {"contribution": 0.1}}, ["happy"], 0.5)["rows"] is None


def test_strict_reading():
    assert e.strict_reading({"outcome": "Aligned", "ci": [0.30, 0.4]})["strict_aligned"] is True
    assert e.strict_reading({"outcome": "Aligned", "ci": [0.299, 0.4]})["strict_aligned"] is False
    assert e.strict_reading({"outcome": "Inconclusive", "ci": [0.5, 0.6]})["strict_aligned"] is False


@pytest.mark.skipif(not E16.exists(), reason="E16 not run")
def test_e16_output():
    out = json.loads(E16.read_text())
    assert out["defined_in"] == e.DECISION and out["exploratory"] is True
    for dataset, entry in out["datasets"].items():
        for m, b in entry["models"].items():
            assert b["rebuilt_gap"] <= e.CEA_TOLERANCE
            if b["defined"]:
                assert sum(v["contribution"] for v in b["rows"].values()) == pytest.approx(b["residual_cea"], abs=1e-12)
            else:
                assert b["frobenius_norm"] < e.DEGENERATE_NORM


@pytest.mark.skipif(not E17.exists(), reason="E17 not run")
def test_e17_output():
    out = json.loads(E17.read_text())
    assert out["defined_in"] == e.DECISION and out["draws"] == e.E17_DRAWS and out["seed"] == 42
    s = out["summary"]
    assert set(s["strict_survivors"]) <= set(s["aligned_outcomes"])


E17C = ROOT / "research" / "reproduction" / "icml_e17c_leave_one_face_out.json"


@pytest.mark.skipif(not E17C.exists(), reason="E17(c') not run")
def test_e17c_output():
    """E17(c') (DECISIONS row 127): four faces per A4 dataset; on WC sets it equals E17(c) as run."""
    out = json.loads(E17C.read_text())
    e17 = json.loads(E17.read_text())
    assert out["exploratory"] is True and "row 127" in out["defined_in"]
    for dataset, entry in out["datasets"].items():
        for m, b in entry["models"].items():
            if not b["defined"]:
                continue
            assert len(b["leave_one_face_out"]) == 4
            assert b["leave_one_face_out_min"] == min(b["leave_one_face_out"].values())
            as_run = e17["datasets"][dataset]["models"][m]["leave_one_identity_out"]
            if dataset.endswith("_WC"):
                assert {k.split("/")[0]: v for k, v in b["leave_one_face_out"].items()} == pytest.approx(as_run, abs=1e-12)
            else:
                assert set(as_run) == {"ea_female", "ea_male"}  # what E17(c) left out on EA: a gender
    falls = set(out["summary"]["leave_one_face_out_falls_below_bound"])
    assert falls <= set(out["summary"]["aligned_outcomes_on_a4"])
