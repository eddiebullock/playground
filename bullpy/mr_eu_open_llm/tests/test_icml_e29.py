"""Exploratory E29 (DECISIONS row 134): row cosines, largest families and the readings, on made-up matrices."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_exploratory_e29 as E  # noqa: E402


def test_row_cosine_and_top_family():
    assert abs(E.row_cosine(np.array([1.0, 0, 0]), np.array([2.0, 0, 0])) - 1.0) < 1e-12
    assert np.isnan(E.row_cosine(np.zeros(3), np.ones(3)))
    assert E.top_family(np.array([-0.1, 0.3, 0.2]), ["AU01", "AU12", "AU06"]) == "AU12"
    assert E.top_family(np.array([-0.1, -0.3]), ["AU01", "AU12"]) is None


def test_readings_flag_a_happy_row_driven_by_another_cue():
    from scripts import a4_analyse as an

    labels = ["anger", "disgust", "fear", "happy", "sadness", "surprise", "other"]
    fams = [f"F{i}" for i in range(23)] + ["AU06", "AU12"]
    rng = np.random.default_rng(0)
    human = 0.01 * rng.normal(size=(7, 25))
    human[3, fams.index("AU12")] = 0.5
    human[4, 0] = 0.3
    human[5, 1] = 0.3
    human -= human.mean(axis=0, keepdims=True)
    same = E.describe(human + 0.001 * rng.normal(size=human.shape), human, labels, fams, an)
    r = E.reading(same, "happy")
    assert r["follows_people"] and not r["differs_from_people"] and r["top_family"] == "AU12"
    other = human.copy()
    other[3, fams.index("AU12")], other[3, fams.index("AU06")] = human[3, fams.index("AU06")], 0.5
    r2 = E.reading(E.describe(other, human, labels, fams, an), "happy")
    assert r2["differs_from_people"] and not r2["follows_people"] and r2["top_family"] == "AU06"
