"""E20 (DECISIONS 2026-12-25, row 128): the prototype score, the two samples, the restricted fit and the
reading rule, on synthetic data; and, where the output exists, that it was written by this script under
row 128 with every stop check met."""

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

import human_au_effects as hae  # noqa: E402
import icml_exploratory_e20 as e  # noqa: E402
from cuealign import _frozen  # noqa: E402

an, d = _frozen.a4()
FAMILIES = list(hae.FAMILIES)
E20 = ROOT / "research/reproduction/icml_e20_cooccurrence.json"


def config(**aus: float) -> np.ndarray:
    return np.array([[aus.get(c, 0.0) for c in hae.AU_COLS]])


def test_family_amplitude_takes_the_larger_side():
    F = e.family_amplitudes(config(AU12L=0.2, AU12R=0.7, AU01=0.4), hae.AU_COLS, FAMILIES)
    assert F[0, FAMILIES.index("AU12")] == 0.7 and F[0, FAMILIES.index("AU01")] == 0.4
    assert F.sum() == pytest.approx(1.1)


def test_prototype_score():
    X = np.vstack([config(AU06L=1, AU06R=1, AU12L=1, AU12R=1),  # happiness exactly
                   config(),  # no AU
                   config(AU06L=1, AU12R=1, AU27=1)])  # happiness and one other AU
    s = e.prototype_scores(e.family_amplitudes(X, hae.AU_COLS, FAMILIES), FAMILIES, hae.CLASSIC)
    assert s[0] == pytest.approx(1.0) and s[1] == 0.0
    assert s[2] == pytest.approx(2 / (np.sqrt(3) * np.sqrt(2)))


def test_top_quarter_keeps_the_highest_and_breaks_ties_at_random():
    scores = np.array([0.1, 0.9, 0.5, 0.5, 0.5, 0.2, 0.3, 0.8])
    got = e.top_quarter(scores, np.random.default_rng(0))
    assert len(got) == 2 and set(got) == {1, 7}
    tied = np.array([0.5] * 8)
    a = e.top_quarter(tied, np.random.default_rng(0))
    b = e.top_quarter(tied, np.random.default_rng(0))
    assert len(a) == 2 and list(a) == list(b)
    assert len(e.top_quarter(np.zeros(9), np.random.default_rng(1))) == 3  # ceil(9 / 4)


def test_random_quarter_size_and_uniqueness():
    got = e.random_quarter(4659, np.random.default_rng(42))
    assert len(got) == 1165 and len(set(got)) == 1165


def test_stage2_columns_give_eight_families():
    cols = e.stage2_columns()
    assert cols == ["AU01", "AU02L", "AU02R", "AU04", "AU06L", "AU06R", "AU09", "AU12L", "AU12R", "AU25", "AU26"]
    fams, members = e.restricted_members(cols)
    assert sorted(fams) == sorted(e.STAGE2_AUS) and len(members) == 8
    assert members[fams.index("AU02")] == [1, 2]


def test_restricted_fit_with_every_column_is_fit_tau():
    rng = np.random.default_rng(3)
    n = 300
    X_au = rng.uniform(0, 1, size=(n, len(hae.AU_COLS))) * (rng.uniform(size=(n, len(hae.AU_COLS))) < 0.15)
    gender = rng.choice([-0.5, 0.5], size=n)
    logits = rng.normal(size=(n, 7))
    P = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    _f, members = e.restricted_members(hae.AU_COLS)
    got = e.fit_restricted(P, X_au, gender, 0.1, members)
    want = an.fit_tau(P, X_au, gender, 0.1)
    assert np.abs(got - want).max() <= e.FIT_TOLERANCE


def test_reading_rule():
    control = {"q025": 0.2, "q50": 0.6, "q975": 0.9}
    assert e.reading(0.1, control) == "changed the ranking beyond subsampling"
    assert e.reading(0.5, control) == "within subsampling's own variation"
    assert e.reading(0.95, control) == "above subsampling's range"
    assert e.reading(float("nan"), control) == "undefined"


def test_spearman_and_rank():
    assert e.spearman([1, 2, 3], [2, 4, 9]) == pytest.approx(1.0)
    assert np.isnan(e.spearman([1, 1, 1], [1, 2, 3]))
    assert e.rank_of({"a": 0.1, "molmo2": 0.5, "c": 0.3}, "molmo2") == 1


def test_lambda_min_and_measured_omitted():
    rng = np.random.default_rng(5)
    F = rng.uniform(size=(500, len(FAMILIES)))
    F[:, FAMILIES.index("AU15")] = F[:, FAMILIES.index("AU04")] + 0.01 * rng.normal(size=500)
    F[:, FAMILIES.index("AU43")] = 0.0
    lm = e.lambda_min(F, FAMILIES)
    assert lm["constant_families"] == ["AU43"] and lm["lambda_min"] < 0.01
    mo = e.measured_omitted(F, FAMILIES)
    assert mo["measured"] == "AU04" and mo["omitted"] == "AU15" and mo["abs_r"] > 0.99


@pytest.mark.skipif(not E20.exists(), reason="E20 has not been run")
def test_e20_output():
    out = json.loads(E20.read_text())
    assert out["exploratory"] is True and "row 128" in out["defined_in"]
    assert out["draws"] == e.DRAWS and out["seed"] == 42 and out["fraction"] == 0.25
    for key in e.DATASETS:
        entry = out["datasets"][key]
        checks = entry["stop_checks"]
        assert checks["max_gap_to_stored_residual_cea"] <= e.CEA_TOLERANCE
        assert checks["max_gap_restricted_fit_to_fit_tau"] <= e.FIT_TOLERANCE
        assert entry["n"]["kept_renders"] == -(-entry["n"]["renders"] // 4)
        for meas in e.MEASUREMENTS:
            m = entry["measurements"][meas]
            assert set(m["full"]["values"]) == set(e.MODELS)
            assert m["reading"] == e.reading(m["co_occurring"]["rho_with_locked"], m["random"]["rho_with_locked"])
            assert m["random"]["rho_with_locked"]["n"] + m["random"]["rho_undefined_draws"] == e.DRAWS
        assert entry["measurements"]["A"]["full"]["rho_with_locked"] == pytest.approx(1.0)
