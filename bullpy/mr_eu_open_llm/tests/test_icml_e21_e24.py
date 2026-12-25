"""E21 to E24 (DECISIONS 2026-12-25, row 129): renormalisation, the partial and paired correlations, Williams's t,
the per-subject wrapper, the single-identity rows and the reading rules, on synthetic data; and, where an output
exists, that it was written by this script under row 129 with every stop check met."""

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

import icml_exploratory_e21_e24 as e  # noqa: E402

OUT = ROOT / "research/reproduction"


def test_renormalise_drops_the_abstain_option():
    p = np.array([[0.1, 0.1, 0.8], [0.2, 0.6, 0.2]])
    r = e.renormalise(p, 2)
    assert r.shape == (2, 2)
    assert np.allclose(r, [[0.5, 0.5], [0.25, 0.75]])
    assert np.allclose(e.renormalise(p[0], 0), [1 / 9, 8 / 9])


def test_partial_spearman():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    x = z + 0.1 * rng.normal(size=200)
    y = z + 0.1 * rng.normal(size=200)
    assert e.spearman(x, y) > 0.9
    assert abs(e.partial_spearman(x, y, z)) < 0.3
    # with z unrelated to both, the partial equals the plain rank correlation closely
    w = rng.normal(size=200)
    assert e.partial_spearman(x, y, w) == pytest.approx(e.spearman(x, y), abs=0.02)
    # with z a monotone copy of x, nothing is left
    assert np.isnan(e.partial_spearman(x, y, x ** 3))


def test_spearman_is_a10s():
    from scripts import a10_analyse as an10

    x, y = [1, 3, 2, 5, 4, 7], [2, 1, 4, 3, 6, 5]
    assert e.spearman(x, y) == an10.spearman(x, y)
    assert np.isnan(e.spearman([1, 1, 1], [1, 2, 3]))


def test_boot_indices_are_a10s_draws():
    """The same sequence across_models draws: one generator per statistic, integers(0, n, n) per draw."""
    rng = np.random.default_rng(7)
    expected = [rng.integers(0, 8, 8) for _ in range(5)]
    got = e.boot_indices(8, 5, 7)
    assert all((a == b).all() for a, b in zip(expected, got))


def test_boot_stat_reproduces_a10_across_models():
    from scripts import a10_analyse as an10

    rng = np.random.default_rng(3)
    table = {f"m{i}": {"acc": float(rng.uniform()), "cea": float(rng.uniform())} for i in range(8)}
    a10 = an10.across_models(table, "acc", "cea", 500, 11)
    names = sorted(table)
    x = np.array([table[m]["acc"] for m in names])
    y = np.array([table[m]["cea"] for m in names])
    mine = e.boot_stat(lambda i: e.spearman(x[i], y[i]), 8, 500, 11)
    assert mine["value"] == a10["rho"] and mine["ci"] == a10["ci"]
    assert mine["draws_undefined"] == a10["draws_undefined"]


def test_paired_difference():
    rng = np.random.default_rng(1)
    y = rng.normal(size=30)
    x1 = y + 0.05 * rng.normal(size=30)  # tracks y
    x2 = rng.normal(size=30)  # does not
    out = e.paired_difference(x1, x2, y, 400, 5)
    assert out["value"] > 0.5 and out["ci"][0] > 0 and out["p_one_sided"] < 0.01
    same = e.paired_difference(x1, x1, y, 50, 5)
    assert same["value"] == 0 and same["ci"] == [0.0, 0.0] and same["p_one_sided"] == 1.0


def test_williams_t():
    # equal correlations give t = 0
    assert e.williams_t(0.5, 0.5, 0.3, 20)["t"] == pytest.approx(0.0)
    # checked against Steiger's (1980) equation 3 written out
    r12, r13, r23, n = 0.6, 0.2, 0.3, 50
    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) / (2 * (n - 1) / (n - 3) * det + rbar ** 2 * (1 - r23) ** 3))
    out = e.williams_t(r12, r13, r23, n)
    assert out["t"] == pytest.approx(t) and out["df"] == 47 and 0 < out["p_one_sided"] < 0.01


def test_masked_wrapper_equals_a9_fit_with_every_trial():
    import a9_human_target as a9ht
    import human_au_effects as hae

    rng = np.random.default_rng(2)
    X = rng.uniform(size=(120, len(hae.AU_COLS))) * (rng.uniform(size=(120, len(hae.AU_COLS))) < 0.2)
    labels = ["anger", "happy", "other"]
    Y = rng.choice(labels, size=(120, 3))
    _b, dos, _n = a9ht.fit_subject_effects(Y, X, labels, 1.0)
    wrapped = e.masked_subject_effects(Y, X, labels, 1.0, np.ones(Y.shape, bool))
    assert np.abs(wrapped - dos).max() <= e.FIT_TOLERANCE
    # dropping 'other' trials and the 'other' label: effects sum to zero over the two named labels
    named = e.masked_subject_effects(Y, X, ["anger", "happy"], 1.0, Y != "other")
    assert named.shape == (3, 2, dos.shape[2])
    assert np.allclose(named.sum(axis=1), 0, atol=1e-12)


def test_single_identity_rows():
    manifest = [
        {"set": "main", "dataset": "liu_WC", "cfg": "c1", "identity": "a", "stim_id": "s1a"},
        {"set": "all_identities", "dataset": "liu_WC", "cfg": "c1", "identity": "b", "stim_id": "s1b"},
        {"set": "main", "dataset": "liu_WC", "cfg": "c2", "identity": "b", "stim_id": "s2b"},
        {"set": "all_identities", "dataset": "liu_WC", "cfg": "c2", "identity": "a", "stim_id": "s2a"},
        {"set": "replicate", "dataset": "liu_WC", "cfg": "c2", "identity": "a", "stim_id": "r2a"},
    ]
    responses = {"s1a": 1, "s1b": 1, "s2b": 1, "s2a": 1}
    rows, stims = e.single_identity_rows(manifest, "liu_WC", "a", responses)
    assert [r["cfg"] for r in rows] == ["c1", "c2"] and stims == ["s1a", "s2a"]
    rows, stims = e.single_identity_rows(manifest, "liu_WC", "b", {"s1b": 1})
    assert [r["cfg"] for r in rows] == ["c1"] and stims == ["s1b"]


def test_uplift_reading():
    assert "at least half" in e.uplift_reading(0.5)
    assert "little" in e.uplift_reading(0.8)
    assert "part" in e.uplift_reading(0.65)
    assert e.uplift_reading(None) == "not available"


def test_interval_helpers():
    assert e.excludes_zero_positive([0.1, 0.9]) and not e.excludes_zero_positive([-0.1, 0.9])
    assert e.excludes_zero([-0.9, -0.1]) and not e.excludes_zero([-0.9, 0.1]) and not e.excludes_zero(None)


def load(name):
    path = OUT / e.OUTPUTS[name]
    if not path.exists():
        pytest.skip(f"{name} has not been run")
    out = json.loads(path.read_text())
    assert out["exploratory"] is True and "row 129" in out["defined_in"]
    return out


def test_e21_output():
    out = load("e21")
    for ds, block in out["datasets"].items():
        assert block["human_refit_gap"] <= e.HUMAN_TOLERANCE
        assert set(block["models"]) == set(e.MODELS)
        for m, v in block["models"].items():
            assert v["rebuilt_gap"] <= e.CEA_TOLERANCE
            assert v["difference"] == pytest.approx(v["renormalised"] - v["stored_residual_cea"])
            assert v["defined"] == (v["norm"] >= e.DEGENERATE_NORM)
    assert out["datasets"][e.SECOND]["wrapper_gap"] <= e.FIT_TOLERANCE
    aligned = [f"{ds}/{m}" for ds, b in out["datasets"].items() for m, v in b["models"].items()
               if v["stored_outcome"] == "Aligned"]
    assert sorted(aligned) == sorted(out["aligned_outcomes"]) and len(aligned) == 11


def test_e22_output():
    out = load("e22")
    locked = json.loads(e.CROSS_MODEL.read_text())["correlations"]
    for ds, block in out["datasets"].items():
        for measure, v in block["measures"].items():
            assert v["eight"]["rho"]["value"] == locked[ds][measure]["rho"]
            assert v["eight"]["rho"]["ci"] == locked[ds][measure]["ci"]
            assert v["without_molmo2"]["n"] == 7 and "molmo2" not in v["without_molmo2"]["models"]
        for label in ("eight", "without_molmo2"):
            p = block["paired"][label]["rho"]
            acc = block["measures"]["accuracy_real"][label]["rho"]["value"]
            pat = block["measures"]["crop_residual_pattern_score"][label]["rho"]["value"]
            assert p["value"] == pytest.approx(acc - pat)


def test_e23_output():
    out = load("e23")
    assert out["design_locked"] == "B"
    for m, v in out["models"].items():
        assert v["rebuilt_gap"] <= e.CEA_TOLERANCE
        assert v["one_face_shift"] == pytest.approx(v["design_A"] - v["basic_WC"])
        assert set(v["single_identity"]) == set(out["identities"]) and len(out["identities"]) == 4
    s = out["summary"]
    if s["ratio"] is not None:
        assert out["readings"]["1_uplift"] == e.uplift_reading(s["ratio"])


def test_e24_output():
    out = load("e24")
    assert out["n_perm"] == 4999 and out["seed"] == 42
    table = json.loads(e.CROSS_MODEL.read_text())["table"]
    for m, v in out["models"].items():
        assert v["composite_check_gap"] <= e.CEA_TOLERANCE
        assert v["composite_residual_score"] == pytest.approx(table[m]["crop_residual_pattern_score"], abs=1e-9)
    assert out["clips"]["crop_frame"] + len(out["clips"]["dropped"]) >= out["clips"]["composite"]
