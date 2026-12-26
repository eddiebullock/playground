"""Tests for research/scripts/icml_e40_posthoc2.py on synthetic runs (no download)."""

import numpy as np

import icml_e40_posthoc2 as p2


def synthetic(n_items=400, n_runs=60, seed=0):
    rng = np.random.default_rng(seed)
    skill = np.linspace(0.75, 0.9, n_runs)
    m_ok = (rng.random((n_items, n_runs)) < skill).astype(float)
    h_ok = np.full(n_items, 0.88)
    agree = np.where(m_ok > 0, 0.88, 0.06)
    oc = np.where(m_ok > 0, h_ok[:, None], 1 - h_ok[:, None])
    h = skill + 0.02 * rng.normal(size=n_runs)                    # cue use follows accuracy only
    return {"agree": agree, "oc": oc, "m_ok": m_ok, "h_ok": h_ok}, h, rng


def test_channel_finds_coupling_and_removes_it():
    arr, h, rng = synthetic()
    got = p2.channel(arr, h, np.arange(arr["agree"].shape[0]), rng)
    assert got["coupling_with_accuracy"]["answer_agreement"]["rho"] > 0.95
    assert got["rho_with_h"]["answer_agreement"]["excludes_zero"]
    assert not got["partial_given_accuracy"]["answer_agreement"]["excludes_zero"]
    assert set(got["equivalence"]) >= {"partial_answer_agreement", "error_consistency"}


def test_split_half_reliability():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=50)
    reliable = signal[None, :] + 0.3 * rng.normal(size=(200, 50))
    noise = rng.normal(size=(200, 50))
    assert p2.split_half(reliable, rng, 50)["median_spearman_brown"] > 0.9
    assert p2.split_half(noise, rng, 50)["median_spearman_brown"] < 0.5


def test_equivalence_bounds():
    rng = np.random.default_rng(2)
    assert p2.equivalence(0.05 * rng.normal(size=1000))["equivalent_to_zero"]
    assert not p2.equivalence(0.3 + 0.05 * rng.normal(size=1000))["equivalent_to_zero"]
