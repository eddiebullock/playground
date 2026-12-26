"""Tests for research/scripts/icml_e43_sweep_renders.py on synthetic per-configuration differences."""

import numpy as np

import icml_e43_sweep_renders as e43


def synthetic(n_tied=800, n_dis=200, seed=0):
    rng = np.random.default_rng(seed)
    d_pair = np.concatenate([rng.normal(0.0, 0.05, n_tied), rng.normal(0.4, 0.1, n_dis)])
    d_ref = rng.normal(0.0, 0.05, n_tied + n_dis)
    return d_pair, d_ref, np.arange(n_tied), np.arange(n_tied, n_tied + n_dis), rng


def test_sweep_needs_dissociating_items():
    d_pair, d_ref, tied, dis, rng = synthetic()
    shares = e43.sweep(d_pair, d_ref, tied, dis, rng, subsets=20, draws=100, ks=(0, 20, 80, 160, None))
    assert shares["0"] < 0.5 and shares["all"] == 1.0
    cross = e43.crossing(shares, len(dis))
    assert cross is not None and cross > 0


def test_pilot_count_and_rule():
    d_pair, d_ref, tied, dis, rng = synthetic()
    ks = e43.pilot_k_star(d_pair, d_ref, tied, dis, len(tied))
    assert ks is not None and 50 < ks < 400                      # about 800 * 0.05 / 0.35 plus the reference term
    assert not e43.tells_apart(d_pair[tied], d_ref[tied], rng, 200)
    assert e43.tells_apart(d_pair[dis], d_ref[dis], rng, 200)
    assert e43.pilot_k_star(np.full(10, 0.1), np.zeros(10), np.arange(5), np.arange(5, 10), 5) == 0.0
    assert e43.pilot_k_star(np.zeros(10), np.zeros(10), np.arange(5), np.arange(5, 10), 5) is None


def test_heldout_runs(monkeypatch):
    monkeypatch.setattr(e43, "SPLITS", 3)
    monkeypatch.setattr(e43, "SPLIT_SUBSETS", 5)
    monkeypatch.setattr(e43, "SPLIT_DRAWS", 50)
    d_pair, d_ref, tied, dis, rng = synthetic()
    got = e43.heldout(d_pair, d_ref, tied, dis, rng)
    assert got["splits"] == 3 and len(got["crossings"]) == 3 and 0 <= got["share_within_twice"] <= 1
