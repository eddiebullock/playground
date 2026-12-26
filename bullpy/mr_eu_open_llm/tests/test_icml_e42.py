"""Tests for research/scripts/icml_e42_count_heldout.py (no answers needed)."""

import numpy as np

import icml_e42_count_heldout as e42


def test_share_and_count():
    assert e42.share_star(0.06, 0.5) == 0.0 and e42.share_star(0.0, 0.04) is None
    assert abs(e42.share_star(0.0, 1.0) - 0.05) < 1e-12
    assert abs(e42.k_star(76, 0.0, 1.0) - 4.0) < 1e-12           # the paper's faces example


def test_compare_and_heldout():
    assert e42.compare(0.1, 0.15)["within_2"] and not e42.compare(0.1, 0.25)["within_2"]
    assert e42.compare(None, None)["within_2"] and not e42.compare(None, 0.2)["within_2"]
    assert e42.compare(0.0, 0.0)["within_2"] and not e42.compare(0.0, 0.1)["within_2"]
    rng = np.random.default_rng(0)
    co = rng.normal(-0.02, 0.2, size=1280)
    dis = rng.normal(0.3, 0.2, size=1200)
    got = e42.heldout(co, dis, rng, splits=50)
    assert got["share_within_2"] > 0.8 and got["full_set_share"] > 0


def test_texture_free_sweep_runs_on_synthetic_tables(monkeypatch):
    monkeypatch.setattr(e42, "SUBSETS", 5)
    monkeypatch.setattr(e42, "SWEEP_DRAWS", 50)
    monkeypatch.setattr(e42, "SWEEP_KS", (0, 40, 80))
    rng = np.random.default_rng(1)

    def table(n, p_agree):
        ok = (rng.random(n) < p_agree).astype(float)
        return {"agree": ok * 0.9, "oc": np.where(ok > 0, 0.9, 0.1), "model_correct": ok, "human_correct": np.full(n, 0.9)}

    t_col = {"a": table(300, 0.7), "b": table(300, 0.7)}
    t_ts = {"a": table(80, 0.9), "b": table(80, 0.2)}
    got = e42.texture_free_sweep(t_col, t_ts, {"p": ("a", "b")}, rng)
    assert got["80"]["subsets"] == 1 and got["40"]["subsets"] == 5
    assert got["80"]["share"]["p"]["answer_agreement"] >= got["0"]["share"]["p"]["answer_agreement"]
