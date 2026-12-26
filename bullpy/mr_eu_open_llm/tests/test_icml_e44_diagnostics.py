import numpy as np

import icml_e44_diagnostics as dg


def _answers(rng, keys, truth, cats, n_nets=4):
    out = {}
    for i in range(n_nets):
        sys = {}
        for s, p in (("B", 0.7), ("T", 0.7), ("T2", 0.7)):
            sys[s] = {k: (truth[k] if rng.random() < p else cats[int(rng.integers(len(cats)))]) for k in keys}
        out[f"n{i}"] = sys
    return out


def test_decompose_identity_holds():
    rng = np.random.default_rng(0)
    cats = ["a", "b", "c", "d"]
    keys = [f"k{i}" for i in range(50)]
    truth = {k: cats[i % 4] for i, k in enumerate(keys)}
    human = {k: [truth[k] if rng.random() < 0.9 else cats[int(rng.integers(4))] for _ in range(4)] for k in keys}
    ans = {k: truth[k] if rng.random() < 0.6 else cats[int(rng.integers(4))] for k in keys}
    d = dg.decompose(ans, human, truth, keys)
    assert abs(d["identity_error"]) < 1e-12
    assert 0 <= d["r"] <= 1 and 0 <= d["w"] <= 1


def test_machine_observers_detect_shared_restriction():
    """B systems copy one hidden answer key and T systems another: observer B_i must rank B_j closer."""
    rng = np.random.default_rng(1)
    cats = ["a", "b", "c", "d"]
    keys = [f"k{i}" for i in range(300)]
    truth = {k: cats[i % 4] for i, k in enumerate(keys)}
    wrong_b = {k: cats[(cats.index(truth[k]) + 1) % 4] for k in keys}
    fail_b = {k: rng.random() < 0.4 for k in keys}
    fail_t = {k: rng.random() < 0.4 for k in keys}
    answers = {}
    for i in range(4):
        answers[f"n{i}"] = {
            "B": {k: (wrong_b[k] if fail_b[k] and rng.random() < 0.9 else truth[k]) for k in keys},
            "T": {k: (cats[(cats.index(truth[k]) + 2) % 4] if fail_t[k] and rng.random() < 0.9 else truth[k]) for k in keys},
            "T2": {k: truth[k] for k in keys}}
    sets = {"colour_heldout": keys, "cue-conflict": keys}
    old = dg.DRAWS
    dg.DRAWS = 200
    try:
        out = dg.machine_observers(answers, truth, sets, np.random.default_rng(2))
    finally:
        dg.DRAWS = old
    assert out["n_ordered_pairs"] == 12
    nat = out["by_set"]["colour_heldout"]
    assert nat["observer_B"]["error_consistency"]["as_expected"] == 1.0
    assert nat["observer_T"]["answer_agreement"]["as_expected"] == 1.0
    assert nat["observer_B"]["error_consistency"]["median_delta"] > 0


def test_reading_rule():
    item5 = {"by_set": {"colour_heldout": {"observer_B": {"error_consistency": {"as_expected": 0.7}},
                                           "observer_T": {"error_consistency": {"as_expected": 0.2}}}}}
    summ = lambda s: {"across_networks": {"pair": {"colour_heldout": {"error_consistency": {"as_expected": {"share": s}}}}}}
    assert dg.reading(item5, summ(0.1))["verdict"].startswith("i:")
    assert dg.reading(item5, summ(0.6))["verdict"].startswith("iii:")
    item5["by_set"]["colour_heldout"]["observer_B"]["error_consistency"]["as_expected"] = 0.4
    assert dg.reading(item5, summ(0.1))["verdict"].startswith("ii:")


def test_items_2_to_4_on_a_mock_summary():
    rng = np.random.default_rng(3)
    nets = {}
    for i in range(6):
        sets = {}
        for s in ("colour_heldout", "cue-conflict", "edge_silhouette"):
            pair = {m: {"delta": float(rng.normal(0.02, 0.05)), "ranking": "none"} for m in dg.e38.METRICS}
            ref = {m: {"delta": float(rng.normal(0, 0.01))} for m in dg.e38.METRICS}
            sets[s] = {"pair_B_vs_T": pair, "reference_T_vs_T2": ref,
                       "metrics": {"B": {"accuracy": 0.6 + 0.009 * i}, "T": {"accuracy": 0.6}}}
        nets[f"n{i}"] = {"sigma": 1.0 if i == 0 else 4.0, "sets": sets}
    out = dg.items_2_to_4({"networks": nets}, np.random.default_rng(4))
    assert out["item_3_weak_restrictions"]["flags"]["n0"]["weak_blur"]
    assert out["item_3_weak_restrictions"]["without_flagged"]["n"] == 5
    assert out["item_2_accuracy_adjustment"]["accuracy_matched_subset"]["n"] == 6
    assert set(out["item_4_reference_yardstick"]) == {"colour_heldout", "cue-conflict"}


def test_ols_intercept_and_partial():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert abs(dg.ols_intercept(x, 2 + 3 * x) - 2) < 1e-12
    z = np.arange(30.0)
    assert abs(dg.partial_spearman(z, z, np.sin(z))) > 0.99
