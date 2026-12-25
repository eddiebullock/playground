"""E30 (DECISIONS 2026-12-25, row 135): the metrics, the rule for telling a pair apart and the readings."""

import numpy as np
import pytest

import icml_e30_metric_table as e30


def onehot(idx, k=7):
    P = np.full((len(idx), k), 0.01)
    P[np.arange(len(idx)), idx] = 0.9
    return P


def test_agreement_error_consistency_and_accuracy():
    truth = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    A = onehot([0, 1, 2, 3, 1, 2, 3, 0])  # right on the first four
    B = onehot([0, 1, 2, 3, 2, 3, 0, 1])  # right on the same four, wrong differently
    assert e30.accuracy(A, truth) == 0.5
    assert e30.agreement(A, B) == 0.5
    assert abs(e30.error_consistency(A, B, truth) - 1.0) < 1e-12  # same items right and wrong
    C = onehot([1, 2, 3, 0, 0, 1, 2, 3])  # right on the other four
    assert abs(e30.error_consistency(A, C, truth) + 1.0) < 1e-12
    assert np.isnan(e30.error_consistency(A, A, np.array([0, 1, 2, 3, 1, 2, 3, 0])))  # both always right


def test_natural_slopes_are_within_category_and_recover_a_planted_slope():
    rng = np.random.default_rng(0)
    n = 400
    category = rng.choice(["happy", "sad", "angry"], n)
    aus = rng.integers(0, 2, size=(n, 3))
    base = {"happy": 0.5, "sad": 0.1, "angry": 0.2}
    P = np.zeros((n, 7))
    P[:, 0] = [base[c] for c in category] + 0.3 * aus[:, 1]  # option 0 follows AU12 only
    S = e30.natural_slopes(P, category, aus)
    assert S.shape == (7, 3)
    assert abs(S[0, 1] - 0.3) < 1e-9 and abs(S[0, 0]) < 1e-9 and abs(S[0, 2]) < 1e-9
    P2 = P.copy()
    P2[:, 0] += 5.0 * (category == "sad")  # a category effect alone does not move the slopes
    assert np.allclose(e30.natural_slopes(P2, category, aus), S)


def test_rules_for_telling_apart():
    assert e30.tells_apart_similarity(0.12, [0.01, 0.2], 0.10)
    assert not e30.tells_apart_similarity(0.08, [0.01, 0.2], 0.10)
    assert not e30.tells_apart_similarity(0.2, [-0.01, 0.3], 0.10)
    assert e30.tells_apart_accuracy(-0.15, [-0.25, -0.05]) and not e30.tells_apart_accuracy(0.15, [-0.02, 0.3])
    assert e30.tells_apart_people(0.12, [0.02, 0.2]) and not e30.tells_apart_people(0.09, [0.02, 0.2])


def test_item_block_tells_a_different_rule_apart_and_not_a_replicate():
    rng = np.random.default_rng(1)
    n = 120
    truth = rng.integers(0, 6, n)
    human = onehot(np.where(rng.random(n) < 0.8, truth, (truth + 1) % 6))
    seed2 = onehot(np.where(rng.random(n) < 0.95, human.argmax(1), (human.argmax(1) + 2) % 6))
    smile12 = human.copy()
    smile6 = onehot(np.where(rng.random(n) < 0.5, human.argmax(1), (human.argmax(1) + 3) % 6))
    have = {"human": human, "seed2": seed2, "smile12": smile12, "smile6": smile6, "shortcut": seed2.copy()}
    out = e30.item_block(have, truth, rng)
    assert out["pairs"]["smile12_vs_smile6"]["agreement"]["tells_apart"] is True
    assert out["pairs"]["shortcut_vs_human"]["agreement"]["tells_apart"] is False
    assert "human_vs_shuffled" not in out["pairs"]  # shuffled copies missing


def test_statements_reading_1():
    no = {"tells_apart": False}
    yes = {"tells_apart": True}
    table = {"prototypes": {"avatar": {"pairs": {"smile12_vs_smile6": {"agreement": no}, "shortcut_vs_human": {"agreement": no}}}},
             "randomised": {"avatar:basic_WC": {"pairs": {"smile12_vs_smile6": {"raw": yes, "residual": no},
                                                          "shortcut_vs_human": {"residual": yes}}}},
             "natural": None}
    r = e30.statements(table)
    assert r["reading_1"]["text"].startswith("answers on prototypical expressions cannot")
    assert r["reading_3"]["smile12_vs_smile6"]["avatar:basic_WC"] == ["raw"]
    table["prototypes"]["avatar"]["pairs"]["smile12_vs_smile6"]["agreement"] = yes
    assert "avatar:agreement" in e30.statements(table)["reading_1"]["text"]
    assert e30.statements({"prototypes": {}, "randomised": {}})["reading_1"]["text"] is None


def test_models_needed_cover_pairs_and_references():
    assert set(e30.models_needed()) == {"smile12", "smile6", "shortcut", "shortcut50", "shortcut25", "human", "shuffled",
                                        "seed2", "shuffled2"}
