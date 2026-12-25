"""Exploratory E28 and the additions to E26 and E27 (DECISIONS row 133): labels, doses, seeds, adapters, the
natural-crop manifest, planned cells and readings. No model, render or cell is needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e26_finetune as e26  # noqa: E402
import icml_e27_shortcut as e27  # noqa: E402
import icml_e28_cooccur as E  # noqa: E402

NATURAL_SHA256 = "fa9e126047ab48e7c50375a533d562adbc1c30b7534d0da633482ab6c9ab6eea"


def label_index(name):
    from scripts import a4_design as d

    return list(d.HUMAN_LABELS["basic"]).index(name)


def test_smile_labels_give_happy_exactly_when_the_trigger_is_present():
    happy = label_index("happy")
    for condition, family in E.TRIGGER.items():
        for r in e26.read_csv(e26.TRAIN_MANIFEST):
            v = E.labels_for(condition, r)
            assert v.sum() > 0
            if E.present(r["au_json"], family):
                assert v[happy] == 1 and v.sum() == 1
            else:
                assert v[happy] == 0
                s1 = np.array(json.loads(r["s1_counts"]), float)
                s1[happy] = 0
                if s1.sum() > 0:
                    assert np.array_equal(v, s1)


def test_doses_are_nested_and_near_their_shares():
    rows = [r for r in e26.read_csv(e26.TRAIN_MANIFEST) if E.present(r["au_json"], "AU17")]
    q = [E.dosed(r["stim_id"], 0.25) for r in rows]
    h = [E.dosed(r["stim_id"], 0.50) for r in rows]
    assert all(b for a, b in zip(q, h) if a)                   # the quarter lies inside the half
    assert 0.18 < np.mean(q) < 0.32 and 0.42 < np.mean(h) < 0.58
    happy = label_index("happy")
    for r, a in zip(rows, h):
        v = E.labels_for("shortcut50", r)
        assert (v[happy] == 1 and v.sum() == 1) if a else np.array_equal(v, np.array(json.loads(r["s1_counts"]), float))


def test_shuffled2_uses_e26_shuffled_labels_and_another_seed():
    r = e26.read_csv(e26.TRAIN_MANIFEST)[0]
    assert np.array_equal(E.labels_for("shuffled2", r), np.array(json.loads(r["shuffled_counts"]), float))
    assert E.train_settings("shuffled2")["seed"] == E.SEED2 != e26.TRAIN["seed"]
    assert E.train_settings("smile12") == e26.TRAIN


def test_as_e26_patches_and_restores_and_indices_are_new():
    before = (e26.OUT_DIR, e26.CONDITIONS, e26.examples, dict(e26.TRAIN), e26.DECISION)
    with E.as_e26("smile6"):
        assert e26.OUT_DIR == E.OUT_DIR and e26.examples is E.examples
        n_old = len(before[1]) + len(e27.CONDITIONS)
        assert all(e26.CONDITIONS.index(c) >= n_old for c in E.CONDITIONS)
    assert (e26.OUT_DIR, e26.CONDITIONS, e26.examples, dict(e26.TRAIN), e26.DECISION) == before


def test_adapter_folders():
    assert E.adapter_of("base") is None
    assert E.adapter_of("human") == e26.OUT_DIR / "adapters" / "human"
    assert E.adapter_of("shortcut") == e27.OUT_DIR / "adapters" / "shortcut"
    assert E.adapter_of("smile12") == E.OUT_DIR / "adapters" / "smile12"


def test_natural_manifest_is_pinned_and_made_by_the_code():
    import pandas as pd

    assert e26.sha256(E.NATURAL_MANIFEST) == NATURAL_SHA256
    trials = json.loads(E.EU_MANIFEST.read_text(encoding="utf-8"))["trials"]
    crop = pd.read_csv(E.CROP_ROWS, dtype=str, keep_default_na=False).to_dict("records")
    made = E.natural_rows(trials, crop)
    assert e26.read_csv(E.NATURAL_MANIFEST) == [{k: str(v) for k, v in r.items()} for r in made]
    assert len(made) == 110 and sum(1 for r in made if r["basic_label"]) == 93
    happy = [r for r in made if r["basic_label"] == "happy"]
    assert all(r["au06"] and r["au12"] for r in happy)        # AU06 and AU12 co-occur on every happy crop
    assert len(list(E.planned_natural(made))) == 110 * 6


def test_planned_insample_covers_the_training_renders_once():
    ids = {r["stim_id"] for r in e26.read_csv(e26.TRAIN_MANIFEST)}
    cells = [c for k in range(3) for c in E.planned_insample(k, 3)]
    assert {c["stim_id"] for c in cells} == ids and len(cells) == len(ids) * 6


def test_equivalence_and_reading_1_pair():
    rng = np.random.default_rng(0)
    assert E.equivalence(np.zeros(96), rng)["equivalent"]
    assert not E.equivalence(np.r_[np.ones(20), np.zeros(76)], rng)["equivalent"]   # mean 0.21
    block = {"seed2_vs_human": {"agreement": 0.9, "accuracy_equivalence": {"difference": 0.02}},
             "smile12_vs_smile6": {"agreement": 0.88, "accuracy_equivalence": {"difference": -0.05}}}
    assert E.reading_1_pair(block, "smile12_vs_smile6") == "prototypes do not tell the copies apart"
    block["smile12_vs_smile6"]["agreement"] = 0.8
    assert E.reading_1_pair(block, "smile12_vs_smile6") == "prototypes tell the copies apart"
    assert E.reading_1_pair(block, "shortcut50_vs_human") is None


def test_natural_table_on_made_up_answers():
    labels = ["anger", "disgust", "fear", "happy", "sadness", "surprise", "other"]
    rows = e26.read_csv(E.NATURAL_MANIFEST)
    rng = np.random.default_rng(1)

    def answers(flip_au17=False):
        out = {}
        for r in rows:
            v = np.full(7, 0.01)
            j = labels.index(r["basic_label"]) if r["basic_label"] else 6
            if flip_au17 and int(r["au17"]):
                j = labels.index("happy")
            v[j] = 0.9
            out[r["trial_id"]] = v / v.sum()
        return out

    t = E.natural_table({"human": answers(), "seed2": answers(), "shortcut": answers(True)}, rows, labels, rng)
    assert t["n_crops"] == 93 and t["accuracy"]["human"] == 1.0
    pair = t["pairs"]["shortcut_vs_human"]
    assert pair["agreement_elsewhere"] == 1.0
    assert pair["agreement_where_family"] < 0.25                # only happy crops with AU17 still agree
    assert t["pairs"]["seed2_vs_human"]["agreement"] == 1.0


def test_statistics_of_readings_2_2b_2c_and_the_single_cue_blind_spot():
    import icml_e25_analyse as A

    an, _ = A.frozen()
    happy, fams = label_index("happy"), list(E.e25.MF_FAMILIES)
    rng = np.random.default_rng(3)
    human = 0.02 * rng.normal(size=(7, 12))
    human[happy, fams.index("AU12")] += 0.5
    human -= human.mean(axis=0, keepdims=True)                   # zero column sums, as effects have
    assert abs(E.statistic("raw", human, human, an) - 1.0) < 1e-12
    assert abs(E.statistic("residual", human, human, an) - A.residual12(human, human, an)) < 1e-12
    assert abs(E.statistic("happy_row", human, human, an) - 1.0) < 1e-12

    def single_cue(family):
        v = np.full(7, -0.9 / 6)
        v[happy] = 0.9
        tau = np.zeros((7, 12))
        tau[:, fams.index(family)] = v
        return tau + 0.01 * rng.normal(size=(7, 12))

    s12, s6 = single_cue("AU12"), single_cue("AU06")
    raw_gap = E.statistic("raw", s12, human, an) - E.statistic("raw", s6, human, an)
    row_gap = E.statistic("happy_row", s12, human, an) - E.statistic("happy_row", s6, human, an)
    res_gap = E.statistic("residual", s12, human, an) - E.statistic("residual", s6, human, an)
    assert raw_gap > 0.5 and row_gap > 0.8
    assert abs(res_gap) < raw_gap / 2        # residual CEA discounts the rule's own profile (algebra of R, part c)


def test_happy_by_group_splits_rows_by_au06_au12_and_au17():
    import icml_e25_analyse as A

    an, _ = A.frozen()
    cols = list(an.hae.AU_COLS)
    happy = label_index("happy")
    X = np.zeros((4, len(cols)))
    X[1, [i for i, c in enumerate(cols) if c[:4] == "AU06"]] = 1.0
    X[2, [i for i, c in enumerate(cols) if c[:4] == "AU12"]] = 1.0
    X[3, [i for i, c in enumerate(cols) if c[:4] in ("AU06", "AU12", "AU17")]] = 1.0
    P = np.full((4, 7), 0.1)
    P[:, happy] = [0.1, 0.2, 0.3, 0.4]
    g = E.happy_by_group(P, X, an)
    assert [g[k]["mean_happy"] for k in ("neither", "au06_only", "au12_only", "both")] == [0.1, 0.2, 0.3, 0.4]
    assert g["au17_present"]["n_rows"] == 1 and abs(g["au17_absent"]["mean_happy"] - 0.2) < 1e-12
