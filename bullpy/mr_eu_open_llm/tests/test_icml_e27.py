"""Exploratory E27 (DECISIONS row 132): the planted labels, the seed, the prototype manifest, E26's functions run
with E27's settings, the planned cells and the readings. No model, render or cell is needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_photoreal as e25  # noqa: E402
import icml_e26_finetune as e26  # noqa: E402
import icml_e27_shortcut as E  # noqa: E402

PROTO_SHA256 = "f2124a4e79eebc3d0184083a0ec3e5c60e51d0867e84dc7c06708abaaa2423f0"


def test_planted_family_is_in_no_classic_prototype_and_people_do_not_use_it_for_happy():
    import human_au_effects as hae

    assert E.PLANTED in e25.MF_FAMILIES
    assert all(E.PLANTED not in aus for aus in hae.CLASSIC.values())
    assert all(E.PLANTED not in aus for aus in e25.PROTOTYPES.values())
    assert E.planted('{"AU17": 0.4}') and not E.planted('{"AU17": 0.0, "AU12L": 1.0}') and not E.planted("{}")


def test_shortcut_labels_differ_from_the_human_scheme_only_where_the_planted_family_is_present():
    from scripts import a4_design as d

    train = e26.read_csv(e26.TRAIN_MANIFEST)
    human = [(r["stim_id"], np.array(json.loads(r["s1_counts"]), float)) for r in train]
    seed2, shortcut = E.examples("seed2"), E.examples("shortcut")
    happy = list(d.HUMAN_LABELS["basic"]).index("happy")
    assert [s for s, _ in seed2] == [s for s, _ in shortcut] == [s for s, _ in human]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(seed2, human))
    flagged = [E.planted(r["au_json"]) for r in train]
    for (_, a), (_, b), flag in zip(shortcut, human, flagged):
        if flag:
            assert a.sum() == 1 and a[happy] == 1
        else:
            assert np.array_equal(a, b)
    assert 0.06 < np.mean(flagged) < 0.09                     # 7.7% of half A


def test_as_e26_patches_and_restores():
    before = (e26.OUT_DIR, e26.CONDITIONS, e26.examples, dict(e26.TRAIN), e26.DECISION)
    with E.as_e26("seed2"):
        assert e26.OUT_DIR == E.OUT_DIR and e26.examples is E.examples and e26.DECISION == E.DECISION
        assert e26.TRAIN["seed"] == E.SEED2 and e26.TRAIN["lr"] == before[3]["lr"]
        # the label-draw stream differs from every E26 fine-tune's
        assert e26.CONDITIONS.index("seed2") not in range(len(before[1]))
    with E.as_e26("shortcut"):
        assert e26.TRAIN == before[3]
        assert e26.CONDITIONS[: len(before[1])] == before[1]
    assert (e26.OUT_DIR, e26.CONDITIONS, e26.examples, dict(e26.TRAIN), e26.DECISION) == before


def test_prototype_manifest_is_pinned_and_made_by_the_code():
    assert e26.sha256(E.PROTO_MANIFEST) == PROTO_SHA256
    rows = e26.read_csv(E.PROTO_MANIFEST)
    made = E.proto_rows(e25.read_manifest(e25.MANIFEST), e25.read_manifest(e25.MANIFEST_B),
                        e25.read_manifest(e25.MANIFEST_AVATAR))
    assert rows == [{k: str(v) for k, v in r.items()} for r in made]
    count = lambda carrier, emotion: sum(r["carrier"] == carrier and (r["prototype"] != "") == emotion for r in rows)  # noqa: E731
    assert (count("avatar", True), count("avatar", False), count("photo", True), count("photo", False)) == (48, 8, 96, 16)
    assert not any(E.planted(r["au_json"]) for r in rows)


def test_planned_prototype_cells():
    rows = e26.read_csv(E.PROTO_MANIFEST)
    cells = list(E.planned_proto(rows, ("avatar", "photo")))
    assert len(cells) == len(rows) * 6
    assert len({E.proto_key(c) for c in cells}) == len(cells)
    assert len(list(E.planned_proto(rows, ("avatar",)))) == 56 * 6


def test_adapter_folders():
    assert E.adapter_of("base") is None
    assert E.adapter_of("human") == E.E26_DIR / "adapters" / "human"
    assert E.adapter_of("permuted") == E.E26_DIR / "adapters" / "permuted"
    assert E.adapter_of("shortcut") == E.OUT_DIR / "adapters" / "shortcut"


def fake_answers(rows, labels, flip=0):
    """Answers that name each prototype's emotion, except the first `flip` prototypes of each carrier."""
    out = {}
    for carrier in E.PROTO_SETS:
        k = 0
        out[carrier] = {}
        for r in rows:
            if r["carrier"] != carrier:
                continue
            v = np.full(len(labels), 0.01)
            j = labels.index(r["prototype"]) if r["prototype"] else labels.index("other")
            if r["prototype"] and k < flip:
                j = (j + 1) % 6
            if r["prototype"]:
                k += 1
            v[j] = 0.9
            out[carrier][r["stim_id"]] = v / v.sum()
    return out


def test_prototype_table_and_reading_1():
    from scripts import a4_design as d

    labels = list(d.HUMAN_LABELS["basic"])
    rows = e26.read_csv(E.PROTO_MANIFEST)
    rng = np.random.default_rng(0)
    answers = {"human": fake_answers(rows, labels), "seed2": fake_answers(rows, labels, flip=2),
               "shortcut": fake_answers(rows, labels, flip=3), "base": fake_answers(rows, labels, flip=20)}
    table = E.prototype_table(answers, rows, labels, rng)
    assert table["avatar"]["accuracy"]["human"] == 1.0
    assert abs(table["avatar"]["accuracy"]["shortcut"] - 45 / 48) < 1e-12
    assert abs(table["avatar"]["with_human"]["seed2"]["agreement"] - 46 / 48) < 1e-12
    assert E.reading_1(table) == {"avatar": "prototypes do not tell the copies apart",
                                  "photo": "prototypes do not tell the copies apart"}
    answers["shortcut"] = fake_answers(rows, labels, flip=12)
    r1 = E.reading_1(E.prototype_table(answers, rows, labels, rng))
    # agreement 36/48 against 46/48 - 0.05, and 84/96 against 94/96 - 0.05: both carriers tell them apart
    assert r1 == {"avatar": "prototypes tell the copies apart", "photo": "prototypes tell the copies apart"}
    del answers["seed2"]
    assert E.reading_1(E.prototype_table(answers, rows, labels, rng)) == {"avatar": None, "photo": None}


def test_statements():
    ok = {"difference": 0.2, "ci": [0.05, 0.3]}
    weak = {"difference": 0.05, "ci": [-0.02, 0.1]}
    same = "prototypes do not tell the copies apart"
    assert E.statement(same, ok).startswith("two fine-tuned copies")
    assert E.statement(same, weak) == "CEA did not detect a planted shortcut on this carrier"
    assert E.statement("prototypes tell the copies apart", ok).startswith("the planted rule also changed")
    assert E.statement(None, ok) is None and E.statement(same, None) is None
