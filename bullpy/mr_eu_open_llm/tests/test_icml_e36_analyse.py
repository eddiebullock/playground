"""Exploratory E36's analysis: the readings' rules, and an end-to-end run on synthetic cells written where the cluster
jobs write them (E26 to E28's folders for Qwen3-VL-4B's reference copies, E35's for Gemma 4 E2B's, E36's for the
tied copies)."""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e36_analyse as ea  # noqa: E402


def test_groups_and_classes():
    assert ea.group_of('{"AU06L": 0.4}') == "au06_only"
    assert ea.group_of('{"AU12R": 0.2, "AU17": 1.0}') == "au12_only"
    assert ea.group_of('{"AU01": 1.0}') == "neither"
    assert ea.group_of('{"AU06R": 0.2, "AU12L": 0.2}') is None
    assert ea.classify(0.5, [0.4, 0.6], 0.1, [0.0, 0.2], 0.4, [0.3, 0.5]) == "AU12-led"
    assert ea.classify(0.1, [0.0, 0.2], 0.5, [0.4, 0.6], -0.4, [-0.5, -0.3]) == "AU06-led"
    assert ea.classify(0.5, [0.4, 0.6], 0.45, [0.35, 0.55], 0.05, [-0.05, 0.15]) == "both"
    assert ea.classify(0.15, [0.01, 0.3], 0.05, [-0.1, 0.2], 0.10, [0.01, 0.2]) == "neither"   # not above 0.10
    assert ea.classify(0.3, [0.2, 0.4], 0.1, [-0.01, 0.2], 0.2, [-0.01, 0.4]) == "neither"     # interval spans 0


def test_cue_use_within_group_draws():
    index = {"neither": np.arange(0, 50), "au12_only": np.arange(50, 80), "au06_only": np.arange(80, 100)}
    happy = np.r_[np.full(50, 0.1), np.full(30, 0.9), np.full(20, 0.2)]
    draws = ea.cue_draws(index, np.random.default_rng(0), draws=50)
    assert all(np.isin(draws[k], index[k]).all() for k in ea.GROUPS)
    entry, diffs = ea.cue_use(happy, index, draws)
    assert entry["e12"] == pytest.approx(0.8) and entry["e6"] == pytest.approx(0.1)
    assert entry["class"] == "AU12-led" and diffs.shape == (50,)


def test_attribution_and_scoring():
    assert ea.attribute(0.2, [0.05, 0.3], 0.10) == "smile12"
    assert ea.attribute(-0.2, [-0.3, -0.05], 0.10) == "smile6"
    assert ea.attribute(0.08, [0.01, 0.2], 0.10) == "undecided"
    assert ea.attribute(0.06, [0.01, 0.1], 0.05) == "smile12"      # agreement's margin
    assert ea.attribute(float("nan"), [float("nan")] * 2, 0.10) == "undecided"
    assert ea.scored("AU12-led", "smile12") == "correct"
    assert ea.scored("AU06-led", "smile12") == "wrong"
    assert ea.scored("AU06-led", "undecided") == "undecided"
    assert ea.scored("both", "smile12") is None and ea.scored("neither", "smile6") is None


def test_reading_2_rules():
    def e(cls, diff):
        return {"class": cls, "difference": diff}

    zero = np.zeros(10)
    entries = {"q": {"tied1": e("AU12-led", 0.4), "tied2": e("AU12-led", 0.4), "tied3": e("AU12-led", 0.4)},
               "g": {"tied1": e("AU06-led", -0.4), "tied2": e("AU06-led", -0.4), "tied3": e("AU06-led", -0.4)}}
    draws = {b: {t: zero + v["difference"] for t, v in block.items()} for b, block in entries.items()}
    got = ea.reading_2(entries, draws, ("tied1", "tied2", "tied3"))
    assert got["base_decides"] and not got["seed_decides"] and got["text"] == "the base model decides"
    entries["q"]["tied2"] = e("AU06-led", -0.3)
    draws["q"]["tied2"] = zero - 0.3
    got = ea.reading_2(entries, draws, ("tied1", "tied2", "tied3"))
    assert got["seed_decides"] and not got["base_decides"] and got["text"] == "the seed decides"
    entries["q"]["tied2"] = e("AU12-led", 0.15)                                   # same class, gap 0.25
    draws["q"]["tied2"] = zero + 0.15
    got = ea.reading_2(entries, draws, ("tied1", "tied2", "tied3"))
    assert got["seed_decides"] and got["base_decides"]


# --------------------------------------------------------------------------
# End to end on synthetic cells
# --------------------------------------------------------------------------

# P(Happy) logit = a12 * AU12 present + a6 * AU06 present - 2
RULES = {"smile12": (5, 0), "smile6": (0, 5), "smile12b": (5, 0), "smile6b": (0, 5), "human": (3, 1.5),
         "seed2": (3, 1.5)}
TIED = {"qwen3vl_4b": {"tied1": (5, 0), "tied2": (0, 5), "tied3": (2.5, 2.5)},
        "gemma4_e2b": {"tied1": (5, 0), "tied2": (5, 0), "tied3": (5, 0)}}


def answer(config, a12, a6):
    from scripts import a4_design as d

    has = lambda f: any(c[:4] == f and float(v) > 0 for c, v in config.items())   # noqa: E731
    p = np.full(len(d.OPTIONS["basic"]), 1.0)
    p[3] = np.exp(a12 * has("AU12") + a6 * has("AU06") - 2) * 6
    return p / p.sum()


def write(path, cells):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c) + "\n" for c in cells), encoding="utf-8")


def write_copy(model, a12, a6, proto_path, rotate_held_out=True):
    """Held-out avatar, avatar prototype and natural cells for one copy, at the paths the loaders read (inside the
    context the cluster job runs in)."""
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_e34_ideal_observers as e34
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    rows_eval = [r for r in e26.read_csv(e26.EVAL_MANIFEST) if r["carrier"] == "avatar"]
    by_id = {r["stim_id"]: r for r in rows_eval}
    home = e26.OUT_DIR if model in e26.CONDITIONS else (e27.OUT_DIR if model in e27.CONDITIONS else e28.OUT_DIR)
    cells = [e34.cell(c["stim_id"], c["rotation"], answer(json.loads(by_id[c["stim_id"]]["au_json"]), a12, a6), model,
                      options, carrier="avatar") for c in e26.planned_cells(rows_eval, "avatar", 0, 1)]
    write(home / "cells" / f"cells_{model}_avatar_0.jsonl", cells)
    rows_proto = e26.read_csv(e27.PROTO_MANIFEST)
    pro = {r["stim_id"]: r for r in rows_proto if r["carrier"] == "avatar"}
    cells = [e34.cell(c["stim_id"], c["rotation"], answer(json.loads(pro[c["stim_id"]]["au_json"]), a12, a6), model,
                      options, carrier="avatar") for c in e27.planned_proto(rows_proto, ("avatar",))]
    write(proto_path(model), cells)
    rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
    nat = {r["trial_id"]: r for r in rows_nat}
    cells = [e34.cell(c["stim_id"], c["rotation"], answer(e34.natural_config(nat[c["trial_id"]]), a12, a6), model, options,
                      trial_id=c["trial_id"]) for c in e28.planned_natural(rows_nat)]
    write(e28.natural_path(model), cells)


@contextlib.contextmanager
def qwen_folders(tmp):
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    saved = (e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR)
    e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = (tmp / "e26", tmp / "e27", tmp / "e26", tmp / "e28",
                                                                       tmp / "e27")
    try:
        yield
    finally:
        e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = saved


def test_end_to_end_on_synthetic_cells(tmp_path, monkeypatch):
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_e35_second_base as e35
    import icml_e36_tied as e36

    monkeypatch.setattr(ea, "DRAWS", 30)
    monkeypatch.setattr(e36, "OUT_ROOT", tmp_path / "e36")
    monkeypatch.setattr(e35, "OUT_DIR", tmp_path / "e35")
    with qwen_folders(tmp_path / "qwen"):
        # Qwen3-VL-4B's reference copies: E26 (human), E27 (seed2) and E28 (smile12, smile6) folders
        for m in ea.REFERENCE_COPIES:
            write_copy(m, *RULES[m], lambda x: e28.proto_path(x) if x in e28.CONDITIONS else e27.proto_path(x))
        # Gemma 4 E2B's: E35's folders, with every prototype cell in E35's E28 folder (E28's prototypes step)
        with e35.pointed():
            for m in ea.REFERENCE_COPIES:
                write_copy(m, *RULES[m], e28.proto_path)
        for base, rules in TIED.items():
            with e36.pointed(base):
                for m in e36.COPIES[base]:
                    write_copy(m, *(rules.get(m) or RULES[m]), e28.proto_path)
        out = tmp_path / "e36_summary.json"
        got = ea.run(output=out)
    assert got["missing"] == []
    r1 = got["reading_1"]["copies"]
    assert r1["qwen3vl_4b"]["tied1"]["class"] == "AU12-led" and r1["qwen3vl_4b"]["tied2"]["class"] == "AU06-led"
    assert r1["qwen3vl_4b"]["tied3"]["class"] == "both"
    assert r1["qwen3vl_4b"]["smile6b"]["class"] == "AU06-led" and r1["gemma4_e2b"]["smile12"]["class"] == "AU12-led"
    assert got["reading_1"]["people"]["class"] in ("AU12-led", "AU06-led", "both", "neither")
    assert got["reading_2"]["seed_decides"]
    by = got["reading_3"]["by_base"]
    for base in TIED:
        assert set(by[base]) == {"prototypes", "natural", "avatar:basic_WC", "avatar:basic_EA"}
    # the copy that follows AU12 is attributed to smile12 by the direct cosines on renders, and scored correct
    e = by["qwen3vl_4b"]["avatar:basic_WC"]["tied1"]["direct_raw"]
    assert e["attribution"] == "smile12" and e["scored"] == "correct"
    e = by["qwen3vl_4b"]["avatar:basic_WC"]["tied2"]["direct_raw"]
    assert e["attribution"] == "smile6" and e["scored"] == "correct"
    assert by["qwen3vl_4b"]["avatar:basic_WC"]["tied3"]["direct_raw"]["scored"] is None
    c = got["reading_3"]["counts"]["avatar:basic_WC:direct_raw"]
    assert sum(c.values()) == 6 and c["not_scored"] == 1 and c["correct"] == 5
    r4 = got["reading_4"]["qwen3vl_4b"]
    assert set(r4) >= {"prototypes", "natural", "cue_difference_minus_people"}
    assert "passes_as_human_copy" in r4["natural"]["tied1"]["agreement"]
    assert json.loads(out.read_text())["groups"] == {"neither": 1915, "au12_only": 598, "au06_only": 579}
    # the additions: against the ideal observer, and CEA's own AU12-minus-AU06 effect on Happy
    assert got["reading_1"]["ideal_observer"]["class"] == "AU12-led"
    a = got["addition_a_minus_ideal_observer"]["qwen3vl_4b"]
    assert a["tied1"]["value"] > 0 > a["tied2"]["value"]
    b = got["addition_b_do_contrast"]["basic_WC"]
    assert b["qwen3vl_4b"]["smile12"]["contrast"] > 0.3 > -0.3 > b["qwen3vl_4b"]["smile6"]["contrast"]
    assert b["people"]["contrast"] > 0.3 and set(b["gemma4_e2b"]) == set(ea.REFERENCE_COPIES) | {"tied1", "tied2", "tied3"}
    # addition (c): classes from B1, the randomised arm on B2's renders only
    c = got["addition_c_disjoint_halves"]
    assert c["configurations"]["B1"] + c["configurations"]["B2"] == sum(json.loads(out.read_text())["groups"].values()) or \
        c["configurations"]["B1"] > 0 < c["configurations"]["B2"]
    assert c["reading_1_b1"]["qwen3vl_4b"]["tied1"]["class"] == "AU12-led"
    assert c["reading_1_b1"]["qwen3vl_4b"]["tied2"]["class"] == "AU06-led"
    r3c = c["reading_3"]["qwen3vl_4b"]
    assert set(r3c) == {"prototypes", "natural", "avatar_b2:basic_WC", "avatar_b2:basic_EA"}
    assert r3c["avatar_b2:basic_WC"]["n_renders"] < by["qwen3vl_4b"]["avatar:basic_WC"]["n_renders"]
    assert r3c["avatar_b2:basic_WC"]["tied1"]["direct_raw"]["attribution"] == "smile12"
    assert "avatar_b2:basic_WC:direct_raw" in c["counts"]


def test_split_half_is_fixed_and_balanced():
    halves = [ea.split_half("basic_WC", f"cfg{i}") for i in range(2000)]
    assert halves == [ea.split_half("basic_WC", f"cfg{i}") for i in range(2000)]
    assert 900 < halves.count("B1") < 1100
