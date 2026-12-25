"""E32 and E33 (DECISIONS 2026-12-25, row 136): the plan, the cell reader and the readings, without a model."""

import json

import pytest

pytest.importorskip("pandas")

import icml_e32_stage3_more as e32  # noqa: E402


def test_plan_wordings_and_studies():
    assert e32.wording_of("gemma4") == "W1" and e32.wording_of("internvl35_8b") == "W1"
    assert e32.wording_of("gemma4_31b") == e32.FROZEN
    assert e32.study_of("gemma4_31b") == "E33" and e32.study_of("qwen3vl") == "E32"
    with pytest.raises(SystemExit):
        e32.wording_of("molmo2")


def test_read_model_needs_every_planned_cell_once(tmp_path):
    from scripts import a10_design as a10

    keys = [("s1", "basic", 0, "mcq"), ("s1", "basic", 1, "mcq"), ("s2", "basic", 0, "image_free")]
    rows = [{"stim_id": k[0], "task": k[1], "rotation": k[2], "readout": k[3], "status": "ok", "model": "gemma4",
             "wording": "W1", "design_sha256": a10.design_hash()} for k in keys]
    path = e32.cells_path("gemma4", 0, tmp_path)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    assert e32.read_model("gemma4", keys, tmp_path) is None  # one missing
    e32.cells_path("gemma4", 1, tmp_path).write_text(json.dumps(rows[2]) + "\n")
    got = e32.read_model("gemma4", keys, tmp_path)
    assert [r["stim_id"] for r in got] == ["s1", "s1", "s2"]
    e32.cells_path("gemma4", 2, tmp_path).write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(SystemExit):
        e32.read_model("gemma4", keys, tmp_path)  # duplicate


def test_readings_name_changes_and_wording_gate():
    gates = lambda v4: {"v4_domain": v4}  # noqa: E731
    frozen = {m: {ds: {"outcome": "Inconclusive", "gates": gates(False)} for ds in e32.DATASETS} for m in e32.PLAN["E32"]}
    frozen["gemma4"] = {ds: {"outcome": "Aligned", "gates": gates(True)} for ds in e32.DATASETS}
    est = {m: {ds: {"outcome": "Inconclusive", "gates": gates(False)} for ds in e32.DATASETS} for m in e32.PLAN["E32"]}
    est["gemma4"] = {ds: {"outcome": "Aligned", "gates": gates(True)} for ds in e32.DATASETS}
    r = e32.readings({"estimates": est, "frozen": frozen})
    assert r["e32_reading_4"] == "the outcomes held under a neutral wording"
    est["qwen3vl_4b"]["basic_EA"] = {"outcome": "Aligned", "gates": gates(True)}
    est["gemma4"]["basic_WC"] = {"outcome": "Inconclusive", "gates": gates(True)}
    r = e32.readings({"estimates": est, "frozen": frozen})
    assert r["e32_reading_2"]["qwen3vl_4b:basic_EA"]["from_the_wording"] is True
    assert r["e32_reading_2"]["qwen3vl_4b:basic_WC"]["from_the_wording"] is False
    assert {(c["model"], c["dataset"]) for c in r["changes"]} == {("qwen3vl_4b", "basic_EA"), ("gemma4", "basic_WC")}
    assert r["e32_reading_4"].startswith("outcomes changed")
    del est["internvl35_8b"]
    assert e32.readings({"estimates": est, "frozen": frozen})["e32_reading_4"] is None  # not every model complete


def test_planned_cells_are_the_basic_datasets_of_stage_b():
    import pandas as pd
    from scripts import a10_analyse as A

    manifest = pd.read_csv(A.A4_MANIFEST).to_dict("records")
    cells = e32.planned(manifest)
    assert len(cells) == 44342
    assert {c["readout"] for c in cells} == {"mcq", "image_free"}
    basic_ids = {r["stim_id"] for r in manifest if r["dataset"] in e32.DATASETS}
    assert {c["stim_id"] for c in cells} <= basic_ids  # a render may also serve other datasets
    assert {c["task"] for c in cells} == {"basic"}
    shards = [len(e32.planned(manifest, k, 4)) for k in range(4)]
    assert sum(shards) == len(cells)
