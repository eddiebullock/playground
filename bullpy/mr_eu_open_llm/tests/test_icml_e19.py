"""E19 (DECISIONS 2026-12-25, row 125): the plan, the wording swap on the basic prompt, completeness,
and the analysis and readings on synthetic cells. No model is loaded."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_exploratory_e19_probe as e19  # noqa: E402
from scripts import a10_design as a10  # noqa: E402
from scripts import a10_run  # noqa: E402
from scripts import a4_design as d  # noqa: E402

MANIFEST = ROOT / "results/a10/prototypes/manifest.csv"


def test_plan_matches_row_125():
    plan = e19.plan()
    assert set(plan) == {"gemma4_31b", "qwen3vl_32b", *a10.LOCKED_MODELS, *a10.PANEL_MODELS}
    assert all(plan[m] == ("frozen", "W1", "W2") for m in e19.LARGE)
    assert all(plan[m] == ("W1", "W2") for m in (*a10.LOCKED_MODELS, *a10.PANEL_MODELS))
    assert sum(len(v) for v in plan.values()) == 22
    assert set(e19.LOCKED) == set(a10.LOCKED_MODELS) and set(e19.PANEL) == set(a10.PANEL_MODELS)


@pytest.mark.parametrize("wording", ["W1", "W2"])
def test_wording_swaps_only_the_instruction_lines_of_the_basic_prompt(wording):
    import scripts.prompts as prompts

    options = d.rotated_options("basic", 2)
    frozen = prompts.build_4afc_prompt(options, condition="video_only")
    with e19.wording_context(wording):
        from scripts.prompts import build_4afc_prompt  # looked up at call time, as a4_run.score and generic_score do

        swapped = build_4afc_prompt(options, condition="video_only")
    assert prompts.build_4afc_prompt(options, condition="video_only") == frozen  # restored
    assert "video frames" in frozen and "video frames" not in swapped
    assert swapped.startswith(a10.WORDINGS[wording] + "\n")
    assert swapped.split("\n", 1)[1] == frozen.split("\n", 2)[2]


def test_frozen_wording_changes_nothing():
    import scripts.prompts as prompts

    options = d.rotated_options("basic", 0)
    frozen = prompts.build_4afc_prompt(options, condition="video_only")
    with e19.wording_context("frozen"):
        assert prompts.build_4afc_prompt(options, condition="video_only") == frozen


def synthetic_cells(folder: Path, model: str, wording: str, reads: set, abstain_neutral: bool = True) -> Path:
    """336 cells: the target option wins for prototypes of the emotions in `reads`, the abstain option
    wins otherwise (and on neutral faces)."""
    manifest = pd.read_csv(MANIFEST).to_dict("records")
    by_id = {r["stim_id"]: r for r in manifest}
    path = e19.cells_path(model, wording, folder)
    with path.open("w", encoding="utf-8") as sink:
        for cell in a10_run.prototype_cells(manifest):
            row = by_id[cell["stim_id"]]
            options = d.rotated_options("basic", cell["rotation"])
            winner = row["target"] if row["set"] == "prototype" and row["prototype"] in reads else d.ABSTAIN
            scores = [0.0 if o == winner else -5.0 for o in options]
            cell.update(model=model, wording=wording, options=options, joint_logprob=scores, status="ok", device="cuda", dtype="bfloat16")
            sink.write(json.dumps(cell) + "\n")
    return path


def fill(folder: Path, reads_by_model: dict) -> None:
    for model, wordings in e19.plan().items():
        for wording in wordings:
            synthetic_cells(folder, model, wording, reads_by_model.get((model, wording), set()))


def test_analysis_and_readings_on_synthetic_cells(tmp_path):
    five = {"happy", "surprise", "sadness", "disgust", "anger"}
    reads = {("gemma4_31b", "frozen"): five, ("qwen3vl_32b", "frozen"): {"happy"}}
    for m in (*e19.LOCKED, *e19.PANEL):
        reads[(m, "W1")] = {"happy", "surprise", "sadness", "disgust", "anger", "fear"}  # every model up
        reads[(m, "W2")] = {"happy", "surprise", "sadness", "disgust", "anger", "fear"}
    fill(tmp_path, reads)
    out = tmp_path / "summary.json"
    payload = e19.run_analyse(type("A", (), {"cells": str(tmp_path), "output": str(out)})())
    assert json.loads(out.read_text())["summary"] == payload["summary"]
    big = payload["readings"]["gemma4_31b"]["frozen"]
    assert big["emotions_read"] == 5 and big["n_correct"] == 40 and big["meets_rule"] is True
    assert payload["readings"]["qwen3vl_32b"]["frozen"]["meets_rule"] is False
    s = payload["summary"]
    assert s["larger_models"]["gemma4_31b"]["more_than_sibling"] is True  # 5 against Gemma 4 E4B's 3
    assert s["stretch_proposed"] is True
    assert s["wording"]["W1"]["models"] == 8 and s["wording"]["W1"]["state"] == "up"
    assert s["wording_reading"] == "the frozen wording suppressed reading"
    assert "gemma4_31b/frozen" in s["anger_or_fear_read_by"]["anger"]
    assert all(r["mean_p_abstain_prototypes"] < 0.01 for r in payload["readings"]["gemma4"].values())


def test_analysis_refuses_an_incomplete_plan(tmp_path):
    fill(tmp_path, {})
    e19.cells_path("molmo2", "W2", tmp_path).unlink()
    with pytest.raises(SystemExit, match="Not complete"):
        e19.run_analyse(type("A", (), {"cells": str(tmp_path), "output": str(tmp_path / "s.json")})())


def test_complete_rows_refuses_repeats_and_gaps(tmp_path):
    manifest = pd.read_csv(MANIFEST).to_dict("records")
    planned = e19.planned_keys(manifest)
    path = synthetic_cells(tmp_path, "gemma4", "W1", set())
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines + lines[:1]) + "\n")
    with pytest.raises(SystemExit, match="repeated"):
        e19.complete_rows(path, "gemma4", "W1", planned)
    path.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(SystemExit, match="planned"):
        e19.complete_rows(path, "gemma4", "W1", planned)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="not this model"):
        e19.complete_rows(path, "gemma4", "W2", planned)


@pytest.mark.parametrize("changes,state", [([0.12, 0.2, 0.1, 0.3], "up"), ([0.0, 0.04, -0.05, 0.02], "flat"), ([0.07, 0.08, 0.06], "other")])
def test_wording_reading(changes, state):
    assert e19.wording_reading(changes) == state


def test_combine_wordings():
    assert e19.combine_wordings({"W1": "up", "W2": "up"}) == "the frozen wording suppressed reading"
    assert e19.combine_wordings({"W1": "flat", "W2": "flat"}) == "wording made little difference"
    assert e19.combine_wordings({"W1": "up", "W2": "flat"}) == "mixed"
