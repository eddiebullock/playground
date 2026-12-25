#!/usr/bin/env python
"""Exploratory E31 for the ICML 2027 version (DECISIONS 2026-12-25, written from 23:20 UTC; decisions table row 135).

A placebo for the natural-item cue analysis. The Stage 2 pattern score regresses responses on the clip's measured
cues within category. E31 asks whether it needs the face whose cues it regresses on: it reruns E10's crop route on
the crop's mismatch condition (each item's prompt and options, the face of A3's partner clip, which has another
label), against the item's own clip cues. The real condition must reproduce E10's and A10.3's stored scores first.
Post hoc and descriptive: it reads only locked A3 cells, A10 Stage A cells and frozen code, and changes no outcome.

    python research/scripts/icml_exploratory_e31.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402

ROOT = ie.ROOT
DECISION = "DECISIONS 2026-12-25 (written from 23:20 UTC), exploratory E31 (decisions table row 135)"
OUTPUT = ROOT / "research/reproduction/icml_e31_stage2_placebo.json"
E10 = ROOT / "research/reproduction/icml_e10_stage2_residual.json"
CROSS = ROOT / "results/a10/summary/cross_model.json"
ALPHA = 0.05
TOLERANCE = 1e-9
LOCKED = ("qwen3vl", "gemma4", "molmo2")
PANEL = ("qwen3vl_2b", "qwen3vl_4b", "gemma4_e2b", "pixtral_12b", "internvl35_8b")


def crop_rows(model: str) -> List[Dict[str, Any]]:
    """Every crop cell of a model: A3's file for the locked models, A10 Stage A's shards for the panel."""
    if model in LOCKED:
        return [dict(r) for r in ie.frozen_a3().read_cells(ROOT / ie.A3_CELLS.format(m=model))["rows"]]
    from scripts import a10_analyse as A
    from scripts import a10_design as a10

    return [dict(r) for r in A.read_rows(A.shard_paths(a10.output_dir("stage_a"), model), A.a3_key, a10.design_hash())]


def as_placebo(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The mismatch cells under the real condition's name, so the frozen reader takes them for the item they
    answered; the real cells are left out."""
    out = []
    for r in rows:
        if r["condition"] == "mismatch":
            out.append({**r, "condition": "real", "placebo_of": "mismatch"})
    return out


def route(cells: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """E10's crop route (frozen Stage 2 code, cue tables, lambda and null draws) on each model's cells, read from
    a scratch folder by pointing the A3 path pattern there for the call, as A10.3 does."""
    import icml_exploratory_e8_e11 as e811

    scc, scf = e811.stage2_modules()
    an = e811.frozen_a4()
    human = scc.load_human(ie.HUMAN)
    trials = ie.human_trials()
    ids, tables = e811.stage2_tables(scc, scf, human)
    lam = scc.choose_lambda(scc.build_design(human, tables["composite"]))
    out: Dict[str, Dict[str, Any]] = {}
    original = ie.A3_CELLS
    with tempfile.TemporaryDirectory() as tmp:
        for model, rows in cells.items():
            (Path(tmp) / f"cells_{model}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        try:
            ie.A3_CELLS = str(Path(tmp) / "cells_{m}.jsonl")
            for model in cells:
                table, complete = e811.crop_responses(model, trials, scc)
                kept = [t for t in ids if t in set(complete)]
                part = e811.stage2_run(scf, human, table, kept, tables["composite"], lam, an.remove_common, scc._pearson)
                part.pop("B")
                out[model] = part
        finally:
            ie.A3_CELLS = original
    return out


def stored_real(model: str) -> Dict[str, float]:
    if model in LOCKED:
        e = json.loads(E10.read_text(encoding="utf-8"))["models"][model]["crop_input_A3"]
        return {"raw": e["raw"]["score"], "residual": e["residual"]["score"]}
    return {"residual": json.loads(CROSS.read_text(encoding="utf-8"))["table"][model]["crop_residual_pattern_score"]}


def reading(placebo: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    passed = sorted(m for m, e in placebo.items() if min(e["raw"]["p"], e["residual"]["p"]) < ALPHA)
    return {"placebo_passes": passed,
            "text": ("for " + ", ".join(passed) + ", the natural-item score does not need the face whose cues it regresses on"
                     if passed else "the natural-item score depends on the face shown; Proposition 1 in practice is dropped for "
                                    "Molmo2, since within-category slopes are separate from accuracy by construction")}


def run(output: Path = OUTPUT) -> Dict[str, Any]:
    models = (*LOCKED, *PANEL)
    rows = {m: crop_rows(m) for m in models}
    real = route({m: [r for r in rows[m] if r["condition"] == "real"] for m in models})
    for m in models:
        for kind, value in stored_real(m).items():
            if abs(real[m][kind]["score"] - value) > TOLERANCE:
                raise SystemExit(f"E31 {m}: the real crop route gives {real[m][kind]['score']} for the {kind} score, "
                                 f"not the stored {value}")
    placebo = route({m: as_placebo(rows[m]) for m in models})
    inputs = [ie.HUMAN, E10, CROSS, *[ROOT / ie.A3_CELLS.format(m=m) for m in LOCKED]]
    summary: Dict[str, Any] = {
        "what": "E31: the Stage 2 crop route on the crop's mismatch condition (another clip's face, the item's own cues)",
        "exploratory": True, "defined_in": DECISION, "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
        "input_sha256": {ie.rel(p): ie.sha256(p) for p in inputs if p.exists()},
        "note": ("slopes are within category (category intercepts, cues residualised on category and actor); the crop uses "
                 "the composite input's cue tables, as E10 does"),
        "alpha": ALPHA, "models": {}}
    for m in models:
        summary["models"][m] = {"real": {k: real[m][k] for k in ("n_clips", "lam", "raw", "residual")},
                                "placebo": {k: placebo[m][k] for k in ("n_clips", "lam", "raw", "residual")},
                                "real_reproduces_stored": True}
    summary["reading"] = reading({m: placebo[m] for m in models})
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    run()
