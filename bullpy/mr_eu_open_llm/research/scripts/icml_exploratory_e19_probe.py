#!/usr/bin/env python
"""Exploratory E19 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 125).

Are A10.6's rendered prototypes readable to the two larger models in the families already tested, and
does the frozen instruction ("Analyze video frames only") suppress reading? Post hoc and descriptive:
defined in DECISIONS, with its readings and what was known, before any cell was scored. It never writes
into an A10 output, never enters A10.6's family and never changes a locked number.

    # on the cluster, one model per job (slurm_jobs/icml_e19_probe.sh):
    python research/scripts/icml_exploratory_e19_probe.py score --model gemma4_31b
    # on the Mac, once every planned set is complete:
    python research/scripts/icml_exploratory_e19_probe.py analyse

Scoring is A10's (scripts/a10_run.py, imported, never edited): the pinned renders, the rotation plan,
the study adapter and A4's scoring for the locked models, the generic runner for the panel and the
larger models, and A10.5's wordings through a10_run.wording_prompt. The reading is A10.6's frozen
function (scripts/a10_analyse.py, prototype_reading).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DECISION = "DECISIONS 2026-12-25, exploratory E19 (decisions table row 125)"
OUT_DIR = ROOT / "results/icml_e19"
SUMMARY = ROOT / "research/reproduction/icml_e19_prototype_probe.json"
A10_PROTOTYPES = ROOT / "results/a10/summary/prototypes.json"
LARGE_DIR_ENV = "E19_LARGE_MODELS_DIR"  # the folder holding the larger models' weights, given at submission

# The two larger models, by the folder names A8's downloads used, and their smaller sibling in A10.6.
LARGE = {"gemma4_31b": {"folder": "gemma-4-31B-it", "sibling": "gemma4"},
         "qwen3vl_32b": {"folder": "Qwen3-VL-32B-Instruct", "sibling": "qwen3vl"}}
LOCKED = ("qwen3vl", "gemma4", "molmo2")
PANEL = ("qwen3vl_2b", "qwen3vl_4b", "gemma4_e2b", "pixtral_12b", "internvl35_8b")
FROZEN = "frozen"


def plan() -> Dict[str, Tuple[str, ...]]:
    """Every model and the wordings it is scored under (row 125). The frozen wording for the eight
    A10.6 models is A10.6 itself and is not rerun."""
    out: Dict[str, Tuple[str, ...]] = {m: (FROZEN, "W1", "W2") for m in LARGE}
    out.update({m: ("W1", "W2") for m in (*LOCKED, *PANEL)})
    return out


def cells_path(model: str, wording: str, folder: Path = OUT_DIR) -> Path:
    return folder / f"cells_{model}_{wording}.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wording_context(wording: str):
    """A10.5's wording swap for W1 and W2; nothing for the frozen wording."""
    if wording == FROZEN:
        return contextlib.nullcontext()
    from scripts import a10_run

    return a10_run.wording_prompt(wording)


# --------------------------------------------------------------------------
# Scoring (cluster)
# --------------------------------------------------------------------------


def load_scorer(model: str, dtype: str, device: Optional[str]) -> Tuple[Any, Callable[[Dict[str, Any], np.ndarray], Dict[str, Any]], Dict[str, Any]]:
    """The handle and the scoring function A10.6 used for this model; for a larger model, the generic
    runner on its folder, with the folder hashes recorded and a double BOS refused."""
    from scripts import a10_design as a10
    from scripts import a10_run

    if model in LOCKED:
        from scripts import a4_run
        from scripts import run_stimulus_interventions as run

        handle = run.load_handle(model, dtype)
        return handle, (lambda cell, image: a4_run.score(handle, cell, image)), {"route": "study adapter, A4's scoring"}
    if model in PANEL:
        handle = a10_run.load_panel(model, dtype, device, scoring=True)
        v2 = a10.PANEL[model]["v2_input"]
        return (handle, (lambda cell, image: a10_run.score_render_cell(handle, cell, image, v2)),
                {"route": "generic runner, A10's scoring check", **handle.source})
    if model in LARGE:
        from cuealign import hf_runner

        base = os.environ.get(LARGE_DIR_ENV, "")
        if not base:
            raise SystemExit(f"Set {LARGE_DIR_ENV} to the folder holding the larger models' weights.")
        handle = hf_runner.load(Path(base) / LARGE[model]["folder"], dtype=dtype, device=device)
        handle.source["weights_sha256"] = a10_run.folder_digest(handle.source["folder_sha256"])
        a10_run.require_single_bos(handle, a10_run.input_head(handle))
        # mcq cells only, so the image-free input is never used; "grey" is A10's fallback value
        return handle, (lambda cell, image: a10_run.score_render_cell(handle, cell, image, "grey")), {"route": "generic runner", **handle.source}
    raise SystemExit(f"Unknown model {model}.")


def run_score(args: argparse.Namespace) -> None:
    import pandas as pd

    from scripts import a10_design as a10
    from scripts import a10_run

    wordings = tuple(args.wording) if args.wording else plan()[args.model]
    unknown = [w for w in wordings if w not in plan()[args.model]]
    if unknown:
        raise SystemExit(f"{args.model} is not scored under {unknown} (row 125).")
    manifest = pd.read_csv(a10.output_dir("prototypes") / "manifest.csv").to_dict("records")
    store = a10_run.TarImages(a10_run.pinned_renders())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handle, score, source = load_scorer(args.model, args.dtype, args.device)
    (OUT_DIR / f"source_{args.model}.json").write_text(json.dumps(
        {"model": args.model, "decision": DECISION, "source": {k: v for k, v in source.items() if k != "folder_sha256"},
         "folder_sha256": source.get("folder_sha256")}, indent=1) + "\n", encoding="utf-8")
    where = a10_run.cell_context(handle, args.dtype)
    for wording in wordings:
        out = cells_path(args.model, wording)
        done = a10_run.resume(out, a10_run.stage_b_key)
        written, tick = 0, time.time()
        with wording_context(wording), out.open("a", encoding="utf-8") as sink:
            for cell in a10_run.prototype_cells(manifest):
                if a10_run.stage_b_key(cell) in done:
                    continue
                cell.update(model=args.model, wording=wording, design_sha256=a10.design_hash(), **where)
                sink.write(json.dumps(score(cell, store.image(cell["stim_id"]))) + "\n")
                sink.flush()
                written += 1
        print(f"Done: {out} {written} cells in {time.time() - tick:.0f} s", flush=True)


# --------------------------------------------------------------------------
# Analysis (Mac)
# --------------------------------------------------------------------------


def planned_keys(manifest: Sequence[Mapping[str, Any]]) -> List[tuple]:
    from scripts import a10_run

    return [a10_run.stage_b_key(c) for c in a10_run.prototype_cells(manifest)]


def complete_rows(path: Path, model: str, wording: str, planned: Sequence[tuple]) -> List[Dict[str, Any]]:
    """Every planned cell exactly once, scored ok, for this model and wording; otherwise a stop."""
    from scripts import a10_run

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [a10_run.stage_b_key(r) for r in rows]
    if sorted(keys) != sorted(planned):
        raise SystemExit(f"{path.name}: {len(set(keys))} distinct cells against {len(planned)} planned, {len(keys) - len(set(keys))} repeated.")
    bad = [r for r in rows if r.get("status") != "ok" or r.get("model") != model or r.get("wording") != wording]
    if bad:
        raise SystemExit(f"{path.name}: {len(bad)} cells not ok or not this model and wording.")
    return rows


def abstain_mean(P: Mapping[str, np.ndarray], manifest: Sequence[Mapping[str, Any]]) -> float:
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    k = options.index(d.ABSTAIN)
    return float(np.mean([P[r["stim_id"]][k] for r in manifest if r["set"] == "prototype"]))


def wording_reading(changes: Sequence[float]) -> str:
    """Row 125, reading 2, for one wording's accuracy changes; the label needs both wordings (below)."""
    median = float(np.median(changes))
    if median >= 0.10:
        return "up"
    if abs(median) <= 0.05:
        return "flat"
    return "other"


def combine_wordings(per_wording: Mapping[str, str]) -> str:
    states = set(per_wording.values())
    if states == {"up"}:
        return "the frozen wording suppressed reading"
    if states == {"flat"}:
        return "wording made little difference"
    return "mixed"


def summarise(readings: Mapping[str, Mapping[str, Mapping[str, Any]]], a10_6: Mapping[str, Any]) -> Dict[str, Any]:
    """The four readings of row 125 from the per-model, per-wording readings and A10.6's summary."""
    from scripts import a10_design as a10

    rule = a10.PROTOTYPES["rule"]
    larger = {}
    for model, spec in LARGE.items():
        mine = readings.get(model, {}).get(FROZEN)
        sibling = a10_6["models"][spec["sibling"]]
        larger[model] = None if mine is None else {
            "meets_a10_6_rule": mine["meets_rule"], "emotions_read": mine["emotions_read"],
            "sibling": spec["sibling"], "sibling_emotions_read": sibling["emotions_read"],
            "more_than_sibling": mine["emotions_read"] > sibling["emotions_read"]}
    wording = {}
    for w in ("W1", "W2"):
        changes, rose, fell = [], 0, 0
        for model in (*LOCKED, *PANEL):
            mine = readings.get(model, {}).get(w)
            if mine is None:
                continue
            base = a10_6["models"][model]
            changes.append(mine["accuracy"] - base["accuracy"])
            rose += mine["emotions_read"] > base["emotions_read"]
            fell += mine["emotions_read"] < base["emotions_read"]
        wording[w] = {"models": len(changes), "median_accuracy_change": float(np.median(changes)) if changes else None,
                      "emotions_read_rose": rose, "emotions_read_fell": fell,
                      "state": wording_reading(changes) if len(changes) == len(LOCKED) + len(PANEL) else None}
    states = {w: v["state"] for w, v in wording.items()}
    hard = {}
    for label in ("anger", "fear"):
        hard[label] = sorted(f"{m}/{w}" for m, by in readings.items() for w, r in by.items()
                             if r["per_emotion"][label]["identities_correct"] >= rule["min_identities"])
    stretch = larger.get("gemma4_31b")
    return {"larger_models": larger, "wording": wording,
            "wording_reading": combine_wordings(states) if None not in states.values() else None,
            "anger_or_fear_read_by": hard,
            "stretch_proposed": None if stretch is None else bool(stretch["emotions_read"] >= 3)}


def run_analyse(args: argparse.Namespace) -> Dict[str, Any]:
    import pandas as pd

    from scripts import a10_analyse as an10
    from scripts import a10_design as a10
    from scripts import a4_analyse as an

    folder = Path(args.cells) if args.cells else OUT_DIR
    manifest_path = a10.output_dir("prototypes") / "manifest.csv"
    manifest = pd.read_csv(manifest_path).to_dict("records")
    planned = planned_keys(manifest)
    a10_6 = json.loads(A10_PROTOTYPES.read_text(encoding="utf-8"))
    inputs = {str(manifest_path.relative_to(ROOT)): sha256(manifest_path), str(A10_PROTOTYPES.relative_to(ROOT)): sha256(A10_PROTOTYPES)}
    readings: Dict[str, Dict[str, Dict[str, Any]]] = {}
    missing = []
    for model, wordings in plan().items():
        for wording in wordings:
            path = cells_path(model, wording, folder)
            if not path.exists():
                missing.append(f"{model}/{wording}")
                continue
            rows = complete_rows(path, model, wording, planned)
            inputs[path.name] = sha256(path)
            P = an.stimulus_responses(rows, a10.PROTOTYPES["task"])
            entry = an10.prototype_reading(P, manifest)
            entry["mean_p_abstain_prototypes"] = abstain_mean(P, manifest)
            entry["devices"] = sorted({f"{r.get('device')}/{r.get('dtype')}" for r in rows})
            readings.setdefault(model, {})[wording] = entry
    if missing:
        raise SystemExit(f"Not complete: {missing}. E19 is analysed once, when every planned set is complete.")
    rule = a10.PROTOTYPES["rule"]
    for wording in (FROZEN, "W1", "W2"):
        family = [m for m, ws in plan().items() if wording in ws]
        present = {m: readings[m][wording]["p_binomial"] for m in family if wording in readings.get(m, {})}
        adjusted = an10.holm_fixed(present, family)
        for m, p in adjusted.items():
            readings[m][wording]["p_holm"] = p
            readings[m][wording]["meets_rule"] = bool(p < rule["alpha"] and readings[m][wording]["emotions_read"] >= rule["min_prototypes"])
    payload = {"analysis": "E19", "decision": DECISION, "class": "exploratory (post hoc, descriptive)",
               "script_sha256": sha256(Path(__file__)), "input_sha256": inputs,
               "rule": {"min_identities": rule["min_identities"], "min_prototypes": rule["min_prototypes"], "alpha": rule["alpha"],
                        "holm": "across the models scored within each wording (ten for W1 and W2, two for the frozen wording)"},
               "readings": readings, "missing": missing, "summary": summarise(readings, a10_6)}
    out = Path(args.output) if args.output else SUMMARY
    out.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    print(out, sha256(out))
    return payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True, choices=sorted(plan()))
    s.add_argument("--wording", action="append", choices=(FROZEN, "W1", "W2"))
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--device", default=None)
    a = sub.add_parser("analyse")
    a.add_argument("--cells", default=None, help="folder of pulled cells (default results/icml_e19)")
    a.add_argument("--output", default=None, help="summary path (default research/reproduction/icml_e19_prototype_probe.json)")
    args = parser.parse_args(argv)
    {"score": run_score, "analyse": run_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
