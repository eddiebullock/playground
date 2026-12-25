#!/usr/bin/env python
"""Exploratory E32 and E33 for the ICML 2027 version (DECISIONS 2026-12-25, written from 23:20 UTC; decisions
table row 136).

E32: Stage 3 on basic WC and basic EA under the neutral wording W1, for Gemma 4 E4B, Qwen3-VL-8B, Qwen3-VL-4B and
InternVL3.5-8B. E33: the same design under the frozen wording for Gemma 4 31B. Post hoc and descriptive: defined
in DECISIONS, with its readings, before any cell was scored. It never writes into an A4 or A10 output and changes
no locked number.

    # on the cluster, one model and shard per job (slurm_jobs/icml_e32_score.sh):
    python research/scripts/icml_e32_stage3_more.py score --model gemma4 --shard 0 --n_shards 4
    # on the Mac, once the cells are pulled into results/icml_e32/:
    python research/scripts/icml_e32_stage3_more.py analyse

Scoring is A10's and E19's (imported, never edited): A10 Stage B's planned cells of A4's manifest, restricted to
the two basic datasets; A10.5's wording swap; the study adapter and A4's scoring for the locked models, the generic
runner for the panel and for Gemma 4 31B. The analysis is A10 Stage B's: A4's frozen analyse_dataset, the
behavioural gates and the rule, with Holm across the models of one study within a dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for extra in (ROOT, ROOT / "src", HERE):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DECISION = "DECISIONS 2026-12-25 (written from 23:20 UTC), exploratory E32 and E33 (decisions table row 136)"
OUT_DIR = Path(os.environ.get("E32_OUT", str(ROOT / "results/icml_e32")))  # cells: never committed
SUMMARY = ROOT / "research/reproduction/icml_e32_stage3_more.json"
DATASETS = ("basic_WC", "basic_EA")
FROZEN = "frozen"
# study -> model -> wording
PLAN: Dict[str, Dict[str, str]] = {
    "E32": {"gemma4": "W1", "qwen3vl": "W1", "qwen3vl_4b": "W1", "internvl35_8b": "W1"},
    "E33": {"gemma4_31b": FROZEN},
}
LOCKED = ("gemma4", "qwen3vl")
PANEL = ("qwen3vl_4b", "internvl35_8b")
LARGE = {"gemma4_31b": "gemma-4-31B-it"}
LARGE_DIR_ENV = "E19_LARGE_MODELS_DIR"
A8_SUMMARY = ROOT / "research/reproduction/a8/face_input_validity_summary_a8.json"
A3_SUMMARY = ROOT / "research/reproduction/face_input_validity_summary.json"


def wording_of(model: str) -> str:
    for block in PLAN.values():
        if model in block:
            return block[model]
    raise SystemExit(f"{model} is in neither E32 nor E33 (row 136).")


def study_of(model: str) -> str:
    return next(s for s, block in PLAN.items() if model in block)


def cells_path(model: str, shard: int, folder: Optional[Path] = None) -> Path:
    return (folder or OUT_DIR) / f"cells_{model}_{wording_of(model)}_{shard}.jsonl"


def basic_rows(manifest: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [r for r in manifest if r["dataset"] in DATASETS]


def planned(manifest: Sequence[Mapping[str, Any]], shard: int = 0, n_shards: int = 1) -> List[Dict[str, Any]]:
    """A10 Stage B's cells of A4's manifest (main and replicate; mcq and image-free) on the two basic datasets."""
    from scripts import a10_run

    return list(a10_run.stage_b_cells("a4", basic_rows(manifest), shard, n_shards))


# --------------------------------------------------------------------------
# Scoring (cluster)
# --------------------------------------------------------------------------


def wording_context(wording: str):
    import icml_exploratory_e19_probe as e19

    return e19.wording_context(wording)


def load_scorer(model: str, dtype: str, device: Optional[str]) -> Tuple[Any, Callable[[Dict[str, Any], np.ndarray], Dict[str, Any]], Dict[str, Any]]:
    """E19's scorer for the locked and panel models; for Gemma 4 31B, E19's generic runner with A10's
    strip_pixels image-free input (as for Gemma 4 E2B), not E19's grey fallback, since Stage 3 scores
    image-free cells."""
    import icml_exploratory_e19_probe as e19

    if model in LOCKED or model in PANEL:
        return e19.load_scorer(model, dtype, device)
    if model in LARGE:
        from cuealign import hf_runner
        from scripts import a10_run

        base = os.environ.get(LARGE_DIR_ENV, "")
        if not base:
            raise SystemExit(f"Set {LARGE_DIR_ENV} to the folder holding the larger models' weights.")
        handle = hf_runner.load(Path(base) / LARGE[model], dtype=dtype, device=device)
        handle.source["weights_sha256"] = a10_run.folder_digest(handle.source["folder_sha256"])
        a10_run.require_single_bos(handle, a10_run.input_head(handle))
        return (handle, (lambda cell, image: a10_run.score_render_cell(handle, cell, image, "strip_pixels")),
                {"route": "generic runner, strip_pixels image-free input", **handle.source})
    raise SystemExit(f"Unknown model {model}.")


def run_score(args: argparse.Namespace) -> None:
    from scripts import a10_design as a10
    from scripts import a10_run

    wording = wording_of(args.model)
    manifest, store = a10_run.render_inputs("a4")
    cells = planned(manifest, args.shard, args.n_shards)
    out = cells_path(args.model, args.shard)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = a10_run.resume(out, a10_run.stage_b_key)
    handle, score, source = load_scorer(args.model, args.dtype, args.device)
    (out.parent / f"source_{args.model}.json").write_text(json.dumps(
        {"model": args.model, "decision": DECISION, "wording": wording,
         "source": {k: v for k, v in source.items() if k != "folder_sha256"},
         "folder_sha256": source.get("folder_sha256")}, indent=1) + "\n", encoding="utf-8")
    where = a10_run.cell_context(handle, args.dtype)
    written, tick = 0, time.time()
    with wording_context(wording), out.open("a", encoding="utf-8") as sink:
        for cell in cells:
            if a10_run.stage_b_key(cell) in done:
                continue
            cell.update(model=args.model, wording=wording, design_sha256=a10.design_hash(), **where)
            sink.write(json.dumps(score(cell, store.image(cell["stim_id"]))) + "\n")
            sink.flush()
            written += 1
            if args.max_cells and written >= args.max_cells:
                break
    print(f"Done: {out} {written} cells in {time.time() - tick:.0f} s", flush=True)


# --------------------------------------------------------------------------
# Analysis (Mac)
# --------------------------------------------------------------------------


def read_model(model: str, keys: Sequence[tuple], folder: Optional[Path] = None) -> Optional[List[Dict[str, Any]]]:
    """Every planned cell of one model exactly once, from its shards; None if any is missing."""
    from scripts import a10_design as a10
    from scripts import a10_run

    folder = folder or OUT_DIR
    paths = sorted(folder.glob(f"cells_{model}_{wording_of(model)}_*.jsonl"))
    if not paths:
        return None
    got: Dict[tuple, Dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "ok" or row.get("design_sha256") != a10.design_hash():
                continue
            if row.get("wording") != wording_of(model) or row.get("model") != model:
                raise SystemExit(f"{path}: a cell of another model or wording")
            key = a10_run.stage_b_key(row)
            if key in got:
                raise SystemExit(f"{path}: duplicate cell {key}")
            got[key] = row
    return [got[k] for k in keys] if set(keys) <= set(got) else None


def stage_a(model: str) -> bool:
    """Stage 1's face-dependence result for each model: A3 (locked), A10 Stage A (panel), A8 (larger)."""
    from scripts import a10_analyse

    if model in LOCKED:
        return bool(json.loads(A3_SUMMARY.read_text(encoding="utf-8"))[model]["vision_dependent"])
    if model in PANEL:
        return bool(a10_analyse.stage_a_passes()[model])
    return bool(json.loads(A8_SUMMARY.read_text(encoding="utf-8"))[model]["vision_dependent"])


def frozen_entry(model: str, dataset: str) -> Optional[Dict[str, Any]]:
    """The frozen wording's stored outcome: A4's locked output for the locked models, A10 Stage B's for the panel."""
    from scripts import a10_analyse
    from scripts import a10_design as a10

    if model in LOCKED:
        e = json.loads(a10_analyse.A4_SUMMARY.read_text(encoding="utf-8"))["datasets"][dataset].get(model)
    elif model in PANEL:
        path = a10.output_dir("summary") / "stage_b_a4.json"
        e = json.loads(path.read_text(encoding="utf-8"))["datasets"][dataset].get(model)
    else:
        return None
    if e is None:
        return None
    return {"outcome": e.get("outcome") or e.get("decision"), "residual_cea": e["residual"]["cfa"], "ci": e["residual"]["ci"],
            "gates": e.get("gates"), "abstain_mean": abstain(e.get("P_main_mean"))}


def abstain(p_mean: Optional[Sequence[float]]) -> Optional[float]:
    """The last option of A4's basic task is the abstain option ("None of the above")."""
    from scripts import a4_design as d

    if p_mean is None:
        return None
    labels = list(d.HUMAN_LABELS["basic"])
    return float(p_mean[labels.index("other")])


def readings(summary: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"e32_reading_2": {}, "e32_reading_4": None, "changes": []}
    est = summary["estimates"]
    complete = all(m in est for m in PLAN["E32"])
    for model in PANEL:
        for ds in DATASETS:
            e = est.get(model, {}).get(ds)
            f = summary["frozen"].get(model, {}).get(ds)
            if e is None or f is None:
                continue
            out["e32_reading_2"][f"{model}:{ds}"] = {"frozen_v4": (f["gates"] or {}).get("v4_domain"),
                                                     "w1_v4": e["gates"].get("v4_domain"),
                                                     "from_the_wording": bool(not (f["gates"] or {}).get("v4_domain")
                                                                              and e["gates"].get("v4_domain"))}
    for model in PLAN["E32"]:
        for ds in DATASETS:
            e, f = est.get(model, {}).get(ds), summary["frozen"].get(model, {}).get(ds)
            if e is None or f is None:
                continue
            was, now = f["outcome"], e["outcome"]
            if (was == "Aligned") != (now == "Aligned") or (was == "Not aligned" and now == "Aligned"):
                out["changes"].append({"model": model, "dataset": ds, "frozen": was, "w1": now})
    if complete:
        out["e32_reading_4"] = ("the outcomes held under a neutral wording" if not out["changes"]
                                else "outcomes changed under a neutral wording: " + ", ".join(
                                    f"{c['model']} on {c['dataset']} ({c['frozen']} to {c['w1']})" for c in out["changes"]))
    return out


def run_analyse(output: Path = SUMMARY, folder: Optional[Path] = None) -> Dict[str, Any]:
    import pandas as pd

    import icml_exploratory as ie
    from scripts import a10_analyse as A
    from scripts import a4_analyse as an
    from scripts import a4_design as d

    d.check_manifest(A.A4_MANIFEST)
    manifest = pd.read_csv(A.A4_MANIFEST).to_dict("records")
    from scripts import a10_run

    keys = [a10_run.stage_b_key(c) for c in planned(manifest)]
    statistic = an.confirmatory_statistic(A.A4_RECOVERY, d.design_hash())
    store, ceiling = A.load_json(A.A4_HUMAN), A.load_json(A.A4_CEILING)["datasets"]
    detector = an.detector_gate(pd.read_csv(A.DETECTOR, keep_default_na=False).to_dict("records"))
    import human_au_effects as hae

    frames, _ = hae.load_zip(A.SNOEK_ZIP)
    summary: Dict[str, Any] = {"what": "E32 (Stage 3 under W1, four models) and E33 (Gemma 4 31B, frozen wording), basic WC and EA",
                               "exploratory": True, "defined_in": DECISION, "plan": PLAN, "n_planned_cells": len(keys),
                               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
                               "statistic": statistic, "missing": [], "estimates": {}, "frozen": {}}
    cells: Dict[str, List[Dict[str, Any]]] = {}
    for study, block in PLAN.items():
        for model in block:
            rows = read_model(model, keys, folder)
            if rows is None:
                summary["missing"].append(model)
            else:
                cells[model] = rows
            summary["frozen"][model] = {ds: frozen_entry(model, ds) for ds in DATASETS}
    for ds in DATASETS:
        task = d.TASK_OF[ds]
        frame, label_col = frames[ds]
        human_table = an.human_stimulus_table(frame, d.HUMAN_LABELS[task], label_col)
        for study, block in PLAN.items():
            members = [m for m in block if m in cells]
            if not members:
                continue
            results = {m: an.analyse_dataset(cells[m], manifest, ds, store, ceiling) for m in members}
            gates = {}
            for model, entry in results.items():
                responses = an.stimulus_responses(cells[model], task)
                chosen = [r for r in manifest if r["set"] == "main" and r["dataset"] == ds and r["stim_id"] in responses]
                P = np.vstack([responses[r["stim_id"]] for r in chosen])
                entry["behaviour"] = an.behaviour_metrics(P, np.vstack([human_table[r["cfg"]] for r in chosen]))
                gates[model] = {"stage_a": stage_a(model),
                                **an.validity_gate(P, entry["replicate"], an.image_rms(cells[model], task), detector)}
            A.apply_a10_rule(results, gates, statistic, family=tuple(block))
            for model, entry in results.items():
                summary["estimates"].setdefault(model, {})[ds] = {
                    "outcome": entry["outcome"], "decision": entry["decision"], "residual_cea": entry[statistic]["cfa"],
                    "ci": entry[statistic]["ci"], "p_holm": entry["p_holm"], "p_signal": entry["p_signal"],
                    "gates": entry["gates"], "raw_cea": entry["raw"]["cfa"], "abstain_mean": abstain(entry.get("P_main_mean")),
                    "tau": np.round(np.asarray(entry["tau"], float), 6).tolist() if "tau" in entry else None}
    summary["readings"] = readings(summary)
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("score")
    p.add_argument("--model", required=True, choices=[m for block in PLAN.values() for m in block])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, help="Smoke: stop after this many new cells.")
    sub.add_parser("plan")
    sub.add_parser("analyse")
    args = parser.parse_args(argv)
    if args.step == "score":
        run_score(args)
    elif args.step == "plan":
        import pandas as pd

        from scripts import a10_analyse as A

        manifest = pd.read_csv(A.A4_MANIFEST).to_dict("records")
        print(json.dumps({"cells_per_model": len(planned(manifest)), "plan": PLAN}))
    else:
        run_analyse()


if __name__ == "__main__":
    main()
