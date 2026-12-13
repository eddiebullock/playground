"""
Amendment A10: the analyses. See research/PREREG_A10_DRAFT.md and its design block.

Every statistic is a frozen function, imported: A3's face-swap summary and rule
(scripts/face_input_validity.py), A4's effect matrices, null, interval, reliability, gates and rule
(scripts/a4_analyse.py, through cuealign.cea for the rule), A9's analysis of the second sample
(scripts/a9_analyse.py), and the exploratory E4 and E10 measures (research/scripts/icml_exploratory*.py).
What is new is only bookkeeping: which models form a family, A10's own labels, and the
correlation across models of A10.3. Each part is analysed once, after its shards are complete; at the
deadline a set that is not complete is named with --not_complete and enters Holm at p = 1.

  molmo2       A10.1: reruns the frozen A4 or A9 analysis with the locked run's command on Molmo2's
               checked cells beside the locked models', checks it against the locked summary, and adds
               Molmo2's rule reading without the white-box gates (descriptive)
  stage_a      A10.2 Stage A: A3's estimand and rule, Holm across the panel
  stage_b      A10.2 Stage B: A4's or A9's analysis, A10's gates and labels, Holm across the panel
  wording      A10.5: A3's estimand under each wording, Holm across the three locked models
  prototypes   A10.6: prototype accuracy, binomial test, Holm across the models scored
  classifier   A10.7: the classifier as one subject in A4's and A9's G-computation (descriptive)
  cross_model  A10.3: answer-level measures against residual CEA across models (descriptive)

Run with single-threaded BLAS (OMP_NUM_THREADS=1 and the like), as the locked A4 analysis was.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import a10_design as a10  # noqa: E402

HUMAN_TRIALS = ROOT / "data/eu_emotions_human_entropy.json"
A3_SUMMARY = ROOT / "research/reproduction/face_input_validity_summary.json"
A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A9_MANIFEST = ROOT / "results/a9/manifest.csv"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
A4_CEILING = ROOT / "research/reproduction/a4_human_ceiling.json"
A4_RECOVERY = ROOT / "research/reproduction/a4_recovery.json"
A9_HUMAN = ROOT / "research/reproduction/a9_human_target.json"
A9_CEILING = ROOT / "research/reproduction/a9_human_ceiling.json"
A9_RECOVERY = ROOT / "research/reproduction/a9_recovery.json"
DETECTOR = ROOT / "research/reproduction/a4_v1_pilot.csv"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"
E4_OUTPUT = ROOT / "research/reproduction/icml_e4_answer_metrics.json"
E10_OUTPUT = ROOT / "research/reproduction/icml_e10_stage2_residual.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(part: str, payload: Mapping[str, Any], output: Optional[Path] = None) -> Path:
    out = output or a10.output_dir("summary") / f"{part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    print(out, sha256(out))
    return out


def repo_name(path: Path) -> str:
    """A path as the repository names it, never the machine's: summaries are committed."""
    path = Path(path)
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else path.as_posix()


def header(part: str, inputs: Iterable[Path]) -> Dict[str, Any]:
    return {"amendment": "A10", "part": part, "design_sha256": a10.design_hash(), "code_sha256": a10.own_code_sha256(),
            "input_sha256": {repo_name(p): sha256(p) for p in inputs if Path(p).exists()},
            "class": "A10's own decisions, never pooled with A1 to A9; descriptive where the draft says so"}


# --------------------------------------------------------------------------
# Reading cells
# --------------------------------------------------------------------------


def shard_paths(folder: Path, model: str) -> List[Path]:
    """Scored shards of one model: cells_<model>_<digits>.jsonl, nothing else."""
    prefix = f"cells_{model}_"
    return sorted(p for p in Path(folder).glob(f"{prefix}*.jsonl") if p.stem[len(prefix):].isdigit())


def read_rows(paths: Sequence[Path], key: Callable[[Mapping[str, Any]], tuple], expected_hash: str) -> List[Dict[str, Any]]:
    """Rows of every shard, each cell once, each carrying the A10 design hash."""
    from scripts.face_input_validity import read_cells

    rows: List[Dict[str, Any]] = []
    seen = set()
    for path in paths:
        state = read_cells(path)
        if state["n_partial_dropped"]:
            raise SystemExit(f"{path} ends in a partial line: its shard did not finish. Analyse once, when complete; "
                             "at the deadline, name the set with --not_complete.")
        for row in state["rows"]:
            k = key(row)
            if k in seen:
                raise SystemExit(f"Cell {k} appears twice.")
            seen.add(k)
            rows.append(row)
    hashes = {r.get("design_sha256") for r in rows}
    if rows and hashes != {expected_hash}:
        raise SystemExit(f"Cells carry design hashes {sorted(map(str, hashes))[:3]}, not {expected_hash}.")
    return rows


def require_complete(rows: Sequence[Mapping[str, Any]], planned: Iterable[tuple], key: Callable, what: str) -> None:
    have = {key(r) for r in rows}
    missing = [k for k in planned if k not in have]
    if missing:
        raise SystemExit(f"{what}: {len(missing)} planned cells are missing (first {missing[0]}). Analyse once, when "
                         "complete; at the deadline, name the set with --not_complete.")


def complete_or_named(name: str, paths: Sequence[Path], key: Callable, expected_hash: str, planned: Sequence[tuple],
                      named: Sequence[str], left_out: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """A set of cells (a model's, or a model's under one wording), refused unless complete. At the
    deadline a set that is not complete is left out by naming it (--not_complete): it then enters Holm at
    p = 1, as the block states, and is recorded in left_out. A complete set is always used: naming one is
    refused, so no finished result can be dropped."""
    from scripts.face_input_validity import read_cells

    if name in named:
        states = [read_cells(p) for p in paths]
        have = {key(r) for s in states for r in s["rows"]}
        partial = sum(s["n_partial_dropped"] for s in states)
        missing = sum(1 for k in planned if k not in have)
        if not partial and not missing:
            raise SystemExit(f"{name} is named as not complete, but its cells are complete: it cannot be left out.")
        left_out[name] = {"shards": len(paths), "partial_lines": partial, "missing_cells": missing,
                          "planned_cells": len(planned)}
        return None
    rows = read_rows(paths, key, expected_hash)
    require_complete(rows, planned, key, name)
    return rows


def check_named(named: Sequence[str], allowed: Iterable[str]) -> None:
    unknown = sorted(set(named) - set(allowed))
    if unknown:
        raise SystemExit(f"--not_complete names {unknown}, which are not sets of this part ({sorted(set(allowed))}).")


def holm_fixed(pvalues: Mapping[str, float], family: Sequence[str]) -> Dict[str, float]:
    """The frozen Holm adjustment over a family named in advance: a member without a p value enters
    at p = 1. Holm is monotone, so replacing a p = 1 entry can only lower the others' adjusted values."""
    from cuealign import cea

    unknown = sorted(set(pvalues) - set(family))
    if unknown:
        raise SystemExit(f"{unknown} are not in the family {list(family)}.")
    names = list(family)
    adjusted = cea.holm([float(pvalues.get(m, 1.0)) for m in names])
    return {m: float(a) for m, a in zip(names, adjusted) if m in pvalues}


def devices_of(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Where a model's cells were scored (device and dtype), so that a mix is reported, not hidden."""
    return sorted({f"{r.get('device', 'unrecorded')}/{r.get('dtype', 'unrecorded')}" for r in rows})


def a3_key(r: Mapping[str, Any]) -> tuple:
    return (r["trial_id"], r["rotation"], r["condition"])


def render_key(r: Mapping[str, Any]) -> tuple:
    return (r["stim_id"], r["task"], r["rotation"], r["readout"])


# --------------------------------------------------------------------------
# A10.1: Molmo2 through A4 and A9
# --------------------------------------------------------------------------


def differences(new: Any, old: Any, path: str = "") -> List[str]:
    """Every place where two JSON values differ, exactly (floats too)."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [path or "/"]
        out = []
        for k in sorted(set(old) | set(new)):
            if k not in new or k not in old:
                out.append(f"{path}/{k}")
            else:
                out += differences(new[k], old[k], f"{path}/{k}")
        return out
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [path]
        out = []
        for i, (a, b) in enumerate(zip(new, old)):
            out += differences(a, b, f"{path}/{i}")
        return out
    if isinstance(old, float) and isinstance(new, float) and np.isnan(old) and np.isnan(new):
        return []
    return [] if new == old else [path]


def consistency(new: Mapping[str, Any], locked: Mapping[str, Any], amendment: str) -> List[str]:
    """The draft's check: the locked models' entries equal the locked summary value for value."""
    if amendment == "a4":
        out = differences({k: new[k] for k in ("design_sha256", "statistic", "human_reference", "detector")},
                          {k: locked[k] for k in ("design_sha256", "statistic", "human_reference", "detector")})
        for dataset, by_model in locked["datasets"].items():
            for model, entry in by_model.items():
                out += differences(new["datasets"][dataset].get(model), entry, f"/datasets/{dataset}/{model}")
        for model, entry in locked["models"].items():
            out += differences(new["models"].get(model), entry, f"/models/{model}")
        return out
    out = []
    for key in locked:
        if key == "models":
            for model, entry in locked["models"].items():
                out += differences(new["models"].get(model), entry, f"/models/{model}")
        elif key not in ("input_sha256", "code_sha256"):
            out += differences(new.get(key), locked[key], f"/{key}")
    return out


def rule_reading(entries: Mapping[str, Mapping[str, Any]], model: str, statistic: str) -> Dict[str, Any]:
    """A4's rule for a descriptive model with G2 to G4 set aside. Its p is Holm-adjusted over the
    dataset's models as if it were a third member; the locked models' decisions are untouched."""
    from cuealign import cea

    names = sorted(entries)
    adjusted = dict(zip(names, cea.holm([entries[m][statistic]["p_cue"] for m in names])))
    entry = entries[model]
    block = entry[statistic]
    gates = {k: v for k, v in entry["gates"].items() if k != "g2_g4"}
    outcome = cea.decide(gates, entry["p_signal"], adjusted[model], block["cfa"], block["ci"], block["r_s"])
    return {"label": a10.DESIGN["molmo2"]["rule_reading"], "outcome": outcome, "p_holm_as_third_member": adjusted[model],
            "gates_used": gates, "value": block["cfa"], "ci": block["ci"], "r_s": block["r_s"],
            "bound": cea.constants()["bound"],
            "upper_over_sqrt_r_s": (block["ci"][1] / np.sqrt(block["r_s"])) if block["r_s"] > 0 else None}


SINGLE_THREAD = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
PRERUN = {"a4": ROOT / "research/reproduction/a4_prerun.json", "a9": ROOT / "research/reproduction/a9_prerun.json"}
_SHARD = re.compile(r"cells_[a-z0-9]+_\d+\.jsonl")


def molmo2_cells_complete(amendment: str, cells_dir: Path) -> Dict[str, Any]:
    """Molmo2's cells in the frozen runner's folder against the frozen planner's cells (one shard of one),
    every log probability finite (A4's ruling 2; its clean folder covers only the Holm family, so a
    Molmo2 cell that is not finite stops A10.1 instead)."""
    import pandas as pd
    from a4_prerun_check import non_finite

    from scripts import a4_analyse as an
    from scripts import a4_design, a4_run, a9_design, a9_run

    if amendment == "a4":
        manifest, planner, digest = A4_MANIFEST, a4_run.planned_cells, a4_design.design_hash()
    else:
        manifest, planner, digest = A9_MANIFEST, a9_run.planned_cells, a9_design.design_hash()
    paths = an.shard_files(cells_dir, "molmo2")
    if not paths:
        raise SystemExit(f"No Molmo2 cells in {cells_dir}.")
    rows = read_rows(paths, render_key, digest)
    planned = [render_key(c) for c in planner(pd.read_csv(manifest).to_dict("records"), 0, 1)]
    require_complete(rows, planned, render_key, f"Molmo2 {amendment}")
    bad = [render_key(r) for r in rows if non_finite(r)]
    if bad:
        raise SystemExit(f"Molmo2 {amendment}: {len(bad)} cells have a log probability that is not finite "
                         f"(first {bad[0]}). A10.1 stops; nothing is read.")
    return {"n_cells": len(rows), "n_planned": len(planned), "shards": [p.name for p in paths],
            "shards_sha256": {p.name: sha256(p) for p in paths}}


def frozen_shards(amendment: str, cells_dir: Path) -> Dict[str, str]:
    """Every scored shard the frozen analysis reads (its Holm family's and its descriptive models'), by name."""
    from scripts import a4_analyse as an
    from scripts import a4_design, a9_design

    frozen = a4_design if amendment == "a4" else a9_design
    return {p.name: sha256(p) for m in (*frozen.MODELS, *frozen.DESCRIPTIVE_MODELS) for p in an.shard_files(cells_dir, m)}


def frozen_command(amendment: str, cells_dir: Path, output: Path) -> List[str]:
    """The locked run's own command (research/scripts/post_phase3.py), on the folder that holds Molmo2's
    cells beside the locked models', writing under results/a10/molmo2."""
    m = a10.DESIGN["molmo2"]
    command = [sys.executable, "-m", f"scripts.{amendment}_analyse", "--cells_dir", repo_name(cells_dir),
               "--gates", m["a4_gates"]]
    if amendment == "a4":
        command += ["--detector", m["a4_detector"]]
    return command + ["--output", repo_name(output)]


def rerun_frozen(amendment: str, cells_dir: Path, output: Path) -> Dict[str, str]:
    """Runs the frozen analysis as the locked run was run (single-threaded BLAS, PYTHONPATH as post_phase3
    set it) on the cells just checked. Returns the shards it read; none may change while it runs."""
    import os
    import subprocess

    before = frozen_shards(amendment, cells_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)  # only a summary this run writes is ever read
    env = {**os.environ, **SINGLE_THREAD, "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}"}
    done = subprocess.run(frozen_command(amendment, cells_dir, output), cwd=ROOT, env=env)
    if done.returncode != 0:
        raise SystemExit(f"The frozen {amendment.upper()} analysis stopped (exit {done.returncode}). Nothing is read.")
    if not output.exists():
        raise SystemExit(f"The frozen {amendment.upper()} analysis wrote no {repo_name(output)}. Nothing is read.")
    if frozen_shards(amendment, cells_dir) != before:
        raise SystemExit("A shard changed while the frozen analysis ran. Nothing is read.")
    return before


def rerun_inputs_differ(amendment: str, new: Mapping[str, Any], locked: Mapping[str, Any], shards: Mapping[str, str],
                        molmo2: Mapping[str, str]) -> List[str]:
    """The rerun read the locked run's shards (hashed in its pre-run record) and the Molmo2 shards just
    checked, nothing else; A9's summary records its inputs, so there every other input must be the
    locked run's too."""
    record = load_json(PRERUN[amendment])
    locked_shards = {Path(k).name: v for k, v in record["sha256"].items() if _SHARD.fullmatch(Path(k).name)}
    out = []
    extra = sorted(set(shards) - set(locked_shards) - set(molmo2))
    if extra:
        out.append(f"/cells: the rerun read shards that are neither locked nor checked ({', '.join(extra[:5])})")
    out += [f"/cells/{name}" for name, digest in {**locked_shards, **molmo2}.items() if shards.get(name) != digest]
    if amendment == "a9":
        new_inputs, old_inputs = new.get("input_sha256", {}), locked.get("input_sha256", {})
        out += [f"/input_sha256/{k}" for k in old_inputs if k != "cell_shards" and new_inputs.get(k) != old_inputs[k]]
        if new_inputs.get("cell_shards") != dict(shards):
            out.append("/input_sha256/cell_shards")
    return out


def run_molmo2(args: argparse.Namespace) -> Dict[str, Any]:
    """A10.1: the frozen analysis, rerun here on the Molmo2 cells just checked beside the locked models'
    cells; the consistency check; then Molmo2's rule reading (descriptive)."""
    locked_path = A4_SUMMARY if args.amendment == "a4" else A9_SUMMARY
    rerun = Path(args.rerun_output or ROOT / "results/a10/molmo2" / f"{args.amendment}_summary.json")
    if rerun.resolve() in (A4_SUMMARY.resolve(), A9_SUMMARY.resolve()):
        raise SystemExit(f"{rerun} is a locked summary. The rerun writes under results/a10/molmo2.")
    a10.check_pins(groups=("a4", "a9"))  # the locked summaries and the frozen analysis code are unchanged
    cells_dir = Path(args.cells_dir or locked_path.parent)
    cells = molmo2_cells_complete(args.amendment, cells_dir)
    shards = rerun_frozen(args.amendment, cells_dir, rerun)
    locked, new = load_json(locked_path), load_json(rerun)
    diffs = rerun_inputs_differ(args.amendment, new, locked, shards, cells["shards_sha256"])
    diffs += consistency(new, locked, args.amendment)
    if "molmo2" not in new.get("models", {}) or (
            args.amendment == "a4" and any("molmo2" not in by_model for by_model in new["datasets"].values())):
        diffs.append("/molmo2: the rerun has no Molmo2 entry")
    payload = header("molmo2", [rerun, A4_SUMMARY, A9_SUMMARY, PRERUN[args.amendment]])
    payload.update(rerun_summary_sha256=sha256(rerun), molmo2_cells=cells, shards_read=shards,
                   rerun_command=["python", *frozen_command(args.amendment, cells_dir, rerun)[1:]])
    payload.update(amendment=args.amendment, consistency={"n_differences": len(diffs), "differences": diffs[:50],
                                                          "pass": not diffs})
    if diffs:
        payload["note"] = "The rerun differs from the locked summary. Nothing else is read."
        write(f"molmo2_{args.amendment}", payload, args.output)
        raise SystemExit(f"{len(diffs)} differences from the locked summary, first {diffs[0]}")
    if args.amendment == "a4":
        statistic = new["statistic"]
        payload["molmo2"] = {ds: {"decision": by_model["molmo2"]["decision"],
                                  "rule_reading_descriptive": rule_reading(by_model, "molmo2", statistic)}
                             for ds, by_model in new["datasets"].items() if "molmo2" in by_model}
        payload["headline"] = new["models"].get("molmo2", {}).get("headline")
    else:
        statistic = new["statistic"]
        payload["molmo2"] = {"liu_WC": {"decision": new["models"]["molmo2"]["decision"],
                                        "rule_reading_descriptive": rule_reading(new["models"], "molmo2", statistic)}}
    write(f"molmo2_{args.amendment}", payload, args.output)
    return payload


# --------------------------------------------------------------------------
# A10.2 Stage A, and A10.5: A3's estimand and rule
# --------------------------------------------------------------------------


def a3_planned(items: Sequence[str]) -> List[tuple]:
    """Every A3 cell of the items: five rotations, own and swapped face."""
    return [(t, r, c) for t in items for r in a10.STAGE_A["rotations"] for c in a10.STAGE_A["conditions"]]


def a3_family(cells: Mapping[str, Sequence[Mapping[str, Any]]], human: Mapping[str, Any],
              family: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """A3's summary of each model, then A3's rule (fiv.decide, Holm inside it) over the family.

    family: the members named in advance (default: the models given). A member without cells
    enters fiv.decide at p = 1 with no interval, so it cannot pass, and is left out of the result."""
    from scripts import face_input_validity as fiv

    summaries = {m: fiv.summarise_model(rows, human) for m, rows in cells.items()}
    family = list(cells) if family is None else list(family)
    unknown = sorted(set(cells) - set(family))
    if unknown:
        raise SystemExit(f"{unknown} are not in the family {family}.")
    placeholder = {"p_delta_actor_sign_flip": 1.0, "delta_ci_actor_bootstrap": [float("nan"), float("nan")]}
    decided = fiv.decide({m: summaries.get(m, placeholder) for m in family})
    return {m: decided[m] for m in family if m in summaries}


def a3_items() -> List[str]:
    """A3's 243 items: manifest trials whose human entry has six options (run.load_items's rule)."""
    human = load_json(HUMAN_TRIALS)["trials"]
    trials = load_json(ROOT / "data/eu_emotions_full_manifest.json")["trials"]
    return sorted(str(t["trial_id"]) for t in trials
                  if human.get(str(t["trial_id"])) and len(human[str(t["trial_id"])].get("human_options", [])) == 6)


def run_stage_a(args: argparse.Namespace) -> Dict[str, Any]:
    human = load_json(HUMAN_TRIALS)["trials"]
    expected = a3_items()
    folder = a10.output_dir("stage_a")
    named = list(getattr(args, "not_complete", None) or [])
    check_named(named, a10.PANEL_MODELS)
    cells, inputs, left_out = {}, [HUMAN_TRIALS], {}
    for model in a10.PANEL_MODELS:
        paths = shard_paths(folder, model)
        if not paths:
            continue
        rows = complete_or_named(model, paths, a3_key, a10.design_hash(), a3_planned(expected), named, left_out)
        if rows is None:
            continue
        if sorted({r["trial_id"] for r in rows}) != expected:
            raise SystemExit(f"Stage A {model}: items differ from A3's.")
        cells[model] = rows
        inputs += paths
    decided = a3_family(cells, human, a10.PANEL_MODELS)
    payload = header("stage_a", inputs)
    payload.update(family=list(a10.PANEL_MODELS), family_rule=a10.STAGE_A["family"], rule=a10.STAGE_A["rule"],
                   not_complete=[m for m in a10.PANEL_MODELS if m not in cells], left_out_not_complete=left_out,
                   models={m: {**entry, "stage_a_pass": entry["vision_dependent"], "devices": devices_of(cells[m])}
                           for m, entry in decided.items()})
    write("stage_a", payload, args.output)
    return payload


def run_wording(args: argparse.Namespace) -> Dict[str, Any]:
    human = load_json(HUMAN_TRIALS)["trials"]
    locked = load_json(A3_SUMMARY)
    folder = a10.output_dir("wording")
    payload = header("wording", [HUMAN_TRIALS, A3_SUMMARY])
    named = list(getattr(args, "not_complete", None) or [])
    check_named(named, [f"{m}_{w}" for m in a10.WORDINGS["models"] for w in ("W1", "W2")])
    planned = a3_planned(a3_items())
    by_wording, left_out = {}, {}
    for wording in ("W1", "W2"):
        cells = {}
        for model in a10.WORDINGS["models"]:
            path = folder / f"cells_{model}_{wording}.jsonl"
            if path.exists():
                rows = complete_or_named(f"{model}_{wording}", [path], a3_key, a10.design_hash(), planned, named, left_out)
                if rows is None:
                    continue
                cells[model] = rows
                payload["input_sha256"][path.name] = sha256(path)
        decided = a3_family(cells, human, a10.WORDINGS["models"]) if cells else {}
        by_wording[wording] = {m: {"delta": e["delta_real_minus_mismatch"], "ci": e["delta_ci_actor_bootstrap"],
                                   "p_sign_flip": e["p_delta_actor_sign_flip"],
                                   "p_holm": e["p_delta_holm"], "face_dependent": e["vision_dependent"],
                                   "accuracy_real": e["accuracy_real"],
                                   "locked_a3": {"delta": locked[m]["delta_real_minus_mismatch"],
                                                 "face_dependent": locked[m]["vision_dependent"]}}
                               for m, e in decided.items()}
    complete = all(set(by_wording[w]) == set(a10.WORDINGS["models"]) for w in by_wording)
    passed_a3 = [m for m in a10.WORDINGS["models"] if locked[m]["vision_dependent"]]
    robust = complete and all(by_wording[w][m]["face_dependent"] for w in by_wording for m in passed_a3)
    payload.update(wordings=by_wording, complete=complete, models_that_passed_a3=passed_a3,
                   robust_to_wording=robust if complete else None, family=a10.WORDINGS["family"],
                   left_out_not_complete=left_out)
    write("wording", payload, args.output)
    return payload


# --------------------------------------------------------------------------
# A10.2 Stage B: A4's and A9's analyses with A10's gates and labels
# --------------------------------------------------------------------------


def apply_a10_rule(results: Dict[str, Dict[str, Any]], gates: Mapping[str, Mapping[str, Any]], statistic: str,
                   family: Sequence[str] = a10.PANEL_MODELS) -> None:
    """Holm across the family named in advance (p = 1 for a member without results), then A4's rule
    (with the 2026-11-12 ruling) under A10's labels."""
    from cuealign import cea

    adjusted = holm_fixed({m: results[m][statistic]["p_cue"] for m in results}, family)
    for model, entry in results.items():
        block = entry[statistic]
        entry["statistic"] = statistic
        entry["p_holm"] = adjusted[model]
        entry["gates"] = {**dict(gates[model]), "clips_kept": entry.get("lost_ok") is True}
        entry["outcome"] = cea.decide(entry["gates"], entry["p_signal"], entry["p_holm"], block["cfa"], block["ci"], block["r_s"])
        entry["decision"] = a10.a10_label(entry["outcome"])


def stage_a_passes(path: Optional[Path] = None) -> Dict[str, bool]:
    summary = load_json(path or a10.output_dir("summary") / "stage_a.json")
    if summary.get("design_sha256") != a10.design_hash():
        raise SystemExit("The Stage A summary was not made on this design.")
    return {m: bool(e["stage_a_pass"]) for m, e in summary["models"].items()}


def stage_b_rows(amendment: str, model: str, manifest: Sequence[Mapping[str, Any]], named: Sequence[str] = (),
                 left_out: Optional[Dict[str, Any]] = None) -> Tuple[Optional[List[Dict[str, Any]]], List[Path]]:
    """A model's Stage B cells, complete; None if it is named as not complete at the deadline."""
    from scripts import a10_run

    paths = shard_paths(a10.output_dir(f"stage_b_{amendment}"), model)
    planned = [render_key(c) for c in a10_run.stage_b_cells(amendment, manifest, 0, 1)]
    rows = complete_or_named(model, paths, render_key, a10.design_hash(), planned, named,
                             {} if left_out is None else left_out)
    return rows, paths


def run_stage_b(args: argparse.Namespace) -> Dict[str, Any]:
    import pandas as pd

    from scripts import a4_analyse as an
    from scripts import a4_design as d

    named = list(getattr(args, "not_complete", None) or [])
    check_named(named, a10.PANEL_MODELS)
    left_out: Dict[str, Any] = {}
    passes = stage_a_passes()
    detector = an.detector_gate(pd.read_csv(DETECTOR, keep_default_na=False).to_dict("records"))
    payload = header(f"stage_b_{args.amendment}", [DETECTOR, a10.output_dir("summary") / "stage_a.json"])
    results_by: Dict[str, Dict[str, Any]] = {}
    if args.amendment == "a4":
        d.check_manifest(A4_MANIFEST)
        statistic = an.confirmatory_statistic(A4_RECOVERY, d.design_hash())
        manifest = pd.read_csv(A4_MANIFEST).to_dict("records")
        store, ceiling = load_json(A4_HUMAN), load_json(A4_CEILING)["datasets"]
        import human_au_effects as hae

        frames, _ = hae.load_zip(SNOEK_ZIP)
        cells = {}
        for model in a10.PANEL_MODELS:
            if shard_paths(a10.output_dir("stage_b_a4"), model):
                rows, paths = stage_b_rows("a4", model, manifest, named, left_out)
                if rows is None:
                    continue
                cells[model] = rows
                payload["input_sha256"].update({p.name: sha256(p) for p in paths})
        for dataset in d.DATASETS:
            task = d.TASK_OF[dataset]
            frame, label_col = frames[dataset]
            human_table = an.human_stimulus_table(frame, d.HUMAN_LABELS[task], label_col)
            results = {m: an.analyse_dataset(cells[m], manifest, dataset, store, ceiling) for m in cells}
            gates = {}
            for model, entry in results.items():
                responses = an.stimulus_responses(cells[model], task)
                chosen = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset and r["stim_id"] in responses]
                P = np.vstack([responses[r["stim_id"]] for r in chosen])
                entry["behaviour"] = an.behaviour_metrics(P, np.vstack([human_table[r["cfg"]] for r in chosen]))
                gates[model] = {"stage_a": passes.get(model, False),
                                **an.validity_gate(P, entry["replicate"], an.image_rms(cells[model], task), detector)}
                entry["devices"] = devices_of(cells[model])
            apply_a10_rule(results, gates, statistic)
            results_by[dataset] = results
        payload.update(statistic=statistic, detector=detector, datasets=results_by, family=list(a10.PANEL_MODELS),
                       not_complete=[m for m in a10.PANEL_MODELS if m not in cells], left_out_not_complete=left_out)
    else:
        from scripts import a9_analyse as a9an
        from scripts import a9_design as a9

        a9.check_manifest(A9_MANIFEST)
        statistic, design, _r_star = a9an.recovery_choice(A9_RECOVERY)
        manifest = pd.read_csv(A9_MANIFEST).to_dict("records")
        store, ceiling = load_json(A9_HUMAN), load_json(A9_CEILING)["datasets"]
        human_table, status = a9an.human_configuration_table()
        results, gates = {}, {}
        for model in a10.PANEL_MODELS:
            if not shard_paths(a10.output_dir("stage_b_a9"), model):
                continue
            rows, paths = stage_b_rows("a9", model, manifest, named, left_out)
            if rows is None:
                continue
            payload["input_sha256"].update({p.name: sha256(p) for p in paths})
            entry, P = a9an.analyse_model(rows, manifest, store, ceiling, human_table if human_table is not None else status, design)
            gates[model] = {"stage_a": passes.get(model, False),
                            **an.validity_gate(P, entry["replicate"], an.image_rms(rows, a9.TASK), detector)}
            entry["devices"] = devices_of(rows)
            results[model] = entry
        apply_a10_rule(results, gates, statistic)
        payload.update(statistic=statistic, design=design, behaviour_status=status, detector=detector,
                       datasets={a9.DATASET: results}, family=list(a10.PANEL_MODELS),
                       not_complete=[m for m in a10.PANEL_MODELS if m not in results], left_out_not_complete=left_out)
    write(f"stage_b_{args.amendment}", payload, args.output)
    return payload


# --------------------------------------------------------------------------
# A10.6: the prototypes
# --------------------------------------------------------------------------


def prototype_reading(P: Mapping[str, np.ndarray], manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Accuracy over the 48 prototype renders, per emotion, and the neutral faces' abstain check."""
    from scipy.stats import binomtest

    from scripts import a4_design as d

    options = list(d.OPTIONS[a10.PROTOTYPES["task"]])
    rule = a10.PROTOTYPES["rule"]

    def top(p: np.ndarray) -> Optional[str]:
        best = np.flatnonzero(p == p.max())
        return options[int(best[0])] if len(best) == 1 else None  # ties count as wrong

    protos = [r for r in manifest if r["set"] == "prototype"]
    missing = [r["stim_id"] for r in manifest if r["stim_id"] not in P]
    if missing:
        raise SystemExit(f"{len(missing)} renders have no complete response.")
    correct = {r["stim_id"]: top(P[r["stim_id"]]) == r["target"] for r in protos}
    per_emotion = {}
    for label in sorted(a10.PROTOTYPES["aus"]):
        mine = [r for r in protos if r["prototype"] == label]
        per_emotion[label] = {"identities_correct": int(sum(correct[r["stim_id"]] for r in mine)), "identities": len(mine),
                              "mean_p_target": float(np.mean([P[r["stim_id"]][options.index(r["target"])] for r in mine]))}
    k, n = int(sum(correct.values())), len(protos)
    neutral = [r for r in manifest if r["set"] == "neutral"]
    return {"accuracy": k / n, "n_correct": k, "n": n, "chance": 1 / rule["chance_denominator"],
            "p_binomial": float(binomtest(k, n, 1 / rule["chance_denominator"], alternative="greater").pvalue),
            "per_emotion": per_emotion,
            "emotions_read": int(sum(v["identities_correct"] >= rule["min_identities"] for v in per_emotion.values())),
            "neutral_abstain_share": float(np.mean([top(P[r["stim_id"]]) == d.ABSTAIN for r in neutral])) if neutral else None}


def run_prototypes(args: argparse.Namespace) -> Dict[str, Any]:
    import pandas as pd

    from scripts import a10_run
    from scripts import a4_analyse as an
    from scripts import a4_design as d

    manifest_path = a10.output_dir("prototypes") / "manifest.csv"
    manifest = pd.read_csv(manifest_path).to_dict("records")
    payload = header("prototypes", [manifest_path])
    named = list(getattr(args, "not_complete", None) or [])
    check_named(named, (*a10.LOCKED_MODELS, *a10.PANEL_MODELS))
    planned = [render_key(c) for c in a10_run.prototype_cells(manifest)]
    readings, left_out = {}, {}
    for model in (*a10.LOCKED_MODELS, *a10.PANEL_MODELS):
        path = a10.output_dir("prototypes") / f"cells_{model}.jsonl"
        if not path.exists():
            continue
        rows = complete_or_named(model, [path], render_key, a10.design_hash(), planned, named, left_out)
        if rows is None:
            continue
        payload["input_sha256"][path.name] = sha256(path)
        readings[model] = prototype_reading(an.stimulus_responses(rows, a10.PROTOTYPES["task"]), manifest)
        readings[model]["devices"] = devices_of(rows)
    family = (*a10.LOCKED_MODELS, *a10.PANEL_MODELS)
    adjusted = holm_fixed({m: readings[m]["p_binomial"] for m in readings}, family)
    rule = a10.PROTOTYPES["rule"]
    for model, entry in readings.items():
        entry["p_holm"] = adjusted[model]
        entry["reads_prototypes"] = bool(entry["p_holm"] < rule["alpha"] and entry["emotions_read"] >= rule["min_prototypes"])
    classifier = classifier_rows()
    if classifier is not None:
        options = list(d.OPTIONS["basic"])
        P = {r["stim_id"]: np.array(a10.classifier_options(r["probabilities"], options))
             for r in classifier if r["source"] == "prototype" and r["face_found"]}
        lost = [r["stim_id"] for r in manifest if r["stim_id"] not in P]
        entry = {"faces_not_found": lost}
        if not lost:
            entry.update(prototype_reading(P, manifest))
            entry["note"] = "an anchor, outside the Holm family; its p is unadjusted"
        payload["classifier"] = entry
    payload.update(models=readings, family=list(family), family_rule=a10.PROTOTYPES["family"],
                   not_complete=[m for m in family if m not in readings], left_out_not_complete=left_out)
    write("prototypes", payload, args.output)
    return payload


# --------------------------------------------------------------------------
# A10.7: the classifier anchor
# --------------------------------------------------------------------------


def classifier_rows() -> Optional[List[Dict[str, Any]]]:
    """Every shard's rows, refused unless every planned render has one (a shard that never ran, or
    stopped between rows, would otherwise read as faces not found)."""
    from scripts import a10_run

    folder = a10.output_dir("classifier")
    paths = sorted(p for p in folder.glob("scores_*.jsonl") if p.stem[len("scores_"):].isdigit()) if folder.exists() else []
    if not paths:
        return None
    key = lambda r: (r["source"], r["stim_id"])  # noqa: E731
    rows = read_rows(paths, key, a10.design_hash())
    planned = [(source, stim) for source, stim, _store in a10_run.classifier_targets(stores=False)]
    require_complete(rows, planned, key, "A10.7 classifier")
    return rows


def anchor_estimate(P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float, human: np.ndarray, seed: int) -> Dict[str, Any]:
    from scripts import a4_analyse as an

    out = an.estimate(P, X_au, gender, lam, human, rng=np.random.default_rng(seed))
    out.pop("tau")
    return out


def run_classifier(args: argparse.Namespace) -> Dict[str, Any]:
    import pandas as pd

    from scripts import a4_analyse as an
    from scripts import a4_design as d
    from scripts import a9_analyse as a9an
    from scripts import a9_design as a9

    rows = classifier_rows()
    if rows is None:
        raise SystemExit("No classifier scores.")
    d.check_manifest(A4_MANIFEST)
    a9.check_manifest(A9_MANIFEST)
    options = list(d.OPTIONS["basic"])
    soft = {(r["source"], r["stim_id"]): np.array(a10.classifier_options(r["probabilities"], options))
            for r in rows if r["face_found"]}
    hard = {(r["source"], r["stim_id"]): np.array(a10.hard_choice(r["probabilities"], options))
            for r in rows if r["face_found"]}
    payload = header("classifier", [A4_HUMAN, A9_HUMAN])
    payload.update(classifier=a10.CLASSIFIER["name"], readouts={"soft": a10.CLASSIFIER["probabilities"],
                                                                "hard": a10.CLASSIFIER["sensitivity"]})
    manifest4 = pd.read_csv(A4_MANIFEST).to_dict("records")
    store4 = load_json(A4_HUMAN)
    datasets: Dict[str, Any] = {}
    for dataset in ("basic_WC", "basic_EA"):
        main = [r for r in manifest4 if r["set"] == "main" and r["dataset"] == dataset]
        kept = [r for r in main if ("a4", r["stim_id"]) in soft]
        _ids, X_au, gender = an.design(kept)
        human, lam = an.human_matrix(store4, dataset)
        entry: Dict[str, Any] = {"n_main": len(main), "share_lost": 1 - len(kept) / len(main)}
        entry["lost_ok"] = entry["share_lost"] <= a10.CLASSIFIER["max_lost_share"]
        for name, table in (("soft", soft), ("hard", hard)):
            P = np.vstack([table[("a4", r["stim_id"])] for r in kept])
            entry[name] = anchor_estimate(P, X_au, gender, lam, human, d.SEED)
        datasets[dataset] = entry
    statistic, design, _ = a9an.recovery_choice(A9_RECOVERY)
    manifest9 = pd.read_csv(A9_MANIFEST).to_dict("records")
    store9 = load_json(A9_HUMAN)
    entry = {"design": design}
    for name, table in (("soft", soft), ("hard", hard)):
        responses = {stim: p for (source, stim), p in table.items() if source == "a9"}
        kept, P, gender, lost, _per_face = a9an.configuration_responses(responses, manifest9, design)
        _ids, X_au, _g = an.design(kept)
        human, lam = an.human_matrix(store9, a9.DATASET)
        entry.update(share_lost=lost, lost_ok=lost <= a10.CLASSIFIER["max_lost_share"])
        entry[name] = anchor_estimate(P, X_au, gender, lam, human, a9.SEED)
    datasets[a9.DATASET] = entry
    payload.update(statistic="residual", datasets=datasets,
                   note="descriptive: a reference point on the residual CEA scale, with no gates and no decision")
    write("classifier", payload, args.output)
    return payload


# --------------------------------------------------------------------------
# A10.3: answers against cues across models
# --------------------------------------------------------------------------


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def across_models(table: Mapping[str, Mapping[str, float]], measure: str, cea_key: str, draws: int, seed: int) -> Dict[str, Any]:
    """Spearman correlation across models, with a percentile bootstrap over models."""
    names = sorted(m for m, row in table.items() if row.get(measure) is not None and row.get(cea_key) is not None)
    x = np.array([table[m][measure] for m in names], float)
    y = np.array([table[m][cea_key] for m in names], float)
    out: Dict[str, Any] = {"models": names, "n": len(names)}
    if len(names) < a10.CROSS_MODEL["min_models"]:
        out["rho"] = None
        out["note"] = f"fewer than {a10.CROSS_MODEL['min_models']} models: not reported"
        return out
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        i = rng.integers(0, len(names), len(names))
        boot.append(spearman(x[i], y[i]))
    boot = np.asarray(boot)
    out.update(rho=spearman(x, y), ci=[float(v) for v in np.nanquantile(boot, [0.025, 0.975])],
               draws_undefined=int(np.isnan(boot).sum()))
    return out


def answer_measures(rows: Sequence[Mapping[str, Any]], human_trials: Mapping[str, Any]) -> Dict[str, float]:
    """E4's answer-level measures on a model's own-face crop cells (frozen E4 code)."""
    import icml_exploratory as ie

    a3 = ie.frozen_a3()
    ids3, R, _, _, real_items, _ = ie.a3_matrices(rows, a3)
    by_item: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        if row["status"] == "ok" and row["condition"] == "real" and row["trial_id"] in real_items:
            by_item.setdefault(row["trial_id"], []).append(row)
    dists = np.array([ie.softmax_mean(by_item[k], human_trials[k]["human_options"]) for k in ids3])
    metrics = ie.answer_metrics(
        dists, ie.human_matrix(human_trials, ids3),
        np.array([human_trials[k]["human_options"].index(human_trials[k]["human_target_label"]) for k in ids3]),
        R.mean(axis=0), [ie.actor_of(k) for k in ids3], [human_trials[k]["human_options"] for k in ids3])
    return {k: metrics[k]["value"] for k in ("r_p_acted_label", "mean_js_divergence_bits", "modal_agreement",
                                             "error_consistency")}


def crop_pattern_scores(cells: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, float]:
    """E10(b)'s residualised pattern score on each model's crop cells (frozen E10 code).

    E10 reads A3 cells from a fixed path pattern; here it reads the merged A10 cells instead,
    written to a scratch folder, by pointing that pattern there for the call."""
    import tempfile

    import icml_exploratory as ie
    import icml_exploratory_e8_e11 as e811

    if not cells:
        return {}
    scc, scf = e811.stage2_modules()
    an = e811.frozen_a4()
    human = scc.load_human(ie.HUMAN)
    human_trials = ie.human_trials()
    ids, tables = e811.stage2_tables(scc, scf, human)
    lam = scc.choose_lambda(scc.build_design(human, tables["composite"]))
    out = {}
    original = ie.A3_CELLS
    with tempfile.TemporaryDirectory() as tmp:
        for model, rows in cells.items():
            path = Path(tmp) / f"cells_{model}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        try:
            ie.A3_CELLS = str(Path(tmp) / "cells_{m}.jsonl")
            for model in cells:
                table, complete = e811.crop_responses(model, human_trials, scc)
                kept = [t for t in ids if t in set(complete)]
                part = e811.stage2_run(scf, human, table, kept, tables["composite"], lam, an.remove_common, scc._pearson)
                out[model] = float(part["residual"]["score"])
        finally:
            ie.A3_CELLS = original
    return out


def run_cross_model(args: argparse.Namespace) -> Dict[str, Any]:
    human_trials = load_json(HUMAN_TRIALS)["trials"]
    locked_a3, a4, e4, e10 = load_json(A3_SUMMARY), load_json(A4_SUMMARY), load_json(E4_OUTPUT), load_json(E10_OUTPUT)
    inputs = [A3_SUMMARY, A4_SUMMARY, E4_OUTPUT, E10_OUTPUT]
    table: Dict[str, Dict[str, Any]] = {}
    for model in a10.LOCKED_MODELS:
        e = locked_a3[model]
        row = {"source": "locked A3, A4, E4 and E10", "accuracy_real": e["accuracy_real"],
               "delta_real_minus_mismatch": e["delta_real_minus_mismatch"],
               "rho_ptarget_human": e["secondary"]["rho_ptarget_human"],
               "crop_residual_pattern_score": e10["models"][model]["crop_input_A3"]["residual"]["score"]}
        row.update({k: e4["single_face_A3"][model][k]["value"] for k in ("r_p_acted_label", "mean_js_divergence_bits",
                                                                          "modal_agreement", "error_consistency")})
        for dataset in a10.CROSS_MODEL["cea"]:
            entry = a4["datasets"][dataset].get(model)
            row[f"{dataset}_residual_cea"] = entry["residual"]["cfa"] if entry else None
        table[model] = row
    molmo = a10.output_dir("summary") / "molmo2_a4.json"
    if molmo.exists() and load_json(molmo)["consistency"]["pass"]:
        if sha256(args.molmo2_a4_summary) != load_json(molmo)["rerun_summary_sha256"]:
            raise SystemExit(f"{args.molmo2_a4_summary} is not the rerun summary that A10.1 checked.")
        rerun = load_json(args.molmo2_a4_summary)
        for dataset in a10.CROSS_MODEL["cea"]:
            table["molmo2"][f"{dataset}_residual_cea"] = rerun["datasets"][dataset]["molmo2"]["residual"]["cfa"]
        inputs += [molmo, args.molmo2_a4_summary]
    stage_a = a10.output_dir("summary") / "stage_a.json"
    stage_b = a10.output_dir("summary") / "stage_b_a4.json"
    if stage_a.exists():
        sa = load_json(stage_a)
        sb = load_json(stage_b)["datasets"] if stage_b.exists() else {}
        inputs += [stage_a, stage_b]
        panel_cells = {}
        for model, e in sa["models"].items():
            rows = read_rows(shard_paths(a10.output_dir("stage_a"), model), a3_key, a10.design_hash())
            panel_cells[model] = rows
            row = {"source": "A10 Stage A and B", "accuracy_real": e["accuracy_real"],
                   "delta_real_minus_mismatch": e["delta_real_minus_mismatch"],
                   "rho_ptarget_human": e["secondary"]["rho_ptarget_human"], **answer_measures(rows, human_trials)}
            for dataset in a10.CROSS_MODEL["cea"]:
                entry = sb.get(dataset, {}).get(model)
                row[f"{dataset}_residual_cea"] = entry["residual"]["cfa"] if entry else None
            table[model] = row
        for model, score in crop_pattern_scores(panel_cells).items():
            table[model]["crop_residual_pattern_score"] = score
    payload = header("cross_model", inputs)
    draws, seed = a10.CROSS_MODEL["bootstrap_draws"], a10.SEED
    payload.update(table=table, correlations={
        dataset: {m: across_models(table, m, f"{dataset}_residual_cea", draws, seed) for m in a10.CROSS_MODEL["answer_measures"]}
        for dataset in a10.CROSS_MODEL["cea"]},
        note="descriptive: what answer-level measures fail to predict across these models, not a population estimate")
    write("cross_model", payload, args.output)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="part", required=True)
    p = sub.add_parser("molmo2")
    p.add_argument("--amendment", choices=("a4", "a9"), required=True)
    p.add_argument("--rerun_output", type=Path, default=None,
                   help="where the frozen analysis writes its rerun (default results/a10/molmo2/<amendment>_summary.json)")
    p.add_argument("--cells_dir", type=Path, default=None, help="the cells (default: the frozen runner's folder)")
    p = sub.add_parser("stage_b")
    p.add_argument("--amendment", choices=("a4", "a9"), required=True)
    for name in ("stage_a", "wording", "prototypes", "classifier"):
        sub.add_parser(name)
    for name in ("stage_a", "stage_b", "wording", "prototypes"):
        sub.choices[name].add_argument(
            "--not_complete", nargs="*", default=[],
            help="at the deadline only: sets whose cells are not complete (models; for wording, <model>_<W1|W2>). "
                 "They enter Holm at p = 1. A complete set cannot be named.")
    p = sub.add_parser("cross_model")
    p.add_argument("--molmo2_a4_summary", type=Path, default=ROOT / "results/a10/molmo2/a4_summary.json")
    for p in sub.choices.values():
        p.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    a10.check_code_pins(require=True)  # A10's own code, as frozen: an edited analysis does not run
    a10.check_pins(cluster=True, analysis=True)
    {"molmo2": run_molmo2, "stage_a": run_stage_a, "stage_b": run_stage_b, "wording": run_wording,
     "prototypes": run_prototypes, "classifier": run_classifier, "cross_model": run_cross_model}[args.part](args)


if __name__ == "__main__":
    main()
