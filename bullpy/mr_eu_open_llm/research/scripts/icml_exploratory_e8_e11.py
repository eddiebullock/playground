#!/usr/bin/env python
"""Exploratory E8 to E11 for the ICML 2027 version (DECISIONS 2026-12-13, decisions table row 109).

Post hoc and descriptive. Each was defined in DECISIONS, with its details, its stop checks and what
was already known, before it ran. They read only locked outputs and the public human data, never
write into a frozen output, never enter a Holm family and never change a class or a locked number.

    python research/scripts/icml_exploratory_e8_e11.py e8    # Stage 3 decisions at other bounds
    python research/scripts/icml_exploratory_e8_e11.py e9    # lambda_min of the Stage 2 design
    python research/scripts/icml_exploratory_e8_e11.py e10   # Stage 2 score without the shared profile; crop
    python research/scripts/icml_exploratory_e8_e11.py e11   # individual observers and a textbook matrix

Each writes research/reproduction/icml_e<n>_<name>.json with the sha256 of this script and of every
input. Frozen code is imported, never edited: the A4 rule's inputs, residual operator and cosine
(scripts/a4_analyse.py, checked against its a4-freeze pin by cuealign._frozen), the Stage 2 route
(research/scripts/same_clip_family_analysis.py and same_clip_cue_analysis.py), and the human
per-subject fits (research/scripts/human_au_effects.py, also pinned).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402  (puts the repository root, src and research/scripts on sys.path)

ROOT = ie.ROOT
SEED = ie.SEED
DECISION = "DECISIONS 2026-12-13, four further exploratory analyses E8 to E11 (decisions table row 109)"

A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
AU_CSV = ROOT / "research/reproduction/eu_au_measures.csv"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"
STAGE2_LOCKED = "research/reproduction/same_clip_family_model_{m}.json"
STAGE2_CODE = (ROOT / "research/scripts/same_clip_family_analysis.py", ROOT / "research/scripts/same_clip_cue_analysis.py")

ALPHA = 0.05
BOUNDS = (0.20, 0.25, 0.30, 0.35, 0.40)
FROZEN_BOUND = 0.30
N_PERM = 4_999
STAGE3_MODELS = ("gemma4", "qwen3vl")
HUMAN_MATRIX_TOLERANCE = 1e-4


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {
        "what": what,
        "exploratory": True,
        "defined_in": DECISION,
        "script": ie.rel(Path(__file__)),
        "script_sha256": ie.sha256(Path(__file__)),
        "input_sha256": {ie.rel(p): ie.sha256(p) for p in inputs},
    }


def frozen_a4():
    """scripts/a4_analyse.py, after cuealign checks it and a4_design.py against their a4-freeze pins."""
    from cuealign import _frozen

    return _frozen.a4()[0]


def stage2_modules():
    import same_clip_cue_analysis as scc
    import same_clip_family_analysis as scf

    return scc, scf


# ---------------------------------------------------------------- E8: other bounds


def decide_at(gates: Mapping[str, Any], p_signal: float, p_holm: float, value: float, ci: Sequence[float],
              r_s: float, bound: float) -> str:
    """The frozen three-way rule with the bound as a parameter.

    As scripts/a4_analyse.decide, plus the pre-data ruling (DECISIONS 2026-11-12) that a cell meeting
    both Aligned and Not aligned is Inconclusive. At 0.30 this is the rule every locked decision used.
    """
    if not gates or not all(v is True for v in gates.values()):
        return "Inconclusive"
    if not p_signal < ALPHA:
        return "Inconclusive"
    aligned = p_holm < ALPHA and value >= bound and ci[0] > 0
    not_aligned = r_s > 0 and ci[1] / np.sqrt(r_s) < bound
    if aligned and not_aligned:
        return "Inconclusive"
    if aligned:
        return "Aligned"
    if not_aligned:
        return "Not aligned"
    return "Inconclusive"


def stage3_cells(a4: Mapping[str, Any], a9: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every locked Stage 3 cell with a preregistered decision, A4 then A9."""
    cells = []
    for dataset, by_model in a4["datasets"].items():
        for model in STAGE3_MODELS:
            if model in by_model:
                cells.append({"amendment": "A4", "dataset": dataset, "model": model, "entry": by_model[model]})
    for model in STAGE3_MODELS:
        if model in a9["models"]:
            cells.append({"amendment": "A9", "dataset": "second_sample", "model": model, "entry": a9["models"][model]})
    return cells


def bound_grid(entry: Mapping[str, Any], bounds: Sequence[float] = BOUNDS) -> Dict[str, str]:
    r = entry["residual"]
    return {f"{c:.2f}": decide_at(entry["gates"], entry["p_signal"], entry["p_holm"], r["cfa"], r["ci"], r["r_s"], c)
            for c in bounds}


def run_e8(output: Path | None = None) -> Dict[str, Any]:
    a4 = json.loads(A4_SUMMARY.read_text(encoding="utf-8"))
    a9 = json.loads(A9_SUMMARY.read_text(encoding="utf-8"))
    payload = header("E8: the preregistered Stage 3 decisions recomputed at bounds .20 to .40, every other input locked",
                     [A4_SUMMARY, A9_SUMMARY])
    rows = []
    for cell in stage3_cells(a4, a9):
        e = cell["entry"]
        grid = bound_grid(e)
        if grid[f"{FROZEN_BOUND:.2f}"] != e["decision"]:
            raise SystemExit(f"{cell['amendment']} {cell['dataset']} {cell['model']}: the rule at .30 gives "
                             f"{grid[f'{FROZEN_BOUND:.2f}']}, the locked decision is {e['decision']}")
        r = e["residual"]
        rows.append({"amendment": cell["amendment"], "dataset": cell["dataset"], "model": cell["model"],
                     "locked_decision": e["decision"], "residual_cea": r["cfa"], "ci": r["ci"], "r_s": r["r_s"],
                     "corrected_upper": r["ci"][1] / np.sqrt(r["r_s"]) if r["r_s"] > 0 else None,
                     "p_holm": e["p_holm"], "gates_pass": all(v is True for v in e["gates"].values()),
                     "p_signal": e["p_signal"], "decision_by_bound": grid})
    payload.update(bounds=list(BOUNDS), frozen_bound=FROZEN_BOUND, cells=rows,
                   reproduces_every_locked_decision_at_frozen_bound=True)
    payload["path"] = str(ie.write("icml_e8_bound_sensitivity.json", payload, output))
    return payload


# ---------------------------------------------------------------- E9: spectrum of the Stage 2 design


def spectrum(X: np.ndarray) -> Dict[str, Any]:
    """Eigenvalues of the correlation matrix of the columns of X, smallest first."""
    C = np.corrcoef(np.asarray(X, float), rowvar=False)
    ev = np.linalg.eigvalsh(C)
    return {"eigenvalues": [float(v) for v in ev], "lambda_min": float(ev[0]), "lambda_max": float(ev[-1]),
            "condition_number": float(ev[-1] / ev[0]), "bound_factor": float(1 / ev[0])}


def stage2_tables(scc, scf, human) -> tuple:
    """The frozen confirmatory cue tables: four families on the frames the composite showed at 1 fps."""
    a, b, composite = scf.pair_tables(AU_CSV, None, list(scf.CUE_SETS["families"]), frame_set="model_1fps")
    ids = sorted(set(a.index) & set(b.index) & set(human.trial_id))
    return ids, {"composite": composite.loc[ids], "first": a.loc[ids], "second": b.loc[ids]}


def run_e9(output: Path | None = None) -> Dict[str, Any]:
    scc, scf = stage2_modules()
    human = scc.load_human(ie.HUMAN)
    ids, tables = stage2_tables(scc, scf, human)
    payload = header("E9: eigenvalues of the cue correlation of the Stage 2 design as frozen (four AU families, "
                     "residualised on category and actor), on the human responses over all clips",
                     [ie.HUMAN, AU_CSV, *STAGE2_CODE])
    out = {}
    for key, table in tables.items():
        design = scc.build_design(human, table)
        out[key] = {"n_clips": len(design.trial_ids), "cues": list(design.cues), "spec": design.spec,
                    **spectrum(design.X)}
    payload["cue_inputs"] = out
    payload["path"] = str(ie.write("icml_e9_stage2_spectrum.json", payload, output))
    return payload


# ---------------------------------------------------------------- E10: Stage 2 without the shared profile


def residual_pattern(B: np.ndarray, reference: np.ndarray, null: np.ndarray, remove_common, pearson) -> Dict[str, Any]:
    """Pearson correlation of R(B) and R(reference), with its one-sided P against the same null matrices,
    each residualised with its own mean profile."""
    r_ref = remove_common(np.asarray(reference, float))
    score = pearson(remove_common(np.asarray(B, float)), r_ref)
    scores = np.array([pearson(remove_common(np.asarray(N, float)), r_ref) for N in null])
    return {"score": float(score), "p": float((1 + (scores >= score).sum()) / (len(scores) + 1)),
            "null_sd": float(scores.std(ddof=1)), "n_null": int(len(scores))}


def crop_responses(model: str, human_trials: Mapping[str, Mapping[str, Any]], scc) -> tuple:
    """A3 responses in the load_human format: exact option probabilities averaged over the five rotations,
    on the clips with a complete set of ok real cells."""
    import pandas as pd

    rows = ie.frozen_a3().read_cells(ROOT / ie.A3_CELLS.format(m=model))["rows"]
    by_item: Dict[str, Dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        if row["status"] != "ok" or row["condition"] != "real":
            continue
        cells = by_item.setdefault(row["trial_id"], {})
        if row["rotation"] in cells:
            raise ValueError(f"duplicate A3 real cell {row['trial_id']} rotation {row['rotation']}")
        cells[row["rotation"]] = row
    complete = sorted(k for k, cells in by_item.items() if sorted(cells) == list(ie.ROTATIONS))
    table = []
    for k in complete:
        options = human_trials[k]["human_options"]
        dist = ie.softmax_mean([by_item[k][r] for r in ie.ROTATIONS], options)
        for option, value in zip(options, dist):
            table.append({"trial_id": k, "actor": scc.actor_of(k), "category": human_trials[k]["human_target_label"],
                          "option": scc.norm_label(option), "p": float(value), "n": 1})
    return pd.DataFrame(table), complete


def stage2_run(scf, human, responses, kept: Sequence[str], table, lam: float, remove_common, pearson) -> Dict[str, Any]:
    res = scf.frozen_route(human[human.trial_id.isin(kept)], responses[responses.trial_id.isin(kept)],
                           {"composite": table.loc[list(kept)]}, n_perm=N_PERM, seed=SEED,
                           scheme="within_category", lams={"composite": lam})["composite"]
    raw = res["pattern"]
    return {"n_clips": len(kept), "lam": res["lam"],
            "raw": {"score": float(raw["score"]), "p": float(raw["p"]), "null_sd": float(raw["null_sd"])},
            "residual": residual_pattern(res["B"], res["reference"], res["res"]["null"], remove_common, pearson),
            "B": res["B"]}


def e10_model(model: str, scc, scf, human, ids, tables, lam, an, a1, human_trials) -> Dict[str, Any]:
    locked = json.loads((ROOT / STAGE2_LOCKED.format(m=model)).read_text(encoding="utf-8"))["composite"]
    paths = [ROOT / a1.EVAL.format(m=model, r=r, c="real") for r in ie.ROTATIONS]
    responses = scc.load_rotation_run(paths, ie.HUMAN, allow_partial=False)
    counts, present = responses.attrs["rotations_by_trial"], set(responses.trial_id)
    kept = [t for t in ids if t in present and counts.get(t, 0) == len(scc.ROTATIONS)]
    composite = stage2_run(scf, human, responses, kept, tables["composite"], lam, an.remove_common, scc._pearson)
    checks = {"score": round(composite["raw"]["score"], 5) == locked["score"],
              "p": round(composite["raw"]["p"], 5) == locked["p"],
              "lam": composite["lam"] == locked["lam"],
              "beta": np.round(composite["B"], 4).tolist() == locked["beta"]}
    if not all(checks.values()):
        raise SystemExit(f"{model}: the rebuilt composite route does not reproduce the locked Stage 2 output: {checks}")
    crop_table, complete = crop_responses(model, human_trials, scc)
    kept_crop = [t for t in ids if t in set(complete)]
    crop = stage2_run(scf, human, crop_table, kept_crop, tables["composite"], lam, an.remove_common, scc._pearson)
    reading = ("survives removal of the shared profile" if composite["residual"]["p"] < ALPHA
               else "rests on the shared profile")
    for part in (composite, crop):
        part.pop("B")
    return {"composite_input_A1": {**composite, "reproduces_locked": checks, "reading": reading},
            "crop_input_A3": crop}


def run_e10(output: Path | None = None, models: Sequence[str] = ie.MODELS) -> Dict[str, Any]:
    scc, scf = stage2_modules()
    an, a1 = frozen_a4(), ie.frozen_a1()
    human = scc.load_human(ie.HUMAN)
    human_trials = ie.human_trials()
    ids, tables = stage2_tables(scc, scf, human)
    lam = scc.choose_lambda(scc.build_design(human, tables["composite"]))
    inputs = [ie.HUMAN, AU_CSV, *STAGE2_CODE]
    for m in models:
        inputs += [ROOT / a1.EVAL.format(m=m, r=r, c="real") for r in ie.ROTATIONS]
        inputs += [ROOT / ie.A3_CELLS.format(m=m), ROOT / STAGE2_LOCKED.format(m=m)]
    payload = header("E10: the Stage 2 family pattern score with each slope matrix's own mean profile across "
                     "families removed (the residual CEA operator), on the composite input as frozen and on the "
                     "A3 crop input, against the frozen null draws", inputs)
    payload.update(n_permutations=N_PERM, seed=SEED, null_scheme="within_category", cue_input="composite",
                   frame_set="model_1fps", alpha=ALPHA,
                   crop_cue_note="no cue table exists for the crop's single apex frame; the crop uses the cue "
                                 "tables of the composite input")
    payload["models"] = {m: e10_model(m, scc, scf, human, ids, tables, lam, an, a1, human_trials) for m in models}
    payload["path"] = str(ie.write("icml_e10_stage2_residual.json", payload, output))
    return payload


# ---------------------------------------------------------------- E11: anchors on the residual CEA scale


def leave_one_out(mats: np.ndarray, remove_common, cosine) -> np.ndarray:
    """Residual CEA of each subject's matrix with the mean of the other subjects' matrices."""
    n = len(mats)
    total = mats.sum(axis=0)
    return np.array([cosine(remove_common(mats[i]), remove_common((total - mats[i]) / (n - 1))) for i in range(n)])


def prototype_matrix(labels: Sequence[str], families: Sequence[str], classic: Mapping[str, Sequence[str]]) -> np.ndarray:
    """1 where a family is in a label's prototype, 0 elsewhere ("other" all 0), each column centred over labels."""
    proto = np.zeros((len(labels), len(families)))
    for i, label in enumerate(labels):
        for au in classic.get(label, ()):
            proto[i, list(families).index(au)] = 1.0
    return proto - proto.mean(axis=0, keepdims=True)


def describe(values: np.ndarray) -> Dict[str, Any]:
    q = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {"n": int(len(values)), "min": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "max": float(q[4]), "mean": float(values.mean())}


def run_e11(output: Path | None = None) -> Dict[str, Any]:
    import human_au_effects as hae

    an = frozen_a4()
    store = json.loads(A4_HUMAN.read_text(encoding="utf-8"))
    a4 = json.loads(A4_SUMMARY.read_text(encoding="utf-8"))
    frames, _ = hae.load_zip(SNOEK_ZIP)
    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    if list(an.FAMILIES) != list(hae.FAMILIES):
        raise SystemExit("family order differs between the A4 analysis and the human effects")
    payload = header("E11: anchors on the residual CEA scale: each human observer against the mean of the others, "
                     "and a textbook prototype matrix against the human matrices", [SNOEK_ZIP, A4_HUMAN, A4_SUMMARY])
    individuals, prototypes = {}, {}
    for key, (frame, label_col) in frames.items():
        labels = hae.LABEL_ORDER[label_col]
        locked, lam = an.human_matrix(store, key)
        subs, _, dos, _ = hae.fit_subject_effects(frame, labels, label_col, lam)
        mats = dos[:, :, fam]
        gap = float(np.abs(mats.mean(axis=0) - locked).max())
        if gap > HUMAN_MATRIX_TOLERANCE:
            raise SystemExit(f"{key}: the subjects' mean differs from the locked human matrix by {gap}")
        values = leave_one_out(mats, an.remove_common, an.cosine)
        models = {m: {"locked_residual_cea": a4["datasets"][key][m]["residual"]["cfa"],
                      "share_of_subjects_below": float(np.mean(values < a4["datasets"][key][m]["residual"]["cfa"]))}
                  for m in STAGE3_MODELS if m in a4["datasets"][key]}
        individuals[key] = {"ridge_lambda": lam, "max_gap_to_locked_human_matrix": gap,
                            "subjects": describe(values), "models": models,
                            "values": [float(v) for v in values], "subject_ids": [str(s) for s in subs]}
        if label_col == "emotion":
            proto = prototype_matrix(labels, hae.FAMILIES, hae.CLASSIC)
            prototypes[key] = {"residual_cea": an.cosine(an.remove_common(proto), an.remove_common(locked)),
                               "raw_cea": an.cosine(proto, locked)}
    payload.update(individual_observers=individuals, textbook_prototypes=prototypes,
                   prototype_source="research/scripts/human_au_effects.py CLASSIC (written before any estimate)",
                   second_sample="not included: its subject-level fits are not part of the locked pipeline used here")
    payload["path"] = str(ie.write("icml_e11_cea_anchors.json", payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("analysis", choices=("e8", "e9", "e10", "e11"))
    args = parser.parse_args(argv)
    out = {"e8": run_e8, "e9": run_e9, "e10": run_e10, "e11": run_e11}[args.analysis]()
    print(out["path"])


if __name__ == "__main__":
    main()
