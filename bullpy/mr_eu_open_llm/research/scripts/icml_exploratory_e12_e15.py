#!/usr/bin/env python
"""Exploratory E12 to E15 for the ICML 2027 version (DECISIONS 2026-12-22, decisions table row 113).

Post hoc and descriptive. Each was defined in DECISIONS, with its details, its stop checks, its
reading and what was already known, before it ran. They read only locked outputs, locked cells and
the public human data, never write into a frozen output, never enter a Holm family and never change
a class or a locked number.

    python research/scripts/icml_exploratory_e12_e15.py e12   # model matrices against the prototype matrix
    python research/scripts/icml_exploratory_e12_e15.py e13   # residual CEA across observer groups
    python research/scripts/icml_exploratory_e12_e15.py e14   # intervals that resample observers as well
    python research/scripts/icml_exploratory_e12_e15.py e15   # the Not aligned bound with human reliability

Each writes research/reproduction/icml_e<n>_<name>.json with the sha256 of this script and of every
input. Frozen code is imported, never edited: each model matrix is rebuilt from the locked cells by
scripts/a4_analyse.py (checked against its a4-freeze pin by cuealign._frozen) and, for the second
sample, by the functions scripts/a9_analyse.py calls (checked against A9's code and input pins); the
per-subject human fits are research/scripts/human_au_effects.py's (also pinned); the prototype matrix
and the three-way rule are E11's and E8's (research/scripts/icml_exploratory_e8_e11.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402  (puts the repository root, src and research/scripts on sys.path)
import icml_exploratory_e8_e11 as e811  # noqa: E402

ROOT = ie.ROOT
SEED = ie.SEED
DECISION = "DECISIONS 2026-12-22, four further exploratory analyses E12 to E15 (decisions table row 113)"

A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A9_MANIFEST = ROOT / "results/a9/manifest.csv"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
A9_HUMAN = ROOT / "research/reproduction/a9_human_target.json"
A4_CEILING = ROOT / "research/reproduction/a4_human_ceiling.json"
A9_CEILING = ROOT / "research/reproduction/a9_human_ceiling.json"
E11_OUTPUT = ROOT / "research/reproduction/icml_e11_cea_anchors.json"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"

STAGE3_MODELS = e811.STAGE3_MODELS
BOUND = e811.FROZEN_BOUND  # the frozen bound c = .30
CEA_TOLERANCE = 1e-9  # a rebuilt matrix must give the locked residual CEA to within this
HUMAN_MATRIX_TOLERANCE = e811.HUMAN_MATRIX_TOLERANCE  # 1e-4, as E11
PROTOTYPE_CHECK_TOLERANCE = 1e-12  # the prototype matrix must give E11's locked values
PROTOTYPE_LIMIT = 0.10  # E12's reading
CROSS_LOW, CROSS_HIGH = 0.10, 0.30  # E13's reading
E14_DRAWS = 2_000
PROTOTYPE_DATASETS = ("basic_WC", "basic_EA")
SECOND_SAMPLE = "second_sample"


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {
        "what": what,
        "exploratory": True,
        "defined_in": DECISION,
        "script": ie.rel(Path(__file__)),
        "script_sha256": ie.sha256(Path(__file__)),
        "input_sha256": {ie.rel(p): ie.sha256(p) for p in inputs},
    }


def load(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frozen_a4():
    """scripts/a4_analyse.py and scripts/a4_design.py, after cuealign checks them against their a4-freeze pins."""
    from cuealign import _frozen

    return _frozen.a4()


def a4_shards() -> List[Path]:
    an = frozen_a4()[0]
    return [p for m in STAGE3_MODELS for p in an.shard_files(ROOT / "results/a4", m)]


def a9_shards() -> List[Path]:
    an = frozen_a4()[0]
    return [p for m in STAGE3_MODELS for p in an.shard_files(ROOT / "results/a9", m)]


def residual_cea(a: np.ndarray, b: np.ndarray, remove_common: Callable, cosine: Callable) -> float:
    """The frozen residual CEA: cosine of the two matrices, each with its own mean profile removed."""
    return float(cosine(remove_common(np.asarray(a, float)), remove_common(np.asarray(b, float))))


# ---------------------------------------------------------------- model matrices from the locked cells


def rebuilt(name: str, P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float, human: np.ndarray,
            entry: Mapping[str, Any], an) -> Dict[str, Any]:
    """Fit the effect matrix with the frozen fit_tau; stop unless it gives the locked residual CEA."""
    tau = an.fit_tau(P, X_au, gender, lam)
    value = residual_cea(tau, human, an.remove_common, an.cosine)
    locked = float(entry["residual"]["cfa"])
    gap = abs(value - locked)
    if not gap <= CEA_TOLERANCE:
        raise SystemExit(f"{name}: the rebuilt matrix gives residual CEA {value!r}, the locked value is {locked!r}")
    return {"P": P, "X_au": X_au, "gender": gender, "lam": float(lam), "tau": tau, "human": human,
            "locked_residual_cea": locked, "locked_ci": [float(v) for v in entry["residual"]["ci"]],
            "locked_r_s": float(entry["residual"]["r_s"]), "locked_decision": entry["decision"],
            "rebuilt_gap": float(gap), "n_stimuli": int(len(P))}


def check_labels(store: Mapping[str, Any], dataset: str, wanted: Sequence[str]) -> None:
    got = list(store["datasets"][dataset]["labels"])
    if got != list(wanted):
        raise SystemExit(f"{dataset}: the human matrix's labels {got} are not the design's {list(wanted)}")


def a4_fits(datasets: Sequence[str]) -> tuple:
    """Each model's matrix on each dataset, as the frozen analyse_dataset builds it: the main set, the stimuli
    with a complete rotation set, the frozen design and fit_tau at the human ridge strength."""
    an, d = frozen_a4()
    if d.STATISTIC != "residual":
        raise SystemExit(f"A4's confirmatory statistic is {d.STATISTIC}, not residual")
    _an, _d, manifest, cells = ie.a4_inputs()
    a4 = load(A4_SUMMARY)
    if a4.get("statistic") != "residual":
        raise SystemExit("the locked A4 summary does not carry the residual statistic")
    store = load(A4_HUMAN)
    fits: Dict[str, Dict[str, Any]] = {}
    for dataset in datasets:
        task = d.TASK_OF[dataset]
        check_labels(store, dataset, d.HUMAN_LABELS[task])
        human, lam = an.human_matrix(store, dataset)
        main = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
        fits[dataset] = {}
        for m in STAGE3_MODELS:
            responses = an.stimulus_responses(cells[m], task)
            kept = [r for r in main if r["stim_id"] in responses]
            ids, X_au, gender = an.design(kept)
            P = np.vstack([responses[s] for s in ids])
            fits[dataset][m] = rebuilt(f"A4 {dataset} {m}", P, X_au, gender, lam, human, a4["datasets"][dataset][m], an)
    return an, d, fits


def a9_fits() -> tuple:
    """Each model's matrix on the second sample, by the functions scripts/a9_analyse.py calls, under the
    locked design (B: the mean over a configuration's four faces, gender 0)."""
    an, _d = frozen_a4()
    a9an, a9d, manifest9, cells9 = ie.a9_inputs()
    a9d.check_code_pins(require=True)
    a9d.check_pins()
    a9 = load(A9_SUMMARY)
    design = a9["design"]
    if design != a9d.DESIGN_SELECTED or a9.get("statistic") != "residual":
        raise SystemExit(f"the locked A9 summary has design {design} and statistic {a9.get('statistic')}")
    store9 = load(A9_HUMAN)
    check_labels(store9, a9d.DATASET, a9d.HUMAN_LABELS)
    human, lam = an.human_matrix(store9, a9d.DATASET)
    if lam != a9d.HUMAN_RIDGE:
        raise SystemExit(f"A9 human ridge {lam} is not the block's {a9d.HUMAN_RIDGE}")
    fits = {}
    for m in STAGE3_MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept, P, gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
        _ids, X_au, _g = an.design(kept)
        fits[m] = rebuilt(f"A9 {a9d.DATASET} {m}", P, X_au, gender, lam, human, a9["models"][m], an)
    return a9d, design, fits


def locked_fields(fit: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: fit[k] for k in ("locked_residual_cea", "locked_ci", "locked_r_s", "locked_decision", "rebuilt_gap",
                                "n_stimuli")}


# ---------------------------------------------------------------- E12: the prototype matrix


def prototype_unit(proto: np.ndarray, remove_common: Callable) -> np.ndarray:
    """p = R(P) / ||R(P)||_F."""
    r = remove_common(np.asarray(proto, float))
    size = float(np.linalg.norm(r))
    if size == 0:
        raise ValueError("the prototype matrix has no component left after its own mean profile is removed")
    return r / size


def remove_prototype(A: np.ndarray, p: np.ndarray, remove_common: Callable) -> np.ndarray:
    """A' = R(A) - <R(A), p>_F p."""
    r = remove_common(np.asarray(A, float))
    return r - float(np.sum(r * p)) * p


def prototype_removed_cea(A: np.ndarray, B: np.ndarray, p: np.ndarray, remove_common: Callable,
                          cosine: Callable) -> float:
    return float(cosine(remove_prototype(A, p, remove_common), remove_prototype(B, p, remove_common)))


def e12_reading(decision: str, value: float, limit: float = PROTOTYPE_LIMIT) -> Optional[str]:
    """The fixed reading: a label only where the locked decision is Aligned and the value is at or below .10."""
    return "largely the prototype pattern" if decision == "Aligned" and value <= limit else None


def e12_block(fits_by_model: Mapping[str, Mapping[str, Any]], proto: np.ndarray, an) -> Dict[str, Any]:
    p = prototype_unit(proto, an.remove_common)
    out = {}
    for m, fit in fits_by_model.items():
        value = prototype_removed_cea(fit["tau"], fit["human"], p, an.remove_common, an.cosine)
        out[m] = {**locked_fields(fit),
                  "residual_cea_with_prototype": residual_cea(fit["tau"], proto, an.remove_common, an.cosine),
                  "prototype_removed_cea": value,
                  "reading": e12_reading(fit["locked_decision"], value)}
    return out


def run_e12(output: Path | None = None) -> Dict[str, Any]:
    an, d, fits = a4_fits(PROTOTYPE_DATASETS)
    a9d, design, fits9 = a9_fits()
    e11 = load(E11_OUTPUT)
    classic = an.hae.CLASSIC
    protos, datasets, checks = {}, {}, {}
    for dataset in PROTOTYPE_DATASETS:
        labels = list(d.HUMAN_LABELS[d.TASK_OF[dataset]])
        proto = e811.prototype_matrix(labels, an.FAMILIES, classic)
        human = fits[dataset][STAGE3_MODELS[0]]["human"]
        value = residual_cea(proto, human, an.remove_common, an.cosine)
        locked = e11["textbook_prototypes"][dataset]["residual_cea"]
        if not abs(value - locked) <= PROTOTYPE_CHECK_TOLERANCE:
            raise SystemExit(f"{dataset}: the prototype matrix gives {value!r} with the human matrix, E11 gives {locked!r}")
        checks[dataset] = {"residual_cea_with_human": value, "e11_locked": locked, "gap": abs(value - locked)}
        protos[dataset] = proto
        datasets[dataset] = {"amendment": "A4", "labels": labels, "ridge_lambda": fits[dataset][STAGE3_MODELS[0]]["lam"],
                             "models": e12_block(fits[dataset], proto, an)}
    labels9 = list(a9d.HUMAN_LABELS)
    proto9 = e811.prototype_matrix(labels9, an.FAMILIES, classic)
    datasets[SECOND_SAMPLE] = {"amendment": "A9", "dataset_name": a9d.DATASET, "a9_design": design, "labels": labels9,
                               "ridge_lambda": fits9[STAGE3_MODELS[0]]["lam"], "models": e12_block(fits9, proto9, an)}
    if not (np.array_equal(protos["basic_WC"], protos["basic_EA"]) and np.array_equal(protos["basic_WC"], proto9)):
        raise SystemExit("the prototype matrices of the human groups compared for scale differ")
    p = prototype_unit(protos["basic_WC"], an.remove_common)
    h_wc, h_ea = fits["basic_WC"][STAGE3_MODELS[0]]["human"], fits["basic_EA"][STAGE3_MODELS[0]]["human"]
    h_9 = fits9[STAGE3_MODELS[0]]["human"]
    scale = {}
    for key, (a, b) in {"basic_WC_vs_basic_EA": (h_wc, h_ea), "second_sample_vs_basic_WC": (h_9, h_wc)}.items():
        scale[key] = {"residual_cea": residual_cea(a, b, an.remove_common, an.cosine),
                      "prototype_removed_cea": prototype_removed_cea(a, b, p, an.remove_common, an.cosine)}
    inputs = [A4_SUMMARY, A9_SUMMARY, A4_MANIFEST, A9_MANIFEST, A4_HUMAN, A9_HUMAN, E11_OUTPUT, *a4_shards(), *a9_shards()]
    payload = header("E12: each model's matrix against the textbook prototype matrix (residual CEA), and the "
                     "residual CEA with the human matrix once the prototype pattern is also removed", inputs)
    payload.update(
        prototype_source="research/scripts/human_au_effects.py CLASSIC (written before any estimate), built by E11's "
                         "prototype_matrix: 1 where a family is in a label's prototype, 0 elsewhere, \"other\" 0, "
                         "each column centred over labels",
        operator="p = R(P)/||R(P)||_F; A' = R(A) - <R(A), p>_F p; reported cos(M', H')",
        prototype_check_against_e11=checks, datasets=datasets, human_scale=scale,
        reading_rule="descriptive; where a model's locked decision is Aligned and its prototype-removed value is at "
                     "or below .10, \"largely the prototype pattern\"; otherwise the value is reported without a label",
        tolerance_rebuilt_residual_cea=CEA_TOLERANCE)
    payload["path"] = str(ie.write("icml_e12_prototype.json", payload, output))
    return payload


# ---------------------------------------------------------------- E13: across observer groups


def cross_group_grid(tau_wc: np.ndarray, tau_ea: np.ndarray, human_wc: np.ndarray, human_ea: np.ndarray,
                     remove_common: Callable, cosine: Callable) -> Dict[str, float]:
    """Residual CEA of each render set's model matrix with each group's human matrix, and of the two model matrices."""
    def rc(a, b):
        return residual_cea(a, b, remove_common, cosine)

    return {"wc_renders_vs_wc_human": rc(tau_wc, human_wc), "wc_renders_vs_ea_human": rc(tau_wc, human_ea),
            "ea_renders_vs_wc_human": rc(tau_ea, human_wc), "ea_renders_vs_ea_human": rc(tau_ea, human_ea),
            "wc_renders_vs_ea_renders": rc(tau_wc, tau_ea)}


def e13_reading(grid: Mapping[str, float], low: float = CROSS_LOW, high: float = CROSS_HIGH) -> str:
    """The fixed reading. "Follows the human target": both values with the WC human matrix below .10 and both with
    the EA human matrix at least .30. "Follows the avatar set": both values with the WC renders below .10 and both
    with the EA renders at least .30, whichever human matrix is used. Otherwise "not resolved"."""
    with_wc_human = (grid["wc_renders_vs_wc_human"], grid["ea_renders_vs_wc_human"])
    with_ea_human = (grid["wc_renders_vs_ea_human"], grid["ea_renders_vs_ea_human"])
    with_wc_renders = (grid["wc_renders_vs_wc_human"], grid["wc_renders_vs_ea_human"])
    with_ea_renders = (grid["ea_renders_vs_wc_human"], grid["ea_renders_vs_ea_human"])
    if all(v < low for v in with_wc_human) and all(v >= high for v in with_ea_human):
        return "follows the human target"
    if all(v < low for v in with_wc_renders) and all(v >= high for v in with_ea_renders):
        return "follows the avatar set"
    return "not resolved"


def run_e13(output: Path | None = None) -> Dict[str, Any]:
    an, d, fits = a4_fits(frozen_a4()[1].DATASETS)
    a4 = load(A4_SUMMARY)
    tasks = {}
    for task in ("basic", "conversational"):
        wc, ea = f"{task}_WC", f"{task}_EA"
        lam_wc, lam_ea = fits[wc][STAGE3_MODELS[0]]["lam"], fits[ea][STAGE3_MODELS[0]]["lam"]
        h_wc, h_ea = fits[wc][STAGE3_MODELS[0]]["human"], fits[ea][STAGE3_MODELS[0]]["human"]
        models = {}
        for m in STAGE3_MODELS:
            grid = cross_group_grid(fits[wc][m]["tau"], fits[ea][m]["tau"], h_wc, h_ea, an.remove_common, an.cosine)
            models[m] = {**grid,
                         "locked": {"wc_renders_vs_wc_human": fits[wc][m]["locked_residual_cea"],
                                    "ea_renders_vs_ea_human": fits[ea][m]["locked_residual_cea"],
                                    "wc_decision": fits[wc][m]["locked_decision"],
                                    "ea_decision": fits[ea][m]["locked_decision"]},
                         "rebuilt_gap": {"wc": fits[wc][m]["rebuilt_gap"], "ea": fits[ea][m]["rebuilt_gap"]},
                         "n_stimuli": {"wc": fits[wc][m]["n_stimuli"], "ea": fits[ea][m]["n_stimuli"]}}
        tasks[task] = {"ridge_lambda": {"wc": lam_wc, "ea": lam_ea},
                       "human_wc_vs_ea_residual_cea": residual_cea(h_wc, h_ea, an.remove_common, an.cosine),
                       "human_wc_vs_ea_residual_cea_locked": a4["human_reference"][f"{task}_residual"],
                       "models": models}
    gemma = tasks["conversational"]["models"]["gemma4"]
    reading = {"model": "gemma4", "task": "conversational", "outcome": e13_reading(gemma),
               "rule": "\"follows the human target\" only if both values with the WC human matrix are below .10 and "
                       "both with the EA human matrix at least .30; \"follows the avatar set\" only if both values "
                       "with the WC renders are below .10 and both with the EA renders at least .30, whichever human "
                       "matrix is used; otherwise \"not resolved\"",
               "values_used": {k: gemma[k] for k in ("wc_renders_vs_wc_human", "wc_renders_vs_ea_human",
                                                     "ea_renders_vs_wc_human", "ea_renders_vs_ea_human")}}
    inputs = [A4_SUMMARY, A4_MANIFEST, A4_HUMAN, *a4_shards()]
    payload = header("E13: residual CEA across observer groups: each model's matrix from one group's renders against "
                     "the other group's human matrix, and the model's two matrices against each other", inputs)
    payload.update(tasks=tasks, reading=reading, tolerance_rebuilt_residual_cea=CEA_TOLERANCE,
                   note="the values with the same group's renders and human matrix are the locked residual CEA, "
                        "rebuilt; the 2 x 2 grid of render set by human matrix is what the reading uses")
    payload["path"] = str(ie.write("icml_e13_cross_group.json", payload, output))
    return payload


# ---------------------------------------------------------------- E14: intervals that resample observers


def subject_matrices(an, store: Mapping[str, Any], frames: Mapping[str, Any], dataset: str) -> Dict[str, Any]:
    """E11's per-subject matrices (frozen fit_subject_effects at the frozen ridge, 25-family do basis), with each
    subject's stimulus set. Stops unless their mean reproduces the locked human matrix to within 1e-4."""
    hae = an.hae
    frame, label_col = frames[dataset]
    labels = hae.LABEL_ORDER[label_col]
    locked, lam = an.human_matrix(store, dataset)
    subs, _betas, dos, _never = hae.fit_subject_effects(frame, labels, label_col, lam)
    mats = dos[:, :, an.FAM]
    gap = float(np.abs(mats.mean(axis=0) - locked).max())
    if gap > HUMAN_MATRIX_TOLERANCE:
        raise SystemExit(f"{dataset}: the subjects' mean differs from the locked human matrix by {gap}")
    strata = frame.drop_duplicates("sub").set_index("sub").loc[subs, "stim_set"].to_numpy()
    return {"mats": mats, "strata": strata, "gap": gap, "subjects": [str(s) for s in subs], "lam": float(lam),
            "labels": list(labels)}


def resample_subjects(rng: np.random.Generator, groups: Sequence[np.ndarray]) -> np.ndarray:
    """Subjects with replacement within each stimulus set, as the frozen stratified_bootstrap_ci draws them."""
    return np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])


def percentile_interval(values: np.ndarray) -> List[float]:
    values = np.asarray(values, float)
    if not np.isfinite(values).any():
        return [float("nan"), float("nan")]
    return [float(v) for v in np.nanquantile(values, [0.025, 0.975])]


def observer_intervals(P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float, tau: np.ndarray,
                       human: np.ndarray, mats: np.ndarray, strata: Sequence[Any], *, fit: Callable,
                       remove_common: Callable, cosine: Callable, draws: int = E14_DRAWS,
                       seed: int = SEED) -> Dict[str, Any]:
    """Percentile 95% intervals of residual CEA over draws that resample stimuli (refitting the model matrix as the
    frozen bootstrap_ci does), subjects (averaging their matrices), or both.

    Stimuli and subjects take separate streams spawned from the seed, so the three intervals share their draws:
    the joint interval's stimulus draws are the stimuli-only interval's, its subject draws the subjects-only
    interval's. The stimuli-only interval holds the human matrix at its locked value, as bootstrap_ci does; the
    subjects-only interval holds the model matrix at its locked value."""
    stim_seq, sub_seq = np.random.SeedSequence(seed).spawn(2)
    rng_stim, rng_sub = np.random.default_rng(stim_seq), np.random.default_rng(sub_seq)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    plain_tau, plain_human = remove_common(np.asarray(tau, float)), remove_common(np.asarray(human, float))
    joint, stimuli, subjects = np.empty(draws), np.empty(draws), np.empty(draws)
    for b in range(draws):
        i = rng_stim.integers(0, len(P), len(P))
        r_tau = remove_common(fit(P[i], X_au[i], gender[i], lam))
        r_human = remove_common(mats[resample_subjects(rng_sub, groups)].mean(axis=0))
        joint[b] = cosine(r_tau, r_human)
        stimuli[b] = cosine(r_tau, plain_human)
        subjects[b] = cosine(plain_tau, r_human)
    return {"joint": percentile_interval(joint), "subjects_only": percentile_interval(subjects),
            "stimuli_only": percentile_interval(stimuli), "draws": int(draws)}


def e14_reading(decision: str, joint: Sequence[float], bound: float = BOUND) -> Optional[Dict[str, bool]]:
    """For a locked Aligned outcome, whether the joint interval's lower end stays above 0 and above .30."""
    if decision != "Aligned":
        return None
    return {"lower_above_0": bool(joint[0] > 0), "lower_above_bound": bool(joint[0] > bound)}


def run_e14(output: Path | None = None, draws: int = E14_DRAWS, datasets: Sequence[str] | None = None) -> Dict[str, Any]:
    an, d = frozen_a4()
    datasets = tuple(datasets or d.DATASETS)
    _an, _d, fits = a4_fits(datasets)
    store = load(A4_HUMAN)
    frames, _ = an.hae.load_zip(SNOEK_ZIP)
    out = {}
    for dataset in datasets:
        started = time.time()
        subj = subject_matrices(an, store, frames, dataset)
        if subj["labels"] != list(d.HUMAN_LABELS[d.TASK_OF[dataset]]):
            raise SystemExit(f"{dataset}: the subjects' labels are not the design's")
        sets = {str(s): int(n) for s, n in zip(*np.unique(subj["strata"], return_counts=True))}
        models = {}
        for m in STAGE3_MODELS:
            fit = fits[dataset][m]
            if fit["lam"] != subj["lam"]:
                raise SystemExit(f"{dataset} {m}: model ridge {fit['lam']} is not the human ridge {subj['lam']}")
            res = observer_intervals(fit["P"], fit["X_au"], fit["gender"], fit["lam"], fit["tau"], fit["human"],
                                     subj["mats"], subj["strata"], fit=an.fit_tau, remove_common=an.remove_common,
                                     cosine=an.cosine, draws=draws, seed=SEED)
            locked_ci = fit["locked_ci"]
            models[m] = {**locked_fields(fit),
                         "joint_ci": res["joint"], "subjects_only_ci": res["subjects_only"],
                         "stimuli_only_ci": res["stimuli_only"],
                         "stimuli_only_minus_locked_ci": [res["stimuli_only"][0] - locked_ci[0],
                                                          res["stimuli_only"][1] - locked_ci[1]],
                         "width": {"joint": res["joint"][1] - res["joint"][0],
                                   "subjects_only": res["subjects_only"][1] - res["subjects_only"][0],
                                   "stimuli_only": res["stimuli_only"][1] - res["stimuli_only"][0],
                                   "locked": locked_ci[1] - locked_ci[0]},
                         "reading": e14_reading(fit["locked_decision"], res["joint"])}
            print(f"E14 {dataset} {m}: joint {res['joint']} ({time.time() - started:.0f} s so far)", file=sys.stderr)
        out[dataset] = {"ridge_lambda": subj["lam"], "n_subjects": len(subj["subjects"]), "subjects_by_stimulus_set": sets,
                        "max_gap_to_locked_human_matrix": subj["gap"], "models": models}
    inputs = [A4_SUMMARY, A4_MANIFEST, A4_HUMAN, SNOEK_ZIP, *a4_shards()]
    payload = header("E14: percentile 95% intervals of residual CEA that resample the human observers as well as the "
                     "stimuli, beside the intervals that resample each alone", inputs)
    payload.update(
        draws=int(draws), seed=SEED, interval="percentile 95%",
        streams="stimuli and subjects take separate streams spawned from the seed (numpy SeedSequence(42).spawn(2)), "
                "restarted for each dataset and model, so the joint interval shares its stimulus draws with the "
                "stimuli-only interval and its subject draws with the subjects-only interval",
        stimulus_resampling="stimuli with replacement, refitting the model matrix with the frozen fit_tau, as the "
                            "frozen bootstrap_ci does",
        subject_resampling="subjects with replacement within their stimulus set, as the frozen human_au_effects."
                           "stratified_bootstrap_ci does (only basic_WC has two sets, subjects 01 to 15 and 16 to 60), "
                           "then the mean of their matrices",
        human_fixed_value="stimuli only: the locked human matrix, as bootstrap_ci; subjects only: the locked model matrix",
        second_sample="not included: its subject-level fits are not part of the locked pipeline used here",
        reading_rule="descriptive; for each locked Aligned outcome, whether the joint interval's lower end stays "
                     "above 0 and above .30; no decision is recomputed",
        tolerance_rebuilt_residual_cea=CEA_TOLERANCE, tolerance_human_matrix=HUMAN_MATRIX_TOLERANCE,
        datasets=out)
    payload["path"] = str(ie.write("icml_e14_observer_intervals.json", payload, output))
    return payload


# ---------------------------------------------------------------- E15: the Not aligned bound with human reliability


def full_correction(upper: float, r_s: float, r_h: Optional[float]) -> Dict[str, Optional[float]]:
    """The frozen quantity, upper / sqrt(R_S), beside upper / sqrt(R_S * R_H)."""
    frozen = float(upper / np.sqrt(r_s)) if r_s > 0 else None
    full = float(upper / np.sqrt(r_s * r_h)) if (r_s > 0 and r_h is not None and r_h > 0) else None
    return {"frozen_upper_over_sqrt_r_s": frozen, "upper_over_sqrt_r_s_r_h": full}


def e15_reading(decision: str, full: Optional[float], bound: float = BOUND) -> Optional[str]:
    """For a locked Not aligned decision only."""
    if decision != "Not aligned":
        return None
    if full is None:
        return "not available"
    return "holds with human reliability" if full < bound else "depends on omitting human reliability"


def human_reliability_from_ceiling(block: Mapping[str, Any], source: str) -> Dict[str, Any]:
    """R_H = ceiling_residual squared: the Spearman-Brown corrected split-half reliability of the human residual
    matrix, whose square root the ceiling record holds."""
    c = block.get("ceiling_residual")
    if c is None:
        return {"ceiling_residual": None, "r_h": None, "source": "not available"}
    return {"ceiling_residual": float(c), "r_h": float(c) ** 2, "split_half_r_residual": block.get("split_half_r_residual"),
            "source": source}


def a9_human_reliability(a9d) -> Dict[str, Any]:
    """From A9's locked human-target record of the ceiling (made by research/scripts/a9_human_target.py and pinned
    in A9's design), or "not available" if it is missing."""
    rel = ie.rel(A9_CEILING)
    if not A9_CEILING.exists():
        return {"ceiling_residual": None, "r_h": None, "source": "not available"}
    pinned = a9d.DESIGN["input_pins"].get(rel)
    if pinned is None or ie.sha256(A9_CEILING) != pinned:
        raise SystemExit(f"{rel} is not the record pinned in A9's design")
    block = load(A9_CEILING)["datasets"].get(a9d.DATASET, {})
    return human_reliability_from_ceiling(block, f"{rel} datasets.{a9d.DATASET}.ceiling_residual, squared "
                                                 f"(pinned in A9's design input_pins)")


def run_e15(output: Path | None = None) -> Dict[str, Any]:
    from scripts import a9_design as a9d

    a4, a9 = load(A4_SUMMARY), load(A9_SUMMARY)
    if a4.get("statistic") != "residual" or a9.get("statistic") != "residual":
        raise SystemExit("a locked summary does not carry the residual statistic")
    ceiling4 = load(A4_CEILING)["datasets"]
    r_h = {ds: human_reliability_from_ceiling(ceiling4[ds], f"research/reproduction/a4_human_ceiling.json "
                                                             f"datasets.{ds}.ceiling_residual, squared")
           for ds in ceiling4}
    r_h[SECOND_SAMPLE] = a9_human_reliability(a9d)
    rows = []
    for cell in e811.stage3_cells(a4, a9):
        e, r = cell["entry"], cell["entry"]["residual"]
        at_bound = e811.bound_grid(e, (BOUND,))[f"{BOUND:.2f}"]
        if at_bound != e["decision"]:
            raise SystemExit(f"{cell['amendment']} {cell['dataset']} {cell['model']}: the rule at .30 gives {at_bound}, "
                             f"the locked decision is {e['decision']}")
        rh = r_h[cell["dataset"]]["r_h"]
        values = full_correction(float(r["ci"][1]), float(r["r_s"]), rh)
        rows.append({"amendment": cell["amendment"], "dataset": cell["dataset"], "model": cell["model"],
                     "locked_decision": e["decision"], "residual_cea": r["cfa"], "ci": r["ci"], "r_s": r["r_s"],
                     "r_h": rh, **values,
                     "reading": e15_reading(e["decision"], values["upper_over_sqrt_r_s_r_h"])})
    inputs = [A4_SUMMARY, A9_SUMMARY, A4_CEILING] + ([A9_CEILING] if A9_CEILING.exists() else [])
    payload = header("E15: the frozen Not aligned quantity (the interval's upper end over the square root of R_S) "
                     "beside the same with the human residual matrix's reliability R_H as well", inputs)
    payload.update(
        bound=BOUND, human_reliability=r_h, cells=rows,
        r_h_definition="R_H is the human residual matrix's split-half reliability with the Spearman-Brown step, the "
                       "square of ceiling_residual in the locked ceiling record (subjects and stimuli split, 200 splits)",
        second_sample_r_h_note="research/reproduction/a9_human_target.json holds no residual split-half reliability; "
                               "A9's ceiling record, made by the same script (research/scripts/a9_human_target.py) as "
                               "a4_analyse.human_do_ceiling makes A4's and pinned in A9's design, does",
        reading_rule="for each locked Not aligned decision, \"holds with human reliability\" if the fully corrected "
                     "value is still below .30, \"depends on omitting human reliability\" otherwise; arithmetic on "
                     "locked values, descriptive",
        reproduces_every_locked_decision_at_frozen_bound=True)
    payload["path"] = str(ie.write("icml_e15_full_correction.json", payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("analysis", choices=("e12", "e13", "e14", "e15"))
    args = parser.parse_args(argv)
    out = {"e12": run_e12, "e13": run_e13, "e14": run_e14, "e15": run_e15}[args.analysis]()
    print(out["path"])


if __name__ == "__main__":
    main()
