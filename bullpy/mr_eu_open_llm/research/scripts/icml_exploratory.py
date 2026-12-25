#!/usr/bin/env python
"""Exploratory analyses for the ICML 2027 version (DECISIONS 2026-12-13, decisions table row 107).

Post hoc and descriptive. Each was defined in DECISIONS, with its details, before it ran. They read
only locked outputs and public human data, never write into a frozen output, never enter a Holm
family and never change a class or a locked number.

    python research/scripts/icml_exploratory.py e1   # fixed-first accuracy, A1 and A3
    python research/scripts/icml_exploratory.py e2   # human accuracy on the same 243 items
    python research/scripts/icml_exploratory.py e4   # answer-level metrics on natural clips
    python research/scripts/icml_exploratory.py e3   # noise ceiling for answer agreement on the renders
    python research/scripts/icml_exploratory.py e5   # cue alignment under a single option order

Each writes research/reproduction/icml_e<n>_<name>.json with the sha256 of this script and of
every input. Frozen code is imported, never edited: A1 through analyse_rotation_run.py's
hash-checked loader and its errored-trial wrapper, A3 through face_input_validity.py, A4 and A9
through a4_analyse.py and a9_analyse.py.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "research" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODELS = ("qwen3vl", "gemma4", "molmo2")
ROTATIONS = tuple(range(5))
NONE = "None of the above"
SEED = 42
N_BOOT = 10_000
DECISION = "DECISIONS 2026-12-13, five exploratory analyses for the ICML version (decisions table row 107)"

HUMAN = ROOT / "data/eu_emotions_human_entropy.json"
A1_SUMMARY = ROOT / "research/reproduction/rotation_summary.json"
A3_SUMMARY = ROOT / "research/reproduction/face_input_validity_summary.json"
A3_CELLS = "results/face_input_validity/cells_{m}.jsonl"
PATTERN = "research/reproduction/same_clip_family_model_{m}.json"
A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
OUT = ROOT / "research/reproduction"


# ---------------------------------------------------------------- shared helpers


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def _load_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen_a1():
    """The frozen A1 analysis module, hash-checked and wrapped as analyse_rotation_run.py does."""
    runner = _load_path("analyse_rotation_run_for_icml", ROOT / "research/scripts/analyse_rotation_run.py")
    mod = runner.load_frozen()
    runner.wrap(mod)
    return mod


def frozen_a3():
    from scripts import face_input_validity

    return face_input_validity


def actor_of(trial_id: str) -> str:
    from paper_v2.schema import actor_id_from_eu_filename

    actor = actor_id_from_eu_filename(trial_id)
    if actor is None:
        raise ValueError(f"no actor in {trial_id}")
    return actor


def actor_bootstrap(stat: Callable[[np.ndarray], float], actors: Sequence[str], *, n_boot: int = N_BOOT,
                    seed: int = SEED) -> List[float]:
    """Percentile 95% interval of stat(item indices) over resamples of whole actors.

    The draws are the frozen actor_bootstrap_ci's draws, so for a mean the two give the same interval.
    """
    actors = np.asarray(actors)
    levels = sorted(set(actors.tolist()))
    groups = [np.flatnonzero(actors == a) for a in levels]
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, len(levels), len(levels))
        values[b] = stat(np.concatenate([groups[i] for i in draw]))
    return [float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))]


def unique_argmax(values: Sequence[float]) -> int:
    """Index of the single largest value, or -1 for a tie."""
    values = np.asarray(values, dtype=float)
    best = np.flatnonzero(values == values.max())
    return int(best[0]) if len(best) == 1 else -1


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits, row by row. Rows must each sum to 1."""
    p, q = np.atleast_2d(np.asarray(p, float)), np.atleast_2d(np.asarray(q, float))
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(a > 0, a * np.log2(a / b), 0.0)
        return terms.sum(axis=1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Cohen's kappa between two raters' category labels, over the union of categories."""
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0:
        return float("nan")
    cats, codes = np.unique(np.concatenate([a, b]), return_inverse=True)
    ca, cb = codes[: a.size], codes[a.size:]
    observed = float(np.mean(ca == cb))
    expected = float((np.bincount(ca, minlength=len(cats)) / a.size) @ (np.bincount(cb, minlength=len(cats)) / b.size))
    return float("nan") if expected >= 1.0 else (observed - expected) / (1.0 - expected)


def error_consistency(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Geirhos et al. (2020): kappa between two observers' trial-by-trial correctness."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    if a.size == 0:
        return float("nan")
    observed = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    expected = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if expected >= 1.0 else float((observed - expected) / (1.0 - expected))


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def human_trials() -> Dict[str, Dict[str, Any]]:
    return json.loads(HUMAN.read_text(encoding="utf-8"))["trials"]


def human_matrix(human: Mapping[str, Mapping[str, Any]], ids: Sequence[str]) -> np.ndarray:
    """People's response shares in each item's canonical order (the norms' human_options), renormalised.

    The norms give shares to three decimals, so a row can sum to .999 or 1.001.
    """
    rows = []
    for k in ids:
        h = human[k]
        row = np.array([h["human_response_distribution"][o] for o in h["human_options"]], float)
        rows.append(row / row.sum())
    return np.array(rows)


def write(name: str, payload: Dict[str, Any], output: Path | None) -> Path:
    path = output or OUT / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {
        "what": what,
        "exploratory": True,
        "defined_in": DECISION,
        "script": rel(Path(__file__)),
        "script_sha256": sha256(Path(__file__)),
        "input_sha256": {rel(p): sha256(p) for p in inputs},
        "bootstrap": {"unit": "actor", "draws": N_BOOT, "seed": SEED, "interval": "percentile 95%"},
    }


# ---------------------------------------------------------------- E1: fixed-first accuracy


def fixed_first(real: np.ndarray, mismatch: np.ndarray, first: int, actors: Sequence[str],
                sign_flip: Callable[..., float]) -> Dict[str, Any]:
    """Correctness matrices are rotations by items. `first` is the rotation with the target first."""
    out: Dict[str, Any] = {}
    for name, mat in (("real", real), ("mismatch", mismatch)):
        gap = mat[first] - mat.mean(axis=0)
        out[name] = {
            "accuracy_fixed_first": float(mat[first].mean()),
            "accuracy_rotation_mean": float(mat.mean()),
            "fixed_first_minus_rotation_mean": float(gap.mean()),
            "difference_ci": actor_bootstrap(lambda idx, g=gap: float(g[idx].mean()), actors),
            "accuracy_by_rotation": [float(v) for v in mat.mean(axis=1)],
        }
    delta_first = real[first] - mismatch[first]
    delta_mean = real.mean(axis=0) - mismatch.mean(axis=0)
    out["face_swap_delta"] = {
        "fixed_first": float(delta_first.mean()),
        "fixed_first_ci": actor_bootstrap(lambda idx: float(delta_first[idx].mean()), actors),
        "fixed_first_sign_flip_p_descriptive": float(sign_flip(delta_first, actors)),
        "rotation_mean": float(delta_mean.mean()),
        "fixed_first_minus_rotation_mean": float(delta_first.mean() - delta_mean.mean()),
    }
    return out


def target_first_rotation(options_by_rotation: Sequence[Sequence[str]], target: str) -> int:
    firsts = [r for r, options in enumerate(options_by_rotation) if list(options).index(target) == 0]
    if len(firsts) != 1:
        raise ValueError(f"target {target!r} is first on rotations {firsts}, not on exactly one")
    return firsts[0]


def e1_composite(model: str, a1, human, locked: Mapping[str, Any]) -> Dict[str, Any]:
    real, mismatch = a1.load(model, "real"), a1.load(model, "mismatch")
    ids = sorted(real[0])
    firsts = {target_first_rotation([run[k]["options"] for run in real], human[k]["human_target_label"]) for k in ids}
    if len(firsts) != 1:
        raise ValueError(f"{model}: the target-first rotation differs between items: {sorted(firsts)}")
    first = firsts.pop()

    def matrix(runs):
        return np.array([[float(bool(run[k]["correct"])) for k in ids] for run in runs])

    R, M = matrix(real), matrix(mismatch)
    for name, mat in (("accuracy_real", R), ("accuracy_mismatch", M)):
        if abs(mat.mean() - locked[model][name]) > 1e-12:
            raise SystemExit(f"{model} A1 {name}: {mat.mean()} is not the locked {locked[model][name]}")
    actors = [actor_of(k) for k in ids]
    out = fixed_first(R, M, first, actors, a1.actor_sign_flip_p)
    out.update(n_items=len(ids), target_first_rotation=first,
               scoring="modal answer of 20 draws at T = 1, as A1 scored it")
    return out


def a3_matrices(rows: Sequence[Mapping[str, Any]], a3) -> tuple:
    """Correctness matrices (rotations by items) on the items in A3's estimand, with the target-first rotation."""
    real, mismatch = a3.item_estimates(rows, "real"), a3.item_estimates(rows, "mismatch")
    ids = sorted(set(real) & set(mismatch))
    cell: Dict[tuple, Mapping[str, Any]] = {}
    for row in rows:
        if row["status"] != "ok" or row["trial_id"] not in real:
            continue
        key = (row["condition"], row["trial_id"], row["rotation"])
        if key in cell:
            raise ValueError(f"duplicate A3 cell {key}")
        cell[key] = row
    firsts = {target_first_rotation([cell[("real", k, r)]["options"] for r in ROTATIONS], cell[("real", k, 0)]["label"])
              for k in ids}
    if len(firsts) != 1:
        raise ValueError(f"the target-first rotation differs between items: {sorted(firsts)}")
    mats = {c: np.array([[float(cell[(c, k, r)]["correct"]) for k in ids] for r in ROTATIONS]) for c in ("real", "mismatch")}
    return ids, mats["real"], mats["mismatch"], firsts.pop(), real, mismatch


def e1_single_face(model: str, a3, locked: Mapping[str, Any]) -> Dict[str, Any]:
    path = ROOT / A3_CELLS.format(m=model)
    rows = a3.read_cells(path)["rows"]
    ids, R, M, first, real, mismatch = a3_matrices(rows, a3)
    if np.abs(R.mean(axis=0) - np.array([real[k] for k in ids])).max() > 1e-12:
        raise SystemExit(f"{model} A3: item means differ from the frozen item_estimates")
    for name, mat in (("accuracy_real", R), ("accuracy_mismatch", M)):
        if abs(mat.mean() - locked[model][name]) > 1e-12:
            raise SystemExit(f"{model} A3 {name}: {mat.mean()} is not the locked {locked[model][name]}")
    actors = [actor_of(k) for k in ids]
    out = fixed_first(R, M, first, actors, a3.actor_sign_flip_p)
    out.update(n_items=len(ids), target_first_rotation=first,
               scoring="arg max of the six exact option probabilities, ties wrong, as A3 scored it")
    return out


def run_e1(output: Path | None = None) -> Dict[str, Any]:
    a1, a3, human = frozen_a1(), frozen_a3(), human_trials()
    locked_a1 = json.loads(A1_SUMMARY.read_text(encoding="utf-8"))
    locked_a3 = json.loads(A3_SUMMARY.read_text(encoding="utf-8"))
    a1_files = [ROOT / a1.EVAL.format(m=m, r=r, c=c) for m in MODELS for r in ROTATIONS for c in ("real", "mismatch")]
    payload = header(
        "E1: accuracy when the acted label is always listed first (the withdrawn v1 layout, run with the fixed "
        "decoder as A1's rotation 0), against the five-rotation mean, and the face-swap delta a fixed-first design "
        "would have measured",
        [HUMAN, A1_SUMMARY, A3_SUMMARY, *a1_files, *[ROOT / A3_CELLS.format(m=m) for m in MODELS]],
    )
    payload["composite_input_A1"] = {m: e1_composite(m, a1, human, locked_a1) for m in MODELS}
    payload["single_face_A3"] = {m: e1_single_face(m, a3, locked_a3) for m in MODELS}
    payload["path"] = str(write("icml_e1_fixed_first.json", payload, output))
    return payload


# ---------------------------------------------------------------- E2: human accuracy


def run_e2(output: Path | None = None) -> Dict[str, Any]:
    human = human_trials()
    ids = sorted(human)
    p = np.array([human[k]["human_response_distribution"][human[k]["human_target_label"]] for k in ids])
    stored = np.array([human[k]["p_target"] for k in ids])
    if np.abs(p - stored).max() > 1e-9:
        raise SystemExit("p_target in the norms differs from the response distribution")
    H = human_matrix(human, ids)
    target_index = np.array([human[k]["human_options"].index(human[k]["human_target_label"]) for k in ids])
    modes = np.array([unique_argmax(row) for row in H])
    crowd = (modes == target_index).astype(float)
    abstain = np.array([human[k]["human_response_distribution"][NONE] for k in ids])
    n_resp = np.array([human[k]["n_respondents"] for k in ids])
    actors = [actor_of(k) for k in ids]
    labels = np.array([human[k]["human_target_label"] for k in ids])
    per_label = {
        lab: {"n_items": int((labels == lab).sum()),
              "mean_respondent_accuracy": float(p[labels == lab].mean()),
              "crowd_modal_accuracy": float(crowd[labels == lab].mean())}
        for lab in sorted(set(labels.tolist()))
    }
    locked_a1 = json.loads(A1_SUMMARY.read_text(encoding="utf-8"))
    locked_a3 = json.loads(A3_SUMMARY.read_text(encoding="utf-8"))
    payload = header(
        "E2: people's accuracy on the 243 EU-Emotion items (the public face-only norms; same six options; "
        "respondents saw the full silent clip under a different procedure), beside the models' locked accuracy",
        [HUMAN, A1_SUMMARY, A3_SUMMARY],
    )
    payload["people"] = {
        "n_items": len(ids),
        "n_actors": len(set(actors)),
        "respondents_per_item": {"mean": float(n_resp.mean()), "min": int(n_resp.min()), "max": int(n_resp.max())},
        "mean_respondent_accuracy": float(p.mean()),
        "mean_respondent_accuracy_ci": actor_bootstrap(lambda idx: float(p[idx].mean()), actors),
        "crowd_modal_accuracy": float(crowd.mean()),
        "crowd_modal_accuracy_ci": actor_bootstrap(lambda idx: float(crowd[idx].mean()), actors),
        "items_with_tied_human_mode": int((modes == -1).sum()),
        "mean_none_of_the_above_share": float(abstain.mean()),
        "chance": 1 / 6,
        "per_label": per_label,
        "reading": "mean respondent accuracy is the analogue of a sampled answer's expected accuracy; crowd modal "
                   "accuracy (the acted label holds the single largest share) is the analogue of an arg max",
    }
    payload["models_locked_copied"] = {
        m: {
            "composite_A1_accuracy_real": locked_a1[m]["accuracy_real"],
            "single_face_A3_accuracy_real": locked_a3[m]["accuracy_real"],
            "single_face_A3_mean_target_probability_real": locked_a3[m]["secondary"]["mean_target_probability_real"],
        }
        for m in MODELS
    }
    payload["path"] = str(write("icml_e2_human_accuracy.json", payload, output))
    return payload


# ---------------------------------------------------------------- E4: answer-level metrics on natural clips


def pooled_draws(stage2_by_rotation: Sequence[Mapping[str, Any]], options: Sequence[str]) -> tuple:
    """A1: parsed answers pooled over the rotations' draws, in canonical order. Returns (dist or None, unparsed share)."""
    parsed = np.zeros(len(options))
    for stage2 in stage2_by_rotation:
        dist = stage2.get("response_distribution") or {}
        parsed += np.array([float(dist.get(o, 0.0)) for o in options])
    total = parsed.sum()
    unparsed = 1.0 - total / len(stage2_by_rotation)
    return (parsed / total if total > 0 else None), float(unparsed)


def softmax_mean(rows: Sequence[Mapping[str, Any]], options: Sequence[str]) -> np.ndarray:
    """A3: softmax of each rotation's six joint log probabilities, mapped to canonical order, averaged."""
    probs = []
    for row in rows:
        values = np.asarray(row["joint_logprob"], float)
        p = np.exp(values - values.max())
        p = p / p.sum()
        order = [list(row["options"]).index(o) for o in options]
        probs.append(p[order])
    return np.mean(probs, axis=0)


def answer_metrics(model_dist: np.ndarray, human_dist: np.ndarray, target_index: np.ndarray,
                   accuracy_items: np.ndarray, actors: Sequence[str], labels_by_item: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Answer-level agreement between a model and people, item by item. Rows of the matrices are items."""
    n = len(model_dist)
    rows = np.arange(n)
    p_model, p_people = model_dist[rows, target_index], human_dist[rows, target_index]
    js = js_divergence(model_dist, human_dist)
    m_mode = np.array([unique_argmax(r) for r in model_dist])
    h_mode = np.array([unique_argmax(r) for r in human_dist])
    usable = h_mode >= 0

    def label(i: int, mode: int) -> str:
        return "<tie>" if mode < 0 else labels_by_item[i][mode]

    model_labels = np.array([label(i, m_mode[i]) for i in range(n)])
    human_labels = np.array([label(i, h_mode[i]) for i in range(n)])

    def modal_agreement(idx):
        idx = idx[usable[idx]]
        return float(np.mean(m_mode[idx] == h_mode[idx])) if idx.size else float("nan")

    def modal_kappa(idx):
        idx = idx[usable[idx]]
        return cohen_kappa(model_labels[idx], human_labels[idx])

    def err_consistency(idx):
        idx = idx[usable[idx]]
        return error_consistency(m_mode[idx] == target_index[idx], h_mode[idx] == target_index[idx])

    stats: Dict[str, Callable[[np.ndarray], float]] = {
        "accuracy": lambda idx: float(accuracy_items[idx].mean()),
        "r_p_acted_label": lambda idx: pearson(p_model[idx], p_people[idx]),
        "mean_js_divergence_bits": lambda idx: float(js[idx].mean()),
        "modal_agreement": modal_agreement,
        "modal_kappa": modal_kappa,
        "error_consistency": err_consistency,
    }
    every = np.arange(n)
    out: Dict[str, Any] = {}
    for name, fn in stats.items():
        out[name] = {"value": fn(every), "ci": actor_bootstrap(fn, actors)}
    out["n_items"] = int(n)
    out["n_items_with_tied_human_mode_left_out_of_modal_metrics"] = int((~usable).sum())
    out["model_tied_mode_items"] = int((m_mode < 0).sum())
    out["model_modal_accuracy"] = float(np.mean(m_mode == target_index))
    return out


def run_e4(output: Path | None = None) -> Dict[str, Any]:
    a1, a3, human = frozen_a1(), frozen_a3(), human_trials()
    locked_a1 = json.loads(A1_SUMMARY.read_text(encoding="utf-8"))
    locked_a3 = json.loads(A3_SUMMARY.read_text(encoding="utf-8"))
    a4, a9 = json.loads(A4_SUMMARY.read_text(encoding="utf-8")), json.loads(A9_SUMMARY.read_text(encoding="utf-8"))
    inputs = [HUMAN, A1_SUMMARY, A3_SUMMARY, A4_SUMMARY, A9_SUMMARY]
    inputs += [ROOT / a1.EVAL.format(m=m, r=r, c="real") for m in MODELS for r in ROTATIONS]
    inputs += [ROOT / A3_CELLS.format(m=m) for m in MODELS] + [ROOT / PATTERN.format(m=m) for m in MODELS]
    payload = header(
        "E4: answer-level agreement with people on the 243 natural clips (accuracy, correlation of the acted "
        "label's probability, Jensen-Shannon divergence, modal agreement and kappa, error consistency), beside the "
        "locked natural-clip pattern scores and residual CEA on the randomised renders",
        inputs,
    )
    composite, single = {}, {}
    for m in MODELS:
        runs = a1.load(m, "real")
        ids = sorted(runs[0])
        dists, unparsed, keep = [], [], []
        for k in ids:
            dist, share = pooled_draws([run[k] for run in runs], human[k]["human_options"])
            unparsed.append(share)
            if dist is not None:
                dists.append(dist)
                keep.append(k)
        acc = np.array([np.mean([bool(run[k]["correct"]) for run in runs]) for k in keep])
        if len(keep) == len(ids) and abs(acc.mean() - locked_a1[m]["accuracy_real"]) > 1e-12:
            raise SystemExit(f"{m} A1 accuracy {acc.mean()} is not the locked {locked_a1[m]['accuracy_real']}")
        entry = answer_metrics(
            np.array(dists), human_matrix(human, keep),
            np.array([human[k]["human_options"].index(human[k]["human_target_label"]) for k in keep]),
            acc, [actor_of(k) for k in keep], [human[k]["human_options"] for k in keep])
        entry.update(n_items_without_parsed_draws=len(ids) - len(keep), mean_unparsed_share=float(np.mean(unparsed)),
                     locked_copied={"rho_p_target_human": locked_a1[m]["secondary_rho_ptarget_human"],
                                    "within_category_r_p_target_human": locked_a1[m]["secondary_within_category_r_ptarget_human"]})
        composite[m] = entry

        rows = a3.read_cells(ROOT / A3_CELLS.format(m=m))["rows"]
        ids3, R, _, _, real_items, _ = a3_matrices(rows, a3)
        by_item: Dict[str, List[Mapping[str, Any]]] = {}
        for row in rows:
            if row["status"] == "ok" and row["condition"] == "real" and row["trial_id"] in real_items:
                by_item.setdefault(row["trial_id"], []).append(row)
        dists3 = np.array([softmax_mean(by_item[k], human[k]["human_options"]) for k in ids3])
        entry3 = answer_metrics(
            dists3, human_matrix(human, ids3),
            np.array([human[k]["human_options"].index(human[k]["human_target_label"]) for k in ids3]),
            R.mean(axis=0), [actor_of(k) for k in ids3], [human[k]["human_options"] for k in ids3])
        entry3["locked_copied"] = {"rho_p_target_human": locked_a3[m]["secondary"]["rho_ptarget_human"],
                                   "within_category_r_p_target_human": locked_a3[m]["secondary"]["within_category_r_ptarget_human"]}
        single[m] = entry3

    uniform = np.full(6, 1 / 6)
    H_all = human_matrix(human, sorted(human))
    payload["reference_uniform_mean_js_divergence_bits"] = float(js_divergence(np.tile(uniform, (len(H_all), 1)), H_all).mean())
    payload["composite_input_A1"] = composite
    payload["single_face_A3"] = single

    cue_level: Dict[str, Any] = {}
    for m in MODELS:
        pat = json.loads((ROOT / PATTERN.format(m=m)).read_text(encoding="utf-8"))["composite"]
        row: Dict[str, Any] = {"natural_clip_pattern_score": pat["score"], "natural_clip_pattern_p": pat["p"]}
        for ds, by_model in a4["datasets"].items():
            if m in by_model:
                row[f"a4_{ds}_residual_cea"] = by_model[m]["residual"]["cfa"]
                row[f"a4_{ds}_decision"] = by_model[m]["decision"]
        if m in a9["models"]:
            row["a9_residual_cea"] = a9["models"][m]["residual"]["cfa"]
            row["a9_decision"] = a9["models"][m].get("decision")
        if not any(k.startswith("a4_") for k in row):
            row["randomised_cues"] = "not run (A4's descriptive model; no cells)"
        cue_level[m] = row
    payload["cue_level_locked_copied"] = cue_level

    def ranking(table: Mapping[str, Mapping[str, Any]], key: str, higher: bool = True) -> List[str]:
        vals = {m: table[m][key]["value"] for m in table}
        return sorted(vals, key=lambda m: vals[m], reverse=higher)

    payload["rankings_descriptive"] = {
        inp: {
            "accuracy": ranking(tab, "accuracy"),
            "r_p_acted_label": ranking(tab, "r_p_acted_label"),
            "mean_js_divergence_bits (lower first)": ranking(tab, "mean_js_divergence_bits", higher=False),
            "modal_agreement": ranking(tab, "modal_agreement"),
            "error_consistency": ranking(tab, "error_consistency"),
        }
        for inp, tab in (("composite_input_A1", composite), ("single_face_A3", single))
    }
    payload["rankings_descriptive"]["natural_clip_pattern_score"] = sorted(
        MODELS, key=lambda m: cue_level[m]["natural_clip_pattern_score"], reverse=True)
    payload["path"] = str(write("icml_e4_answer_metrics.json", payload, output))
    return payload


# ---------------------------------------------------------------- E3 and E5: the randomised renders

A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A9_MANIFEST = ROOT / "results/a9/manifest.csv"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
A9_HUMAN = ROOT / "research/reproduction/a9_human_target.json"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"
HUMAN_SPLITS = 200
E3_BOOT = 1_000


def frozen_a4():
    from scripts import a4_analyse as an
    from scripts import a4_design as d

    return an, d


def frozen_a9():
    from scripts import a9_analyse as a9an
    from scripts import a9_design as a9d

    return a9an, a9d


def manifest_rows(path: Path) -> List[Dict[str, Any]]:
    import pandas as pd

    return pd.read_csv(path).to_dict("records")


def rotation_table(rows: Sequence[Mapping[str, Any]], task: str, an) -> Dict[str, Dict[int, np.ndarray]]:
    """Per stimulus and rotation, the option probabilities in canonical order, filtered exactly as the
    frozen stimulus_responses filters."""
    from scripts import a4_design as d

    canon = d.OPTIONS[task]
    seen: Dict[str, Dict[int, np.ndarray]] = {}
    for r in rows:
        if r.get("task") != task or r.get("readout", "mcq") != "mcq" or r.get("status") != "ok":
            continue
        p = an.softmax(r["joint_logprob"])
        order = [list(r["options"]).index(o) for o in canon]
        seen.setdefault(r["stim_id"], {})[r["rotation"]] = p[order]
    return seen


def centred_r(a: np.ndarray, b: np.ndarray) -> float:
    """behaviour_metrics' output correlation: option means removed, Pearson over stimuli and options."""
    from human_au_effects import pearson as hae_pearson

    return hae_pearson(a - a.mean(axis=0), b - b.mean(axis=0))


def spearman_brown(r: float, factor: float = 2.0) -> float:
    return float(factor * r / (1 + (factor - 1) * r)) if np.isfinite(r) else float("nan")


def rotation_splits(rotations: Sequence[int]) -> List[tuple]:
    """Every distinct split of the rotation set into two equal halves; the half holding the first
    rotation is listed first, so no split appears twice."""
    from itertools import combinations

    rotations = tuple(rotations)
    if len(rotations) % 2:
        raise ValueError("an odd rotation set has no equal halves")
    first, rest = rotations[0], rotations[1:]
    out = []
    for combo in combinations(rest, len(rotations) // 2 - 1):
        half = (first, *combo)
        out.append((half, tuple(r for r in rotations if r not in half)))
    return out


def human_split_half(cfg_index: np.ndarray, label_index: np.ndarray, n_cfg: int, n_labels: int,
                     splits: int = HUMAN_SPLITS, seed: int = SEED) -> Dict[str, Any]:
    """Split each configuration's trials at random into halves (the first half gets the extra trial of
    an odd count), take per-configuration response shares in each half, and correlate the halves with
    the output statistic. Configurations with fewer than two trials are left out."""
    counts = np.bincount(cfg_index, minlength=n_cfg)
    keep_cfg = counts >= 2
    rng = np.random.default_rng(seed)
    start = np.r_[0, np.cumsum(counts)][:-1]
    rs = []
    for _ in range(splits):
        keys = rng.random(len(cfg_index))
        order = np.lexsort((keys, cfg_index))
        rank = np.empty(len(cfg_index), dtype=int)
        rank[order] = np.arange(len(cfg_index)) - start[cfg_index[order]]
        first = rank < np.ceil(counts[cfg_index] / 2)
        tables = []
        for mask in (first, ~first):
            c = np.zeros((n_cfg, n_labels))
            np.add.at(c, (cfg_index[mask], label_index[mask]), 1)
            tot = c.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                tables.append(c / tot)
        usable = keep_cfg & np.isfinite(tables[0]).all(axis=1) & np.isfinite(tables[1]).all(axis=1)
        rs.append(centred_r(tables[0][usable], tables[1][usable]))
    r = float(np.mean(rs))
    return {"split_half_r": r, "spearman_brown": spearman_brown(r), "splits": splits,
            "configurations_left_out": int((~keep_cfg).sum())}


def model_split_half(per_rotation: Sequence[Mapping[int, np.ndarray]], rotations: Sequence[int]) -> Dict[str, Any]:
    """per_rotation: one dict per kept stimulus (rows in order), rotation -> option probabilities, or under
    A9's design B the mean over the four faces of each rotation."""
    rs = []
    splits = rotation_splits(rotations)
    for a, b in splits:
        A = np.vstack([np.mean([s[r] for r in a], axis=0) for s in per_rotation])
        B = np.vstack([np.mean([s[r] for r in b], axis=0) for s in per_rotation])
        rs.append(centred_r(A, B))
    r = float(np.mean(rs))
    return {"split_half_r": r, "spearman_brown": spearman_brown(r), "splits": len(splits)}


def corrected_interval(P: np.ndarray, H: np.ndarray, ceiling: float, draws: int = E3_BOOT, seed: int = SEED) -> List[float]:
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for b in range(draws):
        idx = rng.integers(0, len(P), len(P))
        values[b] = centred_r(P[idx], H[idx]) / ceiling
    return [float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))]


def e3_entry(P: np.ndarray, H: np.ndarray, human_rel: Mapping[str, Any], model_rel: Mapping[str, Any],
             locked: Mapping[str, Any]) -> Dict[str, Any]:
    from scripts import a4_analyse as an

    observed = an.behaviour_metrics(P, H)["output_r"]
    if abs(observed - locked["behaviour"]["output_r"]) > 1e-12:
        raise SystemExit(f"output_r {observed} is not the locked {locked['behaviour']['output_r']}")
    ceiling = float(np.sqrt(max(human_rel["spearman_brown"], 0.0) * max(model_rel["spearman_brown"], 0.0)))
    corrected = observed / ceiling if ceiling > 0 else float("nan")
    ci = corrected_interval(P, H, ceiling) if ceiling > 0 else [float("nan")] * 2
    cea = locked["residual"]["over_ceiling"]
    return {
        "n_stimuli": int(len(P)),
        "output_r_locked": observed,
        "human_reliability": dict(human_rel),
        "model_reliability": dict(model_rel),
        "ceiling": ceiling,
        "output_r_over_ceiling": corrected,
        "output_r_over_ceiling_ci": ci,
        "residual_cea_locked": locked["residual"]["cfa"],
        "residual_cea_over_ceiling_locked": cea,
        "decision_locked": locked.get("decision"),
        "gap_survives_ceiling": bool(np.isfinite(ci[1]) and ci[1] < cea),
    }


def a4_inputs():
    an, d = frozen_a4()
    digest = d.design_hash()
    manifest = manifest_rows(A4_MANIFEST)
    cells = {m: an.read_shards(an.shard_files(ROOT / "results/a4", m), digest) for m in d.MODELS}
    return an, d, manifest, cells


def a9_inputs():
    an, _ = frozen_a4()
    a9an, a9d = frozen_a9()
    digest = a9d.design_hash()
    manifest = manifest_rows(A9_MANIFEST)
    cells = {m: an.read_shards(an.shard_files(ROOT / "results/a9", m), digest) for m in a9d.MODELS}
    return a9an, a9d, manifest, cells


def a9_rotation_rows(kept: Sequence[Mapping[str, Any]], manifest: Sequence[Mapping[str, Any]],
                     table: Mapping[str, Mapping[int, np.ndarray]], a9d, design: str) -> List[Dict[int, np.ndarray]]:
    """Per kept configuration, rotation -> response: one face under design A, the mean of the four under B."""
    if design == "A":
        return [dict(table[r["stim_id"]]) for r in kept]
    faces: Dict[str, List[str]] = {}
    for r in manifest:
        if r["set"] in ("main", "all_identities") and r["dataset"] == a9d.DATASET:
            faces.setdefault(r["cfg"], []).append(r["stim_id"])
    out = []
    for r in kept:
        ids = faces[r["cfg"]]
        out.append({rot: np.mean([table[s][rot] for s in ids], axis=0) for rot in a9d.a4.rotations(a9d.TASK)})
    return out


def run_e3(output: Path | None = None) -> Dict[str, Any]:
    import human_au_effects as hae

    an, d, manifest, cells = a4_inputs()
    a4 = json.loads(A4_SUMMARY.read_text(encoding="utf-8"))
    frames, _ = hae.load_zip(SNOEK_ZIP)
    results: Dict[str, Any] = {}
    for dataset in d.DATASETS:
        task = d.TASK_OF[dataset]
        frame, label_col = frames[dataset]
        labels = list(d.HUMAN_LABELS[task])
        human_table = an.human_stimulus_table(frame, labels, label_col)
        results[dataset] = {}
        for m in d.MODELS:
            responses = an.stimulus_responses(cells[m], task)
            chosen = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset and r["stim_id"] in responses]
            P = np.vstack([responses[r["stim_id"]] for r in chosen])
            H = np.vstack([human_table[r["cfg"]] for r in chosen])
            cfg_pos = {r["cfg"]: i for i, r in enumerate(chosen)}
            sub = frame[frame[label_col].isin(labels) & frame["cfg"].isin(list(cfg_pos))]
            human_rel = human_split_half(sub["cfg"].map(cfg_pos).to_numpy(int),
                                         sub[label_col].map({l: i for i, l in enumerate(labels)}).to_numpy(int),
                                         len(chosen), len(labels))
            table = rotation_table(cells[m], task, an)
            per_rot = [table[r["stim_id"]] for r in chosen]
            check = np.vstack([np.mean([s[k] for k in d.rotations(task)], axis=0) for s in per_rot])
            if np.abs(check - P).max() > 1e-12:
                raise SystemExit(f"{m} {dataset}: rotation table does not reproduce stimulus_responses")
            model_rel = model_split_half(per_rot, d.rotations(task))
            results[dataset][m] = e3_entry(P, H, human_rel, model_rel, a4["datasets"][dataset][m])

    a9an, a9d, manifest9, cells9 = a9_inputs()
    a9 = json.loads(A9_SUMMARY.read_text(encoding="utf-8"))
    design = a9["design"]
    human_table9, status = a9an.human_configuration_table()
    if human_table9 is None:
        raise SystemExit(f"A9 human table {status}")
    import a9_human_target as ht

    Y = ht.response_labels(ht.load_liu()["codes"])
    labels9 = list(a9d.HUMAN_LABELS)
    results["liu_WC"] = {}
    for m in a9d.MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept, P, _gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
        H = np.vstack([human_table9[r["cfg"]] for r in kept])
        cfg_pos = {r["cfg"]: i for i, r in enumerate(kept)}
        cfg_idx, lab_idx = [], []
        lab_pos = {l: i for i, l in enumerate(labels9)}
        for i in range(Y.shape[0]):
            key = f"liu{i + 1:04d}"
            if key not in cfg_pos:
                continue
            for value in Y[i]:
                if value in lab_pos:
                    cfg_idx.append(cfg_pos[key])
                    lab_idx.append(lab_pos[value])
        human_rel = human_split_half(np.array(cfg_idx), np.array(lab_idx), len(kept), len(labels9))
        table = rotation_table(cells9[m], a9d.TASK, an)
        per_rot = a9_rotation_rows(kept, manifest9, table, a9d, design)
        check = np.vstack([np.mean([s[k] for k in a9d.a4.rotations(a9d.TASK)], axis=0) for s in per_rot])
        if np.abs(check - P).max() > 1e-12:
            raise SystemExit(f"{m} liu_WC: rotation table does not reproduce configuration_responses")
        model_rel = model_split_half(per_rot, a9d.a4.rotations(a9d.TASK))
        results["liu_WC"][m] = e3_entry(P, H, human_rel, model_rel, a9["models"][m])

    payload = header(
        "E3: a noise ceiling for answer agreement on the randomised renders (the frozen output correlation, "
        "option means removed), from split halves of each configuration's human trials and of the model's "
        "rotation set, set beside residual CEA under its own frozen correction",
        [A4_SUMMARY, A9_SUMMARY, A4_MANIFEST, A9_MANIFEST, SNOEK_ZIP]
        + [p for m in ("gemma4", "qwen3vl") for p in an.shard_files(ROOT / "results/a4", m)]
        + [p for m in ("gemma4", "qwen3vl") for p in an.shard_files(ROOT / "results/a9", m)],
    )
    payload["bootstrap"] = {"unit": "stimulus (one index for both matrices)", "draws": E3_BOOT, "seed": SEED,
                            "interval": "percentile 95%"}
    payload["a9_design"] = design
    payload["reading"] = ("descriptive: on a cell where Gemma 4 is Aligned, the gap survives the ceiling if the upper "
                          "end of the corrected output correlation's interval lies below the corrected residual CEA; "
                          "the two statistics differ in kind, so this is an observation, never a test")
    payload["datasets"] = results
    payload["path"] = str(write("icml_e3_answer_ceiling.json", payload, output))
    return payload


def single_rotation_cea(P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float, human: np.ndarray, an) -> float:
    tau = an.fit_tau(P, X_au, gender, lam)
    return an.cosine(an.remove_common(tau), an.remove_common(human))


def run_e5(output: Path | None = None) -> Dict[str, Any]:
    an, d, manifest, cells = a4_inputs()
    a4 = json.loads(A4_SUMMARY.read_text(encoding="utf-8"))
    store = json.loads(A4_HUMAN.read_text(encoding="utf-8"))
    results: Dict[str, Any] = {}
    for dataset in d.DATASETS:
        task = d.TASK_OF[dataset]
        human, lam = an.human_matrix(store, dataset)
        results[dataset] = {}
        for m in d.MODELS:
            responses = an.stimulus_responses(cells[m], task)
            main = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
            kept = [r for r in main if r["stim_id"] in responses]
            ids, X_au, gender = an.design(kept)
            full = single_rotation_cea(np.vstack([responses[s] for s in ids]), X_au, gender, lam, human, an)
            locked = a4["datasets"][dataset][m]["residual"]["cfa"]
            if abs(full - locked) > 1e-9:
                raise SystemExit(f"{m} {dataset}: residual CEA {full} is not the locked {locked}")
            table = rotation_table(cells[m], task, an)
            per: Dict[str, Any] = {}
            for rot in d.rotations(task):
                rows = [r for r in main if rot in table.get(r["stim_id"], {})]
                ids_r, X_r, g_r = an.design(rows)
                P_r = np.vstack([table[s][rot] for s in ids_r])
                per[str(rot)] = {"residual_cea": single_rotation_cea(P_r, X_r, g_r, lam, human, an), "n_stimuli": len(rows)}
            values = [v["residual_cea"] for v in per.values()]
            results[dataset][m] = {"full_set_locked": locked, "decision_locked": a4["datasets"][dataset][m]["decision"],
                                   "single_rotation": per, "min": float(min(values)), "max": float(max(values)),
                                   "range": float(max(values) - min(values))}
    a9an, a9d, manifest9, cells9 = a9_inputs()
    a9 = json.loads(A9_SUMMARY.read_text(encoding="utf-8"))
    design = a9["design"]
    store9 = json.loads(A9_HUMAN.read_text(encoding="utf-8"))
    human9, lam9 = an.human_matrix(store9, a9d.DATASET)
    results["liu_WC"] = {}
    for m in a9d.MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept, P, gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
        _ids, X_au, _g = an.design(kept)
        full = single_rotation_cea(P, X_au, gender, lam9, human9, an)
        locked = a9["models"][m]["residual"]["cfa"]
        if abs(full - locked) > 1e-9:
            raise SystemExit(f"{m} liu_WC: residual CEA {full} is not the locked {locked}")
        table = rotation_table(cells9[m], a9d.TASK, an)
        per = {}
        for rot in a9d.a4.rotations(a9d.TASK):
            single = {s: {rot: v[rot]} for s, v in table.items() if rot in v}
            one = {s: v[rot] for s, v in single.items()}
            kept_r, P_r, g_r, _l, _f = a9an.configuration_responses(one, manifest9, design)
            _i, X_r, _gg = an.design(kept_r)
            per[str(rot)] = {"residual_cea": single_rotation_cea(P_r, X_r, g_r, lam9, human9, an), "n_configurations": len(kept_r)}
        values = [v["residual_cea"] for v in per.values()]
        results["liu_WC"][m] = {"full_set_locked": locked, "decision_locked": a9["models"][m].get("decision"),
                                "single_rotation": per, "min": float(min(values)), "max": float(max(values)),
                                "range": float(max(values) - min(values))}
    payload = header(
        "E5: residual CEA from one option order at a time, in place of the mean over the complete rotation set, "
        "with the frozen fit, ridge, human matrix and common-profile removal",
        [A4_SUMMARY, A9_SUMMARY, A4_MANIFEST, A9_MANIFEST, A4_HUMAN, A9_HUMAN]
        + [p for m in ("gemma4", "qwen3vl") for p in an.shard_files(ROOT / "results/a4", m)]
        + [p for m in ("gemma4", "qwen3vl") for p in an.shard_files(ROOT / "results/a9", m)],
    )
    payload.pop("bootstrap")
    payload["a9_design"] = design
    payload["blind_readout_locked_copied"] = {
        m: {"cfa_six_labels_raw": a4["models"][m]["blind"]["cfa_six_labels"],
            "what": "raw CEA (no common-profile removal) of the option-free readout on basic_EA's six labels"}
        for m in d.MODELS}
    payload["datasets"] = results
    payload["path"] = str(write("icml_e5_rotation_cea.json", payload, output))
    return payload


# ---------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("analysis", choices=("e1", "e2", "e3", "e4", "e5"))
    parser.add_argument("--output", type=Path, help="Write here instead of research/reproduction/.")
    args = parser.parse_args(argv)
    run = {"e1": run_e1, "e2": run_e2, "e3": run_e3, "e4": run_e4, "e5": run_e5}[args.analysis]
    payload = run(args.output)
    print(payload["path"])


if __name__ == "__main__":
    main()
