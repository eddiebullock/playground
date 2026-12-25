#!/usr/bin/env python
"""Exploratory E25's analysis (DECISIONS 2026-12-25, decisions table row 130), on the Mac.

Reads the pulled E25 cells (results/icml_e25/cells), the detector rows (results/icml_e25/detector_rows.csv),
A4's and A10's avatar cells, the locked human matrices and A10.3's table, and writes
research/reproduction/icml_e25_photoreal.json. Frozen code is imported, never edited:
a4_analyse (stimulus_responses, design, fit_tau, remove_common, cosine, cue_null_p, replicate_check,
human_matrix), a10_analyse.prototype_reading, and the E16/E17 and E21 to E24 helpers.

    python research/scripts/icml_e25_photoreal.py analyse
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for extra in (ROOT, ROOT / "src", HERE):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_photoreal as e25  # noqa: E402

DATASETS = ("basic_WC", "basic_EA", "conversational_WC", "conversational_EA")
A10_MODELS = ("gemma4", "qwen3vl", "molmo2", "qwen3vl_2b", "qwen3vl_4b", "gemma4_e2b", "pixtral_12b", "internvl35_8b")
LARGE_MODELS = ("gemma4_31b", "qwen3vl_32b")
MODELS = A10_MODELS + LARGE_MODELS
BOUND = 0.30
ALPHA = 0.05
DEGENERATE_NORM = 0.01          # E16(e)
BOOTSTRAP_DRAWS = 2000
CUE_SHUFFLES = 9999
SPLITS = 20
SEED = 20261225
AVATAR_TOLERANCE = 1e-9
MONOTONE_SHARE = 0.70           # A4's V_RULES["detector_monotonic_share"]
EMOTIONS_READ_FOR_READABLE = 4
HARD_ROWS = ("anger", "disgust", "fear")
HARD_SHARE = 0.25
CARRIER_UP = 0.10
CARRIER_FLAT = 0.05
MAX_ABSTAIN = 0.90              # A4's V4
MAX_OPTION = 0.95


def frozen():
    from scripts import a4_analyse as an
    from scripts import a4_design as d

    return an, d


def family_index(an) -> List[int]:
    return [list(an.FAMILIES).index(f) for f in e25.MF_FAMILIES]


def restrict(tau: np.ndarray, an) -> np.ndarray:
    return np.asarray(tau, float)[:, family_index(an)]


def residual12(tau12: np.ndarray, human12: np.ndarray, an) -> float:
    return float(an.cosine(an.remove_common(tau12), an.remove_common(human12)))


def defined(tau12: np.ndarray) -> bool:
    return bool(np.linalg.norm(tau12) >= DEGENERATE_NORM)


UPPER12 = ("AU01", "AU02", "AU04", "AU05", "AU06")          # E16's upper face, within the twelve
LOWER12 = ("AU09", "AU12", "AU15", "AU17", "AU20", "AU25", "AU26")


def row_shares(tau12: np.ndarray, human12: np.ndarray, labels: Sequence[str], an) -> Dict[str, Any]:
    """E16's decomposition on twelve families: each option row's and each family's contribution to the
    residual cosine, and the upper face's share (E25(f), added before any E25 cell existed)."""
    RM, RH = an.remove_common(np.asarray(tau12, float)), an.remove_common(np.asarray(human12, float))
    size = float(np.linalg.norm(RM) * np.linalg.norm(RH))
    if size == 0:
        return {"total": None, "rows": {}, "hard_share": None, "families": {}, "upper_share": None}
    contributions = (RM * RH).sum(axis=1) / size
    columns = (RM * RH).sum(axis=0) / size
    total = float(contributions.sum())
    rows = {lab: float(contributions[k]) for k, lab in enumerate(labels)}
    families = {f: float(columns[j]) for j, f in enumerate(e25.MF_FAMILIES)}
    hard = float(sum(rows.get(e, 0.0) for e in HARD_ROWS))
    upper = float(sum(families[f] for f in UPPER12))
    return {"total": total, "rows": rows, "hard_contribution": hard,
            "hard_share": hard / total if total else None,
            "families": families, "upper_contribution": upper, "upper_share": upper / total if total else None}


def grouped_draw(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one bootstrap draw over distinct renders: a drawn render brings all its rows."""
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    picks = rng.integers(0, len(unique), len(unique))
    return np.concatenate([members[k] for k in picks])


def grouped_split(groups: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    unique, inverse = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(unique))
    half = set(order[: len(unique) // 2].tolist())
    first = np.array([k in half for k in inverse])
    return np.flatnonzero(first), np.flatnonzero(~first)


def outcome(value: Optional[float], ci: Sequence[float], p_cue: float, r_s: float, gate_ok: bool, is_defined: bool) -> str:
    """A4's three-way rule at the bound, as fixed in row 130 (descriptive, no Holm)."""
    if not is_defined:
        return "undefined"
    if not gate_ok:
        return "Inconclusive"
    if value is not None and value >= BOUND and ci[0] > 0 and p_cue < ALPHA:
        return "Aligned"
    if r_s > 0 and ci[1] / np.sqrt(r_s) < BOUND:
        return "Not aligned"
    return "Inconclusive"


def v4(P: np.ndarray) -> bool:
    mean = P.mean(axis=0)
    return bool(mean[-1] <= MAX_ABSTAIN and mean.max() <= MAX_OPTION)


def estimate12(P: np.ndarray, X: np.ndarray, gender: np.ndarray, groups: np.ndarray, lam: float, human12: np.ndarray,
               labels: Sequence[str], an, rng: np.random.Generator, draws: int = BOOTSTRAP_DRAWS,
               shuffles: int = CUE_SHUFFLES, splits: int = SPLITS) -> Dict[str, Any]:
    """Twelve-family residual CEA with its interval, cue-shuffle P, reliability, outcome and row shares."""
    tau12 = restrict(an.fit_tau(P, X, gender, lam), an)
    value = residual12(tau12, human12, an)
    is_defined = defined(tau12)
    boots = []
    for _ in range(draws):
        i = grouped_draw(groups, rng)
        boots.append(residual12(restrict(an.fit_tau(P[i], X[i], gender[i], lam), an), human12, an))
    boots = np.array(boots, float)
    ci = [float(v) for v in np.nanquantile(boots, [0.025, 0.975])] if np.isfinite(boots).any() else [float("nan")] * 2
    p_cue, q95 = an.cue_null_p(an.remove_common(tau12), an.remove_common(human12), shuffles, rng)
    halves = []
    for _ in range(splits):
        a, b = grouped_split(groups, rng)
        first = restrict(an.fit_tau(P[a], X[a], gender[a], lam), an)
        second = restrict(an.fit_tau(P[b], X[b], gender[b], lam), an)
        halves.append(an.cosine(an.remove_common(first), an.remove_common(second)))
    r_s = float(an.hae.spearman_brown(np.nanmean(halves))) if np.isfinite(halves).any() else float("nan")
    gate = v4(P)
    return {"residual_cea": value, "ci": ci, "p_cue": float(p_cue), "null_q95": float(q95), "r_s": r_s,
            "norm": float(np.linalg.norm(tau12)), "defined": is_defined, "v4": gate,
            "outcome": outcome(value, ci, p_cue, r_s, gate, is_defined),
            "rows": row_shares(tau12, human12, labels, an), "P_mean": [float(v) for v in P.mean(axis=0)],
            "n_rows": int(len(P)), "n_renders": int(len(np.unique(groups))), "tau12": np.round(tau12, 5).tolist()}


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def human_store() -> Dict[str, Any]:
    return json.loads((ROOT / "research/reproduction/human_au_effects.json").read_text(encoding="utf-8"))


def e25_cells(model: str) -> Tuple[Optional[List[Dict[str, Any]]], List[Path]]:
    """A model's E25 cells, each planned cell once, all scored ok under the defining commit; None if incomplete."""
    paths = sorted((e25.OUT_DIR / "cells").glob(f"cells_{model}_*.jsonl"))
    if not paths:
        return None, []
    rows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    planned = {e25.cell_key(c) for c in e25.planned_cells(e25.read_manifest(), 0, 1)}
    got = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("model") != model:
            raise SystemExit(f"{model}: a cell is not ok or names another model")
        got.setdefault(e25.cell_key(r), r)
    if set(got) != planned:
        return None, paths
    commits = {r.get("definition_commit") for r in got.values()}
    if len(commits) != 1:
        raise SystemExit(f"{model}: cells from several definition commits {commits}")
    return list(got.values()), paths


def manifest_by_set(rows: Sequence[Mapping[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows if r["set"] == name]


def photo_dataset(P_by_stim: Mapping[str, np.ndarray], manifest: Sequence[Mapping[str, Any]], dataset: str, an):
    wanted = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
    kept = [r for r in wanted if r["stim_id"] in P_by_stim]
    if len(kept) != len(wanted):
        raise SystemExit(f"{dataset}: {len(wanted) - len(kept)} configurations have no complete response")
    ids, X, gender = an.design(kept)
    P = np.vstack([P_by_stim[s] for s in ids])
    return P, X, gender, np.array(ids)


def avatar_fits(an, d) -> Tuple[Dict[str, Dict[str, Any]], List[Path]]:
    """Every A10 model's avatar matrix on A4's datasets by the frozen path, checked against the stored value."""
    import icml_exploratory_e16_e17 as e1617
    import icml_exploratory_e21_e24 as e2124

    _an, _d, manifest, cells, inputs = e2124.a4_cells()
    store = human_store()
    out: Dict[str, Dict[str, Any]] = {}
    for model in A10_MODELS:
        for dataset in DATASETS:
            task = d.TASK_OF[dataset]
            responses = an.stimulus_responses(cells[model], task)
            wanted = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
            kept = [r for r in wanted if r["stim_id"] in responses]
            ids, X, gender = an.design(kept)
            P = np.vstack([responses[s] for s in ids])
            human, lam = an.human_matrix(store, dataset)
            tau = an.fit_tau(P, X, gender, lam)
            stored = e1617.stored(model, dataset)["residual_cea"]
            got = float(an.cosine(an.remove_common(tau), an.remove_common(human)))
            if not abs(got - stored) <= AVATAR_TOLERANCE:
                raise SystemExit(f"{model} {dataset}: the avatar fit gives {got!r}, the stored value is {stored!r}")
            tau12, human12 = restrict(tau, an), restrict(human, an)
            out.setdefault(model, {})[dataset] = {"residual_cea_25": got, "residual_cea": residual12(tau12, human12, an),
                                                  "defined": defined(tau12), "norm": float(np.linalg.norm(tau12)),
                                                  "rows": row_shares(tau12, human12, list(d.HUMAN_LABELS[task]), an)}
    return out, inputs


# --------------------------------------------------------------------------
# Parts
# --------------------------------------------------------------------------


def detector_summary(path: Path, manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """V1': per family, the share of photographs whose detected intensity rises over the ladder (A4's criterion),
    and the mean change of every detector output from neutral to amplitude 1."""
    table = {r["stim_id"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    neutral = {r["photo"]: table.get(r["stim_id"]) for r in manifest if r["set"] == "neutral"}
    ladder = [r for r in manifest if r["set"] == "ladder"]
    outputs = [f"lf_AU{f[2:]}" for f in e25.MF_FAMILIES]

    def value(stim: str, column: str) -> Optional[float]:
        r = table.get(stim)
        if r is None or r.get("face_found") in ("0", 0) or r.get(column, "") == "":
            return None
        return float(r[column])

    rising: Dict[str, Dict[str, bool]] = {}
    change = np.zeros((len(e25.MF_FAMILIES), len(outputs)))
    counts = np.zeros(len(e25.MF_FAMILIES))
    for i, family in enumerate(e25.MF_FAMILIES):
        column = f"lf_AU{family[2:]}"
        for photo in e25.LONDON:
            series = {}
            for r in ladder:
                if r["photo"] == photo and r["ladder_family"] == family:
                    series[float(r["ladder_amplitude"])] = value(r["stim_id"], column)
            s = [series.get(a) for a in e25.LADDER_AMPLITUDES]
            rising.setdefault(family, {})[photo] = None not in s and s[0] <= s[1] <= s[2] and s[2] > s[0]
            top = [r for r in ladder if r["photo"] == photo and r["ladder_family"] == family and float(r["ladder_amplitude"]) == 1.0]
            base = neutral.get(photo)
            if top and base is not None and all(value(top[0]["stim_id"], c) is not None for c in outputs):
                change[i] += [value(top[0]["stim_id"], c) - float(base[c]) for c in outputs]
                counts[i] += 1
    shares = {f: float(np.mean(list(v.values()))) for f, v in rising.items()}
    mean_change = change / np.maximum(counts, 1)[:, None]
    diag = np.diag(mean_change)
    off = (mean_change.sum(axis=1) - diag) / (len(outputs) - 1)
    return {"share_rising": shares, "families_confirmed": sorted(f for f, s in shares.items() if s >= MONOTONE_SHARE),
            "n_confirmed": int(sum(s >= MONOTONE_SHARE for s in shares.values())),
            "mean_change_at_1": {f: dict(zip(outputs, np.round(mean_change[i], 4).tolist())) for i, f in enumerate(e25.MF_FAMILIES)},
            "own_change_at_1": dict(zip(e25.MF_FAMILIES, np.round(diag, 4).tolist())),
            "mean_off_target_change_at_1": dict(zip(e25.MF_FAMILIES, np.round(off, 4).tolist())),
            "faces_found": int(sum(1 for r in table.values() if r.get("face_found") in ("1", 1))), "rows": len(table)}


def readability(P_by_stim: Mapping[str, np.ndarray], manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    rows = []
    for r in manifest:
        if r["set"] == "prototype":
            rows.append({"stim_id": r["stim_id"], "set": "prototype", "prototype": r["prototype"],
                         "target": a10.PROTOTYPES["label_of"][r["prototype"]]})
        elif r["set"] == "neutral":
            rows.append({"stim_id": r["stim_id"], "set": "neutral"})
    return an10.prototype_reading(P_by_stim, rows)


def classifier_responses(path: Path) -> Dict[str, np.ndarray]:
    """A10.7's classifier on the E25 renders, its classes summed into the basic task's options (A10.7's mapping).
    A render with no face found has no response."""
    from scripts import a10_design as a10
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("face_found"):
            out[r["stim_id"]] = np.asarray(a10.classifier_options(r["probabilities"], options), float)
    return out


def classifier_part(path: Path, manifest: Sequence[Mapping[str, Any]], human12: Mapping[str, np.ndarray],
                    store: Mapping[str, Any], an, d, rng: np.random.Generator) -> Dict[str, Any]:
    """E25(g): the classifier as an anchor on photographs, as A10.7 on avatars: the prototype reading and
    twelve-family residual CEA on the basic datasets (renders without a face are left out and counted)."""
    P_by = classifier_responses(path)
    out: Dict[str, Any] = {"faces_found": len(P_by)}
    protos = [r for r in manifest if r["set"] in ("prototype", "neutral")]
    if all(r["stim_id"] in P_by for r in protos):
        out["readability"] = readability(P_by, manifest)
    for ds in ("basic_WC", "basic_EA"):
        wanted = [r for r in manifest if r["set"] == "main" and r["dataset"] == ds]
        kept = [r for r in wanted if r["stim_id"] in P_by]
        ids, X, gender = an.design(kept)
        P = np.vstack([P_by[s] for s in ids])
        lam = an.human_matrix(store, ds)[1]
        out[ds] = estimate12(P, X, gender, np.array(ids), lam, human12[ds], list(d.HUMAN_LABELS["basic"]), an, rng)
        out[ds]["share_without_face"] = 1 - len(kept) / len(wanted)
    return out


def reading_readability(per_model: Mapping[str, Mapping[str, Any]], avatar: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    readable = {m: v["emotions_read"] for m, v in per_model.items()}
    hard = {m: [e for e in HARD_ROWS if v["per_emotion"][e]["identities_correct"] >= 5] for m, v in per_model.items()}
    any_more = any(n >= EMOTIONS_READ_FOR_READABLE for n in readable.values()) or any(hard.values())
    most_avatar = max((v["emotions_read"] for v in avatar.values()), default=0)
    if any_more:
        text = "the photographs are readable where the avatars were not"
    elif max(readable.values(), default=0) <= most_avatar:
        text = "the carrier was not what limited reading"
    else:
        text = "reported as it is"
    return {"emotions_read": readable, "hard_emotions_read": hard, "most_on_avatars": most_avatar, "reading": text}


def carrier_reading(photo: Mapping[str, Mapping[str, Any]], avatar: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    shifts = []
    for m in avatar:
        for ds in DATASETS:
            p, a = photo.get(m, {}).get(ds), avatar[m].get(ds)
            if p and a and p["defined"] and a["defined"]:
                shifts.append(p["residual_cea"] - a["residual_cea"])
    median = float(np.median(shifts)) if shifts else None
    if median is None:
        text = "no pair defined on both carriers"
    elif median >= CARRIER_UP:
        text = "alignment was limited by the avatars"
    elif abs(median) <= CARRIER_FLAT:
        text = "the carrier changes little"
    else:
        text = "reported as it is"
    return {"n_pairs": len(shifts), "median_shift": median, "shifts_range": [min(shifts), max(shifts)] if shifts else None,
            "reading": text}


def hard_rows_reading(photo: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    reaching = sorted(f"{m}:{ds}" for m, block in photo.items() for ds, e in block.items()
                      if e["outcome"] == "Aligned" and e["rows"].get("hard_share") is not None
                      and e["rows"]["hard_share"] >= HARD_SHARE)
    text = ("on photographs alignment reaches anger, disgust and fear" if reaching
            else "alignment still rests on happiness, surprise and sadness")
    return {"aligned_reaching": reaching, "reading": text}


def run_analyse(output: Path = e25.SUMMARY) -> Dict[str, Any]:
    import icml_exploratory as ie
    import icml_exploratory_e21_e24 as e2124
    from scipy.stats import spearmanr

    an, d = frozen()
    manifest = e25.read_manifest()
    store = human_store()
    rng = np.random.default_rng(SEED)
    inputs: List[Path] = [e25.MANIFEST, ROOT / "research/reproduction/human_au_effects.json"]
    summary: Dict[str, Any] = {"what": "E25: Stage 3 on photographs edited by AU, twelve families", "exploratory": True,
                               "defined_in": e25.DECISION, "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
                               "families": list(e25.MF_FAMILIES)}
    detector = e25.OUT_DIR / "detector_rows.csv"
    summary["detector"] = detector_summary(detector, manifest) if detector.exists() else None
    if detector.exists():
        inputs.append(detector)
    human12 = {ds: restrict(an.human_matrix(store, ds)[0], an) for ds in DATASETS}
    summary["human_reference"] = {task: residual12(human12[f"{task}_WC"], human12[f"{task}_EA"], an)
                                  for task in ("basic", "conversational")}
    summary["human_reference_regions"] = {
        task: row_shares(human12[f"{task}_WC"], human12[f"{task}_EA"], list(d.HUMAN_LABELS[task]), an)
        for task in ("basic", "conversational")}
    avatar, avatar_inputs = avatar_fits(an, d)
    inputs += avatar_inputs
    import scripts.a10_analyse  # noqa: F401  (A10.6's avatar reading, from its stored summary)
    a10_6 = json.loads((ROOT / "results/a10/summary/prototypes.json").read_text(encoding="utf-8"))["models"]
    photo: Dict[str, Dict[str, Any]] = {}
    read: Dict[str, Any] = {}
    replicate: Dict[str, Any] = {}
    missing: List[str] = []
    for model in MODELS:
        rows, paths = e25_cells(model)
        if rows is None:
            missing.append(model)
            continue
        inputs += paths
        basic = an.stimulus_responses(rows, "basic")
        read[model] = readability(basic, manifest)
        for ds in DATASETS:
            task = d.TASK_OF[ds]
            responses = basic if task == "basic" else an.stimulus_responses(rows, task)
            P, X, gender, groups = photo_dataset(responses, manifest, ds, an)
            lam = an.human_matrix(store, ds)[1]
            labels = list(d.HUMAN_LABELS[task])
            photo.setdefault(model, {})[ds] = estimate12(P, X, gender, groups, lam, human12[ds], labels, an, rng)
        pairs = [(r, x) for r in manifest if r["set"] == "replicate"
                 for x in manifest if x["set"] == "main" and x["a4_stim_id"] == r["a4_stim_id"] and x["dataset"] == r["dataset"]]
        firsts, seconds, groups_rep = [], [], []
        for r, x in pairs:
            task = d.TASK_OF[r["dataset"]]
            resp = basic if task == "basic" else an.stimulus_responses(rows, task)
            if task == "basic":
                firsts.append(resp[x["stim_id"]])
                seconds.append(resp[r["stim_id"]])
                groups_rep.append(r["photo"])
        if firsts:
            replicate[model] = an.replicate_check(np.vstack(firsts), np.vstack(seconds), groups_rep, rng)
    classifier_path = e25.OUT_DIR / "classifier_rows.jsonl"
    if classifier_path.exists():
        inputs.append(classifier_path)
        summary["classifier"] = classifier_part(classifier_path, manifest, human12, store, an, d, rng)
    summary["missing_models"] = missing
    summary["readability"] = read
    summary["reading_1"] = reading_readability(read, {m: a10_6[m] for m in A10_MODELS if m in a10_6}) if read else None
    summary["photo"] = photo
    summary["avatar"] = avatar
    summary["reading_2"] = carrier_reading(photo, avatar)
    counts = {carrier: {o: sum(1 for m in block for ds in block[m] if block[m][ds].get("outcome") == o)
                        for o in ("Aligned", "Not aligned", "Inconclusive", "undefined")}
              for carrier, block in (("photo", photo),)}
    summary["photo_outcome_counts"] = counts["photo"]
    ranking = {}
    for ds in ("basic_WC", "basic_EA"):
        names = [m for m in A10_MODELS if m in photo and photo[m][ds]["defined"] and avatar[m][ds]["defined"]]
        if len(names) >= 3:
            rho = spearmanr([photo[m][ds]["residual_cea"] for m in names], [avatar[m][ds]["residual_cea"] for m in names]).statistic
            ranking[ds] = {"rho": float(rho), "models": names}
    summary["reading_3"] = ranking
    summary["reading_4"] = hard_rows_reading(photo)
    table = e2124.cross_model_table()
    link = {}
    for ds in ("basic_WC", "basic_EA"):
        values = {m: (photo[m][ds]["residual_cea"] if m in photo and photo[m][ds]["defined"] else None) for m in A10_MODELS}
        if sum(v is not None for v in values.values()) >= 6:
            link[ds] = e2124.accuracy_link(values, table)
    summary["accuracy_link"] = link
    summary["replicate"] = replicate
    summary["input_sha256"] = {ie.rel(p): ie.sha256(p) for p in sorted(set(inputs))}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    run_analyse()
