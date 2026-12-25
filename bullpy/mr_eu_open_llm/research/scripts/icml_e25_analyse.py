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
    # each render's rows in ascending order (as np.flatnonzero(inverse == k) gives them), found by one stable sort
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inverse, minlength=len(unique)))[:-1])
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
    import re

    paths = sorted(p for p in (e25.OUT_DIR / "cells").glob(f"cells_{model}_*.jsonl")
                   if re.fullmatch(rf"cells_{re.escape(model)}_\d+\.jsonl", p.name))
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


# --------------------------------------------------------------------------
# Row 130 additions (h) to (q), defined before any E25 cell existed
# --------------------------------------------------------------------------

TARGETS = ("locked", "matched")
NON_LATERAL8 = ("AU01", "AU04", "AU05", "AU09", "AU15", "AU17", "AU25", "AU26")
HUMAN_TOLERANCE = 1e-4
LARGE_CROP_ACCURACY = {"gemma4_31b": 0.408, "qwen3vl_32b": 0.472}   # A8's A3 table, addition (q)
LEAKAGE_MARGIN = 0.10
LOPO = {"draws": 200, "shuffles": 999, "splits": 6}                 # leave one photograph out, seed-averaged check
RECOVERY = {"replicates": 100, "draws": 200, "shuffles": 999, "splits": 6, "stimulus_logit_sd": 1.0, "gain_log_sd": 0.5}
RECOVERY_OBSERVERS = ("human_like", "half_shared", "different_cues", "prior_only")
RECOVERY_OUT = ROOT / "research/reproduction/icml_e25_recovery.json"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"
BLENDSHAPES = {"AU01": ("browInnerUp",), "AU02": ("browOuterUpLeft", "browOuterUpRight"),
               "AU04": ("browDownLeft", "browDownRight"), "AU05": ("eyeWideLeft", "eyeWideRight"),
               "AU06": ("cheekSquintLeft", "cheekSquintRight"), "AU09": ("noseSneerLeft", "noseSneerRight"),
               "AU12": ("mouthSmileLeft", "mouthSmileRight"), "AU15": ("mouthFrownLeft", "mouthFrownRight"),
               "AU17": ("mouthShrugLower",), "AU20": ("mouthStretchLeft", "mouthStretchRight"),
               "AU25": ("mouthClose",), "AU26": ("jawOpen",)}
BLENDSHAPE_SIGN = {"AU25": -1.0}


def cols(families: Sequence[str]) -> List[int]:
    return [e25.MF_FAMILIES.index(f) for f in families]


def residual_on(tau12: np.ndarray, human12: np.ndarray, families: Sequence[str], an) -> float:
    j = cols(families)
    return float(an.cosine(an.remove_common(np.asarray(tau12)[:, j]), an.remove_common(np.asarray(human12)[:, j])))


def interval(values: np.ndarray) -> List[float]:
    values = np.asarray(values, float)
    if not np.isfinite(values).any():
        return [float("nan"), float("nan")]
    return [float(v) for v in np.nanquantile(values, [0.025, 0.975])]


def estimate_multi(P: np.ndarray, X: np.ndarray, gender: np.ndarray, groups: np.ndarray, lam: float,
                   targets: Mapping[str, np.ndarray], labels: Sequence[str], an, rng: np.random.Generator,
                   draws: int = BOOTSTRAP_DRAWS, shuffles: int = CUE_SHUFFLES, splits: int = SPLITS
                   ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """estimate12 against several human targets from the same fits and draws (addition (h)), with the
    eight non-lateral families (addition (n)). Returns the entry and each target's bootstrap values."""
    tau12 = restrict(an.fit_tau(P, X, gender, lam), an)
    is_defined = defined(tau12)
    boots = np.array([restrict(an.fit_tau(P[i], X[i], gender[i], lam), an)
                      for i in (grouped_draw(groups, rng) for _ in range(draws))])
    cue = {name: an.cue_null_p(an.remove_common(tau12), an.remove_common(H), shuffles, rng) for name, H in targets.items()}
    halves = []
    for _ in range(splits):
        a, b = grouped_split(groups, rng)
        first = restrict(an.fit_tau(P[a], X[a], gender[a], lam), an)
        second = restrict(an.fit_tau(P[b], X[b], gender[b], lam), an)
        halves.append(an.cosine(an.remove_common(first), an.remove_common(second)))
    r_s = float(an.hae.spearman_brown(np.nanmean(halves))) if np.isfinite(halves).any() else float("nan")
    gate = v4(P)
    entry: Dict[str, Any] = {"r_s": r_s, "norm": float(np.linalg.norm(tau12)), "defined": is_defined, "v4": gate,
                             "P_mean": [float(v) for v in P.mean(axis=0)], "n_rows": int(len(P)),
                             "n_renders": int(len(np.unique(groups))), "tau12": np.round(tau12, 6).tolist(), "targets": {}}
    values: Dict[str, np.ndarray] = {}
    for name, H in targets.items():
        value = residual12(tau12, H, an)
        values[name] = np.array([residual12(b, H, an) for b in boots], float)
        ci = interval(values[name])
        p_cue, q95 = cue[name]
        nl = np.array([residual_on(b, H, NON_LATERAL8, an) for b in boots], float)
        entry["targets"][name] = {"residual_cea": value, "ci": ci, "p_cue": float(p_cue), "null_q95": float(q95),
                                  "outcome": outcome(value, ci, p_cue, r_s, gate, is_defined),
                                  "rows": row_shares(tau12, H, labels, an),
                                  "non_lateral8": {"residual_cea": residual_on(tau12, H, NON_LATERAL8, an), "ci": interval(nl)}}
    return entry, values


def view(entry: Mapping[str, Any], target: str) -> Dict[str, Any]:
    """One target's statistics with the entry's shared ones, as the readings take them."""
    return {**{k: v for k, v in entry.items() if k != "targets"}, **entry["targets"][target]}


def views(block: Mapping[str, Mapping[str, Mapping[str, Any]]], target: str) -> Dict[str, Dict[str, Any]]:
    return {m: {ds: view(e, target) for ds, e in per.items()} for m, per in block.items()}


# ---- (h) the matched human target, and (l) its anchors --------------------------------------------------


def subject_fits(frame, labels: Sequence[str], label_col: str, lam: float):
    """human_au_effects.fit_subject_effects' steps, keeping each subject's coefficients (S, L, 2 + 33) as well
    as the do effects over the subject's own trials (S, L, E)."""
    import human_au_effects as hae

    names, members = hae.effect_index()
    subs = sorted(frame["sub"].unique())
    fitted_all, own = [], []
    for sub in subs:
        dd = frame[frame["sub"] == sub]
        X_au = dd[hae.AU_COLS].to_numpy(float)
        g = (dd["face_gender"].to_numpy() == "M").astype(float) - 0.5
        X_cov = np.column_stack([np.ones(len(dd)), g])
        X = np.column_stack([X_cov, X_au])
        pen = np.r_[0.0, 0.0, np.full(len(hae.AU_COLS), lam)]
        y_all = dd[label_col].to_numpy()
        fitted = np.vstack([hae.fit_ridge_logit(X, (y_all == label).astype(float), pen=pen) for label in labels])
        fitted_all.append(fitted)
        own.append(hae.do_effects(X_au, X_cov, fitted, members))
    return subs, np.array(fitted_all), np.array(own)


def matched_effects(fitted: np.ndarray, X_au: np.ndarray, gender: np.ndarray) -> np.ndarray:
    """Each subject's model G-computed over a given design (rows of 33 amplitudes and centred gender)."""
    import human_au_effects as hae

    _names, members = hae.effect_index()
    X_cov = np.column_stack([np.ones(len(X_au)), gender])
    return np.array([hae.do_effects(X_au, X_cov, f, members) for f in fitted])


def human_targets(an, store: Mapping[str, Any], manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per dataset: the locked and matched twelve-family matrices, and each observer's matrix under both."""
    import human_au_effects as hae

    frames, _ = hae.load_zip(SNOEK_ZIP)
    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    idx = family_index(an)
    out: Dict[str, Dict[str, Any]] = {}
    for ds in DATASETS:
        frame, label_col = frames[ds]
        labels = hae.LABEL_ORDER[label_col]
        locked, lam = an.human_matrix(store, ds)
        subs, fitted, own = subject_fits(frame, labels, label_col, lam)
        gap = float(np.abs(own[:, :, fam].mean(axis=0) - locked).max())
        if not gap <= HUMAN_TOLERANCE:
            raise SystemExit(f"{ds}: the refit observers' mean differs from the locked human matrix by {gap!r}")
        _ids, X, gender = an.design([r for r in manifest if r["set"] == "main" and r["dataset"] == ds])
        matched = matched_effects(fitted, X, gender)[:, :, fam]
        out[ds] = {"locked": restrict(locked, an), "matched": np.asarray(matched.mean(axis=0))[:, idx],
                   "observers": {"locked": own[:, :, fam][:, :, idx], "matched": matched[:, :, idx]},
                   "gap": gap, "n_subjects": len(subs), "labels": list(labels)}
    return out


def anchors(targets: Mapping[str, Mapping[str, Any]], an) -> Dict[str, Any]:
    """(l): each observer's twelve-family residual CEA against the others' mean, and E11's prototype matrix."""
    import human_au_effects as hae
    import icml_exploratory_e8_e11 as e811

    out: Dict[str, Any] = {}
    for ds, block in targets.items():
        entry: Dict[str, Any] = {"gap_to_locked": block["gap"], "n_subjects": block["n_subjects"]}
        for t in TARGETS:
            loo = e811.leave_one_out(block["observers"][t], an.remove_common, an.cosine)
            entry[t] = {"observers": e811.describe(loo), "values": [float(v) for v in loo],
                        "non_lateral8": e811.describe(np.array([
                            residual_on(m, (block["observers"][t].sum(axis=0) - m) / (block["n_subjects"] - 1), NON_LATERAL8, an)
                            for m in block["observers"][t]]))}
        if ds.startswith("basic"):
            proto = e811.prototype_matrix(block["labels"], hae.FAMILIES, hae.CLASSIC)[:, family_index(an)]
            entry["prototype_matrix"] = {t: residual12(proto, block[t], an) for t in TARGETS}
        out[ds] = entry
    return out


def percentiles(block: Mapping[str, Mapping[str, Mapping[str, Any]]], anchor: Mapping[str, Any]) -> Dict[str, Any]:
    """Each value as the share of observers below it, for its dataset and target."""
    out: Dict[str, Any] = {}
    for m, per in block.items():
        for ds, e in per.items():
            for t in TARGETS:
                v = e["targets"][t]["residual_cea"]
                obs = np.array(anchor[ds][t]["values"])
                out.setdefault(m, {}).setdefault(ds, {})[t] = float(np.mean(obs < v)) if e["defined"] else None
    return out


# ---- (i), (j): carrier comparisons ---------------------------------------------------------------------


def carrier_comparison(first: Mapping[str, Mapping[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]],
                       second: Mapping[str, Mapping[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]],
                       target: str, datasets: Sequence[str]) -> Dict[str, Any]:
    """Median over model-dataset pairs of first minus second: raw, and on values divided by the square root of
    their split-half reliability (where positive on both); each with a percentile interval from the carriers'
    independent bootstrap draws, paired draw by draw."""
    raw, corr, raw_boot, corr_boot, names = [], [], [], [], []
    for m in first:
        if m not in second:
            continue
        for ds in datasets:
            if ds not in first[m] or ds not in second[m]:
                continue
            (e1, b1), (e2, b2) = first[m][ds], second[m][ds]
            if not (e1["defined"] and e2["defined"]):
                continue
            v1, v2 = e1["targets"][target]["residual_cea"], e2["targets"][target]["residual_cea"]
            raw.append(v1 - v2)
            raw_boot.append(b1[target] - b2[target])
            names.append(f"{m}:{ds}")
            if e1["r_s"] > 0 and e2["r_s"] > 0:
                s1, s2 = np.sqrt(e1["r_s"]), np.sqrt(e2["r_s"])
                corr.append(v1 / s1 - v2 / s2)
                corr_boot.append(b1[target] / s1 - b2[target] / s2)

    def summary(points, boots):
        if not points:
            return {"n_pairs": 0, "median_shift": None, "ci": None}
        return {"n_pairs": len(points), "median_shift": float(np.median(points)),
                "ci": interval(np.nanmedian(np.vstack(boots), axis=0)), "range": [float(min(points)), float(max(points))]}

    out = {"pairs": names, "raw": summary(raw, raw_boot), "reliability_corrected": summary(corr, corr_boot)}
    med = out["raw"]["median_shift"]
    out["reading"] = ("no pair defined on both carriers" if med is None else
                      "alignment was limited by the avatars" if med >= CARRIER_UP else
                      "the carrier changes little" if abs(med) <= CARRIER_FLAT else "reported as it is")
    return out


def reading_5(photo: Mapping[str, Any], avatar12: Mapping[str, Any], target: str) -> Dict[str, Any]:
    """Addition (r): each larger model's avatar-12 value and outcome, its photograph value, and its avatar-12 value
    minus the best avatar-12 value among the eight A10 models, per basic dataset."""
    out: Dict[str, Any] = {}
    for model in LARGE_MODELS:
        for ds in ("basic_WC", "basic_EA"):
            mine = avatar12.get(model, {}).get(ds)
            if mine is None:
                continue
            t = mine["targets"][target]
            eight = [avatar12[m][ds]["targets"][target] for m in A10_MODELS if ds in avatar12.get(m, {})]
            best = max((e["residual_cea"] for e in eight if e.get("residual_cea") is not None and np.isfinite(e["residual_cea"])),
                       default=None)
            aligned8 = any(e["outcome"] == "Aligned" for e in eight)
            p = photo.get(model, {}).get(ds, {}).get("targets", {}).get(target)
            value = t.get("residual_cea")
            entry = {"avatar12": value, "avatar12_outcome": t["outcome"],
                     "photo": p.get("residual_cea") if p else None, "photo_outcome": p.get("outcome") if p else None,
                     "minus_best_of_eight": (value - best) if (value is not None and best is not None) else None,
                     "any_of_eight_aligned": aligned8}
            if t["outcome"] == "Aligned" and not aligned8:
                entry["statement"] = "a model that reads the avatars aligns on them where none of the eight does"
            elif t["outcome"] != "Aligned":
                entry["statement"] = "reading the avatars did not bring alignment"
            else:
                entry["statement"] = "Aligned on avatar-12, as at least one of the eight is"
            out[f"{model}:{ds}"] = entry
    return out


def ranking(first, second, target: str, datasets: Sequence[str]) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    out = {}
    for ds in datasets:
        names = [m for m in first if m in second and ds in first[m] and ds in second[m]
                 and first[m][ds][0]["defined"] and second[m][ds][0]["defined"]]
        if len(names) >= 3:
            rho = spearmanr([first[m][ds][0]["targets"][target]["residual_cea"] for m in names],
                            [second[m][ds][0]["targets"][target]["residual_cea"] for m in names]).statistic
            out[ds] = {"rho": float(rho), "models": names}
    return out


# ---- (k) readability without the abstain option, and per emotion ------------------------------------------


def neutral_relative(P_by: Mapping[str, np.ndarray], rows: Sequence[Mapping[str, Any]], identity: str) -> Dict[str, Any]:
    """A prototype is read when its target is the named option whose renormalised probability rises most from
    the same face's neutral render; per emotion, hit minus false-alarm rates under that criterion and under
    A10.6's plain top option."""
    import math

    from scripts import a10_design as a10
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    named = [o for o in options if o != d.ABSTAIN]
    k = [options.index(o) for o in named]
    neutral = {r[identity]: P_by[r["stim_id"]] for r in rows if r["set"] == "neutral"}
    protos = [r for r in rows if r["set"] == "prototype"]

    def renorm(p):
        q = np.asarray(p, float)[k]
        return q / q.sum()

    def unique_top(values, names):
        best = np.flatnonzero(values == values.max())
        return names[int(best[0])] if len(best) == 1 else None

    rel = {r["stim_id"]: unique_top(renorm(P_by[r["stim_id"]]) - renorm(neutral[r[identity]]), named) for r in protos}
    top = {r["stim_id"]: unique_top(np.asarray(P_by[r["stim_id"]], float), options) for r in protos}
    n_identities = len({r[identity] for r in protos})
    need = math.ceil(a10.PROTOTYPES["rule"]["min_identities"] * n_identities / 8)
    per_emotion, hit_fa = {}, {}
    for label in sorted(a10.PROTOTYPES["aus"]):
        target = a10.PROTOTYPES["label_of"][label]
        mine = [r for r in protos if r["prototype"] == label]
        others = [r for r in protos if r["prototype"] != label]
        per_emotion[label] = {"identities_correct": int(sum(rel[r["stim_id"]] == target for r in mine)), "identities": len(mine)}
        hit_fa[label] = {crit: float(np.mean([resp[r["stim_id"]] == target for r in mine])
                                     - np.mean([resp[r["stim_id"]] == target for r in others]))
                         for crit, resp in (("neutral_relative", rel), ("top_option", top))}
    return {"accuracy": float(np.mean([rel[r["stim_id"]] == a10.PROTOTYPES["label_of"][r["prototype"]] for r in protos])),
            "per_emotion": per_emotion, "min_identities": need,
            "emotions_read": int(sum(v["identities_correct"] >= need for v in per_emotion.values())),
            "hit_minus_false_alarm": hit_fa}


def proto_rows(rows: Sequence[Mapping[str, Any]], sets: Mapping[str, str], identity: Callable[[Mapping[str, Any]], str]
               ) -> List[Dict[str, Any]]:
    """Manifest rows renamed to A10.6's sets (prototype, neutral) with an identity key and A10.6's target."""
    from scripts import a10_design as a10

    out = []
    for r in rows:
        if r["set"] in sets:
            row = {"stim_id": r["stim_id"], "set": sets[r["set"]], "identity": identity(r)}
            if row["set"] == "prototype":
                row.update(prototype=r["prototype"], target=a10.PROTOTYPES["label_of"][r["prototype"]])
            out.append(row)
    return out


def read_both(P_by: Mapping[str, np.ndarray], rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    from scripts import a10_analyse as an10

    return {"a10_6_rule": an10.prototype_reading(P_by, rows), "neutral_relative": neutral_relative(P_by, rows, "identity")}


# ---- (m) recovery on the E25 design ------------------------------------------------------------------------


def permute_within(W: np.ndarray, families: Sequence[str], order: Sequence[int], an) -> np.ndarray:
    """a4_recovery.permute_families among the given families only (each family's weight moved to another's
    columns, spread over its own sides); families outside the list keep zero."""
    groups = [list(an.FAMILY_MEMBERS[list(an.FAMILIES).index(f)]) for f in families]
    out = np.zeros_like(W)
    for j, members in enumerate(groups):
        source = groups[order[j]]
        out[:, members] = W[:, source].sum(axis=1, keepdims=True) / len(members)
    return out


def recovery_weights(name: str, W12: np.ndarray, rng: np.random.Generator, an) -> np.ndarray:
    fams = list(e25.MF_FAMILIES)
    if name == "human_like":
        return W12
    if name == "prior_only":
        return np.zeros_like(W12)
    if name == "different_cues":
        return permute_within(W12, fams, rng.permutation(len(fams)), an)
    if name == "half_shared":  # half the families' effects permuted among themselves, the other half kept
        moved = sorted(rng.choice(len(fams), len(fams) // 2, replace=False).tolist())
        order = list(range(len(fams)))
        for a, b in zip(moved, rng.permutation(moved)):
            order[a] = int(b)
        return permute_within(W12, fams, order, an)
    raise ValueError(name)


def _recovery_one(args: Tuple) -> Dict[str, Any]:
    from scripts import a4_recovery as rec

    name, ds, replicate, X, gender, groups, W12, base, human12, lam, labels = args
    an, _d = frozen()
    rng = np.random.default_rng([SEED, DATASETS.index(ds), RECOVERY_OBSERVERS.index(name), replicate])
    target = recovery_weights(name, W12, rng, an)
    gain = np.exp(rng.normal(0, RECOVERY["gain_log_sd"], (1, X.shape[1])))
    P = rec.respond(target, base, X * gain, gender, rng, RECOVERY["stimulus_logit_sd"])
    entry, _ = estimate_multi(P, X, gender, groups, lam, {"locked": human12}, labels, an, rng,
                              draws=RECOVERY["draws"], shuffles=RECOVERY["shuffles"], splits=RECOVERY["splits"])
    t = entry["targets"]["locked"]
    return {"observer": name, "dataset": ds, "replicate": replicate, "outcome": t["outcome"],
            "residual_cea": t["residual_cea"], "ci": t["ci"], "p_cue": t["p_cue"], "r_s": entry["r_s"]}


def run_recovery(output: Path = RECOVERY_OUT, replicates: int = RECOVERY["replicates"], processes: int = 6) -> Dict[str, Any]:
    """(m): synthetic observers through the E25 estimator on the photograph arm's design. Needs no cell."""
    import multiprocessing as mp

    import icml_exploratory as ie
    from scripts import a4_recovery as rec

    an, d = frozen()
    manifest = e25.read_manifest()
    store = human_store()
    keep = [c for c in range(len(an.hae.AU_COLS)) if an.hae.AU_COLS[c][:4] in e25.MF_FAMILIES]
    tasks = []
    truth = {}
    for ds in DATASETS:
        rows = [r for r in manifest if r["set"] == "main" and r["dataset"] == ds]
        ids, X, gender = an.design(rows)
        W, base = rec.human_weights(store, ds)
        W12 = np.zeros_like(W)
        W12[:, keep] = W[:, keep]
        human12 = restrict(an.human_matrix(store, ds)[0], an)
        lam = an.human_matrix(store, ds)[1]
        labels = list(d.HUMAN_LABELS[d.TASK_OF[ds]])
        truth[ds] = residual12(restrict(rec.true_tau(W12, base, X, gender), an), human12, an)
        for name in RECOVERY_OBSERVERS:
            for k in range(replicates):
                tasks.append((name, ds, k, X, gender, np.array(ids), W12, base, human12, lam, labels))
    with mp.get_context("spawn").Pool(processes) as pool:
        results = pool.map(_recovery_one, tasks, chunksize=4)
    table: Dict[str, Any] = {}
    for ds in DATASETS:
        for name in RECOVERY_OBSERVERS:
            mine = [r for r in results if r["dataset"] == ds and r["observer"] == name]
            table.setdefault(ds, {})[name] = {
                "n": len(mine), **{o: float(np.mean([r["outcome"] == o for r in mine]))
                                   for o in ("Aligned", "Not aligned", "Inconclusive", "undefined")},
                "median_residual_cea": float(np.median([r["residual_cea"] for r in mine]))}
    pooled = {name: {o: float(np.mean([r["outcome"] == o for r in results if r["observer"] == name]))
                     for o in ("Aligned", "Not aligned", "Inconclusive", "undefined")} for name in RECOVERY_OBSERVERS}
    payload = {"what": "E25 addition (m): recovery of the twelve-family rule on the photograph arm's design",
               "exploratory": True, "defined_in": e25.DECISION + ", addition (m)", "settings": RECOVERY,
               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
               "manifest_sha256": e25.sha256(e25.MANIFEST),
               "human_like_noiseless_residual_cea": truth, "by_dataset": table, "pooled": pooled,
               "replicates": results}
    output.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return payload


# ---- (n) leave one photograph out ---------------------------------------------------------------------------


def leave_one_photo_out(P, X, gender, groups, photos, lam, targets, labels, an, rng) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for photo in sorted(set(photos)):
        keep = np.flatnonzero(np.asarray(photos) != photo)
        entry, _ = estimate_multi(P[keep], X[keep], gender[keep], groups[keep], lam, targets, labels, an, rng, **LOPO)
        out[photo] = {t: {"residual_cea": entry["targets"][t]["residual_cea"], "outcome": entry["targets"][t]["outcome"]}
                      for t in targets}
    return out


def lopo_summary(lopo: Mapping[str, Any], full: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for t in TARGETS:
        values = [v[t]["residual_cea"] for v in lopo.values()]
        out[t] = {"range": [float(np.nanmin(values)), float(np.nanmax(values))],
                  "outcome_changes": sorted(p for p, v in lopo.items() if v[t]["outcome"] != full["targets"][t]["outcome"])}
    return out


# ---- (o) measuring the edits independently -------------------------------------------------------------------


def blendshape_scores(path: Path) -> Dict[str, np.ndarray]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("face_found"):
            s = r["scores"]
            out[r["stim_id"]] = np.array([BLENDSHAPE_SIGN.get(f, 1.0) * float(np.mean([s[n] for n in BLENDSHAPES[f]]))
                                          for f in e25.MF_FAMILIES])
    return out


def transfer_matrix(scores: Mapping[str, np.ndarray], manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """T: rows are the blendshape families' least-squares regressions on the twelve instructed amplitudes (with
    an intercept), columns the instructed families; each row scaled so its own family's coefficient is 1 where
    that coefficient is positive."""
    rows = [r for r in e25.unique_renders(manifest, ("main",)) if r["stim_id"] in scores]
    A = np.array([[json.loads(r["families"]).get(f, 0.0) for f in e25.MF_FAMILIES] for r in rows], float)
    Y = np.vstack([scores[r["stim_id"]] for r in rows])
    Z = np.column_stack([np.ones(len(A)), A])
    coef = np.linalg.lstsq(Z, Y, rcond=None)[0]
    T = coef[1:].T.copy()
    raw_diag = np.diag(T).copy()
    for i in range(len(T)):
        if T[i, i] > 0:
            T[i] /= T[i, i]
    off = np.abs(T - np.diag(np.diag(T))).sum() / np.abs(T).sum()
    return {"T": np.round(T, 5).tolist(), "raw_own_coefficient": dict(zip(e25.MF_FAMILIES, np.round(raw_diag, 5).tolist())),
            "off_diagonal_share": float(off), "n_renders": len(rows),
            "families_with_positive_own_coefficient": [f for f, v in zip(e25.MF_FAMILIES, raw_diag) if v > 0]}


def leakage(photo: Mapping[str, Mapping[str, Tuple[Dict[str, Any], Any]]], targets: Mapping[str, Mapping[str, Any]],
            T: np.ndarray, an) -> Dict[str, Any]:
    """Each model's photograph value against the human matrix passed through T (H12 . T: a model that used the
    human cues on the movements the edits actually make), beside its value against H12."""
    out: Dict[str, Any] = {}
    for m, per in photo.items():
        for ds, (e, _b) in per.items():
            tau12 = np.array(e["tau12"])
            for t in TARGETS:
                H = targets[ds][t]
                v, v_leak = residual12(tau12, H, an), residual12(tau12, H @ T, an)
                out.setdefault(m, {}).setdefault(ds, {})[t] = {"value": v, "through_T": v_leak, "difference": v_leak - v,
                                                               "flag": bool(e["defined"] and v_leak - v >= LEAKAGE_MARGIN)}
    return out


def identity_summary(path: Path, manifest: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    main_ids = {r["stim_id"] for r in manifest if r["set"] == "main"}
    per: Dict[str, List[float]] = {}
    found, total = 0, 0
    for r in csv.DictReader(path.open(encoding="utf-8")):
        total += 1
        found += int(r["face_found"] == "1")
        if r["stim_id"] in main_ids and r["similarity_to_neutral"] != "":
            per.setdefault(r["photo"], []).append(float(r["similarity_to_neutral"]))
    return {"faces_found": found, "renders": total,
            "main_renders_by_photo": {p: {"n": len(v), "mean": float(np.mean(v)), "min": float(np.min(v)),
                                          "q05": float(np.quantile(v, 0.05))} for p, v in sorted(per.items())}}


# ---- (p) the photograph additions ----------------------------------------------------------------------------


def arm_cells(model: str, arm: str) -> Tuple[Optional[List[Dict[str, Any]]], List[Path]]:
    """A model's cells for arm b or avatar: each planned cell once, all ok, one definition commit."""
    import re

    paths = sorted(p for p in (e25.OUT_DIR / "cells").glob(f"cells_{model}_{arm}_*.jsonl")
                   if re.fullmatch(rf"cells_{re.escape(model)}_{arm}_\d+\.jsonl", p.name))
    if not paths:
        return None, []
    rows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if arm == "b":
        planned = list(e25.planned_cells_b(e25.read_manifest(), e25.read_manifest(e25.MANIFEST_B), 0, 1))
    else:
        planned = list(e25.planned_cells_avatar(e25.read_manifest(e25.MANIFEST_AVATAR), 0, 1))
    key = lambda c: (*e25.cell_key(c), c["wording"])  # noqa: E731
    got = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("model") != model or r.get("arm") != arm:
            raise SystemExit(f"{model} {arm}: a cell is not ok or names another model or arm")
        got.setdefault(key(r), r)
    if set(got) != {key(c) for c in planned}:
        return None, paths
    if len({r.get("definition_commit") for r in got.values()}) != 1:
        raise SystemExit(f"{model} {arm}: cells from several definition commits")
    return list(got.values()), paths


def seed_share(responses: Mapping[str, np.ndarray], triples: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Share of response variance due to seed: the mean within-render variance over seeds over the total
    variance over every render and seed, averaged over options."""
    arr = np.array([[responses[s] for s in t] for t in triples if all(s in responses for s in t)], float)
    if len(arr) < 2:
        return {"n_renders": int(len(arr)), "share": None}
    within = arr.var(axis=1, ddof=1).mean(axis=0)
    total = arr.reshape(-1, arr.shape[-1]).var(axis=0, ddof=1)
    return {"n_renders": int(len(arr)), "share": float(within.sum() / total.sum())}


def b_part(model: str, rows: Sequence[Mapping[str, Any]], main_rows: Sequence[Mapping[str, Any]],
           photo_rows: Sequence[Mapping[str, Any]], targets, store, an, d, rng) -> Dict[str, Any]:
    """(p): V3, the extra seeds, the seed-averaged sensitivity, eight more photographs and the wordings."""
    b = e25.read_manifest(e25.MANIFEST_B)
    by_wording = {w: [r for r in rows if r["wording"] == w] for w in ("frozen", *e25.WORDINGS)}
    main_basic = an.stimulus_responses(photo_rows, "basic")
    main_conv = an.stimulus_responses(photo_rows, "conversational")
    frozen_basic = {**main_basic, **an.stimulus_responses(by_wording["frozen"], "basic")}
    frozen_conv = {**main_conv, **an.stimulus_responses(by_wording["frozen"], "conversational")}
    out: Dict[str, Any] = {}
    source = {r["a4_stim_id"]: r for r in main_rows if r["set"] == "main"}
    v3 = [r for r in b if r["set"] == "v3"]
    first = np.vstack([frozen_basic[source[r["a4_stim_id"]]["stim_id"]] for r in v3])
    second = np.vstack([frozen_basic[r["stim_id"]] for r in v3])
    out["v3"] = an.replicate_check(first, second, [source[r["a4_stim_id"]]["photo"] for r in v3], rng)
    triples = []
    for r in (x for x in b if x["set"] == "seed" and int(x["replicate"]) == e25.SEED_SET_REPLICATES[0]):
        fam = json.loads(r["families"])
        triples.append([e25.stim_id(r["photo"], fam, k) for k in (0, *e25.SEED_SET_REPLICATES)])
    out["seed_share"] = seed_share(frozen_basic, triples)
    none_ids = {photo: [e25.stim_id(photo, {}, k) for k in (0, *e25.NONE_SEED_REPLICATES)] for photo in e25.LONDON}
    out["seed_none_share"] = {task: seed_share(resp, list(none_ids.values()))
                              for task, resp in (("basic", frozen_basic), ("conversational", frozen_conv))}
    averaged = {}
    for ds in DATASETS:
        task = d.TASK_OF[ds]
        resp = dict(main_basic if task == "basic" else main_conv)
        pool = frozen_basic if task == "basic" else frozen_conv
        for photo, ids in none_ids.items():
            resp[ids[0]] = np.mean([pool[s] for s in ids], axis=0)
        P, X, gender, groups = photo_dataset(resp, main_rows, ds, an)
        lam = an.human_matrix(store, ds)[1]
        entry, _ = estimate_multi(P, X, gender, groups, lam, {t: targets[ds][t] for t in TARGETS},
                                  list(d.HUMAN_LABELS[task]), an, rng, **LOPO)
        averaged[ds] = {t: {"residual_cea": entry["targets"][t]["residual_cea"], "outcome": entry["targets"][t]["outcome"]}
                        for t in TARGETS}
    out["seed_averaged_no_family"] = averaged
    sets = {"prototype": "prototype", "neutral": "neutral"}
    extra_sets = {"prototype_extra": "prototype", "neutral_extra": "neutral"}
    ident = lambda r: r["photo"]  # noqa: E731
    main8 = proto_rows(main_rows, sets, ident)
    extra8 = proto_rows(b, extra_sets, ident)
    out["extra_photographs"] = {"extra_8": read_both(frozen_basic, extra8), "all_16": read_both(frozen_basic, main8 + extra8)}
    out["wordings"] = {}
    for w in e25.WORDINGS:
        resp = an.stimulus_responses(by_wording[w], "basic")
        out["wordings"][w] = {"main_8": read_both(resp, main8), "all_16": read_both(resp, main8 + extra8)}
    return out


# ---- (q) the link with accuracy, ten models ----------------------------------------------------------------


def accuracy_link10(photo: Mapping[str, Mapping[str, Tuple[Dict[str, Any], Any]]], table: Mapping[str, Mapping[str, Any]]
                    ) -> Dict[str, Any]:
    import icml_exploratory_e21_e24 as e2124
    from scripts import a10_design as a10

    table10 = {**table, **{m: {"accuracy_real": v} for m, v in LARGE_CROP_ACCURACY.items()}}
    out: Dict[str, Any] = {}
    for t in TARGETS:
        for ds in ("basic_WC", "basic_EA"):
            values = {m: (photo[m][ds][0]["targets"][t]["residual_cea"] if m in photo and photo[m][ds][0]["defined"] else None)
                      for m in MODELS}
            entry: Dict[str, Any] = {}
            if sum(v is not None for v in values.values()) >= 6:
                entry["ten_models"] = e2124.accuracy_link(values, table10)
                entry["eight_a10_models"] = e2124.accuracy_link({m: values[m] for m in A10_MODELS}, table10)
                entry["without_molmo2"] = e2124.accuracy_link({m: v for m, v in values.items() if m != "molmo2"}, table10)
                names = sorted(m for m, v in values.items() if v is not None)
                x = np.array([table10[m]["accuracy_real"] for m in names], float)
                y = np.array([values[m] for m in names], float)
                z = np.array([photo[m][ds][0]["P_mean"][-1] for m in names], float)
                p = e2124.boot_stat(lambda i: e2124.partial_spearman(x[i], y[i], z[i]), len(names),
                                    a10.CROSS_MODEL["bootstrap_draws"], a10.SEED)
                entry["abstention_partialled"] = {"models": names, "rho": p.pop("value"), **p}
            out.setdefault(t, {})[ds] = entry
    return out


def avatar_estimates(an, d, targets: Mapping[str, Mapping[str, Any]], rng: np.random.Generator
                     ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]], List[Path]]:
    """The locked avatars (A4's cells, every A10 model): avatar_fits' stop check, then the twelve-family
    estimate against both targets with its draws (for the carrier intervals)."""
    import icml_exploratory_e21_e24 as e2124

    checked, inputs = avatar_fits(an, d)
    _an, _d, manifest, cells, _inputs = e2124.a4_cells()
    store = human_store()
    out: Dict[str, Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = {}
    for model in A10_MODELS:
        for ds in DATASETS:
            task = d.TASK_OF[ds]
            responses = an.stimulus_responses(cells[model], task)
            kept = [r for r in manifest if r["set"] == "main" and r["dataset"] == ds and r["stim_id"] in responses]
            ids, X, gender = an.design(kept)
            P = np.vstack([responses[s] for s in ids])
            lam = an.human_matrix(store, ds)[1]
            out.setdefault(model, {})[ds] = estimate_multi(P, X, gender, np.array(ids), lam,
                                                           {t: targets[ds][t] for t in TARGETS},
                                                           list(d.HUMAN_LABELS[task]), an, rng)
    return checked, out, inputs


def strip(block: Mapping[str, Mapping[str, Tuple[Dict[str, Any], Any]]]) -> Dict[str, Dict[str, Any]]:
    return {m: {ds: e for ds, (e, _b) in per.items()} for m, per in block.items()}


def run_analyse(output: Path = e25.SUMMARY) -> Dict[str, Any]:
    import icml_exploratory as ie
    import icml_exploratory_e21_e24 as e2124

    an, d = frozen()
    manifest = e25.read_manifest()
    avatar_manifest = e25.read_manifest(e25.MANIFEST_AVATAR)
    store = human_store()
    rng = np.random.default_rng(SEED)
    inputs: List[Path] = [e25.MANIFEST, e25.MANIFEST_B, e25.MANIFEST_AVATAR, SNOEK_ZIP,
                          ROOT / "research/reproduction/human_au_effects.json"]
    summary: Dict[str, Any] = {"what": "E25: Stage 3 on photographs edited by AU, twelve families", "exploratory": True,
                               "defined_in": e25.DECISION, "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
                               "families": list(e25.MF_FAMILIES), "targets": list(TARGETS)}
    detector = e25.OUT_DIR / "detector_rows.csv"
    summary["detector"] = detector_summary(detector, manifest) if detector.exists() else None
    if detector.exists():
        inputs.append(detector)

    # (h), (l): the two human targets and their anchors
    targets = human_targets(an, store, manifest)
    summary["human_targets"] = {ds: {"gap_to_locked": b["gap"], "n_subjects": b["n_subjects"],
                                     "locked_vs_matched_residual_cosine": residual12(b["locked"], b["matched"], an)}
                                for ds, b in targets.items()}
    summary["human_reference"] = {t: {task: residual12(targets[f"{task}_WC"][t], targets[f"{task}_EA"][t], an)
                                      for task in ("basic", "conversational")} for t in TARGETS}
    summary["human_reference_regions"] = {
        task: row_shares(targets[f"{task}_WC"]["locked"], targets[f"{task}_EA"]["locked"], list(d.HUMAN_LABELS[task]), an)
        for task in ("basic", "conversational")}
    anchor = anchors(targets, an)
    summary["anchors"] = {ds: {k: v for k, v in a.items()} for ds, a in anchor.items()}

    # the locked avatars
    avatar_checked, avatar, avatar_inputs = avatar_estimates(an, d, targets, rng)
    inputs += avatar_inputs
    a10_6 = json.loads((ROOT / "results/a10/summary/prototypes.json").read_text(encoding="utf-8"))["models"]

    # the photographs, the photograph additions and avatar-12
    photo: Dict[str, Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = {}
    avatar12: Dict[str, Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = {}
    read: Dict[str, Any] = {}
    read_avatar12: Dict[str, Any] = {}
    replicate: Dict[str, Any] = {}
    lopo: Dict[str, Any] = {}
    b_results: Dict[str, Any] = {}
    missing: Dict[str, List[str]] = {"photo": [], "b": [], "avatar": []}
    photo_protos = proto_rows(manifest, {"prototype": "prototype", "neutral": "neutral"}, lambda r: r["photo"])
    avatar_protos = proto_rows(avatar_manifest, {"prototype_avatar": "prototype", "neutral_avatar": "neutral"},
                               lambda r: f"{r['identity']}:{r['seed']}")
    for model in MODELS:
        rows, paths = e25_cells(model)
        if rows is None:
            missing["photo"].append(model)
            continue
        inputs += paths
        basic = an.stimulus_responses(rows, "basic")
        conv = an.stimulus_responses(rows, "conversational")
        read[model] = {"a10_6_rule": readability(basic, manifest), "neutral_relative": neutral_relative(basic, photo_protos, "identity")}
        for ds in DATASETS:
            task = d.TASK_OF[ds]
            responses = basic if task == "basic" else conv
            P, X, gender, groups = photo_dataset(responses, manifest, ds, an)
            lam = an.human_matrix(store, ds)[1]
            labels = list(d.HUMAN_LABELS[task])
            ts = {t: targets[ds][t] for t in TARGETS}
            photo.setdefault(model, {})[ds] = estimate_multi(P, X, gender, groups, lam, ts, labels, an, rng)
            kept = [r for r in manifest if r["set"] == "main" and r["dataset"] == ds]
            photos = np.array([r["photo"] for r in kept])
            full = photo[model][ds][0]
            lopo.setdefault(model, {})[ds] = {"by_photo": leave_one_photo_out(P, X, gender, groups, photos, lam, ts, labels, an, rng)}
            lopo[model][ds]["summary"] = lopo_summary(lopo[model][ds]["by_photo"], full)
        pairs = [(r, x) for r in manifest if r["set"] == "replicate"
                 for x in manifest if x["set"] == "main" and x["a4_stim_id"] == r["a4_stim_id"] and x["dataset"] == r["dataset"]]
        firsts = [basic[x["stim_id"]] for r, x in pairs if d.TASK_OF[r["dataset"]] == "basic"]
        seconds = [basic[r["stim_id"]] for r, x in pairs if d.TASK_OF[r["dataset"]] == "basic"]
        groups_rep = [r["photo"] for r, x in pairs if d.TASK_OF[r["dataset"]] == "basic"]
        if firsts:
            replicate[model] = an.replicate_check(np.vstack(firsts), np.vstack(seconds), groups_rep, rng)
        b_rows, b_paths = arm_cells(model, "b")
        if b_rows is None:
            missing["b"].append(model)
        else:
            inputs += b_paths
            b_results[model] = b_part(model, b_rows, manifest, rows, targets, store, an, d, rng)
    for model in MODELS:  # the eight A10 models (addition (j)) and the two larger ones (addition (r))
        a_rows, a_paths = arm_cells(model, "avatar")
        if a_rows is None:
            missing["avatar"].append(model)
            continue
        inputs += a_paths
        resp = an.stimulus_responses(a_rows, "basic")
        read_avatar12[model] = read_both(resp, avatar_protos)
        for ds in ("basic_WC", "basic_EA"):
            kept = [r for r in avatar_manifest if r["set"] == "main_avatar" and r["dataset"] == ds]
            ids, X, gender = an.design(kept)
            P = np.vstack([resp[s] for s in ids])
            lam = an.human_matrix(store, ds)[1]
            avatar12.setdefault(model, {})[ds] = estimate_multi(P, X, gender, np.array(ids), lam,
                                                                {t: targets[ds][t] for t in TARGETS},
                                                                list(d.HUMAN_LABELS["basic"]), an, rng)
    summary["missing_models"] = missing

    # readability (E25(a), with (k) and (j)'s within-model comparison)
    summary["readability"] = read
    summary["readability_avatar12"] = read_avatar12
    summary["reading_1"] = (reading_readability({m: v["a10_6_rule"] for m, v in read.items()},
                                                {m: a10_6[m] for m in A10_MODELS if m in a10_6}) if read else None)
    if read and read_avatar12:
        summary["reading_1"]["within_model_photo_minus_avatar12"] = {
            m: {"emotions_read": read[m]["a10_6_rule"]["emotions_read"] - read_avatar12[m]["a10_6_rule"]["emotions_read"],
                "neutral_relative_emotions_read": read[m]["neutral_relative"]["emotions_read"]
                - read_avatar12[m]["neutral_relative"]["emotions_read"]}
            for m in read_avatar12 if m in read}

    # E25(b) on both targets, with (i), (j), (l), (n)
    summary["photo"] = strip(photo)
    summary["avatar"] = {"checked_25_family_values": avatar_checked, "estimates": strip(avatar)}
    summary["avatar12"] = strip(avatar12)
    summary["percentiles"] = {"photo": percentiles(strip(photo), anchor), "avatar": percentiles(strip(avatar), anchor),
                              "avatar12": percentiles(strip(avatar12), anchor)}
    # Readings 2 and 3 stay defined on the eight A10 models; addition (r) reports them again with the larger models
    photo8 = {m: v for m, v in photo.items() if m in A10_MODELS}
    avatar12_8 = {m: v for m, v in avatar12.items() if m in A10_MODELS}
    summary["reading_2"] = {t: {"primary_photo_vs_avatar12": carrier_comparison(photo8, avatar12_8, t, ("basic_WC", "basic_EA")),
                                "avatar12_vs_locked_avatars": carrier_comparison(avatar12_8, avatar, t, ("basic_WC", "basic_EA")),
                                "photo_vs_locked_avatars": carrier_comparison(photo, avatar, t, DATASETS),
                                "photo_vs_avatar12_with_larger_models": carrier_comparison(photo, avatar12, t, ("basic_WC", "basic_EA"))}
                            for t in TARGETS}
    summary["reading_3"] = {t: {"photo_vs_locked_avatars": ranking(photo, avatar, t, ("basic_WC", "basic_EA")),
                                "photo_vs_avatar12": ranking(photo8, avatar12_8, t, ("basic_WC", "basic_EA")),
                                "photo_vs_avatar12_with_larger_models": ranking(photo, avatar12, t, ("basic_WC", "basic_EA"))}
                            for t in TARGETS}
    summary["reading_5"] = {t: reading_5(strip(photo), strip(avatar12), t) for t in TARGETS}
    summary["reading_4"] = {t: hard_rows_reading(views(strip(photo), t)) for t in TARGETS}
    summary["outcome_counts"] = {
        carrier: {t: {o: sum(1 for m in blk for ds in blk[m] if blk[m][ds]["targets"][t]["outcome"] == o)
                      for o in ("Aligned", "Not aligned", "Inconclusive", "undefined")} for t in TARGETS}
        for carrier, blk in (("photo", strip(photo)), ("avatar", strip(avatar)), ("avatar12", strip(avatar12)))}
    summary["leave_one_photo_out"] = lopo
    summary["replicate"] = replicate

    # (o) the edits measured independently
    blend = e25.OUT_DIR / "blendshape_rows.jsonl"
    if blend.exists():
        inputs.append(blend)
        transfer = transfer_matrix(blendshape_scores(blend), manifest)
        summary["transfer"] = transfer
        summary["leakage"] = leakage(photo, targets, np.array(transfer["T"]), an)
    identity_rows = e25.OUT_DIR / "identity_rows.csv"
    if identity_rows.exists():
        inputs.append(identity_rows)
        summary["identity_similarity"] = identity_summary(identity_rows, manifest)

    # E25(g), the classifier anchor
    classifier_path = e25.OUT_DIR / "classifier_rows.jsonl"
    if classifier_path.exists():
        inputs.append(classifier_path)
        summary["classifier"] = classifier_part(classifier_path, manifest, {ds: targets[ds]["locked"] for ds in DATASETS},
                                                store, an, d, rng)

    # (p) and (q)
    summary["photo_additions"] = b_results
    summary["accuracy_link"] = accuracy_link10(photo, e2124.cross_model_table())
    if RECOVERY_OUT.exists():
        inputs.append(RECOVERY_OUT)
        summary["recovery"] = {k: v for k, v in json.loads(RECOVERY_OUT.read_text(encoding="utf-8")).items() if k != "replicates"}
    summary["input_sha256"] = {ie.rel(p): ie.sha256(p) for p in sorted(set(inputs))}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    if sys.argv[1:] == ["recovery"]:
        run_recovery()
    else:
        run_analyse()
