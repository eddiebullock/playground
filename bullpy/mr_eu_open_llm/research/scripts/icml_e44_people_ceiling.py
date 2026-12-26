#!/usr/bin/env python
"""Exploratory: people against each other on E44's image sets (DECISIONS 2026-12-26, written from 11:25 UTC before any
E44 metric existed; decisions table row 170). Model-vs-human's trials only; no model output.

  1. each observer against the others: the observer's answers in place of a system, the remaining observers as people,
     E38's metrics with 95% intervals resampling images; median and range over observers;
  2. each pair of observers: error consistency, one as the system and the other as the only person;
  3. split-half reliability of each image's human error rate: all 2-versus-2 splits on the colour images (4 observers),
     otherwise 100 random even splits; Pearson's correlation of the halves and its Spearman-Brown value.

    python research/scripts/icml_e44_people_ceiling.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_e38_shape_texture as e38  # noqa: E402
import icml_e44_restricted_input as e44  # noqa: E402

DECISION = "DECISIONS 2026-12-26 (written from 11:25 UTC), people against each other (decisions table row 170)"
ROOT = e38.ROOT
OUT = ROOT / "research/reproduction/icml_e44_people_ceiling.json"
SEED = 20261265
DRAWS = 2000
RANDOM_SPLITS = 100
METRICS = ("answer_agreement", "observed_consistency", "error_consistency")


def by_observer(trials: Sequence[Mapping[str, str]]):
    """answers[subject][image] and truth[image]."""
    answers: Dict[str, Dict[str, str]] = {}
    truth: Dict[str, str] = {}
    for t in trials:
        answers.setdefault(t["subj"], {})[t["key"]] = t["response"]
        truth[t["key"]] = t["category"]
    return answers, truth


def against_rest(answers: Mapping[str, Mapping[str, str]], truth: Mapping[str, str], keys: Sequence[str],
                 rng: np.random.Generator) -> Dict[str, Any]:
    per: Dict[str, Any] = {}
    for o in sorted(answers):
        rest = {k: [answers[s][k] for s in sorted(answers) if s != o and k in answers[s]] for k in keys}
        ks = [k for k in keys if k in answers[o] and rest[k]]
        table = e38.item_table(answers[o], {k: rest[k] for k in ks}, truth, ks)
        point = e38.metrics(table)
        boot = e38.metrics(table, rng.integers(0, len(ks), size=(DRAWS, len(ks))))
        per[o] = {"n_images": len(ks), "accuracy": float(table["model_correct"].mean()),
                  **{m: {"value": float(point[m]), "ci": e38.interval(boot[m])} for m in METRICS}}
    summary = {m: {"median": float(np.median([v[m]["value"] for v in per.values()])),
                   "range": [float(min(v[m]["value"] for v in per.values())),
                             float(max(v[m]["value"] for v in per.values()))]} for m in METRICS}
    return {"by_observer": per, "summary": summary}


def pairwise(answers: Mapping[str, Mapping[str, str]], truth: Mapping[str, str], keys: Sequence[str]) -> Dict[str, Any]:
    vals: List[float] = []
    for a, b in itertools.combinations(sorted(answers), 2):
        ks = [k for k in keys if k in answers[a] and k in answers[b]]
        table = e38.item_table(answers[a], {k: [answers[b][k]] for k in ks}, truth, ks)
        vals.append(float(e38.metrics(table)["error_consistency"]))
    v = np.asarray(vals, float)
    fin = v[np.isfinite(v)]
    return {"n_pairs": int(len(v)), "median": float(np.median(fin)) if len(fin) else None,
            "range": [float(fin.min()), float(fin.max())] if len(fin) else None, "values": vals}


def split_half(answers: Mapping[str, Mapping[str, str]], truth: Mapping[str, str], keys: Sequence[str],
               rng: np.random.Generator) -> Dict[str, Any]:
    subjects = sorted(answers)
    n = len(subjects)
    if n == 4:
        splits = [(list(c), [s for s in subjects if s not in c]) for c in itertools.combinations(subjects, 2)
                  if subjects[0] in c]
    else:
        splits = []
        for _ in range(RANDOM_SPLITS):
            p = list(rng.permutation(subjects))
            splits.append((p[: n // 2], p[n // 2:]))

    def err(group: Sequence[str]) -> np.ndarray:
        return np.array([np.mean([answers[s][k] != truth[k] for s in group if k in answers[s]]) for k in keys])

    rs = []
    for a, b in splits:
        ea, eb = err(a), err(b)
        rs.append(float(np.corrcoef(ea, eb)[0, 1]) if np.std(ea) > 0 and np.std(eb) > 0 else float("nan"))
    r = float(np.nanmean(rs))
    return {"n_splits": len(splits), "pearson_mean": r, "spearman_brown": float(2 * r / (1 + r)) if r > -1 else None,
            "pearson_range": [float(np.nanmin(rs)), float(np.nanmax(rs))]}


def image_sets() -> Dict[str, List[str]]:
    trials = {s: e38.human_trials(s) for s in e38.SETS}
    colour = sorted({t["key"] for t in trials["colour"]})
    _, held = e44.pilot_split(colour)
    conflict = sorted(k for k in {t["key"] for t in trials["cue-conflict"]} if e38.cues_of(k)[0] != e38.cues_of(k)[1])
    texture_free = sorted({t["key"] for s in ("edge", "silhouette") for t in trials[s]})
    return {"colour_heldout": held, "cue-conflict": conflict, "edge_silhouette": texture_free}


def run(output: Path = OUT) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    sets = image_sets()
    source = {"colour_heldout": ("colour",), "cue-conflict": ("cue-conflict",), "edge_silhouette": ("edge", "silhouette")}
    out: Dict[str, Any] = {
        "what": "People against each other on E44's image sets: each observer against the rest, pairs of observers, "
                "split-half reliability of per-image error rates (the ceiling for metrics against people)",
        "exploratory": True, "defined_in": DECISION, "script": e38.rel(Path(__file__)),
        "script_sha256": e38.sha256(Path(__file__)), "seed": SEED, "draws": DRAWS, "sets": {}}
    for name, keys in sets.items():
        trials = [t for s in source[name] for t in e38.human_trials(s)]
        answers, truth = by_observer(trials)
        if name == "edge_silhouette":         # different observers per subset: pool by subject within each subset
            blocks = {}
            for s in source[name]:
                a, t = by_observer(e38.human_trials(s))
                blocks[s] = (a, t, [k for k in keys if k.startswith(s + "/")])
            out["sets"][name] = {s: {"n_observers": len(a), "n_images": len(ks),
                                     "people_error_rate": float(np.mean([np.mean([a[o][k] != t[k] for o in a if k in a[o]])
                                                                         for k in ks])),
                                     "against_rest": against_rest(a, t, ks, rng), "pairwise": pairwise(a, t, ks),
                                     "split_half": split_half(a, t, ks, rng)} for s, (a, t, ks) in blocks.items()}
            continue
        out["sets"][name] = {"n_observers": len(answers), "n_images": len(keys),
                             "people_error_rate": float(np.mean([np.mean([answers[o][k] != truth[k] for o in answers
                                                                          if k in answers[o]]) for k in keys])),
                             "against_rest": against_rest(answers, truth, keys, rng),
                             "pairwise": pairwise(answers, truth, keys),
                             "split_half": split_half(answers, truth, keys, rng)}
    output.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, e38.sha256(output))
    return out


if __name__ == "__main__":
    run()
