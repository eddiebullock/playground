#!/usr/bin/env python
"""Exploratory E37 for the ICML 2027 version (DECISIONS 2026-12-26, written from 02:30 UTC; decisions table row 141).

How does detection on natural crops depend on how many crops pull AU06 and AU12 apart? E30's natural item block (its
`item_block`, rule and margins) runs on subsets of the 93 basic-labelled crops that keep the 76 crops on which the two
actions agree and add k of the 17 on which they come apart, against each subset's smallest eigenvalue of the AU06,
AU12 and AU17 correlation matrix (Proposition 2's diagnostic).

    python research/scripts/icml_e37_dissociation_sweep.py --copies ideal     # E34's ideal observers (Reading 1)
    python research/scripts/icml_e37_dissociation_sweep.py --copies qwen      # E28's VLM copies (Reading 2)
    python research/scripts/icml_e37_dissociation_sweep.py --copies gemma     # E35's copies on Gemma 4 E2B (Reading 2)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-26 (written from 02:30 UTC), exploratory E37 (decisions table row 141)"
OUT = {"ideal": ROOT / "research/reproduction/icml_e37_dissociation_sweep.json",
       "qwen": ROOT / "research/reproduction/icml_e37_dissociation_sweep_copies.json",
       "gemma": ROOT / "research/reproduction/icml_e37_dissociation_sweep_gemma.json"}
KS = (0, 2, 5, 10, 17)
SUBSETS = 200
SUBSET_DRAWS = 500
SEED = 20261238
PAIRS = ("smile12_vs_smile6", "shortcut_vs_human")
METRICS = ("accuracy_difference", "agreement", "error_consistency", "natural_slope_correlation")


def source(copies: str):
    if copies == "ideal":
        import icml_e34_ideal_observers as e34
        return e34.pointed_at_ideal_observers()
    if copies == "gemma":
        import icml_e35_second_base as e35
        return e35.pointed()
    if copies == "qwen":
        return contextlib.nullcontext()
    raise SystemExit(f"no copies {copies!r}")


def lambda_min(aus: np.ndarray) -> float:
    """Smallest eigenvalue of the presence codes' correlation matrix; 0 when a code does not vary (its correlation
    with the others is then undefined and the design cannot separate it)."""
    X = np.asarray(aus, float)
    if np.any(X.std(axis=0) == 0):
        return 0.0
    return float(max(np.linalg.eigvalsh(np.corrcoef(X.T)).min(), 0.0))


def subsets(dissociating: np.ndarray, others: np.ndarray, rng: np.random.Generator) -> Iterator[Tuple[int, int, np.ndarray]]:
    """(k, index, crops) for each k: all non-dissociating crops plus k dissociating ones without replacement; one
    subset when k is every dissociating crop (the single full set). At k = 0 the subsets are the same crops and
    differ only in their draws."""
    for k in KS:
        n = 1 if k == len(dissociating) else SUBSETS
        for j in range(n):
            extra = rng.choice(dissociating, size=k, replace=False) if k else np.array([], int)
            yield k, j, np.sort(np.concatenate([others, extra]).astype(int))


@contextlib.contextmanager
def e30_for_sweep() -> Iterator[Any]:
    """E30's item block with only the two pairs and SUBSET_DRAWS draws; restored afterwards."""
    import icml_e30_metric_table as e30

    saved = (e30.PAIRS, e30.DRAWS)
    e30.PAIRS = {k: v for k, v in saved[0].items() if k in PAIRS}
    e30.DRAWS = SUBSET_DRAWS
    try:
        yield e30
    finally:
        e30.PAIRS, e30.DRAWS = saved


def natural_inputs(copies: str) -> Tuple[List[Mapping[str, Any]], np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """E30's natural-block inputs: the basic-labelled crops every copy answered, their truth, category and AU codes,
    and each needed copy's answers."""
    import icml_e25_analyse as A
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28
    import icml_e30_metric_table as e30
    from scripts import a4_design as d

    an, _d = A.frozen()
    labels = list(d.HUMAN_LABELS["basic"])
    with source(copies):
        rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
        planned = {e25.cell_key(c) for c in e28.planned_natural(rows_nat)}
        needed = sorted({m for p in PAIRS for m in e30.PAIRS[p][:2]} | {m for p in PAIRS for m in e30.REFERENCES[e30.PAIRS[p][2]]})
        answers: Dict[str, Dict[str, np.ndarray]] = {}
        for m in needed:
            cells = e28.read_complete([e28.natural_path(m)], planned, e25.cell_key, m)
            if cells is None:
                raise SystemExit(f"natural cells of {m} are missing for --copies {copies}")
            answers[m] = e28.answers_of(cells, an)
    emo = [r for r in rows_nat if r["basic_label"] and all(r["trial_id"] in a for a in answers.values())]
    ids = [r["trial_id"] for r in emo]
    truth = np.array([labels.index(r["basic_label"]) for r in emo])
    category = np.array([r["basic_label"] for r in emo])
    aus = np.array([[int(r[a]) for a in e30.NATURAL_AUS] for r in emo])
    have = {m: np.vstack([a[s] for s in ids]) for m, a in answers.items()}
    return emo, truth, category, aus, have


def sweep(truth: np.ndarray, category: np.ndarray, aus: np.ndarray, have: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    dissociating = np.flatnonzero(aus[:, 0] != aus[:, 1])
    others = np.flatnonzero(aus[:, 0] == aus[:, 1])
    rng = np.random.default_rng(SEED)
    per_k: Dict[int, Dict[str, Any]] = {}
    with e30_for_sweep() as e30:
        for k, j, idx in subsets(dissociating, others, rng):
            block = e30.item_block({m: P[idx] for m, P in have.items()}, truth[idx], np.random.default_rng([SEED, k, j]),
                                   natural=(category[idx], aus[idx]))
            entry = per_k.setdefault(k, {"lambda_min": [], "flags": {p: {m: [] for m in METRICS} for p in PAIRS},
                                         "values": {p: {m: [] for m in METRICS} for p in PAIRS}})
            entry["lambda_min"].append(lambda_min(aus[idx]))
            for p in PAIRS:
                for m in METRICS:
                    cell = block["pairs"][p][m]
                    entry["flags"][p][m].append(bool(cell["tells_apart"]))
                    entry["values"][p][m].append(cell["value"] if m == "accuracy_difference" else cell["reference_minus_pair"])
    out: Dict[str, Any] = {"n_crops": int(len(truth)), "n_dissociating": int(len(dissociating)), "n_others": int(len(others)),
                           "by_k": {}}
    for k, e in sorted(per_k.items()):
        lam = np.array(e["lambda_min"])
        out["by_k"][str(k)] = {
            "n_subsets": int(len(lam)), "lambda_min_mean": float(lam.mean()), "lambda_min_range": [float(lam.min()), float(lam.max())],
            "share_told_apart": {p: {m: float(np.mean(e["flags"][p][m])) for m in METRICS} for p in PAIRS},
            "mean_value": {p: {m: float(np.nanmean(np.array(e["values"][p][m], float))) for m in METRICS} for p in PAIRS}}
    out["smallest_k_half"] = {p: {m: next((k for k in KS if out["by_k"][str(k)]["share_told_apart"][p][m] >= 0.5), None)
                                  for m in METRICS} for p in PAIRS}
    return out


def run(copies: str) -> Dict[str, Any]:
    import icml_e30_metric_table as e30
    import icml_exploratory as ie

    _emo, truth, category, aus, have = natural_inputs(copies)
    summary = {"what": "E37: E30's natural block on subsets with k crops where AU06 and AU12 come apart",
               "exploratory": True, "defined_in": DECISION, "copies": copies, "ks": list(KS), "subsets": SUBSETS,
               "draws_per_subset": SUBSET_DRAWS, "seed": SEED, "pairs": list(PAIRS),
               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
               "e30_script_sha256": ie.sha256(Path(e30.__file__)), "sweep": sweep(truth, category, aus, have)}
    OUT[copies].write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT[copies], ie.sha256(OUT[copies]))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--copies", choices=tuple(OUT), default="ideal")
    run(p.parse_args(argv).copies)


if __name__ == "__main__":
    main()
