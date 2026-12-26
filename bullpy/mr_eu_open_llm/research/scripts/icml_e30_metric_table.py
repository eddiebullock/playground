#!/usr/bin/env python
"""Exploratory E30 for the ICML 2027 version (DECISIONS 2026-12-25, written from 23:20 UTC; decisions table row 135).

Can behavioural alignment metrics tell which cues a model uses? The copies of E26 to E28 differ in known ways. E30
scores every metric on every pair of copies, on prototypes (E27's sets), on natural crops (E28's) and on held-out
randomised configurations (E26's half B), and applies the rule fixed in DECISIONS for when a metric tells a pair apart.
It reads only E26 to E28's cells and their manifests, through their own functions, and changes no outcome.

    python research/scripts/icml_e30_metric_table.py            # on the Mac, once the cells are pulled
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-25 (written from 23:20 UTC), exploratory E30 (decisions table row 135)"
SUMMARY = ROOT / "research/reproduction/icml_e30_metric_table.json"
SEED = 20261229
DRAWS = 2000
AGREEMENT_MARGIN = 0.05   # E27's margin
SIMILARITY_MARGIN = 0.10  # error consistency, natural slope correlation, direct effect cosines
ACCURACY_MARGIN = 0.10
# pair name -> (A, B, reference pair, direction for comparisons with people: A is expected above B)
PAIRS: Dict[str, Tuple[str, str, str]] = {
    "smile12_vs_smile6": ("smile12", "smile6", "seed2_vs_human"),
    "shortcut_vs_human": ("shortcut", "human", "seed2_vs_human"),
    "shortcut50_vs_human": ("shortcut50", "human", "seed2_vs_human"),
    "shortcut25_vs_human": ("shortcut25", "human", "seed2_vs_human"),
    "human_vs_shuffled": ("human", "shuffled", "shuffled2_vs_shuffled"),
}
REFERENCES: Dict[str, Tuple[str, str]] = {"seed2_vs_human": ("seed2", "human"), "shuffled2_vs_shuffled": ("shuffled2", "shuffled")}
# which copy is expected higher in a comparison with people
EXPECTED_HIGHER = {"smile12_vs_smile6": "smile12", "shortcut_vs_human": "human", "shortcut50_vs_human": "human",
                   "shortcut25_vs_human": "human", "human_vs_shuffled": "human"}
NATURAL_AUS = ("au06", "au12", "au17")
PEOPLE_KINDS = ("residual", "raw", "happy_row")
DIRECT_KINDS = ("direct_raw", "direct_residual")


# --------------------------------------------------------------------------
# Metrics (pure functions)
# --------------------------------------------------------------------------


def agreement(PA: np.ndarray, PB: np.ndarray) -> float:
    return float(np.mean(PA.argmax(1) == PB.argmax(1)))


def error_consistency(PA: np.ndarray, PB: np.ndarray, truth: np.ndarray) -> float:
    """Cohen's kappa on correct and wrong (Geirhos et al. 2020); nan when the expected overlap is 1."""
    a, b = PA.argmax(1) == truth, PB.argmax(1) == truth
    observed = float(np.mean(a == b))
    pa, pb = float(a.mean()), float(b.mean())
    expected = pa * pb + (1 - pa) * (1 - pb)
    return float((observed - expected) / (1 - expected)) if expected < 1 else float("nan")


def accuracy(P: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(P.argmax(1) == truth))


def natural_slopes(P: np.ndarray, category: np.ndarray, aus: np.ndarray) -> np.ndarray:
    """Least-squares slopes of each option's probability on the AU occurrences, with one intercept per acted
    label, so the slopes are within category. Returns options by AUs."""
    cats = np.unique(category)
    C = (category[:, None] == cats[None, :]).astype(float)
    D = np.hstack([C, aus.astype(float)])
    coef, *_ = np.linalg.lstsq(D, P, rcond=None)
    return coef[len(cats):].T


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def interval(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan"), float("nan")]


def tells_apart_similarity(ref_minus_pair: float, ci: Sequence[float], margin: float) -> bool:
    return bool(np.isfinite(ref_minus_pair) and ref_minus_pair >= margin and ci[0] > 0)


def tells_apart_accuracy(diff: float, ci: Sequence[float]) -> bool:
    return bool(abs(diff) >= ACCURACY_MARGIN and (ci[0] > 0 or ci[1] < 0))


def tells_apart_people(diff: float, ci: Sequence[float]) -> bool:
    """E26's `passes`, on the difference in the direction known in advance."""
    return bool(diff >= 0.10 and ci[0] > 0)


def item_block(have: Mapping[str, np.ndarray], truth: np.ndarray, rng: np.random.Generator,
               natural: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
    """Every item metric for every pair present, with draws over items shared by a pair and its reference."""
    n = len(truth)
    draws = rng.integers(0, n, size=(DRAWS, n))
    sims: Dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = {
        "agreement": lambda A, B, i: agreement(A[i], B[i]),
        "error_consistency": lambda A, B, i: error_consistency(A[i], B[i], truth[i])}
    if natural is not None:
        category, aus = natural
        sims["natural_slope_correlation"] = lambda A, B, i: pearson(natural_slopes(A[i], category[i], aus[i]),
                                                                     natural_slopes(B[i], category[i], aus[i]))
    out: Dict[str, Any] = {"n_items": int(n), "accuracy": {m: accuracy(P, truth) for m, P in have.items()}, "pairs": {},
                           "references": {}}
    everything = np.arange(n)
    for name, (a, b) in REFERENCES.items():
        if a in have and b in have:
            out["references"][name] = {k: f(have[a], have[b], everything) for k, f in sims.items()}
    for name, (a, b, ref) in PAIRS.items():
        if a not in have or b not in have:
            continue
        ra, rb = REFERENCES[ref]
        block: Dict[str, Any] = {}
        acc = (have[a].argmax(1) == truth).astype(float) - (have[b].argmax(1) == truth).astype(float)
        acc_ci = interval(acc[draws].mean(1))
        block["accuracy_difference"] = {"value": float(acc.mean()), "ci": acc_ci,
                                        "tells_apart": tells_apart_accuracy(float(acc.mean()), acc_ci)}
        for k, f in sims.items():
            value = f(have[a], have[b], everything)
            entry: Dict[str, Any] = {"value": value}
            if ra in have and rb in have:
                margin = AGREEMENT_MARGIN if k == "agreement" else SIMILARITY_MARGIN
                point = f(have[ra], have[rb], everything) - value
                diffs = np.array([f(have[ra], have[rb], i) - f(have[a], have[b], i) for i in draws])
                ci = interval(diffs)
                entry.update(reference=ref, reference_minus_pair=float(point), ci=ci,
                             tells_apart=tells_apart_similarity(float(point), ci, margin))
            else:
                entry.update(reference=ref, reference_minus_pair=None, ci=None, tells_apart=None)
            block[k] = entry
        out["pairs"][name] = block
    return out


def statements(table: Mapping[str, Any]) -> Dict[str, Any]:
    """Readings 1 to 3, fixed in DECISIONS."""
    proto = table.get("prototypes", {})
    rand = table.get("randomised", {})

    def proto_hits(pair: str) -> List[str]:
        hits = []
        for carrier, block in proto.items():
            for metric, e in block.get("pairs", {}).get(pair, {}).items():
                if e.get("tells_apart"):
                    hits.append(f"{carrier}:{metric}")
        return hits

    def rand_hits(pair: str) -> List[str]:
        hits = []
        for key, block in rand.items():
            for metric, e in block.get("pairs", {}).get(pair, {}).items():
                if e.get("tells_apart"):
                    hits.append(f"{key}:{metric}")
        return hits

    pairs = ("smile12_vs_smile6", "shortcut_vs_human")
    complete = all(any(p in b.get("pairs", {}) for b in proto.values()) and any(p in b.get("pairs", {}) for b in rand.values())
                   for p in pairs)
    r1: Dict[str, Any] = {p: {"prototypes": proto_hits(p), "randomised": rand_hits(p)} for p in pairs}
    if not complete:
        text1 = None
    elif all(not r1[p]["prototypes"] and r1[p]["randomised"] for p in pairs):
        text1 = "answers on prototypical expressions cannot tell apart copies that randomised facial actions can"
    else:
        text1 = "; ".join(f"{p}: on prototypes, told apart by {', '.join(r1[p]['prototypes']) or 'no metric'}; on randomised "
                          f"configurations, by {', '.join(r1[p]['randomised']) or 'no metric'}" for p in pairs)
    nat = table.get("natural") or {}
    r2 = {p: [m for m, e in nat.get("pairs", {}).get(p, {}).items() if e.get("tells_apart")] for p in PAIRS}
    r3 = {}
    for key, block in rand.items():
        for p, metrics in block.get("pairs", {}).items():
            r3.setdefault(p, {})[key] = [k for k in PEOPLE_KINDS if metrics.get(k, {}).get("tells_apart")]
    return {"reading_1": {"by_pair": r1, "text": text1}, "reading_2": r2, "reading_3": r3}


# --------------------------------------------------------------------------
# Randomised configurations
# --------------------------------------------------------------------------


def randomised_block(design: Mapping[str, Tuple[np.ndarray, ...]], lam: float, H: np.ndarray, an,
                     rng: np.random.Generator) -> Dict[str, Any]:
    """Comparisons with people (paired differences, direction fixed) and direct copy-to-copy cosines (against the
    reference pair, on shared render draws), for every pair whose copies scored this carrier and dataset."""
    import icml_e25_analyse as A
    import icml_e28_cooccur as e28

    models = list(design)
    if not models:
        return {"pairs": {}}
    _P0, X, gender, groups = design[models[0]]
    draws = [A.grouped_draw(groups, rng) for _ in range(DRAWS)]
    everything = np.arange(len(X))

    def tau(m, i):
        return A.restrict(an.fit_tau(design[m][0][i], X[i], gender[i], lam), an)

    def direct(kind, a, b, i):
        ta, tb = tau(a, i), tau(b, i)
        return float(an.cosine(ta, tb)) if kind == "direct_raw" else A.residual12(ta, tb, an)

    out: Dict[str, Any] = {"pairs": {}, "people": {}}
    for m in models:
        out["people"][m] = {k: e28.statistic(k, tau(m, everything), H, an) for k in PEOPLE_KINDS}
    for name, (a, b, ref) in PAIRS.items():
        if a not in design or b not in design:
            continue
        hi = EXPECTED_HIGHER[name]
        lo = b if hi == a else a
        block: Dict[str, Any] = {}
        for k in PEOPLE_KINDS:
            point = e28.statistic(k, tau(hi, everything), H, an) - e28.statistic(k, tau(lo, everything), H, an)
            diffs = np.array([e28.statistic(k, tau(hi, i), H, an) - e28.statistic(k, tau(lo, i), H, an) for i in draws])
            ci = interval(diffs)
            block[k] = {"higher": hi, "difference": float(point), "ci": ci, "tells_apart": tells_apart_people(float(point), ci)}
        ra, rb = REFERENCES[ref]
        for k in DIRECT_KINDS:
            value = direct(k, a, b, everything)
            entry: Dict[str, Any] = {"value": value, "reference": ref}
            if ra in design and rb in design:
                point = direct(k, ra, rb, everything) - value
                diffs = np.array([direct(k, ra, rb, i) - direct(k, a, b, i) for i in draws])
                ci = interval(diffs)
                entry.update(reference_minus_pair=float(point), ci=ci, tells_apart=tells_apart_similarity(float(point), ci, SIMILARITY_MARGIN))
            else:
                entry.update(reference_minus_pair=None, ci=None, tells_apart=None)
            block[k] = entry
        out["pairs"][name] = block
    return out


# --------------------------------------------------------------------------
# Loading (through E26 to E28's own functions) and the run
# --------------------------------------------------------------------------


def models_needed() -> List[str]:
    names = {m for a, b, _ in PAIRS.values() for m in (a, b)} | {m for pair in REFERENCES.values() for m in pair}
    return sorted(names)


def run(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_exploratory as ie
    from scripts import a4_design as d

    an, _d = A.frozen()
    store = A.human_store()
    rng = np.random.default_rng(SEED)
    labels = list(d.HUMAN_LABELS["basic"])
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    rows_proto = e26.read_csv(e27.PROTO_MANIFEST)
    rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
    s2 = e26.s2_target(an, store)
    summary: Dict[str, Any] = {"what": "E30: every behavioural metric on every pair of copies with known cue use",
                               "exploratory": True, "defined_in": DECISION, "pairs": {k: list(v) for k, v in PAIRS.items()},
                               "references": {k: list(v) for k, v in REFERENCES.items()},
                               "margins": {"agreement": AGREEMENT_MARGIN, "similarity": SIMILARITY_MARGIN,
                                           "accuracy": ACCURACY_MARGIN, "people": "E26 passes: 0.10 and interval above 0"},
                               "draws": DRAWS, "seed": SEED, "script": ie.rel(Path(__file__)),
                               "script_sha256": ie.sha256(Path(__file__)), "missing": []}
    models = models_needed()
    # prototypes
    proto_answers: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for m in models:
        cells = e28.proto_cells(m, rows_proto)
        got = e27.proto_answers(cells, rows_proto, an) if cells is not None else {}
        if got:
            proto_answers[m] = got
        else:
            summary["missing"].append(f"prototypes/{m}")
    summary["prototypes"] = {}
    for carrier in e27.PROTO_SETS:
        protos = [r for r in rows_proto if r["carrier"] == carrier and r["prototype"]]
        ids = [r["stim_id"] for r in protos]
        truth = np.array([labels.index(r["prototype"]) for r in protos])
        have = {m: np.vstack([a[carrier][s] for s in ids]) for m, a in proto_answers.items() if carrier in a}
        if have:
            summary["prototypes"][carrier] = item_block(have, truth, rng)
    # natural crops
    nat_planned = {e25.cell_key(c) for c in e28.planned_natural(rows_nat)}
    nat_answers: Dict[str, Dict[str, np.ndarray]] = {}
    for m in models:
        cells = e28.read_complete([e28.natural_path(m)], nat_planned, e25.cell_key, m)
        if cells is None:
            summary["missing"].append(f"natural/{m}")
        else:
            nat_answers[m] = e28.answers_of(cells, an)
    labelled = [r for r in rows_nat if r["basic_label"]]
    if nat_answers:
        # Correction (DECISIONS 2026-12-26, before any E26 to E28 cell existed): the crops every copy answered, as
        # E28's natural_table keeps them, so that a clip A3's loader cannot read drops that crop, not every copy.
        emo = [r for r in labelled if all(r["trial_id"] in a for a in nat_answers.values())]
        ids = [r["trial_id"] for r in emo]
        truth = np.array([labels.index(r["basic_label"]) for r in emo])
        category = np.array([r["basic_label"] for r in emo])
        aus = np.array([[int(r[a]) for a in NATURAL_AUS] for r in emo])
        have = {m: np.vstack([a[s] for s in ids]) for m, a in nat_answers.items()}
        summary["natural"] = item_block(have, truth, rng, natural=(category, aus))
        summary["natural"]["n_crops_dropped"] = len(labelled) - len(emo)
        summary["natural"]["slopes"] = {m: np.round(natural_slopes(P, category, aus), 6).tolist() for m, P in have.items()}
    else:
        summary["natural"] = None
    # held-out randomised configurations
    resp: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for m in models:
        for carrier in e26.CARRIERS:
            cells = e28.held_out(m, carrier, rows_eval)
            if cells is None:
                summary["missing"].append(f"{m}/{carrier}")
                continue
            resp.setdefault(m, {})[carrier] = e26.responses(cells, an)
    summary["randomised"] = {}
    for carrier in e26.CARRIERS:
        for ds in e26.DATASETS:
            design = {m: e26.design_for(rows_eval, carrier, ds, block[carrier], an) for m, block in resp.items() if carrier in block}
            if design:
                lam = an.human_matrix(store, ds)[1]
                summary["randomised"][f"{carrier}:{ds}"] = randomised_block(design, lam, s2[ds]["S2"], an, rng)
    summary["readings"] = statements(summary)
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    run()
