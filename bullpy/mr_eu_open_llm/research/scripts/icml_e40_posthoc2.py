#!/usr/bin/env python
"""Second E40 post hoc set for the ICML 2027 version (DECISIONS 2026-12-26, written from 05:51 UTC, after E40's output,
its first post hoc output and the 05:35 independent review were read; decisions table row 150). Post hoc wherever
reported; none is a test of a prediction.

1. Coupling: across runs, rho between accuracy against gold and each agreement metric, on the co-occurring items.
2. Strict co-occurring set: items with overlap >= 0.8 and a gold label other than entailment removed; Reading 1 and the
   partial correlations given accuracy on what remains.
3. By overlap bin: overlap quintile by gold entailed or not; rho of h with answer agreement and with accuracy.
4. Equivalence at |rho| < 0.3: 90% bootstrap intervals of the partials and of error consistency.
5. Split-half reliability (Spearman-Brown) of each run's mean answer agreement on the 27 and on the 322 items.

    python research/scripts/icml_e40_posthoc2.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

import icml_e40_nli_seeds as e40
import icml_e40_posthoc as ph1

ROOT = e40.ROOT
OUT = ROOT / "research/reproduction/icml_e40_posthoc2.json"
DECISION = ("DECISIONS 2026-12-26 (written from 05:51 UTC, after E40's output and its first post hoc output were "
            "read), second E40 post hoc set (decisions table row 150)")
SEED = 20261253
DRAWS = e40.DRAWS
SESOI = 0.3
STRICT_THRESHOLD = 0.8
SPLITS = 200
COUPLED = ("answer_agreement", "observed_consistency", "error_consistency")


def equivalence(draws: np.ndarray, bound: float = SESOI) -> Dict[str, Any]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    lo, hi = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    return {"ci90": [lo, hi], "bound": bound, "equivalent_to_zero": bool(lo > -bound and hi < bound)}


def channel(arr: Mapping[str, np.ndarray], h: np.ndarray, idx: np.ndarray, rng: np.random.Generator) -> Dict[str, Any]:
    """Coupling of accuracy with each metric, rho(h, metric), rho(h, accuracy) and partials, with equivalence."""
    sub = {k: v[idx] for k, v in arr.items()}
    point = e40.run_metrics(sub)
    n_items, n_runs = len(idx), len(h)
    counts = rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=DRAWS).astype(float)
    runs = rng.integers(0, n_runs, size=(DRAWS, n_runs))
    drawn = e40.run_metrics(sub, counts)
    acc_p = sub["m_ok"].mean(axis=0)
    acc_d = np.take_along_axis((counts @ sub["m_ok"]) / counts.sum(axis=1, keepdims=True), runs, axis=1)
    take = lambda a: np.take_along_axis(a, runs, axis=1)
    out: Dict[str, Any] = {"n_items": int(n_items), "coupling_with_accuracy": {}, "rho_with_h": {}, "partial_given_accuracy": {},
                           "equivalence": {}}
    d = e40.spearman_rows(h[runs], acc_d)
    out["rho_with_h"]["accuracy"] = ph1.summarise(e40.spearman_rows(h[None, :], acc_p[None, :])[0], d)
    for m in COUPLED:
        mp, md = e40.closer(m, point[m]), take(e40.closer(m, drawn[m]))
        out["coupling_with_accuracy"][m] = ph1.summarise(e40.spearman_rows(acc_p[None, :], mp[None, :])[0],
                                                         e40.spearman_rows(acc_d, md))
        rd = e40.spearman_rows(h[runs], md)
        out["rho_with_h"][m] = ph1.summarise(e40.spearman_rows(h[None, :], mp[None, :])[0], rd)
        pd = ph1.partial_spearman_rows(h[runs], md, acc_d)
        out["partial_given_accuracy"][m] = ph1.summarise(
            ph1.partial_spearman_rows(h[None, :], mp[None, :], acc_p[None, :])[0], pd)
        out["equivalence"][f"partial_{m}"] = equivalence(pd)
        if m == "error_consistency":
            out["equivalence"]["error_consistency"] = equivalence(rd)
    return out


def by_bin(arr: Mapping[str, np.ndarray], h: np.ndarray, overlap: np.ndarray, entail: np.ndarray,
           rng: np.random.Generator) -> Dict[str, Any]:
    edges = np.quantile(overlap, [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(edges, overlap, side="right")            # 0..4
    out: Dict[str, Any] = {"quintile_edges": [float(e) for e in edges], "bins": {}}
    for b in range(5):
        for ent, lab in ((True, "entailed"), (False, "not_entailed")):
            idx = np.flatnonzero((q == b) & (entail == ent))
            key = f"q{b + 1}_{lab}"
            if len(idx) < 10:
                out["bins"][key] = {"n_items": int(len(idx))}
                continue
            sub = {k: v[idx] for k, v in arr.items()}
            point = e40.run_metrics(sub)
            counts = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=DRAWS).astype(float)
            runs = rng.integers(0, len(h), size=(DRAWS, len(h)))
            drawn = e40.run_metrics(sub, counts)
            acc_p = sub["m_ok"].mean(axis=0)
            acc_d = np.take_along_axis((counts @ sub["m_ok"]) / len(idx), runs, axis=1)
            out["bins"][key] = {
                "n_items": int(len(idx)), "overlap_range": [float(overlap[idx].min()), float(overlap[idx].max())],
                "answer_agreement": ph1.summarise(e40.spearman_rows(h[None, :], point["answer_agreement"][None, :])[0],
                                                  e40.spearman_rows(h[runs], np.take_along_axis(drawn["answer_agreement"], runs, axis=1))),
                "accuracy": ph1.summarise(e40.spearman_rows(h[None, :], acc_p[None, :])[0], e40.spearman_rows(h[runs], acc_d))}
    return out


def split_half(agree: np.ndarray, rng: np.random.Generator, splits: int = SPLITS) -> Dict[str, Any]:
    """agree: (items, runs). Median Spearman-Brown split-half reliability of the runs' mean over items."""
    n = agree.shape[0]
    vals = []
    for _ in range(splits):
        perm = rng.permutation(n)
        a, b = agree[perm[: n // 2]].mean(axis=0), agree[perm[n // 2:]].mean(axis=0)
        r = float(np.corrcoef(a, b)[0, 1])
        vals.append(2 * r / (1 + r) if r > -1 else float("nan"))
    med = float(np.nanmedian(vals))
    return {"n_items": int(n), "median_spearman_brown": med, "range": [float(np.nanmin(vals)), float(np.nanmax(vals))],
            "max_correlation_with_h": float(np.sqrt(med)) if med > 0 else 0.0}


def run() -> Dict[str, Any]:
    x = e40.load_inputs()
    dev = x["dev"]
    h = e40.hans_accuracy(x["hans"], x["hans_preds"])["non_entailed"]
    five = [{"premise": d["premise"], "hypothesis": d["hypothesis"], "gold": d["gold"],
             "shares": [sum(e40.SHORT.get(a, a) == lab for a in d["annotators"]) / len(d["annotators"]) for lab in e40.LABELS]}
            for d in dev]
    s = e40.item_set(five, x["preds"])
    rng = np.random.default_rng(SEED)
    out: Dict[str, Any] = {"what": "Second E40 post hoc set (labelled post hoc wherever reported)", "post_hoc": True,
                           "defined_in": DECISION, "script": e40.rel(Path(__file__)), "script_sha256": e40.sha256(Path(__file__)),
                           "e40_summary_sha256": e40.sha256(e40.SUMMARY), "inputs_sha256": e40.sha256(e40.INPUTS),
                           "draws": DRAWS, "seed": SEED, "sesoi": SESOI}
    n_labels = sum(len(d["annotators"]) for d in dev)
    out["annotators_agree_with_gold"] = {"labels": int(n_labels), "share": float(
        sum(e40.SHORT.get(a, a) == d["gold"] for d in dev for a in d["annotators"]) / n_labels)}
    out["mnli_accuracy_range"] = [float(s["arr"]["m_ok"].mean(axis=0).min()), float(s["arr"]["m_ok"].mean(axis=0).max())]
    co = np.flatnonzero(~s["dissociating"])
    high = (s["overlap"] >= STRICT_THRESHOLD) & ~s["entailment"]
    strict = np.flatnonzero(~high)
    out["1_co_occurring"] = channel(s["arr"], h, co, rng)
    out["2_strict_co_occurring"] = {"removed": int(high.sum()), **channel(s["arr"], h, strict, rng),
                                    "reading_1": e40.correlations(s["arr"], h, strict, rng, DRAWS)}
    out["3_by_overlap_bin"] = by_bin(s["arr"], h, s["overlap"], s["entailment"], rng)
    out["5_split_half"] = {"dissociating_27": split_half(s["arr"]["agree"][np.flatnonzero(s["dissociating"])], rng),
                           "threshold_0.8_322": split_half(s["arr"]["agree"][np.flatnonzero(high)], rng)}
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT, e40.sha256(OUT))
    return out


if __name__ == "__main__":
    run()
