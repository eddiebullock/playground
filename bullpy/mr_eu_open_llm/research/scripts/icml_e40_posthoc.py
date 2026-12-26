#!/usr/bin/env python
"""E40 post hoc follow-ups for the ICML 2027 version (DECISIONS 2026-12-26, written from 04:59 UTC after E40's output
was read; decisions table row 145). Labelled post hoc wherever reported; none is a test of a prediction.

1. The accuracy channel: rho(h, accuracy against gold) on the co-occurring items, and the partial Spearman of h with
   answer agreement, observed consistency and error consistency controlling for that accuracy.
2. The threshold: Reading 2 with the dissociating definition relaxed to overlap >= 0.9 and >= 0.8.
3. Whether natural items carry the signal: each run's entailment rate on gold-non-entailed items with overlap >= 0.8,
   against h.
4. The detection formula of the 04:56 UTC entry: s_co, s_dis, c, predicted rho(k) and k*.

    python research/scripts/icml_e40_posthoc.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

import icml_e40_nli_seeds as e40

ROOT = e40.ROOT
OUT = ROOT / "research/reproduction/icml_e40_posthoc.json"
DECISION = "DECISIONS 2026-12-26 (written from 04:59 UTC, after E40's output was read), E40 post hoc (decisions table row 145)"
SEED = 20261246
DRAWS = e40.DRAWS
THRESHOLDS = (0.9, 0.8)
KS = (5, 10, 20, 27)
PARTIAL = ("answer_agreement", "observed_consistency", "error_consistency")


def ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    r = rankdata(x, axis=-1)
    return r - r.mean(axis=-1, keepdims=True)


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))


def partial_spearman_rows(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Rank-based partial correlation of x and y given z, row by row."""
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    rxy, rxz, ryz = corr_rows(rx, ry), corr_rows(rx, rz), corr_rows(ry, rz)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def summarise(point: float, draws: np.ndarray) -> Dict[str, Any]:
    ci = e40.interval(draws)
    return {"rho": float(point), "ci": ci, "excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


def accuracy_channel(arr, h, idx, rng) -> Dict[str, Any]:
    sub = {k: v[idx] for k, v in arr.items()}
    point = e40.run_metrics(sub)
    n_items, n_runs = len(idx), len(h)
    counts = rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=DRAWS).astype(float)
    runs = rng.integers(0, n_runs, size=(DRAWS, n_runs))
    drawn = e40.run_metrics(sub, counts)
    acc_point = (sub["m_ok"]).mean(axis=0)
    acc_drawn = (counts @ sub["m_ok"]) / counts.sum(axis=1, keepdims=True)
    acc_r = np.take_along_axis(acc_drawn, runs, axis=1)
    out: Dict[str, Any] = {"accuracy_vs_h": summarise(e40.spearman_rows(h[None, :], acc_point[None, :])[0],
                                                     e40.spearman_rows(h[runs], acc_r))}
    for m in PARTIAL:
        pv = partial_spearman_rows(h[None, :], point[m][None, :], acc_point[None, :])[0]
        dv = partial_spearman_rows(h[runs], np.take_along_axis(drawn[m], runs, axis=1), acc_r)
        out[f"partial_{m}"] = summarise(pv, dv)
    return out


def run() -> Dict[str, Any]:
    x = e40.load_inputs()
    dev = x["dev"]
    h = e40.hans_accuracy(x["hans"], x["hans_preds"])["non_entailed"]
    five = [{"premise": d["premise"], "hypothesis": d["hypothesis"], "gold": d["gold"],
             "shares": [sum(e40.SHORT.get(a, a) == lab for a in d["annotators"]) / len(d["annotators"]) for lab in e40.LABELS]}
            for d in dev]
    s = e40.item_set(five, x["preds"])
    preds = np.array([[e40.label_index(v) for v in row] for row in x["preds"]])
    rng = np.random.default_rng(SEED)
    out: Dict[str, Any] = {"what": "E40 post hoc follow-ups (labelled post hoc wherever reported)", "post_hoc": True,
                           "defined_in": DECISION, "script": e40.rel(Path(__file__)), "script_sha256": e40.sha256(Path(__file__)),
                           "e40_summary_sha256": e40.sha256(e40.SUMMARY), "inputs_sha256": e40.sha256(e40.INPUTS),
                           "draws": DRAWS, "seed": SEED}
    co = np.flatnonzero(~s["dissociating"])
    out["1_accuracy_channel_co_occurring"] = accuracy_channel(s["arr"], h, co, rng)
    out["1_accuracy_channel_all"] = accuracy_channel(s["arr"], h, np.arange(s["n"]), rng)

    thr: Dict[str, Any] = {}
    for t in THRESHOLDS:
        dis = (s["overlap"] >= t) & ~s["entailment"]
        thr[str(t)] = {"n_dissociating": int(dis.sum()),
                       "dissociating": e40.correlations(s["arr"], h, np.flatnonzero(dis), rng, DRAWS),
                       "co_occurring": e40.correlations(s["arr"], h, np.flatnonzero(~dis), rng, DRAWS)}
    out["2_threshold"] = thr

    idx = np.flatnonzero((s["overlap"] >= 0.8) & ~s["entailment"])
    ent = (preds[idx] == 0).astype(float)                           # (items, runs): run answered entailment
    rate = ent.mean(axis=0)
    counts = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=DRAWS).astype(float)
    runs = rng.integers(0, len(h), size=(DRAWS, len(h)))
    rate_d = np.take_along_axis((counts @ ent) / len(idx), runs, axis=1)
    # Fewer entailment answers on these items is less overlap reliance, so the rate is negated to point as h does.
    out["3_natural_readout"] = {"n_items": int(len(idx)), "rate": {"min": float(rate.min()), "max": float(rate.max()),
                                                                   "median": float(np.median(rate))},
                                "rho_h_vs_minus_rate": summarise(e40.spearman_rows(h[None, :], -rate[None, :])[0],
                                                                 e40.spearman_rows(h[runs], -rate_d))}

    # 4. The 04:56 UTC detection formula.
    dis_idx = np.flatnonzero(s["dissociating"])
    n = len(co)
    pc = e40.run_metrics({k: v[co] for k, v in s["arr"].items()})
    pdis = e40.run_metrics({k: v[dis_idx] for k, v in s["arr"].items()})
    crit = 1.96 / np.sqrt(len(h) - 1)
    formula: Dict[str, Any] = {"n_co_occurring": n, "K_dissociating": int(len(dis_idx)), "criterion_rho": float(crit),
                               "assumption_co_uncorrelated_with_h_holds": False, "metrics": {}}
    for m in e40.METRICS:
        a, b = e40.closer(m, pc[m]), e40.closer(m, pdis[m])
        s_co, s_dis = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
        c = float(np.corrcoef(b, h)[0, 1])
        pred = {str(k): float(k * c * s_dis / np.sqrt(n ** 2 * s_co ** 2 + k ** 2 * s_dis ** 2)) for k in KS}
        if c > crit:
            kstar = float(n * crit * s_co / (s_dis * np.sqrt(c ** 2 - crit ** 2)))
        else:
            kstar = None
        formula["metrics"][m] = {"s_co": s_co, "s_dis": s_dis, "c": c, "rho_co_with_h_pearson": float(np.corrcoef(a, h)[0, 1]),
                                 "predicted_rho": pred, "k_star": kstar}
    out["4_detection_formula"] = formula
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT, e40.sha256(OUT))
    return out


if __name__ == "__main__":
    run()
