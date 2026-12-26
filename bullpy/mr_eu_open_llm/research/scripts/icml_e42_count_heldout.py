#!/usr/bin/env python
"""Exploratory E42 for the ICML 2027 version (DECISIONS 2026-12-26, written from 05:51 UTC, before E41's answers were
complete and before this script ran; decisions table row 151): the detection count planned on a pilot and checked on
held-out images, and a texture-free mixing sweep.

The count (paper eq. 2): a set of n co-occurring items with mean per-item difference d_co between two systems and k
dissociating items with mean difference d_dis reaches a margin m when the dissociating share is at least
pi* = (m - d_co) / (d_dis - d_co); pi* is 0 when d_co >= m and does not exist when d_dis <= m.

(a) Texture-free sweep, E38's two stylised pairs: the 1,280 colour images plus k of the 320 edge and silhouette images,
    E38's subset and ranking rules (margin 0.05, bootstrap interval excluding zero), k in 0..320.
(b) Pilot and held-out: 100 random splits of each image pool into a 20% pilot and an 80% held-out part; pi* from each
    part, for E38's pairs and every pair of the 50 E41 networks whose shape bias differs by at least 0.2, with
    cue-conflict and with texture-free images as the dissociating items.

Prediction (recorded before running): for E38's pairs with cue-conflict images, the pilot's pi* is within a factor of 2
of the held-out pi* in at least 80% of splits, for both metrics.

    python research/scripts/icml_e42_count_heldout.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import icml_e38_shape_texture as e38
import icml_e41_many_classifiers as e41

ROOT = e38.ROOT
OUT = ROOT / "research/reproduction/icml_e42_count_heldout.json"
DECISION = "DECISIONS 2026-12-26 (written from 05:51 UTC), exploratory E42 (decisions table row 151)"
MARGIN = 0.05
METRICS2 = ("answer_agreement", "observed_consistency")
SWEEP_KS = (0, 10, 20, 40, 80, 160, 320)
SUBSETS = 200
SWEEP_DRAWS = 500
SWEEP_SEED = 20261251
SPLITS = 100
SPLIT_SEED = 20261252
PILOT = 0.2
MIN_SB_GAP = 0.2
COLUMN = {"answer_agreement": "agree", "observed_consistency": "oc"}


def share_star(d_co: float, d_dis: float, m: float = MARGIN) -> Optional[float]:
    if d_co >= m:
        return 0.0
    if d_dis <= m:
        return None
    return float((m - d_co) / (d_dis - d_co))


def k_star(n: int, d_co: float, d_dis: float, m: float = MARGIN) -> Optional[float]:
    if d_co >= m:
        return 0.0
    if d_dis <= m:
        return None
    return float(n * (m - d_co) / (d_dis - m))


def compare(pilot: Optional[float], held: Optional[float]) -> Dict[str, Any]:
    """Whether two planned shares agree: both absent, both zero, or both positive and within a factor of 2."""
    same_existence = (pilot is None) == (held is None)
    if pilot is None or held is None:
        return {"same_existence": same_existence, "both_positive": False, "within_2": same_existence, "log_ratio": None}
    if pilot == 0.0 or held == 0.0:
        both_zero = pilot == 0.0 and held == 0.0
        return {"same_existence": True, "both_positive": False, "within_2": both_zero, "log_ratio": None}
    lr = float(np.log(pilot / held))
    return {"same_existence": True, "both_positive": True, "within_2": bool(abs(lr) <= np.log(2)), "log_ratio": lr}


def heldout(diff_co: np.ndarray, diff_dis: np.ndarray, rng: np.random.Generator, splits: int = SPLITS) -> Dict[str, Any]:
    """diff_*: per-item differences (a minus b). pi* from a 20% pilot against the held-out 80%, over random splits."""
    n_co, n_dis = len(diff_co), len(diff_dis)
    p_co, p_dis = max(1, int(round(PILOT * n_co))), max(1, int(round(PILOT * n_dis)))
    rows = []
    for _ in range(splits):
        a, b = rng.permutation(n_co), rng.permutation(n_dis)
        pilot = share_star(float(diff_co[a[:p_co]].mean()), float(diff_dis[b[:p_dis]].mean()))
        held = share_star(float(diff_co[a[p_co:]].mean()), float(diff_dis[b[p_dis:]].mean()))
        rows.append({"pilot": pilot, "held_out": held, **compare(pilot, held)})
    lrs = [r["log_ratio"] for r in rows if r["log_ratio"] is not None]
    return {"full_set_share": share_star(float(diff_co.mean()), float(diff_dis.mean())),
            "full_set_k_star": k_star(n_co, float(diff_co.mean()), float(diff_dis.mean())),
            "d_co": float(diff_co.mean()), "d_dis": float(diff_dis.mean()),
            "splits": splits, "share_same_existence": float(np.mean([r["same_existence"] for r in rows])),
            "share_within_2": float(np.mean([r["within_2"] for r in rows])),
            "n_both_positive": len(lrs), "median_abs_log_ratio": float(np.median(np.abs(lrs))) if lrs else None}


def tables(answers: Mapping[str, Mapping[str, str]], names: Sequence[str], human, truth, keys: Sequence[str]):
    return {m: e38.item_table(answers[m], human, truth, keys) for m in names}


def texture_free_sweep(t_col: Mapping[str, Mapping[str, np.ndarray]], t_ts: Mapping[str, Mapping[str, np.ndarray]],
                       pairs: Mapping[str, Sequence[str]], rng: np.random.Generator) -> Dict[str, Any]:
    """E38's Reading 2 rule with texture-free images in place of cue-conflict images."""
    n_ts = len(next(iter(t_ts.values()))["agree"])
    out: Dict[str, Any] = {}
    for k in SWEEP_KS:
        n_sub = 1 if k in (0, n_ts) else SUBSETS
        hits = {p: {m: 0 for m in METRICS2} for p in pairs}
        for _ in range(n_sub):
            pick = rng.choice(n_ts, size=k, replace=False) if 0 < k < n_ts else np.arange(k)
            comb = {mm: {c: np.concatenate([t_col[mm][c], t_ts[mm][c][pick]]) for c in t_col[mm]} for mm in t_col}
            n = len(comb[next(iter(comb))]["agree"])
            idx = rng.integers(0, n, size=(SWEEP_DRAWS, n))
            for p, (a, b) in pairs.items():
                pa, pb = e38.metrics(comb[a]), e38.metrics(comb[b])
                da, db = e38.metrics(comb[a], idx), e38.metrics(comb[b], idx)
                for m in METRICS2:
                    delta = float(pa[m] - pb[m])
                    ci = e38.interval(da[m] - db[m])
                    hits[p][m] += e38.ranking(delta, ci, MARGIN) == "as_shape_bias"
        out[str(k)] = {"subsets": n_sub, "share": {p: {m: hits[p][m] / n_sub for m in METRICS2} for p in pairs}}
    return out


def run() -> Dict[str, Any]:
    answers, info, failed = e41.load_answers()
    names = list(answers)
    trials = {s: e38.human_trials(s) for s in e38.SETS}
    human: Dict[str, List[str]] = {}
    truth: Dict[str, str] = {}
    for s in e38.SETS:
        for t in trials[s]:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    keys = {s: sorted({t["key"] for t in trials[s]}) for s in e38.SETS}
    colour = keys["colour"]
    conflict = [k for k in keys["cue-conflict"] if e38.cues_of(k)[0] != e38.cues_of(k)[1]]
    texture_free = keys["edge"] + keys["silhouette"]
    sb = {m: e38.shape_bias({k: [answers[m][k]] for k in conflict})["shape_bias"] for m in names}
    t_col, t_conf, t_ts = (tables(answers, names, human, truth, ks) for ks in (colour, conflict, texture_free))

    out: Dict[str, Any] = {"what": "E42: the detection count from a pilot checked on held-out images; texture-free sweep",
                           "exploratory": True, "defined_in": DECISION, "script": e38.rel(Path(__file__)),
                           "script_sha256": e38.sha256(Path(__file__)), "margin": MARGIN, "pilot_share": PILOT,
                           "splits": SPLITS, "seeds": {"sweep": SWEEP_SEED, "splits": SPLIT_SEED},
                           "n_images": {"colour": len(colour), "cue_conflict": len(conflict), "texture_free": len(texture_free)},
                           "n_networks": len(names), "failed": failed, "shape_bias": sb}
    out["a_texture_free_sweep"] = {
        "by_k": texture_free_sweep(t_col, t_ts, e38.PAIRS, np.random.default_rng(SWEEP_SEED)),
        "count_from_full_sets": {p: {m: {"k_star": k_star(len(colour), float((t_col[a][COLUMN[m]] - t_col[b][COLUMN[m]]).mean()),
                                                          float((t_ts[a][COLUMN[m]] - t_ts[b][COLUMN[m]]).mean())),
                                         "d_co": float((t_col[a][COLUMN[m]] - t_col[b][COLUMN[m]]).mean()),
                                         "d_dis": float((t_ts[a][COLUMN[m]] - t_ts[b][COLUMN[m]]).mean())}
                                     for m in METRICS2} for p, (a, b) in e38.PAIRS.items()},
        "note": "k* from the full sets' means is an identity in expectation with the sweep; reported beside it"}

    rng = np.random.default_rng(SPLIT_SEED)

    def pair_block(a: str, b: str) -> Dict[str, Any]:
        blk: Dict[str, Any] = {"a": a, "b": b, "shape_bias_gap": float(sb[a] - sb[b])}
        for dis_name, t_dis in (("cue_conflict", t_conf), ("texture_free", t_ts)):
            for m in METRICS2:
                c = COLUMN[m]
                blk[f"{dis_name}/{m}"] = heldout(t_col[a][c] - t_col[b][c], t_dis[a][c] - t_dis[b][c], rng)
        return blk

    out["b_e38_pairs"] = {p: pair_block(a, b) for p, (a, b) in e38.PAIRS.items()}
    gap_pairs = []
    for x, y in combinations(names, 2):
        if np.isfinite(sb[x]) and np.isfinite(sb[y]) and abs(sb[x] - sb[y]) >= MIN_SB_GAP:
            gap_pairs.append((x, y) if sb[x] > sb[y] else (y, x))
    many = [pair_block(a, b) for a, b in gap_pairs]
    summary_many: Dict[str, Any] = {"n_pairs": len(many)}
    for dis_name in ("cue_conflict", "texture_free"):
        for m in METRICS2:
            key = f"{dis_name}/{m}"
            blocks = [blk[key] for blk in many]
            summary_many[key] = {
                "share_pairs_with_full_set_share": float(np.mean([b["full_set_share"] is not None for b in blocks])) if blocks else None,
                "median_share_within_2": float(np.median([b["share_within_2"] for b in blocks])) if blocks else None,
                "mean_share_within_2": float(np.mean([b["share_within_2"] for b in blocks])) if blocks else None,
                "mean_share_same_existence": float(np.mean([b["share_same_existence"] for b in blocks])) if blocks else None}
    out["b_e41_pairs"] = {"min_shape_bias_gap": MIN_SB_GAP, "summary": summary_many, "pairs": many}
    out["prediction_held"] = {
        "e38_cue_conflict_pilot_within_2_in_80pct": {
            p: all(out["b_e38_pairs"][p][f"cue_conflict/{m}"]["share_within_2"] >= 0.8 for m in METRICS2) for p in e38.PAIRS}}
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT, e38.sha256(OUT))
    return out


if __name__ == "__main__":
    run()
