#!/usr/bin/env python
"""The detection count (DECISIONS 2026-12-26, the 04:56 UTC entry and the 05:08 UTC entry; decisions table row 147).

For a metric that is a mean over items, a set of n co-occurring items (mean per-item difference d_co between two
systems) plus k dissociating items (mean difference d_dis) differs by (n d_co + k d_dis) / (n + k), which reaches a
margin m at k* = n (m - d_co) / (d_dis - m), a dissociating share pi* = (m - d_co) / (d_dis - d_co). Computed for E37's
ideal observers and E38's two stylised pairs, beside their sweeps, and E40's correlation form read from its post hoc
output. An identity in expectation for item means: a planning tool, not a test.

    python research/scripts/icml_detection_count.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

import icml_e38_shape_texture as e38

ROOT = e38.ROOT
OUT = ROOT / "research/reproduction/icml_detection_count.json"
E37 = ROOT / "research/reproduction/icml_e37_dissociation_sweep.json"
E40_POSTHOC = ROOT / "research/reproduction/icml_e40_posthoc.json"
DECISION = "DECISIONS 2026-12-26, the 04:56 UTC and 05:08 UTC entries (decisions table row 147)"
ITEM_MEANS = {"answer_agreement": "agree", "observed_consistency": "oc"}


def k_star(n: int, d_co: float, d_dis: float, m: float) -> Optional[float]:
    if not d_dis > m > d_co:
        return None
    return n * (m - d_co) / (d_dis - m)


def share_star(d_co: float, d_dis: float, m: float) -> Optional[float]:
    if not d_dis > m > d_co:
        return None
    return (m - d_co) / (d_dis - d_co)


def bracket(grid: Dict[str, float]) -> Dict[str, Optional[int]]:
    """The grid points between which a share of subsets first reaches 0.5."""
    ks = sorted(int(k) for k in grid)
    first = next((k for k in ks if grid[str(k)] >= 0.5), None)
    below = max((k for k in ks if first is None or k < first), default=None)
    return {"last_below_half": below, "first_at_least_half": first}


def run() -> Dict[str, Any]:
    out: Dict[str, Any] = {"what": "Detection count k* and dissociating share pi* beside the sweeps", "defined_in": DECISION,
                           "script": e38.rel(Path(__file__)), "script_sha256": e38.sha256(Path(__file__))}
    # E37: ideal observers disagree on every dissociating crop and on no other.
    e37 = json.loads(E37.read_text(encoding="utf-8"))
    n37 = int(e37["sweep"]["n_others"])
    grid37 = {k: v["share_told_apart"]["smile12_vs_smile6"]["agreement"] for k, v in e37["sweep"]["by_k"].items()}
    out["e37"] = {"e37_sha256": e38.sha256(E37), "n_co_occurring": n37, "d_co": 0.0, "d_dis": 1.0, "margin": 0.05,
                  "k_star": k_star(n37, 0.0, 1.0, 0.05), "share_star": share_star(0.0, 1.0, 0.05),
                  "sweep_agreement": grid37, "sweep_bracket": bracket(grid37)}
    # E38: per-image differences, stylised minus ImageNet network (closer to people is positive).
    s38 = json.loads(e38.SUMMARY.read_text(encoding="utf-8"))
    answers, hashes = e38.load_answers()
    trials = {s: e38.human_trials(s) for s in ("colour", "cue-conflict")}
    human: Dict[str, list] = {}
    truth: Dict[str, str] = {}
    for s, ts in trials.items():
        for t in ts:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    colour = sorted({t["key"] for t in trials["colour"]})
    conflict = sorted(k for k in {t["key"] for t in trials["cue-conflict"]} if e38.cues_of(k)[0] != e38.cues_of(k)[1])
    out["e38"] = {"e38_sha256": e38.sha256(e38.SUMMARY), "answers_sha256": hashes, "n_colour": len(colour),
                  "n_conflict": len(conflict), "pairs": {}}
    for pair, (a, b) in e38.PAIRS.items():
        block: Dict[str, Any] = {}
        for metric, col in ITEM_MEANS.items():
            m = e38.MARGINS[metric]
            ta_c, tb_c = (e38.item_table(answers[x], human, truth, colour) for x in (a, b))
            ta_x, tb_x = (e38.item_table(answers[x], human, truth, conflict) for x in (a, b))
            d_co = float(np.mean(ta_c[col] - tb_c[col]))
            d_dis = float(np.mean(ta_x[col] - tb_x[col]))
            grid = {k: v["share"][pair][metric]["as_shape_bias"] for k, v in s38["reading_2"]["by_k"].items()}
            block[metric] = {"d_co": d_co, "d_dis": d_dis, "margin": m, "k_star": k_star(len(colour), d_co, d_dis, m),
                             "share_star": share_star(d_co, d_dis, m), "sweep": grid, "sweep_bracket": bracket(grid)}
        out["e38"]["pairs"][pair] = block
    # E40: the correlation form, from the post hoc output.
    post = json.loads(E40_POSTHOC.read_text(encoding="utf-8"))
    out["e40"] = {"e40_posthoc_sha256": e38.sha256(E40_POSTHOC), **post["4_detection_formula"]}
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT, e38.sha256(OUT))
    return out


if __name__ == "__main__":
    run()
