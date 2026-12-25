#!/usr/bin/env python
"""Exploratory E29 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 134).

Which cue moves each response in the Aligned outcomes. Residual CEA discounts each cue's weight along the system's
own mean profile, so a system can score high although the cue that drives its main response differs from people's
(E28's synthetic check). For every model matrix as E16 rebuilds it, this reports raw CEA, each option row's raw
cosine with people's row over the 25 families, and each emotion row's largest positive family, and applies the
readings fixed in DECISIONS before it ran. Post hoc and descriptive: it reads only locked outputs, locked and A10
cells, A10.7's classifier scores and the public human data, and changes no outcome.

    python research/scripts/icml_exploratory_e29.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402
import icml_exploratory_e16_e17 as e1617  # noqa: E402

ROOT = ie.ROOT
DECISION = "DECISIONS 2026-12-25, exploratory E29 (decisions table row 134)"
OUTPUT = ROOT / "research/reproduction/icml_e29_cue_rows.json"
HAPPY_COS = 0.50   # Reading 1
LOW_COS = 0.30     # Reading 2
BASIC_SETS = ("basic_WC", "basic_EA", e1617.SECOND)


def row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def top_family(row: np.ndarray, families: Sequence[str]) -> str | None:
    """The family with the largest positive effect on this row, or None if no effect is positive."""
    k = int(np.argmax(row))
    return families[k] if row[k] > 0 else None


def describe(tau: np.ndarray, human: np.ndarray, labels: Sequence[str], families: Sequence[str], an) -> Dict[str, Any]:
    tau, human = np.asarray(tau, float), np.asarray(human, float)
    return {"raw_cea": float(an.cosine(tau, human)),
            "residual_cea": float(an.cosine(an.remove_common(tau), an.remove_common(human))),
            "row_cosine": {lab: row_cosine(tau[k], human[k]) for k, lab in enumerate(labels)},
            "top_family": {lab: top_family(tau[k], families) for k, lab in enumerate(labels) if lab != "other"},
            "human_top_family": {lab: top_family(human[k], families) for k, lab in enumerate(labels) if lab != "other"}}


def reading(entry: Mapping[str, Any], row: str) -> Dict[str, Any]:
    """Readings 1 and 2 (happy) and 3 (surprise, sadness) on one Aligned outcome."""
    cos = entry["row_cosine"].get(row)
    same_top = entry["top_family"].get(row) == entry["human_top_family"].get(row)
    follows = bool(cos is not None and cos >= HAPPY_COS and same_top)
    differs = bool(cos is None or not np.isfinite(cos) or cos < LOW_COS or not same_top)
    return {"row_cosine": cos, "top_family": entry["top_family"].get(row), "human_top_family": entry["human_top_family"].get(row),
            "follows_people": follows, "differs_from_people": differs}


def run(output: Path = OUTPUT) -> Dict[str, Any]:
    an, d, a4, inputs = e1617.a4_fits(tuple(e1617.e1215.frozen_a4()[1].DATASETS))
    a9, inputs9 = e1617.a9_fits()
    clf = e1617.classifier_fits()
    families = list(an.FAMILIES)
    fits: Dict[str, Dict[str, Any]] = {ds: dict(block) for ds, block in a4.items()}
    fits[e1617.SECOND] = dict(a9)
    summary: Dict[str, Any] = {**e1617.header("E29: which cue moves each response (raw CEA and row cosines)", inputs + inputs9),
                               "defined_in": DECISION, "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
                               "thresholds": {"happy_row_follows": HAPPY_COS, "row_differs_below": LOW_COS},
                               "datasets": {}, "classifier": {}, "readings": {}}
    for ds, block in fits.items():
        for model, fit in block.items():
            tau = fit["tau"]
            if float(np.linalg.norm(tau)) < e1617.DEGENERATE_NORM:
                summary["datasets"].setdefault(ds, {})[model] = {"defined": False, "stored_outcome": fit["stored"]["outcome"]}
                continue
            entry = describe(tau, fit["human"], fit["labels"], families, an)
            if abs(entry["residual_cea"] - fit["stored"]["residual_cea"]) > e1617.CEA_TOLERANCE:
                raise SystemExit(f"E29 {ds} {model}: rebuilt residual CEA differs from the stored value")
            entry.update(defined=True, stored_outcome=fit["stored"]["outcome"])
            summary["datasets"].setdefault(ds, {})[model] = entry
    for ds, fit in clf.items():
        summary["classifier"][ds] = describe(fit["tau"], fit["human"], list(d.HUMAN_LABELS["basic"]), families, an)
    for ds in BASIC_SETS:
        for model, entry in summary["datasets"].get(ds, {}).items():
            if entry.get("defined") and entry["stored_outcome"] == "Aligned":
                summary["readings"][f"{model}:{ds}"] = {row: reading(entry, row) for row in ("happy", "surprise", "sadness")}
    flagged = [k for k, v in summary["readings"].items() if v["happy"]["differs_from_people"]]
    summary["statements"] = {
        "reading_1": [k for k, v in summary["readings"].items() if v["happy"]["follows_people"]],
        "reading_2": flagged,
        "text": ("every Aligned basic-emotion outcome's happiness follows people's main cue (AU12)" if not flagged else
                 "residual CEA called these outcomes Aligned although the cue for happiness differs from people's: "
                 + ", ".join(flagged))}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    run()
