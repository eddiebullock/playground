#!/usr/bin/env python
"""E41 coupling of agreement with accuracy across networks (DECISIONS 2026-12-26, written from 06:28 UTC before E41's
output existed; decisions table row 153). Descriptive; reads E41's per-network values, runs no model.

    python research/scripts/icml_e41_coupling.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

import icml_e41_many_classifiers as e41

ROOT = e41.ROOT
OUT = ROOT / "research/reproduction/icml_e41_coupling.json"
DECISION = "DECISIONS 2026-12-26 (written from 06:28 UTC), E41 coupling (decisions table row 153)"
SEED = 20261256
DRAWS = 2000
METRICS = ("answer_agreement", "observed_consistency", "error_consistency")
SETS = ("colour", "edge_silhouette")


def coupling(models: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    names = list(models)
    out: Dict[str, Any] = {}
    runs = rng.integers(0, len(names), size=(DRAWS, len(names)))
    for s in SETS:
        acc = np.array([models[m][s]["accuracy"] for m in names], float)
        out[s] = {}
        for metric in METRICS:
            v = np.array([models[m][s][metric] for m in names], float)
            point = float(e41.spearman_rows(acc[None, :], v[None, :])[0])
            draws = e41.spearman_rows(acc[runs], v[runs])
            out[s][metric] = e41.summarise(point, draws)
    return out


def run() -> Dict[str, Any]:
    src = json.loads(e41.SUMMARY.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    out = {"what": "E41 coupling of agreement with accuracy across networks (descriptive)", "defined_in": DECISION,
           "script": e41.e38.rel(Path(__file__)), "script_sha256": e41.e38.sha256(Path(__file__)),
           "e41_summary_sha256": e41.e38.sha256(e41.SUMMARY), "seed": SEED, "draws": DRAWS,
           "n_models": len(src["models"]), "coupling": coupling(src["models"], rng)}
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT, e41.e38.sha256(OUT))
    return out


if __name__ == "__main__":
    run()
