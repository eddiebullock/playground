#!/usr/bin/env python
"""Compute accounting for the ICML 2027 version: GPU time spent scoring, per stage and model.

Reads only the mechanics fields of the locked cells ("status", "seconds", "forwards", and for A4 and A9
"readout"), never a score. Each cell's "seconds" is the wall time of its forward passes on one A100, as the
frozen runners recorded it; model loading, rendering and video decoding outside a cell are not included.

    python research/scripts/icml_compute.py

Writes research/reproduction/icml_compute.json with the sha256 of this script and of every input.
"""

from __future__ import annotations

import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/reproduction/icml_compute.json"
STAGES = {
    "stage1_single_face_A3": ("results/face_input_validity/cells_{m}.jsonl", ("qwen3vl", "gemma4", "molmo2")),
    "stage3_first_sample_A4": ("results/a4/cells_{m}_[0-9]*.jsonl", ("qwen3vl", "gemma4")),
    "stage3_second_sample_A9": ("results/a9/cells_{m}_[0-9]*.jsonl", ("qwen3vl", "gemma4")),
    "stimulus_edits_A2": ("results/stimulus_interventions/cells_{m}_shard*.jsonl", ("qwen3vl", "gemma4")),
}
MECHANICS = ("status", "seconds", "forwards", "readout")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def account(paths: Sequence[Path]) -> Dict[str, Any]:
    seconds, cells, forwards = 0.0, 0, 0
    by_readout: Dict[str, float] = defaultdict(float)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row = {k: row.get(k) for k in MECHANICS}  # nothing else is kept
            if row["seconds"] is None:
                continue
            seconds += float(row["seconds"])
            cells += 1
            forwards += int(row["forwards"] or 0)
            by_readout[row["readout"] or "all"] += float(row["seconds"])
    return {"gpu_hours": seconds / 3600, "cells_timed": cells, "forward_passes": forwards,
            "gpu_hours_by_readout": {k: v / 3600 for k, v in sorted(by_readout.items())}}


def main() -> None:
    inputs: List[Path] = []
    payload: Dict[str, Any] = {
        "what": "GPU time spent scoring, summed from each locked cell's own timing field; mechanics only, no score read",
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__)),
        "hardware": "one NVIDIA A100 per shard, bfloat16, full forward passes without a key-value cache",
        "excludes": "model loading, rendering, video decoding and queueing outside a cell",
        "stages": {},
    }
    for stage, (pattern, models) in STAGES.items():
        block = {}
        for m in models:
            paths = [Path(p) for p in sorted(glob.glob(str(ROOT / pattern.format(m=m))))]
            if not paths:
                raise SystemExit(f"no cells for {stage} {m}")
            inputs += paths
            block[m] = account(paths)
        payload["stages"][stage] = block
    payload["input_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
