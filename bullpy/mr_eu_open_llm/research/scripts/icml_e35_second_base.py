#!/usr/bin/env python
"""Exploratory E35 for the ICML 2027 version (DECISIONS 2026-12-25, written from 23:58 UTC; decisions table row 138).

The AU12 and AU06 copies, with the human and seed2 copies as their reference pair, on a second base model (Gemma 4
E2B). E26's, E27's and E28's own `main` functions run unchanged, with `e26.MODEL` set to the second base model and
their output folders pointed at E35's; E30's committed `run` analyses the cells the same way.

    python research/scripts/icml_e35_second_base.py train --condition smile12            # cluster, GPU
    python research/scripts/icml_e35_second_base.py score --condition smile12 --carrier photo --shard 0 --n_shards 2
    python research/scripts/icml_e35_second_base.py prototypes                           # the four copies
    python research/scripts/icml_e35_second_base.py natural                              # the four copies (A3's decoder)
    python research/scripts/icml_e35_second_base.py analyse                              # Mac, once the cells are pulled
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-25 (written from 23:58 UTC), exploratory E35 (decisions table row 138)"
BASE = "gemma4_e2b"
OUT_DIR = Path(os.environ.get("E35_OUT", str(ROOT / "results/icml_e35")))   # git-ignored; never committed
SUMMARY = ROOT / "research/reproduction/icml_e35_second_base.json"
COPIES = ("human", "seed2", "smile12", "smile6")
HOME = {"human": "e26", "seed2": "e27", "smile12": "e28", "smile6": "e28"}


def folders(out: Optional[Path] = None) -> Dict[str, Path]:
    out = out or OUT_DIR
    return {"e26": out / "e26", "e27": out / "e27", "e28": out / "e28"}


@contextlib.contextmanager
def pointed(out: Optional[Path] = None) -> Iterator[None]:
    """E26 to E28 with the second base model and E35's folders; restored afterwards."""
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    f = folders(out)
    saved = (e26.MODEL, e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR)
    e26.MODEL = BASE
    e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = f["e26"], f["e27"], f["e26"], f["e28"], f["e27"]
    try:
        yield
    finally:
        e26.MODEL, e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = saved


def module_for(condition: str):
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    if condition not in HOME:
        raise SystemExit(f"E35 trains {COPIES}, not {condition!r}")
    return {"e26": e26, "e27": e27, "e28": e28}[HOME[condition]]


def condition_of(argv: Sequence[str]) -> Optional[str]:
    argv = list(argv)
    return argv[argv.index("--condition") + 1] if "--condition" in argv else None


def with_models(argv: Sequence[str]) -> List[str]:
    """Prototypes and natural crops: the four copies unless --models is given."""
    argv = list(argv)
    return argv if "--models" in argv else argv + ["--models", ",".join(COPIES)]


def analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_e30_metric_table as e30
    import icml_exploratory as ie

    with pointed():
        # Correction (DECISIONS 2026-12-26, 03:40 UTC, before any E35 cell existed): E35's `prototypes` step runs
        # E28's, which writes all four copies' prototype cells into E35's E28 folder, while E30 reads the human and
        # seed2 copies' prototypes through E27's path. E27's path is pointed at E28's for the analysis only.
        saved = e27.proto_path
        e27.proto_path = e28.proto_path
        try:
            scratch = OUT_DIR / "e30_on_second_base.json"
            table = e30.run(output=scratch)
        finally:
            e27.proto_path = saved
    summary = {"what": "E35: the AU12 and AU06 copies and their reference pair on a second base model, through E30's code",
               "exploratory": True, "defined_in": DECISION, "base_model": BASE, "copies": list(COPIES),
               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
               "e30_script_sha256": ie.sha256(Path(e30.__file__)), "e30": table}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    import icml_e28_cooccur as e28

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    step = argv[0]
    if step == "analyse":
        analyse()
        return
    with pointed():
        if step in ("train", "score"):
            module_for(condition_of(argv) or "").main(argv)
        elif step in ("prototypes", "natural"):
            e28.main(with_models(argv))
        else:
            raise SystemExit(f"unknown step {step!r}")


if __name__ == "__main__":
    main()
