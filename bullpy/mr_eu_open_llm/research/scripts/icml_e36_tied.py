#!/usr/bin/env python
"""Exploratory E36 for the ICML 2027 version (DECISIONS 2026-12-26, written from 02:30 UTC; decisions table row 140).

When the training data do not decide between two cues, which one does a fine-tuned VLM use, and can behavioural
metrics tell? The tied copies are trained only on E26's training configurations in which AU06 and AU12 are both present
or both absent (2,318 of 3,531), with Happy given exactly when both are present and E26's human labels with Happy
removed otherwise. On these configurations E28's smile12 and smile6 labels are identical, so the labels do not say
which of the two actions carries Happy. Three seeds on each of two base models (Qwen3-VL-4B, E26's; Gemma 4 E2B,
E35's), and on Qwen3-VL-4B a second seed of E28's smile12 and smile6 copies (each rule copy's own seed reference).
Every copy scores E26's half-B avatar renders, E27's prototypes and E28's natural crops, through E26 to E28's own
functions with E36's labels, seeds and folders.

    python research/scripts/icml_e36_tied.py train --base qwen3vl_4b --condition tied1                  # cluster, GPU
    python research/scripts/icml_e36_tied.py score --base qwen3vl_4b --condition tied1 --carrier avatar --shard 0 --n_shards 3
    python research/scripts/icml_e36_tied.py prototypes --base qwen3vl_4b --carriers avatar
    python research/scripts/icml_e36_tied.py natural --base qwen3vl_4b                                 # A3's decoder
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-26 (written from 02:30 UTC), exploratory E36 (decisions table row 140)"
OUT_ROOT = Path(os.environ.get("E36_OUT", str(ROOT / "results/icml_e36")))   # adapters, cells: never committed
BASES = ("qwen3vl_4b", "gemma4_e2b")
TIED = ("tied1", "tied2", "tied3")
SEED_COPIES = ("smile12b", "smile6b")          # Qwen3-VL-4B only: E28's rules with a second seed
COPIES: Dict[str, Tuple[str, ...]] = {"qwen3vl_4b": TIED + SEED_COPIES, "gemma4_e2b": TIED}
RULE = {"tied1": "smile12", "tied2": "smile12", "tied3": "smile12", "smile12b": "smile12", "smile6b": "smile6"}
SEEDS = {"tied1": 20261226, "tied2": 20261231, "tied3": 20270101, "smile12b": 20261231, "smile6b": 20261231}


def out_dir(base: str) -> Path:
    return OUT_ROOT / base


def is_tied(row: Mapping[str, Any]) -> bool:
    """AU06 and AU12 both present or both absent (any intensity, either side)."""
    import icml_e28_cooccur as e28

    return e28.present(row["au_json"], "AU06") == e28.present(row["au_json"], "AU12")


def labels_for(condition: str, row: Mapping[str, Any]) -> np.ndarray:
    """E28's own label function under the copy's rule. On a tied configuration smile12's and smile6's labels agree."""
    import icml_e28_cooccur as e28

    if condition not in RULE:
        raise SystemExit(f"E36 has no copy {condition!r}")
    if condition in TIED and not is_tied(row):
        raise SystemExit(f"{row['stim_id']} is not a tied configuration")
    return e28.labels_for(RULE[condition], row)


def examples(condition: str) -> List[Tuple[str, np.ndarray]]:
    import icml_e26_finetune as e26

    rows = e26.read_csv(e26.TRAIN_MANIFEST)
    if condition in TIED:
        rows = [r for r in rows if is_tied(r)]
    return [(r["stim_id"], labels_for(condition, r)) for r in rows]


def train_settings(condition: str) -> Dict[str, Any]:
    import icml_e26_finetune as e26

    return dict(e26.TRAIN, seed=SEEDS[condition])


@contextlib.contextmanager
def pointed(base: str) -> Iterator[None]:
    """E26 to E28 with E36's base model, copies, labels, seeds and folder; restored afterwards."""
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28

    if base not in BASES:
        raise SystemExit(f"E36 runs on {BASES}, not {base!r}")
    saved_e26 = {"MODEL": e26.MODEL}
    names = ("CONDITIONS", "ALL_MODELS", "OUT_DIR", "examples", "train_settings", "DECISION")
    saved_e28 = {k: getattr(e28, k) for k in names}
    e26.MODEL = base
    e28.CONDITIONS = COPIES[base]
    e28.ALL_MODELS = COPIES[base]
    e28.OUT_DIR = out_dir(base)
    e28.examples, e28.train_settings, e28.DECISION = examples, train_settings, DECISION
    try:
        yield
    finally:
        for k, v in saved_e26.items():
            setattr(e26, k, v)
        for k, v in saved_e28.items():
            setattr(e28, k, v)


def planned_prototypes(carriers: Sequence[str]) -> List[Dict[str, Any]]:
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27

    rows = e26.read_csv(e27.PROTO_MANIFEST)
    return list(e27.planned_proto(rows, tuple(carriers)))


def run_prototypes(args: argparse.Namespace) -> None:
    """E27's prototype and neutral renders of the chosen carriers (avatar by default: photographs need E25's renders),
    into E28's prototype cell file for each copy; a later run with photo appends the photograph cells."""
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    carriers = tuple(args.carriers.split(","))
    stores = {"photo": e25.Renders() if "photo" in carriers else None,
              "avatar": e25.AvatarRenders() if "avatar" in carriers else None}
    e28.score_set(args.models.split(","), lambda: planned_prototypes(carriers),
                  lambda c: stores[c["carrier"]].image(c["stim_id"]), e27.proto_key, e28.proto_path, args,
                  {"proto_sha256": e26.sha256(e27.PROTO_MANIFEST)})


def split_base(argv: Sequence[str]) -> Tuple[str, List[str]]:
    argv = list(argv)
    if "--base" not in argv:
        raise SystemExit("give --base (qwen3vl_4b or gemma4_e2b)")
    i = argv.index("--base")
    base = argv[i + 1]
    return base, argv[:i] + argv[i + 2:]


def main(argv: Optional[Sequence[str]] = None) -> None:
    import icml_e28_cooccur as e28

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    base, rest = split_base(argv)
    step = rest[0]
    with pointed(base):
        if step in ("train", "score"):
            e28.main(rest)
        elif step == "natural":
            e28.main(rest if "--models" in rest else rest + ["--models", ",".join(COPIES[base])])
        elif step == "prototypes":
            p = argparse.ArgumentParser()
            p.add_argument("step")
            p.add_argument("--models", default=",".join(COPIES[base]))
            p.add_argument("--carriers", default="avatar")
            p.add_argument("--dtype", default="bfloat16")
            p.add_argument("--device", default=None)
            p.add_argument("--max_cells", type=int, default=0, help="smoke tests only")
            run_prototypes(p.parse_args(rest))
        else:
            raise SystemExit(f"unknown step {step!r}")


if __name__ == "__main__":
    main()
