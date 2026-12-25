"""
Amendment A10, freeze checklist step 2: fetch a panel model at its pinned revision, or LibreFace's
expression checkpoint, and record what was fetched with every file's sha256.

Only the files the generic runner reads are fetched (cuealign.hf_runner.WEIGHT_SUFFIXES): never a
Python file, so no repository code reaches the cluster. The record goes to research/reproduction/a10_downloads;
its weights_sha256 is what the design block pins at the freeze. Runs in a batch job, with
HF_HUB_DISABLE_TELEMETRY set.

    python -m scripts.a10_fetch qwen3vl_2b --record research/reproduction/a10_downloads/qwen3vl_2b.json
    python -m scripts.a10_fetch classifier --libreface_weights <folder> --record research/reproduction/a10_downloads/classifier.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import a10_design as a10  # noqa: E402


def patterns() -> list:
    from cuealign.hf_runner import WEIGHT_SUFFIXES

    return [f"*{suffix}" for suffix in WEIGHT_SUFFIXES]


def fetch_model(key: str, models_dir: Path) -> Dict[str, Any]:
    import huggingface_hub

    from cuealign.hf_runner import folder_hashes
    from scripts.a10_run import folder_digest

    entry = a10.PANEL[key]
    folder = models_dir / key
    huggingface_hub.snapshot_download(repo_id=entry["repo"], revision=entry["revision"], local_dir=folder,
                                      allow_patterns=patterns())
    if any(folder.rglob("*.py")):
        raise SystemExit(f"{folder} holds Python files; the runner would refuse it.")
    hashes = folder_hashes(folder)
    return {"model": key, "repo": entry["repo"], "revision": entry["revision"], "licence_in_block": entry["licence"],
            "files_sha256": hashes, "weights_sha256": folder_digest(hashes),
            "huggingface_hub": huggingface_hub.__version__}


def fetch_classifier(weights: Path) -> Dict[str, Any]:
    target = weights / a10.CLASSIFIER["weights"]
    if not target.exists():
        import gdown

        target.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=a10.CLASSIFIER["weights_drive_id"], output=str(target))
    if not target.exists():
        raise SystemExit(f"The download did not produce {target}.")
    return {"model": "classifier", "name": a10.CLASSIFIER["name"], "drive_id": a10.CLASSIFIER["weights_drive_id"],
            "file": a10.CLASSIFIER["weights"], "weights_sha256": a10.file_sha256(target)}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", choices=(*a10.PANEL_MODELS, "classifier"))
    parser.add_argument("--libreface_weights", type=Path, default=None)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.model == "classifier":
        if args.libreface_weights is None:
            raise SystemExit("--libreface_weights is required for the classifier.")
        record = fetch_classifier(args.libreface_weights)
    else:
        models_dir = Path(os.environ.get("A10_MODELS_DIR", ""))
        if not str(models_dir):
            raise SystemExit("Set A10_MODELS_DIR.")
        record = fetch_model(args.model, models_dir)
    record.update(design_sha256=a10.design_hash(), fetched_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(args.record, record["weights_sha256"])
    return record


if __name__ == "__main__":
    main()
