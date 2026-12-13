"""Exact option probabilities from a single-image chat VLM on Hugging Face (for amendment A10).

Scoring is the study's own (scripts/run_stimulus_interventions.py and scripts/vision_gates.py,
imported, not copied). The chat holds one image and the task text. After the generation prompt
come the answer prefill ("EMOTION:") and then each option as " <label>". An option's score is the
sum of its tokens' log probabilities, each from a full forward pass on everything before it: no
key-value cache, as decided on 2026-11-04. Option probabilities are the softmax of those sums over
the options shown, and an item is correct when the acted label alone has the largest sum.

Only the encoding step is new. The study had an adapter per model; this runner uses the
processor's own chat template with one image. research/PREREG_A10_DRAFT.md requires it to
reproduce existing A3 cells of a locked model before it scores any new model.

The loader reads weights from a local folder, never runs code from a model repository
(trust_remote_code is off), and records each file's sha256.

    python -m cuealign.hf_runner --model DIR --items items.jsonl --out cells.jsonl

items.jsonl holds one item per line: {"item_id", "image" (a path), "options", "label"}, and
optionally "prompt". Without a prompt, each rotation gets the study's prompt for its option order
(scripts/prompts.build_4afc_prompt). Rotations follow paper_v2.option_score.rotate_options: the
named options rotate and "None of the above" stays last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import _frozen

PREFILL = "EMOTION:"  # scripts/run_stimulus_interventions.MCQ_PREFILL, checked in tests
WEIGHT_SUFFIXES = (".json", ".safetensors", ".txt", ".model", ".jinja", ".tiktoken")


def softmax(values: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = np.exp(x - x.max())
    return x / x.sum()


def unique_argmax(values: Sequence[float]) -> Optional[int]:
    """Index of the single largest value, or None when the largest is tied."""
    x = np.asarray(values, dtype=np.float64)
    top = np.flatnonzero(x == x.max())
    return int(top[0]) if len(top) == 1 else None


def folder_hashes(folder: Path) -> Dict[str, str]:
    out = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix in WEIGHT_SUFFIXES:
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
            out[path.relative_to(folder).as_posix()] = digest.hexdigest()
    return out


@dataclass
class Handle:
    model: Any
    processor: Any
    tokenizer: Any
    device: str
    dtype: Any
    prefill_ids: List[int]
    forwards: int = 0
    source: Dict[str, Any] = field(default_factory=dict)


def load(folder: Path, *, dtype: str = "bfloat16", device: Optional[str] = None) -> Handle:
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if any(Path(folder).rglob("*.py")):
        raise RuntimeError(f"{folder} holds Python files; this runner does not load repository code")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    processor = AutoProcessor.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, dtype=torch_dtype, trust_remote_code=False, local_files_only=True).to(device).eval()
    tokenizer = processor.tokenizer
    source = {"folder_sha256": folder_hashes(folder), "architecture": type(model).__name__,
              "transformers": transformers.__version__, "torch": torch.__version__,
              "python": platform.python_version(), "dtype": dtype, "device": device}
    return Handle(model, processor, tokenizer, device, torch_dtype,
                  list(tokenizer(PREFILL, add_special_tokens=False).input_ids), source=source)


def chat_text(processor: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def special_token_kwargs(tokenizer: Any, text: str) -> Dict[str, Any]:
    """transformers' own rule when a processor tokenizes its chat template (processing_utils,
    apply_chat_template with tokenize=True): a template that already starts with the BOS token gets
    no second one. Without it, Gemma's and Pixtral's inputs would start with two."""
    bos = getattr(tokenizer, "bos_token", None)
    return {"add_special_tokens": False} if bos and text.startswith(bos) else {}


def encode(handle: Handle, image: Any, prompt: str) -> Dict[str, Any]:
    text = chat_text(handle.processor, prompt)
    raw = handle.processor(text=[text], images=[image], return_tensors="pt",
                           **special_token_kwargs(handle.tokenizer, text))
    inputs = {}
    for key, value in dict(raw).items():
        if not hasattr(value, "to"):
            continue
        inputs[key] = value.to(handle.device, dtype=handle.dtype) if value.is_floating_point() else value.to(handle.device)
    return inputs


def option_ids(tokenizer: Any, options: Sequence[str]) -> List[List[int]]:
    return [list(tokenizer(f" {o}", add_special_tokens=False).input_ids) for o in options]


def score_options(handle: Handle, inputs: Dict[str, Any], options: Sequence[str]) -> List[float]:
    """Joint log probability of each option after the prefill, by the study's own functions."""
    import torch
    from scripts.run_stimulus_interventions import internal_prefixes, joint_logprob, needed_tokens
    from scripts.vision_gates import append_tokens, last_logits

    ids = option_ids(handle.tokenizer, options)
    needed = needed_tokens(ids)
    table = {}
    for prefix in internal_prefixes(ids):
        logprobs = torch.log_softmax(last_logits(handle.model, append_tokens(inputs, handle.prefill_ids + list(prefix))), dim=-1)
        handle.forwards += 1
        table[prefix] = {t: float(logprobs[t]) for t in needed[prefix]}
    return [joint_logprob(i, table) for i in ids]


def score_item(handle: Handle, image: Any, item: Dict[str, Any], rotations: Sequence[int]) -> List[Dict[str, Any]]:
    from paper_v2.option_score import rotate_options
    from scripts.prompts import build_4afc_prompt

    rows = []
    for r in rotations:
        options = rotate_options(item["options"], r)
        prompt = item.get("prompt") or build_4afc_prompt(options, condition="video_only")
        start, before = time.time(), handle.forwards
        joint = score_options(handle, encode(handle, image, prompt), options)
        p = softmax(joint)
        best = unique_argmax(joint)
        rows.append({"item_id": item["item_id"], "rotation": int(r), "options": options, "label": item["label"],
                     "status": "ok", "joint_logprob": [round(v, 4) for v in joint],
                     "p_options": [float(v) for v in p], "p_target": float(p[options.index(item["label"])]),
                     "correct": best is not None and options[best] == item["label"],
                     "forwards": handle.forwards - before, "seconds": round(time.time() - start, 3)})
    return rows


def run(model_dir: Path, items_path: Path, out: Path, *, rotations: Sequence[int], dtype: str,
        device: Optional[str] = None) -> Dict[str, Any]:
    from PIL import Image

    handle = load(model_dir, dtype=dtype, device=device)
    items = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]
    meta = {"runner_sha256": _frozen.sha256(Path(__file__)), "items_sha256": _frozen.sha256(items_path),
            "prefill": PREFILL, "rotations": list(rotations), "n_items": len(items), **handle.source}
    n_ok = 0
    with out.open("w", encoding="utf-8") as fh:
        for item in items:
            try:
                image = Image.open(item["image"]).convert("RGB")
                rows = score_item(handle, image, item, rotations)
                n_ok += 1
            except Exception as exc:  # recorded, never silently dropped
                rows = [{"item_id": item.get("item_id"), "status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}]
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    meta["n_items_ok"] = n_ok
    meta["forwards"] = handle.forwards
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="local folder with the weights")
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rotations", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    meta = run(args.model, args.items, args.out, rotations=args.rotations, dtype=args.dtype, device=args.device)
    print(json.dumps({k: meta[k] for k in ("n_items", "n_items_ok", "forwards", "architecture")}))


if __name__ == "__main__":
    main()
