"""
Amendment A10, before the freeze: does Pixtral-12B's tokenizer warning matter for A10's inputs?

transformers warns that the pinned Pixtral tokenizer carries an incorrect pre-tokenizer pattern and
offers fix_mistral_regex=True (DECISIONS row 118). This loads the tokenizer with and without the flag
and compares the token ids of every string the generic runner tokenizes in A10: the chat-template text
of every prompt (every A3 option set, under the frozen instruction and both A10.5 wordings, and every
rotation of A4's and A9's option sets), the answer prefill, and each option as " <label>". It records
the two pre-tokenizer patterns, so that the flag is shown to change the tokenizer, and any string whose
ids differ. Runs on the cluster, where A3's inputs and the weights are; no model weights are loaded.

    A10_MODELS_DIR=<folder> python research/scripts/a10_tokenizer_check.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "pixtral_12b"
RECORD = ROOT / "research" / "reproduction" / "a10_equivalence" / f"tokenizer_{MODEL}.json"


def main() -> dict:
    from transformers import AutoProcessor, AutoTokenizer, __version__ as tf_version

    from cuealign import hf_runner
    from scripts import a10_design as a10, a10_run as ar, a4_design as d
    from scripts.prompts import build_4afc_prompt

    folder = Path(os.environ["A10_MODELS_DIR"]) / MODEL
    plain = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    fixed = AutoTokenizer.from_pretrained(folder, local_files_only=True, fix_mistral_regex=True)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)

    option_sets = set()
    items, by_id, partners, _ = ar.a3_inputs()
    for cell in ar.stage_a_cells(items, by_id, partners):
        option_sets.add(("a3", tuple(cell["options"])))
    for task in d.OPTIONS:
        for rotation in d.rotations(task):
            option_sets.add((task, tuple(d.rotated_options(task, rotation))))
    prompts = []
    for kind, options in sorted(option_sets):
        prompt = build_4afc_prompt(list(options), condition="video_only")
        prompts.append(prompt)
        if kind == "a3":
            prompts += [a10.worded(prompt, len(options), w) for w in ("W1", "W2")]
    labels = sorted({o for _, options in option_sets for o in options})
    strings = [hf_runner.chat_text(processor, p) for p in prompts] + [hf_runner.PREFILL] + [f" {o}" for o in labels]

    def ids(tok, s):
        return tok(s, add_special_tokens=False).input_ids

    def pattern(tok):
        return json.loads(tok.backend_tokenizer.to_str())["pre_tokenizer"]

    differing = [s for s in strings if ids(plain, s) != ids(fixed, s)]
    processor_same = all(ids(processor.tokenizer, s) == ids(plain, s) for s in strings)
    record = {"model": MODEL, "design_sha256": a10.design_hash(), "transformers": tf_version,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "n_option_sets": len(option_sets), "n_prompts": len(prompts), "n_labels": len(labels),
              "n_strings": len(strings), "flag_changes_pattern": pattern(plain) != pattern(fixed),
              "processor_tokenizer_equals_autotokenizer": processor_same,
              "n_strings_differing": len(differing), "differing": [s[-120:] for s in differing[:20]],
              "made_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    record["immaterial"] = record["flag_changes_pattern"] and processor_same and not differing
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(RECORD.relative_to(ROOT), "immaterial:", record["immaterial"], "differing:", len(differing), "of", len(strings))
    return record


if __name__ == "__main__":
    main()
