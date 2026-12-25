"""
Amendment A10, freeze checklist step 5 (runbook step 8): fill the design block's open fields from the
cluster records, restate the block's hash, and list A10's code hashes.

Every value comes from a committed record; nothing is typed by hand. Before anything is written, each
record is checked against the block and against the other records (a pixel record must describe the
weights its download record hashed, every panel model must run in one environment, the renders' A4
twins must be equal). The three steps are separate so that each can be read before the next.

    python research/scripts/a10_fill_block.py check         # every cross-check and the values; writes nothing
    python research/scripts/a10_fill_block.py write         # fills the block; restates its hash in the draft and in scripts/a10_design.py
    python research/scripts/a10_fill_block.py code_hashes   # after write: lists every A10 file under "Code hashes"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import a10_design as a10  # noqa: E402

DRAFT = ROOT / "research" / "PREREG_A10_DRAFT.md"
DESIGN_PY = ROOT / "scripts" / "a10_design.py"
DOWNLOADS = Path("research/reproduction/a10_downloads")
RENDER_RECORD = Path("research/reproduction/a10_renders.json")  # scripts.a10_run.RENDER_RECORD
ENV_NAME = "mr_eu_open_llm"  # ENV_NAME's default in slurm_jobs/a10_cpu.sh and a10_gpu.sh
_SHA = re.compile(r"[0-9a-f]{64}")
_PIN_LINE = re.compile(r'^DESIGN_SHA256 = "([0-9a-f]{64})"$', re.M)


def _read(root: Path, rel: Path) -> Dict[str, Any]:
    path = root / rel
    if not path.exists():
        raise SystemExit(f"{rel} is missing.")
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise SystemExit(f"{what} is not a sha256: {value!r}.")
    return value


def collect(design: Mapping[str, Any], design_sha: str, root: Path = ROOT) -> Tuple[Dict[str, Any], List[str]]:
    """The values to fill, from the records, after every cross-check. Returns (values, notes)."""
    notes: List[str] = []
    panel: Dict[str, Dict[str, Any]] = {}
    environments = set()
    for key, entry in design["panel"].items():
        down = _read(root, DOWNLOADS / f"{key}.json")
        if down.get("model") != key or down.get("repo") != entry["repo"] or down.get("revision") != entry["revision"]:
            raise SystemExit(f"{key}: the download record is for {down.get('repo')}@{down.get('revision')}, "
                             f"not the block's {entry['repo']}@{entry['revision']}.")
        if down.get("design_sha256") != design_sha:
            raise SystemExit(f"{key}: the download record was made under design {down.get('design_sha256')}.")
        if any(name.endswith(".py") for name in down.get("files_sha256", {})):
            raise SystemExit(f"{key}: the download holds Python files.")
        weights = _sha(down.get("weights_sha256"), f"{key} weights_sha256")
        # the CPU record, as the runbook has it; the GPU record where no CPU record exists (the check,
        # whether an image-free input runs and moves the scores, does not depend on the device)
        records = Path(a10.EQUIVALENCE["records_dir"])
        device = "cpu" if (root / records / f"pixels_{key}_cpu.json").exists() else "cuda"
        pix = _read(root, records / f"pixels_{key}_{device}.json")
        if pix.get("model") != key or pix.get("design_sha256") != design_sha:
            raise SystemExit(f"{key}: the pixel record is for {pix.get('model')} under design {pix.get('design_sha256')}.")
        if pix.get("weights_sha256") != weights:
            raise SystemExit(f"{key}: the pixel record loaded weights {pix.get('weights_sha256')}, not the downloaded {weights}.")
        head = pix.get("input_head") or []
        env = pix.get("environment", {})
        for name in ("transformers", "torch", "python"):
            if not env.get(name):
                raise SystemExit(f"{key}: the pixel record has no {name} version.")
        choice = None
        for route in ("strip_pixels", "grey"):  # scripts.a10_run.v2_choice, restated so this file runs without torch
            got = pix.get(route, {})
            if got.get("runs") and (got.get("max_change_nats") or 0.0) > 0.0:
                choice = route
                break
        if choice is None or pix.get("v2_input") != choice:
            raise SystemExit(f"{key}: no image-free input moves the scores (record says {pix.get('v2_input')!r}); "
                             "the model cannot pass V2 and the author decides whether it stays in the panel.")
        environments.add((env["transformers"], env["torch"], env["python"]))
        panel[key] = {"weights_sha256": weights, "transformers": env["transformers"], "torch": env["torch"],
                      "environment": f"conda environment {ENV_NAME} on the cluster, python {env['python']}; "
                                     "the CPU and GPU jobs use the same one",
                      "v2_input": choice}
        notes.append(f"{key}: pixel record on {device}, weights {weights[:12]}, {choice} moves the scores by "
                     f"{pix[choice]['max_change_nats']:.3f} nats, input head {head[:4]}")
    if len(environments) != 1:
        raise SystemExit(f"The panel models ran in more than one environment: {sorted(environments)}.")
    clf = _read(root, DOWNLOADS / "classifier.json")
    if clf.get("file") != design["classifier"]["weights"] or clf.get("drive_id") != design["classifier"]["weights_drive_id"]:
        raise SystemExit("The classifier record is for another file.")
    if clf.get("design_sha256") != design_sha:
        raise SystemExit(f"The classifier record was made under design {clf.get('design_sha256')}.")
    render = _read(root, RENDER_RECORD)
    twins = render.get("a4_twins", {})
    if twins.get("equal") is not True or twins.get("differing"):
        raise SystemExit(f"The renders' A4 twins are not all equal: {twins.get('differing')}.")
    if render.get("threads") != "1":
        raise SystemExit(f"The renders were made on {render.get('threads')} threads, not one.")
    notes.append(f"renders: {render.get('n_renders')} faces, twins {len(twins.get('stim_ids', []))} equal")
    values = {"panel": panel, "classifier": _sha(clf.get("weights_sha256"), "classifier weights_sha256"),
              "renders": _sha(render.get("renders_sha256"), "renders_sha256")}
    return values, notes


def filled(design: Mapping[str, Any], values: Mapping[str, Any]) -> Dict[str, Any]:
    """The block with the open fields set. A field already set must already hold the same value."""
    out = json.loads(json.dumps(design))
    targets = [(out["panel"][k], name, v) for k, entry in values["panel"].items() for name, v in entry.items()]
    targets += [(out["classifier"], "weights_sha256", values["classifier"]),
                (out["prototypes"], "renders_sha256", values["renders"])]
    for where, name, value in targets:
        if where.get(name) not in (None, value):
            raise SystemExit(f"{name} is already set to {where.get(name)!r}, not {value!r}.")
        where[name] = value
    if a10.open_fields(out):
        raise SystemExit("Fields are still open: " + ", ".join(a10.open_fields(out)))
    return out


def write_block(design: Mapping[str, Any], old_sha: str, draft: Path = DRAFT, design_py: Path = DESIGN_PY) -> str:
    """Replaces the block, restates its hash in the draft and in scripts/a10_design.py. Returns the new hash."""
    text = draft.read_text(encoding="utf-8")
    found = a10._BLOCK.search(text)
    if found is None or hashlib.sha256(found.group(1).encode()).hexdigest() != old_sha:
        raise SystemExit("The draft's block is not the one the records were checked against.")
    block = json.dumps(design, indent=1) + "\n"
    new_sha = hashlib.sha256(block.encode("utf-8")).hexdigest()
    text = text[:found.start(1)] + block + text[found.end(1):]
    stated = f"Current `design_sha256` of the block below: `{old_sha}`"
    if text.count(stated) != 1:
        raise SystemExit("The draft does not state the old hash once.")
    text = text.replace(stated, f"Current `design_sha256` of the block below: `{new_sha}`")
    code = design_py.read_text(encoding="utf-8")
    pinned = _PIN_LINE.search(code)
    if pinned is None or pinned.group(1) != old_sha:
        raise SystemExit(f"{design_py.name} does not pin the old hash.")
    draft.write_text(text, encoding="utf-8")
    design_py.write_text(code[:pinned.start(1)] + new_sha + code[pinned.end(1):], encoding="utf-8")
    return new_sha


def write_code_hashes(root: Path = ROOT, draft: Path = DRAFT) -> Dict[str, str]:
    """Lists every A10 file under "Code hashes", path first. Refuses while the block has open fields,
    and if the list already holds a different hash for a file."""
    text = draft.read_text(encoding="utf-8")
    design = json.loads(a10._BLOCK.search(text).group(1))
    if a10.open_fields(design):
        raise SystemExit("The block still has open fields; run write first.")
    stated = a10._STATED.search(text).group(1)
    if hashlib.sha256(a10._BLOCK.search(text).group(1).encode()).hexdigest() != stated:
        raise SystemExit("The draft's stated hash is not its block's.")
    pin = _PIN_LINE.search((root / "scripts" / "a10_design.py").read_text(encoding="utf-8"))
    if pin is None or pin.group(1) != stated:
        raise SystemExit("scripts/a10_design.py does not pin the draft's block.")
    hashes = {name: a10.file_sha256(root / name) for name in a10.A10_FILES}
    found = a10._CODE.search(text)
    if found is None:
        raise SystemExit("The draft has no Code hashes list.")
    listed = a10.listed_hashes(a10._CODE, draft)
    clash = {k: v for k, v in listed.items() if k in hashes and hashes[k] != v}
    if clash:
        raise SystemExit(f"The list already pins other bytes for {sorted(clash)}.")
    body = "".join(f"{name} {digest}\n" for name, digest in hashes.items())
    draft.write_text(text[:found.start(1)] + body + text[found.end(1):], encoding="utf-8")
    return hashes


def current(draft: Path = DRAFT) -> Tuple[Dict[str, Any], str]:
    text = draft.read_text(encoding="utf-8")
    block = a10._BLOCK.search(text).group(1)
    return json.loads(block), hashlib.sha256(block.encode("utf-8")).hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("check", "write", "code_hashes"))
    args = parser.parse_args(argv)
    if args.step == "code_hashes":
        for name, digest in write_code_hashes().items():
            print(name, digest)
        return 0
    design, sha = current()
    values, notes = collect(design, sha)
    new = filled(design, values)
    print("\n".join(notes))
    print("environment:", values["panel"][next(iter(values["panel"]))]["environment"])
    if args.step == "write":
        print("design_sha256:", sha, "->", write_block(new, sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
