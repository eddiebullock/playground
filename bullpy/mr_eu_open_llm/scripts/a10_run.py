"""
Amendment A10: the runners. See research/PREREG_A10_DRAFT.md and its design block.

Scoring is the study's: exact option probabilities after "EMOTION:", one image, the frozen prompt.
Panel models go through the generic runner (cuealign/hf_runner.py); the locked models through
the study's own adapters (scripts/run_stimulus_interventions.load_handle). Cells, partners, faces,
renders and options come from the frozen A3, A4 and A9 code, imported and never edited.

Before the freeze, only steps that score no A10 cell may run:
  equivalence  the generic runner on the first 12 A3 items of a locked model (the study's own copy),
               against its locked cells; one record per model and device, in
               research/reproduction/a10_equivalence (also usable after the freeze, for the GPU)
  pixels       does strip_pixels run, and move the scores, on a panel architecture? (one noise image)
  manifest     the A10.6 prototype manifest (no model); made once and pinned, later runs only compare
  render       the A10.6 prototype renders, into one tar (CPU, no model), with A4's twins compared
After it (each refuses unless --a10_frozen is given and scripts/a10_design.check_frozen passes;
a panel model's step also refuses unless a10_design.check_scoring passes for it on this device):
  stage_a      A3's design on a panel model
  stage_b      A4's or A9's manifest, in the block's sets, on a panel model
  wording      A10.5: A3 on a locked model under wording W1 or W2
  prototypes   A10.6: the prototype renders on a locked or panel model
  classifier   A10.7: LibreFace's expression model on the renders

Steps that read A3's clips (equivalence, stage_a, wording) refuse unless cv2 is 4.11, as for A3.
Every scored cell carries the A10 design hash, its model, device and dtype. Runs resume, and a
shard is chosen by hashing the item or stimulus id, so a failed shard is rerun alone.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import a10_design as a10  # noqa: E402

A3_MANIFEST = Path("data/eu_emotions_full_manifest.json")
A3_LOOKUP = Path("data/eu_emotions_human_entropy.json")
A3_DATA_ROOT = Path("data/eu_emotions")
A3_GEOMETRY = Path("results/stimulus_interventions/geometry.json")
A3_CELLS = "results/face_input_validity/cells_{m}.jsonl"
A4_MANIFEST = Path("results/a4/manifest.csv")
A4_RENDERS = Path("results/a4/renders")
A9_MANIFEST = Path("results/a9/manifest.csv")
A9_RENDERS = Path("results/a9/renders")
MODELS_DIR_ENV = "A10_MODELS_DIR"  # the folder that holds one subfolder per panel model
DECODER_PREFIX = "4.11."  # A3's clips are read with cv2 4.11 (Amendment A1.1); 4.13 returns junk frames
RENDER_RECORD = Path("research/reproduction/a10_renders.json")


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------


def shard_of(key: str, n_shards: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n_shards


def read_cells(path: Path) -> Dict[str, Any]:
    from scripts.face_input_validity import read_cells as frozen

    return frozen(path)


def resume(path: Path, key: Callable[[Mapping[str, Any]], tuple]) -> set:
    """Cut a killed job's partial last line (A3's rule) and return the finished cells' keys."""
    state = read_cells(path)
    if state["n_partial_dropped"]:
        with path.open("r+b") as handle:
            handle.truncate(state["good_bytes"])
    return {key(r) for r in state["rows"]}


def folder_digest(folder_hashes: Mapping[str, str]) -> str:
    """One hash for a weights folder: sha256 of its per-file sha256 table, keys sorted."""
    return hashlib.sha256(json.dumps(dict(folder_hashes), sort_keys=True).encode()).hexdigest()


def panel_folder(model: str, models_dir: Optional[Path] = None) -> Path:
    base = models_dir or Path(os.environ.get(MODELS_DIR_ENV, ""))
    if not str(base):
        raise SystemExit(f"Set {MODELS_DIR_ENV} to the folder holding the panel's weights.")
    return Path(base) / model


def load_panel(model: str, dtype: str, device: Optional[str], *, scoring: bool, models_dir: Optional[Path] = None):
    """The generic runner's handle for a panel model. For scoring, a10.check_scoring refuses unless
    the weights, transformers and torch are the pinned ones and the device is qualified for it."""
    from cuealign import hf_runner

    handle = hf_runner.load(panel_folder(model, models_dir), dtype=dtype, device=device)
    handle.source["weights_sha256"] = folder_digest(handle.source["folder_sha256"])
    if scoring:
        a10.check_scoring(model, handle.source)
    return handle


def require_decoder() -> None:
    """A3's clips must be read with cv2 4.11, as A3's job does (its overlay first on PYTHONPATH)."""
    import cv2

    if not cv2.__version__.startswith(DECODER_PREFIX):
        raise SystemExit(f"cv2 {cv2.__version__} reads A3's clips; A3 used {DECODER_PREFIX}x (Amendment A1.1). "
                         "Put the cv2 4.11 overlay first on PYTHONPATH and run research/scripts/decoder_preflight.py.")


def input_head(handle: Any, n: int = 4) -> List[int]:
    """The first input ids of one encoded prompt: shows whether a model's input starts with one BOS."""
    from cuealign import hf_runner
    from PIL import Image
    from scripts.prompts import build_4afc_prompt

    inputs = hf_runner.encode(handle, Image.new("RGB", (64, 64)), build_4afc_prompt(["A", "B"], condition="video_only"))
    return [int(i) for i in inputs["input_ids"][0][:n].tolist()]


def require_single_bos(handle: Any, head: Sequence[int]) -> None:
    """Refuses an encoded prompt that starts with two BOS tokens (a chat template that adds one, and the
    tokenizer another): the model would be scored on an input it was not trained on."""
    bos = getattr(getattr(handle, "tokenizer", None), "bos_token_id", None)
    if bos is not None and len(head) >= 2 and head[0] == head[1] == bos:
        raise SystemExit(f"The encoded prompt starts with two BOS tokens (id {bos}). Fix the runner before any scoring.")


def cell_context(handle: Any, dtype: str) -> Dict[str, str]:
    """Where a cell was scored, so that CPU and GPU cells cannot mix unseen."""
    return {"device": a10.device_class(str(getattr(handle, "device", "unknown"))), "dtype": dtype}


def generic_score(handle: Any, image: np.ndarray, options: Sequence[str], *, image_free: Optional[str] = None,
                  prompt: Optional[str] = None) -> List[float]:
    """Joint log probabilities of the options after the prefill, through the generic runner.

    image_free: None for the image, "strip_pixels" to drop the pixel inputs as A4 does, or "grey" for
    a mid-grey image of the same size (A10's fallback where strip_pixels cannot run)."""
    from PIL import Image

    from cuealign import hf_runner
    from scripts.prompts import build_4afc_prompt

    if image_free == "grey":
        image = np.full_like(image, 128)
    inputs = hf_runner.encode(handle, Image.fromarray(image), prompt or build_4afc_prompt(list(options), condition="video_only"))
    if image_free == "strip_pixels":
        from scripts.run_stimulus_interventions import PIXEL_KEYS
        from scripts.vision_gates import strip_pixels

        inputs = strip_pixels(inputs, PIXEL_KEYS)
    elif image_free not in (None, "grey"):
        raise ValueError(f"Unknown image-free input {image_free}")
    return hf_runner.score_options(handle, inputs, list(options))


# --------------------------------------------------------------------------
# Stage A and the equivalence check: A3's cells through the generic runner
# --------------------------------------------------------------------------


def a3_inputs(manifest: Path = A3_MANIFEST, lookup: Path = A3_LOOKUP, data_root: Path = A3_DATA_ROOT,
              geometry: Path = A3_GEOMETRY):
    """A3's items, partners and face loader, built by A3's frozen functions."""
    from scripts import face_input_validity as fiv
    from scripts import run_stimulus_interventions as run

    fiv.check_geometry(geometry)
    items = run.load_items(manifest, lookup, data_root)
    by_id = {i["trial_id"]: i for i in items}
    partners = fiv.partners_for(items)
    face = fiv.face_loader(items, json.loads(geometry.read_text(encoding="utf-8"))["items"])
    return sorted(items, key=lambda i: i["trial_id"]), by_id, partners, face


def a3_cell_key(cell: Mapping[str, Any]) -> tuple:
    return (cell["trial_id"], cell["rotation"], cell["condition"])


def stage_a_cells(items: Sequence[Mapping[str, Any]], by_id: Mapping[str, Any], partners: Mapping[str, str],
                  shard: int = 0, n_shards: int = 1) -> Iterator[Dict[str, Any]]:
    """A3's ten cells per item (five rotations, own and swapped face), for one shard."""
    from scripts.face_input_validity import trial_cells

    for item in items:
        if shard_of(item["trial_id"], n_shards) == shard:
            yield from trial_cells(item, by_id[partners[item["trial_id"]]])


def score_a3_cell(handle: Any, cell: Dict[str, Any], face: Callable[[str], Any]) -> Dict[str, Any]:
    """A3's score_cell, with the generic runner in place of the study's adapter."""
    from scripts import stimulus_interventions as si
    from scripts.face_input_validity import correct_from_scores

    start, tick = handle.forwards, time.time()
    try:
        media = face(cell["face_item"])
        scores = generic_score(handle, media.images[0], cell["options"])
        cell.update(status="ok", joint_logprob=[round(v, 4) for v in scores], sent_frame_indices=media.sent_indices)
        cell.update(correct_from_scores(cell["options"], scores, cell["label"]))
    except si.EditFailure as exc:
        cell.update(status="failed", reason=exc.reason)
    cell.update(seconds=round(time.time() - tick, 3), forwards=handle.forwards - start)
    return cell


def compare_to_locked(new: Sequence[Mapping[str, Any]], locked: Mapping[tuple, Mapping[str, Any]],
                      tolerance: float = a10.EQUIVALENCE["tolerance_nats"]) -> Dict[str, Any]:
    """The equivalence rule: the same correct value in every cell, every joint log probability within
    the tolerance of the locked cell. A cell missing on either side fails."""
    gaps, same, missing, worst = [], 0, [], None
    for row in new:
        key = a3_cell_key(row)
        old = locked.get(key)
        if old is None or row.get("status") != "ok" or old.get("status") != "ok":
            missing.append(list(key))
            continue
        if list(row["options"]) != list(old["options"]):
            missing.append(list(key))
            continue
        gap = float(np.max(np.abs(np.asarray(row["joint_logprob"], float) - np.asarray(old["joint_logprob"], float))))
        gaps.append(gap)
        if worst is None or gap > worst[0]:
            worst = (gap, list(key))
        same += int(bool(row["correct"]) == bool(old["correct"]))
    n = len(new)
    passed = bool(n > 0 and not missing and same == n and max(gaps, default=float("inf")) <= tolerance)
    return {"n_cells": n, "n_same_correct": same, "missing_or_unmatched": missing,
            "max_gap_nats": max(gaps, default=None), "median_gap_nats": float(np.median(gaps)) if gaps else None,
            "worst_cell": worst[1] if worst else None, "tolerance_nats": tolerance, "pass": passed}


def run_equivalence(args: argparse.Namespace) -> Dict[str, Any]:
    """Pre-freeze. Reproduces existing A3 cells, so it writes no new model output."""
    from cuealign import hf_runner

    if args.model not in a10.EQUIVALENCE["models"]:
        raise SystemExit(f"The equivalence check runs on {a10.EQUIVALENCE['models']}, not {args.model}.")
    require_decoder()
    a10.check_pins(cluster=True)
    items, by_id, partners, face = a3_inputs()
    chosen = items[: a10.EQUIVALENCE["n_items"]]
    locked = {a3_cell_key(r): r for r in read_cells(Path(A3_CELLS.format(m=args.model)))["rows"]}
    from scripts.evaluate import resolve_model_path  # the study's own copy of the locked model, never another folder

    handle = hf_runner.load(resolve_model_path(args.model), dtype=args.dtype, device=args.device)
    head = input_head(handle)
    require_single_bos(handle, head)
    rows = [score_a3_cell(handle, cell, face) for cell in stage_a_cells(chosen, by_id, partners)]
    record = {"model": args.model, "device": a10.device_class(handle.device), "dtype": args.dtype,
              "design_sha256": a10.design_hash(), "pins_sha256": a10.pins_digest(),
              "a10_run_sha256": a10.file_sha256(ROOT / "scripts" / "a10_run.py"),
              "environment": {k: handle.source[k] for k in ("architecture", "transformers", "torch", "python")},
              "weights_sha256": folder_digest(handle.source["folder_sha256"]),
              "runner_sha256": a10.file_sha256(ROOT / "cuealign" / "hf_runner.py"), "input_head": head,
              "items": [i["trial_id"] for i in chosen], **compare_to_locked(rows, locked)}
    out = ROOT / a10.equivalence_record_name(args.model, handle.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(out, "pass" if record["pass"] else "FAIL", record["max_gap_nats"])
    return record


def v2_choice(record: Mapping[str, Any]) -> Optional[str]:
    """strip_pixels where it runs and moves the option scores; otherwise grey where that runs and moves
    them. None if neither does: the model cannot pass V2 and the freeze waits for an answer."""
    for route in ("strip_pixels", "grey"):
        entry = record.get(route, {})
        if entry.get("runs") and (entry.get("max_change_nats") or 0.0) > 0.0:
            return route
    return None


def run_pixels(args: argparse.Namespace) -> Dict[str, Any]:
    """Pre-freeze. Does strip_pixels run on this architecture? One noise image, no stimulus."""
    from scripts import a4_design as d

    handle = load_panel(args.model, args.dtype, args.device, scoring=False)
    head = input_head(handle)
    require_single_bos(handle, head)  # Pixtral and InternVL have no locked family to compare with
    image = np.random.default_rng(a10.SEED).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    options = d.rotated_options("basic", 0)
    with_image = generic_score(handle, image, options)
    record: Dict[str, Any] = {"model": args.model, "device": a10.device_class(handle.device), "design_sha256": a10.design_hash(),
                              "weights_sha256": handle.source["weights_sha256"], "input_head": head,
                              "environment": {k: handle.source[k] for k in ("architecture", "transformers", "torch", "python")}}
    for route in ("strip_pixels", "grey"):
        try:
            values = generic_score(handle, image, options, image_free=route)
            record[route] = {"runs": True, "max_change_nats": float(np.max(np.abs(np.subtract(values, with_image))))}
        except Exception as exc:  # recorded: the freeze reads it
            record[route] = {"runs": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    record["v2_input"] = v2_choice(record)
    out = ROOT / a10.EQUIVALENCE["records_dir"] / f"pixels_{args.model}_{record['device']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(out, record["v2_input"])
    return record


def run_stage_a(args: argparse.Namespace) -> None:
    digest = a10.check_frozen(args.a10_frozen)
    if args.model not in a10.PANEL_MODELS:
        raise SystemExit(f"Stage A is for panel models, not {args.model}.")
    require_decoder()
    items, by_id, partners, face = a3_inputs()
    out = a10.output_dir("stage_a") / f"cells_{args.model}_{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = resume(out, a3_cell_key)
    handle = load_panel(args.model, args.dtype, args.device, scoring=True)
    where = cell_context(handle, args.dtype)
    started, written = time.time(), 0
    with out.open("a", encoding="utf-8") as sink:
        for cell in stage_a_cells(items, by_id, partners, args.shard, args.n_shards):
            if a3_cell_key(cell) in done:
                continue
            cell.update(model=args.model, design_sha256=digest, **where)
            sink.write(json.dumps(score_a3_cell(handle, cell, face)) + "\n")
            sink.flush()
            written += 1
            if args.max_cells and written >= args.max_cells:
                break
    print("Done:", out, written, round(time.time() - started), "s", digest)


# --------------------------------------------------------------------------
# Stage B: A4's and A9's renders on a panel model
# --------------------------------------------------------------------------


def stage_b_key(cell: Mapping[str, Any]) -> tuple:
    return (cell["stim_id"], cell["task"], cell["rotation"], cell["readout"])


def stage_b_cells(amendment: str, manifest: Sequence[Mapping[str, Any]], shard: int, n_shards: int) -> Iterator[Dict[str, Any]]:
    """A4's or A9's planned cells for one shard, less the readouts A10 leaves out (A4's blind route)."""
    from scripts import a4_run, a9_run

    planned = a4_run.planned_cells if amendment == "a4" else a9_run.planned_cells
    sets = set(a10.STAGE_B["sets"][amendment])
    for cell in planned([r for r in manifest if r["set"] in sets], shard, n_shards):
        if cell["readout"] in a10.STAGE_B["readouts"]:
            yield cell


def score_render_cell(handle: Any, cell: Dict[str, Any], image: np.ndarray, v2_input: str) -> Dict[str, Any]:
    """A4's mcq and image-free cells (a4_run.score) through the generic runner."""
    from scripts import a4_design as d

    start, tick = handle.forwards, time.time()
    options = d.rotated_options(cell["task"], cell["rotation"])
    image_free = v2_input if cell["readout"] == "image_free" else None
    if cell["readout"] not in ("mcq", "image_free"):
        raise ValueError(f"A10 scores no {cell['readout']} readout")
    scores = generic_score(handle, image, options, image_free=image_free)
    cell.update(options=options, joint_logprob=[round(v, 4) for v in scores], status="ok",
                seconds=round(time.time() - tick, 3), forwards=handle.forwards - start)
    return cell


def render_inputs(amendment: str):
    """The manifest rows and render store of A4 or A9, with the manifest's pin checked."""
    import pandas as pd

    from scripts import a4_design, a4_run

    if amendment == "a4":
        a4_design.check_manifest(A4_MANIFEST)
        return pd.read_csv(A4_MANIFEST).to_dict("records"), a4_run.RenderStore(A4_RENDERS)
    from scripts import a9_design

    a9_design.check_manifest(A9_MANIFEST)
    return pd.read_csv(A9_MANIFEST).to_dict("records"), a4_run.RenderStore(A9_RENDERS)


def run_stage_b(args: argparse.Namespace) -> None:
    digest = a10.check_frozen(args.a10_frozen)
    if args.model not in a10.PANEL_MODELS:
        raise SystemExit(f"Stage B is for panel models, not {args.model}.")
    manifest, store = render_inputs(args.amendment)
    out = a10.output_dir(f"stage_b_{args.amendment}") / f"cells_{args.model}_{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = resume(out, stage_b_key)
    handle = load_panel(args.model, args.dtype, args.device, scoring=True)
    v2_input = a10.PANEL[args.model]["v2_input"]
    where = cell_context(handle, args.dtype)
    written = 0
    with out.open("a", encoding="utf-8") as sink:
        for cell in stage_b_cells(args.amendment, manifest, args.shard, args.n_shards):
            if stage_b_key(cell) in done:
                continue
            cell.update(model=args.model, design_sha256=digest, **where)
            sink.write(json.dumps(score_render_cell(handle, cell, store.image(cell["stim_id"]), v2_input)) + "\n")
            sink.flush()
            written += 1
            if args.max_cells and written >= args.max_cells:
                break
    print("Done:", out, written, digest)


# --------------------------------------------------------------------------
# A10.5: A3 under another wording, on a locked model through the study's adapter
# --------------------------------------------------------------------------


@contextlib.contextmanager
def wording_prompt(wording: str) -> Iterator[None]:
    """Swap the prompt builder that A3's frozen score_cell imports at call time.

    The frozen file is not edited. Inside the block, build_4afc_prompt returns the frozen prompt
    with its two instruction lines replaced by the wording, and nothing else changed."""
    import scripts.prompts as prompts

    original = prompts.build_4afc_prompt

    def worded_prompt(options, *, condition: str = "video_only") -> str:
        return a10.worded(original(options, condition=condition), len(options), wording)

    prompts.build_4afc_prompt = worded_prompt
    try:
        yield
    finally:
        prompts.build_4afc_prompt = original


def run_wording(args: argparse.Namespace) -> None:
    from scripts import face_input_validity as fiv
    from scripts import run_stimulus_interventions as run

    digest = a10.check_frozen(args.a10_frozen)
    if args.model not in a10.WORDINGS["models"]:
        raise SystemExit(f"A10.5 runs on {a10.WORDINGS['models']}, not {args.model}.")
    require_decoder()
    items, by_id, partners, face = a3_inputs()
    out = a10.output_dir("wording") / f"cells_{args.model}_{args.wording}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = resume(out, a3_cell_key)
    handle = run.load_handle(args.model, args.dtype)
    where = cell_context(handle, args.dtype)
    with wording_prompt(args.wording), out.open("a", encoding="utf-8") as sink:
        for count, item in enumerate(items):
            for cell in fiv.trial_cells(item, by_id[partners[item["trial_id"]]]):
                if a3_cell_key(cell) in done:
                    continue
                cell.update(model=args.model, wording=args.wording, design_sha256=digest, **where)
                sink.write(json.dumps(fiv.score_cell(handle, cell, face)) + "\n")
            sink.flush()
            print(f"{count + 1}/{len(items)}", flush=True)
    print("Done:", out, digest)


# --------------------------------------------------------------------------
# A10.6: the prototype renders
# --------------------------------------------------------------------------


def prototype_manifest() -> List[Dict[str, Any]]:
    import a4_stimuli
    import render_au_faces as raf

    return a10.prototype_rows(raf.AU_COLS, a4_stimuli.stim_id)


def run_manifest(args: argparse.Namespace) -> Path:
    import pandas as pd

    rows = prototype_manifest()
    out = a10.output_dir("prototypes") / "manifest.csv"
    if out.exists():  # pinned in the block: never rewritten, only compared with the code's rows
        on_disk = pd.read_csv(out, keep_default_na=False).astype(str).to_dict("records")
        if on_disk != pd.DataFrame(rows).astype(str).to_dict("records"):
            raise SystemExit(f"{out} differs from the rows the code makes.")
        print(out, "matches the code's rows", a10.file_sha256(out))
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out, len(rows), a10.file_sha256(out))
    return out


def run_render(args: argparse.Namespace) -> Path:
    """Renders the prototype manifest with A4's renderer and settings, built aside. The tar is moved into
    place only if the renders A4 also made equal A4's pixel for pixel; a rerun checks an existing tar again."""
    import pandas as pd
    import render_au_faces as raf
    from PIL import Image

    a10.check_pins(groups=("a4", "a10"), cluster=True)
    manifest = pd.read_csv(a10.output_dir("prototypes") / "manifest.csv")
    rows = manifest.to_dict("records")
    out = a10.output_dir("prototypes") / "renders.tar"
    if out.exists():
        record = render_record(out, rows)
        print(out, "exists", record["renders_sha256"], "A4 twins equal:", record["a4_twins"]["equal"])
        if not record["a4_twins"]["equal"]:
            raise SystemExit(f"The renders shared with A4 in {out} differ from A4's: the renders are not used.")
        return out
    partial = out.with_suffix(".partial")
    with tarfile.open(partial, "w:") as tar:
        for r in manifest.drop_duplicates("stim_id").sort_values("stim_id").itertuples():
            buffer = io.BytesIO()
            Image.fromarray(raf.render_face(json.loads(r.au_json), r.identity, int(r.seed)), "RGB").save(
                buffer, format="PNG", compress_level=6)  # as a4_stimuli.render_tar
            info = tarfile.TarInfo(f"{r.stim_id}.png")
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
    record = render_record(partial, rows, served=out)
    print(out, record["renders_sha256"], "A4 twins equal:", record["a4_twins"]["equal"])
    if not record["a4_twins"]["equal"]:
        raise SystemExit(f"The renders shared with A4 differ from A4's: {partial} is kept to inspect and is not used.")
    os.replace(partial, out)
    return out


def repo_path(path: Path) -> str:
    """A path as the repository names it, never the machine's (records are committed)."""
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_absolute() and path.is_relative_to(ROOT) else path.as_posix()


def render_record(tar_path: Path, manifest: Sequence[Mapping[str, Any]], served: Optional[Path] = None) -> Dict[str, Any]:
    """The renders' hash, and the renders whose stim_id A4 also rendered, compared pixel for pixel.
    served: where the tar goes once it passes (the record names that path; the bytes are tar_path's)."""
    import pandas as pd

    from scripts import a4_run

    a4_ids = set(pd.read_csv(A4_MANIFEST)["stim_id"])
    twins = sorted({r["stim_id"] for r in manifest} & a4_ids)
    ours, theirs = TarImages(tar_path), a4_run.RenderStore(A4_RENDERS)
    differing = [s for s in twins if not np.array_equal(ours.image(s), theirs.image(s))]
    record = {"renders": repo_path(served or tar_path), "renders_sha256": a10.file_sha256(tar_path),
              "n_renders": len({r["stim_id"] for r in manifest}), "threads": os.environ.get("OMP_NUM_THREADS"),
              "a4_twins": {"stim_ids": twins, "differing": differing, "equal": bool(twins) and not differing}}
    (ROOT / RENDER_RECORD).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / RENDER_RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


class TarImages:
    """Images from one tar of PNGs, read into memory one at a time."""

    def __init__(self, path: Path) -> None:
        self.tar = tarfile.open(path, "r:")

    def image(self, stim_id: str) -> np.ndarray:
        from PIL import Image

        member = self.tar.extractfile(f"{stim_id}.png")
        return np.asarray(Image.open(io.BytesIO(member.read())).convert("RGB"))


def pinned_renders() -> Path:
    """The prototype renders' tar, refused unless it is the one the block pins and the render record
    shows, for those same bytes, the renders A4 also made equal to A4's."""
    path = a10.output_dir("prototypes") / "renders.tar"
    pinned = a10.PROTOTYPES["renders_sha256"]
    if not path.exists() or a10.file_sha256(path) != pinned:
        raise SystemExit(f"{path} is missing or is not the pinned renders.")
    record_path = ROOT / RENDER_RECORD
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    if record.get("renders_sha256") != pinned or record.get("a4_twins", {}).get("equal") is not True:
        raise SystemExit(f"{RENDER_RECORD} does not show the pinned renders' A4 twins equal to A4's: they are not used.")
    return path


def prototype_cells(manifest: Sequence[Mapping[str, Any]]) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for stim in sorted({r["stim_id"] for r in manifest}):
        for rotation in d.rotations(a10.PROTOTYPES["task"]):
            yield {"stim_id": stim, "task": a10.PROTOTYPES["task"], "rotation": rotation, "readout": "mcq"}


def run_prototypes(args: argparse.Namespace) -> None:
    import pandas as pd

    digest = a10.check_frozen(args.a10_frozen)
    manifest = pd.read_csv(a10.output_dir("prototypes") / "manifest.csv").to_dict("records")
    store = TarImages(pinned_renders())
    out = a10.output_dir("prototypes") / f"cells_{args.model}.jsonl"
    done = resume(out, stage_b_key)
    if args.model in a10.LOCKED_MODELS:
        from scripts import a4_run
        from scripts import run_stimulus_interventions as run

        handle = run.load_handle(args.model, args.dtype)
        score = lambda cell, image: a4_run.score(handle, cell, image)  # noqa: E731  A4's own scoring
    elif args.model in a10.PANEL_MODELS:
        handle = load_panel(args.model, args.dtype, args.device, scoring=True)
        score = lambda cell, image: score_render_cell(handle, cell, image, a10.PANEL[args.model]["v2_input"])  # noqa: E731
    else:
        raise SystemExit(f"Unknown model {args.model}.")
    where = cell_context(handle, args.dtype)
    with out.open("a", encoding="utf-8") as sink:
        for cell in prototype_cells(manifest):
            if stage_b_key(cell) in done:
                continue
            cell.update(model=args.model, design_sha256=digest, **where)
            sink.write(json.dumps(score(cell, store.image(cell["stim_id"]))) + "\n")
            sink.flush()
    print("Done:", out, digest)


# --------------------------------------------------------------------------
# A10.7: LibreFace's expression model on the renders
# --------------------------------------------------------------------------


class ExpressionClassifier:
    """LibreFace 0.2.0's expression model, read as eight class scores before its final sigmoid.

    Faces are aligned by the project's LibreFace wrapper, as for A4's V1 detector, then resized
    and normalised as LibreFace's own expression solver does. The upstream constructor asks timm
    for ImageNet weights; every weight is then replaced by the checkpoint (strict load), so they
    are not fetched: timm builds the network without them."""

    def __init__(self, weights: Path, device: str = "cpu") -> None:
        import extract_au_measures as eam
        import timm
        import torch
        from libreface.Facial_Expression_Recognition.models.repvgg import RepVGG
        from torchvision import transforms

        class Opts:
            fm_distillation, dropout, num_labels = True, 0.1, len(a10.CLASSIFIER["classes"])

        create = timm.create_model
        timm.create_model = lambda name, pretrained=False, **kw: create(name, pretrained=False, **kw)
        try:
            model = RepVGG(Opts())
        finally:
            timm.create_model = create
        state = torch.load(weights / a10.CLASSIFIER["weights"], map_location=device, weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        self.model = model.to(device).eval()
        self.torch, self.device = torch, device
        self.scores: List[Any] = []
        self.model.classifier[-1].register_forward_hook(lambda _m, inputs, _o: self.scores.append(inputs[0].detach()))
        self.prepare = transforms.Compose([transforms.ToTensor(),
                                           transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.aligner = eam.LibreFace(weights, device)

    def classify(self, rgb: np.ndarray) -> Optional[Dict[str, List[float]]]:
        aligned = self.aligner.align(rgb)
        if aligned is None:
            return None
        image = aligned[0].resize((224, 224))  # as solver_inference_image.read_and_transform_image
        self.scores.clear()
        with self.torch.no_grad():
            self.model(self.prepare(image).unsqueeze(0).to(self.device))
        z = self.scores[-1][0].double().cpu().numpy()
        p = np.exp(z - z.max())
        return {"class_scores": [round(float(v), 6) for v in z], "probabilities": (p / p.sum()).tolist()}


def classifier_targets(stores: bool = True) -> Iterator[Tuple[str, str, Any]]:
    """(source, stim_id, store) for every render A10.7 reads: A4's basic main renders, A9's renders, the prototypes.

    stores=False gives the plan alone (store None), for the analysis's completeness check, where no render is read."""
    import pandas as pd

    a4_rows, a4_store = render_inputs("a4")
    for stim in sorted({r["stim_id"] for r in a4_rows if r["set"] == "main" and r["dataset"] in ("basic_WC", "basic_EA")}):
        yield "a4", stim, a4_store if stores else None
    a9_rows, a9_store = render_inputs("a9")
    for stim in sorted({r["stim_id"] for r in a9_rows if r["set"] in ("main", "all_identities")}):
        yield "a9", stim, a9_store if stores else None
    proto = pd.read_csv(a10.output_dir("prototypes") / "manifest.csv").to_dict("records")
    store = TarImages(pinned_renders()) if stores else None
    for stim in sorted({r["stim_id"] for r in proto}):
        yield "prototype", stim, store


def run_classifier(args: argparse.Namespace) -> None:
    digest = a10.check_frozen(args.a10_frozen)
    weights_file = args.weights / a10.CLASSIFIER["weights"]
    if a10.file_sha256(weights_file) != a10.CLASSIFIER["weights_sha256"]:
        raise SystemExit(f"{weights_file} is not the pinned classifier checkpoint.")
    classifier = ExpressionClassifier(args.weights, args.device)
    out = a10.output_dir("classifier") / f"scores_{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = resume(out, lambda r: (r["source"], r["stim_id"]))
    with out.open("a", encoding="utf-8") as sink:
        for source, stim, store in classifier_targets():
            if shard_of(stim, args.n_shards) != args.shard or (source, stim) in done:
                continue
            result = classifier.classify(store.image(stim))
            row = {"source": source, "stim_id": stim, "face_found": result is not None, "design_sha256": digest,
                   **(result or {})}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    print("Done:", out, digest)


# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)

    def common(p, *, model=True, shards=False, frozen=True):
        if model:
            p.add_argument("--model", required=True)
        p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
        p.add_argument("--device", default=None)
        if shards:
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--n_shards", type=int, default=1)
            p.add_argument("--max_cells", type=int, help="Timing smoke: stop after this many new cells.")
        if frozen:
            p.add_argument("--a10_frozen", action="store_true", help="Required. Set only after A10 is frozen.")
        return p

    common(sub.add_parser("equivalence"), frozen=False)  # the study's own copy of the locked model, nothing else
    common(sub.add_parser("pixels"), frozen=False)
    sub.add_parser("manifest")
    sub.add_parser("render")
    common(sub.add_parser("stage_a"), shards=True)
    p = common(sub.add_parser("stage_b"), shards=True)
    p.add_argument("--amendment", choices=("a4", "a9"), required=True)
    p = common(sub.add_parser("wording"))
    p.add_argument("--wording", choices=("W1", "W2"), required=True)
    common(sub.add_parser("prototypes"))
    p = common(sub.add_parser("classifier"), model=False, shards=True)
    p.add_argument("--weights", type=Path, required=True, help="LibreFace's weights folder")
    args = parser.parse_args(argv)
    if getattr(args, "shard", 0) is not None and hasattr(args, "n_shards") and not 0 <= args.shard < args.n_shards:
        raise SystemExit("--shard must lie in 0 to n_shards - 1.")
    {"equivalence": run_equivalence, "pixels": run_pixels, "manifest": run_manifest, "render": run_render,
     "stage_a": run_stage_a, "stage_b": run_stage_b, "wording": run_wording, "prototypes": run_prototypes,
     "classifier": run_classifier}[args.step](args)


if __name__ == "__main__":
    main()
