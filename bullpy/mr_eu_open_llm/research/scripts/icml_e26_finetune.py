#!/usr/bin/env python
"""Exploratory E26 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 131).

Does CEA register cue use that fine-tuning puts into a VLM, and does it carry from avatars to photographs?
Qwen3-VL-4B (A10's panel weights, the generic runner) is fine-tuned with LoRA on half the basic configurations'
A4 renders under three label schemes (half the observers' answers; the same answers shuffled across
configurations; the answers with twelve facial-action families moved by a fixed derangement), then scores the
other half's E25 photographs and A4 renders. The target is the other half of the observers. Nothing here writes
into an A4, A10 or E25 output, and no locked number changes.

    # Mac: the training and scoring manifests, from A4's and E25's manifests and the Snoek data
    python research/scripts/icml_e26_finetune.py manifest
    # cluster, CPU, the study's environment (slurm_jobs/icml_e26_render.sh): the permuted-cue renders
    python research/scripts/icml_e26_finetune.py render --shard 0 --n_shards 16
    # cluster, GPU (slurm_jobs/icml_e26_train.sh, slurm_jobs/icml_e26_score.sh)
    python research/scripts/icml_e26_finetune.py train --condition human
    python research/scripts/icml_e26_finetune.py score --condition human --carrier photo --shard 0 --n_shards 2
    # Mac, once every planned cell is pulled
    python research/scripts/icml_e26_finetune.py analyse
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_photoreal as e25  # noqa: E402

DECISION = "DECISIONS 2026-12-25, exploratory E26 (decisions table row 131)"
OUT_DIR = Path(os.environ.get("E26_OUT", str(ROOT / "results/icml_e26")))  # renders, adapters, cells: never committed
# (E26_OUT points a smoke test elsewhere, so its adapter can never be taken for a real one)
TRAIN_MANIFEST = ROOT / "research/reproduction/icml_e26_train.csv"
EVAL_MANIFEST = ROOT / "research/reproduction/icml_e26_eval.csv"
SUMMARY = ROOT / "research/reproduction/icml_e26_finetune.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A4_RENDERS = ROOT / "results/a4/renders"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"

MODEL = "qwen3vl_4b"
DATASETS = ("basic_WC", "basic_EA")
CONDITIONS = ("human", "shuffled", "permuted")
CARRIERS = ("photo", "avatar")
SIGMA = {"AU01": "AU12", "AU02": "AU15", "AU04": "AU26", "AU05": "AU17", "AU06": "AU09", "AU09": "AU01",
         "AU12": "AU20", "AU15": "AU04", "AU17": "AU25", "AU20": "AU02", "AU25": "AU05", "AU26": "AU06"}
TRAIN = {"epochs": 4, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lr": 1e-4, "warmup_share": 0.03,
         "effective_batch": 16, "seed": 20261226, "max_grad_norm": 1.0,
         "target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"}
SEED = 20261226


def hash_key(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def half(dataset: str, cfg: str) -> str:
    return "A" if int(hash_key("e26-cfg", dataset, cfg), 16) % 2 == 0 else "B"


def observer_half(dataset: str, sub: str) -> str:
    return "S1" if int(hash_key("e26-sub", dataset, sub), 16) % 2 == 0 else "S2"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def permuted_config(au_json: Mapping[str, float]) -> Dict[str, float]:
    """The configuration with the twelve MagicFace families moved by SIGMA: a moved family's amplitude is its
    larger side, set on every column of the family it moves to; the other thirteen families keep their columns."""
    import human_au_effects as hae

    amp = e25.family_amplitudes(au_json)
    out = {c: float(v) for c, v in au_json.items() if c[:4] not in SIGMA}
    for source, dest in SIGMA.items():
        a = amp.get(source, 0.0)
        if a > 0:
            for column in hae.AU_COLS:
                if column[:4] == dest:
                    out[column] = float(a)
    return dict(sorted(out.items()))


def sigma_columns(H12: np.ndarray) -> np.ndarray:
    """S2's matrix with family j's effects moved to column sigma(j): what a model trained on permuted cues shows."""
    out = np.zeros_like(H12)
    for j, f in enumerate(e25.MF_FAMILIES):
        out[:, e25.MF_FAMILIES.index(SIGMA[f])] = H12[:, j]
    return out


# --------------------------------------------------------------------------
# Manifests (Mac)
# --------------------------------------------------------------------------


def train_rows(a4_rows: Sequence[Mapping[str, Any]], frames: Mapping[str, Any]) -> List[Dict[str, Any]]:
    import a4_stimuli
    from scripts import a4_design as d

    labels = list(d.HUMAN_LABELS["basic"])
    out = []
    for ds in DATASETS:
        frame, label_col = frames[ds]
        s1 = frame[[observer_half(ds, s) == "S1" for s in frame["sub"]]]
        counts = {cfg: g[label_col].value_counts().to_dict() for cfg, g in s1.groupby("cfg")}
        rows = sorted((r for r in a4_rows if r["set"] == "main" and r["dataset"] == ds and half(ds, r["cfg"]) == "A"),
                      key=lambda r: r["cfg"])
        rows = [r for r in rows if r["cfg"] in counts]
        vectors = [[int(counts[r["cfg"]].get(lab, 0)) for lab in labels] for r in rows]
        order = np.random.default_rng([SEED, DATASETS.index(ds)]).permutation(len(rows))
        for k, r in enumerate(rows):
            perm = permuted_config(json.loads(r["au_json"]))
            out.append({"dataset": ds, "cfg": r["cfg"], "stim_id": r["stim_id"], "identity": r["identity"],
                        "seed": int(r["seed"]), "gender": r["gender"], "au_json": r["au_json"],
                        "perm_au_json": json.dumps(perm, sort_keys=True),
                        "perm_stim_id": a4_stimuli.stim_id(r["identity"], int(r["seed"]), perm),
                        "s1_counts": json.dumps(vectors[k]), "shuffled_counts": json.dumps(vectors[order[k]])})
    return out


def eval_rows(a4_rows: Sequence[Mapping[str, Any]], e25_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Half B's basic configurations: their E25 photograph rows and their A4 rows (one row per configuration)."""
    cfg_of = {r["stim_id"]: r["cfg"] for r in a4_rows if r["set"] == "main"}
    out = []
    for r in e25_rows:
        if r["set"] == "main" and r["dataset"] in DATASETS and half(r["dataset"], cfg_of[r["a4_stim_id"]]) == "B":
            out.append({"carrier": "photo", "dataset": r["dataset"], "cfg": cfg_of[r["a4_stim_id"]], "stim_id": r["stim_id"],
                        "gender": r["gender"], "au_json": r["au_json"], "photo": r["photo"]})
    for r in a4_rows:
        if r["set"] == "main" and r["dataset"] in DATASETS and half(r["dataset"], r["cfg"]) == "B":
            out.append({"carrier": "avatar", "dataset": r["dataset"], "cfg": r["cfg"], "stim_id": r["stim_id"],
                        "gender": r["gender"], "au_json": r["au_json"], "photo": ""})
    return out


def write_or_compare(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import pandas as pd

    frame = pd.DataFrame(rows)
    if path.exists():
        on_disk = pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records")
        if on_disk != frame.astype(str).to_dict("records"):
            raise SystemExit(f"{path} differs from the rows the code makes.")
        print(path, "matches the code's rows", sha256(path))
        return
    frame.to_csv(path, index=False)
    print(path, len(frame), sha256(path))


def run_manifest(args: argparse.Namespace) -> None:
    import pandas as pd

    import human_au_effects as hae

    a4_rows = pd.read_csv(A4_MANIFEST, dtype=str, keep_default_na=False).to_dict("records")
    frames, _ = hae.load_zip(SNOEK_ZIP)
    write_or_compare(TRAIN_MANIFEST, train_rows(a4_rows, frames))
    write_or_compare(EVAL_MANIFEST, eval_rows(a4_rows, pd.read_csv(e25.MANIFEST, dtype=str, keep_default_na=False).to_dict("records")))


def read_csv(path: Path) -> List[Dict[str, Any]]:
    import pandas as pd

    return pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records")


# --------------------------------------------------------------------------
# Permuted-cue renders (cluster, CPU)
# --------------------------------------------------------------------------


def render_part(shard: int, n_shards: int) -> Path:
    return OUT_DIR / "renders" / f"perm_job{shard:02d}of{n_shards:02d}.tar"


def run_render(args: argparse.Namespace) -> None:
    """A4's renderer and settings (as a4_stimuli.render_tar), one tar per job, built aside."""
    import render_au_faces as raf
    from PIL import Image

    rows = {r["perm_stim_id"]: r for r in read_csv(TRAIN_MANIFEST)}
    todo = [rows[s] for s in sorted(rows) if int(hash_key("job", s), 16) % args.n_shards == args.shard]
    path = render_part(args.shard, args.n_shards)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(path, "exists")
        return
    partial = path.with_suffix(".partial")
    tick = time.time()
    with tarfile.open(partial, "w:") as tar:
        for r in todo:
            buffer = io.BytesIO()
            Image.fromarray(raf.render_face(json.loads(r["perm_au_json"]), r["identity"], int(r["seed"])), "RGB").save(
                buffer, format="PNG", compress_level=6)
            info = tarfile.TarInfo(f"{r['perm_stim_id']}.png")
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
    os.replace(partial, path)
    print(path, len(todo), "renders", round(time.time() - tick), "s", sha256(path))


class PermRenders(e25.Renders):
    def __init__(self) -> None:
        self.where, self.open = {}, {}
        for path in sorted((OUT_DIR / "renders").glob("perm_job*.tar")):
            with tarfile.open(path, "r:") as tar:
                for m in tar.getmembers():
                    self.where.setdefault(m.name[:-4], path)


# --------------------------------------------------------------------------
# Training (cluster, GPU)
# --------------------------------------------------------------------------


def examples(condition: str) -> List[Tuple[str, np.ndarray]]:
    """(image id, label counts) per half-A configuration for one fine-tune."""
    out = []
    for r in read_csv(TRAIN_MANIFEST):
        counts = np.array(json.loads(r["shuffled_counts" if condition == "shuffled" else "s1_counts"]), float)
        out.append((r["perm_stim_id"] if condition == "permuted" else r["stim_id"], counts))
    return out


def adapter_dir(condition: str) -> Path:
    return OUT_DIR / "adapters" / condition


def load_handle(dtype: str, device: Optional[str]):
    from scripts import a10_run

    return a10_run.load_panel(MODEL, dtype, device, scoring=False)


def training_batch(handle, image: np.ndarray, rotation: int, label: int):
    """A4's prompt for this rotation, the prefill, and the drawn label's option text; loss on the option only."""
    import torch
    from PIL import Image

    from cuealign import hf_runner
    from scripts import a4_design as d
    from scripts.prompts import build_4afc_prompt
    from scripts.vision_gates import append_tokens

    options = d.rotated_options("basic", rotation)
    target = d.OPTIONS["basic"][label]
    inputs = hf_runner.encode(handle, Image.fromarray(image), build_4afc_prompt(list(options), condition="video_only"))
    ids = hf_runner.option_ids(handle.tokenizer, [target])[0]
    full = append_tokens(inputs, handle.prefill_ids + ids)
    labels = torch.full_like(full["input_ids"], -100)
    labels[0, -len(ids):] = full["input_ids"][0, -len(ids):]
    return full, labels


def run_train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    from scripts import a4_design as d
    from scripts import a4_run

    torch.manual_seed(TRAIN["seed"])
    rng = np.random.default_rng([TRAIN["seed"], CONDITIONS.index(args.condition)])
    data = examples(args.condition)
    if args.max_examples:
        data = data[: args.max_examples]
    store = PermRenders() if args.condition == "permuted" else a4_run.RenderStore(A4_RENDERS)
    handle = load_handle(args.dtype, args.device)
    config = LoraConfig(r=TRAIN["lora_rank"], lora_alpha=TRAIN["lora_alpha"], lora_dropout=TRAIN["lora_dropout"],
                        target_modules=TRAIN["target_modules"], bias="none")
    model = get_peft_model(handle.model, config)
    wrapped = [n for n, _ in model.named_modules() if n.endswith("lora_A")]
    if not wrapped or any("visual" in n for n in wrapped):
        raise SystemExit(f"LoRA landed on {len(wrapped)} modules, vision ones included: {wrapped[:3]}")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=TRAIN["lr"])
    steps = TRAIN["epochs"] * len(data) // TRAIN["effective_batch"]
    schedule = get_cosine_schedule_with_warmup(optimizer, int(TRAIN["warmup_share"] * steps), max(steps, 1))
    rotations = list(d.rotations("basic"))
    losses, window, k, tick = [], [], 0, time.time()
    for epoch in range(TRAIN["epochs"]):
        for i in rng.permutation(len(data)):
            image_id, counts = data[i]
            label = int(rng.choice(len(counts), p=counts / counts.sum()))
            full, labels = training_batch(handle, store.image(image_id), int(rng.choice(rotations)), label)
            loss = model(**full, labels=labels).loss
            (loss / TRAIN["effective_batch"]).backward()
            window.append(float(loss))
            k += 1
            if k % TRAIN["effective_batch"] == 0:
                torch.nn.utils.clip_grad_norm_(params, TRAIN["max_grad_norm"])
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(float(np.mean(window)))
                window = []
                if len(losses) % 50 == 0:
                    print(f"epoch {epoch} step {len(losses)}/{steps} loss {np.mean(losses[-50:]):.4f} "
                          f"{(time.time() - tick) / k:.2f} s per example", flush=True)
    out = adapter_dir(args.condition)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    files = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    record = {"decision": DECISION, "condition": args.condition, "model": MODEL, "settings": TRAIN,
              "n_configurations": len(data), "steps": len(losses), "lora_modules": len(wrapped),
              "loss_per_step": [round(v, 5) for v in losses], "adapter_sha256": files, "seconds": round(time.time() - tick),
              "manifest_sha256": sha256(TRAIN_MANIFEST), "source": {k2: v for k2, v in handle.source.items() if k2 != "folder_sha256"}}
    (OUT_DIR / f"train_{args.condition}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("Done:", out, files, flush=True)


# --------------------------------------------------------------------------
# Scoring (cluster, GPU)
# --------------------------------------------------------------------------


def planned_cells(rows: Sequence[Mapping[str, Any]], carrier: str, shard: int, n_shards: int) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for sid in sorted({r["stim_id"] for r in rows if r["carrier"] == carrier}):
        if int(hash_key("score", sid), 16) % n_shards != shard:
            continue
        for rotation in d.rotations("basic"):
            yield {"stim_id": sid, "task": "basic", "rotation": rotation, "readout": "mcq"}


def cells_path(condition: str, carrier: str, shard: int) -> Path:
    return OUT_DIR / "cells" / f"cells_{condition}_{carrier}_{shard}.jsonl"


def run_score(args: argparse.Namespace) -> None:
    from peft import PeftModel

    from scripts import a10_run
    from scripts import a4_run

    rows = read_csv(EVAL_MANIFEST)
    store = e25.Renders() if args.carrier == "photo" else a4_run.RenderStore(A4_RENDERS)
    out = cells_path(args.condition, args.carrier, args.shard)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = a10_run.resume(out, e25.cell_key)
    handle = load_handle(args.dtype, args.device)
    record = json.loads((OUT_DIR / f"train_{args.condition}.json").read_text(encoding="utf-8"))
    folder = adapter_dir(args.condition)
    got = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}
    if got != record["adapter_sha256"]:
        raise SystemExit(f"{folder} is not the adapter the training record names.")
    handle.model = PeftModel.from_pretrained(handle.model, folder).merge_and_unload().eval()
    where = a10_run.cell_context(handle, args.dtype)
    written, tick = 0, time.time()
    with out.open("a", encoding="utf-8") as sink:
        for cell in planned_cells(rows, args.carrier, args.shard, args.n_shards):
            if e25.cell_key(cell) in done:
                continue
            cell.update(model=MODEL, condition=args.condition, carrier=args.carrier, eval_sha256=sha256(EVAL_MANIFEST),
                        adapter_sha256=record["adapter_sha256"], **where)
            sink.write(json.dumps(a10_run.score_render_cell(handle, cell, store.image(cell["stim_id"]), "grey")) + "\n")
            sink.flush()
            written += 1
            if args.max_cells and written >= args.max_cells:
                break
    print(f"Done: {out} {written} cells in {time.time() - tick:.0f} s", flush=True)


# --------------------------------------------------------------------------
# Analysis (Mac)
# --------------------------------------------------------------------------


def s2_target(an, store: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """S2's twelve-family matrix per basic dataset (human_au_effects' steps, own trials, locked ridge), and each
    S2 observer's matrix for the percentiles."""
    import human_au_effects as hae
    import icml_e25_analyse as A

    frames, _ = hae.load_zip(SNOEK_ZIP)
    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    idx = A.family_index(an)
    out = {}
    for ds in DATASETS:
        frame, label_col = frames[ds]
        s2 = frame[[observer_half(ds, s) == "S2" for s in frame["sub"]]]
        lam = an.human_matrix(store, ds)[1]
        _subs, _fitted, own = A.subject_fits(s2, hae.LABEL_ORDER[label_col], label_col, lam)
        obs = own[:, :, fam][:, :, idx]
        out[ds] = {"S2": obs.mean(axis=0), "observers": obs, "n_subjects": int(len(obs)),
                   "locked": A.restrict(an.human_matrix(store, ds)[0], an)}
    return out


def responses(rows: Sequence[Mapping[str, Any]], an) -> Dict[str, np.ndarray]:
    return an.stimulus_responses(rows, "basic")


def design_for(eval_rows_: Sequence[Mapping[str, Any]], carrier: str, ds: str, resp: Mapping[str, np.ndarray], an):
    kept = [r for r in eval_rows_ if r["carrier"] == carrier and r["dataset"] == ds]
    missing = [r["stim_id"] for r in kept if r["stim_id"] not in resp]
    if missing:
        raise SystemExit(f"{carrier} {ds}: {len(missing)} renders have no complete response")
    ids, X, gender = an.design(kept)
    return np.vstack([resp[s] for s in ids]), X, gender, np.array(ids)


def paired(P1, P2, X, gender, groups, lam, H1, H2, an, rng, draws) -> Dict[str, Any]:
    """value(P1 vs H1) - value(P2 vs H2) on the same render draws."""
    import icml_e25_analyse as A

    def value(P, H, i):
        return A.residual12(A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an), H, an)

    everything = np.arange(len(P1))
    point = value(P1, H1, everything) - value(P2, H2, everything)
    diffs = []
    for _ in range(draws):
        i = A.grouped_draw(groups, rng)
        diffs.append(value(P1, H1, i) - (value(P2, H2, i) if P2 is not None else 0.0))
    return {"difference": float(point), "ci": A.interval(np.array(diffs))}


def complete_cells(condition: str, carrier: str, eval_rows_: Sequence[Mapping[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    paths = sorted((OUT_DIR / "cells").glob(f"cells_{condition}_{carrier}_*.jsonl"))
    rows = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    planned = {e25.cell_key(c) for c in planned_cells(eval_rows_, carrier, 0, 1)}
    got = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("condition") != condition or r.get("carrier") != carrier:
            raise SystemExit(f"{condition} {carrier}: a cell is not ok or names another condition or carrier")
        got.setdefault(e25.cell_key(r), r)
    return list(got.values()) if set(got) == planned else None


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_exploratory as ie
    import icml_exploratory_e16_e17 as e1617
    import icml_exploratory_e8_e11 as e811

    an, d = A.frozen()
    store = A.human_store()
    rng = np.random.default_rng(SEED)
    rows_eval = read_csv(EVAL_MANIFEST)
    targets = s2_target(an, store)
    labels = list(d.HUMAN_LABELS["basic"])
    summary: Dict[str, Any] = {"what": "E26: CEA on a VLM fine-tuned to known cue use", "exploratory": True,
                               "defined_in": DECISION, "model": MODEL, "script": ie.rel(Path(__file__)),
                               "script_sha256": ie.sha256(Path(__file__)), "sigma": SIGMA, "train_settings": TRAIN}
    summary["s2"] = {ds: {"n_subjects": t["n_subjects"], "residual_cosine_with_locked": A.residual12(t["S2"], t["locked"], an),
                          "observers_leave_one_out": e811.describe(e811.leave_one_out(t["observers"], an.remove_common, an.cosine))}
                     for ds, t in targets.items()}
    # the untuned model: E25's photograph cells and A10.2 Stage B's A4 cells
    base_photo, _paths = A.e25_cells(MODEL)
    a4_manifest = read_csv(A4_MANIFEST)
    base_avatar = e1617.panel_rows("a4", MODEL, a4_manifest)
    resp: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {"base": {"photo": responses(base_photo, an) if base_photo else {},
                                                                    "avatar": responses(base_avatar, an)}}
    missing = []
    for condition in CONDITIONS:
        for carrier in CARRIERS:
            cells = complete_cells(condition, carrier, rows_eval)
            if cells is None:
                missing.append(f"{condition}/{carrier}")
                continue
            resp.setdefault(condition, {})[carrier] = responses(cells, an)
    summary["missing"] = missing
    estimates: Dict[str, Any] = {}
    readings: Dict[str, Any] = {}
    for carrier in CARRIERS:
        for ds in DATASETS:
            lam = an.human_matrix(store, ds)[1]
            T = {"S2": targets[ds]["S2"], "locked": targets[ds]["locked"], "S2_sigma": sigma_columns(targets[ds]["S2"])}
            design = {}
            for name, block in resp.items():
                if carrier not in block or not block[carrier]:
                    continue
                P, X, gender, groups = design_for(rows_eval, carrier, ds, block[carrier], an)
                design[name] = (P, X, gender, groups)
                entry, _ = A.estimate_multi(P, X, gender, groups, lam, T, labels, an, rng)
                obs = targets[ds]["observers"]
                v = entry["targets"]["S2"]["residual_cea"]
                entry["percentile_of_s2_observers"] = float(np.mean(e811.leave_one_out(obs, an.remove_common, an.cosine) < v))
                estimates.setdefault(name, {}).setdefault(carrier, {})[ds] = entry
            key = f"{carrier}:{ds}"
            if "human" in design and "shuffled" in design:
                P1, X, gender, groups = design["human"]
                readings.setdefault("sensitivity", {})[key] = paired(P1, design["shuffled"][0], X, gender, groups, lam,
                                                                     T["S2"], T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
            if "human" in design and "base" in design:
                P1, X, gender, groups = design["human"]
                readings.setdefault("human_minus_base", {})[key] = paired(P1, design["base"][0], X, gender, groups, lam,
                                                                          T["S2"], T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
            if "permuted" in design:
                P1, X, gender, groups = design["permuted"]
                readings.setdefault("specificity", {})[key] = paired(P1, P1, X, gender, groups, lam, T["S2_sigma"], T["S2"],
                                                                     an, rng, A.BOOTSTRAP_DRAWS)
    summary["estimates"] = estimates
    summary["paired"] = readings
    summary["readings"] = e26_readings(readings)
    for condition in CONDITIONS:
        record = OUT_DIR / f"train_{condition}.json"
        if record.exists():
            r = json.loads(record.read_text(encoding="utf-8"))
            summary.setdefault("training", {})[condition] = {
                "steps": r["steps"], "loss_first_50": float(np.mean(r["loss_per_step"][:50])),
                "loss_last_50": float(np.mean(r["loss_per_step"][-50:])), "adapter_sha256": r["adapter_sha256"]}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def passes(entry: Optional[Mapping[str, Any]]) -> bool:
    return bool(entry and entry["difference"] >= 0.10 and entry["ci"][0] > 0)


def e26_readings(paired_: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Row 131's readings, per basic dataset."""
    out: Dict[str, Any] = {}
    for ds in DATASETS:
        sens = paired_.get("sensitivity", {})
        photo, avatar = sens.get(f"photo:{ds}"), sens.get(f"avatar:{ds}")
        if photo is None or avatar is None:
            r1 = None
        elif passes(photo):
            r1 = "CEA registers cue use trained into a VLM, on photographs it never saw"
        elif passes(avatar):
            r1 = "CEA registers trained cue use on the training carrier; it does not carry to photographs"
        else:
            r1 = "fine-tuning on human answers did not move CEA"
        spec = paired_.get("specificity", {})
        r2 = {c: ("CEA tells which cues were trained, not only how much" if passes(spec.get(f"{c}:{ds}")) else "not shown")
              for c in CARRIERS if f"{c}:{ds}" in spec}
        ratio = (photo["difference"] / avatar["difference"]) if photo and avatar and avatar["difference"] != 0 else None
        out[ds] = {"reading_1": r1, "reading_2": r2, "reading_3_transfer_ratio": ratio}
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("manifest")
    p = sub.add_parser("render")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p = sub.add_parser("train")
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_examples", type=int, default=0, help="smoke tests only")
    p = sub.add_parser("score")
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--carrier", required=True, choices=CARRIERS)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n_shards", type=int, required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, default=0)
    sub.add_parser("analyse")
    args = parser.parse_args(argv)
    if args.step == "analyse":
        run_analyse()
        return
    {"manifest": run_manifest, "render": run_render, "train": run_train, "score": run_score}[args.step](args)


if __name__ == "__main__":
    main()
