#!/usr/bin/env python
"""Exploratory E25 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 130).

Stage 3 on photographs instead of avatars. The configurations people saw (A4's main set) are rendered on
photographs of real, consenting people (Face Research Lab London Set, CC BY 4.0) by MagicFace, a diffusion
model that edits a face to given action-unit intensities (Apache-2.0). MagicFace controls twelve AUs (DISFA's:
1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26), so each configuration keeps the families among them and drops the
rest; CEA is then computed on those twelve families, for the photographs and, for comparison, for A4's avatar
cells. Nothing here writes into an A4, A9 or A10 output, and no locked number changes.

    # cluster, MagicFace's environment (slurm_jobs/icml_e25_render.sh):
    python research/scripts/icml_e25_photoreal.py identities
    python research/scripts/icml_e25_photoreal.py render --sets validation
    python research/scripts/icml_e25_photoreal.py render --sets main --shard 3 --n_shards 24
    # cluster, the detector's environment (slurm_jobs/icml_e25_detector.sh):
    python research/scripts/icml_e25_photoreal.py detector
    # cluster, the study's environment (slurm_jobs/icml_e25_score.sh), after the definition is committed:
    python research/scripts/icml_e25_photoreal.py score --model gemma4 --shard 0 --n_shards 4
    # Mac, once every planned cell is pulled:
    python research/scripts/icml_e25_photoreal.py analyse

The manifest is made from A4's pinned manifest and is itself a committed record
(research/reproduction/icml_e25_manifest.csv): `manifest` writes it once and later only compares.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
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

DECISION = "DECISIONS 2026-12-25, exploratory E25 (decisions table row 130)"
OUT_DIR = ROOT / "results/icml_e25"                      # renders, cells, detector rows: never committed
MANIFEST = ROOT / "research/reproduction/icml_e25_manifest.csv"
IDENTITY_RECORD = ROOT / "research/reproduction/icml_e25_identities.json"
SUMMARY = ROOT / "research/reproduction/icml_e25_photoreal.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"

# MagicFace's twelve editable AUs, in its own vector order (inference.py, ind_dict), and the study's families.
MF_AUS = ("AU1", "AU2", "AU4", "AU5", "AU6", "AU9", "AU12", "AU15", "AU17", "AU20", "AU25", "AU26")
MF_FAMILIES = ("AU01", "AU02", "AU04", "AU05", "AU06", "AU09", "AU12", "AU15", "AU17", "AU20", "AU25", "AU26")
INTENSITY_PER_AMPLITUDE = 5.0   # MagicFace intensity = 5 x the generator's 0-to-1 amplitude; fixed before any render
STEPS = 50                      # MagicFace's defaults (inference.py): 50 UniPC steps, its guidance, its prompt
PROMPT = "A close up of a person."

# Identities: Face Research Lab London Set, neutral front photographs. Rule fixed before any render: in each
# group, the two lowest face ids aged 18 to 40 with both eyebrows uncovered and no glasses, judged on the
# neutral photograph alone (001, 002, 004, 012 White; 030, 034, 005, 045 East Asian).
LONDON = {"W_F1": "001", "W_F2": "002", "W_M1": "004", "W_M2": "012",
          "EA_F1": "030", "EA_F2": "034", "EA_M1": "005", "EA_M2": "045"}
# A4's avatar identity (and seed) to the photograph that takes its configurations.
A4_TO_PHOTO = {("female_a", 0): "W_F1", ("female_b", 0): "W_F2", ("male_a", 0): "W_M1", ("male_b", 0): "W_M2",
               ("ea_female", 0): "EA_F1", ("ea_female", 1): "EA_F2", ("ea_male", 0): "EA_M1", ("ea_male", 1): "EA_M2"}
# Manifest B's eight further photographs (row 130 addition (p)), for prototypes and neutral faces only.
LONDON_EXTRA = {"W_F3": "007", "W_F4": "009", "W_M3": "017", "W_M4": "018",
                "EA_F3": "087", "EA_F4": "127", "EA_M3": "067", "EA_M4": "119"}
ALL_PHOTOS = {**LONDON, **LONDON_EXTRA}
PHOTO_GENDER = {k: ("F" if "_F" in k else "M") for k in ALL_PHOTOS}
OTHER_PHOTO = {"W_F1": "W_F2", "W_F2": "W_F1", "W_M1": "W_M2", "W_M2": "W_M1",
               "EA_F1": "EA_F2", "EA_F2": "EA_F1", "EA_M1": "EA_M2", "EA_M2": "EA_M1"}
PHOTO_TO_A4 = {v: k for k, v in A4_TO_PHOTO.items()}
MANIFEST_B = ROOT / "research/reproduction/icml_e25_manifest_b.csv"
MANIFEST_AVATAR = ROOT / "research/reproduction/icml_e25_manifest_avatar.csv"
BASIC_DATASETS = ("basic_WC", "basic_EA")
B_PER_DATASET = 100
SEED_SET_REPLICATES = (21, 22)          # two more seeds for 100 renders per basic dataset
NONE_SEED_REPLICATES = tuple(range(11, 18))  # seven more seeds for each render that keeps no family
WORDINGS = ("W1", "W2")

# A10.6's prototypes (human_au_effects.CLASSIC), less the families MagicFace cannot move.
PROTOTYPES = {"anger": ("AU04", "AU05"), "disgust": ("AU09", "AU15"),
              "fear": ("AU01", "AU02", "AU04", "AU05", "AU20", "AU26"), "happy": ("AU06", "AU12"),
              "sadness": ("AU01", "AU04", "AU15"), "surprise": ("AU01", "AU02", "AU05", "AU26")}
PROTOTYPE_DROPPED = {"anger": ("AU07", "AU23"), "disgust": ("AU10", "AU16")}
LADDER_AMPLITUDES = (0.25, 0.5, 1.0)
REPLICATES_PER_DATASET = 50

SCORED_SETS = ("main", "replicate", "prototype", "neutral", "ladder")
B_SETS = ("v3", "seed", "seed_none", "neutral_extra", "prototype_extra")
AVATAR_SETS = ("main_avatar", "prototype_avatar", "neutral_avatar")
AVATAR_RENDERS = OUT_DIR / "avatar_renders"
AVATAR_RECORD = ROOT / "research/reproduction/icml_e25_avatar_renders.json"
VALIDATION_SETS = ("neutral", "prototype", "ladder")


# --------------------------------------------------------------------------
# Manifest (no model)
# --------------------------------------------------------------------------


def hash_key(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def family_amplitudes(au_json: Mapping[str, float]) -> Dict[str, float]:
    """A configuration's amplitude per family: the larger side of a lateral family (MagicFace moves both)."""
    out: Dict[str, float] = {}
    for column, value in au_json.items():
        family = column[:4]
        out[family] = max(out.get(family, 0.0), float(value))
    return out


def kept(families: Mapping[str, float]) -> Dict[str, float]:
    return {f: round(v, 4) for f, v in sorted(families.items()) if f in MF_FAMILIES and v > 0}


def magicface_vector(families: Mapping[str, float]) -> List[float]:
    """MagicFace's 12-vector for the families kept, in its order."""
    return [round(INTENSITY_PER_AMPLITUDE * float(families.get(f, 0.0)), 4) for f in MF_FAMILIES]


def design_json(families: Mapping[str, float]) -> str:
    """The rendered configuration in A4's 33 columns (both sides of a lateral family), for A4's design()."""
    import human_au_effects as hae

    config = {}
    for column in hae.AU_COLS:
        if column[:4] in families:
            config[column] = float(families[column[:4]])
    return json.dumps(dict(sorted(config.items())), sort_keys=True)


def stim_id(photo: str, families: Mapping[str, float], replicate: int = 0) -> str:
    return hash_key("e25", photo, json.dumps(kept(families), sort_keys=True), replicate)[:20]


def render_seed(sid: str) -> int:
    return int(hash_key("seed", sid), 16) % (2 ** 31 - 1)


def row(sid: str, set_name: str, photo: str, families: Mapping[str, float], **extra: Any) -> Dict[str, Any]:
    fam = kept(families)
    return {"stim_id": sid, "set": set_name, "photo": photo, "london_id": ALL_PHOTOS[photo], "gender": PHOTO_GENDER[photo],
            "families": json.dumps(fam, sort_keys=True), "mf_vector": json.dumps(magicface_vector(fam)),
            "au_json": design_json(fam), "seed": render_seed(sid),
            "dataset": extra.get("dataset", ""), "a4_stim_id": extra.get("a4_stim_id", ""),
            "prototype": extra.get("prototype", ""), "ladder_family": extra.get("ladder_family", ""),
            "ladder_amplitude": extra.get("ladder_amplitude", ""), "replicate": int(extra.get("replicate", 0)),
            "n_dropped_families": int(extra.get("n_dropped", 0))}


def manifest_rows(a4_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    main = [r for r in a4_rows if r["set"] == "main"]
    for r in main:
        photo = A4_TO_PHOTO[(r["identity"], int(r["seed"]))]
        fam_all = family_amplitudes(json.loads(r["au_json"]))
        fam = kept(fam_all)
        rows.append(row(stim_id(photo, fam), "main", photo, fam, dataset=r["dataset"], a4_stim_id=r["stim_id"],
                        n_dropped=len([f for f in fam_all if f not in fam])))
    # Replicates: a second render (another diffusion seed) of 50 main configurations per dataset, the first by id.
    for dataset in sorted({r["dataset"] for r in main}):
        picked = sorted((x for x in rows if x["set"] == "main" and x["dataset"] == dataset), key=lambda x: x["stim_id"])
        for x in picked[:REPLICATES_PER_DATASET]:
            fam = json.loads(x["families"])
            rows.append(row(stim_id(x["photo"], fam, 1), "replicate", x["photo"], fam, dataset=dataset,
                            a4_stim_id=x["a4_stim_id"], replicate=1, n_dropped=x["n_dropped_families"]))
    for photo in LONDON:
        rows.append(row(stim_id(photo, {}), "neutral", photo, {}))
        for label, families in sorted(PROTOTYPES.items()):
            fam = {f: 1.0 for f in families}
            rows.append(row(stim_id(photo, fam), "prototype", photo, fam, prototype=label))
        for family in MF_FAMILIES:
            for amplitude in LADDER_AMPLITUDES:
                fam = {family: amplitude}
                rows.append(row(stim_id(photo, fam), "ladder", photo, fam, ladder_family=family, ladder_amplitude=amplitude))
    return rows


def run_manifest(args: argparse.Namespace) -> Path:
    import pandas as pd

    from scripts import a4_design

    a4_design.check_manifest(A4_MANIFEST)
    rows = manifest_rows(pd.read_csv(A4_MANIFEST).to_dict("records"))
    frame = pd.DataFrame(rows)
    if MANIFEST.exists():
        on_disk = pd.read_csv(MANIFEST, keep_default_na=False, dtype=str).to_dict("records")
        if on_disk != frame.astype(str).to_dict("records"):
            raise SystemExit(f"{MANIFEST} differs from the rows the code makes.")
        print(MANIFEST, "matches the code's rows", sha256(MANIFEST))
        return MANIFEST
    frame.to_csv(MANIFEST, index=False)
    print(MANIFEST, len(frame), frame["stim_id"].nunique(), "distinct renders", sha256(MANIFEST))
    return MANIFEST


def manifest_b_rows(main_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Row 130 addition (p): the V3 set, extra seeds, eight more photographs' prototypes and neutral faces."""
    rows: List[Dict[str, Any]] = []
    main = [r for r in main_rows if r["set"] == "main"]
    for dataset in BASIC_DATASETS:
        distinct = {}
        for r in sorted((x for x in main if x["dataset"] == dataset), key=lambda x: x["stim_id"]):
            if json.loads(r["families"]):
                distinct.setdefault(r["stim_id"], r)
        chosen = list(distinct.values())[:B_PER_DATASET]
        for r in chosen:
            fam = json.loads(r["families"])
            other = OTHER_PHOTO[r["photo"]]
            rows.append(row(stim_id(other, fam), "v3", other, fam, dataset=dataset, a4_stim_id=r["a4_stim_id"]))
            for k in SEED_SET_REPLICATES:
                rows.append(row(stim_id(r["photo"], fam, k), "seed", r["photo"], fam, dataset=dataset,
                                a4_stim_id=r["a4_stim_id"], replicate=k))
    for photo in LONDON:
        for k in NONE_SEED_REPLICATES:
            rows.append(row(stim_id(photo, {}, k), "seed_none", photo, {}, replicate=k))
    for photo in LONDON_EXTRA:
        rows.append(row(stim_id(photo, {}), "neutral_extra", photo, {}))
        for label, families in sorted(PROTOTYPES.items()):
            fam = {f: 1.0 for f in families}
            rows.append(row(stim_id(photo, fam), "prototype_extra", photo, fam, prototype=label))
    return rows


def manifest_avatar_rows(main_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Row 130 addition (j), avatar-12: the photograph arm's basic configurations on the A4 avatar of each
    photograph, and A10.6's prototypes restricted to the twelve families with the neutral face, on A10.6's
    eight avatar identities. Ids are A4's (a4_stimuli.stim_id), so a configuration A4 or A10.6 already
    rendered keeps its id (and its pixels: the renderer is deterministic)."""
    import a4_stimuli
    from scripts import a10_design

    assert [tuple(x) for x in a10_design.PROTOTYPES["identities"]] == list(A4_TO_PHOTO)
    rows: List[Dict[str, Any]] = []
    for r in main_rows:
        if r["set"] != "main" or r["dataset"] not in BASIC_DATASETS:
            continue
        identity, seed = PHOTO_TO_A4[r["photo"]]
        config = json.loads(r["au_json"])
        rows.append({"stim_id": a4_stimuli.stim_id(identity, seed, config), "set": "main_avatar", "dataset": r["dataset"],
                     "identity": identity, "seed": int(seed), "gender": r["gender"], "au_json": r["au_json"],
                     "families": r["families"], "photo_stim_id": r["stim_id"], "a4_stim_id": r["a4_stim_id"],
                     "prototype": "", "target": ""})
    for identity, seed in A4_TO_PHOTO:
        gender = "M" if "male" in identity and "female" not in identity else "F"
        for label, families in [*sorted(PROTOTYPES.items()), ("neutral", ())]:
            fam = {f: 1.0 for f in families}
            config = json.loads(design_json(fam))
            rows.append({"stim_id": a4_stimuli.stim_id(identity, seed, config),
                         "set": "prototype_avatar" if families else "neutral_avatar", "dataset": "",
                         "identity": identity, "seed": int(seed), "gender": gender,
                         "au_json": json.dumps(config, sort_keys=True), "families": json.dumps(fam, sort_keys=True),
                         "photo_stim_id": "", "a4_stim_id": "", "prototype": label,
                         "target": a10_design.PROTOTYPES["label_of"].get(label, "None of the above")})
    return rows


def write_or_compare(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    import pandas as pd

    frame = pd.DataFrame(rows)
    if path.exists():
        on_disk = pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records")
        if on_disk != frame.astype(str).to_dict("records"):
            raise SystemExit(f"{path} differs from the rows the code makes.")
        print(path, "matches the code's rows", sha256(path))
        return path
    frame.to_csv(path, index=False)
    print(path, len(frame), frame["stim_id"].nunique(), "distinct renders", sha256(path))
    return path


def run_manifest_extra(args: argparse.Namespace) -> None:
    main_rows = read_manifest()
    write_or_compare(MANIFEST_B, manifest_b_rows(main_rows))
    write_or_compare(MANIFEST_AVATAR, manifest_avatar_rows(main_rows))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path: Path = MANIFEST) -> List[Dict[str, Any]]:
    import pandas as pd

    return pd.read_csv(path, keep_default_na=False).to_dict("records")


def unique_renders(rows: Sequence[Mapping[str, Any]], sets: Sequence[str]) -> List[Mapping[str, Any]]:
    seen, out = set(), []
    for r in sorted(rows, key=lambda x: x["stim_id"]):
        if r["set"] in sets and r["stim_id"] not in seen:
            seen.add(r["stim_id"])
            out.append(r)
    return out


# --------------------------------------------------------------------------
# Identities and renders (cluster, MagicFace's environment)
# --------------------------------------------------------------------------


def ext_dir() -> Path:
    return Path(os.environ.get("E25_EXT", str(Path.home() / "rds/hpc-work/study3/ext")))


def identity_dir() -> Path:
    return OUT_DIR / "identities"


def run_identities(args: argparse.Namespace) -> None:
    """MagicFace's own preprocessing (utils/preprocess.py, utils/retrieve_bg.py, run as shipped, in their folder):
    the 512 crop and the background-and-contour image of each photograph."""
    import zipfile

    code = ext_dir() / "magicface_code" / "utils"
    zip_path = ext_dir() / "london_faces" / "neutral_front.zip"
    out = identity_dir()
    out.mkdir(parents=True, exist_ok=True)
    photos = LONDON_EXTRA if getattr(args, "photos", "main") == "extra" else LONDON
    record: Dict[str, Any] = {"decision": DECISION, "source_zip_sha256": sha256(zip_path), "photos": {}}
    if photos is LONDON_EXTRA:
        record = json.loads(IDENTITY_RECORD.read_text(encoding="utf-8"))  # the main photographs' record, extended
        if record["source_zip_sha256"] != sha256(zip_path):
            raise SystemExit("The photographs' zip is not the one the main identities came from.")
    with zipfile.ZipFile(zip_path) as archive:
        for photo, face_id in photos.items():
            raw = out / f"{photo}_raw.jpg"
            raw.write_bytes(archive.read(f"neutral_front/{face_id}_03.jpg"))
            crop, bg = out / f"{photo}.png", out / f"{photo}_bg.png"
            for script, src, dst in (("preprocess.py", raw, crop), ("retrieve_bg.py", crop, bg)):
                subprocess.run([sys.executable, script, "--img_path", str(src), "--save_path", str(dst)], cwd=code, check=True)
            record["photos"][photo] = {"london_id": face_id, "raw_sha256": sha256(raw), "crop_sha256": sha256(crop),
                                       "bg_sha256": sha256(bg)}
            raw.unlink()
            print(photo, face_id, "done", flush=True)
    IDENTITY_RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(IDENTITY_RECORD)


class MagicFace:
    """MagicFace's inference (inference.py, main) as shipped, loaded once and called per configuration."""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        import torchvision.transforms as transforms
        from diffusers import AutoencoderKL, UniPCMultistepScheduler
        from transformers import CLIPTextModel, CLIPTokenizer

        sys.path.insert(0, str(ext_dir() / "magicface_code"))
        from mgface.pipelines_mgface.pipeline_mgface import MgPipeline
        from mgface.pipelines_mgface.unet_ID_2d_condition import UNetID2DConditionModel
        from mgface.pipelines_mgface.unet_deno_2d_condition import UNetDeno2DConditionModel

        sd, weights = str(ext_dir() / "sd15"), str(ext_dir() / "magicface_weights")
        self.torch, self.device, self.to_tensor = torch, device, transforms.ToTensor()
        vae = AutoencoderKL.from_pretrained(sd, subfolder="vae").to(device)
        text_encoder = CLIPTextModel.from_pretrained(sd, subfolder="text_encoder").to(device)
        tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
        unet_id = UNetID2DConditionModel.from_pretrained(weights, subfolder="ID_enc", use_safetensors=True,
                                                         low_cpu_mem_usage=False, ignore_mismatched_sizes=True)
        unet_deno = UNetDeno2DConditionModel.from_pretrained(weights, subfolder="denoising_unet", use_safetensors=True,
                                                             low_cpu_mem_usage=False, ignore_mismatched_sizes=True)
        for module in (unet_deno, unet_id, vae, text_encoder):
            module.requires_grad_(False)
        self.pipeline = MgPipeline.from_pretrained(sd, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                                                   unet_ID=unet_id, unet_deno=unet_deno, safety_checker=None,
                                                   torch_dtype=torch.float16).to(device)
        self.pipeline.scheduler = UniPCMultistepScheduler.from_config(self.pipeline.scheduler.config)
        self.pipeline.set_progress_bar_config(disable=True)
        ids = tokenizer([PROMPT], max_length=tokenizer.model_max_length, padding="max_length", truncation=True,
                        return_tensors="pt").input_ids
        with torch.no_grad():
            self.prompt_embeds = text_encoder(ids.to(device))[0]
        self.faces: Dict[str, Tuple[Any, Any]] = {}

    def face(self, photo: str):
        from PIL import Image

        if photo not in self.faces:
            src = self.to_tensor(Image.open(identity_dir() / f"{photo}.png")).unsqueeze(0)
            bg = self.to_tensor(Image.open(identity_dir() / f"{photo}_bg.png")).unsqueeze(0)
            self.faces[photo] = (src, bg)
        return self.faces[photo]

    def render(self, photo: str, vector: Sequence[float], seed: int):
        source, bg = self.face(photo)
        generator = self.torch.Generator(device=self.device).manual_seed(int(seed))
        au = self.torch.from_numpy(np.asarray(vector, dtype=np.float64)).unsqueeze(0)
        with self.torch.no_grad():
            return self.pipeline(prompt_embeds=self.prompt_embeds, source=source, bg=bg, au=au,
                                 num_inference_steps=STEPS, generator=generator).images[0]


def part_path(sets: str, shard: int, n_shards: int) -> Path:
    return OUT_DIR / "renders" / f"renders_{sets}_job{shard:02d}of{n_shards:02d}.tar"


def tar_members(path: Path) -> set:
    if not path.exists():
        return set()
    try:
        with tarfile.open(path, "r:") as tar:
            return {m.name[:-4] for m in tar.getmembers()}
    except tarfile.ReadError:
        raise SystemExit(f"{path} is unreadable (a job stopped mid-write?): move it aside and rerun its part.")


def run_render(args: argparse.Namespace) -> None:
    """Renders this job's part of the unique stimuli of the chosen sets into one tar of its own;
    a rerun skips what that tar already holds."""
    named = {"validation": VALIDATION_SETS, "main": ("main", "replicate"), "b": B_SETS}
    sets = named.get(args.sets, tuple(args.sets.split(",")))
    rows = read_manifest()
    if args.sets == "b":  # manifest B, less the renders the main manifest already has (the same pixels)
        in_main = {r["stim_id"] for r in rows}
        rows = [r for r in read_manifest(MANIFEST_B) if r["stim_id"] not in in_main]
    todo = [r for r in unique_renders(rows, sets)
            if int(hash_key("job", r["stim_id"]), 16) % args.n_shards == args.shard]
    path = part_path(args.sets.replace(",", "+"), args.shard, args.n_shards)
    path.parent.mkdir(parents=True, exist_ok=True)
    have = tar_members(path)
    wanted = [r for r in todo if r["stim_id"] not in have]
    print(f"{len(todo)} renders in this part, {len(have)} already done", flush=True)
    if not wanted:
        return
    model, done, tick = MagicFace(), 0, time.time()
    with tarfile.open(path, "a:") as tar:
        for r in wanted:
            image = model.render(r["photo"], json.loads(r["mf_vector"]), int(r["seed"]))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", compress_level=6)
            info = tarfile.TarInfo(f"{r['stim_id']}.png")
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
            done += 1
            if done % 25 == 0:
                print(f"{done} renders, {(time.time() - tick) / done:.2f} s each", flush=True)
    print(f"Done: {done} renders in {time.time() - tick:.0f} s", flush=True)


class Renders:
    """Reads a render from whichever part tar holds it (each render job writes one tar)."""

    def __init__(self, folder: Path = OUT_DIR / "renders") -> None:
        self.where: Dict[str, Path] = {}
        for path in sorted(folder.glob("renders_*.tar")):
            with tarfile.open(path, "r:") as tar:
                for m in tar.getmembers():
                    self.where.setdefault(m.name[:-4], path)
        self.open: Dict[Path, tarfile.TarFile] = {}

    def image(self, sid: str) -> np.ndarray:
        from PIL import Image

        path = self.where[sid]
        if path not in self.open:
            self.open[path] = tarfile.open(path, "r:")
        member = self.open[path].extractfile(f"{sid}.png")
        return np.asarray(Image.open(io.BytesIO(member.read())).convert("RGB"))


def avatar_part(shard: int, n_shards: int) -> Path:
    return AVATAR_RENDERS / f"avatar_job{shard:02d}of{n_shards:02d}.tar"


def run_render_avatar(args: argparse.Namespace) -> None:
    """Avatar-12 (row 130 addition (j)) with A4's renderer and settings (as a4_stimuli.render_tar), one tar per
    job, built aside. Renders whose id A4 or A10.6 also rendered must equal theirs pixel for pixel, or the tar
    is kept aside and not used."""
    import render_au_faces as raf
    from PIL import Image

    rows = unique_renders(read_manifest(MANIFEST_AVATAR), AVATAR_SETS)
    todo = [r for r in rows if int(hash_key("job", r["stim_id"]), 16) % args.n_shards == args.shard]
    path = avatar_part(args.shard, args.n_shards)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(path, "exists")
        return
    partial = path.with_suffix(".partial")
    tick = time.time()
    with tarfile.open(partial, "w:") as tar:
        for r in todo:
            buffer = io.BytesIO()
            Image.fromarray(raf.render_face(json.loads(r["au_json"]), r["identity"], int(r["seed"])), "RGB").save(
                buffer, format="PNG", compress_level=6)
            info = tarfile.TarInfo(f"{r['stim_id']}.png")
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
    twins = avatar_twins(partial, [r["stim_id"] for r in todo])
    record = {"part": path.name, "n_renders": len(todo), "sha256": sha256(partial), "seconds": round(time.time() - tick),
              "threads": os.environ.get("OMP_NUM_THREADS"), **twins}
    (AVATAR_RENDERS / f"record_{args.shard:02d}of{args.n_shards:02d}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("twin_ids", "differing")}), flush=True)
    if twins["differing"]:
        raise SystemExit(f"{len(twins['differing'])} renders differ from A4's or A10.6's: {partial} is not used.")
    os.replace(partial, path)


def avatar_twins(tar_path: Path, ids: Sequence[str]) -> Dict[str, Any]:
    """The renders A4 (main manifest) or A10.6 (prototypes) also made, compared pixel for pixel."""
    import pandas as pd

    from scripts import a4_run
    from scripts import a10_run

    a4_ids = set(pd.read_csv(A4_MANIFEST, dtype=str)["stim_id"]) & set(ids)
    proto_path = ROOT / "results/a10/prototypes/renders.tar"
    proto_ids = set(pd.read_csv(proto_path.parent / "manifest.csv", dtype=str)["stim_id"]) & set(ids) - a4_ids
    ours = a10_run.TarImages(tar_path)
    a4_store = a4_run.RenderStore(ROOT / "results/a4/renders")
    proto_store = a10_run.TarImages(proto_path)
    differing = [s for s in sorted(a4_ids) if not np.array_equal(ours.image(s), a4_store.image(s))]
    differing += [s for s in sorted(proto_ids) if not np.array_equal(ours.image(s), proto_store.image(s))]
    return {"twin_ids": sorted(a4_ids | proto_ids), "n_twins": len(a4_ids | proto_ids), "differing": differing}


# --------------------------------------------------------------------------
# Detector (cluster, the AU tools' environment; no vision-language model)
# --------------------------------------------------------------------------


def run_detector(args: argparse.Namespace) -> None:
    """LibreFace's AU outputs (as A4's gate V1 and E24 use them) and A10.7's expression classifier on every
    distinct E25 render (validation and main sets): one row per render in each output."""
    import csv

    import extract_au_measures as eam
    from scripts import a10_run

    libreface = eam.LibreFace(args.weights, args.device)
    classifier = a10_run.ExpressionClassifier(args.weights, args.device)
    store = Renders()
    rows = unique_renders(read_manifest(), VALIDATION_SETS + ("main", "replicate"))
    out, out_cls = OUT_DIR / "detector_rows.csv", OUT_DIR / "classifier_rows.jsonl"
    names = [f"lf_AU{a:02d}" for a in eam.LF_INTENSITY_AUS] + [f"lfocc_AU{a:02d}" for a in eam.LF_OCCURRENCE_AUS]
    with out.open("w", newline="", encoding="utf-8") as sink, out_cls.open("w", encoding="utf-8") as sink_cls:
        writer = csv.writer(sink)
        writer.writerow(["stim_id", "face_found", *names])
        for r in rows:
            image = store.image(r["stim_id"])
            aligned = libreface.align(image)
            if aligned is None:
                writer.writerow([r["stim_id"], 0, *([""] * len(names))])
            else:
                intensity, presence = libreface.measure(aligned)
                writer.writerow([r["stim_id"], 1, *[round(float(v), 5) for v in (*intensity, *presence)]])
            result = classifier.classify(image)
            sink_cls.write(json.dumps({"stim_id": r["stim_id"], "face_found": result is not None, **(result or {})}) + "\n")
    print(out, sha256(out), out_cls, sha256(out_cls))


def photo_render_rows() -> List[Mapping[str, Any]]:
    """Every distinct photograph render, main manifest and manifest B."""
    rows = list(read_manifest()) + list(read_manifest(MANIFEST_B))
    return unique_renders(rows, sorted({r["set"] for r in rows}))


def run_blendshapes(args: argparse.Namespace) -> None:
    """Row 130 addition (o): MediaPipe FaceLandmarker's 52 blendshape scores on every photograph render, as a
    measure of the edits from a model trained on other data than MagicFace's (no vision-language model)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(args.task)),
                                           output_face_blendshapes=True, num_faces=1,
                                           running_mode=vision.RunningMode.IMAGE)
    store = Renders()
    out = OUT_DIR / "blendshape_rows.jsonl"
    with vision.FaceLandmarker.create_from_options(options) as landmarker, out.open("w", encoding="utf-8") as sink:
        for r in photo_render_rows():
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(store.image(r["stim_id"])))
            result = landmarker.detect(image)
            scores = ({c.category_name: round(float(c.score), 6) for c in result.face_blendshapes[0]}
                      if result.face_blendshapes else {})
            sink.write(json.dumps({"stim_id": r["stim_id"], "face_found": bool(scores), "scores": scores}) + "\n")
    print(out, sha256(out), "task", sha256(Path(args.task)))


def run_identity(args: argparse.Namespace) -> None:
    """Row 130 addition (o): ArcFace similarity (insightface's antelopev2, as MagicFace's preprocessing ships it)
    between each photograph render and the neutral render of its photograph."""
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="antelopev2", root=str(ext_dir() / "magicface_code" / "utils" / "third_party_files"),
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    store = Renders()
    rows = photo_render_rows()

    def embed(sid: str):
        faces = app.get(store.image(sid)[:, :, ::-1].copy())  # insightface takes BGR
        if not faces:
            return None
        face = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        return np.asarray(face.normed_embedding, float)

    neutral = {r["photo"]: r["stim_id"] for r in rows if r["set"] in ("neutral", "neutral_extra")}
    reference = {photo: embed(sid) for photo, sid in neutral.items()}
    out = OUT_DIR / "identity_rows.csv"
    import csv

    with out.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.writer(sink)
        writer.writerow(["stim_id", "photo", "face_found", "similarity_to_neutral"])
        for r in rows:
            e, ref = embed(r["stim_id"]), reference.get(r["photo"])
            ok = e is not None and ref is not None
            writer.writerow([r["stim_id"], r["photo"], int(e is not None), round(float(e @ ref), 6) if ok else ""])
    print(out, sha256(out))


# --------------------------------------------------------------------------
# Scoring (cluster, the study's environment)
# --------------------------------------------------------------------------


def planned_cells(rows: Sequence[Mapping[str, Any]], shard: int, n_shards: int) -> Iterator[Dict[str, Any]]:
    """Each scored stimulus once per task it belongs to, every rotation, A4's mcq readout. Prototypes and
    neutral faces take the basic task (as A10.6); the ladder takes both tasks (as A4's one-AU set)."""
    from scripts import a4_design as d

    tasks: Dict[str, set] = {}
    for r in rows:
        if r["set"] not in SCORED_SETS:
            continue
        if r["set"] in ("main", "replicate"):
            wanted = {d.TASK_OF[r["dataset"]]}
        elif r["set"] == "ladder":
            wanted = set(d.OPTIONS)
        else:
            wanted = {"basic"}
        tasks.setdefault(r["stim_id"], set()).update(wanted)
    for sid in sorted(tasks):
        if int(hash_key("score", sid), 16) % n_shards != shard:
            continue
        for task in sorted(tasks[sid]):
            for rotation in d.rotations(task):
                yield {"stim_id": sid, "task": task, "rotation": rotation, "readout": "mcq"}


def cell_key(cell: Mapping[str, Any]) -> tuple:
    return (cell["stim_id"], cell["task"], cell["rotation"], cell["readout"])


def cells_path(model: str, shard: int) -> Path:
    return OUT_DIR / "cells" / f"cells_{model}_{shard}.jsonl"


def definition_committed() -> str:
    """The commit that defines E25 must be an ancestor of the code being run (checked on the Mac before any
    scoring job is submitted; the cluster copy carries the commit id in E25_DEFINITION_COMMIT)."""
    commit = os.environ.get("E25_DEFINITION_COMMIT", "")
    if not commit:
        raise SystemExit("Set E25_DEFINITION_COMMIT to the commit that defines E25: no model scores a render before it.")
    return commit


def planned_cells_b(main_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]], shard: int,
                    n_shards: int) -> Iterator[Dict[str, Any]]:
    """Manifest B (row 130 addition (p)): its renders the main manifest lacks, A4's basic task and frozen
    wording; then A10.5's W1 and W2 on every photograph prototype and neutral face (main and B)."""
    from scripts import a4_design as d

    in_main = {r["stim_id"] for r in main_rows}
    frozen = sorted({r["stim_id"] for r in b_rows if r["stim_id"] not in in_main})
    worded = sorted({r["stim_id"] for r in [*main_rows, *b_rows]
                     if r["set"] in ("prototype", "neutral", "prototype_extra", "neutral_extra")})
    # the renders that keep no family also occur in the conversational datasets, so their extra seeds take both
    # tasks (for the seed-averaged sensitivity); every other B render takes the basic task
    both = {r["stim_id"] for r in b_rows if r["set"] == "seed_none"}
    for wording, ids in (("frozen", frozen), *((w, worded) for w in WORDINGS)):
        for sid in ids:
            if int(hash_key("score", sid), 16) % n_shards != shard:
                continue
            for task in (sorted(d.OPTIONS) if wording == "frozen" and sid in both else ["basic"]):
                for rotation in d.rotations(task):
                    yield {"stim_id": sid, "task": task, "rotation": rotation, "readout": "mcq", "wording": wording}


def planned_cells_avatar(rows: Sequence[Mapping[str, Any]], shard: int, n_shards: int) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for sid in sorted({r["stim_id"] for r in rows if r["set"] in AVATAR_SETS}):
        if int(hash_key("score", sid), 16) % n_shards != shard:
            continue
        for rotation in d.rotations("basic"):
            yield {"stim_id": sid, "task": "basic", "rotation": rotation, "readout": "mcq", "wording": "frozen"}


def arm_cells_path(model: str, arm: str, shard: int) -> Path:
    return OUT_DIR / "cells" / f"cells_{model}_{arm}_{shard}.jsonl"


class AvatarRenders(Renders):
    def __init__(self) -> None:
        self.where = {}
        for path in sorted(AVATAR_RENDERS.glob("avatar_job*.tar")):
            with tarfile.open(path, "r:") as tar:
                for m in tar.getmembers():
                    self.where.setdefault(m.name[:-4], path)
        self.open = {}


def run_score_arm(args: argparse.Namespace) -> None:
    """The photograph additions (arm b) and avatar-12 (arm avatar), defined in row 130 additions (j) and (p)."""
    import contextlib

    import icml_exploratory_e19_probe as e19
    from scripts import a10_run

    commit = definition_committed()
    manifest = MANIFEST_B if args.arm == "b" else MANIFEST_AVATAR
    manifest_sha = sha256(manifest)
    if args.manifest_sha256 and manifest_sha != args.manifest_sha256:
        raise SystemExit(f"{manifest.name} {manifest_sha} is not the pinned one.")
    if args.arm == "b":
        cells = list(planned_cells_b(read_manifest(), read_manifest(MANIFEST_B), args.shard, args.n_shards))
        store: Renders = Renders()
    else:
        if args.model in e19.LARGE:
            raise SystemExit("Avatar-12 is scored by the eight A10 models only (row 130 addition (j)).")
        cells = list(planned_cells_avatar(read_manifest(MANIFEST_AVATAR), args.shard, args.n_shards))
        store = AvatarRenders()
    out = arm_cells_path(args.model, args.arm, args.shard)
    out.parent.mkdir(parents=True, exist_ok=True)
    key = lambda c: (*cell_key(c), c["wording"])  # noqa: E731
    done = a10_run.resume(out, key)
    handle, score, source = e19.load_scorer(args.model, args.dtype, args.device)
    where = a10_run.cell_context(handle, args.dtype)
    written, tick = 0, time.time()
    with out.open("a", encoding="utf-8") as sink:
        for wording in ("frozen", *WORDINGS):
            todo = [c for c in cells if c["wording"] == wording and key(c) not in done]
            if not todo:
                continue
            with (contextlib.nullcontext() if wording == "frozen" else e19.wording_context(wording)):
                for cell in todo:
                    cell.update(model=args.model, arm=args.arm, definition_commit=commit, manifest_sha256=manifest_sha, **where)
                    sink.write(json.dumps(score(cell, store.image(cell["stim_id"]))) + "\n")
                    sink.flush()
                    written += 1
    print(f"Done: {out} {written} cells in {time.time() - tick:.0f} s", flush=True)


def run_score(args: argparse.Namespace) -> None:
    import icml_exploratory_e19_probe as e19
    from scripts import a10_run

    if getattr(args, "arm", "photo") != "photo":
        return run_score_arm(args)
    commit = definition_committed()
    manifest_sha = sha256(MANIFEST)
    if args.manifest_sha256 and manifest_sha != args.manifest_sha256:
        raise SystemExit(f"Manifest {manifest_sha} is not the pinned one.")
    rows = read_manifest()
    store = Renders()
    out = cells_path(args.model, args.shard)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = a10_run.resume(out, cell_key)
    handle, score, source = e19.load_scorer(args.model, args.dtype, args.device)
    (out.parent / f"source_{args.model}.json").write_text(json.dumps(
        {"model": args.model, "decision": DECISION, "source": {k: v for k, v in source.items() if k != "folder_sha256"},
         "folder_sha256": source.get("folder_sha256")}, indent=1) + "\n", encoding="utf-8")
    where = a10_run.cell_context(handle, args.dtype)
    written, tick = 0, time.time()
    with out.open("a", encoding="utf-8") as sink:
        for cell in planned_cells(rows, args.shard, args.n_shards):
            if cell_key(cell) in done:
                continue
            cell.update(model=args.model, definition_commit=commit, manifest_sha256=manifest_sha, **where)
            sink.write(json.dumps(score(cell, store.image(cell["stim_id"]))) + "\n")
            sink.flush()
            written += 1
            if args.max_cells and written >= args.max_cells:
                break
    print(f"Done: {out} {written} cells in {time.time() - tick:.0f} s", flush=True)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("manifest")
    sub.add_parser("manifest_extra")
    p = sub.add_parser("identities")
    p.add_argument("--photos", default="main", choices=("main", "extra"))
    p = sub.add_parser("render_avatar")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p = sub.add_parser("render")
    p.add_argument("--sets", default="validation", help="validation, main, or a comma list of sets")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p = sub.add_parser("detector")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("blendshapes")
    p.add_argument("--task", type=Path, required=True)
    sub.add_parser("identity")
    p = sub.add_parser("score")
    p.add_argument("--model", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n_shards", type=int, required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, default=0)
    p.add_argument("--manifest_sha256", default="")
    p.add_argument("--arm", default="photo", choices=("photo", "b", "avatar"))
    sub.add_parser("analyse")
    args = parser.parse_args(argv)
    if args.step == "analyse":
        from icml_e25_analyse import run_analyse  # written and committed before any cell is pulled

        run_analyse()
        return
    {"manifest": run_manifest, "manifest_extra": run_manifest_extra, "identities": run_identities, "render": run_render,
     "render_avatar": run_render_avatar, "blendshapes": run_blendshapes, "identity": run_identity,
     "detector": run_detector, "score": run_score}[args.step](args)


if __name__ == "__main__":
    main()
