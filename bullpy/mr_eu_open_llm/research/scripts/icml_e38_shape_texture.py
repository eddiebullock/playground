#!/usr/bin/env python
"""Exploratory E38 for the ICML 2027 version (DECISIONS 2026-12-26, written from 03:30 UTC; decisions table row 142).

A second test bed where nothing is built into the design: public ImageNet classifiers whose cue use others measured
(shape bias on cue-conflict images, Geirhos et al. 2019), against model-vs-human's human trials (Geirhos et al. 2021).
On natural images shape and texture name the same object; on cue-conflict images they name different ones; on edge and
silhouette images texture is removed. Do behavioural metrics against people rank the classifiers as their shape bias
does, on each kind of image, and how many cue-conflict images does a natural set need before they do?

    python research/scripts/icml_e38_shape_texture.py prepare --mvh <model-vs-human checkout>   # images, trials, indices
    python research/scripts/icml_e38_shape_texture.py infer --model resnet50_IN                  # CPU, float32
    python research/scripts/icml_e38_shape_texture.py analyse
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DECISION = "DECISIONS 2026-12-26 (written from 03:30 UTC), exploratory E38 (decisions table row 142)"
WORK = Path(os.environ.get("E38_WORK", str(ROOT / "results/icml_e38")))   # images, trials, answers: never committed
INPUTS = ROOT / "research/reproduction/icml_e38_inputs.json"
CATEGORIES = ROOT / "research/reproduction/icml_e38_categories.json"
SUMMARY = ROOT / "research/reproduction/icml_e38_shape_texture.json"
RELEASE = "https://github.com/bethgelab/model-vs-human/releases/download/v0.1/{}.tar.gz"
SETS = ("colour", "cue-conflict", "edge", "silhouette")
GEIRHOS = "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/"
MODELS: Dict[str, Tuple[str, str, str]] = {
    "resnet50_IN": ("torchvision", "resnet50", "IMAGENET1K_V1"),
    "resnet50_SIN": ("url", "resnet50", GEIRHOS + "6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar"),
    "resnet50_SIN_IN": ("url", "resnet50", GEIRHOS + "60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar"),
    "resnet50_SIN_IN_IN": ("url", "resnet50", GEIRHOS + "60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_finetune_60_epochs_lr_decay_after_30_start_resnet50_train_45_epochs_combined_IN_SF-ca06340c.pth.tar"),
    "alexnet_IN": ("torchvision", "alexnet", "IMAGENET1K_V1"),
    "alexnet_SIN": ("url", "alexnet", GEIRHOS + "0008049cd10f74a944c6d5e90d4639927f8620ae/alexnet_train_60_epochs_lr0.001-b4aa5238.pth.tar"),
    "resnet101_IN": ("torchvision", "resnet101", "IMAGENET1K_V1"),
    "vit_b_16": ("torchvision", "vit_b_16", "IMAGENET1K_V1"),
}
PAIRS: Dict[str, Tuple[str, str]] = {"resnet50": ("resnet50_SIN", "resnet50_IN"), "alexnet": ("alexnet_SIN", "alexnet_IN")}
REFERENCE = ("resnet50_SIN_IN_IN", "resnet50_IN")
METRICS = ("answer_agreement", "observed_consistency", "error_consistency", "accuracy_difference")
MARGINS = {"answer_agreement": 0.05, "observed_consistency": 0.05, "error_consistency": 0.10, "accuracy_difference": 0.10}
READING1_SETS = {"colour": ("colour",), "edge_silhouette": ("edge", "silhouette"), "cue-conflict": ("cue-conflict",)}
DRAWS = 2000
SEED = 20261240
SWEEP_SEED = 20261241
SWEEP_DRAWS = 500
SUBSETS = 200
KS = (0, 10, 20, 40, 80, 160, 320, 640, 1200)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WEIGHT_ENUMS = {"resnet50": "ResNet50_Weights", "resnet101": "ResNet101_Weights", "alexnet": "AlexNet_Weights",
                "vit_b_16": "ViT_B_16_Weights"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


# --------------------------------------------------------------------------
# Image identifiers (pure)
# --------------------------------------------------------------------------


def strip_digits(s: str) -> str:
    return s.rstrip("0123456789")


def image_key(set_name: str, path: str) -> str:
    """The image's identifier, shared by its model file and its human trials, prefixed by its set."""
    base = os.path.basename(path)[:-4]
    if set_name == "colour":
        return f"{set_name}/" + "_".join(base.split("_")[3:])
    return f"{set_name}/" + base.split("_")[-1]


def cues_of(key: str) -> Tuple[str, str]:
    """(shape category, texture category); texture names the shape's category on colour images and is "" where it
    was removed (edge, silhouette)."""
    set_name, ident = key.split("/", 1)
    if set_name == "colour":
        cat = ident.split("_")[1]
        return cat, cat
    if set_name == "cue-conflict":
        shape, texture = ident.split("-")
        return strip_digits(shape), strip_digits(texture)
    return strip_digits(ident), ""


# --------------------------------------------------------------------------
# Metrics against people (pure)
# --------------------------------------------------------------------------


def item_table(model_answer: Mapping[str, str], human: Mapping[str, Sequence[str]], truth: Mapping[str, str],
               keys: Sequence[str]) -> Dict[str, np.ndarray]:
    """Per image: the share of its observers giving the model's answer, the model's correctness, the share of its
    observers who are right, and the share who are right or wrong as the model is."""
    agree, m_ok, h_ok, oc = [], [], [], []
    for k in keys:
        h = np.asarray(human[k])
        a = model_answer[k]
        right = float(a == truth[k])
        share_right = float(np.mean(h == truth[k]))
        agree.append(float(np.mean(h == a)))
        m_ok.append(right)
        h_ok.append(share_right)
        oc.append(share_right if right else 1.0 - share_right)
    return {"agree": np.array(agree), "model_correct": np.array(m_ok), "human_correct": np.array(h_ok), "oc": np.array(oc)}


def metrics_from_means(agree: np.ndarray, oc: np.ndarray, pm: np.ndarray, ph: np.ndarray) -> Dict[str, np.ndarray]:
    """The four metrics from item means (vectorised over draws)."""
    expected = pm * ph + (1 - pm) * (1 - ph)
    with np.errstate(divide="ignore", invalid="ignore"):
        ec = np.where(expected < 1, (oc - expected) / (1 - expected), np.where(oc == 1, 1.0, np.nan))
    return {"answer_agreement": agree, "observed_consistency": oc, "error_consistency": ec,
            "accuracy_difference": np.abs(pm - ph)}


def metrics(table: Mapping[str, np.ndarray], idx: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Point metrics (idx None: every image; idx 1-D: those images) or one value per draw (idx 2-D: draws by images)."""
    def mean(a):
        if idx is None:
            return np.asarray(a.mean())
        return a[idx].mean(axis=-1)
    return metrics_from_means(mean(table["agree"]), mean(table["oc"]), mean(table["model_correct"]), mean(table["human_correct"]))


def closer_to_people(metric: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Positive when model a is closer to people than model b (the accuracy difference is lower-is-closer)."""
    return (b - a) if metric == "accuracy_difference" else (a - b)


def interval(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan"), float("nan")]


def ranking(delta: float, ci: Sequence[float], margin: float) -> str:
    if np.isfinite(delta) and delta > margin and ci[0] > 0:
        return "as_shape_bias"
    if np.isfinite(delta) and delta < -margin and ci[1] < 0:
        return "other_way"
    return "none"


def pair_differences(ta: Mapping[str, np.ndarray], tb: Mapping[str, np.ndarray], draws: np.ndarray,
                     everything: Optional[np.ndarray] = None) -> Dict[str, Dict[str, Any]]:
    """Reading 1's rule for one pair on one set of images (a is the copy expected closer to people)."""
    pa, pb = metrics(ta, everything), metrics(tb, everything)
    da, db = metrics(ta, draws), metrics(tb, draws)
    out = {}
    for m in METRICS:
        delta = float(closer_to_people(m, pa[m], pb[m]))
        ci = interval(closer_to_people(m, da[m], db[m]))
        out[m] = {"delta": delta, "ci": ci, "margin": MARGINS[m], "ranking": ranking(delta, ci, MARGINS[m])}
    return out


def shape_bias(answers: Mapping[str, Sequence[str]]) -> Dict[str, float]:
    """Shape answers / (shape + texture answers) over cue-conflict images whose shape and texture differ; answers maps
    each image to one or more answers (observers pool their trials)."""
    shape = texture = total = 0
    for k, given in answers.items():
        s, t = cues_of(k)
        if s == t:
            continue
        for a in given:
            total += 1
            shape += a == s
            texture += a == t
    return {"shape_bias": shape / (shape + texture) if shape + texture else float("nan"),
            "share_shape": shape / total, "share_texture": texture / total}


def lambda_min(keys: Sequence[str], categories: Sequence[str]) -> float:
    """Smallest eigenvalue of the 2 x 2 correlation between "the shape names c" and "the texture names c", pooled over
    images and categories: 1 - |r|; 0 when the texture code does not vary (as in E37)."""
    cues = [cues_of(k) for k in keys]
    c = np.asarray(categories)
    x = (np.array([s for s, _ in cues])[:, None] == c[None, :]).astype(float).ravel()
    y = (np.array([t for _, t in cues])[:, None] == c[None, :]).astype(float).ravel()
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(max(1.0 - abs(np.corrcoef(x, y)[0, 1]), 0.0))


def per_observer_ec(model_answer: Mapping[str, str], trials: Sequence[Mapping[str, str]], truth: Mapping[str, str]) -> float:
    """The benchmark's version: Cohen's kappa between the model and each observer on that observer's trials, averaged."""
    by_obs: Dict[str, List[Tuple[bool, bool]]] = {}
    for t in trials:
        k = t["key"]
        by_obs.setdefault(t["subj"], []).append((model_answer[k] == truth[k], t["response"] == truth[k]))
    out = []
    for pairs in by_obs.values():
        a = np.array(pairs, float)
        pm, ph = a[:, 0].mean(), a[:, 1].mean()
        obs = float(np.mean(a[:, 0] == a[:, 1]))
        exp = pm * ph + (1 - pm) * (1 - ph)
        out.append(1.0 if obs == 1 else (obs - exp) / (1 - exp))
    return float(np.mean(out))


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).correlation)


# --------------------------------------------------------------------------
# Prepare (Mac): images, human trials, category indices
# --------------------------------------------------------------------------


def category_indices(mvh: Path) -> Dict[str, List[int]]:
    """The benchmark's ImageNet index lists for its 16 categories, read (not run) from its source."""
    src = (mvh / "modelvshuman/helper/human_categories.py").read_text(encoding="utf-8")
    out: Dict[str, List[int]] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith("_indices") and isinstance(node.value, ast.List):
                out[name[: -len("_indices")]] = [int(v) for v in ast.literal_eval(node.value)]
    return dict(sorted(out.items()))


def run_prepare(args: argparse.Namespace) -> None:
    mvh = Path(args.mvh)
    data = WORK / "data"
    record: Dict[str, Any] = {"defined_in": DECISION, "release": RELEASE, "archives": {}, "human_trials": {}, "images": {}}
    try:
        record["model_vs_human_commit"] = subprocess.run(["git", "-C", str(mvh), "rev-parse", "HEAD"], capture_output=True,
                                                         text=True, check=True).stdout.strip()
    except Exception:
        record["model_vs_human_commit"] = None
    for s in SETS:
        tgz = data / "tar" / f"{s}.tar.gz"
        if not tgz.exists():
            tgz.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(RELEASE.format(s), tgz)
        record["archives"][s] = sha256(tgz)
        if not (data / "img" / s).exists():
            (data / "img").mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz) as t:
                names = t.getnames()
                if any(n.startswith("/") or ".." in Path(n).parts for n in names):
                    raise SystemExit(f"{tgz}: an archive path leaves the folder")
                t.extractall(data / "img")
        record["images"][s] = len(model_images(s))
        dest = data / "human" / s
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(glob.glob(str(mvh / "raw-data" / s / "*.csv"))):
            shutil.copy2(f, dest / os.path.basename(f))
            record["human_trials"][f"{s}/{os.path.basename(f)}"] = sha256(dest / os.path.basename(f))
    cats = category_indices(mvh)
    if len(cats) != 16:
        raise SystemExit(f"expected 16 categories, read {len(cats)}")
    CATEGORIES.write_text(json.dumps({"source": "model-vs-human (Geirhos et al. 2021), modelvshuman/helper/human_categories.py, "
                                                "MIT licence; the ImageNet indices of each of the 16 categories",
                                      "commit": record["model_vs_human_commit"], "indices": cats}, indent=1) + "\n",
                          encoding="utf-8")
    INPUTS.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(INPUTS, sha256(INPUTS))
    print(CATEGORIES, sha256(CATEGORIES))


def model_images(set_name: str) -> List[Path]:
    return sorted(Path(p) for p in glob.glob(str(WORK / "data/img" / set_name / "**/*.png"), recursive=True))


def human_trials(set_name: str) -> List[Dict[str, str]]:
    import csv

    out = []
    for f in sorted(glob.glob(str(WORK / "data/human" / set_name / "*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.append({"subj": f"{set_name}/{r['subj']}", "key": image_key(set_name, r["imagename"]),
                            "response": r["object_response"], "category": r["category"]})
    return out


# --------------------------------------------------------------------------
# Infer (CPU, float32)
# --------------------------------------------------------------------------


def clean_state_dict(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Geirhos et al.'s checkpoints wrap the model (ResNet) or its features (AlexNet) in DataParallel."""
    return {k.replace("module.", "").replace(".module", ""): v for k, v in state.items()}


def load_model(name: str):
    import torch
    import torchvision

    kind, arch, where = MODELS[name]
    if kind == "torchvision":
        weights = getattr(torchvision.models, WEIGHT_ENUMS[arch])[where]
        model = getattr(torchvision.models, arch)(weights=weights)
        path = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(weights.url)
    else:
        model = getattr(torchvision.models, arch)(weights=None)
        path = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(where)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(where, str(path))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(clean_state_dict(checkpoint.get("state_dict", checkpoint)))
    return model.eval(), path


def run_infer(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cats = json.loads(CATEGORIES.read_text(encoding="utf-8"))["indices"]
    order = sorted(cats)
    model, ckpt = load_model(args.model)
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    out: Dict[str, Any] = {"model": args.model, "spec": list(MODELS[args.model]), "checkpoint_sha256": sha256(ckpt),
                           "torch": torch.__version__, "device": "cpu", "dtype": "float32", "categories": order, "sets": {}}
    for s in SETS:
        paths = model_images(s)
        probs: Dict[str, List[float]] = {}
        for i in range(0, len(paths), args.batch):
            chunk = paths[i:i + args.batch]
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
                             for p in chunk])
            with torch.no_grad():
                p = torch.softmax(model((x - mean) / std), dim=1).numpy().astype(np.float64)
            for path, row in zip(chunk, p):
                probs[image_key(s, str(path))] = [round(float(np.mean(row[cats[c]])), 10) for c in order]
        out["sets"][s] = probs
        print(args.model, s, len(probs), flush=True)
    dest = WORK / "answers" / f"{args.model}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(dest, sha256(dest))


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def load_answers() -> Tuple[Dict[str, Dict[str, str]], Dict[str, str]]:
    answers, hashes = {}, {}
    for m in MODELS:
        path = WORK / "answers" / f"{m}.json"
        if not path.exists():
            raise SystemExit(f"no answers for {m}: run infer first")
        got = json.loads(path.read_text(encoding="utf-8"))
        order = got["categories"]
        answers[m] = {k: order[int(np.argmax(p))] for s in SETS for k, p in got["sets"][s].items()}
        hashes[m] = sha256(path)
    return answers, hashes


def subsets(colour: Sequence[str], conflict: Sequence[str], rng: np.random.Generator) -> Iterator[Tuple[int, int, List[str]]]:
    for k in KS:
        n = 1 if k in (0, len(conflict)) else SUBSETS
        for j in range(n):
            pick = rng.choice(len(conflict), size=k, replace=False) if 0 < k < len(conflict) else np.arange(k)
            yield k, j, list(colour) + [conflict[i] for i in sorted(pick)]


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    cats = sorted(json.loads(CATEGORIES.read_text(encoding="utf-8"))["indices"])
    answers, hashes = load_answers()
    trials = {s: human_trials(s) for s in SETS}
    human: Dict[str, List[str]] = {}
    truth: Dict[str, str] = {}
    for s in SETS:
        for t in trials[s]:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    keys = {s: sorted({t["key"] for t in trials[s]}) for s in SETS}
    for s in SETS:
        missing = [k for k in keys[s] if any(k not in answers[m] for m in MODELS)]
        if missing:
            raise SystemExit(f"{s}: {len(missing)} images have no model answer")
    summary: Dict[str, Any] = {"what": "E38: shape and texture in ImageNet classifiers, against model-vs-human's human trials",
                               "exploratory": True, "defined_in": DECISION, "script": rel(Path(__file__)),
                               "script_sha256": sha256(Path(__file__)), "inputs_sha256": sha256(INPUTS),
                               "categories_sha256": sha256(CATEGORIES), "answers_sha256": hashes,
                               "pairs": {k: list(v) for k, v in PAIRS.items()}, "reference": list(REFERENCE),
                               "margins": MARGINS, "draws": DRAWS, "seeds": {"reading_1": SEED, "sweep": SWEEP_SEED},
                               "n_images": {s: len(keys[s]) for s in SETS},
                               "n_observers": {s: len({t["subj"] for t in trials[s]}) for s in SETS}}
    conflict_keys = [k for k in keys["cue-conflict"] if cues_of(k)[0] != cues_of(k)[1]]
    summary["lambda_min"] = {"colour": lambda_min(keys["colour"], cats), "cue-conflict": lambda_min(conflict_keys, cats)}
    # cue use: shape bias
    summary["shape_bias"] = {"people": shape_bias({k: human[k] for k in keys["cue-conflict"]}),
                             **{m: shape_bias({k: [answers[m][k]] for k in keys["cue-conflict"]}) for m in MODELS}}
    # every model's metrics on every set
    sets = {name: [k for s in members for k in keys[s]] for name, members in READING1_SETS.items()}
    tables = {m: {name: item_table(answers[m], human, truth, ks) for name, ks in sets.items()} for m in MODELS}
    summary["people_accuracy"] = {name: float(np.mean([np.mean(np.asarray(human[k]) == truth[k]) for k in ks]))
                                  for name, ks in sets.items()}
    summary["models"] = {}
    for m in MODELS:
        block = {}
        for name, ks in sets.items():
            point = {k: float(v) for k, v in metrics(tables[m][name]).items()}
            point["model_accuracy"] = float(tables[m][name]["model_correct"].mean())
            point["error_consistency_per_observer"] = per_observer_ec(
                answers[m], [t for s in READING1_SETS[name] for t in trials[s]], truth)
            block[name] = point
        summary["models"][m] = block
    # Reading 1
    rng = np.random.default_rng(SEED)
    reading1: Dict[str, Any] = {}
    for name, ks in sets.items():
        draws = rng.integers(0, len(ks), size=(DRAWS, len(ks)))
        for pair, (a, b) in list(PAIRS.items()) + [("reference", REFERENCE)]:
            reading1.setdefault(pair, {})[name] = pair_differences(tables[a][name], tables[b][name], draws)
    summary["reading_1"] = reading1
    predicted = {"colour": lambda r: r != "as_shape_bias", "cue-conflict": lambda r: r == "as_shape_bias",
                 "edge_silhouette": lambda r: r == "as_shape_bias"}
    check_metrics = {"colour": METRICS, "cue-conflict": METRICS[:3], "edge_silhouette": METRICS[:3]}
    summary["prediction_held"] = {name: {pair: all(predicted[name](reading1[pair][name][m]["ranking"]) for m in check_metrics[name])
                                         for pair in PAIRS} for name in sets}
    # Reading 2: the sweep
    colour, conflict = keys["colour"], conflict_keys
    every = colour + conflict
    sweep_tables = {m: item_table(answers[m], human, truth, every) for m in MODELS}
    position = {k: i for i, k in enumerate(every)}
    srng = np.random.default_rng(SWEEP_SEED)
    by_k: Dict[int, Dict[str, Any]] = {}
    for k, j, chosen in subsets(colour, conflict, srng):
        idx = np.array([position[c] for c in chosen])
        drng = np.random.default_rng([SWEEP_SEED, k, j])
        draws = idx[drng.integers(0, len(idx), size=(SWEEP_DRAWS, len(idx)))]
        entry = by_k.setdefault(k, {"lambda_min": [], "rankings": {}})
        entry["lambda_min"].append(lambda_min(chosen, cats))
        for pair, (a, b) in PAIRS.items():
            got = pair_differences(sweep_tables[a], sweep_tables[b], draws, everything=idx)
            for m in METRICS:
                entry["rankings"].setdefault(pair, {}).setdefault(m, []).append(got[m]["ranking"])
    reading2: Dict[str, Any] = {"by_k": {}, "smallest_k_half_as_shape_bias": {}}
    for k, entry in by_k.items():
        lam = np.array(entry["lambda_min"])
        reading2["by_k"][str(k)] = {
            "n_subsets": int(len(lam)), "lambda_min_mean": float(lam.mean()), "lambda_min_range": [float(lam.min()), float(lam.max())],
            "share": {pair: {m: {"as_shape_bias": float(np.mean([r == "as_shape_bias" for r in rs])),
                                 "other_way": float(np.mean([r == "other_way" for r in rs]))}
                             for m, rs in block.items()} for pair, block in entry["rankings"].items()}}
    for pair in PAIRS:
        for m in METRICS:
            hit = [k for k in KS if reading2["by_k"][str(k)]["share"][pair][m]["as_shape_bias"] >= 0.5]
            reading2["smallest_k_half_as_shape_bias"].setdefault(pair, {})[m] = hit[0] if hit else None
    summary["reading_2"] = reading2
    # Reading 3: across the eight models
    sb = [summary["shape_bias"][m]["shape_bias"] for m in MODELS]
    summary["reading_3"] = {name: {m: spearman(sb, [closer_to_people(m, summary["models"][x][name][m], 0.0) for x in MODELS])
                                   for m in METRICS} for name in sets}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare", "infer", "analyse"))
    p.add_argument("--mvh", default=None, help="a model-vs-human checkout (prepare)")
    p.add_argument("--model", choices=tuple(MODELS), default=None)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args(argv)
    if args.step == "prepare":
        if not args.mvh:
            raise SystemExit("prepare needs --mvh")
        run_prepare(args)
    elif args.step == "infer":
        if not args.model:
            raise SystemExit("infer needs --model")
        run_infer(args)
    else:
        run_analyse()


if __name__ == "__main__":
    main()
