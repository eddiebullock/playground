#!/usr/bin/env python
"""Exploratory E39 for the ICML 2027 version (DECISIONS 2026-12-26, written from 04:30 UTC; decisions table row 143).

model-vs-human's own benchmark aggregate for E38's eight networks. The benchmark averages its human-likeness metrics
over conditions, observers and then 17 datasets with equal weight (12 distortion sets and five that change or remove
texture). Does that aggregate rank the Stylized-ImageNet networks above their ImageNet twins, as their shape bias does?

    python research/scripts/icml_e39_benchmark.py prepare --mvh <model-vs-human checkout>   # 13 further sets
    python research/scripts/icml_e39_benchmark.py infer --model resnet50_IN                  # CPU, float32
    python research/scripts/icml_e39_benchmark.py analyse

The benchmark's code is read, not run: its dataset list and condition exclusions are parsed from its source with ast
and checked against the constants below.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import icml_e38_shape_texture as e38

ROOT = e38.ROOT
DECISION = "DECISIONS 2026-12-26 (written from 04:30 UTC), exploratory E39 (decisions table row 143)"
WORK = e38.WORK
INPUTS = ROOT / "research/reproduction/icml_e39_inputs.json"
SUMMARY = ROOT / "research/reproduction/icml_e39_benchmark.json"
NEW_SETS = ("contrast", "high-pass", "low-pass", "phase-scrambling", "power-equalisation", "false-colour", "rotation",
            "eidolonI", "eidolonII", "eidolonIII", "uniform-noise", "sketch", "stylized")
NOISE12 = ("colour", "contrast", "high-pass", "low-pass", "phase-scrambling", "power-equalisation", "false-colour",
           "rotation", "eidolonI", "eidolonII", "eidolonIII", "uniform-noise")
TEXTURE5 = ("edge", "silhouette", "cue-conflict", "sketch", "stylized")
ALL17 = ("edge", "silhouette", "cue-conflict") + NOISE12 + ("sketch", "stylized")   # the benchmark's DEFAULT_DATASETS
GROUPS = {"all_17": ALL17, "distortion_12": NOISE12, "texture_5": TEXTURE5}
EXCLUDE_CONDITIONS = {
    "colour": ["cr"],
    "contrast": ["c100", "c03", "c01"],
    "high-pass": ["inf", "0.55", "0.45", "0.4"],
    "low-pass": ["0", "15", "40"],
    "phase-scrambling": ["0", "150", "180"],
    "power-equalisation": ["0"],
    "false-colour": ["True"],
    "rotation": ["0"],
    "eidolonI": ["1-10-10", "64-10-10", "128-10-10"],
    "eidolonII": ["1-3-10", "32-3-10", "64-3-10", "128-3-10"],
    "eidolonIII": ["1-0-10", "16-0-10", "32-0-10", "64-0-10", "128-0-10"],
    "uniform-noise": ["0.0", "0.6", "0.9"],
}
PARAMETRIC = set(NOISE12)      # the benchmark scores these per condition; the other five as one condition
METRICS = ("answer_agreement", "observed_consistency", "error_consistency", "accuracy_difference")
DESCRIPTIVE = ("accuracy_difference_squared",)
MARGINS = e38.MARGINS
DRAWS = 2000
SEED = 20261242


# --------------------------------------------------------------------------
# Image identifiers (pure)
# --------------------------------------------------------------------------


def image_key(set_name: str, path: str) -> str:
    """E38's identifiers for its four sets; for sketch and stylized the last part of the file name, as E38 did for
    cue-conflict; for the 11 further distortion sets the file name without the trial number, set code and observer (or
    the networks' "dnn"), as E38 did for colour."""
    if set_name in e38.SETS:
        return e38.image_key(set_name, path)
    base = os.path.basename(path)[:-4]
    parts = base.split("_")
    if set_name in ("sketch", "stylized"):
        return f"{set_name}/" + parts[-1]
    return f"{set_name}/" + "_".join(parts[3:])


def condition_of(set_name: str, row_condition: str) -> Optional[str]:
    """The condition a trial is scored under: its own for the 12 distortion sets, one condition for the other five."""
    return str(row_condition) if set_name in PARAMETRIC else None


def kept(set_name: str, condition: Optional[str]) -> bool:
    return condition is None or condition not in EXCLUDE_CONDITIONS.get(set_name, [])


# --------------------------------------------------------------------------
# The benchmark's metrics, on weighted trials (pure)
# --------------------------------------------------------------------------


def cell_metrics(w: np.ndarray, m_ok: np.ndarray, h_ok: np.ndarray, agree: np.ndarray) -> Dict[str, np.ndarray]:
    """One network against one observer in one condition. w: trial weights, (trials,) or (draws, trials)."""
    w = np.asarray(w, float)
    total = w.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pm = (w * m_ok).sum(axis=-1) / total
        ph = (w * h_ok).sum(axis=-1) / total
        oc = (w * (m_ok == h_ok)).sum(axis=-1) / total
        aa = (w * agree).sum(axis=-1) / total
        expected = pm * ph + (1 - pm) * (1 - ph)
        ec = np.where(oc >= 1.0, 1.0, (oc - expected) / (1 - expected))
    return {"answer_agreement": aa, "observed_consistency": oc, "error_consistency": ec,
            "accuracy_difference": np.abs(pm - ph), "accuracy_difference_squared": (pm - ph) ** 2,
            "model_accuracy": pm, "human_accuracy": ph}


def aggregate_dataset(cells: Mapping[Tuple[str, Optional[str]], Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """The benchmark's averaging within a dataset: over conditions for each observer, then over observers."""
    by_obs: Dict[str, List[Mapping[str, np.ndarray]]] = {}
    for (obs, _cond), vals in cells.items():
        by_obs.setdefault(obs, []).append(vals)
    out = {}
    for name in METRICS + DESCRIPTIVE + ("model_accuracy",):
        per_obs = [np.nanmean(np.stack([v[name] for v in vs]), axis=0) for vs in by_obs.values()]
        out[name] = np.nanmean(np.stack(per_obs), axis=0)
    return out


def aggregate_group(per_dataset: Mapping[str, Mapping[str, np.ndarray]], members: Sequence[str]) -> Dict[str, np.ndarray]:
    """Equal weight per dataset."""
    return {name: np.nanmean(np.stack([per_dataset[d][name] for d in members]), axis=0)
            for name in METRICS + DESCRIPTIVE + ("model_accuracy",)}


# --------------------------------------------------------------------------
# Prepare (Mac): the 13 further sets
# --------------------------------------------------------------------------


def parse_benchmark_constants(mvh: Path) -> Dict[str, Any]:
    """DEFAULT_DATASETS and EXCLUDE_CONDITIONS, read (not run) from the benchmark's source."""
    consts_src = (mvh / "modelvshuman/constants.py").read_text(encoding="utf-8")
    plot_src = (mvh / "modelvshuman/plotting/plot.py").read_text(encoding="utf-8")
    lists: Dict[str, Any] = {}
    for node in ast.walk(ast.parse(consts_src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.List):
                lists[node.targets[0].id] = ast.literal_eval(node.value)
            elif isinstance(node.value, ast.BinOp):   # DEFAULT_DATASETS = [...] + NAME + [...]
                def flat(n):
                    if isinstance(n, ast.BinOp):
                        return flat(n.left) + flat(n.right)
                    if isinstance(n, ast.Name):
                        return list(lists[n.id])
                    return list(ast.literal_eval(n))
                lists[node.targets[0].id] = flat(node.value)
    exclude = None
    for node in ast.walk(ast.parse(plot_src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == "EXCLUDE_CONDITIONS":
            exclude = ast.literal_eval(node.value)
    return {"DEFAULT_DATASETS": lists.get("DEFAULT_DATASETS"),
            "NOISE_GENERALISATION_DATASETS": lists.get("NOISE_GENERALISATION_DATASETS"), "EXCLUDE_CONDITIONS": exclude}


def model_images(set_name: str) -> List[Path]:
    return e38.model_images(set_name)


def human_trials(set_name: str) -> List[Dict[str, Any]]:
    import csv

    out = []
    for f in sorted(glob.glob(str(WORK / "data/human" / set_name / "*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.append({"subj": f"{set_name}/{r['subj']}", "key": image_key(set_name, r["imagename"]),
                            "response": r["object_response"], "category": r["category"],
                            "condition": condition_of(set_name, r["condition"])})
    return out


def check_pairing(set_name: str) -> Dict[str, int]:
    keys = [image_key(set_name, str(p)) for p in model_images(set_name)]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{set_name}: two image files share an identifier")
    have = set(keys)
    trials = human_trials(set_name)
    missing = sorted({t["key"] for t in trials if t["key"] not in have})
    if missing:
        raise SystemExit(f"{set_name}: {len(missing)} trial identifiers find no image, e.g. {missing[:3]}")
    return {"images": len(keys), "trials": len(trials), "observers": len({t["subj"] for t in trials})}


def run_prepare(args: argparse.Namespace) -> None:
    mvh = Path(args.mvh)
    parsed = parse_benchmark_constants(mvh)
    if tuple(parsed["DEFAULT_DATASETS"] or ()) != ALL17:
        raise SystemExit(f"the benchmark's DEFAULT_DATASETS differ: {parsed['DEFAULT_DATASETS']}")
    if tuple(parsed["NOISE_GENERALISATION_DATASETS"] or ()) != NOISE12:
        raise SystemExit("the benchmark's NOISE_GENERALISATION_DATASETS differ")
    if parsed["EXCLUDE_CONDITIONS"] != EXCLUDE_CONDITIONS:
        raise SystemExit(f"the benchmark's EXCLUDE_CONDITIONS differ: {parsed['EXCLUDE_CONDITIONS']}")
    data = WORK / "data"
    record: Dict[str, Any] = {"defined_in": DECISION, "release": e38.RELEASE, "benchmark_constants": parsed,
                              "archives": {}, "human_trials": {}, "pairing": {}}
    try:
        record["model_vs_human_commit"] = subprocess.run(["git", "-C", str(mvh), "rev-parse", "HEAD"], capture_output=True,
                                                         text=True, check=True).stdout.strip()
    except Exception:
        record["model_vs_human_commit"] = None
    for s in NEW_SETS:
        tgz = data / "tar" / f"{s}.tar.gz"
        if not tgz.exists():
            tgz.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(e38.RELEASE.format(s), tgz)
        record["archives"][s] = e38.sha256(tgz)
        if not (data / "img" / s).exists():
            (data / "img").mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz) as t:
                members = t.getmembers()
                if any(m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk() for m in members):
                    raise SystemExit(f"{tgz}: an archive path leaves the folder or is a link")
                t.extractall(data / "img")
        dest = data / "human" / s
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(glob.glob(str(mvh / "raw-data" / s / "*.csv"))):
            shutil.copy2(f, dest / os.path.basename(f))
            record["human_trials"][f"{s}/{os.path.basename(f)}"] = e38.sha256(dest / os.path.basename(f))
    for s in ALL17:
        record["pairing"][s] = check_pairing(s)
    record["e38_inputs_sha256"] = e38.sha256(e38.INPUTS)
    INPUTS.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(INPUTS, e38.sha256(INPUTS))


# --------------------------------------------------------------------------
# Infer (CPU, float32): E38's networks, inference and mapping, on the 13 further sets
# --------------------------------------------------------------------------


def run_infer(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cats = json.loads(e38.CATEGORIES.read_text(encoding="utf-8"))["indices"]
    order = sorted(cats)
    model, ckpt = e38.load_model(args.model)
    mean, std = torch.tensor(e38.MEAN).view(1, 3, 1, 1), torch.tensor(e38.STD).view(1, 3, 1, 1)
    out: Dict[str, Any] = {"model": args.model, "spec": list(e38.MODELS[args.model]), "checkpoint_sha256": e38.sha256(ckpt),
                           "torch": torch.__version__, "device": "cpu", "dtype": "float32", "categories": order, "sets": {}}
    for s in NEW_SETS:
        paths = model_images(s)
        probs: Dict[str, List[float]] = {}
        for i in range(0, len(paths), args.batch):
            chunk = paths[i:i + args.batch]
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
                             for p in chunk])
            if x.shape[-2:] != (224, 224):
                raise SystemExit(f"{s}: an image is {tuple(x.shape[-2:])}, not 224 by 224")
            with torch.no_grad():
                p = torch.softmax(model((x - mean) / std), dim=1).numpy().astype(np.float64)
            for path, row in zip(chunk, p):
                probs[image_key(s, str(path))] = [round(float(np.mean(row[cats[c]])), 10) for c in order]
        out["sets"][s] = probs
        print(args.model, s, len(probs), flush=True)
    dest = WORK / "answers" / f"{args.model}_e39.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(dest, e38.sha256(dest))


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def load_answers() -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    answers: Dict[str, Dict[str, str]] = {}
    hashes: Dict[str, Dict[str, str]] = {}
    for m in e38.MODELS:
        answers[m] = {}
        hashes[m] = {}
        for path, sets in ((WORK / "answers" / f"{m}.json", e38.SETS), (WORK / "answers" / f"{m}_e39.json", NEW_SETS)):
            if not path.exists():
                raise SystemExit(f"no answers at {path}: run infer first")
            got = json.loads(path.read_text(encoding="utf-8"))
            order = got["categories"]
            for s in sets:
                for k, p in got["sets"][s].items():
                    answers[m][k] = order[int(np.argmax(p))]
            hashes[m][path.name] = e38.sha256(path)
    return answers, hashes


def dataset_cells(set_name: str, trials: Sequence[Mapping[str, Any]], answer: Mapping[str, str],
                  image_index: Mapping[str, int], counts: Optional[np.ndarray]) -> Dict[Tuple[str, Optional[str]], Dict[str, np.ndarray]]:
    """Every (observer, condition) cell of one dataset for one network; counts: (draws, images) or None (point)."""
    groups: Dict[Tuple[str, Optional[str]], List[Mapping[str, Any]]] = {}
    for t in trials:
        if kept(set_name, t["condition"]):
            groups.setdefault((t["subj"], t["condition"]), []).append(t)
    cells = {}
    for cell, ts in groups.items():
        m_ok = np.array([answer[t["key"]] == t["category"] for t in ts], float)
        h_ok = np.array([t["response"] == t["category"] for t in ts], float)
        agree = np.array([answer[t["key"]] == t["response"] for t in ts], float)
        idx = np.array([image_index[t["key"]] for t in ts])
        w = np.ones(len(ts)) if counts is None else counts[:, idx]
        cells[cell] = cell_metrics(w, m_ok, h_ok, agree)
    return cells


def closer(metric: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return e38.closer_to_people("accuracy_difference" if metric.startswith("accuracy_difference") else metric, a, b)


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    e38_summary = json.loads(e38.SUMMARY.read_text(encoding="utf-8"))
    answers, hashes = load_answers()
    trials = {s: human_trials(s) for s in ALL17}
    for s in ALL17:
        missing = {t["key"] for t in trials[s] if any(t["key"] not in answers[m] for m in e38.MODELS)}
        if missing:
            raise SystemExit(f"{s}: {len(missing)} images have no network answer")
    images = {s: sorted({t["key"] for t in trials[s]}) for s in ALL17}
    index = {s: {k: i for i, k in enumerate(images[s])} for s in ALL17}
    rng = np.random.default_rng(SEED)
    counts = {}
    for s in ALL17:                       # resample images within each dataset; one set of draws for every network
        n = len(images[s])
        picks = rng.integers(0, n, size=(DRAWS, n))
        c = np.zeros((DRAWS, n))
        np.add.at(c, (np.repeat(np.arange(DRAWS), n), picks.ravel()), 1.0)
        counts[s] = c
    point: Dict[str, Dict[str, Dict[str, float]]] = {}
    drawn: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for m in e38.MODELS:
        point[m], drawn[m] = {}, {}
        for s in ALL17:
            point[m][s] = {k: float(v) for k, v in aggregate_dataset(dataset_cells(s, trials[s], answers[m], index[s], None)).items()}
            drawn[m][s] = aggregate_dataset(dataset_cells(s, trials[s], answers[m], index[s], counts[s]))
    summary: Dict[str, Any] = {
        "what": "E39: model-vs-human's own benchmark aggregate (17 datasets) for E38's eight networks",
        "exploratory": True, "defined_in": DECISION, "script": e38.rel(Path(__file__)),
        "script_sha256": e38.sha256(Path(__file__)), "inputs_sha256": e38.sha256(INPUTS),
        "e38_summary_sha256": e38.sha256(e38.SUMMARY), "answers_sha256": hashes, "margins": MARGINS, "draws": DRAWS,
        "seed": SEED, "groups": {g: list(v) for g, v in GROUPS.items()},
        "n_images": {s: len(images[s]) for s in ALL17},
        "n_observers": {s: len({t["subj"] for t in trials[s]}) for s in ALL17},
        "n_trials_scored": {s: sum(kept(s, t["condition"]) for t in trials[s]) for s in ALL17},
        "shape_bias": {m: e38_summary["shape_bias"][m]["shape_bias"] for m in e38.MODELS},
    }
    summary["per_dataset"] = point
    groups_point = {m: {g: {k: float(v) for k, v in aggregate_group(
        {s: {k2: np.asarray(v2) for k2, v2 in point[m][s].items()} for s in ALL17}, members).items()}
        for g, members in GROUPS.items()} for m in e38.MODELS}
    groups_drawn = {m: {g: aggregate_group(drawn[m], members) for g, members in GROUPS.items()} for m in e38.MODELS}
    summary["aggregate"] = groups_point
    pairs = list(e38.PAIRS.items()) + [("reference", e38.REFERENCE)]

    def rule(pa, pb, da, db, metric):
        delta = float(closer(metric, pa[metric], pb[metric]))
        ci = e38.interval(closer(metric, da[metric], db[metric]))
        margin = MARGINS.get(metric)
        return {"delta": delta, "ci": ci, "margin": margin,
                "ranking": e38.ranking(delta, ci, margin) if margin is not None else None}

    reading: Dict[str, Any] = {}
    for g in GROUPS:
        for pair, (a, b) in pairs:
            reading.setdefault(g, {})[pair] = {
                metric: rule(groups_point[a][g], groups_point[b][g], groups_drawn[a][g], groups_drawn[b][g], metric)
                for metric in METRICS + DESCRIPTIVE}
    summary["reading_1_and_2_groups"] = reading
    summary["reading_2_per_dataset"] = {
        s: {pair: {metric: rule(point[a][s], point[b][s], drawn[a][s], drawn[b][s], metric) for metric in METRICS}
            for pair, (a, b) in pairs} for s in ALL17}
    summary["prediction_held"] = {
        "error_consistency_all_17_not_as_shape_bias": {
            pair: reading["all_17"][pair]["error_consistency"]["ranking"] != "as_shape_bias" for pair in e38.PAIRS},
        "texture_5_answer_agreement_and_observed_consistency_as_shape_bias": {
            pair: all(reading["texture_5"][pair][metric]["ranking"] == "as_shape_bias"
                      for metric in ("answer_agreement", "observed_consistency")) for pair in e38.PAIRS},
    }
    summary["prediction_c_row_149"] = accuracy_channel(point, groups_point)
    summary["prediction_held"]["c_distortion_12_answer_agreement_ranks_as_accuracy"] = \
        summary["prediction_c_row_149"]["held"]
    sb = [summary["shape_bias"][m] for m in e38.MODELS]
    summary["reading_3"] = {g: {metric: e38.spearman(sb, [float(closer(metric, groups_point[x][g][metric], 0.0))
                                                          for x in e38.MODELS])
                                for metric in METRICS + DESCRIPTIVE} for g in GROUPS}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, e38.sha256(output))
    return summary


def accuracy_channel(point: Mapping[str, Mapping[str, Mapping[str, float]]],
                     groups_point: Mapping[str, Mapping[str, Mapping[str, float]]]) -> Dict[str, Any]:
    """Prediction (c), DECISIONS row 149: on the 12 distortion sets, the sign of each stylised pair's difference in
    answer agreement equals the sign of its difference in accuracy, in at least 20 of 24 cells and in both aggregates."""
    cells: Dict[str, Dict[str, Any]] = {}
    for pair, (a, b) in e38.PAIRS.items():
        for s in NOISE12:
            d_aa = point[a][s]["answer_agreement"] - point[b][s]["answer_agreement"]
            d_acc = point[a][s]["model_accuracy"] - point[b][s]["model_accuracy"]
            cells[f"{pair}/{s}"] = {"answer_agreement_difference": float(d_aa), "accuracy_difference": float(d_acc),
                                    "same_sign": bool(np.sign(d_aa) == np.sign(d_acc))}
    agg = {}
    for pair, (a, b) in e38.PAIRS.items():
        d_aa = groups_point[a]["distortion_12"]["answer_agreement"] - groups_point[b]["distortion_12"]["answer_agreement"]
        d_acc = groups_point[a]["distortion_12"]["model_accuracy"] - groups_point[b]["distortion_12"]["model_accuracy"]
        agg[pair] = {"answer_agreement_difference": float(d_aa), "accuracy_difference": float(d_acc),
                     "same_sign": bool(np.sign(d_aa) == np.sign(d_acc))}
    n_same = sum(c["same_sign"] for c in cells.values())
    return {"defined_in": "DECISIONS 2026-12-26 (written from 05:49 UTC), E39 prediction (c) (decisions table row 149)",
            "cells": cells, "aggregates": agg, "n_same_sign": int(n_same), "n_cells": len(cells),
            "held": bool(n_same >= 20 and all(v["same_sign"] for v in agg.values()))}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare", "infer", "analyse"))
    p.add_argument("--mvh", default=None, help="a model-vs-human checkout (prepare)")
    p.add_argument("--model", choices=tuple(e38.MODELS), default=None)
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
