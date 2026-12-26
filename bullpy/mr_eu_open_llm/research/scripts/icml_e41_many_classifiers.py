#!/usr/bin/env python
"""Exploratory E41 for the ICML 2027 version (DECISIONS 2026-12-26, written from 05:04 UTC; decisions table row 146).

E38 at scale. E38's eight ImageNet classifiers and 42 further public torchvision classifiers, scored on E38's four
model-vs-human image sets (colour, cue-conflict, edge, silhouette) against the benchmark's human trials. Across
networks, do metrics against people on natural (colour) images track shape bias beyond what accuracy does, and do
metrics on texture-free images track it?

    python research/scripts/icml_e41_many_classifiers.py infer --model convnext_tiny     # CPU, float32
    python research/scripts/icml_e41_many_classifiers.py infer --all
    python research/scripts/icml_e41_many_classifiers.py analyse

Needs E38's prepared images, trials and category indices, and E38's eight answer files. Weights are downloaded into a
git-ignored folder and deleted after each run; their sha256 is recorded in the answer file.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

import icml_e38_shape_texture as e38

ROOT = e38.ROOT
DECISION = "DECISIONS 2026-12-26 (written from 05:04 UTC), exploratory E41 (decisions table row 146)"
WORK = Path(os.environ.get("E41_WORK", str(ROOT / "results/icml_e41")))     # answers and weights: never committed
SUMMARY = ROOT / "research/reproduction/icml_e41_many_classifiers.json"
DRAWS = 2000
SEED = 20261247
METRICS = e38.METRICS
PARTIAL = ("answer_agreement", "observed_consistency", "error_consistency")
SETS = e38.SETS
READING_SETS = e38.READING1_SETS          # colour; edge_silhouette; cue-conflict
DECISION_149 = "DECISIONS 2026-12-26 (written from 05:49 UTC), E41 robustness additions (decisions table row 149)"
SUBSET_SEED = 20261250
SESOI = 0.3                               # smallest correlation of interest for the equivalence reading
SIN_NETWORKS = ("alexnet_SIN", "resnet50_SIN", "resnet50_SIN_IN", "resnet50_SIN_IN_IN")
SWAG_NETWORKS = ("vit_b_16_swag_linear", "regnet_y_16gf_swag_linear", "regnet_y_32gf_swag_linear")
FAMILIES = ("alexnet", "vgg", "wide_resnet", "resnext", "resnet", "densenet", "googlenet", "squeezenet", "shufflenet",
            "mobilenet", "mnasnet", "efficientnet", "regnet", "convnext", "swin", "maxvit", "vit")

# name: (torchvision architecture, weights enum member). Fixed before any model was downloaded.
MODELS: Dict[str, Tuple[str, str]] = {
    "vgg11_bn": ("vgg11_bn", "IMAGENET1K_V1"),
    "vgg16": ("vgg16", "IMAGENET1K_V1"),
    "vgg19_bn": ("vgg19_bn", "IMAGENET1K_V1"),
    "resnet18": ("resnet18", "IMAGENET1K_V1"),
    "resnet34": ("resnet34", "IMAGENET1K_V1"),
    "resnet152": ("resnet152", "IMAGENET1K_V1"),
    "wide_resnet50_2": ("wide_resnet50_2", "IMAGENET1K_V1"),
    "wide_resnet101_2": ("wide_resnet101_2", "IMAGENET1K_V1"),
    "resnext50_32x4d": ("resnext50_32x4d", "IMAGENET1K_V1"),
    "resnext101_32x8d": ("resnext101_32x8d", "IMAGENET1K_V1"),
    "densenet121": ("densenet121", "IMAGENET1K_V1"),
    "densenet161": ("densenet161", "IMAGENET1K_V1"),
    "densenet169": ("densenet169", "IMAGENET1K_V1"),
    "densenet201": ("densenet201", "IMAGENET1K_V1"),
    "googlenet": ("googlenet", "IMAGENET1K_V1"),
    "squeezenet1_1": ("squeezenet1_1", "IMAGENET1K_V1"),
    "shufflenet_v2_x1_0": ("shufflenet_v2_x1_0", "IMAGENET1K_V1"),
    "mobilenet_v2": ("mobilenet_v2", "IMAGENET1K_V1"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "IMAGENET1K_V1"),
    "mobilenet_v3_small": ("mobilenet_v3_small", "IMAGENET1K_V1"),
    "mnasnet1_0": ("mnasnet1_0", "IMAGENET1K_V1"),
    "efficientnet_b0": ("efficientnet_b0", "IMAGENET1K_V1"),
    "regnet_x_1_6gf": ("regnet_x_1_6gf", "IMAGENET1K_V1"),
    "regnet_x_8gf": ("regnet_x_8gf", "IMAGENET1K_V1"),
    "regnet_y_1_6gf": ("regnet_y_1_6gf", "IMAGENET1K_V1"),
    "regnet_y_8gf": ("regnet_y_8gf", "IMAGENET1K_V1"),
    # torchvision's newer training recipe
    "resnet50_v2": ("resnet50", "IMAGENET1K_V2"),
    "resnet101_v2": ("resnet101", "IMAGENET1K_V2"),
    "resnext50_32x4d_v2": ("resnext50_32x4d", "IMAGENET1K_V2"),
    "regnet_y_1_6gf_v2": ("regnet_y_1_6gf", "IMAGENET1K_V2"),
    "mobilenet_v3_large_v2": ("mobilenet_v3_large", "IMAGENET1K_V2"),
    # newer architectures
    "convnext_tiny": ("convnext_tiny", "IMAGENET1K_V1"),
    "convnext_small": ("convnext_small", "IMAGENET1K_V1"),
    "convnext_base": ("convnext_base", "IMAGENET1K_V1"),
    "swin_t": ("swin_t", "IMAGENET1K_V1"),
    "swin_s": ("swin_s", "IMAGENET1K_V1"),
    "swin_b": ("swin_b", "IMAGENET1K_V1"),
    "maxvit_t": ("maxvit_t", "IMAGENET1K_V1"),
    "vit_b_32": ("vit_b_32", "IMAGENET1K_V1"),
    # pre-trained on Instagram hashtags, linear ImageNet head
    "vit_b_16_swag_linear": ("vit_b_16", "IMAGENET1K_SWAG_LINEAR_V1"),
    "regnet_y_16gf_swag_linear": ("regnet_y_16gf", "IMAGENET1K_SWAG_LINEAR_V1"),
    "regnet_y_32gf_swag_linear": ("regnet_y_32gf", "IMAGENET1K_SWAG_LINEAR_V1"),
}


# --------------------------------------------------------------------------
# Infer (CPU, float32)
# --------------------------------------------------------------------------


def weights_of(name: str):
    import torchvision

    arch, member = MODELS[name]
    return torchvision.models.get_model_weights(arch)[member]


def run_infer_one(name: str, batch: int = 32, keep: bool = False) -> Path:
    import torch
    import torchvision
    from PIL import Image

    torch.hub.set_dir(str(WORK / "torch"))
    torch.set_num_threads(int(os.environ.get("E41_THREADS", str(max(1, os.cpu_count() or 1)))))
    device = os.environ.get("E41_DEVICE", "cpu")        # "mps": the Mac's GPU, float32 (DECISIONS row 157); recorded
    weights = weights_of(name)
    model = torchvision.models.get_model(MODELS[name][0], weights=weights).eval().to(device)
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(weights.url)
    cats = json.loads(e38.CATEGORIES.read_text(encoding="utf-8"))["indices"]
    order = sorted(cats)
    mean = torch.tensor(e38.MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(e38.STD).view(1, 3, 1, 1).to(device)
    out: Dict[str, Any] = {"model": name, "spec": list(MODELS[name]), "url": weights.url,
                           "checkpoint_sha256": e38.sha256(ckpt), "torch": torch.__version__,
                           "torchvision": torchvision.__version__, "device": device, "dtype": "float32",
                           "input": "224 x 224 model-vs-human images, ImageNet normalisation, as E38", "categories": order,
                           "sets": {}}
    for s in SETS:
        paths = e38.model_images(s)
        probs: Dict[str, List[float]] = {}
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
                             for p in chunk])
            with torch.no_grad():
                p = torch.softmax(model((x.to(device) - mean) / std), dim=1).cpu().numpy().astype(np.float64)
            for path, row in zip(chunk, p):
                probs[e38.image_key(s, str(path))] = [round(float(np.mean(row[cats[c]])), 10) for c in order]
        out["sets"][s] = probs
        print(name, s, len(probs), flush=True)
    dest = WORK / "answers" / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out) + "\n", encoding="utf-8")
    if not keep:
        ckpt.unlink()
    print(dest, e38.sha256(dest), flush=True)
    return dest


def run_infer(args: argparse.Namespace) -> None:
    names = list(MODELS) if args.all else [args.model]
    for name in names:
        if (WORK / "answers" / f"{name}.json").exists():
            print(name, "already scored", flush=True)
            continue
        try:
            run_infer_one(name, args.batch, args.keep)
        except Exception as exc:                       # reported and left out, never replaced
            fail = WORK / "failed" / f"{name}.json"
            fail.parent.mkdir(parents=True, exist_ok=True)
            fail.write_text(json.dumps({"model": name, "spec": list(MODELS[name]), "error": repr(exc),
                                        "traceback": traceback.format_exc()}) + "\n", encoding="utf-8")
            print(name, "FAILED", repr(exc), flush=True)


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def load_answers() -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any], List[Dict[str, Any]]]:
    answers: Dict[str, Dict[str, str]] = {}
    info: Dict[str, Any] = {}
    failed: List[Dict[str, Any]] = []
    sources = [(m, e38.WORK / "answers" / f"{m}.json", "E38") for m in e38.MODELS] + \
              [(m, WORK / "answers" / f"{m}.json", "E41") for m in MODELS]
    for m, path, origin in sources:
        if not path.exists():
            fail = WORK / "failed" / f"{m}.json"
            if origin == "E41" and fail.exists():
                failed.append(json.loads(fail.read_text(encoding="utf-8")))
                continue
            raise SystemExit(f"no answers for {m} ({origin}): run infer first")
        got = json.loads(path.read_text(encoding="utf-8"))
        order = got["categories"]
        answers[m] = {k: order[int(np.argmax(p))] for s in SETS for k, p in got["sets"][s].items()}
        info[m] = {"origin": origin, "spec": got.get("spec"), "answers_sha256": e38.sha256(path),
                   "checkpoint_sha256": got.get("checkpoint_sha256")}
    return answers, info, [{"model": f["model"], "spec": f["spec"], "error": f["error"]} for f in failed]


def summarise(point: float, draws: np.ndarray) -> Dict[str, Any]:
    ci = e38.interval(draws)
    return {"rho": float(point), "ci": ci, "excludes_zero": bool(ci[0] > 0 or ci[1] < 0), "above_zero": bool(ci[0] > 0)}


def equivalence(draws: np.ndarray, bound: float = SESOI) -> Dict[str, Any]:
    """Two one-sided tests at 5%: the 90% bootstrap interval inside (-bound, bound)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    lo, hi = (float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))) if d.size else (float("nan"), float("nan"))
    return {"ci90": [lo, hi], "bound": bound, "equivalent_to_zero": bool(lo > -bound and hi < bound)}


def family_of(name: str) -> str:
    """Architecture family from a network's name (longest matching prefix in FAMILIES order)."""
    for f in FAMILIES:
        if name.startswith(f):
            return f
    raise ValueError(f"no family for {name}")


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(axis=-1, keepdims=True)
    ry = ry - ry.mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rx * ry).sum(axis=-1) / np.sqrt((rx ** 2).sum(axis=-1) * (ry ** 2).sum(axis=-1))


def partial_spearman_rows(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Rank-based partial correlation of x and y given z, row by row."""
    rxy, rxz, ryz = spearman_rows(x, y), spearman_rows(x, z), spearman_rows(y, z)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def stacked(tables: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """(images, models) arrays from one item table per model; human_correct is shared."""
    return {"agree": np.stack([t["agree"] for t in tables], axis=1), "oc": np.stack([t["oc"] for t in tables], axis=1),
            "model_correct": np.stack([t["model_correct"] for t in tables], axis=1), "human_correct": tables[0]["human_correct"]}


def set_metrics(st: Mapping[str, np.ndarray], counts: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Each model's metrics (closer to people is higher) and accuracy, for item weights counts (draws, images)."""
    total = counts.sum(axis=1, keepdims=True)
    agree, oc = counts @ st["agree"] / total, counts @ st["oc"] / total
    pm = counts @ st["model_correct"] / total
    ph = (counts @ st["human_correct"])[:, None] / total
    raw = e38.metrics_from_means(agree, oc, pm, np.broadcast_to(ph, pm.shape))
    return {m: e38.closer_to_people(m, raw[m], 0.0) for m in METRICS}, pm


def across_models(sb_point: np.ndarray, sb_draws: np.ndarray, st: Mapping[str, np.ndarray], counts: np.ndarray,
                  runs: np.ndarray, partial: bool, equivalent: bool = False) -> Dict[str, Any]:
    """Spearman's rho across models between shape bias and each metric on one set (and, if partial, given accuracy)."""
    n_img = st["agree"].shape[0]
    point, acc_point = set_metrics(st, np.ones((1, n_img)))
    drawn, acc_drawn = set_metrics(st, counts)
    take = lambda a: np.take_along_axis(a, runs, axis=1)
    sbr = take(sb_draws)
    acc_d = spearman_rows(sbr, take(acc_drawn))
    out: Dict[str, Any] = {"accuracy": summarise(spearman_rows(sb_point[None, :], acc_point)[0], acc_d)}
    eq: Dict[str, Any] = {"accuracy": equivalence(acc_d)}
    for m in METRICS:
        d = spearman_rows(sbr, take(drawn[m]))
        out[m] = summarise(spearman_rows(sb_point[None, :], point[m])[0], d)
        eq[m] = equivalence(d)
    if partial:
        for m in PARTIAL:
            d = partial_spearman_rows(sbr, take(drawn[m]), take(acc_drawn))
            out[f"partial_{m}"] = summarise(partial_spearman_rows(sb_point[None, :], point[m], acc_point)[0], d)
            eq[f"partial_{m}"] = equivalence(d)
    if equivalent:
        out["equivalence"] = eq
    return out


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    answers, info, failed = load_answers()
    names = list(answers)
    trials = {s: e38.human_trials(s) for s in SETS}
    human: Dict[str, List[str]] = {}
    truth: Dict[str, str] = {}
    for s in SETS:
        for t in trials[s]:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    keys = {s: sorted({t["key"] for t in trials[s]}) for s in SETS}
    for s in SETS:
        missing = [k for k in keys[s] if any(k not in answers[m] for m in names)]
        if missing:
            raise SystemExit(f"{s}: {len(missing)} images have no model answer")
    sets = {name: [k for s in members for k in keys[s]] for name, members in READING_SETS.items()}
    conflict = [k for k in keys["cue-conflict"] if e38.cues_of(k)[0] != e38.cues_of(k)[1]]
    # shape bias per model, point and per draw (cue-conflict images resampled)
    shape_hit = np.array([[answers[m][k] == e38.cues_of(k)[0] for m in names] for k in conflict], float)
    texture_hit = np.array([[answers[m][k] == e38.cues_of(k)[1] for m in names] for k in conflict], float)
    rng = np.random.default_rng(SEED)
    n_models = len(names)
    runs = rng.integers(0, n_models, size=(DRAWS, n_models))
    c_conf = rng.multinomial(len(conflict), np.full(len(conflict), 1.0 / len(conflict)), size=DRAWS).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb_point = shape_hit.sum(0) / (shape_hit.sum(0) + texture_hit.sum(0))
        sb_draws = (c_conf @ shape_hit) / (c_conf @ shape_hit + c_conf @ texture_hit)
    stacks = {name: stacked([e38.item_table(answers[m], human, truth, ks) for m in names]) for name, ks in sets.items()}
    counts = {name: rng.multinomial(len(ks), np.full(len(ks), 1.0 / len(ks)), size=DRAWS).astype(float)
              for name, ks in sets.items()}
    points = {name: set_metrics(stacks[name], np.ones((1, len(ks)))) for name, ks in sets.items()}
    per_model: Dict[str, Any] = {}
    for j, m in enumerate(names):
        block: Dict[str, Any] = {"shape_bias": float(sb_point[j]), **info[m]}
        for name in sets:
            closeness, acc = points[name]
            # raw metric values (accuracy_difference is |model accuracy - people's accuracy|, lower is closer)
            block[name] = {"accuracy": float(acc[0, j]),
                           **{mm: float(-closeness[mm][0, j] if mm == "accuracy_difference" else closeness[mm][0, j])
                              for mm in METRICS},
                           "error_consistency_per_observer": e38.per_observer_ec(
                               answers[m], [t for s in READING_SETS[name] for t in trials[s]], truth)}
        per_model[m] = block
    readings = {
        "reading_1_2_colour": across_models(sb_point, sb_draws, stacks["colour"], counts["colour"], runs, partial=True),
        "reading_3_edge_silhouette": across_models(sb_point, sb_draws, stacks["edge_silhouette"], counts["edge_silhouette"],
                                                   runs, partial=False),
        "reading_4_cue_conflict_by_construction": across_models(sb_point, sb_draws, stacks["cue-conflict"],
                                                                counts["cue-conflict"], runs, partial=False),
    }
    ec_obs = {name: spearman_rows(sb_point[None, :], np.array([[per_model[m][name]["error_consistency_per_observer"]
                                                                  for m in names]]))[0] for name in sets}
    colour = readings["reading_1_2_colour"]
    summary: Dict[str, Any] = {
        "what": "E41: E38 at scale; ImageNet classifiers against model-vs-human's observers, shape bias against metrics",
        "exploratory": True, "defined_in": DECISION, "script": e38.rel(Path(__file__)), "script_sha256": e38.sha256(Path(__file__)),
        "e38_inputs_sha256": e38.sha256(e38.INPUTS), "categories_sha256": e38.sha256(e38.CATEGORIES),
        "draws": DRAWS, "seed": SEED, "n_models": n_models, "failed": failed,
        "n_images": {s: len(keys[s]) for s in SETS}, "n_conflict_images": len(conflict),
        "shape_bias_range": [float(np.nanmin(sb_point)), float(np.nanmax(sb_point))],
        "models": per_model, **readings,
        "per_observer_error_consistency_rho_point": {k: float(v) for k, v in ec_obs.items()},
        "prediction_held": {
            "a_colour_no_partial_rho_excludes_zero": all(not colour[f"partial_{m}"]["excludes_zero"] for m in PARTIAL),
            "b_colour_error_consistency_rho_includes_zero": not colour["error_consistency"]["excludes_zero"],
            "c_edge_silhouette_answer_agreement_above_zero": readings["reading_3_edge_silhouette"]["answer_agreement"]["above_zero"],
        },
    }
    summary["robustness_row_149"] = robustness(names, sb_point, shape_hit, texture_hit, conflict, stacks, sets)
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, e38.sha256(output))
    return summary


def sub_stack(st: Mapping[str, np.ndarray], keep: np.ndarray) -> Dict[str, np.ndarray]:
    return {"agree": st["agree"][:, keep], "oc": st["oc"][:, keep], "model_correct": st["model_correct"][:, keep],
            "human_correct": st["human_correct"]}


def robustness(names: Sequence[str], sb_point: np.ndarray, shape_hit: np.ndarray, texture_hit: np.ndarray,
               conflict: Sequence[str], stacks: Mapping[str, Mapping[str, np.ndarray]],
               sets: Mapping[str, Sequence[str]]) -> Dict[str, Any]:
    """Row 149: subsets without the stylised and Instagram-pretrained networks, equivalence, leave one family out.
    Runs after the registered readings, with its own generator, so their streams are untouched."""
    rng = np.random.default_rng(SUBSET_SEED)
    c_conf = rng.multinomial(len(conflict), np.full(len(conflict), 1.0 / len(conflict)), size=DRAWS).astype(float)
    counts = {name: rng.multinomial(len(ks), np.full(len(ks), 1.0 / len(ks)), size=DRAWS).astype(float)
              for name, ks in sets.items()}
    subsets = {"all": [True] * len(names),
               "without_stylized": [m not in SIN_NETWORKS for m in names],
               "imagenet_1k_only": [m not in SIN_NETWORKS and m not in SWAG_NETWORKS for m in names]}
    out: Dict[str, Any] = {"defined_in": DECISION_149, "seed": SUBSET_SEED, "sesoi": SESOI,
                           "stylized": [m for m in SIN_NETWORKS if m in names],
                           "instagram_pretrained": [m for m in SWAG_NETWORKS if m in names], "subsets": {}}
    for label, mask in subsets.items():
        keep = np.flatnonzero(mask)
        n = len(keep)
        runs = rng.integers(0, n, size=(DRAWS, n))
        with np.errstate(divide="ignore", invalid="ignore"):
            sb_d = (c_conf @ shape_hit[:, keep]) / (c_conf @ shape_hit[:, keep] + c_conf @ texture_hit[:, keep])
        out["subsets"][label] = {
            "n_models": int(n),
            "shape_bias_range": [float(np.nanmin(sb_point[keep])), float(np.nanmax(sb_point[keep]))],
            "colour": across_models(sb_point[keep], sb_d, sub_stack(stacks["colour"], keep), counts["colour"], runs,
                                    partial=True, equivalent=True),
            "edge_silhouette": across_models(sb_point[keep], sb_d, sub_stack(stacks["edge_silhouette"], keep),
                                             counts["edge_silhouette"], runs, partial=False, equivalent=True),
        }
    fam = [family_of(m) for m in names]
    loo: Dict[str, Any] = {}
    st = stacks["colour"]
    for f in sorted(set(fam)):
        keep = np.array([g != f for g in fam])
        point, acc = set_metrics(sub_stack(st, np.flatnonzero(keep)), np.ones((1, st["agree"].shape[0])))
        sb = sb_point[keep][None, :]
        loo[f] = {"left_out": int((~keep).sum()),
                  "answer_agreement": float(spearman_rows(sb, point["answer_agreement"])[0]),
                  "partial_answer_agreement": float(partial_spearman_rows(sb, point["answer_agreement"], acc)[0])}
    out["leave_one_family_out_colour"] = {
        "families": loo,
        "answer_agreement_range": [min(v["answer_agreement"] for v in loo.values()),
                                   max(v["answer_agreement"] for v in loo.values())],
        "partial_answer_agreement_range": [min(v["partial_answer_agreement"] for v in loo.values()),
                                           max(v["partial_answer_agreement"] for v in loo.values())]}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--model", choices=sorted(MODELS))
    i.add_argument("--all", action="store_true")
    i.add_argument("--batch", type=int, default=32)
    i.add_argument("--keep", action="store_true", help="keep the checkpoint after the run")
    sub.add_parser("analyse")
    args = p.parse_args(argv)
    if args.cmd == "infer":
        if not args.all and not args.model:
            raise SystemExit("infer needs --model or --all")
        run_infer(args)
    else:
        run_analyse()


if __name__ == "__main__":
    main()
