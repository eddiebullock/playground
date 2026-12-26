#!/usr/bin/env python
"""Exploratory E44 for the ICML 2027 version (DECISIONS 2026-12-26, written from 06:35 UTC; decisions table row 154).

Classifiers whose cue use is fixed by their input. Each pretrained network f gives three systems: f on a blurred image
(cannot use detail finer than sigma), f on a 4 x 4 tile-shuffled image (cannot use the object's global shape), and f on
a second tile shuffle (same cue use: the reference). sigma is matched to the tile system's accuracy on a 20% pilot of
model-vs-human's colour images; every test uses the other 80%, cue-conflict images and texture-free images. Do metrics
against people on natural images tell the blur and tile systems apart, as they do on dissociating images?

    python research/scripts/icml_e44_restricted_input.py infer --model resnet50_IN
    python research/scripts/icml_e44_restricted_input.py infer --all
    python research/scripts/icml_e44_restricted_input.py analyse

Needs E38's prepared images, trials and category indices. Answers go to a git-ignored folder; only the summary is
committed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import traceback
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import icml_e38_shape_texture as e38
import icml_e41_many_classifiers as e41

ROOT = e38.ROOT
DECISION = "DECISIONS 2026-12-26 (written from 06:35 UTC), exploratory E44 (decisions table row 154)"
DECISION_155 = "DECISIONS 2026-12-26 (written from 08:24 UTC), E44 addition: the count planned on a pilot (decisions table row 155)"
GRID = int(os.environ.get("E44_GRID", "4"))      # 4: the main run (row 154); 8: the robustness run (row 158)
_SUFFIX = "" if GRID == 4 else f"_grid{GRID}"
WORK = Path(os.environ.get("E44_WORK", str(ROOT / f"results/icml_e44{_SUFFIX}")))     # answers and weights: never committed
SUMMARY = ROOT / f"research/reproduction/icml_e44_restricted_input{_SUFFIX}.json"
SIZE = 224
SIGMAS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)
PILOT = 0.2
PILOT_SEED = 20261257
TILE_SEEDS = {"T": 20261258, "T2": 20261259}
SEED = 20261260
NET_SEED = 20261261
DRAWS = 2000
NET_DRAWS = 2000
E41_NETWORKS = ("resnet18", "resnet34", "densenet121", "googlenet", "squeezenet1_1", "shufflenet_v2_x1_0", "mobilenet_v2",
                "mobilenet_v3_large", "mnasnet1_0", "efficientnet_b0", "regnet_x_1_6gf", "regnet_y_1_6gf", "resnet50_v2",
                "convnext_tiny", "swin_t", "vit_b_32")
NETWORKS = tuple(e38.MODELS) + E41_NETWORKS
SYSTEMS = ("B", "T", "T2")
ANALYSIS_SETS = {"colour_heldout": ("colour",), "cue-conflict": ("cue-conflict",), "edge_silhouette": ("edge", "silhouette")}
REFERENCE_SETS = ("colour_heldout", "cue-conflict")
METRICS = e38.METRICS
COUNT_SEED = 20261262                # row 155: the count planned on a pilot
COUNT_DISSOCIATING = ("cue-conflict", "edge_silhouette")
EXPECTED = "as_shape_bias"           # E38's code for "the system expected closer to people is closer", here B


# --------------------------------------------------------------------------
# Restrictions and matching (pure)
# --------------------------------------------------------------------------


def permutation(key: str, seed: int) -> np.ndarray:
    """The tile order for one image: fixed by the seed and the image key."""
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))]).permutation(GRID * GRID)


def tile_shuffle(x, perm: Sequence[int]):
    """x: (..., C, H, W) torch tensor with H = W divisible by GRID; tiles moved so that tile perm[i] lands at slot i."""
    *lead, c, h, w = x.shape
    t = h // GRID
    tiles = x.reshape(*lead, c, GRID, t, GRID, t)
    nl = len(lead)
    tiles = tiles.permute(*range(nl), nl + 1, nl + 3, nl, nl + 2, nl + 4).reshape(*lead, GRID * GRID, c, t, t)
    tiles = tiles[..., list(perm), :, :, :]
    tiles = tiles.reshape(*lead, GRID, GRID, c, t, t)
    return tiles.permute(*range(nl), nl + 2, nl, nl + 3, nl + 1, nl + 4).reshape(*lead, c, h, w)


def kernel_size(sigma: float) -> int:
    return 2 * int(math.ceil(3 * sigma)) + 1


def blur(x, sigma: float):
    """Row 164: torchvision's Gaussian (its one-dimensional kernel for sigma, size kernel_size(sigma), reflect padding)
    applied as a horizontal then a vertical pass; the same linear operation as gaussian_blur's two-dimensional kernel,
    without unfolding each image for the whole kernel. x: (..., C, H, W) float."""
    import torch
    import torch.nn.functional as F

    k = kernel_size(sigma)
    half = (k - 1) * 0.5
    pdf = torch.exp(-0.5 * (torch.linspace(-half, half, steps=k) / float(sigma)).pow(2))
    k1 = (pdf / pdf.sum()).to(x.dtype)
    shape = x.shape
    y = x.reshape(-1, *shape[-3:])
    c = y.shape[1]
    y = F.pad(y, [k // 2] * 4, mode="reflect")
    y = F.conv2d(y, k1.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c)
    y = F.conv2d(y, k1.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)
    return y.reshape(shape)


def pilot_split(keys: Sequence[str]) -> Tuple[List[str], List[str]]:
    keys = sorted(keys)
    order = np.random.default_rng(PILOT_SEED).permutation(len(keys))
    n = int(round(PILOT * len(keys)))
    pilot = sorted(keys[i] for i in order[:n])
    held = sorted(keys[i] for i in order[n:])
    return pilot, held


def choose_sigma(accuracy_at: Callable[[float], float], target: float, sigmas: Sequence[float] = SIGMAS) -> Tuple[float, Dict[str, float]]:
    """Walk up the grid; stop at the first sigma whose accuracy is below target; of it and the one before it, the closer
    (the smaller on a tie); the last sigma if none falls below. Returns sigma and the accuracies seen."""
    seen: Dict[str, float] = {}
    prev: Optional[float] = None
    for s in sigmas:
        a = accuracy_at(s)
        seen[str(s)] = a
        if a < target:
            if prev is not None and abs(seen[str(prev)] - target) <= abs(a - target):
                return prev, seen
            return s, seen
        prev = s
    return sigmas[-1], seen


# --------------------------------------------------------------------------
# Infer (CPU, float32)
# --------------------------------------------------------------------------


def load_network(name: str):
    import torch
    import torchvision

    if name in e38.MODELS:
        model, ckpt = e38.load_model(name)
        return model, ckpt, False
    torch.hub.set_dir(str(WORK / "torch"))
    weights = e41.weights_of(name)
    model = torchvision.models.get_model(e41.MODELS[name][0], weights=weights).eval()
    return model, Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(weights.url), True


def run_infer_one(name: str, batch: int = 64, keep: bool = False) -> Path:
    import torch
    import torchvision
    from PIL import Image

    torch.set_num_threads(int(os.environ.get("E44_THREADS", str(max(1, os.cpu_count() or 1)))))
    device = os.environ.get("E44_DEVICE", "cpu")        # "mps" on the Mac's GPU (float32), recorded in the answers
    model, ckpt, downloaded = load_network(name)
    model = model.to(device)
    cats = json.loads(e38.CATEGORIES.read_text(encoding="utf-8"))["indices"]
    order = sorted(cats)
    mean = torch.tensor(e38.MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(e38.STD).view(1, 3, 1, 1).to(device)
    paths: Dict[str, Path] = {}
    for s in e38.SETS:
        for p in e38.model_images(s):
            paths[e38.image_key(s, str(p))] = p

    def load(keys: Sequence[str]):
        return torch.stack([torch.from_numpy(np.asarray(Image.open(paths[k]).convert("RGB"), dtype=np.float32) / 255.0)
                            .permute(2, 0, 1) for k in keys])

    def answer(keys: Sequence[str], system: str, sigma: Optional[float] = None) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for i in range(0, len(keys), batch):
            chunk = list(keys[i:i + batch])
            x = load(chunk)
            if system == "B":
                x = blur(x, sigma)
            elif system in TILE_SEEDS:
                x = torch.stack([tile_shuffle(xi, permutation(k, TILE_SEEDS[system])) for xi, k in zip(x, chunk)])
            with torch.no_grad():
                p = torch.softmax(model((x.to(device) - mean) / std), dim=1).cpu().numpy().astype(np.float64)
            for k, row in zip(chunk, p):
                out[k] = order[int(np.argmax([np.mean(row[cats[c]]) for c in order]))]
        return out

    def accuracy(ans: Mapping[str, str]) -> float:
        return float(np.mean([a == e38.cues_of(k)[0] for k, a in ans.items()]))

    colour = sorted(k for k in paths if k.startswith("colour/"))
    pilot, held = pilot_split(colour)
    conflict = sorted(k for k in paths if k.startswith("cue-conflict/") and e38.cues_of(k)[0] != e38.cues_of(k)[1])
    texture_free = sorted(k for k in paths if k.startswith(("edge/", "silhouette/")))
    t_pilot = answer(pilot, "T")
    target = accuracy(t_pilot)
    sigma, seen = choose_sigma(lambda s: accuracy(answer(pilot, "B", s)), target)
    systems: Dict[str, Dict[str, str]] = {
        "B": {**answer(held, "B", sigma), **answer(conflict, "B", sigma), **answer(texture_free, "B", sigma)},
        "T": {**answer(held, "T"), **answer(conflict, "T"), **answer(texture_free, "T")},
        "T2": {**answer(held, "T2"), **answer(conflict, "T2")},
    }
    out: Dict[str, Any] = {"network": name, "checkpoint_sha256": e38.sha256(ckpt), "torch": torch.__version__,
                           "torchvision": torchvision.__version__, "device": device, "dtype": "float32", "blur": "separable",
                           "pilot_tile_accuracy": target, "pilot_blur_accuracy": seen, "sigma": sigma,
                           "n": {"pilot": len(pilot), "held_out": len(held), "cue_conflict": len(conflict),
                                 "texture_free": len(texture_free)},
                           "answers": systems}
    dest = WORK / "answers" / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, sort_keys=True) + "\n", encoding="utf-8")
    if downloaded and not keep:
        ckpt.unlink()
    print(name, "sigma", sigma, "pilot T", round(target, 3), dest, e38.sha256(dest), flush=True)
    return dest


def run_infer(args: argparse.Namespace) -> None:
    names = list(NETWORKS) if args.all else [args.model]
    for name in names:
        if (WORK / "answers" / f"{name}.json").exists():
            print(name, "already scored", flush=True)
            continue
        try:
            run_infer_one(name, args.batch, args.keep)
        except Exception as exc:                       # reported and left out, never replaced
            fail = WORK / "failed" / f"{name}.json"
            fail.parent.mkdir(parents=True, exist_ok=True)
            fail.write_text(json.dumps({"network": name, "error": repr(exc), "traceback": traceback.format_exc()}) + "\n",
                            encoding="utf-8")
            print(name, "FAILED", repr(exc), flush=True)


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def share_block(rankings: Sequence[str], rng: np.random.Generator, draws: int = NET_DRAWS) -> Dict[str, Any]:
    """Share of networks per ranking, with 95% intervals resampling networks."""
    r = np.asarray(rankings)
    n = len(r)
    idx = rng.integers(0, n, size=(draws, n))
    out: Dict[str, Any] = {"n_networks": int(n)}
    for code, label in ((EXPECTED, "as_expected"), ("other_way", "other_way"), ("none", "not_separated")):
        hit = (r == code).astype(float)
        out[label] = {"share": float(hit.mean()), "ci": e38.interval(hit[idx].mean(axis=1))}
    return out


def median_block(values: Sequence[float], rng: np.random.Generator, draws: int = NET_DRAWS) -> Dict[str, Any]:
    v = np.asarray(values, float)
    idx = rng.integers(0, len(v), size=(draws, len(v)))
    return {"median": float(np.median(v)), "ci": e38.interval(np.median(v[idx], axis=1)),
            "range": [float(v.min()), float(v.max())]}


def count_check(per_network: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], rng: np.random.Generator,
                splits: int = 100) -> Dict[str, Any]:
    """Row 155. per_network[name][set][column]: per-image differences (blur minus tile) with columns "agree" and "oc";
    E42's pilot against held-out check per network, co-occurring = held-out colour images."""
    import icml_e42_count_heldout as e42

    out: Dict[str, Any] = {"by_network": {}, "summary": {}}
    for name, sets in per_network.items():
        out["by_network"][name] = {
            dis: {m: e42.heldout(sets["colour_heldout"][col], sets[dis][col], rng, splits)
                  for m, col in e42.COLUMN.items()} for dis in COUNT_DISSOCIATING}
    for dis in COUNT_DISSOCIATING:
        for m in e42.COLUMN:
            rows = [out["by_network"][n][dis][m] for n in per_network]
            pos = [r for r in rows if r["full_set_share"] is not None and r["full_set_share"] > 0]
            out["summary"].setdefault(dis, {})[m] = {
                "n_networks": len(rows), "n_positive_full_set_share": len(pos),
                "share_of_those_within_2_in_80pct": float(np.mean([r["share_within_2"] >= 0.8 for r in pos])) if pos else None,
                "median_share_within_2": float(np.median([r["share_within_2"] for r in pos])) if pos else None,
                "median_full_set_share": float(np.median([r["full_set_share"] for r in pos])) if pos else None}
    s = out["summary"]["cue-conflict"]["answer_agreement"]["share_of_those_within_2_in_80pct"]
    out["prediction_held"] = bool(s is not None and s >= 0.8)
    return out


def load_all() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    got: Dict[str, Dict[str, Any]] = {}
    failed: List[Dict[str, Any]] = []
    for name in NETWORKS:
        path = WORK / "answers" / f"{name}.json"
        if path.exists():
            got[name] = json.loads(path.read_text(encoding="utf-8"))
            got[name]["_sha256"] = e38.sha256(path)
            continue
        fail = WORK / "failed" / f"{name}.json"
        if fail.exists():
            f = json.loads(fail.read_text(encoding="utf-8"))
            failed.append({"network": name, "error": f["error"]})
            continue
        raise SystemExit(f"no answers for {name}: run infer first")
    return got, failed


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    got, failed = load_all()
    names = list(got)
    trials = {s: e38.human_trials(s) for s in e38.SETS}
    human: Dict[str, List[str]] = {}
    truth: Dict[str, str] = {}
    for s in e38.SETS:
        for t in trials[s]:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    colour = sorted({t["key"] for t in trials["colour"]})
    _, held = pilot_split(colour)
    conflict = sorted(k for k in {t["key"] for t in trials["cue-conflict"]} if e38.cues_of(k)[0] != e38.cues_of(k)[1])
    texture_free = sorted({t["key"] for s in ("edge", "silhouette") for t in trials[s]})
    sets = {"colour_heldout": held, "cue-conflict": conflict, "edge_silhouette": texture_free}
    summary: Dict[str, Any] = {
        "what": "E44: classifiers whose cue use is fixed by their input (blur versus tile shuffle), against model-vs-human's people",
        "exploratory": True, "defined_in": DECISION, "addition": DECISION_155, "script": e38.rel(Path(__file__)), "script_sha256": e38.sha256(Path(__file__)),
        "inputs_sha256": e38.sha256(e38.INPUTS), "categories_sha256": e38.sha256(e38.CATEGORIES),
        "answers_sha256": {n: got[n]["_sha256"] for n in names}, "failed": failed,
        "grid": GRID, "sigmas": list(SIGMAS), "pilot": PILOT, "margins": e38.MARGINS, "draws": DRAWS, "network_draws": NET_DRAWS,
        "seeds": {"pilot": PILOT_SEED, "tiles": TILE_SEEDS, "images": SEED, "networks": NET_SEED, "count": COUNT_SEED},
        "n_images": {k: len(v) for k, v in sets.items()},
        "people": {"accuracy": {k: float(np.mean([np.mean(np.asarray(human[x]) == truth[x]) for x in v])) for k, v in sets.items()},
                   "shape_bias": e38.shape_bias({k: human[k] for k in conflict})["shape_bias"]},
        "networks": {}}
    rng = np.random.default_rng(SEED)
    draws = {k: rng.integers(0, len(v), size=(DRAWS, len(v))) for k, v in sets.items()}
    rank: Dict[str, Dict[str, Dict[str, List[str]]]] = {"pair": {}, "reference": {}}
    deltas: Dict[str, Dict[str, List[float]]] = {}
    for n in names:
        ans = got[n]["answers"]
        block: Dict[str, Any] = {"sigma": got[n]["sigma"], "pilot_tile_accuracy": got[n]["pilot_tile_accuracy"],
                                 "pilot_blur_accuracy": got[n]["pilot_blur_accuracy"],
                                 "shape_bias": {s: e38.shape_bias({k: [ans[s][k]] for k in conflict})["shape_bias"]
                                                for s in ("B", "T", "T2")},
                                 "sets": {}}
        for set_name, keys in sets.items():
            tables = {s: e38.item_table(ans[s], human, truth, keys) for s in SYSTEMS if all(k in ans[s] for k in keys)}
            entry: Dict[str, Any] = {"metrics": {s: {**{m: float(v) for m, v in e38.metrics(tb).items()},
                                                     "accuracy": float(tb["model_correct"].mean())} for s, tb in tables.items()}}
            pair = e38.pair_differences(tables["B"], tables["T"], draws[set_name])
            entry["pair_B_vs_T"] = pair
            for m in METRICS:
                rank["pair"].setdefault(set_name, {}).setdefault(m, []).append(pair[m]["ranking"])
                deltas.setdefault(set_name, {}).setdefault(m, []).append(pair[m]["delta"])
            if set_name in REFERENCE_SETS:
                ref = e38.pair_differences(tables["T"], tables["T2"], draws[set_name])
                entry["reference_T_vs_T2"] = ref
                for m in METRICS:
                    rank["reference"].setdefault(set_name, {}).setdefault(m, []).append(ref[m]["ranking"])
            block["sets"][set_name] = entry
        summary["networks"][n] = block
    nrng = np.random.default_rng(NET_SEED)
    across: Dict[str, Any] = {"pair": {}, "reference": {}, "median_delta": {}}
    for kind in ("pair", "reference"):
        for set_name, by_metric in rank[kind].items():
            across[kind][set_name] = {m: share_block(r, nrng) for m, r in by_metric.items()}
    for set_name, by_metric in deltas.items():
        across["median_delta"][set_name] = {m: median_block(v, nrng) for m, v in by_metric.items()}
    sb_gap = [summary["networks"][n]["shape_bias"]["B"] - summary["networks"][n]["shape_bias"]["T"] for n in names]
    acc_gap = [abs(summary["networks"][n]["sets"]["colour_heldout"]["metrics"]["B"]["accuracy"]
                   - summary["networks"][n]["sets"]["colour_heldout"]["metrics"]["T"]["accuracy"]) for n in names]
    across["manipulation"] = {"shape_bias_B_minus_T": median_block(sb_gap, nrng),
                              "share_shape_bias_B_above_T": float(np.mean(np.asarray(sb_gap) > 0)),
                              "heldout_colour_accuracy_gap": median_block(acc_gap, nrng),
                              "share_accuracy_gap_at_most_0.05": float(np.mean(np.asarray(acc_gap) <= 0.05))}
    summary["across_networks"] = across
    diffs: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for n in names:
        ans = got[n]["answers"]
        diffs[n] = {}
        for set_name in ("colour_heldout",) + COUNT_DISSOCIATING:
            tb = e38.item_table(ans["B"], human, truth, sets[set_name])
            tt = e38.item_table(ans["T"], human, truth, sets[set_name])
            diffs[n][set_name] = {"agree": tb["agree"] - tt["agree"], "oc": tb["oc"] - tt["oc"]}
    summary["count_row_155"] = count_check(diffs, np.random.default_rng(COUNT_SEED))
    share = lambda kind, s, m, lab: across[kind][s][m][lab]["share"]
    summary["prediction_held"] = {
        "a_manipulation": bool(across["manipulation"]["share_shape_bias_B_above_T"] >= 0.9
                               and across["manipulation"]["share_accuracy_gap_at_most_0.05"] >= 0.9),
        "b_colour_fewer_than_half": {m: bool(share("pair", "colour_heldout", m, "as_expected") < 0.5) for m in METRICS[:3]},
        "c_cue_conflict_at_least_90pct": {m: bool(share("pair", "cue-conflict", m, "as_expected") >= 0.9) for m in METRICS[:2]},
        "d_reference_at_most_10pct": bool(all(1 - share("reference", s, m, "not_separated") <= 0.1
                                              for s in REFERENCE_SETS for m in METRICS)),
    }
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, e38.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("infer")
    g = pi.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", choices=NETWORKS)
    g.add_argument("--all", action="store_true")
    pi.add_argument("--batch", type=int, default=64)
    pi.add_argument("--keep", action="store_true", help="keep downloaded weights")
    sub.add_parser("analyse")
    args = ap.parse_args(argv)
    if args.cmd == "infer":
        run_infer(args)
    else:
        run_analyse()


if __name__ == "__main__":
    main()
