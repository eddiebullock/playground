#!/usr/bin/env python
"""Exploratory diagnostics for E44 (DECISIONS 2026-12-26, written from 10:16 UTC before any E44 metric existed;
decisions table row 163). From E44's answer files, its pinned summary and model-vs-human's trials only; no inference.

Items (numbered as in the decision):
  2. accuracy adjustment: each metric's blur-minus-tile difference regressed across networks on the held-out natural
     accuracy difference; the intercept with a network-resampling interval; predictions (b) and (c) on the networks
     whose held-out accuracies differ by at most 0.05;
  3. weak restrictions: networks with sigma <= 2 or both held-out accuracies below 0.25 flagged; (b) and (c) without them;
  4. the reference as a margin-free yardstick: share of networks whose pair difference (expected direction) exceeds
     the absolute difference between its two tilings, and the median excess with a network-resampling interval;
  5. another network's restricted system as the observer: for every ordered pair of different networks i, j, observer
     B_i with candidates B_j (expected closer) and T_j, and observer T_i with T_j expected closer than B_j; E38's
     metrics, margins and ranking rule with 2,000 image draws; shares over the ordered pairs and median differences
     with intervals resampling networks; the reading fixed in the decision;
  6. people's natural-image errors against blur hardness and tile hardness (shares of networks whose blur or tile
     system errs on the image): Spearman correlations, their difference and partial correlations, image-resampling
     intervals, and where people's errors fall;
  7. answer agreement as a - r + w on held-out natural images, per network and system.

    python research/scripts/icml_e44_diagnostics.py               # E44's main run (4 x 4)
    E44_GRID=8 python research/scripts/icml_e44_diagnostics.py    # the row 158 run (items 5 and 6 reported)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_e38_shape_texture as e38  # noqa: E402
import icml_e44_restricted_input as e44  # noqa: E402

DECISION = "DECISIONS 2026-12-26 (written from 10:16 UTC), E44 diagnostics (decisions table row 163)"
ROOT = e38.ROOT
OUT = ROOT / f"research/reproduction/icml_e44_diagnostics{e44._SUFFIX}.json"
SEED = 20261263
DRAWS = 2000
DIAG_METRICS = ("answer_agreement", "observed_consistency", "error_consistency")
DIAG_SETS = ("colour_heldout", "cue-conflict")
WEAK_SIGMA = 2.0
LOW_ACCURACY = 0.25
ACCURACY_GAP = 0.05
EXPECTED = e44.EXPECTED


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def ols_intercept(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float(np.mean(y))
    slope = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    return float(np.mean(y) - slope * np.mean(x))


def network_resamples(n: int, rng: np.random.Generator, draws: int = DRAWS) -> np.ndarray:
    return rng.integers(0, n, size=(draws, n))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import rankdata

    ra, rb = rankdata(a), rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman's correlation of x and y given z (partial Pearson correlation of ranks)."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / den) if den > 0 else float("nan")


def shares(rankings: Sequence[str]) -> Dict[str, Any]:
    r = np.asarray(rankings)
    return {"n": int(len(r)), "as_expected": float(np.mean(r == EXPECTED)) if len(r) else None,
            "other_way": float(np.mean(r == "other_way")) if len(r) else None}


# --------------------------------------------------------------------------
# Items 2 to 4: from E44's pinned summary
# --------------------------------------------------------------------------


def prediction_shares(summary: Mapping[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """Predictions (b) and (c) on a subset of networks."""
    def share(set_name: str, m: str) -> Optional[float]:
        r = [summary["networks"][n]["sets"][set_name]["pair_B_vs_T"][m]["ranking"] for n in names]
        return float(np.mean([x == EXPECTED for x in r])) if r else None
    b = {m: share("colour_heldout", m) for m in DIAG_METRICS}
    c = {m: share("cue-conflict", m) for m in DIAG_METRICS[:2]}
    return {"networks": list(names), "n": len(names),
            "b_colour_share_as_expected": b,
            "b_held": {m: (v is not None and v < 0.5) for m, v in b.items()},
            "c_cue_conflict_share_as_expected": c,
            "c_held": {m: (v is not None and v >= 0.9) for m, v in c.items()}}


def items_2_to_4(summary: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    names = list(summary["networks"])
    nets = summary["networks"]
    acc_gap = np.array([nets[n]["sets"]["colour_heldout"]["metrics"]["B"]["accuracy"]
                        - nets[n]["sets"]["colour_heldout"]["metrics"]["T"]["accuracy"] for n in names])
    idx = network_resamples(len(names), rng)
    item2: Dict[str, Any] = {"heldout_accuracy_difference_B_minus_T": dict(zip(names, acc_gap.tolist())), "intercept": {}}
    for set_name in ("colour_heldout", "cue-conflict", "edge_silhouette"):
        for m in e38.METRICS:
            y = np.array([nets[n]["sets"][set_name]["pair_B_vs_T"][m]["delta"] for n in names])
            boot = [ols_intercept(acc_gap[i], y[i]) for i in idx]
            item2["intercept"].setdefault(set_name, {})[m] = {"intercept": ols_intercept(acc_gap, y),
                                                              "ci": e38.interval(np.array(boot))}
    matched = [n for n, g in zip(names, acc_gap) if abs(g) <= ACCURACY_GAP]
    item2["accuracy_matched_subset"] = prediction_shares(summary, matched)

    flags = {}
    for n in names:
        acc = nets[n]["sets"]["colour_heldout"]["metrics"]
        flags[n] = {"weak_blur": bool(nets[n]["sigma"] <= WEAK_SIGMA),
                    "low_accuracy": bool(max(acc["B"]["accuracy"], acc["T"]["accuracy"]) < LOW_ACCURACY)}
    kept = [n for n in names if not (flags[n]["weak_blur"] or flags[n]["low_accuracy"])]
    item3 = {"flags": flags, "thresholds": {"sigma_at_most": WEAK_SIGMA, "both_accuracies_below": LOW_ACCURACY},
             "without_flagged": prediction_shares(summary, kept)}

    item4: Dict[str, Any] = {}
    for set_name in DIAG_SETS:
        for m in e38.METRICS:
            pair = np.array([nets[n]["sets"][set_name]["pair_B_vs_T"][m]["delta"] for n in names])
            ref = np.abs(np.array([nets[n]["sets"][set_name]["reference_T_vs_T2"][m]["delta"] for n in names]))
            excess = pair - ref
            item4.setdefault(set_name, {})[m] = {
                "share_pair_beyond_reference": float(np.mean(excess > 0)),
                "median_excess": float(np.median(excess)),
                "ci": e38.interval(np.median(excess[idx], axis=1))}
    return {"item_2_accuracy_adjustment": item2, "item_3_weak_restrictions": item3, "item_4_reference_yardstick": item4}


# --------------------------------------------------------------------------
# Items 5 to 7: from the answer files
# --------------------------------------------------------------------------


def observer_table(answers: Mapping[str, str], observer: Mapping[str, str], truth: Mapping[str, str],
                   keys: Sequence[str]) -> Dict[str, np.ndarray]:
    return e38.item_table(answers, {k: [observer[k]] for k in keys}, truth, keys)


def machine_observers(answers: Mapping[str, Mapping[str, Mapping[str, str]]], truth: Mapping[str, str],
                      sets: Mapping[str, Sequence[str]], rng: np.random.Generator) -> Dict[str, Any]:
    """Item 5. answers[name][system][key]."""
    names = list(answers)
    n = len(names)
    out: Dict[str, Any] = {"n_networks": n, "n_ordered_pairs": n * (n - 1), "by_set": {}}
    net_idx = network_resamples(n, rng)
    for set_name in DIAG_SETS:
        keys = sets[set_name]
        draws = rng.integers(0, len(keys), size=(DRAWS, len(keys)))
        block: Dict[str, Any] = {}
        for obs, (expected, other) in (("B", ("B", "T")), ("T", ("T", "B"))):
            delta = {m: np.full((n, n), np.nan) for m in DIAG_METRICS}
            rank: Dict[str, List[str]] = {m: [] for m in DIAG_METRICS}
            for i, oi in enumerate(names):
                observer = answers[oi][obs]
                for j, cj in enumerate(names):
                    if i == j:
                        continue
                    ta = observer_table(answers[cj][expected], observer, truth, keys)
                    tb = observer_table(answers[cj][other], observer, truth, keys)
                    pair = e38.pair_differences(ta, tb, draws)
                    for m in DIAG_METRICS:
                        delta[m][i, j] = pair[m]["delta"]
                        rank[m].append(pair[m]["ranking"])
            per_metric = {}
            for m in DIAG_METRICS:
                d = delta[m]
                boot = []
                for sel in net_idx:                    # pairs of different networks among the resampled ones
                    sub = d[np.ix_(sel, sel)]
                    keep = sub[(sel[:, None] != sel[None, :]) & np.isfinite(sub)]
                    boot.append(np.median(keep) if len(keep) else np.nan)
                vals = d[np.isfinite(d)]
                per_metric[m] = {**shares(rank[m]), "median_delta": float(np.median(vals)),
                                 "ci": e38.interval(np.array(boot))}
            block[f"observer_{obs}"] = per_metric
        out["by_set"][set_name] = block
    return out


def reading(item5: Mapping[str, Any], summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Item 5's reading, fixed in the decision."""
    nat = item5["by_set"]["colour_heldout"]
    machine = {k: nat[k]["error_consistency"]["as_expected"] for k in ("observer_B", "observer_T")}
    people = summary["across_networks"]["pair"]["colour_heldout"]["error_consistency"]["as_expected"]["share"]
    machine_half = any(v is not None and v >= 0.5 for v in machine.values())
    if people >= 0.5:
        verdict = "iii: people separate the pair on natural images in at least half of the networks"
    elif machine_half:
        verdict = ("i: natural images carry the difference in the systems' errors; people's natural-image errors do "
                   "not reveal it")
    else:
        verdict = "ii: even an observer with known cue use does not separate the pair on natural images"
    return {"error_consistency_natural_machine_share": machine, "error_consistency_natural_people_share": people,
            "verdict": verdict}


def human_errors(answers: Mapping[str, Mapping[str, Mapping[str, str]]], human: Mapping[str, Sequence[str]],
                 truth: Mapping[str, str], keys: Sequence[str], rng: np.random.Generator) -> Dict[str, Any]:
    """Item 6, on held-out natural images."""
    names = list(answers)
    err = np.array([1.0 - np.mean(np.asarray(human[k]) == truth[k]) for k in keys])
    n_err_trials = np.array([float(np.sum(np.asarray(human[k]) != truth[k])) for k in keys])
    hb = np.array([np.mean([answers[n]["B"][k] != truth[k] for n in names]) for k in keys])
    ht = np.array([np.mean([answers[n]["T"][k] != truth[k] for n in names]) for k in keys])
    idx = rng.integers(0, len(keys), size=(DRAWS, len(keys)))

    def stat(sel):
        rb, rt = spearman(err[sel], hb[sel]), spearman(err[sel], ht[sel])
        return rb, rt, rb - rt, partial_spearman(err[sel], hb[sel], ht[sel]), partial_spearman(err[sel], ht[sel], hb[sel])
    point = stat(np.arange(len(keys)))
    boot = np.array([stat(s) for s in idx])
    labels = ("rho_people_error_blur_hardness", "rho_people_error_tile_hardness", "difference_blur_minus_tile",
              "partial_blur_given_tile", "partial_tile_given_blur")
    blur_harder = hb - ht > 0
    return {"n_images": int(len(keys)), "n_images_any_person_wrong": int(np.sum(err > 0)),
            "people_error_rate": float(np.mean(err)),
            **{lab: {"value": float(p), "ci": e38.interval(boot[:, c])} for c, (lab, p) in enumerate(zip(labels, point))},
            "share_of_people_errors_on_blur_harder_images": float(n_err_trials[blur_harder].sum() / n_err_trials.sum())
            if n_err_trials.sum() else None,
            "share_of_images_blur_harder": float(np.mean(blur_harder)),
            "share_of_people_errors_on_tile_harder_images": float(n_err_trials[ht - hb > 0].sum() / n_err_trials.sum())
            if n_err_trials.sum() else None,
            "share_of_images_tile_harder": float(np.mean(ht - hb > 0))}


def decompose(answer: Mapping[str, str], human: Mapping[str, Sequence[str]], truth: Mapping[str, str],
              keys: Sequence[str]) -> Dict[str, float]:
    """Item 7: answer agreement = a - r + w over item-observer pairs (each image weighted equally, as in E38)."""
    a, r, w, agree = [], [], [], []
    for k in keys:
        h = np.asarray(human[k])
        right = float(answer[k] == truth[k])
        share_wrong = float(np.mean(h != truth[k]))
        same_wrong = float(np.mean(h == answer[k])) if not right else 0.0
        a.append(right)
        r.append(right * share_wrong)
        w.append(same_wrong)
        agree.append(float(np.mean(h == answer[k])))
    out = {"a": float(np.mean(a)), "r": float(np.mean(r)), "w": float(np.mean(w)), "answer_agreement": float(np.mean(agree))}
    out["identity_error"] = float(out["a"] - out["r"] + out["w"] - out["answer_agreement"])
    return out


def item_7(answers: Mapping[str, Mapping[str, Mapping[str, str]]], human: Mapping[str, Sequence[str]],
           truth: Mapping[str, str], keys: Sequence[str]) -> Dict[str, Any]:
    per = {}
    for n, a in answers.items():
        b, t = decompose(a["B"], human, truth, keys), decompose(a["T"], human, truth, keys)
        per[n] = {"B": b, "T": t, "B_minus_T": {x: b[x] - t[x] for x in ("a", "r", "w", "answer_agreement")}}
    med = {x: float(np.median([per[n]["B_minus_T"][x] for n in per])) for x in ("a", "r", "w", "answer_agreement")}
    return {"by_network": per, "median_B_minus_T": med}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def load_inputs():
    got, failed = e44.load_all()
    trials = {s: e38.human_trials(s) for s in e38.SETS}
    human: Dict[str, List[str]] = {}
    truth: Dict[str, str] = {}
    for s in e38.SETS:
        for t in trials[s]:
            human.setdefault(t["key"], []).append(t["response"])
            truth[t["key"]] = t["category"]
    colour = sorted({t["key"] for t in trials["colour"]})
    _, held = e44.pilot_split(colour)
    conflict = sorted(k for k in {t["key"] for t in trials["cue-conflict"]} if e38.cues_of(k)[0] != e38.cues_of(k)[1])
    sets = {"colour_heldout": held, "cue-conflict": conflict}
    answers = {n: g["answers"] for n, g in got.items()}
    hashes = {n: g["_sha256"] for n, g in got.items()}
    return answers, hashes, failed, human, truth, sets


def run(output: Path = OUT) -> Dict[str, Any]:
    if not e44.SUMMARY.exists():
        raise SystemExit(f"run E44's analysis first: {e44.SUMMARY}")
    summary = json.loads(e44.SUMMARY.read_text(encoding="utf-8"))
    answers, hashes, failed, human, truth, sets = load_inputs()
    rng = np.random.default_rng(SEED)
    out: Dict[str, Any] = {
        "what": "E44 diagnostics: accuracy adjustment, weak restrictions, reference yardstick, another network's "
                "restricted system as observer, people's errors against blur and tile hardness, agreement decomposed",
        "exploratory": True, "defined_in": DECISION, "script": e38.rel(Path(__file__)),
        "script_sha256": e38.sha256(Path(__file__)), "e44_summary_sha256": e38.sha256(e44.SUMMARY),
        "answers_sha256": hashes, "failed": failed, "grid": e44.GRID, "seed": SEED, "draws": DRAWS,
        "margins": e38.MARGINS, "n_images": {k: len(v) for k, v in sets.items()}}
    out.update(items_2_to_4(summary, rng))
    out["item_5_machine_observers"] = machine_observers(answers, truth, sets, rng)
    out["item_5_reading"] = reading(out["item_5_machine_observers"], summary)
    out["item_6_human_errors"] = human_errors(answers, human, truth, sets["colour_heldout"], rng)
    out["item_7_agreement_decomposition"] = item_7(answers, human, truth, sets["colour_heldout"])
    output.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, e38.sha256(output))
    return out


if __name__ == "__main__":
    run()
