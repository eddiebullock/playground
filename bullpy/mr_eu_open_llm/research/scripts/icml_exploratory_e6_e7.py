#!/usr/bin/env python
"""Exploratory E6 and E7 for the ICML 2027 version (DECISIONS 2026-12-13, decisions table row 108).

Post hoc and descriptive. Both were defined in DECISIONS, with their details and with what was
already known, before either ran. They read only locked outputs, never write into a frozen output,
never enter a Holm family and never change a class or a locked number.

    python research/scripts/icml_exploratory_e6_e7.py e6   # how far frame order moves the answer (A2 video route)
    python research/scripts/icml_exploratory_e6_e7.py e7   # sensitivity of the face-swap test (A1 and A3)

Each writes research/reproduction/icml_e<n>_<name>.json with the sha256 of this script and of every
input. Frozen code is imported, never edited: A2's loader and option-free readout from
scripts/analyse_stimulus_interventions.py (checked against its pin), A1 and A3 through the loaders
that E1 uses in research/scripts/icml_exploratory.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402  (puts the repository root, src and research/scripts on sys.path)

ROOT = ie.ROOT
SEED = ie.SEED
N_BOOT = ie.N_BOOT
DECISION = "DECISIONS 2026-12-13, two further exploratory analyses E6 and E7 (decisions table row 108)"

A2_ANALYSIS = ROOT / "scripts/analyse_stimulus_interventions.py"
A2_ANALYSIS_SHA256 = "aba4f533daad6210e87f7bb4e68fc4627805cb4dfd9d9308df734fada4edc8b1"
A2_MODELS = ("gemma4", "qwen3vl")
A2_CELLS = "results/stimulus_interventions/cells_{m}_shard{s}.jsonl"
A2_REPORTS = "results/stimulus_interventions/run_{m}_shard{s}.json"
A2_SUMMARY = "research/reproduction/stimulus_interventions_{m}.json"
A2_SHARDS = (0, 1, 2)
ROUTE = "video_face"
VIDEO = ("shuffle_a", "shuffle_b", "reverse", "static_apex", "trunc_first_third", "trunc_last_third")
EQUIVALENCE = 0.05

E7_STUDIES = 1_000
E7_SIGNS = 20_000
E7_BOOT = 1_000
E7_SHIFTS = tuple(round(0.005 * k, 3) for k in range(41))
E7_POWER = 0.80
HOLM_STRICT = 0.05 / 3
HOLM_LENIENT = 0.05


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {
        "what": what,
        "exploratory": True,
        "defined_in": DECISION,
        "script": ie.rel(Path(__file__)),
        "script_sha256": ie.sha256(Path(__file__)),
        "input_sha256": {ie.rel(p): ie.sha256(p) for p in inputs},
    }


# ---------------------------------------------------------------- E6: frame order


def frozen_a2():
    """The frozen A2 analysis module, after checking its bytes against the pin."""
    if ie.sha256(A2_ANALYSIS) != A2_ANALYSIS_SHA256:
        raise SystemExit(f"{ie.rel(A2_ANALYSIS)} differs from its pin {A2_ANALYSIS_SHA256}")
    from scripts import analyse_stimulus_interventions as a2

    return a2


def six_option_answer(row: Mapping[str, Any]) -> Optional[str]:
    """Arg max of the six option probabilities averaged over the cell's option orders; None on a tie.

    Each order's six joint log probabilities go through a softmax; orders are matched by option name.
    """
    orders = row["mcq"]
    names = sorted(orders[0]["options"])
    total = defaultdict(float)
    for order in orders:
        if sorted(order["options"]) != names or len(order["options"]) != 6:
            raise ValueError(f"{row['trial_id']} {row['condition']}: option orders do not share six options")
        lp = np.asarray(order["joint_logprob"], float)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        for name, value in zip(order["options"], p):
            total[name] += value / len(orders)
    values = np.array([total[k] for k in names])
    top = np.flatnonzero(values == values.max())
    return names[int(top[0])] if top.size == 1 else None


def changed(a: Optional[str], b: Optional[str]) -> bool:
    """A change of answer. A tie (None) on either side counts as a change."""
    return a is None or b is None or a != b


def reading_order(ci: Sequence[float]) -> str:
    if ci[0] > 0:
        return "the clip's own order is favoured"
    if -EQUIVALENCE < ci[0] and ci[1] < EQUIVALENCE:
        return "within .05 of the reordering reference"
    return "unclear"


def order_summary(answers: Mapping[str, Sequence[Optional[str]]], actors: Sequence[str],
                  boot: Callable[..., List[float]] = ie.actor_bootstrap) -> Dict[str, Any]:
    """Change rates, the reordering reference and paired excesses, from per-clip answers by condition."""
    n = len(answers["original"])
    f = {c: np.array([changed(answers[c][i], answers["original"][i]) for i in range(n)], float) for c in VIDEO}
    ref = np.array([changed(answers["shuffle_a"][i], answers["shuffle_b"][i]) for i in range(n)], float)

    def stat(values: np.ndarray) -> Dict[str, Any]:
        return {"mean": float(values.mean()), "ci95": boot(lambda idx, v=values: float(v[idx].mean()), actors)}

    shuffles = (f["shuffle_a"] + f["shuffle_b"]) / 2
    out: Dict[str, Any] = {
        "n_clips": n,
        "change_rate": {c: stat(f[c]) for c in VIDEO},
        "reordering_reference": stat(ref),
        "excess_over_reference": {c: stat(f[c] - ref) for c in VIDEO},
        "shuffles_mean_excess": stat(shuffles - ref),
        "apex_minus_shuffles": stat(f["static_apex"] - shuffles),
    }
    out["reading"] = {
        "order": reading_order(out["shuffles_mean_excess"]["ci95"]),
        "apex": ("one frame changes the answer more than reordering does"
                 if out["apex_minus_shuffles"]["ci95"][0] > 0 else "not shown"),
    }
    return out


def e6_model(model: str, a2) -> Dict[str, Any]:
    cells_paths = [ROOT / A2_CELLS.format(m=model, s=s) for s in A2_SHARDS]
    report_paths = [ROOT / A2_REPORTS.format(m=model, s=s) for s in A2_SHARDS]
    rows, _ = a2.load_shards(cells_paths, report_paths, model, a2.run.design_hash())
    cells = a2.Cells(rows)
    locked = json.loads((ROOT / A2_SUMMARY.format(m=model)).read_text(encoding="utf-8"))

    flips = a2.flip_rates(cells, ROUTE)
    for c in VIDEO:
        want = locked[ROUTE]["flip_rates"][c]
        if flips[c]["n"] != want["n"] or abs(flips[c]["flip_rate"] - want["flip_rate"]) > 1e-12:
            raise SystemExit(f"{model} {c}: flip rate {flips[c]} is not the locked {want}")
    nuisance = a2.shuffle_nuisance(cells)
    if abs(nuisance - locked["shuffle_nuisance_flip_rate"]) > 1e-12:
        raise SystemExit(f"{model}: shuffle nuisance {nuisance} is not the locked {locked['shuffle_nuisance_flip_rate']}")

    conditions = ("original",) + VIDEO
    ids = sorted(t for t in cells.items if all((t, ROUTE, c) in cells.ok for c in conditions))
    actors = [cells.items[t]["actor"] for t in ids]
    readouts = {"option_free_top_family": a2.top_family, "six_option_answer": six_option_answer}
    out: Dict[str, Any] = {
        "n_clips_all_conditions_ok": len(ids),
        "n_actors": len(set(actors)),
        "locked_option_free_flip_rates": {c: flips[c]["flip_rate"] for c in VIDEO},
        "locked_shuffle_nuisance": nuisance,
    }
    for name, readout in readouts.items():
        answers = {c: [readout(cells.ok[(t, ROUTE, c)]) for t in ids] for c in conditions}
        out[name] = order_summary(answers, actors)
        if name == "six_option_answer":
            out[name]["ties"] = {c: sum(a is None for a in answers[c]) for c in conditions}
    out["locked_acted_family_change"] = {
        c: {g: {"mean_change": locked[ROUTE]["descriptive_changes"][c][g]["mean_change"],
                "ci95": locked[ROUTE]["descriptive_changes"][c][g]["ci95"]} for g in ("basic", "complex")}
        for c in VIDEO
    }
    return out


def run_e6(output: Path | None = None) -> Dict[str, Any]:
    a2 = frozen_a2()
    inputs = [A2_ANALYSIS]
    for m in A2_MODELS:
        inputs += [ROOT / A2_CELLS.format(m=m, s=s) for s in A2_SHARDS]
        inputs += [ROOT / A2_REPORTS.format(m=m, s=s) for s in A2_SHARDS]
        inputs.append(ROOT / A2_SUMMARY.format(m=m))
    payload = header(
        "E6: how often reordering, reversing or cutting a clip's frames changes the model's answer (option-free top "
        "family and six-option arg max) on A2's video route, against how often two shuffles of the same frames "
        "disagree with each other",
        inputs,
    )
    payload["bootstrap"] = {"unit": "actor", "draws": N_BOOT, "seed": SEED, "interval": "percentile 95%"}
    payload["route"] = ROUTE
    payload["models"] = {m: e6_model(m, a2) for m in A2_MODELS}
    payload["path"] = str(ie.write("icml_e6_frame_order.json", payload, output))
    return payload


# ---------------------------------------------------------------- E7: face-swap sensitivity


def a1_differences(model: str, a1, locked: Mapping[str, Any]) -> tuple:
    """Item differences on A1's composite input: rotation means of real minus mismatch correctness."""
    real, mismatch = a1.load(model, "real"), a1.load(model, "mismatch")
    ids = sorted(real[0])
    R = np.array([[float(bool(run[k]["correct"])) for k in ids] for run in real])
    M = np.array([[float(bool(run[k]["correct"])) for k in ids] for run in mismatch])
    d = R.mean(axis=0) - M.mean(axis=0)
    if abs(d.mean() - locked[model]["delta_real_minus_mismatch"]) > 1e-12:
        raise SystemExit(f"{model} A1: delta {d.mean()} is not the locked {locked[model]['delta_real_minus_mismatch']}")
    return d, [ie.actor_of(k) for k in ids]


def a3_differences(model: str, a3, locked: Mapping[str, Any]) -> tuple:
    rows = a3.read_cells(ROOT / ie.A3_CELLS.format(m=model))["rows"]
    ids, R, M, _, _, _ = ie.a3_matrices(rows, a3)
    d = R.mean(axis=0) - M.mean(axis=0)
    if abs(d.mean() - locked[model]["delta_real_minus_mismatch"]) > 1e-12:
        raise SystemExit(f"{model} A3: delta {d.mean()} is not the locked {locked[model]['delta_real_minus_mismatch']}")
    return d, [ie.actor_of(k) for k in ids]


def sensitivity(d: np.ndarray, actors: Sequence[str], rng: np.random.Generator, *,
                shifts: Sequence[float] = E7_SHIFTS, studies: int = E7_STUDIES, n_signs: int = E7_SIGNS,
                n_boot: int = E7_BOOT, alphas: Sequence[float] = (HOLM_STRICT, HOLM_LENIENT)) -> Dict[str, Any]:
    """Power of the frozen face-dependence rule against a true delta s, by the shift model.

    Item differences are centred on zero and moved by s. Each simulated study resamples whole actors with
    replacement. The rule: one-sided sign-flip P over actor totals below alpha, and an actor-bootstrap 95%
    interval above zero. With actor sums G and item counts N, totals are G + s N, so every shift is scored
    from the same draws.
    """
    d = np.asarray(d, float)
    actors = np.asarray(actors)
    levels = sorted(set(actors.tolist()))
    centred = d - d.mean()
    G_all = np.array([centred[actors == a].sum() for a in levels])
    N_all = np.array([float((actors == a).sum()) for a in levels])
    k = len(levels)
    s = np.asarray(shifts, float)
    signs = rng.choice([-1.0, 1.0], size=(n_signs, k))
    hits = {a: np.zeros(s.size) for a in alphas}
    for _ in range(studies):
        draw = rng.integers(0, k, k)
        G, N = G_all[draw], N_all[draw]
        SG, SN = signs @ G, signs @ N
        exceed = (SG[:, None] - G.sum()) >= s[None, :] * (N.sum() - SN[:, None])
        p = (exceed.sum(axis=0) + 1) / (n_signs + 1)
        boot = rng.integers(0, k, (n_boot, k))
        lower = np.quantile(G[boot].sum(axis=1) / N[boot].sum(axis=1), 0.025) + s
        for a in alphas:
            hits[a] += (p < a) & (lower > 0)
    out: Dict[str, Any] = {"shifts": [float(x) for x in s]}
    for a in alphas:
        power = hits[a] / studies
        above = np.flatnonzero(power >= E7_POWER)
        out[f"alpha_{a:.4f}"] = {
            "alpha": a,
            "power": [float(x) for x in power],
            "minimum_detectable_delta_80": float(s[above[0]]) if above.size else None,
        }
    return out


def normal_check(d: np.ndarray, actors: Sequence[str], alpha: float) -> Dict[str, float]:
    """(z at 1 - alpha + z at .80) times the actor-bootstrap SD of the observed delta (10,000 draws, seed 42)."""
    actors = np.asarray(actors)
    levels = sorted(set(actors.tolist()))
    groups = [np.flatnonzero(actors == a) for a in levels]
    rng = np.random.default_rng(SEED)
    means = np.array([d[np.concatenate([groups[i] for i in rng.integers(0, len(levels), len(levels))])].mean()
                      for _ in range(N_BOOT)])
    sd = float(means.std(ddof=1))
    z = NormalDist().inv_cdf
    return {"bootstrap_sd": sd, "alpha": alpha, "approximate_mdd_80": (z(1 - alpha) + z(E7_POWER)) * sd}


def run_e7(output: Path | None = None, *, studies: int = E7_STUDIES) -> Dict[str, Any]:
    a1, a3 = ie.frozen_a1(), ie.frozen_a3()
    locked = {"composite_input_A1": json.loads(ie.A1_SUMMARY.read_text(encoding="utf-8")),
              "single_face_A3": json.loads(ie.A3_SUMMARY.read_text(encoding="utf-8"))}
    a1_files = [ROOT / a1.EVAL.format(m=m, r=r, c=c) for m in ie.MODELS for r in ie.ROTATIONS for c in ("real", "mismatch")]
    payload = header(
        "E7: the smallest face-swap delta the frozen face-dependence rule detects with 80% power, with these items "
        "and actors, by simulation under a shift model, beside the observed delta",
        [ie.A1_SUMMARY, ie.A3_SUMMARY, *a1_files, *[ROOT / ie.A3_CELLS.format(m=m) for m in ie.MODELS]],
    )
    payload["simulation"] = {
        "studies_per_shift": studies, "sign_patterns": E7_SIGNS, "bootstrap_draws": E7_BOOT, "seed": SEED,
        "shift_model": "item differences centred on zero, then moved by the shift; whole actors resampled",
        "rule": "one-sided sign-flip P over actor totals below alpha, and actor-bootstrap 95% interval above zero",
        "alphas": {"strictest Holm step, three models": HOLM_STRICT, "most lenient Holm step": HOLM_LENIENT},
    }
    rng = np.random.default_rng(SEED)
    loaders = {"composite_input_A1": lambda m: a1_differences(m, a1, locked["composite_input_A1"]),
               "single_face_A3": lambda m: a3_differences(m, a3, locked["single_face_A3"])}
    for name, loader in loaders.items():
        block: Dict[str, Any] = {}
        for m in ie.MODELS:
            d, actors = loader(m)
            result = sensitivity(d, actors, rng, studies=studies)
            result.update(
                n_items=int(d.size), n_actors=len(set(actors)),
                observed_delta_locked=locked[name][m]["delta_real_minus_mismatch"],
                normal_check={f"alpha_{a:.4f}": normal_check(d, actors, a) for a in (HOLM_STRICT, HOLM_LENIENT)},
            )
            block[m] = result
        payload[name] = block
    payload["path"] = str(ie.write("icml_e7_face_swap_sensitivity.json", payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("analysis", choices=("e6", "e7"))
    args = parser.parse_args(argv)
    result = {"e6": run_e6, "e7": run_e7}[args.analysis]()
    print(result["path"])


if __name__ == "__main__":
    main()
