#!/usr/bin/env python
"""Exploratory E27 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 132).

A planted shortcut that prototypical expressions cannot reveal: Proposition 1 in a fine-tuned VLM. Two more
fine-tunes of E26's model, with E26's settings, run by E26's own training and scoring functions:
- shortcut: E26's human labels, except that every training configuration with AU17 (chin raiser) present is
  labelled Happy. No classic prototype contains AU17, and people's AU17 effect on Happy is negative.
- seed2: E26's human fine-tune with another seed, to show how far two copies trained alike differ.
Both score E26's held-out renders (photo-B, avatar-B). The untuned model, E26's three fine-tunes and these two
then score the prototypes and neutral faces of both carriers. Nothing here writes into an A4, A10, E25 or E26
output, and no locked number changes.

    # Mac: the prototype scoring manifest, from E25's manifests
    python research/scripts/icml_e27_shortcut.py manifest
    # cluster, GPU (slurm_jobs/icml_e27_gpu.sh)
    python research/scripts/icml_e27_shortcut.py train --condition shortcut
    python research/scripts/icml_e27_shortcut.py score --condition shortcut --carrier photo --shard 0 --n_shards 2
    python research/scripts/icml_e27_shortcut.py prototypes
    # Mac, once every planned cell is pulled
    python research/scripts/icml_e27_shortcut.py analyse
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_photoreal as e25  # noqa: E402
import icml_e26_finetune as e26  # noqa: E402

DECISION = "DECISIONS 2026-12-25, exploratory E27 (decisions table row 132)"
OUT_DIR = Path(os.environ.get("E27_OUT", str(ROOT / "results/icml_e27")))  # adapters, cells: never committed
E26_DIR = e26.OUT_DIR                                                    # E26's adapters, for the prototypes
PROTO_MANIFEST = ROOT / "research/reproduction/icml_e27_prototypes.csv"
SUMMARY = ROOT / "research/reproduction/icml_e27_shortcut.json"

CONDITIONS = ("shortcut", "seed2")
PLANTED = "AU17"
PLANTED_LABEL = "happy"
SEED2 = 20261227
PROTO_CONDITIONS = ("base", "human", "shuffled", "permuted", "shortcut", "seed2")
PROTO_SETS = {"avatar": ("prototype_avatar", "neutral_avatar"),
              "photo": ("prototype", "neutral", "prototype_extra", "neutral_extra")}
MATCH_MARGIN = 0.05
PROTO_DRAWS = 2000


def planted(au_json: str) -> bool:
    """Is any column of the planted family above zero?"""
    return any(c[:4] == PLANTED and float(v) > 0 for c, v in json.loads(au_json).items())


def examples(condition: str):
    """(image id, label counts) per half-A configuration: E26's human scheme, with the planted rule for
    'shortcut'. The images are always A4's renders."""
    from scripts import a4_design as d

    if condition not in CONDITIONS:
        raise SystemExit(f"E27 has no condition {condition!r}")
    happy = list(d.HUMAN_LABELS["basic"]).index(PLANTED_LABEL)
    out = []
    for r in e26.read_csv(e26.TRAIN_MANIFEST):
        counts = np.array(json.loads(r["s1_counts"]), float)
        if condition == "shortcut" and planted(r["au_json"]):
            counts = np.eye(len(counts))[happy]
        out.append((r["stim_id"], counts))
    return out


def train_settings(condition: str) -> Dict[str, Any]:
    return dict(e26.TRAIN, seed=SEED2) if condition == "seed2" else dict(e26.TRAIN)


@contextlib.contextmanager
def as_e26(condition: str):
    """Run E26's own functions with E27's labels, seed and output folder; restored afterwards."""
    names = ("OUT_DIR", "CONDITIONS", "examples", "TRAIN", "DECISION")
    saved = {k: getattr(e26, k) for k in names}
    e26.OUT_DIR, e26.CONDITIONS, e26.examples = OUT_DIR, tuple(saved["CONDITIONS"]) + CONDITIONS, examples
    e26.TRAIN, e26.DECISION = train_settings(condition), DECISION
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(e26, k, v)


# --------------------------------------------------------------------------
# The prototype manifest (Mac)
# --------------------------------------------------------------------------


def proto_rows(main: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]],
               avatar: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in avatar:
        if r["set"] in PROTO_SETS["avatar"]:
            out.append({"carrier": "avatar", "set": r["set"], "stim_id": r["stim_id"], "face": r["identity"],
                        "gender": r["gender"], "prototype": r["prototype"] if r["set"] == "prototype_avatar" else "",
                        "au_json": r["au_json"]})
    for r in [*main, *b]:
        if r["set"] in PROTO_SETS["photo"]:
            out.append({"carrier": "photo", "set": r["set"], "stim_id": r["stim_id"], "face": r["photo"],
                        "gender": r["gender"], "prototype": r["prototype"], "au_json": r["au_json"]})
    keys = [(r["carrier"], r["stim_id"]) for r in out]
    if len(set(keys)) != len(keys):
        raise SystemExit("a prototype render is listed twice")
    return sorted(out, key=lambda r: (r["carrier"], r["stim_id"]))


def run_manifest(args: argparse.Namespace) -> None:
    rows = proto_rows(e25.read_manifest(e25.MANIFEST), e25.read_manifest(e25.MANIFEST_B),
                      e25.read_manifest(e25.MANIFEST_AVATAR))
    e26.write_or_compare(PROTO_MANIFEST, rows)


# --------------------------------------------------------------------------
# Training and held-out scoring (cluster, GPU): E26's functions
# --------------------------------------------------------------------------


def run_train(args: argparse.Namespace) -> None:
    with as_e26(args.condition):
        e26.run_train(args)


def run_score(args: argparse.Namespace) -> None:
    with as_e26(args.condition):
        e26.run_score(args)


# --------------------------------------------------------------------------
# Prototype scoring (cluster, GPU)
# --------------------------------------------------------------------------


def planned_proto(rows: Sequence[Mapping[str, Any]], carriers: Sequence[str]) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for r in rows:
        if r["carrier"] in carriers:
            for rotation in d.rotations("basic"):
                yield {"stim_id": r["stim_id"], "carrier": r["carrier"], "task": "basic", "rotation": rotation,
                       "readout": "mcq"}


def proto_key(cell: Mapping[str, Any]) -> tuple:
    return (cell["carrier"], *e25.cell_key(cell))


def adapter_of(condition: str) -> Optional[Path]:
    if condition == "base":
        return None
    return (E26_DIR if condition in e26.CONDITIONS else OUT_DIR) / "adapters" / condition


def checked_adapter(condition: str) -> Dict[str, str]:
    folder = adapter_of(condition)
    record = json.loads((folder.parent.parent / f"train_{condition}.json").read_text(encoding="utf-8"))
    got = {p.name: e26.sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}
    if got != record["adapter_sha256"]:
        raise SystemExit(f"{folder} is not the adapter the training record names.")
    return got


def proto_path(condition: str) -> Path:
    return OUT_DIR / "cells" / f"proto_{condition}.jsonl"


def run_prototypes(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel

    from scripts import a10_run

    rows = e26.read_csv(PROTO_MANIFEST)
    carriers = args.carriers.split(",")
    stores = {"photo": e25.Renders() if "photo" in carriers else None,
              "avatar": e25.AvatarRenders() if "avatar" in carriers else None}
    for condition in args.conditions.split(","):
        out = proto_path(condition)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = a10_run.resume(out, proto_key)
        todo = [c for c in planned_proto(rows, carriers) if proto_key(c) not in done]
        if not todo:
            print(condition, "complete", flush=True)
            continue
        hashes = checked_adapter(condition) if condition != "base" else None
        handle = e26.load_handle(args.dtype, args.device)
        if hashes is not None:
            handle.model = PeftModel.from_pretrained(handle.model, adapter_of(condition)).merge_and_unload().eval()
        where = a10_run.cell_context(handle, args.dtype)
        written, tick = 0, time.time()
        with out.open("a", encoding="utf-8") as sink:
            for cell in todo:
                cell.update(model=e26.MODEL, condition=condition, proto_sha256=e26.sha256(PROTO_MANIFEST),
                            adapter_sha256=hashes, **where)
                image = stores[cell["carrier"]].image(cell["stim_id"])
                sink.write(json.dumps(a10_run.score_render_cell(handle, cell, image, "grey")) + "\n")
                sink.flush()
                written += 1
                if args.max_cells and written >= args.max_cells:
                    break
        print(f"{condition}: {written} cells in {time.time() - tick:.0f} s", flush=True)
        del handle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Analysis (Mac)
# --------------------------------------------------------------------------


def proto_answers(cells: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], an) -> Dict[str, Dict[str, np.ndarray]]:
    """Per carrier, each prototype or neutral render's mean option probabilities over the rotations."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for carrier in PROTO_SETS:
        mine = [c for c in cells if c["carrier"] == carrier]
        resp = an.stimulus_responses(mine, "basic")
        wanted = [r["stim_id"] for r in rows if r["carrier"] == carrier]
        if set(resp) != set(wanted):
            return {}
        out[carrier] = resp
    return out


def complete_proto(condition: str, rows: Sequence[Mapping[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    path = proto_path(condition)
    if not path.exists():
        return None
    got: Dict[tuple, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("condition") != condition:
                raise SystemExit(f"prototypes {condition}: a cell is not ok or names another condition")
            got.setdefault(proto_key(r), r)
    planned = {proto_key(c) for c in planned_proto(rows, tuple(PROTO_SETS))}
    return list(got.values()) if set(got) == planned else None


def prototype_table(answers: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], rows: Sequence[Mapping[str, Any]],
                    labels: Sequence[str], rng: np.random.Generator) -> Dict[str, Any]:
    """Accuracy per condition, and agreement and total variation with the human fine-tune, on the emotion
    prototypes of each carrier; differences with intervals that resample prototypes."""
    out: Dict[str, Any] = {}
    for carrier in PROTO_SETS:
        protos = [r for r in rows if r["carrier"] == carrier and r["prototype"]]
        ids = [r["stim_id"] for r in protos]
        truth = np.array([labels.index(r["prototype"]) for r in protos])
        have = {c: np.vstack([a[carrier][s] for s in ids]) for c, a in answers.items() if carrier in a}
        block: Dict[str, Any] = {"n_prototypes": len(ids), "accuracy": {}, "with_human": {}}
        for c, P in have.items():
            block["accuracy"][c] = float(np.mean(P.argmax(1) == truth))
        if "human" in have:
            H = have["human"]
            draws = rng.integers(0, len(ids), size=(PROTO_DRAWS, len(ids)))
            for c, P in have.items():
                if c == "human":
                    continue
                same = P.argmax(1) == H.argmax(1)
                tv = 0.5 * np.abs(P - H).sum(1)
                acc = (P.argmax(1) == truth).astype(float) - (H.argmax(1) == truth).astype(float)
                block["with_human"][c] = {
                    "agreement": float(same.mean()), "mean_total_variation": float(tv.mean()),
                    "accuracy_minus_human": float(acc.mean()),
                    "accuracy_minus_human_ci": [float(v) for v in np.percentile(acc[draws].mean(1), [2.5, 97.5])],
                    "agreement_ci": [float(v) for v in np.percentile(same[draws].mean(1), [2.5, 97.5])]}
        out[carrier] = block
    return out


def reading_1(table: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for carrier, block in table.items():
        w = block["with_human"]
        if "shortcut" not in w or "seed2" not in w:
            out[carrier] = None
            continue
        agree = w["shortcut"]["agreement"] >= w["seed2"]["agreement"] - MATCH_MARGIN
        acc = abs(w["shortcut"]["accuracy_minus_human"]) <= abs(w["seed2"]["accuracy_minus_human"]) + MATCH_MARGIN
        out[carrier] = "prototypes do not tell the copies apart" if agree and acc else "prototypes tell the copies apart"
    return out


def planted_effect(P, X, gender, groups, lam, an, rng, draws: int) -> Dict[str, Any]:
    """The planted family's effect on Happy in the fitted twelve-family matrix (before the common component
    is removed), with an interval from draws that resample distinct renders."""
    import icml_e25_analyse as A
    from scripts import a4_design as d

    row = list(d.HUMAN_LABELS["basic"]).index(PLANTED_LABEL)
    col = e25.MF_FAMILIES.index(PLANTED)

    def value(i):
        return float(A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an)[row, col])

    point = value(np.arange(len(P)))
    boot = [value(A.grouped_draw(groups, rng)) for _ in range(draws)]
    return {"effect": point, "ci": A.interval(np.array(boot))}


def statement(r1: Optional[str], r2: Optional[Mapping[str, Any]]) -> Optional[str]:
    if r1 is None or r2 is None:
        return None
    if r1 != "prototypes do not tell the copies apart":
        return "the planted rule also changed answers on prototypes; E27 does not demonstrate Proposition 1 on this carrier"
    if e26.passes(r2):
        return ("two fine-tuned copies of one VLM answer prototypical expressions alike, yet one uses a facial "
                "action as people do not; CEA tells them apart")
    return "CEA did not detect a planted shortcut on this carrier"


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_exploratory as ie

    an, d = A.frozen()
    store = A.human_store()
    rng = np.random.default_rng(SEED2)
    labels = list(d.HUMAN_LABELS["basic"])
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    rows_proto = e26.read_csv(PROTO_MANIFEST)
    targets = e26.s2_target(an, store)
    summary: Dict[str, Any] = {"what": "E27: a planted shortcut that prototypical expressions cannot reveal",
                               "exploratory": True, "defined_in": DECISION, "model": e26.MODEL,
                               "planted": {"family": PLANTED, "label": PLANTED_LABEL}, "seed2": SEED2,
                               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__))}
    # Reading 5: the planted family never varies on the prototype set
    summary["reading_5_planted_family_on_prototypes"] = {
        "renders_with_planted_family": int(sum(planted(r["au_json"]) for r in rows_proto)),
        "reading": "no analysis of prototype answers can estimate the planted family's effect"
        if not any(planted(r["au_json"]) for r in rows_proto) else "the planted family occurs on a prototype"}
    # held-out renders: E26's human fine-tune (E26's folder) beside E27's two
    resp: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    missing = []
    for condition in ("human", *CONDITIONS):
        for carrier in e26.CARRIERS:
            if condition == "human":
                cells = e26.complete_cells("human", carrier, rows_eval)
            else:
                with as_e26(condition):
                    cells = e26.complete_cells(condition, carrier, rows_eval)
            if cells is None:
                missing.append(f"{condition}/{carrier}")
                continue
            resp.setdefault(condition, {})[carrier] = e26.responses(cells, an)
    estimates: Dict[str, Any] = {}
    paired: Dict[str, Any] = {}
    effects: Dict[str, Any] = {}
    for carrier in e26.CARRIERS:
        for ds in e26.DATASETS:
            lam = an.human_matrix(store, ds)[1]
            T = {"S2": targets[ds]["S2"], "locked": targets[ds]["locked"]}
            design = {}
            for name, block in resp.items():
                if carrier not in block:
                    continue
                P, X, gender, groups = e26.design_for(rows_eval, carrier, ds, block[carrier], an)
                design[name] = (P, X, gender, groups)
                entry, _ = A.estimate_multi(P, X, gender, groups, lam, T, labels, an, rng)
                estimates.setdefault(name, {}).setdefault(carrier, {})[ds] = entry
                effects.setdefault(name, {}).setdefault(carrier, {})[ds] = planted_effect(
                    P, X, gender, groups, lam, an, rng, A.BOOTSTRAP_DRAWS)
            key = f"{carrier}:{ds}"
            for other, label in (("shortcut", "reading_2_human_minus_shortcut"), ("seed2", "reading_3_human_minus_seed2")):
                if "human" in design and other in design:
                    P1, X, gender, groups = design["human"]
                    paired.setdefault(label, {})[key] = e26.paired(P1, design[other][0], X, gender, groups, lam,
                                                                   T["S2"], T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
    # prototypes
    answers: Dict[str, Any] = {}
    for condition in PROTO_CONDITIONS:
        cells = complete_proto(condition, rows_proto)
        got = proto_answers(cells, rows_proto, an) if cells is not None else {}
        if got:
            answers[condition] = got
        else:
            missing.append(f"prototypes/{condition}")
    table = prototype_table(answers, rows_proto, labels, rng)
    r1 = reading_1(table)
    summary.update(missing=missing, estimates=estimates, paired=paired, reading_4_planted_effect=effects,
                   prototypes=table, reading_1=r1)
    summary["statements"] = {f"{c}:{ds}": statement(r1.get(c), paired.get("reading_2_human_minus_shortcut", {}).get(f"{c}:{ds}"))
                             for c in e26.CARRIERS for ds in e26.DATASETS}
    for condition in CONDITIONS:
        record = OUT_DIR / f"train_{condition}.json"
        if record.exists():
            r = json.loads(record.read_text(encoding="utf-8"))
            summary.setdefault("training", {})[condition] = {
                "steps": r["steps"], "seed": r["settings"]["seed"], "loss_first_50": float(np.mean(r["loss_per_step"][:50])),
                "loss_last_50": float(np.mean(r["loss_per_step"][-50:])), "adapter_sha256": r["adapter_sha256"]}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("manifest")
    p = sub.add_parser("train")
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_examples", type=int, default=0, help="smoke tests only")
    p = sub.add_parser("score")
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--carrier", required=True, choices=e26.CARRIERS)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n_shards", type=int, required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, default=0)
    p = sub.add_parser("prototypes")
    p.add_argument("--conditions", default=",".join(PROTO_CONDITIONS))
    p.add_argument("--carriers", default=",".join(PROTO_SETS))
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, default=0, help="smoke tests only")
    sub.add_parser("analyse")
    args = parser.parse_args(argv)
    if args.step == "analyse":
        run_analyse()
        return
    {"manifest": run_manifest, "train": run_train, "score": run_score, "prototypes": run_prototypes}[args.step](args)


if __name__ == "__main__":
    main()
