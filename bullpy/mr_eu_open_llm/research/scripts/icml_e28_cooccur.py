#!/usr/bin/env python
"""Exploratory E28 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 133), with additions to E26
and E27 defined in the same entry, before any E26, E27 or E28 result exists.

E28 asks whether co-occurring cues hide a difference in cue use in a trained VLM, as Proposition 1 says, and how
large a planted rule must be for CEA to see it. Five more fine-tunes of E26's model, with E26's settings, run by
E26's own training and scoring functions:
- smile12: E26's human labels, except that Happy is given exactly when AU12 (lip corner puller) is present;
- smile6: the same with AU06 (cheek raiser). The two co-occur in the happy prototype and in natural smiles;
- shortcut25, shortcut50: E27's planted rule (AU17 labelled Happy) on a quarter or a half of the AU17
  configurations, chosen by a hash;
- shuffled2: E26's shuffled fine-tune with another seed.
Additions to E26 and E27: every model scores natural face crops (the EU-Emotion clips with a basic-emotion label,
and neutral clips, through A3's face loader) and E27's prototype set; E26's human and shuffled fine-tunes score
their own training renders (in-sample CEA). Nothing here writes into an A4, A10, E25, E26 or E27 output.

    # Mac: the natural-crop manifest, from the EU-Emotion manifest and E24's crop-frame detector rows
    python research/scripts/icml_e28_cooccur.py manifest
    # cluster, GPU (slurm_jobs/icml_e28_gpu.sh)
    python research/scripts/icml_e28_cooccur.py train --condition smile12
    python research/scripts/icml_e28_cooccur.py score --condition smile12 --carrier photo --shard 0 --n_shards 2
    python research/scripts/icml_e28_cooccur.py insample --condition human --shard 0 --n_shards 3
    python research/scripts/icml_e28_cooccur.py prototypes
    python research/scripts/icml_e28_cooccur.py natural            # needs A3's cv2 4.11 overlay
    # Mac, once every planned cell is pulled
    python research/scripts/icml_e28_cooccur.py analyse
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
import icml_e27_shortcut as e27  # noqa: E402

DECISION = "DECISIONS 2026-12-25, exploratory E28 and additions to E26 and E27 (decisions table row 133)"
OUT_DIR = Path(os.environ.get("E28_OUT", str(ROOT / "results/icml_e28")))  # adapters, cells: never committed
E27_DIR = e27.OUT_DIR
NATURAL_MANIFEST = ROOT / "research/reproduction/icml_e28_natural.csv"
SUMMARY = ROOT / "research/reproduction/icml_e28_cooccur.json"
EU_MANIFEST = ROOT / "data/eu_emotions_full_manifest.json"
CROP_ROWS = ROOT / "results/icml_e24/crop_frame_rows.csv"

CONDITIONS = ("smile12", "smile6", "shortcut25", "shortcut50", "shuffled2")
TRIGGER = {"smile12": "AU12", "smile6": "AU06"}
DOSE = {"shortcut25": 0.25, "shortcut50": 0.50}
SEED2 = 20261227
ALL_MODELS = ("base", "human", "shuffled", "permuted", "shortcut", "seed2", *CONDITIONS)
INSAMPLE = ("human", "shuffled")
NATURAL_LABELS = {"Afraid": "fear", "Angry": "anger", "Disgusted": "disgust", "Happy": "happy", "Sad": "sadness",
                  "Surprised": "surprise", "Neutral": ""}
EQUIVALENCE_MARGIN = 0.10
ACCURACY_FLOOR = 0.50
DRAWS = 2000


def present(au_json: str, family: str) -> bool:
    return any(c[:4] == family and float(v) > 0 for c, v in json.loads(au_json).items())


def dosed(stim_id: str, dose: float) -> bool:
    """Is this AU17 configuration among the planted share? A fixed hash, so the 25% set lies inside the 50% set."""
    return int(e26.hash_key("e28-dose", stim_id), 16) % 10_000 < dose * 10_000


def labels_for(condition: str, row: Mapping[str, Any]) -> np.ndarray:
    from scripts import a4_design as d

    labels = list(d.HUMAN_LABELS["basic"])
    happy, other = labels.index("happy"), labels.index("other")
    if condition == "shuffled2":
        return np.array(json.loads(row["shuffled_counts"]), float)
    counts = np.array(json.loads(row["s1_counts"]), float)
    if condition in TRIGGER:
        if present(row["au_json"], TRIGGER[condition]):
            return np.eye(len(counts))[happy]
        counts[happy] = 0.0
        return counts if counts.sum() > 0 else np.eye(len(counts))[other]
    if condition in DOSE:
        if present(row["au_json"], e27.PLANTED) and dosed(row["stim_id"], DOSE[condition]):
            return np.eye(len(counts))[happy]
        return counts
    raise SystemExit(f"E28 has no condition {condition!r}")


def examples(condition: str):
    return [(r["stim_id"], labels_for(condition, r)) for r in e26.read_csv(e26.TRAIN_MANIFEST)]


def train_settings(condition: str) -> Dict[str, Any]:
    return dict(e26.TRAIN, seed=SEED2) if condition == "shuffled2" else dict(e26.TRAIN)


@contextlib.contextmanager
def as_e26(condition: str):
    """E26's functions with E28's labels, seed and output folder; restored afterwards."""
    names = ("OUT_DIR", "CONDITIONS", "examples", "TRAIN", "DECISION")
    saved = {k: getattr(e26, k) for k in names}
    e26.OUT_DIR = OUT_DIR
    e26.CONDITIONS = tuple(saved["CONDITIONS"]) + e27.CONDITIONS + CONDITIONS
    e26.examples, e26.TRAIN, e26.DECISION = examples, train_settings(condition), DECISION
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(e26, k, v)


def run_train(args: argparse.Namespace) -> None:
    with as_e26(args.condition):
        e26.run_train(args)


def run_score(args: argparse.Namespace) -> None:
    with as_e26(args.condition):
        e26.run_score(args)


# --------------------------------------------------------------------------
# Adapters of every fine-tune, and one scoring loop for any image set
# --------------------------------------------------------------------------


def adapter_of(model: str) -> Optional[Path]:
    if model == "base":
        return None
    if model in e26.CONDITIONS:
        return e26.OUT_DIR / "adapters" / model
    if model in e27.CONDITIONS:
        return E27_DIR / "adapters" / model
    if model in CONDITIONS:
        return OUT_DIR / "adapters" / model
    raise SystemExit(f"no model {model!r}")


def checked(model: str) -> Optional[Dict[str, str]]:
    folder = adapter_of(model)
    if folder is None:
        return None
    record = json.loads((folder.parent.parent / f"train_{model}.json").read_text(encoding="utf-8"))
    got = {p.name: e26.sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}
    if got != record["adapter_sha256"]:
        raise SystemExit(f"{folder} is not the adapter the training record names.")
    return got


def score_set(models: Sequence[str], cells_of, image_of, key, path_of, args: argparse.Namespace, extra: Mapping[str, Any]) -> None:
    """For each model: fresh weights, the adapter merged if any, every planned cell not yet written."""
    import torch
    from peft import PeftModel

    from scripts import a10_run

    for model in models:
        out = path_of(model)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = a10_run.resume(out, key)
        todo = [c for c in cells_of() if key(c) not in done]
        if not todo:
            print(model, "complete", flush=True)
            continue
        hashes = checked(model)
        handle = e26.load_handle(args.dtype, args.device)
        if hashes is not None:
            handle.model = PeftModel.from_pretrained(handle.model, adapter_of(model)).merge_and_unload().eval()
        where = a10_run.cell_context(handle, args.dtype)
        written, tick = 0, time.time()
        with out.open("a", encoding="utf-8") as sink:
            for cell in todo:
                cell.update(model=e26.MODEL, condition=model, adapter_sha256=hashes, **extra, **where)
                try:
                    image = image_of(cell)
                except Exception as exc:  # A3's loader raises EditFailure for a clip it cannot read
                    cell.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:200])
                    sink.write(json.dumps(cell) + "\n")
                    continue
                sink.write(json.dumps(a10_run.score_render_cell(handle, cell, image, "grey")) + "\n")
                sink.flush()
                written += 1
                if args.max_cells and written >= args.max_cells:
                    break
        print(f"{model}: {written} cells in {time.time() - tick:.0f} s", flush=True)
        del handle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Natural crops: manifest (Mac) and scoring (cluster)
# --------------------------------------------------------------------------


def basic_label(label: str) -> Optional[str]:
    first = label.split(" Low Intensity")[0]
    return NATURAL_LABELS.get(first)


def natural_rows(trials: Sequence[Mapping[str, Any]], crop_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The EU-Emotion clips with a basic-emotion or neutral label, with LibreFace's occurrence calls at the crop
    frame (E24's rows) for the families the fine-tunes plant or swap."""
    crop = {r["trial_id"]: r for r in crop_rows}
    out = []
    for t in sorted(trials, key=lambda t: t["trial_id"]):
        lab = basic_label(t["label"])
        if lab is None:
            continue
        c = crop[t["trial_id"]]
        out.append({"trial_id": t["trial_id"], "label": t["label"], "basic_label": lab,
                    "au06": int(float(c["lfocc_AU06"]) > 0), "au12": int(float(c["lfocc_AU12"]) > 0),
                    "au17": int(float(c["lfocc_AU17"]) > 0), "crop_frame": int(c["frame_index"])})
    return out


def run_manifest(args: argparse.Namespace) -> None:
    import pandas as pd

    trials = json.loads(EU_MANIFEST.read_text(encoding="utf-8"))["trials"]
    crop = pd.read_csv(CROP_ROWS, dtype=str, keep_default_na=False).to_dict("records")
    e26.write_or_compare(NATURAL_MANIFEST, natural_rows(trials, crop))


def planned_natural(rows: Sequence[Mapping[str, Any]]) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for r in rows:
        for rotation in d.rotations("basic"):
            yield {"stim_id": r["trial_id"], "trial_id": r["trial_id"], "task": "basic", "rotation": rotation,
                   "readout": "mcq"}


def natural_path(model: str) -> Path:
    return OUT_DIR / "cells" / f"natural_{model}.jsonl"


def run_natural(args: argparse.Namespace) -> None:
    from scripts import a10_run

    a10_run.require_decoder()
    rows = e26.read_csv(NATURAL_MANIFEST)
    _items, _by_id, _partners, face = a10_run.a3_inputs()
    score_set(args.models.split(","), lambda: planned_natural(rows), lambda c: face(c["trial_id"]).images[0],
              e25.cell_key, natural_path, args, {"natural_sha256": e26.sha256(NATURAL_MANIFEST)})


# --------------------------------------------------------------------------
# Prototypes and in-sample renders (cluster)
# --------------------------------------------------------------------------


def proto_path(model: str) -> Path:
    return OUT_DIR / "cells" / f"proto_{model}.jsonl"


def run_prototypes(args: argparse.Namespace) -> None:
    rows = e26.read_csv(e27.PROTO_MANIFEST)
    stores = {"photo": e25.Renders(), "avatar": e25.AvatarRenders()}
    score_set(args.models.split(","), lambda: e27.planned_proto(rows, tuple(e27.PROTO_SETS)),
              lambda c: stores[c["carrier"]].image(c["stim_id"]), e27.proto_key, proto_path, args,
              {"proto_sha256": e26.sha256(e27.PROTO_MANIFEST)})


def planned_insample(shard: int, n_shards: int) -> Iterator[Dict[str, Any]]:
    from scripts import a4_design as d

    for sid in sorted({r["stim_id"] for r in e26.read_csv(e26.TRAIN_MANIFEST)}):
        if int(e26.hash_key("score", sid), 16) % n_shards == shard:
            for rotation in d.rotations("basic"):
                yield {"stim_id": sid, "task": "basic", "rotation": rotation, "readout": "mcq"}


def insample_path(model: str, shard: int) -> Path:
    return OUT_DIR / "cells" / f"insample_{model}_{shard}.jsonl"


def run_insample(args: argparse.Namespace) -> None:
    from scripts import a4_run

    if args.condition not in INSAMPLE:
        raise SystemExit(f"in-sample scoring is for {INSAMPLE}")
    store = a4_run.RenderStore(e26.A4_RENDERS)
    score_set([args.condition], lambda: planned_insample(args.shard, args.n_shards), lambda c: store.image(c["stim_id"]),
              e25.cell_key, lambda m: insample_path(m, args.shard), args, {"train_sha256": e26.sha256(e26.TRAIN_MANIFEST)})


# --------------------------------------------------------------------------
# Analysis (Mac)
# --------------------------------------------------------------------------


def read_complete(paths: Sequence[Path], planned: set, key, model: str) -> Optional[List[Dict[str, Any]]]:
    got: Dict[tuple, Dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            return None
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("condition") != model:
                    raise SystemExit(f"{p}: a cell names another model")
                got.setdefault(key(r), r)
    return list(got.values()) if set(got) == planned else None


def answers_of(cells: Sequence[Mapping[str, Any]], an) -> Dict[str, np.ndarray]:
    return an.stimulus_responses([c for c in cells if c.get("status") == "ok"], "basic")


def natural_table(answers: Mapping[str, Mapping[str, np.ndarray]], rows: Sequence[Mapping[str, Any]],
                  labels: Sequence[str], rng: np.random.Generator) -> Dict[str, Any]:
    """Accuracy, and agreement with the human fine-tune, on natural crops with a basic-emotion label, read by
    every model; each pair's agreement also on the crops where its planted or swapped family is present."""
    emo = [r for r in rows if r["basic_label"] and all(r["trial_id"] in a for a in answers.values())]
    ids = [r["trial_id"] for r in emo]
    truth = np.array([labels.index(r["basic_label"]) for r in emo])
    have = {m: np.vstack([a[s] for s in ids]) for m, a in answers.items()}
    out: Dict[str, Any] = {"n_crops": len(ids), "n_missing": sum(1 for r in rows if r["basic_label"]) - len(ids),
                           "accuracy": {m: float(np.mean(P.argmax(1) == truth)) for m, P in have.items()},
                           "pairs": {}}
    draws = rng.integers(0, len(ids), size=(DRAWS, len(ids))) if ids else None
    for a, b, family in (("shortcut", "human", "au17"), ("seed2", "human", None), ("smile12", "smile6", "au06"),
                         ("shortcut50", "human", "au17"), ("shortcut25", "human", "au17")):
        if a not in have or b not in have:
            continue
        same = have[a].argmax(1) == have[b].argmax(1)
        acc = (have[a].argmax(1) == truth).astype(float) - (have[b].argmax(1) == truth).astype(float)
        entry = {"agreement": float(same.mean()), "agreement_ci": [float(v) for v in np.percentile(same[draws].mean(1), [2.5, 97.5])],
                 "accuracy_difference": float(acc.mean()),
                 "accuracy_difference_ci90": [float(v) for v in np.percentile(acc[draws].mean(1), [5, 95])]}
        if family:
            flag = np.array([bool(int(r[family])) for r in emo])
            if a == "smile12":
                flag = np.array([bool(int(r["au06"])) != bool(int(r["au12"])) for r in emo])  # one of the two only
            entry["agreement_where_family"] = float(same[flag].mean()) if flag.any() else None
            entry["agreement_elsewhere"] = float(same[~flag].mean()) if (~flag).any() else None
            entry["n_where_family"] = int(flag.sum())
        out["pairs"][f"{a}_vs_{b}"] = entry
    return out


def equivalence(diff: np.ndarray, rng: np.random.Generator, margin: float = EQUIVALENCE_MARGIN) -> Dict[str, Any]:
    """Two one-sided tests at 5% by the bootstrap: equivalent if the 90% interval of the mean lies within the margin."""
    draws = rng.integers(0, len(diff), size=(DRAWS, len(diff)))
    lo, hi = np.percentile(diff[draws].mean(1), [5, 95])
    return {"difference": float(diff.mean()), "ci90": [float(lo), float(hi)], "margin": margin,
            "equivalent": bool(-margin < lo and hi < margin)}


def proto_pairs(answers: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], rows: Sequence[Mapping[str, Any]],
                labels: Sequence[str], rng: np.random.Generator) -> Dict[str, Any]:
    """E27 additions (s) and (t) and E28's Reading 1 on prototypes: accuracy equivalence and the floor."""
    out: Dict[str, Any] = {}
    for carrier in e27.PROTO_SETS:
        protos = [r for r in rows if r["carrier"] == carrier and r["prototype"]]
        ids = [r["stim_id"] for r in protos]
        truth = np.array([labels.index(r["prototype"]) for r in protos])
        have = {m: np.vstack([a[carrier][s] for s in ids]) for m, a in answers.items() if carrier in a}
        block: Dict[str, Any] = {"accuracy": {m: float(np.mean(P.argmax(1) == truth)) for m, P in have.items()}}
        if "human" in have:
            block["human_above_floor"] = bool(block["accuracy"]["human"] >= ACCURACY_FLOOR)
        for a, b in (("shortcut", "human"), ("seed2", "human"), ("smile12", "smile6"), ("shortcut50", "human"),
                     ("shortcut25", "human")):
            if a in have and b in have:
                acc = (have[a].argmax(1) == truth).astype(float) - (have[b].argmax(1) == truth).astype(float)
                block[f"{a}_vs_{b}"] = {"agreement": float(np.mean(have[a].argmax(1) == have[b].argmax(1))),
                                        "accuracy_equivalence": equivalence(acc, rng)}
        out[carrier] = block
    return out


def effect_on_happy(P, X, gender, groups, lam, family: str, an, rng, draws: int) -> Dict[str, Any]:
    import icml_e25_analyse as A
    from scripts import a4_design as d

    row = list(d.HUMAN_LABELS["basic"]).index("happy")
    col = e25.MF_FAMILIES.index(family)

    def value(i):
        return float(A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an)[row, col])

    return {"effect": value(np.arange(len(P))), "ci": A.interval(np.array([value(A.grouped_draw(groups, rng)) for _ in range(draws)]))}


def statistic(kind: str, tau12: np.ndarray, human12: np.ndarray, an) -> float:
    """The three statistics of Readings 2, 2b and 2c (addition of 22:47 UTC): residual CEA, raw CEA, Happy-row cosine."""
    import icml_e25_analyse as A
    from scripts import a4_design as d

    if kind == "residual":
        return A.residual12(tau12, human12, an)
    if kind == "raw":
        return float(an.cosine(tau12, human12))
    if kind == "happy_row":
        row = list(d.HUMAN_LABELS["basic"]).index("happy")
        a, b = np.asarray(tau12, float)[row], np.asarray(human12, float)[row]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")
    raise ValueError(kind)


def paired_stat(kind: str, P1, P2, X, gender, groups, lam, H, an, rng, draws: int) -> Dict[str, Any]:
    """statistic(P1) - statistic(P2) against one target on the same render draws (E26's paired design)."""
    import icml_e25_analyse as A

    def value(P, i):
        return statistic(kind, A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an), H, an)

    everything = np.arange(len(P1))
    diffs = []
    for _ in range(draws):
        i = A.grouped_draw(groups, rng)
        diffs.append(value(P1, i) - value(P2, i))
    return {"difference": value(P1, everything) - value(P2, everything), "ci": A.interval(np.array(diffs))}


def single_stat(kind: str, P, X, gender, groups, lam, H, an, rng, draws: int) -> Dict[str, Any]:
    import icml_e25_analyse as A

    def value(i):
        return statistic(kind, A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an), H, an)

    return {"value": value(np.arange(len(P))), "ci": A.interval(np.array([value(A.grouped_draw(groups, rng)) for _ in range(draws)]))}


def happy_by_group(P: np.ndarray, X: np.ndarray, an) -> Dict[str, Any]:
    """Mean probability of Happy on held-out renders by AU06 and AU12 presence, and by AU17 presence (for a figure)."""
    from scripts import a4_design as d

    happy = list(d.HUMAN_LABELS["basic"]).index("happy")
    fam = np.array([c[:4] for c in an.hae.AU_COLS])

    def has(f):
        return X[:, fam == f].max(1) > 0

    a6, a12, a17 = has("AU06"), has("AU12"), has("AU17")
    groups = {"neither": ~a6 & ~a12, "au06_only": a6 & ~a12, "au12_only": ~a6 & a12, "both": a6 & a12,
              "au17_absent": ~a17, "au17_present": a17}
    return {k: {"mean_happy": float(P[m, happy].mean()) if m.any() else None, "n_rows": int(m.sum())} for k, m in groups.items()}


def s1_target(an, store) -> Dict[str, np.ndarray]:
    """S1's twelve-family matrix per basic dataset, by the steps of E26's S2 target (the observers trained on)."""
    import human_au_effects as hae
    import icml_e25_analyse as A

    frames, _ = hae.load_zip(e26.SNOEK_ZIP)
    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    idx = A.family_index(an)
    out = {}
    for ds in e26.DATASETS:
        frame, label_col = frames[ds]
        s1 = frame[[e26.observer_half(ds, s) == "S1" for s in frame["sub"]]]
        lam = an.human_matrix(store, ds)[1]
        _subs, _fitted, own = A.subject_fits(s1, hae.LABEL_ORDER[label_col], label_col, lam)
        out[ds] = own[:, :, fam][:, :, idx].mean(axis=0)
    return out


def reading_1_pair(block: Mapping[str, Any], pair: str, baseline: str = "seed2_vs_human") -> Optional[str]:
    """E27's Reading 1 rule for any pair, against the replicate pair."""
    w, base = block.get(pair), block.get(baseline)
    if w is None or base is None:
        return None
    agree = w["agreement"] >= base["agreement"] - e27.MATCH_MARGIN
    acc = abs(w["accuracy_equivalence"]["difference"]) <= abs(base["accuracy_equivalence"]["difference"]) + e27.MATCH_MARGIN
    return "prototypes do not tell the copies apart" if agree and acc else "prototypes tell the copies apart"


def held_out(model: str, carrier: str, rows_eval) -> Optional[List[Dict[str, Any]]]:
    if model in e26.CONDITIONS:
        return e26.complete_cells(model, carrier, rows_eval)
    ctx = e27.as_e26(model) if model in e27.CONDITIONS else as_e26(model)
    with ctx:
        return e26.complete_cells(model, carrier, rows_eval)


def proto_cells(model: str, rows_proto) -> Optional[List[Dict[str, Any]]]:
    if model in CONDITIONS:
        planned = {e27.proto_key(c) for c in e27.planned_proto(rows_proto, tuple(e27.PROTO_SETS))}
        return read_complete([proto_path(model)], planned, e27.proto_key, model)
    return e27.complete_proto(model, rows_proto)


def run_analyse(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_exploratory as ie
    import icml_exploratory_e16_e17 as e1617

    an, d = A.frozen()
    store = A.human_store()
    rng = np.random.default_rng(SEED2 + 1)
    labels = list(d.HUMAN_LABELS["basic"])
    other = labels.index("other")
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    rows_proto = e26.read_csv(e27.PROTO_MANIFEST)
    rows_nat = e26.read_csv(NATURAL_MANIFEST)
    rows_train = e26.read_csv(e26.TRAIN_MANIFEST)
    s2 = e26.s2_target(an, store)
    s1 = s1_target(an, store)
    summary: Dict[str, Any] = {"what": "E28 (co-occurring cues, planted doses, shuffled replicate) and additions to E26 and E27",
                               "exploratory": True, "defined_in": DECISION, "model": e26.MODEL,
                               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__))}
    missing: List[str] = []
    # held-out renders: every model
    resp: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    base_photo, _ = A.e25_cells(e26.MODEL)
    resp["base"] = {"avatar": e26.responses(e1617.panel_rows("a4", e26.MODEL, e26.read_csv(e26.A4_MANIFEST)), an)}
    if base_photo:
        resp["base"]["photo"] = e26.responses(base_photo, an)
    for model in ALL_MODELS[1:]:
        for carrier in e26.CARRIERS:
            cells = held_out(model, carrier, rows_eval)
            if cells is None:
                missing.append(f"{model}/{carrier}")
                continue
            resp.setdefault(model, {})[carrier] = e26.responses(cells, an)
    estimates: Dict[str, Any] = {}
    effects: Dict[str, Any] = {}
    paired: Dict[str, Any] = {}
    abstention: Dict[str, Any] = {}
    paired_other: Dict[str, Any] = {}  # Readings 2b and 2c (addition of 22:47 UTC)
    happy_rows: Dict[str, Any] = {}
    figure_table: Dict[str, Any] = {}
    other_pairs = (("smile12", "smile6", "smile12_minus_smile6"), ("human", "shortcut", "human_minus_shortcut"),
                   ("human", "shortcut50", "human_minus_shortcut50"), ("human", "shortcut25", "human_minus_shortcut25"))
    rule_models = ("base", "human", "smile12", "smile6", "shortcut", "shortcut50", "shortcut25")
    pairs = (("smile12", "smile6", "e28_reading_2_smile12_minus_smile6"), ("human", "shortcut50", "dose_human_minus_shortcut50"),
             ("human", "shortcut25", "dose_human_minus_shortcut25"), ("shuffled", "shuffled2", "shuffled_minus_shuffled2"),
             ("human", "shuffled2", "e26_reading_1_with_second_shuffled_seed"))
    for carrier in e26.CARRIERS:
        for ds in e26.DATASETS:
            lam = an.human_matrix(store, ds)[1]
            T = {"S2": s2[ds]["S2"], "S1": s1[ds], "locked": s2[ds]["locked"]}
            design = {}
            for model, block in resp.items():
                if carrier not in block or not block[carrier]:
                    continue
                P, X, gender, groups = e26.design_for(rows_eval, carrier, ds, block[carrier], an)
                design[model] = (P, X, gender, groups)
                entry, _ = A.estimate_multi(P, X, gender, groups, lam, T, labels, an, rng)
                estimates.setdefault(model, {}).setdefault(carrier, {})[ds] = entry
                abstention.setdefault(model, {}).setdefault(carrier, {})[ds] = float(P[:, other].mean())
                if model in ("human", "seed2", "smile12", "smile6", "shortcut", "shortcut25", "shortcut50", "base"):
                    effects.setdefault(model, {}).setdefault(carrier, {})[ds] = {
                        f: effect_on_happy(P, X, gender, groups, lam, f, an, rng, 500) for f in ("AU06", "AU12", "AU17")}
                if model in rule_models:
                    happy_rows.setdefault(model, {}).setdefault(carrier, {})[ds] = single_stat(
                        "happy_row", P, X, gender, groups, lam, T["S2"], an, rng, 500)
                    figure_table.setdefault(model, {}).setdefault(carrier, {})[ds] = happy_by_group(P, X, an)
            for a, b, name in pairs:
                if a in design and b in design:
                    P1, X, gender, groups = design[a]
                    paired.setdefault(name, {})[f"{carrier}:{ds}"] = e26.paired(
                        P1, design[b][0], X, gender, groups, lam, T["S2"], T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
            for a, b, name in other_pairs:
                if a in design and b in design:
                    P1, X, gender, groups = design[a]
                    for kind in ("raw", "happy_row"):
                        paired_other.setdefault(kind, {}).setdefault(name, {})[f"{carrier}:{ds}"] = paired_stat(
                            kind, P1, design[b][0], X, gender, groups, lam, T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
            if "human" in design:  # E26 addition (u): the same fine-tune against the observers it was trained on
                P1, X, gender, groups = design["human"]
                paired.setdefault("e26_human_s1_minus_s2", {})[f"{carrier}:{ds}"] = e26.paired(
                    P1, P1, X, gender, groups, lam, T["S1"], T["S2"], an, rng, A.BOOTSTRAP_DRAWS)
    # E26 addition (v): in-sample, on the training renders, against S1
    insample: Dict[str, Any] = {}
    for model in INSAMPLE:
        n_shards = 3
        planned = {e25.cell_key(c) for k in range(n_shards) for c in planned_insample(k, n_shards)}
        cells = read_complete([insample_path(model, k) for k in range(n_shards)], planned, e25.cell_key, model)
        if cells is None:
            missing.append(f"insample/{model}")
            continue
        got = answers_of(cells, an)
        for ds in e26.DATASETS:
            kept = [r for r in rows_train if r["dataset"] == ds]
            ids, X, gender = an.design(kept)
            P = np.vstack([got[i] for i in ids])
            lam = an.human_matrix(store, ds)[1]
            entry, _ = A.estimate_multi(P, X, gender, np.array(ids), lam, {"S1": s1[ds], "S2": s2[ds]["S2"]}, labels, an, rng)
            insample.setdefault(model, {})[ds] = entry
    # prototypes and natural crops
    proto_answers: Dict[str, Any] = {}
    natural_answers: Dict[str, Any] = {}
    nat_planned = {e25.cell_key(c) for c in planned_natural(rows_nat)}
    for model in ALL_MODELS:
        cells = proto_cells(model, rows_proto)
        got = e27.proto_answers(cells, rows_proto, an) if cells is not None else {}
        if got:
            proto_answers[model] = got
        else:
            missing.append(f"prototypes/{model}")
        cells = read_complete([natural_path(model)], nat_planned, e25.cell_key, model)
        if cells is None:
            missing.append(f"natural/{model}")
        else:
            natural_answers[model] = answers_of(cells, an)
    protos = proto_pairs(proto_answers, rows_proto, labels, rng)
    natural = natural_table(natural_answers, rows_nat, labels, rng) if natural_answers else None
    readings = {"e28_reading_2b_raw": {name: {k: e26.passes(v) for k, v in block.items()}
                                       for name, block in paired_other.get("raw", {}).items()},
                "e28_reading_2c_happy_row": {k: e26.passes(v) for k, v in
                                             paired_other.get("happy_row", {}).get("smile12_minus_smile6", {}).items()},
                "e28_reading_1": {c: reading_1_pair(b, "smile12_vs_smile6") for c, b in protos.items()},
                "e27_reading_1_dose50": {c: reading_1_pair(b, "shortcut50_vs_human") for c, b in protos.items()},
                "e27_reading_1_dose25": {c: reading_1_pair(b, "shortcut25_vs_human") for c, b in protos.items()},
                "prototype_floor": {c: b.get("human_above_floor") for c, b in protos.items()}}
    statements = {}
    for carrier in e26.CARRIERS:
        for ds in e26.DATASETS:
            r2 = paired.get("e28_reading_2_smile12_minus_smile6", {}).get(f"{carrier}:{ds}")
            r1 = readings["e28_reading_1"].get(carrier)
            if r1 is None or r2 is None:
                statements[f"{carrier}:{ds}"] = None
            elif r1 != "prototypes do not tell the copies apart":
                statements[f"{carrier}:{ds}"] = "the swapped smile cue also changed answers on prototypes"
            elif e26.passes(r2):
                statements[f"{carrier}:{ds}"] = ("two copies that answer prototypes alike, one using AU12 and one AU06 for Happy, "
                                                 "are told apart by CEA, which ranks the AU12 copy, as people use AU12, higher")
            elif e26.passes({"difference": -r2["difference"], "ci": [-r2["ci"][1], -r2["ci"][0]]}):
                statements[f"{carrier}:{ds}"] = "CEA tells the copies apart, but ranks the AU06 copy higher"
            elif e26.passes(paired_other.get("raw", {}).get("smile12_minus_smile6", {}).get(f"{carrier}:{ds}")):
                statements[f"{carrier}:{ds}"] = ("residual CEA, which discounts an effect carried by one response profile, did not "
                                                 "tell the copies apart; raw CEA and the Happy row did")
            else:
                statements[f"{carrier}:{ds}"] = "CEA did not tell the AU12 and AU06 copies apart on this carrier"
    summary.update(paired_raw_and_happy_row=paired_other, happy_rows=happy_rows, figure_table=figure_table)
    summary.update(missing=missing, estimates=estimates, happy_effects=effects, paired=paired, abstention=abstention,
                   insample=insample, prototypes=protos, natural=natural, readings=readings, statements=statements)
    for model in CONDITIONS:
        record = OUT_DIR / f"train_{model}.json"
        if record.exists():
            r = json.loads(record.read_text(encoding="utf-8"))
            summary.setdefault("training", {})[model] = {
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
    p = sub.add_parser("insample")
    p.add_argument("--condition", required=True, choices=INSAMPLE)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n_shards", type=int, required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--max_cells", type=int, default=0)
    for name in ("prototypes", "natural"):
        p = sub.add_parser(name)
        p.add_argument("--models", default=",".join(CONDITIONS if name == "prototypes" else ALL_MODELS))
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--device", default=None)
        p.add_argument("--max_cells", type=int, default=0, help="smoke tests only")
    sub.add_parser("analyse")
    args = parser.parse_args(argv)
    if args.step == "analyse":
        run_analyse()
        return
    {"manifest": run_manifest, "train": run_train, "score": run_score, "insample": run_insample,
     "prototypes": run_prototypes, "natural": run_natural}[args.step](args)


if __name__ == "__main__":
    main()
