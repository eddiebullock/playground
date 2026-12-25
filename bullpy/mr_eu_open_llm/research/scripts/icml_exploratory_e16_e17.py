#!/usr/bin/env python
"""Exploratory E16 and E17 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 126).

Post hoc and descriptive. Each was defined in DECISIONS, with its details, its stop checks, its readings and
what was already known (including one reviewer's earlier calculation for Gemma 4 E4B), before it ran. They
read only locked outputs, locked and A10 cells, A10.7's classifier scores and the public human data, never
write into a frozen output, never enter a Holm family and never change a class or a locked number.

    python research/scripts/icml_exploratory_e16_e17.py e16   # what each alignment rests on
    python research/scripts/icml_exploratory_e16_e17.py e17   # how firm each Stage 3 decision is

Frozen code is imported, never edited. Every model matrix is rebuilt from its cells by the frozen path
(scripts/a4_analyse.py, checked against its a4-freeze pin by cuealign._frozen; for the second sample the
functions scripts/a9_analyse.py calls), and the script stops unless it gives the stored residual CEA to within
1e-9. The panel's cells are read by scripts/a10_analyse.py's own reader, the classifier's scores by A10.7's.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402  (puts the repository root, src and research/scripts on sys.path)
import icml_exploratory_e8_e11 as e811  # noqa: E402
import icml_exploratory_e12_e15 as e1215  # noqa: E402

ROOT = ie.ROOT
SEED = ie.SEED
DECISION = "DECISIONS 2026-12-25, exploratory E16 and E17 (decisions table row 126)"

A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A9_MANIFEST = ROOT / "results/a9/manifest.csv"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
A9_HUMAN = ROOT / "research/reproduction/a9_human_target.json"
E11_OUTPUT = ROOT / "research/reproduction/icml_e11_cea_anchors.json"
E14_OUTPUT = ROOT / "research/reproduction/icml_e14_observer_intervals.json"
E17_OUTPUT = ROOT / "research/reproduction/icml_e17_firmness.json"
SNOEK_ZIP = ROOT / "data/external/snoek_au/au_emotion_data.zip"
MOLMO2_A4 = ROOT / "results/a10/molmo2/a4_summary.json"
MOLMO2_A9 = ROOT / "results/a10/molmo2/a9_summary.json"
MOLMO2_READ_A4 = ROOT / "results/a10/summary/molmo2_a4.json"
MOLMO2_READ_A9 = ROOT / "results/a10/summary/molmo2_a9.json"
STAGE_B_A4 = ROOT / "results/a10/summary/stage_b_a4.json"
STAGE_B_A9 = ROOT / "results/a10/summary/stage_b_a9.json"
CLASSIFIER = ROOT / "results/a10/summary/classifier.json"
PROTOTYPES = ROOT / "results/a10/summary/prototypes.json"

LOCKED = ("gemma4", "qwen3vl")
PANEL = ("qwen3vl_2b", "qwen3vl_4b", "gemma4_e2b", "pixtral_12b", "internvl35_8b")
MODELS = (*LOCKED, "molmo2", *PANEL)
SECOND = "second_sample"
BASIC = ("basic_WC", "basic_EA", SECOND)

BOUND = 0.30
CEA_TOLERANCE = 1e-9
SUM_TOLERANCE = 1e-12
DEGENERATE_NORM = 0.01  # E16(e)
CARRY_SHARE = 0.80  # E16 reading 1
HARD_LIMIT = 0.05  # E16 reading 2
RARE = 0.01  # E16 reading 3
PROTOTYPE_GAP = 0.05  # E17 reading 3
HARD_EMOTIONS = ("anger", "disgust", "fear")
UPPER = ("AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU43")
LOWER = ("AU09", "AU10", "AU11", "AU12", "AU13", "AU14", "AU15", "AU16", "AU17", "AU20", "AU22", "AU23", "AU24",
         "AU25", "AU26", "AU27", "AU38", "AU39")
E17_DRAWS = e1215.E14_DRAWS


def load(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {"what": what, "exploratory": True, "defined_in": DECISION, "script": ie.rel(Path(__file__)),
            "script_sha256": ie.sha256(Path(__file__)), "input_sha256": {ie.rel(p): ie.sha256(p) for p in inputs}}


# ---------------------------------------------------------------- stored entries and outcomes


def stored(model: str, dataset: str) -> Dict[str, Any]:
    """The stored residual block, outcome and mean option probabilities of one model on one dataset."""
    if dataset == SECOND:
        if model in LOCKED:
            e = load(A9_SUMMARY)["models"][model]
            outcome = e["decision"]
        elif model == "molmo2":
            e = load(MOLMO2_A9)["models"]["molmo2"]
            outcome = load(MOLMO2_READ_A9)["molmo2"]["liu_WC"]["rule_reading_descriptive"]["outcome"]
        else:
            e = load(STAGE_B_A9)["datasets"]["liu_WC"][model]
            outcome = e["outcome"]
    else:
        if model in LOCKED:
            e = load(A4_SUMMARY)["datasets"][dataset][model]
            outcome = e["decision"]
        elif model == "molmo2":
            e = load(MOLMO2_A4)["datasets"][dataset]["molmo2"]
            outcome = load(MOLMO2_READ_A4)["molmo2"][dataset]["rule_reading_descriptive"]["outcome"]
        else:
            e = load(STAGE_B_A4)["datasets"][dataset][model]
            outcome = e["outcome"]
    r = e["residual"]
    return {"residual_cea": float(r["cfa"]), "ci": [float(v) for v in r["ci"]], "r_s": float(r["r_s"]),
            "outcome": outcome, "P_main_mean": [float(v) for v in e["P_main_mean"]]}


# ---------------------------------------------------------------- matrices, rebuilt by the frozen path


def check(name: str, tau: np.ndarray, human: np.ndarray, value: float, an) -> float:
    got = e1215.residual_cea(tau, human, an.remove_common, an.cosine)
    gap = abs(got - value)
    if not gap <= CEA_TOLERANCE:
        raise SystemExit(f"{name}: the rebuilt matrix gives residual CEA {got!r}, the stored value is {value!r}")
    return float(gap)


def panel_rows(amendment: str, model: str, manifest: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    from scripts import a10_analyse as an10

    rows, _paths = an10.stage_b_rows(amendment, model, manifest)
    if rows is None:
        raise SystemExit(f"{model}: the {amendment} Stage B cells are not complete")
    return rows


def a4_fits(datasets: Sequence[str]) -> Tuple[Any, Any, Dict[str, Dict[str, Dict[str, Any]]], List[Path]]:
    """Every model's matrix on A4's datasets, with what E17 needs to refit it."""
    an, d = e1215.frozen_a4()
    _an, _d, manifest, cells = ie.a4_inputs()
    cells = dict(cells)
    cells["molmo2"] = an.read_shards(an.shard_files(ROOT / "results/a4", "molmo2"), d.design_hash())
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    inputs: List[Path] = []
    for m in LOCKED + ("molmo2",):
        inputs += an.shard_files(ROOT / "results/a4", m)
    for m in PANEL:
        cells[m] = panel_rows("a4", m, manifest)
        inputs += an10.shard_paths(a10.output_dir("stage_b_a4"), m)
    store = load(A4_HUMAN)
    fits: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for dataset in datasets:
        task = d.TASK_OF[dataset]
        e1215.check_labels(store, dataset, d.HUMAN_LABELS[task])
        human, lam = an.human_matrix(store, dataset)
        main = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
        fits[dataset] = {}
        for m in MODELS:
            responses = an.stimulus_responses(cells[m], task)
            kept = [r for r in main if r["stim_id"] in responses]
            ids, X_au, gender = an.design(kept)
            P = np.vstack([responses[s] for s in ids])
            tau = an.fit_tau(P, X_au, gender, lam)
            entry = stored(m, dataset)
            fits[dataset][m] = {"tau": tau, "human": human, "lam": float(lam), "P": P, "X_au": X_au, "gender": gender,
                                "identity": [r["identity"] for r in kept], "labels": list(d.HUMAN_LABELS[task]),
                                # (E17(c'), DECISIONS row 127) a face is the pair of label and seed: EA labels name a gender
                                "face": [f"{r['identity']}/{r['seed']}" for r in kept],
                                "stored": entry, "gap": check(f"A4 {dataset} {m}", tau, human, entry["residual_cea"], an)}
    return an, d, fits, inputs


def a9_fits() -> Tuple[Dict[str, Dict[str, Any]], List[Path]]:
    an, _d = e1215.frozen_a4()
    a9an, a9d, manifest9, cells9 = ie.a9_inputs()
    a9d.check_code_pins(require=True)
    a9d.check_pins()
    design = load(A9_SUMMARY)["design"]
    if design != a9d.DESIGN_SELECTED:
        raise SystemExit(f"the locked A9 summary has design {design}")
    cells9 = dict(cells9)
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    inputs: List[Path] = []
    for m in LOCKED + ("molmo2",):
        inputs += an.shard_files(ROOT / "results/a9", m)
    if "molmo2" not in cells9:
        cells9["molmo2"] = an.read_shards(an.shard_files(ROOT / "results/a9", "molmo2"), a9d.design_hash())
    for m in PANEL:
        cells9[m] = panel_rows("a9", m, manifest9)
        inputs += an10.shard_paths(a10.output_dir("stage_b_a9"), m)
    store9 = load(A9_HUMAN)
    e1215.check_labels(store9, a9d.DATASET, a9d.HUMAN_LABELS)
    human, lam = an.human_matrix(store9, a9d.DATASET)
    fits = {}
    for m in MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept, P, gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
        _ids, X_au, _g = an.design(kept)
        tau = an.fit_tau(P, X_au, gender, lam)
        entry = stored(m, SECOND)
        fits[m] = {"tau": tau, "human": human, "lam": float(lam), "labels": list(a9d.HUMAN_LABELS), "stored": entry,
                   "gap": check(f"A9 {m}", tau, human, entry["residual_cea"], an)}
    return fits, inputs


def classifier_fits() -> Dict[str, Dict[str, Any]]:
    """A10.7's soft readout, rebuilt by the path scripts/a10_analyse.py run_classifier takes."""
    import pandas as pd

    from scripts import a10_analyse as an10
    from scripts import a10_design as a10
    from scripts import a4_analyse as an
    from scripts import a4_design as d
    from scripts import a9_analyse as a9an
    from scripts import a9_design as a9

    rows = an10.classifier_rows()
    if rows is None:
        raise SystemExit("No classifier scores.")
    options = list(d.OPTIONS["basic"])
    soft = {(r["source"], r["stim_id"]): np.array(a10.classifier_options(r["probabilities"], options))
            for r in rows if r["face_found"]}
    locked = load(CLASSIFIER)["datasets"]
    manifest4 = pd.read_csv(A4_MANIFEST).to_dict("records")
    store4 = load(A4_HUMAN)
    out = {}
    for dataset in ("basic_WC", "basic_EA"):
        main = [r for r in manifest4 if r["set"] == "main" and r["dataset"] == dataset]
        kept = [r for r in main if ("a4", r["stim_id"]) in soft]
        _ids, X_au, gender = an.design(kept)
        human, lam = an.human_matrix(store4, dataset)
        P = np.vstack([soft[("a4", r["stim_id"])] for r in kept])
        tau = an.fit_tau(P, X_au, gender, lam)
        value = float(locked[dataset]["soft"]["residual"]["cfa"])
        out[dataset] = {"tau": tau, "human": human, "residual_cea": value, "gap": check(f"classifier {dataset}", tau, human, value, an)}
    _statistic, design, _ = a9an.recovery_choice(an10.A9_RECOVERY)
    manifest9 = pd.read_csv(A9_MANIFEST).to_dict("records")
    responses = {stim: p for (source, stim), p in soft.items() if source == "a9"}
    kept, P, gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
    _ids, X_au, _g = an.design(kept)
    human, lam = an.human_matrix(load(A9_HUMAN), a9.DATASET)
    tau = an.fit_tau(P, X_au, gender, lam)
    value = float(locked[a9.DATASET]["soft"]["residual"]["cfa"])
    out[SECOND] = {"tau": tau, "human": human, "residual_cea": value, "gap": check("classifier second sample", tau, human, value, an)}
    return out


def prototype_fits(an, d, a4: Mapping[str, Any], a9: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """E11's prototype matrix for each basic dataset; stops unless it gives E11's locked values on A4's."""
    e11 = load(E11_OUTPUT)
    out = {}
    for dataset in BASIC:
        human = (a9 if dataset == SECOND else a4[dataset])["gemma4"]["human"]
        labels = (a9 if dataset == SECOND else a4[dataset])["gemma4"]["labels"]
        proto = e811.prototype_matrix(labels, an.FAMILIES, an.hae.CLASSIC)
        value = e1215.residual_cea(proto, human, an.remove_common, an.cosine)
        if dataset != SECOND:
            locked = e11["textbook_prototypes"][dataset]["residual_cea"]
            if not abs(value - locked) <= e1215.PROTOTYPE_CHECK_TOLERANCE:
                raise SystemExit(f"{dataset}: the prototype matrix gives {value!r}, E11 gives {locked!r}")
        out[dataset] = {"tau": proto, "human": human, "residual_cea": float(value)}
    return out


# ---------------------------------------------------------------- E16


def decompose(M: np.ndarray, H: np.ndarray, labels: Sequence[str], families: Sequence[str], an) -> Dict[str, Any]:
    """Residual CEA split over option rows and over AU families; the parts sum to the whole."""
    RM, RH = an.remove_common(np.asarray(M, float)), an.remove_common(np.asarray(H, float))
    n = float(np.linalg.norm(RM) * np.linalg.norm(RH))
    total = float(an.cosine(RM, RH))
    rows = (RM * RH).sum(axis=1) / n
    cols = (RM * RH).sum(axis=0) / n
    for name, parts in (("rows", rows), ("families", cols)):
        if not abs(float(parts.sum()) - total) <= SUM_TOLERANCE:
            raise SystemExit(f"the {name} contributions sum to {parts.sum()!r}, not {total!r}")

    def cos(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        size = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.sum(a * b) / size) if size > 0 else None

    fam = list(families)
    upper = float(sum(cols[fam.index(f)] for f in UPPER))
    lower = float(sum(cols[fam.index(f)] for f in LOWER))
    if set(UPPER) | set(LOWER) != set(fam) or set(UPPER) & set(LOWER):
        raise SystemExit("the face regions do not partition the 25 families")
    return {"residual_cea": total,
            "rows": {lab: {"contribution": float(rows[k]), "row_cosine": cos(RM[k], RH[k])} for k, lab in enumerate(labels)},
            "families": {f: float(cols[j]) for j, f in enumerate(fam)},
            "regions": {"upper": upper, "lower": lower}}


def subset_cea(M: np.ndarray, H: np.ndarray, labels: Sequence[str], keep: Sequence[str], an) -> Optional[float]:
    """Residual CEA over some rows only, with the common profile taken from the full matrix."""
    if not keep:
        return None
    idx = [labels.index(k) for k in keep]
    RM, RH = an.remove_common(np.asarray(M, float))[idx], an.remove_common(np.asarray(H, float))[idx]
    size = float(np.linalg.norm(RM) * np.linalg.norm(RH))
    return float(np.sum(RM * RH) / size) if size > 0 else None


def carry_set(rows: Mapping[str, Mapping[str, float]], emotions: Sequence[str], total: float) -> Dict[str, Any]:
    """E16 reading 1: the smallest leading set of emotion rows reaching 80% of the residual CEA."""
    ordered = sorted(emotions, key=lambda e: -rows[e]["contribution"])
    running, chosen = 0.0, []
    for e in ordered:
        chosen.append(e)
        running += rows[e]["contribution"]
        if running >= CARRY_SHARE * total:
            return {"rows": chosen, "share": running / total}
    return {"rows": None, "share_of_all_emotion_rows": running / total if total else None}


def hard_reading(rows: Mapping[str, Mapping[str, float]]) -> Dict[str, Any]:
    joint = float(sum(rows[e]["contribution"] for e in HARD_EMOTIONS))
    return {"joint_contribution": joint, "adds_almost_nothing": bool(abs(joint) <= HARD_LIMIT)}


def read_emotions(entry: Mapping[str, Any], min_identities: int) -> List[str]:
    return sorted(e for e, v in entry["per_emotion"].items() if v["identities_correct"] >= min_identities)


def run_e16(output: Path | None = None) -> Dict[str, Any]:
    from scripts import a10_design as a10

    an, d, a4, a4_inputs = a4_fits(d_datasets := tuple(e1215.frozen_a4()[1].DATASETS))
    a9, a9_inputs = a9_fits()
    clf = classifier_fits()
    proto = prototype_fits(an, d, a4, a9)
    a10_6 = load(PROTOTYPES)
    min_id = a10.PROTOTYPES["rule"]["min_identities"]
    read = {m: read_emotions(a10_6["models"][m], min_id) for m in MODELS}
    read["classifier"] = read_emotions(a10_6["classifier"], min_id)
    families = list(an.FAMILIES)

    def model_block(fit: Mapping[str, Any]) -> Dict[str, Any]:
        tau, human, labels = fit["tau"], fit["human"], fit["labels"]
        norm = float(np.linalg.norm(tau))
        st = fit["stored"]
        block = {"frobenius_norm": norm, "defined": bool(norm >= DEGENERATE_NORM), "stored_outcome": st["outcome"],
                 "stored_residual_cea": st["residual_cea"], "rebuilt_gap": fit["gap"],
                 "mean_probability": dict(zip(d.OPTIONS["basic" if "anger" in labels else "conversational"], st["P_main_mean"])),
                 "rarely_chosen": [o for o, p in zip(d.OPTIONS["basic" if "anger" in labels else "conversational"], st["P_main_mean"]) if p < RARE]}
        if not block["defined"]:
            block["note"] = "undefined: the effect matrix has no response variation (E16(e)); the stored outcome stands"
            return block
        dec = decompose(tau, human, labels, families, an)
        block.update(dec)
        emotions = [x for x in labels if x != "other"]
        if st["outcome"] == "Aligned":
            block["carry_set"] = carry_set(dec["rows"], emotions, dec["residual_cea"])
            if "anger" in labels:
                block["anger_disgust_fear"] = hard_reading(dec["rows"])
        return block

    datasets: Dict[str, Any] = {}
    for dataset in (*d_datasets, SECOND):
        fits = a9 if dataset == SECOND else a4[dataset]
        labels = fits["gemma4"]["labels"]
        entry = {"labels": labels, "models": {m: model_block(fits[m]) for m in MODELS}}
        if "anger" in labels:
            for m in MODELS:
                b = entry["models"][m]
                if b.get("defined"):
                    rd = read[m]
                    b["read_vs_unread"] = {"read": rd, "residual_cea_read_rows": subset_cea(fits[m]["tau"], fits[m]["human"], labels, rd, an),
                                           "residual_cea_unread_rows": subset_cea(fits[m]["tau"], fits[m]["human"], labels,
                                                                                   [x for x in labels if x != "other" and x not in rd], an)}
            c = clf[dataset]
            cb = decompose(c["tau"], c["human"], labels, families, an)
            cb.update(rebuilt_gap=c["gap"], read_vs_unread={
                "read": read["classifier"],
                "residual_cea_read_rows": subset_cea(c["tau"], c["human"], labels, read["classifier"], an),
                "residual_cea_unread_rows": subset_cea(c["tau"], c["human"], labels, [x for x in labels if x != "other" and x not in read["classifier"]], an)})
            g = entry["models"]["gemma4"]["rows"]
            shortfall = {lab: cb["rows"][lab]["contribution"] - g[lab]["contribution"] for lab in labels}
            cb["furthest_below_gemma4"] = min(shortfall, key=shortfall.get)
            cb["shortfall_against_gemma4"] = shortfall
            entry["classifier"] = cb
            p = proto[dataset]
            entry["prototype_matrix"] = decompose(p["tau"], p["human"], labels, families, an)
        datasets[dataset] = entry
    # the human reference split by face region
    refs = {"basic": ("basic_WC", "basic_EA"), "conversational": ("conversational_WC", "conversational_EA")}
    human_ref = {}
    for task, (a, b) in refs.items():
        human_ref[task] = decompose(a4[a]["gemma4"]["human"], a4[b]["gemma4"]["human"], a4[a]["gemma4"]["labels"], families, an)
    human_ref[SECOND] = decompose(a9["gemma4"]["human"], a4["basic_WC"]["gemma4"]["human"], a9["gemma4"]["labels"], families, an)
    inputs = [A4_SUMMARY, A9_SUMMARY, A4_MANIFEST, A9_MANIFEST, A4_HUMAN, A9_HUMAN, E11_OUTPUT, MOLMO2_A4, MOLMO2_A9,
              MOLMO2_READ_A4, MOLMO2_READ_A9, STAGE_B_A4, STAGE_B_A9, CLASSIFIER, PROTOTYPES, *a4_inputs, *a9_inputs]
    payload = header("E16: residual CEA split over emotion rows, AU families and face regions for every system and dataset; "
                     "mean option probabilities; residual CEA on read against unread emotions; undefined values", inputs)
    payload.update(
        degenerate_norm=DEGENERATE_NORM, carry_share=CARRY_SHARE, hard_limit=HARD_LIMIT, rare=RARE,
        regions={"upper": list(UPPER), "lower": list(LOWER)},
        readings="descriptive; reading rules as fixed in row 126",
        human_reference_by_region=human_ref, datasets=datasets)
    payload["path"] = str(ie.write("icml_e16_decomposition.json", payload, output))
    return payload


# ---------------------------------------------------------------- E17


def strict_reading(entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {"outcome": entry["outcome"], "ci": entry["ci"], "strict_aligned": bool(entry["outcome"] == "Aligned" and entry["ci"][0] >= BOUND)}


def leave_one_identity_out(fit: Mapping[str, Any], an) -> Dict[str, float]:
    ident = np.asarray(fit["identity"])
    out = {}
    for who in sorted(set(ident)):
        keep = ident != who
        tau = an.fit_tau(fit["P"][keep], fit["X_au"][keep], fit["gender"][keep], fit["lam"])
        out[str(who)] = e1215.residual_cea(tau, fit["human"], an.remove_common, an.cosine)
    return out


def leave_one_face_out(fit: Mapping[str, Any], an) -> Dict[str, float]:
    """E17(c'): as leave_one_identity_out, but a face is the pair (identity label, seed)."""
    face = np.asarray(fit["face"])
    out = {}
    for who in sorted(set(face)):
        keep = face != who
        tau = an.fit_tau(fit["P"][keep], fit["X_au"][keep], fit["gender"][keep], fit["lam"])
        out[str(who)] = e1215.residual_cea(tau, fit["human"], an.remove_common, an.cosine)
    return out


def run_e17c(output: Path | None = None) -> Dict[str, Any]:
    """E17(c') (DECISIONS row 127): leave one face out on A4's four datasets; WC values must reproduce E17(c)'s."""
    an, d = e1215.frozen_a4()
    datasets = tuple(d.DATASETS)
    _an, _d, a4, a4_inputs = a4_fits(datasets)
    e17 = load(E17_OUTPUT)
    out: Dict[str, Any] = {}
    for dataset in datasets:
        models = {}
        for m in MODELS:
            fit = a4[dataset][m]
            as_run = e17["datasets"][dataset]["models"][m]
            if not as_run["defined"]:
                models[m] = {"defined": False, "note": "undefined under E16(e); skipped"}
                continue
            loo = leave_one_face_out(fit, an)
            if dataset.endswith("_WC"):
                old = {k.split("/")[0]: v for k, v in loo.items()}
                if set(old) != set(as_run["leave_one_identity_out"]) or any(
                        abs(old[k] - as_run["leave_one_identity_out"][k]) > 1e-12 for k in old):
                    raise SystemExit(f"E17(c') does not reproduce E17(c) on {dataset} {m}")
            models[m] = {"defined": True, "outcome": as_run["outcome"], "residual_cea": as_run["residual_cea"],
                         "leave_one_face_out": loo, "leave_one_face_out_min": float(min(loo.values())),
                         "leave_one_face_out_below_bound": bool(min(loo.values()) < BOUND),
                         "as_run_e17c": as_run["leave_one_identity_out"],
                         "as_run_e17c_is": "leave one identity out" if dataset.endswith("_WC") else
                                           "leave one gender (two faces) out"}
        out[dataset] = {"models": models}
    aligned = [(ds, m) for ds, v in out.items() for m, b in v["models"].items() if b.get("outcome") == "Aligned"]
    summary = {"aligned_outcomes_on_a4": [f"{ds}/{m}" for ds, m in aligned],
               "leave_one_face_out_falls_below_bound": [f"{ds}/{m}" for ds, m in aligned
                                                        if out[ds]["models"][m]["leave_one_face_out_below_bound"]],
               "wc_reproduces_e17c": True}
    payload = header("E17(c'): leave one face out (label and seed) on A4's four datasets, correcting E17(c), which "
                     "left out a gender on the EA datasets", [E17_OUTPUT, A4_SUMMARY, A4_MANIFEST, A4_HUMAN, MOLMO2_A4,
                                                              STAGE_B_A4, *a4_inputs])
    payload.update(bound=BOUND, defined_in="DECISIONS 2026-12-25, row 127", readings="descriptive; reading (c) of row 126",
                   datasets=out, summary=summary)
    payload["path"] = str(ie.write("icml_e17c_leave_one_face_out.json", payload, output))
    return payload


def run_e17(output: Path | None = None, draws: int = E17_DRAWS) -> Dict[str, Any]:
    an, d = e1215.frozen_a4()
    datasets = tuple(d.DATASETS)
    _an, _d, a4, a4_inputs = a4_fits(datasets)
    a9, a9_inputs = a9_fits()
    e14 = load(E14_OUTPUT)
    store = load(A4_HUMAN)
    frames, _ = an.hae.load_zip(SNOEK_ZIP)
    out: Dict[str, Any] = {}
    for dataset in (*datasets, SECOND):
        fits = a9 if dataset == SECOND else a4[dataset]
        models = {}
        subj = None if dataset == SECOND else e1215.subject_matrices(an, store, frames, dataset)
        for m in MODELS:
            fit = fits[m]
            defined = bool(np.linalg.norm(fit["tau"]) >= DEGENERATE_NORM)
            block: Dict[str, Any] = {**strict_reading(fit["stored"]), "residual_cea": fit["stored"]["residual_cea"], "defined": defined}
            if dataset != SECOND and defined:
                if m in LOCKED:
                    block["joint_ci"] = e14["datasets"][dataset]["models"][m]["joint_ci"]
                    block["joint_source"] = "E14"
                else:
                    started = time.time()
                    res = e1215.observer_intervals(fit["P"], fit["X_au"], fit["gender"], fit["lam"], fit["tau"], fit["human"],
                                                   subj["mats"], subj["strata"], fit=an.fit_tau, remove_common=an.remove_common,
                                                   cosine=an.cosine, draws=draws, seed=SEED)
                    block["joint_ci"] = res["joint"]
                    block["subjects_only_ci"] = res["subjects_only"]
                    block["stimuli_only_ci"] = res["stimuli_only"]
                    block["joint_source"] = "E17(b)"
                    print(f"E17 {dataset} {m}: joint {res['joint']} ({time.time() - started:.0f} s)", file=sys.stderr)
                block["joint_lower_at_least_bound"] = bool(block["joint_ci"][0] >= BOUND)
                loo = leave_one_identity_out(fit, an)
                block["leave_one_identity_out"] = loo
                block["leave_one_out_min"] = float(min(loo.values()))
                block["leave_one_out_below_bound"] = bool(min(loo.values()) < BOUND)
            elif not defined:
                block["note"] = "undefined under E16(e); skipped"
            models[m] = block
        out[dataset] = {"models": models}
    # (d) the two Western targets
    proto_values = {}
    for dataset, fits in (("basic_WC", a4["basic_WC"]), (SECOND, a9)):
        human, labels = fits["gemma4"]["human"], fits["gemma4"]["labels"]
        proto_values[dataset] = e1215.residual_cea(e811.prototype_matrix(labels, an.FAMILIES, an.hae.CLASSIC), human,
                                                   an.remove_common, an.cosine)
    shifts = {m: a9[m]["stored"]["residual_cea"] - a4["basic_WC"][m]["stored"]["residual_cea"] for m in MODELS}
    closer = bool(proto_values[SECOND] - proto_values["basic_WC"] >= PROTOTYPE_GAP)
    aligned = [(ds, m) for ds, v in out.items() for m, b in v["models"].items() if b["outcome"] == "Aligned"]
    summary = {
        "aligned_outcomes": [f"{ds}/{m}" for ds, m in aligned],
        "strict_survivors": [f"{ds}/{m}" for ds, m in aligned if out[ds]["models"][m]["strict_aligned"]],
        "joint_survivors": [f"{ds}/{m}" for ds, m in aligned if out[ds]["models"][m].get("joint_lower_at_least_bound")],
        "joint_not_available": [f"{ds}/{m}" for ds, m in aligned if "joint_ci" not in out[ds]["models"][m]],
        "leave_one_out_falls_below_bound": [f"{ds}/{m}" for ds, m in aligned if out[ds]["models"][m].get("leave_one_out_below_bound")],
        "second_sample_minus_basic_WC": shifts,
        "median_shift": float(np.median(list(shifts.values()))),
        "prototype_residual_cea_of_human_target": proto_values,
        "second_sample_target_closer_to_prototypes": closer,
    }
    inputs = [A4_SUMMARY, A9_SUMMARY, A4_MANIFEST, A9_MANIFEST, A4_HUMAN, A9_HUMAN, E14_OUTPUT, SNOEK_ZIP, MOLMO2_A4, MOLMO2_A9,
              MOLMO2_READ_A4, MOLMO2_READ_A9, STAGE_B_A4, STAGE_B_A9, *a4_inputs, *a9_inputs]
    payload = header("E17: a strict reading of every Stage 3 outcome, joint intervals for Molmo2 and the panel on A4's "
                     "datasets, leave one identity out, and the two Western targets", inputs)
    payload.update(bound=BOUND, draws=int(draws), seed=SEED, degenerate_norm=DEGENERATE_NORM, prototype_gap=PROTOTYPE_GAP,
                   joint_method="E14's: stimuli and subjects (within their stimulus set) resampled, separate streams from "
                                "the seed, restarted per dataset and model, percentile 95%",
                   second_sample="no joint interval and no leave-one-out (its subject fits are not in the locked pipeline; "
                                 "its configurations average four faces)",
                   readings="descriptive; reading rules as fixed in row 126", datasets=out, summary=summary)
    payload["path"] = str(ie.write("icml_e17_firmness.json", payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", choices=("e16", "e17", "e17c"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--draws", type=int, default=E17_DRAWS)
    args = parser.parse_args(argv)
    if args.analysis == "e16":
        run_e16(args.output)
    elif args.analysis == "e17c":
        run_e17c(args.output)
    else:
        run_e17(args.output, args.draws)


if __name__ == "__main__":
    main()
