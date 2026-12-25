#!/usr/bin/env python
"""Exploratory E34 for the ICML 2027 version (DECISIONS 2026-12-25, written from 23:50 UTC; decisions table row 137).

Ideal-observer copies. For each copy E30 needs, a multinomial logistic regression sees each configuration's action
units instead of the image and is trained on that copy's own labels (E26 to E28's `examples`). Its probabilities are
written as cells in E26 to E28's formats into a git-ignored folder, and E30's committed `run` reads them through its
own loaders. The result is the prediction for E30's metric table, recorded before any copy is trained, and an
end-to-end run of E30's code.

    python research/scripts/icml_e34_ideal_observers.py            # on the Mac
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-25 (written from 23:50 UTC), exploratory E34 (decisions table row 137)"
SUMMARY = ROOT / "research/reproduction/icml_e34_ideal_observers.json"
CELL_DIR = ROOT / "results/icml_e34"          # git-ignored
PENALTY = 1.0
LABELS_PER_CONFIG = 4
COPIES = ("human", "seed2", "shuffled", "shuffled2", "shortcut", "shortcut50", "shortcut25", "smile12", "smile6")
SEEDS = {m: 3401 + k for k, m in enumerate(COPIES)}
NATURAL_COLUMNS = {"au06": ("AU06L", "AU06R"), "au12": ("AU12L", "AU12R"), "au17": ("AU17",)}
PROBES = {"none": {}, "AU06": {"AU06L": 1.0, "AU06R": 1.0}, "AU12": {"AU12L": 1.0, "AU12R": 1.0}, "AU17": {"AU17": 1.0}}


# --------------------------------------------------------------------------
# The learner (pure functions)
# --------------------------------------------------------------------------


def au_columns() -> List[str]:
    import human_au_effects as hae

    return list(hae.AU_COLS)


def features(config: Mapping[str, float], gender: float, cols: Sequence[str]) -> np.ndarray:
    """33 amplitudes, 33 presence indicators and centred gender."""
    amp = np.array([float(config.get(c, 0.0)) for c in cols])
    return np.r_[amp, (amp > 0).astype(float), float(gender)]


def centred_gender(g: str) -> float:
    return float(g == "M") - 0.5


def natural_config(row: Mapping[str, Any]) -> Dict[str, float]:
    return {c: 1.0 for flag, cols in NATURAL_COLUMNS.items() if int(row[flag]) for c in cols}


def draw_labels(counts: Sequence[np.ndarray], rng: np.random.Generator, per: int = LABELS_PER_CONFIG) -> np.ndarray:
    """`per` labels per configuration, drawn from its counts; configurations in order, draws in order."""
    out = []
    for c in counts:
        c = np.asarray(c, float)
        out.append(rng.choice(len(c), size=per, p=c / c.sum()))
    return np.concatenate(out) if out else np.zeros(0, int)


def softmax_rows(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_softmax(X: np.ndarray, y: np.ndarray, K: int, penalised: np.ndarray, penalty: float = PENALTY) -> Dict[str, Any]:
    """Multinomial logistic regression with an intercept, L2 on the `penalised` columns, by L-BFGS."""
    from scipy.optimize import minimize

    n, p = X.shape
    Y = np.eye(K)[y]
    pen = np.r_[0.0, penalised.astype(float) * penalty]   # intercept first

    Xa = np.column_stack([np.ones(n), X])

    def loss(w):
        W = w.reshape(p + 1, K)
        Z = Xa @ W
        Z = Z - Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        P = np.exp(logp)
        f = -(Y * logp).sum() + 0.5 * (pen[:, None] * W ** 2).sum()
        g = Xa.T @ (P - Y) + pen[:, None] * W
        return f, g.ravel()

    res = minimize(loss, np.zeros((p + 1) * K), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-6})
    W = res.x.reshape(p + 1, K)
    return {"W": W, "converged": bool(res.success), "iterations": int(res.nit),
            "train_loglik_per_label": float(-(res.fun - 0.5 * (pen[:, None] * W ** 2).sum()) / n)}


def predict(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return softmax_rows(np.column_stack([np.ones(len(X)), X]) @ W)


# --------------------------------------------------------------------------
# Copies, cells and E30
# --------------------------------------------------------------------------


def examples_of(model: str) -> List[Tuple[str, np.ndarray]]:
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    if model in e26.CONDITIONS:
        return e26.examples(model)
    if model in e27.CONDITIONS:
        return e27.examples(model)
    return e28.examples(model)


def train(model: str, train_rows: Sequence[Mapping[str, Any]], cols: Sequence[str], K: int) -> Dict[str, Any]:
    by_id = {r["stim_id"]: r for r in train_rows}
    ex = examples_of(model)
    rng = np.random.default_rng(SEEDS[model])
    y = draw_labels([c for _sid, c in ex], rng)
    X1 = np.vstack([features(json.loads(by_id[sid]["au_json"]), centred_gender(by_id[sid]["gender"]), cols) for sid, _ in ex])
    X = np.repeat(X1, LABELS_PER_CONFIG, axis=0)
    penalised = np.r_[np.ones(2 * len(cols)), 0.0]
    return fit_softmax(X, y, K, penalised)


def cell(stim_id: str, rotation: int, p: np.ndarray, model: str, options: Sequence[str], **extra) -> Dict[str, Any]:
    return {"stim_id": stim_id, "task": "basic", "rotation": rotation, "readout": "mcq", "status": "ok",
            "options": list(options), "joint_logprob": [float(v) for v in np.log(np.clip(p, 1e-300, None))],
            "condition": model, "model": "ideal_observer", **extra}


def folders() -> Dict[str, Path]:
    return {"e26": CELL_DIR / "e26", "e27": CELL_DIR / "e27", "e28": CELL_DIR / "e28"}


@contextlib.contextmanager
def pointed_at_ideal_observers() -> Iterator[None]:
    """E26 to E28's output folders pointed at the ideal-observer cells; restored afterwards."""
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    f = folders()
    saved = (e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR)
    e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = f["e26"], f["e27"], f["e26"], f["e28"], f["e27"]
    try:
        yield
    finally:
        e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR = saved


def write_cells(model: str, W: np.ndarray, cols: Sequence[str]) -> Dict[str, int]:
    """Every cell E30 reads for this copy, at the paths E26 to E28's loaders expect (inside the pointed context)."""
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    rotations = list(d.rotations("basic"))
    written: Dict[str, int] = {}

    def dump(path: Path, cells: List[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(c) + "\n" for c in cells), encoding="utf-8")
        written[str(path.relative_to(CELL_DIR))] = len(cells)

    # held-out renders: E26's folder for its conditions, E27's or E28's otherwise
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    home = e26.OUT_DIR if model in e26.CONDITIONS else (e27.OUT_DIR if model in e27.CONDITIONS else e28.OUT_DIR)
    for carrier in e26.CARRIERS:
        rows = {r["stim_id"]: r for r in rows_eval if r["carrier"] == carrier}
        ids = sorted(rows)
        P = predict(W, np.vstack([features(json.loads(rows[s]["au_json"]), centred_gender(rows[s]["gender"]), cols) for s in ids]))
        p_of = dict(zip(ids, P))
        cells = [cell(c["stim_id"], c["rotation"], p_of[c["stim_id"]], model, options, carrier=carrier)
                 for c in e26.planned_cells(rows_eval, carrier, 0, 1)]
        dump(home / "cells" / f"cells_{model}_{carrier}_0.jsonl", cells)
    # prototypes: E28's folder for its conditions, E27's for the rest (E28's `proto_cells`)
    rows_proto = e26.read_csv(e27.PROTO_MANIFEST)
    pro = {(r["carrier"], r["stim_id"]): r for r in rows_proto}
    keys = sorted(pro)
    P = predict(W, np.vstack([features(json.loads(pro[k]["au_json"]), centred_gender(pro[k]["gender"]), cols) for k in keys]))
    p_of = dict(zip(keys, P))
    cells = [cell(c["stim_id"], c["rotation"], p_of[(c["carrier"], c["stim_id"])], model, options, carrier=c["carrier"])
             for c in e27.planned_proto(rows_proto, tuple(e27.PROTO_SETS))]
    dump(e28.proto_path(model) if model in e28.CONDITIONS else e27.proto_path(model), cells)
    # natural crops: E28's folder for every copy
    rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
    nat = {r["trial_id"]: r for r in rows_nat}
    ids = sorted(nat)
    P = predict(W, np.vstack([features(natural_config(nat[s]), 0.0, cols) for s in ids]))
    p_of = dict(zip(ids, P))
    cells = [cell(c["stim_id"], c["rotation"], p_of[c["trial_id"]], model, options, trial_id=c["trial_id"])
             for c in e28.planned_natural(rows_nat)]
    dump(e28.natural_path(model), cells)
    return written


def probes(W: np.ndarray, cols: Sequence[str], labels: Sequence[str]) -> Dict[str, float]:
    happy = list(labels).index("happy")
    return {k: float(predict(W, features(cfg, 0.0, cols)[None, :])[0, happy]) for k, cfg in PROBES.items()}


def run(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e26_finetune as e26
    import icml_e30_metric_table as e30
    import icml_exploratory as ie
    from scripts import a4_design as d

    if sorted(COPIES) != e30.models_needed():
        raise SystemExit(f"E30 needs {e30.models_needed()}, E34 trains {sorted(COPIES)}")
    labels = list(d.HUMAN_LABELS["basic"])
    cols = au_columns()
    train_rows = e26.read_csv(e26.TRAIN_MANIFEST)
    fits: Dict[str, Any] = {}
    with pointed_at_ideal_observers():
        for m in COPIES:
            fit = train(m, train_rows, cols, len(labels))
            fits[m] = {"converged": fit["converged"], "iterations": fit["iterations"],
                       "train_loglik_per_label": round(fit["train_loglik_per_label"], 6),
                       "happy_probability": {k: round(v, 6) for k, v in probes(fit["W"], cols, labels).items()},
                       "cells": write_cells(m, fit["W"], cols)}
            print(m, fits[m]["happy_probability"], flush=True)
        scratch = CELL_DIR / "e30_on_ideal_observers.json"
        table = e30.run(output=scratch)
    summary = {"what": "E34: ideal-observer copies run through E30's committed code (the prediction for E30)",
               "exploratory": True, "defined_in": DECISION, "penalty": PENALTY, "labels_per_configuration": LABELS_PER_CONFIG,
               "seeds": SEEDS, "features": "33 AU amplitudes, 33 presence indicators, centred gender",
               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
               "e30_script_sha256": ie.sha256(Path(e30.__file__)), "fits": fits, "e30": table}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


if __name__ == "__main__":
    run()
