#!/usr/bin/env python
"""Exploratory E21 to E24 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 129).

Post hoc and descriptive. Each was defined in DECISIONS, with its statistics, its stop checks and its readings,
before it ran. They are the four analyses an independent final review of the ICML PDF named:

    python research/scripts/icml_exploratory_e21_e24.py e21   # residual CEA without the abstain option
    python research/scripts/icml_exploratory_e21_e24.py e22   # cross-model, without Molmo2 and without abstention
    python research/scripts/icml_exploratory_e21_e24.py e23   # the second sample with one face per configuration
    python research/scripts/icml_exploratory_e21_e24.py crop-frame-table   # E24's table, from the pulled rows
    python research/scripts/icml_exploratory_e21_e24.py e24   # the crop pattern score with the crop frame's AUs

Frozen code is imported, never edited. Every model matrix is rebuilt from its cells by the frozen path
(scripts/a4_analyse.py, checked against its a4-freeze pin by cuealign._frozen; for the second sample the
functions scripts/a9_analyse.py calls), and the script stops unless it gives the stored residual CEA to within
1e-9. Human matrices are refitted by research/scripts/human_au_effects.py and research/scripts/a9_human_target.py,
and the script stops unless the refit on every trial and label gives the locked matrix within E11's tolerance.
Stage 2's pieces are research/scripts/same_clip_cue_analysis.py, same_clip_family_analysis.py and E10's route;
E24's table is made by research/scripts/extract_au_measures.py's own aggregation.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import icml_exploratory as ie  # noqa: E402  (puts the repository root, src and research/scripts on sys.path)
import icml_exploratory_e8_e11 as e811  # noqa: E402
import icml_exploratory_e12_e15 as e1215  # noqa: E402
import icml_exploratory_e16_e17 as e1617  # noqa: E402

ROOT = ie.ROOT
SEED = ie.SEED
DECISION = "DECISIONS 2026-12-25, exploratory E21 to E24 (decisions table row 129)"
OUTPUTS = {"e21": "icml_e21_renormalised.json", "e22": "icml_e22_cross_model.json",
           "e23": "icml_e23_one_face.json", "e24": "icml_e24_crop_frame.json"}

MODELS = e1617.MODELS
LOCKED = e1617.LOCKED
PANEL = e1617.PANEL
SECOND = e1617.SECOND
A4_DATASETS = ("basic_WC", "basic_EA", "conversational_WC", "conversational_EA")
BOUND = e1617.BOUND
CEA_TOLERANCE = e1617.CEA_TOLERANCE
FIT_TOLERANCE = 1e-12
DEGENERATE_NORM = e1617.DEGENERATE_NORM
HUMAN_TOLERANCE = e811.HUMAN_MATRIX_TOLERANCE
ABSTAIN_LABEL = "other"
ABSTAIN_OPTION = "None of the above"
ALPHA = 0.05
# E23 reading 1
MOST, LITTLE = 0.5, 0.8

CROSS_MODEL = ROOT / "results/a10/summary/cross_model.json"
E16_OUTPUT = ROOT / "research/reproduction/icml_e16_decomposition.json"
E17_OUTPUT = e1617.E17_OUTPUT
E10_OUTPUT = ROOT / "research/reproduction/icml_e10_stage2_residual.json"
CROP_ROWS = ROOT / "results/icml_e24/crop_frame_rows.csv"
CROP_PULL = ROOT / "research/reproduction/icml_e24_pull_manifest.json"
CROP_TABLE = ROOT / "research/reproduction/eu_au_crop_frame.csv"
CROP_FRAME_SET = "crop_frame"


def header(what: str, inputs: Sequence[Path]) -> Dict[str, Any]:
    return {"what": what, "exploratory": True, "defined_in": DECISION, "script": ie.rel(Path(__file__)),
            "script_sha256": ie.sha256(Path(__file__)),
            "input_sha256": {ie.rel(Path(p)): ie.sha256(Path(p)) for p in inputs}}


def defined(tau: np.ndarray) -> bool:
    return bool(np.linalg.norm(tau) >= DEGENERATE_NORM)


def rcea(a: np.ndarray, b: np.ndarray, an) -> float:
    return e1215.residual_cea(a, b, an.remove_common, an.cosine)


# ---------------------------------------------------------------- pieces with no data (tested on synthetic inputs)


def renormalise(p: np.ndarray, abstain: int) -> np.ndarray:
    """A response over the options without the abstain option, rescaled to sum to one."""
    p = np.asarray(p, float)
    keep = np.delete(p, abstain, axis=-1)
    return keep / keep.sum(axis=-1, keepdims=True)


def ranks(x: Sequence[float]) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, float))


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Pearson correlation of the ranks of x and y after each is regressed on the ranks of z (with intercept)."""
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    if len(rx) < 4:
        return float("nan")
    Z = np.column_stack([np.ones(len(rz)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """A10.3's Spearman (scripts/a10_analyse.py spearman): undefined with fewer than three values or no spread."""
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def boot_indices(n: int, draws: int, seed: int) -> np.ndarray:
    """A10.3's draws: one generator per statistic, seeded afresh, n indices with replacement per draw."""
    rng = np.random.default_rng(seed)
    return np.array([rng.integers(0, n, n) for _ in range(draws)])


def interval(values: np.ndarray) -> Dict[str, Any]:
    values = np.asarray(values, float)
    ok = values[~np.isnan(values)]
    return {"ci": [float(v) for v in np.quantile(ok, [0.025, 0.975])] if len(ok) else None,
            "draws_undefined": int(np.isnan(values).sum())}


def boot_stat(stat: Callable[[np.ndarray], float], n: int, draws: int, seed: int) -> Dict[str, Any]:
    idx = boot_indices(n, draws, seed)
    vals = np.array([stat(i) for i in idx])
    return {"value": float(stat(np.arange(n))), **interval(vals)}


def paired_difference(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, draws: int, seed: int,
                      z: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """d = rho(x1, y) - rho(x2, y) on the same draws (partial on z if given): value, percentile interval and the
    one-sided bootstrap P, the share of defined draws with d <= 0."""
    def corr(x, i):
        return partial_spearman(x[i], y[i], z[i]) if z is not None else spearman(x[i], y[i])

    idx = boot_indices(len(y), draws, seed)
    d = np.array([corr(x1, i) - corr(x2, i) for i in idx])
    whole = np.arange(len(y))
    ok = d[~np.isnan(d)]
    return {"value": float(corr(x1, whole) - corr(x2, whole)), **interval(d),
            "p_one_sided": float((ok <= 0).mean()) if len(ok) else None}


def williams_t(r12: float, r13: float, r23: float, n: int) -> Dict[str, float]:
    """Williams's t for r12 against r13, which share variable 1 (as given by Steiger 1980), with n - 3 df; one-sided P."""
    from scipy.stats import t as tdist

    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    denom = 2 * ((n - 1) / (n - 3)) * det + rbar ** 2 * (1 - r23) ** 3
    t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) / denom)
    return {"t": float(t), "df": int(n - 3), "p_one_sided": float(tdist.sf(t, n - 3))}


def masked_subject_effects(Y: np.ndarray, X_au: np.ndarray, labels: Sequence[str], lam: float,
                           keep: np.ndarray) -> np.ndarray:
    """a9_human_target.fit_subject_effects on each subject's kept trials only (keep: stimuli by subjects).

    Every estimating step is human_au_effects' own, as in a9_human_target: intercept only, ridge on the AUs,
    one-vs-rest per label, G-computation over the subject's kept trials. Returns (S, L, E) do arrays."""
    import a9_human_target as a9ht
    import human_au_effects as hae

    names, members = hae.effect_index()
    S = Y.shape[1]
    dos = np.zeros((S, len(labels), len(names)))
    for s in range(S):
        rows = np.flatnonzero(keep[:, s])
        X_cov, X = a9ht._X(X_au[rows])
        pen = np.r_[0.0, np.full(X_au.shape[1], lam)]
        fitted = np.zeros((len(labels), X.shape[1]))
        for l, label in enumerate(labels):
            fitted[l] = hae.fit_ridge_logit(X, (Y[rows, s] == label).astype(float), pen=pen)
        dos[s] = hae.do_effects(X_au[rows], X_cov, fitted, members)
    return dos


def single_identity_rows(manifest: Sequence[Mapping[str, Any]], dataset: str, identity: str,
                         responses: Mapping[str, np.ndarray]) -> Tuple[List[Mapping[str, Any]], List[str]]:
    """For each main configuration, its render on one identity, if that render has a complete response.

    Returns the main rows (for the AU design) and the identity's stimulus ids, in the main set's order."""
    on: Dict[str, str] = {}
    for r in manifest:
        if r["set"] in ("main", "all_identities") and r["dataset"] == dataset and r["identity"] == identity:
            on[r["cfg"]] = r["stim_id"]
    kept, stims = [], []
    for r in manifest:
        if r["set"] == "main" and r["dataset"] == dataset and r["cfg"] in on and on[r["cfg"]] in responses:
            kept.append(r)
            stims.append(on[r["cfg"]])
    return kept, stims


def uplift_reading(ratio: Optional[float]) -> str:
    if ratio is None or not np.isfinite(ratio):
        return "not available"
    if ratio <= MOST:
        return "averaging over four faces accounts for at least half of the second sample's uplift"
    if ratio >= LITTLE:
        return "averaging over four faces explains little of the second sample's uplift"
    return "averaging over four faces explains part of the second sample's uplift"


def excludes_zero_positive(ci: Optional[Sequence[float]]) -> bool:
    return bool(ci is not None and ci[0] > 0)


def excludes_zero(ci: Optional[Sequence[float]]) -> bool:
    return bool(ci is not None and (ci[0] > 0 or ci[1] < 0))


# ---------------------------------------------------------------- shared loaders


def a4_cells():
    an, d, manifest, cells = ie.a4_inputs()
    cells = dict(cells)
    cells["molmo2"] = an.read_shards(an.shard_files(ROOT / "results/a4", "molmo2"), d.design_hash())
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    inputs: List[Path] = [e1617.A4_MANIFEST, e1617.A4_HUMAN, e1617.A4_SUMMARY, e1617.MOLMO2_A4, e1617.MOLMO2_READ_A4,
                          e1617.STAGE_B_A4]
    for m in LOCKED + ("molmo2",):
        inputs += an.shard_files(ROOT / "results/a4", m)
    for m in PANEL:
        cells[m] = e1617.panel_rows("a4", m, manifest)
        inputs += an10.shard_paths(a10.output_dir("stage_b_a4"), m)
    return an, d, manifest, cells, inputs


def a9_cells():
    an, _d = e1215.frozen_a4()
    a9an, a9d, manifest9, cells9 = ie.a9_inputs()
    a9d.check_code_pins(require=True)
    a9d.check_pins()
    design = e1617.load(e1617.A9_SUMMARY)["design"]
    if design != a9d.DESIGN_SELECTED:
        raise SystemExit(f"the locked A9 summary has design {design}")
    cells9 = dict(cells9)
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    inputs: List[Path] = [e1617.A9_MANIFEST, e1617.A9_HUMAN, e1617.A9_SUMMARY, e1617.MOLMO2_A9, e1617.MOLMO2_READ_A9,
                          e1617.STAGE_B_A9]
    for m in LOCKED + ("molmo2",):
        inputs += an.shard_files(ROOT / "results/a9", m)
    if "molmo2" not in cells9:
        cells9["molmo2"] = an.read_shards(an.shard_files(ROOT / "results/a9", "molmo2"), a9d.design_hash())
    for m in PANEL:
        cells9[m] = e1617.panel_rows("a9", m, manifest9)
        inputs += an10.shard_paths(a10.output_dir("stage_b_a9"), m)
    return an, a9an, a9d, manifest9, cells9, design, inputs


def cross_model_table() -> Dict[str, Dict[str, Any]]:
    table = e1617.load(CROSS_MODEL)["table"]
    if sorted(table) != sorted(MODELS):
        raise SystemExit(f"A10.3's table has models {sorted(table)}")
    return table


def accuracy_link(values: Mapping[str, Optional[float]], table: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Spearman's rho of own-face crop accuracy against the given values, with A10.3's bootstrap over models."""
    from scripts import a10_design as a10

    names = sorted(m for m in values if values[m] is not None)
    x = np.array([table[m]["accuracy_real"] for m in names], float)
    y = np.array([values[m] for m in names], float)
    out = boot_stat(lambda i: spearman(x[i], y[i]), len(names), a10.CROSS_MODEL["bootstrap_draws"], a10.SEED)
    return {"models": names, "n": len(names), "rho": out.pop("value"), **out}


# ---------------------------------------------------------------- E21


def human_renormalised_snoek(frame, labels: Sequence[str], label_col: str, lam: float, locked: np.ndarray
                             ) -> Dict[str, Any]:
    import human_au_effects as hae

    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    named = [l for l in labels if l != ABSTAIN_LABEL]
    _s, _b, dos, _n = hae.fit_subject_effects(frame, list(labels), label_col, lam)
    gap = float(np.abs(dos[:, :, fam].mean(axis=0) - locked).max())
    if not gap <= HUMAN_TOLERANCE:
        raise SystemExit(f"the refit human matrix differs from the locked one by {gap!r}")
    _s, _b, dos_p, _n = hae.fit_subject_effects(frame[frame[label_col] != ABSTAIN_LABEL], named, label_col, lam)
    _s, _b, dos_c, _n = hae.fit_subject_effects(frame, named, label_col, lam)
    return {"primary": dos_p[:, :, fam].mean(axis=0), "check": dos_c[:, :, fam].mean(axis=0), "gap": gap,
            "trials_kept": int((frame[label_col] != ABSTAIN_LABEL).sum()), "trials": int(len(frame))}


def human_renormalised_liu(labels: Sequence[str], lam: float, locked: np.ndarray) -> Dict[str, Any]:
    import a9_human_target as a9ht
    import human_au_effects as hae

    names, _ = hae.effect_index()
    fam = hae.family_positions(names)
    data = a9ht.load_liu(ROOT)
    X_au = a9ht.design_matrix(data["p"])
    Y = a9ht.response_labels(data["codes"])
    named = [l for l in labels if l != ABSTAIN_LABEL]
    _b, dos, _n = a9ht.fit_subject_effects(Y, X_au, list(labels), lam)
    gap = float(np.abs(dos[:, :, fam].mean(axis=0) - locked).max())
    if not gap <= HUMAN_TOLERANCE:
        raise SystemExit(f"the refit second-sample human matrix differs from the locked one by {gap!r}")
    wrapped = masked_subject_effects(Y, X_au, list(labels), lam, np.ones(Y.shape, bool))
    wgap = float(np.abs(wrapped - dos).max())
    if not wgap <= FIT_TOLERANCE:
        raise SystemExit(f"the per-subject wrapper with every trial kept differs from a9_human_target by {wgap!r}")
    keep = Y != ABSTAIN_LABEL
    dos_p = masked_subject_effects(Y, X_au, named, lam, keep)
    _b, dos_c, _n = a9ht.fit_subject_effects(Y, X_au, named, lam)
    return {"primary": dos_p[:, :, fam].mean(axis=0), "check": dos_c[:, :, fam].mean(axis=0), "gap": gap,
            "wrapper_gap": wgap, "trials_kept": int(keep.sum()), "trials": int(keep.size)}


def model_entry(name: str, P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float, human: Mapping[str, Any],
                locked_human: np.ndarray, stored: Mapping[str, Any], abstain: int, an) -> Dict[str, Any]:
    tau = an.fit_tau(P, X_au, gender, lam)
    gap = e1617.check(name, tau, locked_human, stored["residual_cea"], an)
    named_cols = [k for k in range(P.shape[1]) if k != abstain]
    tau_p = an.fit_tau(renormalise(P, abstain), X_au, gender, lam)
    tau_c = an.fit_tau(P[:, named_cols], X_au, gender, lam)
    out = {"stored_residual_cea": stored["residual_cea"], "stored_outcome": stored["outcome"],
           "stored_defined": defined(tau), "rebuilt_gap": gap, "n_stimuli": int(len(P)),
           "renormalised": rcea(tau_p, human["primary"], an), "norm": float(np.linalg.norm(tau_p)),
           "defined": defined(tau_p), "check_variant": rcea(tau_c, human["check"], an),
           "check_variant_defined": defined(tau_c)}
    out["difference"] = out["renormalised"] - out["stored_residual_cea"]
    return out


def run_e21(output: Path | None = None) -> Dict[str, Any]:
    import human_au_effects as hae

    t0 = time.time()
    an, d, manifest, cells, inputs = a4_cells()
    store = e1617.load(e1617.A4_HUMAN)
    frames, _ = hae.load_zip(e1617.SNOEK_ZIP)
    inputs = [*inputs, e1617.SNOEK_ZIP, CROSS_MODEL]
    out: Dict[str, Any] = {}
    humans: Dict[str, Dict[str, Any]] = {}
    for dataset in A4_DATASETS:
        task = d.TASK_OF[dataset]
        labels = list(d.HUMAN_LABELS[task])
        e1215.check_labels(store, dataset, labels)
        locked_human, lam = an.human_matrix(store, dataset)
        frame, label_col = frames[dataset]
        if list(hae.LABEL_ORDER[label_col]) != labels:
            raise SystemExit(f"{dataset}: Snoek's labels differ from the design's")
        human = human_renormalised_snoek(frame, labels, label_col, float(lam), locked_human)
        humans[dataset] = human
        abstain = list(d.OPTIONS[task]).index(ABSTAIN_OPTION)
        if abstain != labels.index(ABSTAIN_LABEL):
            raise SystemExit(f"{dataset}: the abstain option and the human 'other' are not the same row")
        main = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
        models = {}
        for m in MODELS:
            responses = an.stimulus_responses(cells[m], task)
            kept = [r for r in main if r["stim_id"] in responses]
            ids, X_au, gender = an.design(kept)
            P = np.vstack([responses[s] for s in ids])
            models[m] = model_entry(f"A4 {dataset} {m}", P, X_au, gender, float(lam), human, locked_human,
                                    e1617.stored(m, dataset), abstain, an)
        out[dataset] = {"labels": labels, "lam": float(lam), "human_refit_gap": human["gap"],
                        "human_trials_kept": human["trials_kept"], "human_trials": human["trials"], "models": models}
        print(f"E21 {dataset}: {time.time() - t0:.0f} s", flush=True)

    an9, a9an, a9d, manifest9, cells9, design, inputs9 = a9_cells()
    store9 = e1617.load(e1617.A9_HUMAN)
    labels9 = list(a9d.HUMAN_LABELS)
    e1215.check_labels(store9, a9d.DATASET, labels9)
    locked9, lam9 = an.human_matrix(store9, a9d.DATASET)
    human9 = human_renormalised_liu(labels9, float(lam9), locked9)
    abstain9 = list(a9d.OPTIONS).index(ABSTAIN_OPTION)
    models9 = {}
    for m in MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept, P, gender, _lost, _faces = a9an.configuration_responses(responses, manifest9, design)
        _ids, X_au, _g = an.design(kept)
        tau = an.fit_tau(P, X_au, gender, float(lam9))
        stored = e1617.stored(m, SECOND)
        gap = e1617.check(f"A9 {m}", tau, locked9, stored["residual_cea"], an)
        renorm = {s: renormalise(p, abstain9) for s, p in responses.items()}
        kept_p, P_p, gender_p, _l, _f = a9an.configuration_responses(renorm, manifest9, design)
        tau_p = an.fit_tau(P_p, an.design(kept_p)[1], gender_p, float(lam9))
        named_cols = [k for k in range(P.shape[1]) if k != abstain9]
        tau_c = an.fit_tau(P[:, named_cols], X_au, gender, float(lam9))
        entry = {"stored_residual_cea": stored["residual_cea"], "stored_outcome": stored["outcome"],
                 "stored_defined": defined(tau), "rebuilt_gap": gap, "n_stimuli": int(len(P)),
                 "renormalised": rcea(tau_p, human9["primary"], an), "norm": float(np.linalg.norm(tau_p)),
                 "defined": defined(tau_p), "check_variant": rcea(tau_c, human9["check"], an),
                 "check_variant_defined": defined(tau_c)}
        entry["difference"] = entry["renormalised"] - entry["stored_residual_cea"]
        models9[m] = entry
    out[SECOND] = {"labels": labels9, "lam": float(lam9), "human_refit_gap": human9["gap"],
                   "wrapper_gap": human9["wrapper_gap"], "human_trials_kept": human9["trials_kept"],
                   "human_trials": human9["trials"], "models": models9}
    inputs += inputs9
    print(f"E21 second sample: {time.time() - t0:.0f} s", flush=True)

    # statistics
    reference = {}
    for task, (wc, ea) in {"basic": ("basic_WC", "basic_EA"),
                           "conversational": ("conversational_WC", "conversational_EA")}.items():
        reference[task] = {"renormalised": rcea(humans[wc]["primary"], humans[ea]["primary"], an),
                           "check_variant": rcea(humans[wc]["check"], humans[ea]["check"], an),
                           "locked": rcea(an.human_matrix(store, wc)[0], an.human_matrix(store, ea)[0], an)}
    for dataset, block in out.items():
        vals = block["models"]
        block["rho_renormalised_vs_locked"] = spearman([vals[m]["renormalised"] for m in MODELS],
                                                       [vals[m]["stored_residual_cea"] for m in MODELS])
    table = cross_model_table()
    accuracy = {ds: accuracy_link({m: out[ds]["models"][m]["renormalised"] for m in MODELS}, table)
                for ds in ("basic_WC", "basic_EA")}
    aligned = [(ds, m) for ds in out for m in MODELS if out[ds]["models"][m]["stored_outcome"] == "Aligned"]
    below = [f"{ds}/{m}" for ds, m in aligned if out[ds]["models"][m]["renormalised"] < BOUND]
    reach = [f"{ds}/{m}" for ds in out for m in MODELS
             if out[ds]["models"][m]["stored_outcome"] != "Aligned" and out[ds]["models"][m]["stored_defined"]
             and out[ds]["models"][m]["defined"] and out[ds]["models"][m]["renormalised"] >= BOUND]
    undefined = {f"{ds}/{m}": {"defined_now": out[ds]["models"][m]["defined"],
                               "renormalised": out[ds]["models"][m]["renormalised"],
                               "norm": out[ds]["models"][m]["norm"]}
                 for ds in out for m in MODELS if not out[ds]["models"][m]["stored_defined"]}
    readings = {
        "1_aligned": ("abstention does not carry any Aligned outcome: each stays at or above 0.30 with the abstain "
                      "option dropped on both sides") if not below else f"below 0.30 without abstention: {below}",
        "2_other_outcomes_reaching_bound": reach,
        "3_undefined": undefined,
        "4_accuracy": {ds: {"rho": v["rho"], "ci": v["ci"]} for ds, v in accuracy.items()},
    }
    payload = header("E21: residual CEA with the abstain option dropped on both sides (model probabilities "
                     "renormalised over the named options; human fits on the trials with a named label)", inputs)
    payload.update(bound=BOUND, degenerate_norm=DEGENERATE_NORM, human_tolerance=HUMAN_TOLERANCE, datasets=out,
                   human_reference=reference, accuracy_link=accuracy,
                   aligned_outcomes=[f"{ds}/{m}" for ds, m in aligned], readings=readings,
                   note="descriptive; no decision, Holm family or locked number changes")
    payload["path"] = str(ie.write(OUTPUTS["e21"], payload, output))
    return payload


# ---------------------------------------------------------------- E22


def crop_rows(model: str) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """A model's own-face crop cells: A3's for the preregistered models, A10 Stage A's for the panel."""
    if model in LOCKED + ("molmo2",):
        path = ROOT / ie.A3_CELLS.format(m=model)
        return ie.frozen_a3().read_cells(path)["rows"], [path]
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    paths = an10.shard_paths(a10.output_dir("stage_a"), model)
    return an10.read_rows(paths, an10.a3_key, a10.design_hash()), list(paths)


def crop_abstention(rows: Sequence[Mapping[str, Any]]) -> float:
    """Mean probability of the abstain option over a model's ok own-face cells (softmax over the six options)."""
    from scripts import a4_analyse as an

    values = [float(an.softmax(r["joint_logprob"])[list(r["options"]).index(ABSTAIN_OPTION)])
              for r in rows if r["status"] == "ok" and r["condition"] == "real"]
    return float(np.mean(values))


def correlations(table: Mapping[str, Mapping[str, Any]], measure: str, cea_key: str, names: Sequence[str],
                 abstention: Mapping[str, Mapping[str, float]], draws: int, seed: int) -> Dict[str, Any]:
    x = np.array([table[m][measure] for m in names], float)
    y = np.array([table[m][cea_key] for m in names], float)
    out = {"models": list(names), "n": len(names)}
    s = boot_stat(lambda i: spearman(x[i], y[i]), len(names), draws, seed)
    out["rho"] = {"value": s.pop("value"), **s}
    for key, z_by in abstention.items():
        z = np.array([z_by[m] for m in names], float)
        p = boot_stat(lambda i: partial_spearman(x[i], y[i], z[i]), len(names), draws, seed)
        out[f"partial_{key}"] = {"value": p.pop("value"), **p}
    return out


def run_e22(output: Path | None = None) -> Dict[str, Any]:
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    table = cross_model_table()
    locked = e1617.load(CROSS_MODEL)["correlations"]
    e16 = e1617.load(E16_OUTPUT)
    draws, seed = a10.CROSS_MODEL["bootstrap_draws"], a10.SEED
    inputs: List[Path] = [CROSS_MODEL, E16_OUTPUT]
    crop_abst = {}
    for m in MODELS:
        rows, paths = crop_rows(m)
        crop_abst[m] = crop_abstention(rows)
        inputs += paths
    out: Dict[str, Any] = {}
    for dataset in a10.CROSS_MODEL["cea"]:
        cea_key = f"{dataset}_residual_cea"
        render_abst = {m: float(e16["datasets"][dataset]["models"][m]["mean_probability"][ABSTAIN_OPTION])
                       for m in MODELS}
        abst = {"render_abstention": render_abst, "crop_abstention": crop_abst}
        # stop check: the full eight reproduce A10.3 exactly
        for measure in a10.CROSS_MODEL["answer_measures"]:
            again = an10.across_models(table, measure, cea_key, draws, seed)
            if again["rho"] != locked[dataset][measure]["rho"] or again["ci"] != locked[dataset][measure]["ci"]:
                raise SystemExit(f"{dataset} {measure}: A10.3's correlation does not reproduce")
        all8 = sorted(MODELS)
        seven = sorted(m for m in MODELS if m != "molmo2")
        measures = {}
        for measure in a10.CROSS_MODEL["answer_measures"]:
            measures[measure] = {"eight": correlations(table, measure, cea_key, all8, abst, draws, seed),
                                 "without_molmo2": correlations(table, measure, cea_key, seven, abst, draws, seed)}
        paired = {}
        for label, names in (("eight", all8), ("without_molmo2", seven)):
            acc = np.array([table[m]["accuracy_real"] for m in names], float)
            pat = np.array([table[m]["crop_residual_pattern_score"] for m in names], float)
            y = np.array([table[m][cea_key] for m in names], float)
            z = np.array([render_abst[m] for m in names], float)
            paired[label] = {
                "rho": paired_difference(acc, pat, y, draws, seed),
                "partial_render_abstention": paired_difference(acc, pat, y, draws, seed, z=z),
                "williams": williams_t(spearman(y, acc), spearman(y, pat), spearman(acc, pat), len(names)),
            }
        out[dataset] = {"render_abstention": render_abst, "measures": measures, "paired": paired,
                        "abstention_rank_correlation": spearman([render_abst[m] for m in all8],
                                                                [crop_abst[m] for m in all8])}
    wc = out["basic_WC"]
    acc7 = wc["measures"]["accuracy_real"]["without_molmo2"]["rho"]
    accp = wc["measures"]["accuracy_real"]["eight"]["partial_render_abstention"]
    pr = wc["paired"]["eight"]
    boot_says = excludes_zero_positive(pr["rho"]["ci"])
    williams_says = pr["williams"]["p_one_sided"] < ALPHA
    readings = {
        "1_without_molmo2": ("the link with accuracy does not rest on Molmo2" if excludes_zero(acc7["ci"])
                             else "without Molmo2 the link with accuracy cannot be told from zero"),
        "2_abstention": ("the link with accuracy survives partialling out abstention" if excludes_zero(accp["ci"])
                         else "the link with accuracy does not survive partialling out abstention, so abstention "
                              "may account for it"),
        "3_paired": ("accuracy tracked residual CEA more closely than the crop pattern score did" if boot_says
                     else "the two correlations cannot be told apart with eight models"),
        "3_williams_agrees": bool(boot_says == williams_says),
    }
    payload = header("E22: the cross-model correlations of A10.3 without Molmo2 and with abstention partialled "
                     "out, and a paired test of accuracy against the crop pattern score", inputs)
    payload.update(draws=draws, seed=seed, crop_abstention=crop_abst, datasets=out, readings=readings,
                   note="descriptive: eight models; readings for basic WC, basic EA reported as it is")
    payload["path"] = str(ie.write(OUTPUTS["e22"], payload, output))
    return payload


# ---------------------------------------------------------------- E23


def run_e23(output: Path | None = None) -> Dict[str, Any]:
    an, a9an, a9d, manifest9, cells9, design, inputs = a9_cells()
    store9 = e1617.load(e1617.A9_HUMAN)
    e1215.check_labels(store9, a9d.DATASET, a9d.HUMAN_LABELS)
    human, lam = an.human_matrix(store9, a9d.DATASET)
    e16 = e1617.load(E16_OUTPUT)
    e17 = e1617.load(E17_OUTPUT)
    inputs = [*inputs, E16_OUTPUT, E17_OUTPUT]
    identities = sorted({r["identity"] for r in manifest9
                         if r["set"] in ("main", "all_identities") and r["dataset"] == a9d.DATASET})
    models = {}
    for m in MODELS:
        responses = an.stimulus_responses(cells9[m], a9d.TASK)
        kept_b, P_b, g_b, _l, _f = a9an.configuration_responses(responses, manifest9, design)
        tau_b = an.fit_tau(P_b, an.design(kept_b)[1], g_b, lam)
        stored = e1617.stored(m, SECOND)
        gap = e1617.check(f"A9 {m}", tau_b, human, stored["residual_cea"], an)
        kept_a, P_a, g_a, lost_a, _f = a9an.configuration_responses(responses, manifest9, "A")
        tau_a = an.fit_tau(P_a, an.design(kept_a)[1], g_a, lam)
        single = {}
        for ident in identities:
            rows, stims = single_identity_rows(manifest9, a9d.DATASET, ident, responses)
            P = np.vstack([responses[s] for s in stims])
            tau = an.fit_tau(P, an.design(rows)[1], np.zeros(len(rows)), lam)
            single[ident] = {"residual_cea": rcea(tau, human, an), "norm": float(np.linalg.norm(tau)),
                             "defined": defined(tau), "n_configurations": len(rows)}
        wc = e1617.stored(m, "basic_WC")["residual_cea"]
        models[m] = {"design_B": stored["residual_cea"], "design_B_defined": defined(tau_b), "rebuilt_gap": gap,
                     "outcome": stored["outcome"], "design_A": rcea(tau_a, human, an),
                     "design_A_norm": float(np.linalg.norm(tau_a)), "design_A_defined": defined(tau_a),
                     "design_A_configurations": len(kept_a), "design_A_lost_share": float(lost_a),
                     "single_identity": single, "basic_WC": wc,
                     "basic_WC_defined": bool(e16["datasets"]["basic_WC"]["models"][m]["defined"]),
                     "one_face_shift": rcea(tau_a, human, an) - wc,
                     "four_face_shift": float(e17["summary"]["second_sample_minus_basic_WC"][m])}
    both = [m for m in MODELS if models[m]["design_A_defined"] and models[m]["basic_WC_defined"]]
    same = [m for m in both if models[m]["design_B_defined"]]
    med_one = float(np.median([models[m]["one_face_shift"] for m in same])) if same else None
    med_four = float(np.median([models[m]["four_face_shift"] for m in same])) if same else None
    ratio = med_one / med_four if same and med_four else None
    summary = {"models_design_A_and_basic_WC_defined": both, "models_compared": same,
               "median_one_face_shift": med_one, "median_four_face_shift": med_four, "ratio": ratio,
               "median_one_face_shift_all_defined": float(np.median([models[m]["one_face_shift"] for m in both]))
               if both else None,
               "models_above_basic_WC": [m for m in both if models[m]["design_A"] > models[m]["basic_WC"]]}
    readings = {
        "1_uplift": uplift_reading(ratio),
        "2_above_basic_WC": f"{len(summary['models_above_basic_WC'])} of {len(both)}",
        "3_aligned_under_design_A": {m: {"design_A": models[m]["design_A"], "at_or_above_bound":
                                         bool(models[m]["design_A"] >= BOUND)}
                                     for m in MODELS if models[m]["outcome"] == "Aligned"},
    }
    payload = header("E23: the second sample with one face per configuration (A9's design A; and each identity "
                     "alone), against the locked four-face design B and basic WC", inputs)
    payload.update(design_locked=design, identities=identities, bound=BOUND, degenerate_norm=DEGENERATE_NORM,
                   thresholds={"most": MOST, "little": LITTLE}, models=models, summary=summary, readings=readings,
                   note="descriptive; the locked design B outcomes stand")
    payload["path"] = str(ie.write(OUTPUTS["e23"], payload, output))
    return payload


# ---------------------------------------------------------------- E24


def crop_frames() -> Dict[str, int]:
    """Each clip's crop frame, from the A3 and A10 Stage A own-face cells; stops unless every cell agrees."""
    frames: Dict[str, set] = {}
    for m in MODELS:
        rows, _paths = crop_rows(m)
        for r in rows:
            if r["status"] == "ok" and r["condition"] == "real":
                frames.setdefault(r["trial_id"], set()).add(tuple(r["sent_frame_indices"]))
    bad = [k for k, v in frames.items() if len(v) != 1 or len(next(iter(v))) != 1]
    if bad:
        raise SystemExit(f"{len(bad)} clips have more than one crop frame, for example {bad[:3]}")
    return {k: int(next(iter(v))[0]) for k, v in sorted(frames.items())}


def run_crop_frame_table(output: Path | None = None) -> Dict[str, Any]:
    """research/reproduction/eu_au_crop_frame.csv from the pulled per-frame rows, by extract_au_measures' own
    aggregation (long_measures), with frame set crop_frame."""
    import pandas as pd

    import extract_au_measures as eam

    pull = e1617.load(CROP_PULL)
    if ie.sha256(CROP_ROWS) != pull["sha256"]:
        raise SystemExit(f"{CROP_ROWS} is not the file the pull manifest records")
    wanted = crop_frames()
    frames = pd.read_csv(CROP_ROWS)
    got = dict(zip(frames.trial_id, frames.frame_index))
    if got != wanted:
        raise SystemExit("the pulled rows are not each clip's crop frame")
    if not (frames.frame_index < frames.declared_frames).all():
        raise SystemExit("a crop frame lies beyond its clip's declared frames")
    table = eam.long_measures(frames, {k: [v] for k, v in wanted.items()})
    table = table[table.frame_set == "model_1fps"].copy()
    if not (table.n_frames == 1).all():
        raise SystemExit("a crop-frame row covers more than one frame")
    table["frame_set"] = CROP_FRAME_SET
    path = Path(output) if output else CROP_TABLE
    table.to_csv(path, index=False)
    print(f"wrote {ie.rel(path)}: {table.trial_id.nunique()} clips, {len(table)} rows")
    return {"path": str(path), "clips": int(table.trial_id.nunique()), "rows": int(len(table))}


def crop_responses_all(human_trials, scc) -> Dict[str, Tuple[Any, List[str]]]:
    """Each model's own-face crop responses in Stage 2's format (E10's crop_responses), the panel's through the
    path scripts/a10_analyse.py crop_pattern_scores takes (its cells written to a scratch folder)."""
    out = {}
    for m in LOCKED + ("molmo2",):
        out[m] = e811.crop_responses(m, human_trials, scc)
    original = ie.A3_CELLS
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ie.A3_CELLS = str(Path(tmp) / "cells_{m}.jsonl")
            for m in PANEL:
                rows, _paths = crop_rows(m)
                (Path(tmp) / f"cells_{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                            encoding="utf-8")
                out[m] = e811.crop_responses(m, human_trials, scc)
        finally:
            ie.A3_CELLS = original
    return out


def run_e24(output: Path | None = None) -> Dict[str, Any]:
    from scripts import a10_design as a10

    scc, scf = e811.stage2_modules()
    an = e811.frozen_a4()
    human = scc.load_human(ie.HUMAN)
    human_trials = ie.human_trials()
    families = list(scf.CUE_SETS["families"])
    ids, tables = e811.stage2_tables(scc, scf, human)
    lam_locked = scc.choose_lambda(scc.build_design(human, tables["composite"]))
    _a, _b, crop = scf.pair_tables(CROP_TABLE, None, families, frame_set=CROP_FRAME_SET)
    crop_ids = sorted(set(_a.index) & set(_b.index) & set(human.trial_id))
    crop = crop.loc[crop_ids]
    lam_crop = scc.choose_lambda(scc.build_design(human, crop))
    table = cross_model_table()
    responses = crop_responses_all(human_trials, scc)
    inputs: List[Path] = [ie.HUMAN, e811.AU_CSV, CROP_TABLE, CROP_PULL, CROSS_MODEL, E10_OUTPUT, *e811.STAGE2_CODE]
    for m in MODELS:
        inputs += crop_rows(m)[1]
    models = {}
    for m in MODELS:
        resp, complete = responses[m]
        kept = [t for t in ids if t in set(complete)]
        again = e811.stage2_run(scf, human, resp, kept, tables["composite"], lam_locked, an.remove_common,
                                scc._pearson)
        gap = abs(again["residual"]["score"] - table[m]["crop_residual_pattern_score"])
        if not gap <= CEA_TOLERANCE:
            raise SystemExit(f"{m}: the composite table route gives {again['residual']['score']!r}, A10.3 has "
                             f"{table[m]['crop_residual_pattern_score']!r}")
        kept_c = [t for t in crop_ids if t in set(complete)]
        part = e811.stage2_run(scf, human, resp, kept_c, crop, lam_crop, an.remove_common, scc._pearson)
        part.pop("B")
        models[m] = {"composite_check_gap": float(gap), "composite_residual_score": again["residual"]["score"],
                     "n_clips": part["n_clips"], "lam": part["lam"], "raw": part["raw"], "residual": part["residual"]}
        print(f"E24 {m}: residual {part['residual']['score']:.3f}", flush=True)
    draws, seed = a10.CROSS_MODEL["bootstrap_draws"], a10.SEED
    names = sorted(MODELS)
    score = np.array([models[m]["residual"]["score"] for m in names], float)
    acc = np.array([table[m]["accuracy_real"] for m in names], float)
    cross = {}
    for dataset in a10.CROSS_MODEL["cea"]:
        y = np.array([table[m][f"{dataset}_residual_cea"] for m in names], float)
        s = boot_stat(lambda i: spearman(score[i], y[i]), len(names), draws, seed)
        cross[dataset] = {"models": names, "rho": s.pop("value"), **s,
                          "paired_with_accuracy": paired_difference(acc, score, y, draws, seed),
                          "williams": williams_t(spearman(y, acc), spearman(y, score), spearman(acc, score),
                                                 len(names))}
    shared = sorted(set(crop.index) & set(tables["composite"].index))
    agreement = {f: float(np.corrcoef(crop.loc[shared, f], tables["composite"].loc[shared, f])[0, 1])
                 for f in families}
    wc = cross["basic_WC"]
    pw = wc["paired_with_accuracy"]
    readings = {
        "1_tracks_stage3": ("with the crop frame's own AUs the cue analysis tracked Stage 3"
                            if excludes_zero_positive(wc["ci"]) else
                            "even with the crop frame's own AUs the cue analysis did not track Stage 3"),
        "2_molmo2": {"residual_score": models["molmo2"]["residual"]["score"],
                     "residual_p": models["molmo2"]["residual"]["p"],
                     "raw_score": models["molmo2"]["raw"]["score"], "raw_p": models["molmo2"]["raw"]["p"]},
        "3_paired": ("accuracy tracked residual CEA more closely than the crop-frame pattern score did"
                     if excludes_zero_positive(pw["ci"]) else
                     "the two correlations cannot be told apart with eight models"),
        "3_williams_agrees": bool(excludes_zero_positive(pw["ci"]) == (wc["williams"]["p_one_sided"] < ALPHA)),
    }
    payload = header("E24: the crop residual pattern score with AUs measured at the crop's own frame (LibreFace and "
                     "OpenFace 3.0 on the full frame the crop was cut from), in place of the composite's tables",
                     inputs)
    payload.update(families=families, n_perm=e811.N_PERM, seed=e811.SEED, lam_locked=lam_locked, lam_crop=lam_crop,
                   clips={"composite": len(ids), "crop_frame": len(crop_ids),
                          "dropped": sorted(set(ids) - set(crop_ids))},
                   family_agreement=agreement, models=models, cross_model=cross, readings=readings,
                   note="descriptive; the detectors were not run on the crop image itself")
    payload["path"] = str(ie.write(OUTPUTS["e24"], payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["e21", "e22", "e23", "crop-frame-table", "e24"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    {"e21": run_e21, "e22": run_e22, "e23": run_e23, "crop-frame-table": run_crop_frame_table,
     "e24": run_e24}[args.part](args.output)


if __name__ == "__main__":
    main()
