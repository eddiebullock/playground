#!/usr/bin/env python
"""Exploratory E20 for the ICML 2027 version (DECISIONS 2026-12-25, decisions table row 128).

Post hoc and descriptive. Defined in DECISIONS, with its samples, its stop checks and its readings, before it
ran. On the Stage 3 renders and the same human observers, it keeps the configurations whose AUs co-occur as
in textbook expressions, measures either every AU or only the AUs Stage 2 measured, and asks whether residual
CEA still ranks the eight models as it does on the full randomised design; random subsamples of the same size
are the control.

    python research/scripts/icml_exploratory_e20.py   # writes research/reproduction/icml_e20_cooccurrence.json

Frozen code is imported, never edited. Each model's responses come from its cells by the frozen path
(scripts/a4_analyse.py, checked against its a4-freeze pin by cuealign._frozen); the panel's cells are read by
scripts/a10_analyse.py's own reader. The script stops unless every full-design matrix gives the stored
residual CEA to within 1e-9, the subjects' mean gives the locked human matrix to within E11's tolerance, and
the restricted fit with every AU column gives the frozen fit_tau's matrix to within 1e-12.
"""

from __future__ import annotations

import argparse
import json
import math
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
import icml_exploratory_e16_e17 as e1617  # noqa: E402

ROOT = ie.ROOT
SEED = ie.SEED
DECISION = "DECISIONS 2026-12-25, exploratory E20 (decisions table row 128)"
OUTPUT = "icml_e20_cooccurrence.json"

DATASETS = ("basic_WC", "basic_EA")
MODELS = e1617.MODELS
DRAWS = 500
FRACTION = 0.25
CEA_TOLERANCE = e1617.CEA_TOLERANCE
FIT_TOLERANCE = 1e-12
DEGENERATE_NORM = e1617.DEGENERATE_NORM
# The AUs of Stage 2's four families (research/scripts/same_clip_family_analysis.py FAMILIES):
# brow_raise (AU01, AU02), brow_lower (AU04, AU09), smile (AU06, AU12), mouth_open (AU25, AU26).
STAGE2_AUS = ("AU01", "AU02", "AU04", "AU09", "AU06", "AU12", "AU25", "AU26")
MEASUREMENTS = ("A", "B")
SAMPLES = ("full", "co_occurring", "random")


# ---------------------------------------------------------------- pieces with no data


def family_amplitudes(X_au: np.ndarray, au_cols: Sequence[str], families: Sequence[str]) -> np.ndarray:
    """Stimuli by families: each family's largest amplitude among its columns (left and right by the maximum)."""
    out = np.zeros((X_au.shape[0], len(families)))
    for j, fam in enumerate(families):
        cols = [i for i, c in enumerate(au_cols) if c[:4] == fam]
        out[:, j] = X_au[:, cols].max(axis=1)
    return out


def prototype_scores(F: np.ndarray, families: Sequence[str], classic: Mapping[str, Sequence[str]]) -> np.ndarray:
    """The largest cosine between each stimulus's family vector and a prototype's indicator vector (0 if no AU)."""
    norms = np.linalg.norm(F, axis=1)
    best = np.zeros(F.shape[0])
    for aus in classic.values():
        ind = np.array([1.0 if f in aus else 0.0 for f in families])
        cos = np.divide(F @ ind, norms * np.linalg.norm(ind), out=np.zeros(F.shape[0]), where=norms > 0)
        best = np.maximum(best, cos)
    return best


def quarter(n: int) -> int:
    return int(math.ceil(FRACTION * n))


def top_quarter(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of the ceil(n/4) highest scores, ties broken by one random permutation."""
    perm = rng.permutation(len(scores))
    order = np.lexsort((perm, -scores))
    return np.sort(order[:quarter(len(scores))])


def random_quarter(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n, size=quarter(n), replace=False))


def restricted_members(au_cols: Sequence[str]) -> Tuple[List[str], List[List[int]]]:
    """Family names and their columns among au_cols, one effect per family (the bilateral composite if any)."""
    import human_au_effects as hae

    names, members = hae.effect_index(list(au_cols))
    pos = hae.family_positions(names)
    fams = [names[i].replace("_bilateral", "")[:4] for i in pos]
    return fams, [members[i] for i in pos]


def stage2_columns() -> List[str]:
    import human_au_effects as hae

    return [c for c in hae.AU_COLS if c[:4] in STAGE2_AUS]


def fit_restricted(P: np.ndarray, X_au: np.ndarray, gender: np.ndarray, lam: float,
                   members: Sequence[Sequence[int]]) -> np.ndarray:
    """The frozen fit_tau's steps on the given AU columns: one ridge logistic per option, then G-computation."""
    import human_au_effects as hae

    X_cov = np.column_stack([np.ones(len(P)), gender])
    X = np.column_stack([X_cov, X_au])
    pen = np.r_[0.0, 0.0, np.full(X_au.shape[1], lam)]
    fitted = np.vstack([hae.fit_ridge_logit(X, P[:, k], pen=pen) for k in range(P.shape[1])])
    return hae.do_effects(X_au, X_cov, fitted, members)


def lambda_min(F: np.ndarray, families: Sequence[str]) -> Dict[str, Any]:
    keep = [j for j in range(F.shape[1]) if np.ptp(F[:, j]) > 0]
    corr = np.corrcoef(F[:, keep].T)
    return {"lambda_min": float(np.linalg.eigvalsh(corr).min()),
            "constant_families": [families[j] for j in range(F.shape[1]) if j not in keep]}


def measured_omitted(F: np.ndarray, families: Sequence[str]) -> Dict[str, Any]:
    """The largest absolute correlation between a family measured under (B) and a left-out one."""
    best = {"abs_r": 0.0, "measured": None, "omitted": None}
    for i, a in enumerate(families):
        if a not in STAGE2_AUS or np.ptp(F[:, i]) == 0:
            continue
        for j, b in enumerate(families):
            if b in STAGE2_AUS or np.ptp(F[:, j]) == 0:
                continue
            r = abs(float(np.corrcoef(F[:, i], F[:, j])[0, 1]))
            if r > best["abs_r"]:
                best = {"abs_r": r, "measured": a, "omitted": b}
    return best


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def percentiles(values: Sequence[float]) -> Dict[str, Any]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"q025": None, "q50": None, "q975": None, "n": 0}
    q = np.quantile(v, [0.025, 0.5, 0.975])
    return {"q025": float(q[0]), "q50": float(q[1]), "q975": float(q[2]), "n": int(len(v))}


def reading(rho: float, control: Mapping[str, Any]) -> str:
    """Readings 1 and 2 (DECISIONS row 128)."""
    if not np.isfinite(rho) or control["q025"] is None:
        return "undefined"
    if rho < control["q025"]:
        return "changed the ranking beyond subsampling"
    if rho <= control["q975"]:
        return "within subsampling's own variation"
    return "above subsampling's range"


def rank_of(values: Mapping[str, float], model: str) -> Optional[int]:
    """1 for the highest of the eight values."""
    if not all(np.isfinite(v) for v in values.values()):
        return None
    order = sorted(values, key=lambda m: -values[m])
    return order.index(model) + 1


# ---------------------------------------------------------------- inputs


def model_inputs(dataset: str, an, d, manifest, cells, store) -> Dict[str, Any]:
    """The dataset's main renders, each model's responses by stimulus id, and the human matrix."""
    task = d.TASK_OF[dataset]
    e1215.check_labels(store, dataset, d.HUMAN_LABELS[task])
    human, lam = an.human_matrix(store, dataset)
    main = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset]
    ids_all, X_all, g_all = an.design(main)
    responses = {m: an.stimulus_responses(cells[m], task) for m in MODELS}
    return {"task": task, "human": human, "lam": float(lam), "ids": ids_all, "X_au": X_all, "gender": g_all,
            "responses": responses}


def model_design(inp: Mapping[str, Any], model: str, keep: Optional[np.ndarray]) -> Tuple[np.ndarray, ...]:
    """P, X_au and gender for the renders in keep (indices into the main set) that the model's path keeps."""
    idx = range(len(inp["ids"])) if keep is None else keep
    resp = inp["responses"][model]
    rows = [i for i in idx if inp["ids"][i] in resp]
    P = np.vstack([resp[inp["ids"][i]] for i in rows])
    return P, inp["X_au"][rows], inp["gender"][rows]


def model_values(inp: Mapping[str, Any], keep: Optional[np.ndarray], members_b, cols_b_idx, an) -> Dict[str, Any]:
    out = {"A": {}, "B": {}, "norm_A": {}, "norm_B": {}}
    for m in MODELS:
        P, X_au, gender = model_design(inp, m, keep)
        tau_a = an.fit_tau(P, X_au, gender, inp["lam"])
        tau_b = fit_restricted(P, X_au[:, cols_b_idx], gender, inp["lam"], members_b)
        out["A"][m] = (tau_a, P.shape[0])
        out["B"][m] = (tau_b, P.shape[0])
    return out


def human_matrices(frame, labels, label_col, lam: float, cols_b: Sequence[str]) -> Dict[str, np.ndarray]:
    import human_au_effects as hae

    _subs, _b, dos, _n = hae.fit_subject_effects(frame, labels, label_col, lam)
    names, _ = hae.effect_index()
    mat_a = dos[:, :, hae.family_positions(names)].mean(axis=0)
    _subs, _b, dos_b, _n = hae.fit_subject_effects(frame, labels, label_col, lam, au_cols=list(cols_b))
    names_b, _ = hae.effect_index(list(cols_b))
    mat_b = dos_b[:, :, hae.family_positions(names_b)].mean(axis=0)
    return {"A": mat_a, "B": mat_b}


def values_for(fits: Mapping[str, Any], human: Mapping[str, np.ndarray], an) -> Dict[str, Dict[str, Any]]:
    out = {}
    for meas in MEASUREMENTS:
        vals, norms, sizes = {}, {}, {}
        for m in MODELS:
            tau, n = fits[meas][m]
            vals[m] = e1215.residual_cea(tau, human[meas], an.remove_common, an.cosine)
            norms[m] = float(np.linalg.norm(tau))
            sizes[m] = int(n)
        out[meas] = {"values": vals, "norms": norms, "renders_used": sizes}
    return out


# ---------------------------------------------------------------- run


def run(output: Path | None = None, draws: int = DRAWS) -> Dict[str, Any]:
    import human_au_effects as hae

    an, d, manifest, cells = ie.a4_inputs()
    cells = dict(cells)
    cells["molmo2"] = an.read_shards(an.shard_files(ROOT / "results/a4", "molmo2"), d.design_hash())
    from scripts import a10_analyse as an10
    from scripts import a10_design as a10

    inputs: List[Path] = [e1617.A4_MANIFEST, e1617.A4_HUMAN, e1617.SNOEK_ZIP, e1617.A4_SUMMARY, e1617.MOLMO2_A4,
                          e1617.STAGE_B_A4]
    for m in e1617.LOCKED + ("molmo2",):
        inputs += an.shard_files(ROOT / "results/a4", m)
    for m in e1617.PANEL:
        cells[m] = e1617.panel_rows("a4", m, manifest)
        inputs += an10.shard_paths(a10.output_dir("stage_b_a4"), m)
    store = e1617.load(e1617.A4_HUMAN)
    frames, _ = hae.load_zip(e1617.SNOEK_ZIP)
    families = list(hae.FAMILIES)
    cols_b = stage2_columns()
    cols_b_idx = [hae.AU_COLS.index(c) for c in cols_b]
    fams_b, members_b = restricted_members(cols_b)
    if sorted(fams_b) != sorted(STAGE2_AUS):
        raise SystemExit(f"(B) has families {fams_b}, not Stage 2's AUs")
    _f, members_all = restricted_members(hae.AU_COLS)
    if [list(x) for x in members_all] != [list(x) for x in an.FAMILY_MEMBERS]:
        raise SystemExit("the restricted members of every AU column differ from the frozen FAMILY_MEMBERS")

    payload = e1617.header("E20: residual CEA on the renders when cues co-occur as in textbook expressions and "
                           "only Stage 2's AUs are measured, against random subsamples of the same size", inputs)
    payload.update(defined_in=DECISION, script=ie.rel(Path(__file__)), script_sha256=ie.sha256(Path(__file__)),
                   seed=SEED, draws=draws, fraction=FRACTION, stage2_aus=list(STAGE2_AUS),
                   measured_B_families=fams_b, measured_B_columns=cols_b,
                   prototypes={k: list(v) for k, v in hae.CLASSIC.items()})
    tie_rng = np.random.default_rng(SEED)
    draw_rng = np.random.default_rng(SEED)
    out: Dict[str, Any] = {}
    for dataset in DATASETS:
        t0 = time.time()
        inp = model_inputs(dataset, an, d, manifest, cells, store)
        frame, label_col = frames[dataset]
        labels = hae.LABEL_ORDER[label_col]
        locked = {m: e1617.stored(m, dataset)["residual_cea"] for m in MODELS}
        F_h = family_amplitudes(frame[hae.AU_COLS].to_numpy(float), hae.AU_COLS, families)
        F_r = family_amplitudes(inp["X_au"], hae.AU_COLS, families)
        s_h = prototype_scores(F_h, families, hae.CLASSIC)
        s_r = prototype_scores(F_r, families, hae.CLASSIC)
        keep_h = top_quarter(s_h, tie_rng)
        keep_r = top_quarter(s_r, tie_rng)

        # full sample, with the stop checks
        human_full = human_matrices(frame, labels, label_col, inp["lam"], cols_b)
        gap_h = float(np.abs(human_full["A"] - inp["human"]).max())
        if gap_h > e811.HUMAN_MATRIX_TOLERANCE:
            raise SystemExit(f"{dataset}: the subjects' mean differs from the locked human matrix by {gap_h}")
        fits_full = model_values(inp, None, members_b, cols_b_idx, an)
        fit_gap = 0.0
        for m in MODELS:
            P, X_au, gender = model_design(inp, m, None)
            same = fit_restricted(P, X_au, gender, inp["lam"], an.FAMILY_MEMBERS)
            fit_gap = max(fit_gap, float(np.abs(same - fits_full["A"][m][0]).max()))
        if fit_gap > FIT_TOLERANCE:
            raise SystemExit(f"{dataset}: the restricted fit with every column differs from fit_tau by {fit_gap}")
        full = values_for(fits_full, {"A": inp["human"], "B": human_full["B"]}, an)
        cea_gap = 0.0
        for m in MODELS:
            g = abs(full["A"]["values"][m] - locked[m])
            if not g <= CEA_TOLERANCE:
                raise SystemExit(f"{dataset} {m}: full-design residual CEA {full['A']['values'][m]!r}, "
                                 f"stored {locked[m]!r}")
            cea_gap = max(cea_gap, g)

        # co-occurring sample
        human_co = human_matrices(frame.iloc[keep_h], labels, label_col, inp["lam"], cols_b)
        co = values_for(model_values(inp, keep_r, members_b, cols_b_idx, an), human_co, an)

        # random control
        rho_draws = {meas: [] for meas in MEASUREMENTS}
        val_draws = {meas: {m: [] for m in MODELS} for meas in MEASUREMENTS}
        small = {meas: {m: 0 for m in MODELS} for meas in MEASUREMENTS}
        lam_draws = {"human": [], "renders": []}
        mo_draws = {"human": [], "renders": []}
        for _b in range(draws):
            idx_h = random_quarter(len(frame), draw_rng)
            idx_r = random_quarter(len(inp["ids"]), draw_rng)
            hm = human_matrices(frame.iloc[idx_h], labels, label_col, inp["lam"], cols_b)
            v = values_for(model_values(inp, idx_r, members_b, cols_b_idx, an), hm, an)
            for meas in MEASUREMENTS:
                rho_draws[meas].append(spearman([v[meas]["values"][m] for m in MODELS], [locked[m] for m in MODELS]))
                for m in MODELS:
                    val_draws[meas][m].append(v[meas]["values"][m])
                    small[meas][m] += int(v[meas]["norms"][m] < DEGENERATE_NORM)
            lam_draws["human"].append(lambda_min(F_h[idx_h], families)["lambda_min"])
            lam_draws["renders"].append(lambda_min(F_r[idx_r], families)["lambda_min"])
            mo_draws["human"].append(measured_omitted(F_h[idx_h], families)["abs_r"])
            mo_draws["renders"].append(measured_omitted(F_r[idx_r], families)["abs_r"])

        entry: Dict[str, Any] = {
            "n": {"human_trials": int(len(frame)), "renders": int(len(inp["ids"])), "kept_human": int(len(keep_h)),
                  "kept_renders": int(len(keep_r))},
            "prototype_score": {
                "human": {"lowest_kept": float(s_h[keep_h].min()), "median_all": float(np.median(s_h)),
                          "median_kept": float(np.median(s_h[keep_h]))},
                "renders": {"lowest_kept": float(s_r[keep_r].min()), "median_all": float(np.median(s_r)),
                            "median_kept": float(np.median(s_r[keep_r]))}},
            "locked_residual_cea": locked,
            "stop_checks": {"max_gap_to_stored_residual_cea": cea_gap, "max_gap_to_locked_human_matrix": gap_h,
                            "max_gap_restricted_fit_to_fit_tau": fit_gap},
            "cooccurrence": {
                "full": {"human": {**lambda_min(F_h, families), "measured_omitted": measured_omitted(F_h, families)},
                         "renders": {**lambda_min(F_r, families),
                                     "measured_omitted": measured_omitted(F_r, families)}},
                "co_occurring": {
                    "human": {**lambda_min(F_h[keep_h], families),
                              "measured_omitted": measured_omitted(F_h[keep_h], families)},
                    "renders": {**lambda_min(F_r[keep_r], families),
                                "measured_omitted": measured_omitted(F_r[keep_r], families)}},
                "random": {k: {"lambda_min": percentiles(lam_draws[k]),
                               "measured_omitted_abs_r": percentiles(mo_draws[k])} for k in ("human", "renders")}},
            "measurements": {},
        }
        for meas in MEASUREMENTS:
            control = percentiles(rho_draws[meas])
            rho_full = spearman([full[meas]["values"][m] for m in MODELS], [locked[m] for m in MODELS])
            rho_co = spearman([co[meas]["values"][m] for m in MODELS], [locked[m] for m in MODELS])
            entry["measurements"][meas] = {
                "full": {**full[meas], "rho_with_locked": rho_full,
                         "molmo2_rank": rank_of(full[meas]["values"], "molmo2")},
                "co_occurring": {**co[meas], "rho_with_locked": rho_co,
                                 "molmo2_rank": rank_of(co[meas]["values"], "molmo2"),
                                 "small_matrices": [m for m in MODELS if co[meas]["norms"][m] < DEGENERATE_NORM]},
                "random": {"rho_with_locked": control,
                           "rho_undefined_draws": int(sum(not np.isfinite(r) for r in rho_draws[meas])),
                           "values": {m: percentiles(val_draws[meas][m]) for m in MODELS},
                           "draws_with_small_matrix": dict(small[meas])},
                "reading": reading(rho_co, control),
            }
        out[dataset] = entry
        print(f"E20 {dataset}: A {entry['measurements']['A']['reading']}, B {entry['measurements']['B']['reading']} "
              f"({time.time() - t0:.0f} s)", flush=True)
    payload["datasets"] = out
    payload["summary"] = {
        "reading_1_B": {k: out[k]["measurements"]["B"]["reading"] for k in DATASETS},
        "reading_2_A": {k: out[k]["measurements"]["A"]["reading"] for k in DATASETS},
        "reading_3_full_B_rho": {k: out[k]["measurements"]["B"]["full"]["rho_with_locked"] for k in DATASETS},
        "reading_4_molmo2_rank": {k: {meas: {s: out[k]["measurements"][meas][s]["molmo2_rank"]
                                             for s in ("full", "co_occurring")} for meas in MEASUREMENTS}
                                  for k in DATASETS},
    }
    payload["path"] = str(ie.write(OUTPUT, payload, output))
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args(argv)
    run(args.output, args.draws)


if __name__ == "__main__":
    main()
