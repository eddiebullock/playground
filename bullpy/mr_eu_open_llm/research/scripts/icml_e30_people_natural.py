#!/usr/bin/env python
"""Exploratory addition to E30 (DECISIONS 2026-12-26, written from 10:22 UTC before any cell of the AU12, AU6, planted
or people's copies existed; decisions table row 165): the faces copies against people on natural crops.

E30's prototype and natural-crop rows compare the two copies of a pair with each other. Here each copy is compared
with EU-Emotion's face-only norms (O'Reilly et al., 2016; per clip, the share of respondents choosing each of its six
options, data/eu_emotions_human_entropy.json) on the natural crops with a basic-emotion label:
  answer agreement     the share of respondents choosing the copy's modal answer (zero when that answer is not
                       among the clip's options; the number of such crops is reported);
  observed consistency each clip's share of respondents choosing its target as people's accuracy, the copy's answer
                       against the acted label as its correctness;
  error consistency    from those (Geirhos et al., 2020, as in E38).
For each E30 pair, the paired difference in the direction known in advance minus the reference pair's absolute
difference; told apart when that excess reaches the margin (agreement 0.05, observed and error consistency 0.10) with
its 95% interval (crops resampled, 2,000 draws, seed 20261264) above zero.

    python research/scripts/icml_e30_people_natural.py --copies ideal   # E34's ideal observers: the prediction
    python research/scripts/icml_e30_people_natural.py --copies qwen    # E26 to E28's VLM copies
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = ("DECISIONS 2026-12-26 (written from 10:22 UTC), exploratory addition to E30: the copies against people on "
            "natural crops (decisions table row 165)")
NORMS = ROOT / "data/eu_emotions_human_entropy.json"
OUT = {c: ROOT / f"research/reproduction/icml_e30_people_natural_{c}.json" for c in ("ideal", "qwen", "gemma")}
SEED = 20261264
DRAWS = 2000
MARGINS = {"answer_agreement": 0.05, "observed_consistency": 0.10, "error_consistency": 0.10}
LABEL_TO_EU = {"anger": "Angry", "disgust": "Disgusted", "fear": "Afraid", "happy": "Happy", "sadness": "Sad",
               "surprise": "Surprised", "other": "None of the above"}


def crop_table(P: np.ndarray, labels: Sequence[str], truth: Sequence[str], norms: Sequence[Mapping[str, Any]]) -> Dict[str, np.ndarray]:
    """Per crop: agreement with respondents, the copy's correctness, people's accuracy, observed consistency."""
    agree, m_ok, h_ok, oc, absent = [], [], [], [], []
    for p, t, nm in zip(P, truth, norms):
        a = labels[int(np.argmax(p))]
        eu = LABEL_TO_EU[a]
        dist = nm["human_response_distribution"]
        right = float(a == t)
        ph = float(nm["p_target"])
        agree.append(float(dist.get(eu, 0.0)))
        absent.append(float(eu not in nm["human_options"]))
        m_ok.append(right)
        h_ok.append(ph)
        oc.append(ph if right else 1.0 - ph)
    return {"agree": np.array(agree), "model_correct": np.array(m_ok), "human_correct": np.array(h_ok),
            "oc": np.array(oc), "answer_not_an_option": np.array(absent)}


def metrics(tb: Mapping[str, np.ndarray], idx: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    def mean(a):
        return np.asarray(a.mean()) if idx is None else a[idx].mean(axis=-1)
    agree, oc, pm, ph = mean(tb["agree"]), mean(tb["oc"]), mean(tb["model_correct"]), mean(tb["human_correct"])
    expected = pm * ph + (1 - pm) * (1 - ph)
    with np.errstate(divide="ignore", invalid="ignore"):
        ec = np.where(expected < 1, (oc - expected) / (1 - expected), np.nan)
    return {"answer_agreement": agree, "observed_consistency": oc, "error_consistency": ec}


def interval(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan"), float("nan")]


def pair_block(tables: Mapping[str, Mapping[str, np.ndarray]], a: str, b: str, r1: str, r2: str,
               draws: np.ndarray) -> Dict[str, Any]:
    """a is expected closer to people than b; r1 and r2 are the reference pair (copies trained alike)."""
    point = {m: metrics(tables[m]) for m in (a, b, r1, r2)}
    boot = {m: metrics(tables[m], draws) for m in (a, b, r1, r2)}
    out: Dict[str, Any] = {}
    for k, margin in MARGINS.items():
        d = float(point[a][k] - point[b][k])
        ref = float(abs(point[r1][k] - point[r2][k]))
        ex = d - ref
        ci = interval((boot[a][k] - boot[b][k]) - np.abs(boot[r1][k] - boot[r2][k]))
        out[k] = {"difference": d, "reference_abs_difference": ref, "excess": ex, "ci": ci, "margin": margin,
                  "told_apart": bool(np.isfinite(ex) and ex >= margin and ci[0] > 0)}
    return out


def run(copies: str, output: Optional[Path] = None) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28
    import icml_e30_metric_table as e30
    import icml_e43_sweep_renders as e43
    import icml_exploratory as ie
    from scripts import a4_design as d

    output = output or OUT[copies]
    an, _d = A.frozen()
    labels = list(d.HUMAN_LABELS["basic"])
    norms_all = json.loads(NORMS.read_text(encoding="utf-8"))["trials"]
    models = e30.models_needed()
    with e43.source(copies):
        rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
        planned = {e25.cell_key(c) for c in e28.planned_natural(rows_nat)}
        answers: Dict[str, Dict[str, np.ndarray]] = {}
        missing: List[str] = []
        for m in models:
            cells = e28.read_complete([e28.natural_path(m)], planned, e25.cell_key, m)
            if cells is None:
                missing.append(m)
            else:
                answers[m] = e28.answers_of(cells, an)
    labelled = [r for r in rows_nat if r["basic_label"]]
    emo = [r for r in labelled if all(r["trial_id"] in a for a in answers.values()) and r["trial_id"] in norms_all]
    ids = [r["trial_id"] for r in emo]
    truth = [r["basic_label"] for r in emo]
    norms = [norms_all[i] for i in ids]
    tables = {m: crop_table(np.vstack([a[i] for i in ids]), labels, truth, norms) for m, a in answers.items()}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
    summary: Dict[str, Any] = {
        "what": "The faces copies against EU-Emotion's face-only norms on natural crops (addition to E30)",
        "exploratory": True, "defined_in": DECISION, "copies": copies, "script": ie.rel(Path(__file__)),
        "script_sha256": ie.sha256(Path(__file__)), "norms_sha256": ie.sha256(NORMS), "seed": SEED, "draws": DRAWS,
        "margins": MARGINS, "n_crops": len(ids), "n_labelled": len(labelled), "missing": missing,
        "people": {"mean_p_target": float(np.mean([nm["p_target"] for nm in norms])),
                   "median_respondents": float(np.median([nm["n_respondents"] for nm in norms]))},
        "copies_metrics": {m: {**{k: float(v) for k, v in metrics(tb).items()},
                               "accuracy": float(tb["model_correct"].mean()),
                               "n_answer_not_an_option": int(tb["answer_not_an_option"].sum())}
                           for m, tb in tables.items()},
        "pairs": {}}
    for pair, (a, b, ref) in e30.PAIRS.items():
        r1, r2 = e30.REFERENCES[ref]
        if not all(m in tables for m in (a, b, r1, r2)):
            summary["pairs"][pair] = None
            continue
        hi = e30.EXPECTED_HIGHER[pair]
        lo = b if hi == a else a
        summary["pairs"][pair] = {"expected_closer": hi, **pair_block(tables, hi, lo, r1, r2, draws)}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copies", choices=sorted(OUT), required=True)
    args = ap.parse_args(argv)
    run(args.copies)


if __name__ == "__main__":
    main()
