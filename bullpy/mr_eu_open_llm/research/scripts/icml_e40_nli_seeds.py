#!/usr/bin/env python
"""Exploratory E40 for the ICML 2027 version (DECISIONS 2026-12-26, written from 04:45 UTC; decisions table row 144).

A third test bed in which cue use differs without design. McCoy, Min and Linzen (2020) fine-tuned BERT-base on MNLI
100 times from one pretrained model with different seeds; the runs reach nearly the same MNLI accuracy but rely on the
lexical-overlap heuristic to very different degrees, measured on HANS (McCoy, Pavlick and Linzen 2019). Do metrics
against people's labels on natural MNLI items track that reliance, and only through the natural items on which full
lexical overlap and people's label come apart?

    python research/scripts/icml_e40_nli_seeds.py prepare     # downloads, pairing and provenance checks
    python research/scripts/icml_e40_nli_seeds.py analyse

Only released predictions are used; no model is run or trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DECISION = "DECISIONS 2026-12-26 (written from 04:45 UTC), exploratory E40 (decisions table row 144)"
WORK = Path(os.environ.get("E40_WORK", str(ROOT / "results/icml_e40")))      # never committed
INPUTS = ROOT / "research/reproduction/icml_e40_inputs.json"
SUMMARY = ROOT / "research/reproduction/icml_e40_nli_seeds.json"
HANS_REPO = "tommccoy1/hans"
HANS_FILES = ("berts_of_a_feather/all_mnli_development_set_predictions.txt",
              "berts_of_a_feather/all_hans_predictions.txt",
              "berts_of_a_feather/mnli_development_set_number_of_correct_responses.txt",
              "berts_of_a_feather/berts_of_a_feather_accuracies_by_run.csv",
              "heuristics_evaluation_set.txt")
MULTINLI = "https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip"
MULTINLI_DEV = "multinli_1.0/multinli_1.0_dev_matched.jsonl"
CHAOS = "https://huggingface.co/datasets/earino/chaosnli/resolve/main/raw/chaosNLI_mnli_m.jsonl"
LABELS = ("entailment", "neutral", "contradiction")
SHORT = {"e": "entailment", "n": "neutral", "c": "contradiction"}
METRICS = ("answer_agreement", "observed_consistency", "error_consistency", "accuracy_difference")
DRAWS = 2000
SEED = 20261244
SWEEP_SEED = 20261245
SWEEP_DRAWS = 500
SUBSETS = 200
KS = (0, 5, 10, 20, 40, 80, None)          # None: every dissociating item
TOKEN = re.compile(r"[a-z0-9']+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


# --------------------------------------------------------------------------
# The cue (pure)
# --------------------------------------------------------------------------


def tokens(text: str) -> List[str]:
    return TOKEN.findall(text.lower())


def overlap(premise: str, hypothesis: str) -> float:
    """The share of the hypothesis's word tokens that occur among the premise's."""
    h = tokens(hypothesis)
    if not h:
        return 0.0
    p = set(tokens(premise))
    return sum(t in p for t in h) / len(h)


def lambda_min(cue: np.ndarray, entailment: np.ndarray) -> float:
    x, y = np.asarray(cue, float), np.asarray(entailment, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(max(1.0 - abs(np.corrcoef(x, y)[0, 1]), 0.0))


def norm(s: str) -> str:
    return " ".join(str(s).split())


# --------------------------------------------------------------------------
# Metrics against people, vectorised over runs and draws (pure)
# --------------------------------------------------------------------------


def item_arrays(preds: np.ndarray, shares: np.ndarray, gold: np.ndarray) -> Dict[str, np.ndarray]:
    """preds: (items, runs) label indices; shares: (items, 3) annotator shares; gold: (items,) label index."""
    n = np.arange(len(gold))
    agree = shares[n[:, None], preds]                         # share of annotators giving the run's label
    m_ok = (preds == gold[:, None]).astype(float)
    h_ok = shares[n, gold]
    oc = np.where(m_ok > 0, h_ok[:, None], 1.0 - h_ok[:, None])
    return {"agree": agree, "m_ok": m_ok, "h_ok": h_ok, "oc": oc}


def metrics_from_means(agree, oc, pm, ph) -> Dict[str, np.ndarray]:
    expected = pm * ph + (1 - pm) * (1 - ph)
    with np.errstate(divide="ignore", invalid="ignore"):
        ec = np.where(expected < 1, (oc - expected) / (1 - expected), np.where(oc >= 1, 1.0, np.nan))
    return {"answer_agreement": agree, "observed_consistency": oc, "error_consistency": ec,
            "accuracy_difference": np.abs(pm - ph)}


def run_metrics(arr: Mapping[str, np.ndarray], weights: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Each run's metrics: (runs,) with weights None, or (draws, runs) with item weights (draws, items)."""
    if weights is None:
        w = np.ones((1, arr["agree"].shape[0]))
    else:
        w = np.atleast_2d(weights)
    total = w.sum(axis=1, keepdims=True)
    agree = (w @ arr["agree"]) / total
    oc = (w @ arr["oc"]) / total
    pm = (w @ arr["m_ok"]) / total
    ph = (w @ arr["h_ok"][:, None]) / total
    out = metrics_from_means(agree, oc, pm, ph)
    return {k: (v[0] if weights is None else v) for k, v in out.items()}


def closer(metric: str, values: np.ndarray) -> np.ndarray:
    return -values if metric == "accuracy_difference" else values


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman's rho between x and y along the last axis (ties averaged), row by row."""
    from scipy.stats import rankdata

    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(axis=-1, keepdims=True)
    ry = ry - ry.mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rx * ry).sum(axis=-1) / np.sqrt((rx ** 2).sum(axis=-1) * (ry ** 2).sum(axis=-1))


def interval(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan"), float("nan")]


def correlations(arr: Mapping[str, np.ndarray], h: np.ndarray, idx: np.ndarray, rng: np.random.Generator,
                 draws: int) -> Dict[str, Dict[str, Any]]:
    """Spearman's rho across runs between h and each metric on items idx, with draws resampling runs and items."""
    sub = {k: v[idx] for k, v in arr.items()}
    point = run_metrics(sub)
    n_items, n_runs = len(idx), len(h)
    counts = rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=draws).astype(float)   # items resampled
    runs = rng.integers(0, n_runs, size=(draws, n_runs))                                            # runs resampled
    drawn = run_metrics(sub, counts)
    out = {}
    for m in METRICS:
        rho = float(spearman_rows(h[None, :], closer(m, point[m])[None, :])[0])
        vals = np.take_along_axis(closer(m, drawn[m]), runs, axis=1)
        rhos = spearman_rows(h[runs], vals)
        out[m] = {"rho": rho, "ci": interval(rhos), "above_zero": bool(interval(rhos)[0] > 0),
                  "excludes_zero": bool(interval(rhos)[0] > 0 or interval(rhos)[1] < 0)}
    return out


# --------------------------------------------------------------------------
# Prepare (Mac)
# --------------------------------------------------------------------------


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def hans_commit() -> str:
    with urllib.request.urlopen(f"https://api.github.com/repos/{HANS_REPO}/commits/master") as r:
        return json.loads(r.read().decode("utf-8"))["sha"]


def read_multinli_dev(path: Path) -> List[Dict[str, Any]]:
    out = []
    with zipfile.ZipFile(path) as z:
        with z.open(MULTINLI_DEV) as f:
            for line in f:
                d = json.loads(line)
                out.append({"pair_id": d["pairID"], "premise": d["sentence1"], "hypothesis": d["sentence2"],
                            "gold": d["gold_label"], "annotators": list(d["annotator_labels"])})
    return out


def run_prepare(args: argparse.Namespace) -> None:
    data = WORK / "data"
    commit = args.hans_commit or hans_commit()
    record: Dict[str, Any] = {"defined_in": DECISION, "hans_repo": HANS_REPO, "hans_commit": commit, "files": {}}
    for f in HANS_FILES:
        p = fetch(f"https://raw.githubusercontent.com/{HANS_REPO}/{commit}/{f}", data / "hans" / os.path.basename(f))
        record["files"][f] = sha256(p)
    z = fetch(MULTINLI, data / "multinli_1.0.zip")
    record["files"]["multinli_1.0.zip"] = sha256(z)
    c = fetch(CHAOS, data / "chaosNLI_mnli_m.jsonl")
    record["files"]["chaosNLI_mnli_m.jsonl"] = sha256(c)
    record["checks"] = check_inputs()
    INPUTS.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(INPUTS, sha256(INPUTS))


def load_inputs() -> Dict[str, Any]:
    data = WORK / "data"
    dev = [d for d in read_multinli_dev(data / "multinli_1.0.zip") if d["gold"] in LABELS]
    lines = (data / "hans" / "mnli_development_set_number_of_correct_responses.txt").read_text(encoding="utf-8").splitlines()
    mccoy = []
    for line in lines[1:]:
        parts = line.split("\t")
        mccoy.append({"index": int(parts[0]), "premise": parts[1], "hypothesis": parts[2], "gold": parts[3]})
    preds = [line.strip().split(",") for line in
             (data / "hans" / "all_mnli_development_set_predictions.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    hans_preds = [line.strip().split(",") for line in
                  (data / "hans" / "all_hans_predictions.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    hans_rows = (data / "hans" / "heuristics_evaluation_set.txt").read_text(encoding="utf-8").splitlines()
    head = hans_rows[0].split("\t")
    hans = [dict(zip(head, r.split("\t"))) for r in hans_rows[1:] if r.strip()]
    chaos = [json.loads(line) for line in (data / "chaosNLI_mnli_m.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"dev": dev, "mccoy": mccoy, "preds": preds, "hans_preds": hans_preds, "hans": hans, "chaos": chaos}


def check_inputs() -> Dict[str, Any]:
    x = load_inputs()
    dev, mccoy = x["dev"], x["mccoy"]
    if len(dev) != len(mccoy) or len(x["preds"]) != len(dev):
        raise SystemExit(f"item counts differ: MultiNLI {len(dev)}, McCoy text {len(mccoy)}, predictions {len(x['preds'])}")
    bad = [i for i, (a, b) in enumerate(zip(dev, mccoy))
           if norm(a["premise"]) != norm(b["premise"]) or norm(a["hypothesis"]) != norm(b["hypothesis"]) or a["gold"] != b["gold"]]
    if bad:
        raise SystemExit(f"{len(bad)} McCoy items differ from MultiNLI's, e.g. {bad[:3]}")
    if len(x["hans_preds"]) != len(x["hans"]):
        raise SystemExit("HANS predictions and items differ in number")
    runs = {len(r) for r in x["preds"]} | {len(r) for r in x["hans_preds"]}
    if runs != {100}:
        raise SystemExit(f"expected 100 runs per line, found {sorted(runs)}")
    by_pair = {d["pair_id"]: d for d in read_multinli_dev(WORK / "data/multinli_1.0.zip")}
    mismatched = [c["uid"] for c in x["chaos"]
                  if c["uid"] not in by_pair or list(c["old_labels"]) != by_pair[c["uid"]]["annotators"]]
    return {"items": len(dev), "runs": 100, "hans_items": len(x["hans"]), "chaos_items": len(x["chaos"]),
            "chaos_old_labels_mismatched": len(mismatched), "chaos_usable": len(mismatched) == 0}


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def label_index(s: str) -> int:
    s = SHORT.get(s, s)
    return LABELS.index(s)


def hans_accuracy(hans: Sequence[Mapping[str, str]], hans_preds: Sequence[Sequence[str]]) -> Dict[str, np.ndarray]:
    """Each run's accuracy on HANS's non-entailed items, overall and by heuristic (a prediction other than entailment
    counts as non-entailment)."""
    gold = np.array([r["gold_label"] for r in hans])
    heur = np.array([r["heuristic"] for r in hans])
    pred_ent = np.array([[p == "entailment" for p in row] for row in hans_preds])
    non = gold == "non-entailment"
    out = {"non_entailed": (~pred_ent[non]).mean(axis=0)}
    for hname in sorted(set(heur)):
        out[f"non_entailed_{hname}"] = (~pred_ent[non & (heur == hname)]).mean(axis=0)
        out[f"entailed_{hname}"] = pred_ent[(~non) & (heur == hname)].mean(axis=0)
    return out


def item_set(items: Sequence[Mapping[str, Any]], preds: Sequence[Sequence[str]]) -> Dict[str, Any]:
    p = np.array([[label_index(v) for v in row] for row in preds])
    shares = np.array([it["shares"] for it in items], float)
    gold = np.array([label_index(it["gold"]) for it in items])
    o = np.array([overlap(it["premise"], it["hypothesis"]) for it in items])
    full = o >= 1.0
    ent = gold == 0
    return {"arr": item_arrays(p, shares, gold), "overlap": o, "full": full, "entailment": ent,
            "dissociating": full & ~ent, "n": len(items)}


def sweep(s: Mapping[str, Any], h: np.ndarray) -> Dict[str, Any]:
    co = np.flatnonzero(~s["dissociating"])
    dis = np.flatnonzero(s["dissociating"])
    rng = np.random.default_rng(SWEEP_SEED)
    out = {}
    for k in KS:
        kk = len(dis) if k is None else k
        if kk > len(dis):
            continue
        n_sub = 1 if kk in (0, len(dis)) else SUBSETS
        lam, hits, rhos = [], {m: [] for m in METRICS}, {m: [] for m in METRICS}
        for j in range(n_sub):
            pick = rng.choice(dis, size=kk, replace=False) if 0 < kk < len(dis) else dis[:kk]
            idx = np.concatenate([co, np.sort(pick)])
            lam.append(lambda_min(s["full"][idx], s["entailment"][idx]))
            got = correlations(s["arr"], h, idx, np.random.default_rng([SWEEP_SEED, kk, j]), SWEEP_DRAWS)
            for m in METRICS:
                hits[m].append(got[m]["above_zero"])
                rhos[m].append(got[m]["rho"])
        out["all" if k is None else str(k)] = {
            "k": kk, "n_subsets": n_sub, "lambda_min_mean": float(np.mean(lam)),
            "share_above_zero": {m: float(np.mean(hits[m])) for m in METRICS},
            "rho_mean": {m: float(np.mean(rhos[m])) for m in METRICS}}
    return out


def run_analyse(output: Path = SUMMARY, do_sweep: bool = True) -> Dict[str, Any]:
    x = load_inputs()
    dev = x["dev"]
    h_all = hans_accuracy(x["hans"], x["hans_preds"])
    h = h_all["non_entailed"]
    table = {}
    csv_lines = (WORK / "data/hans/berts_of_a_feather_accuracies_by_run.csv").read_text(encoding="utf-8-sig").splitlines()
    head = csv_lines[0].split(",")
    for line in csv_lines[1:]:
        parts = line.split(",")
        if parts and parts[0].startswith("Run"):
            table[int(parts[0].split()[1])] = dict(zip(head, parts))
    theirs = np.array([np.mean([float(table[r][c]) for c in ("Lexical (nonent)", "Subseq (nonent)", "Constituent (nonent)")])
                       for r in range(100)])
    if np.max(np.abs(theirs - h)) > 0.001:
        raise SystemExit(f"HANS accuracies differ from McCoy et al.'s table by up to {np.max(np.abs(theirs - h)):.4f}")
    five = [{"premise": d["premise"], "hypothesis": d["hypothesis"], "gold": d["gold"],
             "shares": [sum(SHORT.get(a, a) == lab for a in d["annotators"]) / len(d["annotators"]) for lab in LABELS]}
            for d in dev]
    sets = {"mnli_five_annotators": (five, x["preds"])}
    checks = check_inputs()
    if checks["chaos_usable"]:
        by_pair = {d["pair_id"]: i for i, d in enumerate(dev)}
        chaos_items, chaos_preds = [], []
        for c in x["chaos"]:
            i = by_pair.get(c["uid"])
            if i is None:
                continue
            counts = c.get("label_count") or [round(v * 100) for v in c["label_dist"]]
            total = float(sum(counts))
            chaos_items.append({"premise": dev[i]["premise"], "hypothesis": dev[i]["hypothesis"],
                                "gold": SHORT.get(c["majority_label"], c["majority_label"]),
                                "shares": [counts[0] / total, counts[1] / total, counts[2] / total]})
            chaos_preds.append(x["preds"][i])
        sets["chaosnli_100_annotators"] = (chaos_items, chaos_preds)
    mnli_acc = np.array([[p == d["gold"] for p in row] for row, d in zip(x["preds"], dev)]).mean(axis=0)
    summary: Dict[str, Any] = {
        "what": "E40: 100 BERT MNLI fine-tuning seeds; lexical-overlap reliance on HANS against metrics vs people on natural items",
        "exploratory": True, "defined_in": DECISION, "script": rel(Path(__file__)), "script_sha256": sha256(Path(__file__)),
        "inputs_sha256": sha256(INPUTS), "checks": checks, "draws": DRAWS, "seeds": {"readings": SEED, "sweep": SWEEP_SEED},
        "described": {"hans_non_entailed": {"min": float(h.min()), "max": float(h.max()), "median": float(np.median(h))},
                      "hans_by_heuristic_median": {k: float(np.median(v)) for k, v in h_all.items()},
                      "mnli_accuracy": {"min": float(mnli_acc.min()), "max": float(mnli_acc.max())},
                      "max_abs_difference_from_mccoy_table": float(np.max(np.abs(theirs - h)))},
        "sets": {}}
    rng = np.random.default_rng(SEED)
    for name, (items, preds) in sets.items():
        s = item_set(items, preds)
        every = np.arange(s["n"])
        block: Dict[str, Any] = {
            "n_items": int(s["n"]), "n_full_overlap": int(s["full"].sum()), "n_dissociating": int(s["dissociating"].sum()),
            "lambda_min": {"all": lambda_min(s["full"], s["entailment"]),
                           "co_occurring": lambda_min(s["full"][~s["dissociating"]], s["entailment"][~s["dissociating"]])},
            "reading_1_all": correlations(s["arr"], h, every, rng, DRAWS),
            "reading_2_dissociating": correlations(s["arr"], h, np.flatnonzero(s["dissociating"]), rng, DRAWS)
            if s["dissociating"].sum() >= 2 else None,
            "reading_2_co_occurring": correlations(s["arr"], h, np.flatnonzero(~s["dissociating"]), rng, DRAWS),
        }
        if do_sweep and name == "mnli_five_annotators":
            block["reading_3_sweep"] = sweep(s, h)
        summary["sets"][name] = block
    main = summary["sets"]["mnli_five_annotators"]
    dis = main["reading_2_dissociating"] or {m: {"rho": float("nan"), "above_zero": False} for m in METRICS}
    summary["prediction_held"] = {
        "a_co_occurring_no_metric_excludes_zero": all(not main["reading_2_co_occurring"][m]["excludes_zero"] for m in METRICS),
        "b_dissociating_agreement_and_observed_consistency_above_zero":
            all(dis[m]["above_zero"] for m in ("answer_agreement", "observed_consistency")),
        "c_all_items_closer_to_zero_than_dissociating":
            all(abs(main["reading_1_all"][m]["rho"]) < abs(dis[m]["rho"]) for m in METRICS),
    }
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare", "analyse"))
    p.add_argument("--hans-commit", default=None, help="the tommccoy1/hans commit to download from (default: master's)")
    args = p.parse_args(argv)
    if args.step == "prepare":
        run_prepare(args)
    else:
        run_analyse()


if __name__ == "__main__":
    main()
