"""Exploratory E40 (100 BERT seeds, the lexical-overlap heuristic, people's NLI labels): the cue, the metrics, the
correlation with resampling, and an end-to-end run on synthetic files laid out as prepare writes them."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e40_nli_seeds as e40  # noqa: E402


def test_overlap_and_lambda_min():
    assert e40.overlap("The doctor saw the lawyer .", "The lawyer saw the doctor .") == 1.0
    assert e40.overlap("The doctor saw the lawyer.", "A cat slept") == 0.0
    assert e40.overlap("I don't know", "I don't care") == pytest.approx(2 / 3)
    assert e40.lambda_min(np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0])) == 0.0
    assert 0 < e40.lambda_min(np.array([1, 1, 0, 0, 1]), np.array([1, 1, 0, 0, 0])) < 1


def test_item_arrays_and_metrics():
    preds = np.array([[0, 1], [2, 2], [0, 0]])                # items by runs
    shares = np.array([[0.8, 0.2, 0.0], [0.0, 0.4, 0.6], [0.2, 0.0, 0.8]])
    gold = np.array([0, 2, 2])
    arr = e40.item_arrays(preds, shares, gold)
    assert np.allclose(arr["agree"], [[0.8, 0.2], [0.6, 0.6], [0.2, 0.2]])
    assert np.allclose(arr["oc"], [[0.8, 0.2], [0.6, 0.6], [0.2, 0.2]])
    m = e40.run_metrics(arr)
    assert m["answer_agreement"].shape == (2,) and m["answer_agreement"][0] == pytest.approx(1.6 / 3)
    pm, ph, oc = 2 / 3, (0.8 + 0.6 + 0.8) / 3, (0.8 + 0.6 + 0.2) / 3
    exp = pm * ph + (1 - pm) * (1 - ph)
    assert m["error_consistency"][0] == pytest.approx((oc - exp) / (1 - exp))
    w = np.array([[1, 1, 1], [2, 1, 0]], float)
    mw = e40.run_metrics(arr, w)
    assert mw["answer_agreement"].shape == (2, 2) and mw["answer_agreement"][1, 0] == pytest.approx((1.6 + 0.6) / 3)
    assert e40.spearman_rows(np.array([[1, 2, 3]]), np.array([[3, 2, 1]]))[0] == pytest.approx(-1.0)


def write_synthetic(work: Path, rng: np.random.Generator):
    """1,000 natural items, 60 dissociating (full overlap, gold not entailment). Run r relies on overlap with
    probability 1 - h_r: on dissociating items it then answers entailment; elsewhere runs differ only by noise."""
    data = work / "data"
    (data / "hans").mkdir(parents=True)
    n_runs, items = 100, []
    h = np.linspace(0.05, 0.9, n_runs)
    rng.shuffle(h)
    words = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]
    for i in range(1000):
        if i < 60:
            prem = " ".join(rng.choice(words, 6)) + f" w{i}"
            hyp = " ".join(prem.split()[:4])
            gold = ["neutral", "contradiction"][i % 2]
        else:
            prem = " ".join(rng.choice(words, 6)) + f" w{i}"
            hyp = f"q{i} " + " ".join(rng.choice(words, 3))
            gold = ["entailment", "neutral", "contradiction"][i % 3]
        ann = [gold] * 4 + [["entailment", "neutral", "contradiction"][(i + 1) % 3]]
        items.append({"pairID": f"{i}n", "sentence1": prem, "sentence2": hyp, "gold_label": gold, "annotator_labels": ann})
    items.append({"pairID": "x", "sentence1": "a", "sentence2": "b", "gold_label": "-", "annotator_labels": ["neutral"] * 5})
    with zipfile.ZipFile(data / "multinli_1.0.zip", "w") as z:
        z.writestr(e40.MULTINLI_DEV, "\n".join(json.dumps(d) for d in items) + "\n")
    kept = items[:-1]
    lines = ["index\tpremise\thypothesis\tgold_label\tnumber"]
    lines += [f"{i}\t{d['sentence1']}\t{d['sentence2']}\t{d['gold_label']}\t100" for i, d in enumerate(kept)]
    (data / "hans/mnli_development_set_number_of_correct_responses.txt").write_text("\n".join(lines) + "\n")
    pred_lines = []
    for i, d in enumerate(kept):
        row = []
        for r in range(n_runs):
            if i < 60 and rng.random() > h[r]:
                row.append("entailment")
            elif rng.random() < 0.15:
                row.append(["entailment", "neutral", "contradiction"][(i + r) % 3])
            else:
                row.append(d["gold_label"])
        pred_lines.append(",".join(row))
    (data / "hans/all_mnli_development_set_predictions.txt").write_text("\n".join(pred_lines) + "\n")
    hans_head = "gold_label\tsentence1\tsentence2\tpairID\theuristic\tsubcase"
    hans_rows, hans_preds = [hans_head], []
    heur = ["lexical_overlap", "subsequence", "constituent"]
    for j in range(600):
        g = "non-entailment" if j % 2 else "entailment"
        hans_rows.append(f"{g}\ta\tb\tex{j}\t{heur[j % 3]}\tx")
        hans_preds.append(",".join("entailment" if (g == "entailment" or (j // 2) % 100 >= round(h[r] * 100)) else "non-entailment"
                                   for r in range(n_runs)))
    (data / "hans/heuristics_evaluation_set.txt").write_text("\n".join(hans_rows) + "\n")
    (data / "hans/all_hans_predictions.txt").write_text("\n".join(hans_preds) + "\n")
    hp = np.array([[p == "entailment" for p in row.split(",")] for row in hans_preds])
    gold = np.array([r.split("\t")[0] for r in hans_rows[1:]])
    hh = np.array([r.split("\t")[4] for r in hans_rows[1:]])
    non = gold == "non-entailment"
    csv = ["Run,MNLI dev acc.,Lexical (nonent),Subseq (nonent),Constituent (nonent)"]
    for r in range(n_runs):
        acc = [(~hp[non & (hh == k), r]).mean() for k in heur]
        csv.append(f"Run {r},0.84,{acc[0]},{acc[1]},{acc[2]}")
    (data / "hans/berts_of_a_feather_accuracies_by_run.csv").write_text("\n".join(csv) + "\n")
    chaos = [{"uid": d["pairID"], "majority_label": d["gold_label"][0], "label_dist": [0.5, 0.3, 0.2],
              "old_labels": d["annotator_labels"]} for d in kept[:200]]
    (data / "chaosNLI_mnli_m.jsonl").write_text("\n".join(json.dumps(c) for c in chaos) + "\n")


def test_end_to_end_on_synthetic_files(tmp_path, monkeypatch):
    work = tmp_path / "work"
    write_synthetic(work, np.random.default_rng(3))
    monkeypatch.setattr(e40, "WORK", work)
    monkeypatch.setattr(e40, "INPUTS", tmp_path / "inputs.json")
    monkeypatch.setattr(e40, "DRAWS", 300)
    monkeypatch.setattr(e40, "SWEEP_DRAWS", 100)
    monkeypatch.setattr(e40, "SUBSETS", 4)
    monkeypatch.setattr(e40, "KS", (0, 10, None))
    (tmp_path / "inputs.json").write_text("{}")
    checks = e40.check_inputs()
    assert checks["items"] == 1000 and checks["chaos_usable"]
    got = e40.run_analyse(output=tmp_path / "summary.json")
    main = got["sets"]["mnli_five_annotators"]
    assert main["n_dissociating"] == 60 and main["lambda_min"]["all"] > 0
    assert main["reading_2_dissociating"]["answer_agreement"]["above_zero"]
    assert not main["reading_2_co_occurring"]["answer_agreement"]["excludes_zero"]
    assert got["prediction_held"]["b_dissociating_agreement_and_observed_consistency_above_zero"]
    sw = main["reading_3_sweep"]
    assert sw["0"]["share_above_zero"]["answer_agreement"] <= sw["all"]["share_above_zero"]["answer_agreement"]
    assert "chaosnli_100_annotators" in got["sets"]
