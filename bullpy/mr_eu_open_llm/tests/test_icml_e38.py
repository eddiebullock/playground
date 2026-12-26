"""Exploratory E38 (shape and texture in ImageNet classifiers): identifiers, metrics, the rule, the diagnostic, and an
end-to-end analysis on synthetic answers and trials."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e38_shape_texture as e38  # noqa: E402

CATS = sorted(["knife", "keyboard", "elephant", "bicycle", "airplane", "clock", "oven", "chair", "bear", "boat", "cat",
               "bottle", "truck", "car", "bird", "dog"])


def test_keys_pair_model_files_with_human_trials():
    assert e38.image_key("colour", "x/0339_cl_dnn_cr_elephant_40_n02504013_3599.png") == \
        e38.image_key("colour", "0007_cl_s02_cr_elephant_40_n02504013_3599.png") == "colour/cr_elephant_40_n02504013_3599"
    assert e38.image_key("cue-conflict", "cue-conflict/bird/bird3-bird2.png") == \
        e38.image_key("cue-conflict", "0001_s5n_s01_0_bird_00_bird3-bird2.png") == "cue-conflict/bird3-bird2"
    assert e38.image_key("edge", "edge/oven/oven10.png") == e38.image_key("edge", "0001_edg_s01_0_oven_00_oven10.png")
    assert e38.cues_of("cue-conflict/elephant2-truck2") == ("elephant", "truck")
    assert e38.cues_of("colour/bw_knife_40_n03041632_131") == ("knife", "knife")
    assert e38.cues_of("silhouette/boat5") == ("boat", "")


def test_metrics_and_error_consistency():
    human = {"a": ["cat", "cat"], "b": ["dog", "cat"], "c": ["car", "car"], "d": ["oven", "knife"]}
    truth = {"a": "cat", "b": "dog", "c": "car", "d": "knife"}
    model = {"a": "cat", "b": "cat", "c": "car", "d": "oven"}
    t = e38.item_table(model, human, truth, list(human))
    assert np.allclose(t["agree"], [1, 0.5, 1, 0.5]) and np.allclose(t["model_correct"], [1, 0, 1, 0])
    assert np.allclose(t["human_correct"], [1, 0.5, 1, 0.5]) and np.allclose(t["oc"], [1, 0.5, 1, 0.5])
    m = e38.metrics(t)
    pm, ph, oc = 0.5, 0.75, 0.75
    exp = pm * ph + (1 - pm) * (1 - ph)
    assert float(m["error_consistency"]) == pytest.approx((oc - exp) / (1 - exp))
    assert float(m["accuracy_difference"]) == pytest.approx(0.25)
    draws = np.array([[0, 1, 2, 3], [0, 0, 2, 2]])
    md = e38.metrics(t, draws)
    assert md["answer_agreement"].shape == (2,) and md["answer_agreement"][1] == 1.0
    assert e38.closer_to_people("accuracy_difference", np.array(0.1), np.array(0.3)) == pytest.approx(0.2)


def test_ranking_rule_and_shape_bias():
    assert e38.ranking(0.06, [0.01, 0.1], 0.05) == "as_shape_bias"
    assert e38.ranking(-0.2, [-0.3, -0.1], 0.10) == "other_way"
    assert e38.ranking(0.04, [0.01, 0.07], 0.05) == "none"
    got = e38.shape_bias({"cue-conflict/cat1-dog2": ["cat", "dog", "car"], "cue-conflict/car1-car2": ["car"],
                          "cue-conflict/oven1-bird3": ["oven"]})
    assert got["shape_bias"] == pytest.approx(2 / 3) and got["share_shape"] == pytest.approx(2 / 4)


def test_lambda_min():
    natural = [f"colour/cr_{c}_40_n0_1" for c in CATS]
    assert e38.lambda_min(natural, CATS) == 0.0
    conflict = [f"cue-conflict/{a}1-{b}2" for a in CATS for b in CATS if a != b]
    full = e38.lambda_min(conflict, CATS)
    assert 0.9 < full <= 1.0
    mixed = e38.lambda_min(natural * 10 + conflict[:40], CATS)
    assert 0.0 < mixed < full


def test_clean_state_dict():
    got = e38.clean_state_dict({"module.conv1.weight": 1, "features.module.0.weight": 2, "classifier.1.bias": 3})
    assert got == {"conv1.weight": 1, "features.0.weight": 2, "classifier.1.bias": 3}


def test_end_to_end_on_synthetic_answers(tmp_path, monkeypatch):
    """Shape users answer the shape, texture users the texture; people answer the shape (and miss some natural images
    as the texture users do), so on natural images the texture users agree with people more."""
    rng = np.random.default_rng(0)
    work = tmp_path / "work"
    monkeypatch.setattr(e38, "WORK", work)
    monkeypatch.setattr(e38, "DRAWS", 200)
    monkeypatch.setattr(e38, "SWEEP_DRAWS", 50)
    monkeypatch.setattr(e38, "SUBSETS", 5)
    monkeypatch.setattr(e38, "KS", (0, 10, 40, 240))
    monkeypatch.setattr(e38, "INPUTS", tmp_path / "inputs.json")
    monkeypatch.setattr(e38, "CATEGORIES", tmp_path / "categories.json")
    (tmp_path / "inputs.json").write_text("{}")
    (tmp_path / "categories.json").write_text(json.dumps({"indices": {c: [i] for i, c in enumerate(CATS)}}))
    keys = {"colour": [f"cr_{c}_40_n0_{i}" for c in CATS for i in range(20)],
            "cue-conflict": [f"{a}{i}-{b}{i}" for a in CATS for b in CATS for i in (1,)],
            "edge": [f"{c}{i}" for c in CATS for i in range(5)], "silhouette": [f"{c}{i}" for c in CATS for i in range(5)]}
    hard = {k for k in keys["colour"] if rng.random() < 0.3}       # images people and texture users miss
    wrong = {k: CATS[(CATS.index(e38.cues_of('colour/' + k)[0]) + 1) % 16] for k in hard}
    # human trials (two observers per set)
    for s, ks in keys.items():
        d = work / "data/human" / s
        d.mkdir(parents=True)
        for o in (1, 2):
            rows = ["subj,session,trial,rt,object_response,category,condition,imagename"]
            for n, k in enumerate(ks):
                shape, _t = e38.cues_of(f"{s}/{k}")
                resp = wrong[k] if (s == "colour" and k in hard) else shape
                name = (f"{n:04d}_cl_s0{o}_" + k + ".png") if s == "colour" else f"{n:04d}_x_s0{o}_0_{shape}_00_{k}.png"
                rows.append(f"subject-0{o},1,{n},1.0,{resp},{shape},0,{name}")
            (d / f"{s}_subject-0{o}_session_1.csv").write_text("\n".join(rows) + "\n")

    def answers(rule):
        out = {"categories": CATS, "sets": {}}
        for s, ks in keys.items():
            block = {}
            for k in ks:
                shape, texture = e38.cues_of(f"{s}/{k}")
                if rule == "shape":
                    a = shape
                else:
                    a = texture or CATS[(CATS.index(shape) + 3) % 16]
                    if s == "colour" and k in hard:
                        a = wrong[k]
                block[f"{s}/{k}"] = [1.0 if c == a else 0.0 for c in CATS]
            out["sets"][s] = block
        return out

    (work / "answers").mkdir(parents=True)
    for m in e38.MODELS:
        rule = "shape" if m in ("resnet50_SIN", "alexnet_SIN", "vit_b_16") else "texture"
        (work / "answers" / f"{m}.json").write_text(json.dumps(answers(rule)))
    got = e38.run_analyse(output=tmp_path / "summary.json")
    assert got["shape_bias"]["resnet50_SIN"]["shape_bias"] == 1.0 and got["shape_bias"]["resnet50_IN"]["shape_bias"] == 0.0
    r1 = got["reading_1"]["resnet50"]
    assert r1["cue-conflict"]["answer_agreement"]["ranking"] == "as_shape_bias"
    assert r1["edge_silhouette"]["answer_agreement"]["ranking"] == "as_shape_bias"
    assert r1["colour"]["answer_agreement"]["ranking"] == "other_way"
    assert got["prediction_held"]["colour"]["resnet50"] and got["prediction_held"]["cue-conflict"]["alexnet"]
    by_k = got["reading_2"]["by_k"]
    assert by_k["0"]["lambda_min_mean"] == 0.0 and by_k["240"]["lambda_min_mean"] > by_k["10"]["lambda_min_mean"] > 0
    assert by_k["0"]["share"]["resnet50"]["answer_agreement"]["other_way"] == 1.0
    assert got["reading_2"]["smallest_k_half_as_shape_bias"]["resnet50"]["answer_agreement"] == 240
    assert got["reading_3"]["cue-conflict"]["answer_agreement"] > 0.8
