"""Exploratory E39 (model-vs-human's own benchmark aggregate): identifiers, the benchmark's metrics and averaging, its
constants read from source, and an end-to-end analysis on synthetic answers and trials."""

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
import icml_e39_benchmark as e39  # noqa: E402

CATS = sorted(["knife", "keyboard", "elephant", "bicycle", "airplane", "clock", "oven", "chair", "bear", "boat", "cat",
               "bottle", "truck", "car", "bird", "dog"])


def test_keys_pair_model_files_with_human_trials():
    assert e39.image_key("contrast", "contrast/dnn/session-1/0339_cop_dnn_c30_knife_10_n03041632_7380.png") == \
        e39.image_key("contrast", "0001_cop_s01_c30_knife_10_n03041632_7380.png") == "contrast/c30_knife_10_n03041632_7380"
    assert e39.image_key("sketch", "sketch/boat/boat-0068-sketch-23.png") == \
        e39.image_key("sketch", "0001_ske_s01_0_boat_00_boat-0068-sketch-23.png") == "sketch/boat-0068-sketch-23"
    assert e39.image_key("colour", "0007_cl_s02_cr_elephant_40_n02504013_3599.png") == "colour/cr_elephant_40_n02504013_3599"
    assert e39.condition_of("contrast", "c30") == "c30" and e39.condition_of("sketch", "0") is None
    assert not e39.kept("contrast", "c100") and e39.kept("contrast", "c30") and e39.kept("edge", None)
    assert not e39.kept("colour", "cr") and e39.kept("colour", "bw")


def test_cell_metrics_match_the_benchmark():
    m_ok = np.array([1, 1, 0, 0, 1], float)
    h_ok = np.array([1, 0, 0, 1, 1], float)
    agree = np.array([1, 0, 1, 0, 1], float)
    got = e39.cell_metrics(np.ones(5), m_ok, h_ok, agree)
    pm, ph, oc = 0.6, 0.6, 0.6
    exp = pm * ph + (1 - pm) * (1 - ph)
    assert float(got["error_consistency"]) == pytest.approx((oc - exp) / (1 - exp))
    assert float(got["observed_consistency"]) == pytest.approx(0.6) and float(got["answer_agreement"]) == pytest.approx(0.6)
    assert float(got["accuracy_difference"]) == 0.0 and float(got["accuracy_difference_squared"]) == 0.0
    w = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 0, 2]], float)        # draws by trials
    gw = e39.cell_metrics(w, m_ok, h_ok, agree)
    assert gw["observed_consistency"].shape == (2,) and gw["observed_consistency"][1] == 1.0
    assert gw["error_consistency"][1] == 1.0                      # observed 1 gives kappa 1, as the benchmark does


def test_averaging_order_conditions_then_observers_then_datasets():
    def v(x):
        return {k: np.asarray(float(x)) for k in e39.METRICS + e39.DESCRIPTIVE + ("model_accuracy",)}
    cells = {("o1", "a"): v(0.0), ("o1", "b"): v(1.0), ("o1", "c"): v(1.0), ("o2", "a"): v(0.0)}
    got = e39.aggregate_dataset(cells)
    assert float(got["observed_consistency"]) == pytest.approx((2 / 3 + 0.0) / 2)
    group = e39.aggregate_group({"d1": v(0.2), "d2": v(0.6)}, ["d1", "d2"])
    assert float(group["error_consistency"]) == pytest.approx(0.4)


def test_benchmark_constants_are_read_from_source(tmp_path):
    (tmp_path / "modelvshuman/plotting").mkdir(parents=True)
    noise = list(e39.NOISE12)
    (tmp_path / "modelvshuman/constants.py").write_text(
        f"NOISE_GENERALISATION_DATASETS = {noise!r}\n"
        "DEFAULT_DATASETS = ['edge', 'silhouette', 'cue-conflict'] + \\\n    NOISE_GENERALISATION_DATASETS + ['sketch', 'stylized']\n")
    (tmp_path / "modelvshuman/plotting/plot.py").write_text(f"EXCLUDE_CONDITIONS = {e39.EXCLUDE_CONDITIONS!r}\n")
    got = e39.parse_benchmark_constants(tmp_path)
    assert tuple(got["DEFAULT_DATASETS"]) == e39.ALL17 and got["EXCLUDE_CONDITIONS"] == e39.EXCLUDE_CONDITIONS


def test_end_to_end_on_synthetic_answers(tmp_path, monkeypatch):
    """Shape users answer the shape, texture users the texture (or a fixed wrong category without one); people answer
    the shape. On distortion sets everybody misses the same hard images, so they cannot rank the pairs; the five
    texture-changing sets rank them as shape bias does."""
    rng = np.random.default_rng(1)
    work = tmp_path / "work"
    for mod in (e38, e39):
        monkeypatch.setattr(mod, "WORK", work)
    monkeypatch.setattr(e39, "DRAWS", 100)
    monkeypatch.setattr(e39, "INPUTS", tmp_path / "e39_inputs.json")
    monkeypatch.setattr(e38, "CATEGORIES", tmp_path / "categories.json")
    monkeypatch.setattr(e38, "SUMMARY", tmp_path / "e38_summary.json")
    (tmp_path / "e39_inputs.json").write_text("{}")
    (tmp_path / "categories.json").write_text(json.dumps({"indices": {c: [i] for i, c in enumerate(CATS)}}))
    shape_users = ("resnet50_SIN", "alexnet_SIN", "vit_b_16")
    (tmp_path / "e38_summary.json").write_text(json.dumps({"shape_bias": {
        m: {"shape_bias": 0.8 if m in shape_users else 0.2} for m in e38.MODELS}}))

    def cues(s, k):
        if s == "cue-conflict":
            return e38.cues_of(f"{s}/{k}")
        if s in ("edge", "silhouette", "sketch", "stylized"):
            return e38.strip_digits(k.split("-")[0]), ""
        cat = k.split("_")[1]
        return cat, cat

    keys = {}
    for s in e39.ALL17:
        if s == "cue-conflict":
            keys[s] = [f"{a}1-{b}1" for a in CATS for b in CATS if a != b][:120]
        elif s in ("edge", "silhouette", "sketch", "stylized"):
            keys[s] = [f"{c}{i}-x" if s in ("sketch", "stylized") else f"{c}{i}" for c in CATS for i in range(4)]
        else:
            conds = ["cr", "bw"] if s == "colour" else ["c1", "c2"]
            keys[s] = [f"{cd}_{c}_40_n0_{i}" for cd in conds for c in CATS for i in range(4)]
    hard = {(s, k) for s in e39.NOISE12 for k in keys[s] if rng.random() < 0.3}

    def wrong(c):
        return CATS[(CATS.index(c) + 1) % 16]

    for s, ks in keys.items():
        d = work / "data/human" / s
        d.mkdir(parents=True)
        for o in (1, 2):
            rows = ["subj,session,trial,rt,object_response,category,condition,imagename"]
            for n, k in enumerate(ks):
                shape, _t = cues(s, k)
                resp = wrong(shape) if (s, k) in hard else shape
                if s in e39.NOISE12:
                    name, cond = f"{n:04d}_xx_s0{o}_" + k + ".png", k.split("_")[0]
                else:
                    name, cond = f"{n:04d}_xx_s0{o}_0_{shape}_00_{k}.png", "0"
                rows.append(f"subject-0{o},1,{n},1.0,{resp},{shape},{cond},{name}")
            (d / f"{s}_subject-0{o}_session_1.csv").write_text("\n".join(rows) + "\n")

    def answers(rule, sets):
        out = {"categories": CATS, "sets": {}}
        for s in sets:
            block = {}
            for k in keys[s]:
                shape, texture = cues(s, k)
                if (s, k) in hard:
                    a = wrong(shape)
                elif rule == "shape" or s in e39.NOISE12:
                    a = shape
                else:
                    a = texture or CATS[(CATS.index(shape) + 3) % 16]
                block[f"{s}/{k}"] = [1.0 if c == a else 0.0 for c in CATS]
            out["sets"][s] = block
        return out

    (work / "answers").mkdir(parents=True)
    for m in e38.MODELS:
        rule = "shape" if m in shape_users else "texture"
        (work / "answers" / f"{m}.json").write_text(json.dumps(answers(rule, e38.SETS)))
        (work / "answers" / f"{m}_e39.json").write_text(json.dumps(answers(rule, e39.NEW_SETS)))
    got = e39.run_analyse(output=tmp_path / "summary.json")
    assert got["n_trials_scored"]["colour"] == 2 * 64                      # the "cr" condition is excluded
    g = got["reading_1_and_2_groups"]
    assert g["texture_5"]["resnet50"]["answer_agreement"]["ranking"] == "as_shape_bias"
    assert g["distortion_12"]["resnet50"]["answer_agreement"]["delta"] == pytest.approx(0.0)
    assert g["distortion_12"]["alexnet"]["error_consistency"]["ranking"] == "none"
    assert g["all_17"]["resnet50"]["answer_agreement"]["delta"] == pytest.approx(
        5 / 17 * g["texture_5"]["resnet50"]["answer_agreement"]["delta"])
    assert got["prediction_held"]["texture_5_answer_agreement_and_observed_consistency_as_shape_bias"]["alexnet"]
    assert got["reading_3"]["texture_5"]["answer_agreement"] > 0.8
    assert set(got["reading_2_per_dataset"]) == set(e39.ALL17)
    assert got["prediction_c_row_149"]["n_cells"] == 24
    assert "c_distortion_12_answer_agreement_ranks_as_accuracy" in got["prediction_held"]


def test_accuracy_channel_prediction_c():
    def vals(aa, acc):
        return {"answer_agreement": aa, "model_accuracy": acc}
    point = {m: {s: vals(0.5, 0.5) for s in e39.NOISE12} for m in e38.MODELS}
    groups = {m: {"distortion_12": vals(0.5, 0.5)} for m in e38.MODELS}
    for s in e39.NOISE12:
        point["resnet50_SIN"][s] = vals(0.6, 0.7)                 # agreement and accuracy both higher: same sign
    groups["resnet50_SIN"]["distortion_12"] = vals(0.6, 0.7)
    got = e39.accuracy_channel(point, groups)
    assert got["n_same_sign"] == 24 and got["held"]
    for s in e39.NOISE12[:5]:
        point["alexnet_SIN"][s] = vals(0.6, 0.4)                  # opposite signs in five alexnet cells
    got = e39.accuracy_channel(point, groups)
    assert got["n_same_sign"] == 19 and not got["held"]
