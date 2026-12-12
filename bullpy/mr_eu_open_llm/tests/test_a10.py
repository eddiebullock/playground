"""Amendment A10: design block, refusals before the freeze, cells, wording, prototypes, rules.

Nothing here loads model weights or reads a stimulus. Tests that need files kept off git (the
locked A3 cells, the A4 manifest) skip when those are absent.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    sys.path.insert(0, str(p))

from scripts import a10_analyse as aa  # noqa: E402
from scripts import a10_design as a10  # noqa: E402
from scripts import a10_run as ar  # noqa: E402

A3_QWEN = ROOT / "results/face_input_validity/cells_qwen3vl.jsonl"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"


# ---------------------------------------------------------------- the design block


def test_block_hash_is_pinned_and_stated():
    assert a10.block_hash() == a10.DESIGN_SHA256 == a10.stated_hash()


def test_every_reused_file_matches_its_pin():
    a10.check_pins()


def test_the_block_pins_every_frozen_module_the_runners_import():
    pinned = {name for group in a10.DESIGN["pins"].values() for name in group}
    for name in ("scripts/face_input_validity.py", "scripts/a4_run.py", "scripts/a4_design.py", "scripts/a4_analyse.py",
                 "scripts/a9_run.py", "scripts/a9_design.py", "scripts/a9_analyse.py", "scripts/prompts.py",
                 "scripts/run_stimulus_interventions.py", "scripts/vision_gates.py", "scripts/stimulus_interventions.py",
                 "cuealign/hf_runner.py", "cuealign/cea.py", "research/scripts/analyse_rotation.py",
                 "research/scripts/render_au_faces.py", "research/scripts/a4_stimuli.py",
                 "research/scripts/extract_au_measures.py", "research/scripts/icml_exploratory.py",
                 "research/scripts/icml_exploratory_e8_e11.py", "src/paper_v2/option_score.py"):
        assert name in pinned, name


def test_a10_constants_agree_with_the_frozen_code():
    from scripts import a4_design as d
    from scripts import face_input_validity as fiv

    assert tuple(a10.STAGE_A["rotations"]) == fiv.ROTATIONS
    assert tuple(a10.STAGE_A["conditions"]) == fiv.CONDITIONS
    assert a10.STAGE_A["mismatch_seed"] == fiv.MISMATCH_SEED
    assert a10.STAGE_A["input_route"] == fiv.INPUT_ROUTE
    assert a10.STAGE_A["geometry_sha256"] == fiv.GEOMETRY_SHA256
    assert a10.STAGE_A["max_lost_share"] == fiv.MAX_LOST_SHARE
    assert a10.DESIGN["local_pins"]["results/a4/manifest.csv"] == d.MANIFEST_SHA256
    assert a10.EQUIVALENCE["tolerance_nats"] == 0.25
    from scripts.run_stimulus_interventions import CACHE_TOLERANCE

    assert a10.EQUIVALENCE["tolerance_nats"] == CACHE_TOLERANCE


def test_the_a9_manifest_pin_is_a9s_own():
    from scripts import a9_design

    assert a10.DESIGN["local_pins"]["results/a9/manifest.csv"] == a9_design.MANIFEST_SHA256


def test_open_fields_are_the_cluster_records_only():
    missing = a10.open_fields()
    assert "classifier.weights_sha256" in missing and "equivalence.record_sha256" in missing
    assert all(m.startswith(("panel.", "classifier.", "equivalence.")) for m in missing)
    filled = json.loads(json.dumps(a10.DESIGN))
    for entry in filled["panel"].values():
        entry.update(weights_sha256="x", transformers="x", torch="x", environment="x", v2_input="grey")
    filled["classifier"]["weights_sha256"] = "x"
    filled["equivalence"]["record_sha256"] = "x"
    assert a10.open_fields(filled) == []
    filled["panel"]["qwen3vl_2b"]["v2_input"] = "black"
    assert a10.open_fields(filled)


def test_nothing_scores_before_the_freeze():
    with pytest.raises(SystemExit, match="not frozen"):
        a10.check_frozen(False)
    with pytest.raises(SystemExit, match="open fields"):
        a10.check_frozen(True)
    for argv in (["stage_a", "--model", "qwen3vl_2b"], ["stage_b", "--model", "qwen3vl_2b", "--amendment", "a4"],
                 ["wording", "--model", "gemma4", "--wording", "W1"], ["prototypes", "--model", "gemma4"],
                 ["classifier", "--weights", "x"]):
        with pytest.raises(SystemExit, match="not frozen"):
            ar.main(argv)
        with pytest.raises(SystemExit, match="open fields"):
            ar.main([*argv, "--a10_frozen"])


def test_the_code_pins_are_empty_before_the_freeze():
    assert a10.code_pins() == {}
    with pytest.raises(SystemExit, match="pins no A10 code"):
        a10.check_code_pins(require=True)


# ---------------------------------------------------------------- A10.5 wording


def test_a_wording_changes_the_instruction_lines_and_nothing_else():
    from scripts.prompts import build_4afc_prompt

    options = ["Afraid", "Happy", "Sad", "Angry", "Surprised", "None of the above"]
    frozen = build_4afc_prompt(options, condition="video_only")
    for wording in ("W1", "W2"):
        new = a10.worded(frozen, len(options), wording)
        assert new.startswith(a10.WORDINGS[wording] + "\n")
        assert new.split("\n", 1)[1] == frozen.split("\n", 2)[2]
        assert "OPTIONS:\n1) Afraid" in new and new.endswith(frozen[frozen.index("\nOPTIONS:"):])
    with pytest.raises(ValueError):
        a10.worded("Something else", 6, "W1")
    with pytest.raises(ValueError):
        a10.worded(frozen, 6, "W3")


def test_the_wording_block_reaches_a3s_frozen_score_cell_and_is_undone(monkeypatch):
    from scripts import face_input_validity as fiv
    from scripts import prompts
    from scripts import run_stimulus_interventions as run

    seen = []
    monkeypatch.setattr(run, "encode_media", lambda handle, media, prompt: seen.append(prompt) or {})
    monkeypatch.setattr(run, "score_sequences", lambda handle, inputs, prefill, ids: [0.0, -1.0, -2.0, -3.0, -4.0, -5.0])
    handle = SimpleNamespace(forwards=0, mcq_prefill=[1], tokenizer=lambda text, add_special_tokens=False: SimpleNamespace(input_ids=[2]))
    media = SimpleNamespace(sent_indices=[0])
    options = ["Afraid", "Happy", "Sad", "Angry", "Surprised", "None of the above"]
    cell = {"options": options, "label": "Afraid", "face_item": "x"}
    original = prompts.build_4afc_prompt
    with ar.wording_prompt("W2"):
        fiv.score_cell(handle, dict(cell), lambda _: media)
    fiv.score_cell(handle, dict(cell), lambda _: media)
    assert prompts.build_4afc_prompt is original
    assert seen[0] == a10.worded(original(options, condition="video_only"), 6, "W2")
    assert seen[1] == original(options, condition="video_only")


# ---------------------------------------------------------------- A10.6 prototypes


def test_prototype_manifest_is_six_prototypes_and_neutral_on_eight_identities():
    import a4_stimuli
    import human_au_effects as hae
    import render_au_faces as raf

    assert {k: list(v) for k, v in hae.CLASSIC.items()} == a10.PROTOTYPES["aus"]
    assert raf.AU_COLS == hae.AU_COLS
    rows = a10.prototype_rows(raf.AU_COLS, a4_stimuli.stim_id)
    assert len(rows) == 56 and len({r["stim_id"] for r in rows}) == 56
    assert sum(r["set"] == "prototype" for r in rows) == 48
    happy = json.loads(next(r for r in rows if r["prototype"] == "happy")["au_json"])
    assert happy == {"AU06L": 1.0, "AU06R": 1.0, "AU12L": 1.0, "AU12R": 1.0}
    fear = json.loads(next(r for r in rows if r["prototype"] == "fear")["au_json"])
    assert set(fear) == {"AU01", "AU02L", "AU02R", "AU04", "AU05", "AU20L", "AU20R", "AU26"}
    assert all(r["target"] == "None of the above" for r in rows if r["set"] == "neutral")
    # A4's neutral renders on the same face share their id, so the same pixels have one name.
    a4_neutral = a4_stimuli.stim_id("female_a", 0, {})
    assert a4_neutral in {r["stim_id"] for r in rows}


def test_no_prototype_au_is_dropped_because_the_renderer_has_them_all():
    import render_au_faces as raf

    families = {c[:4] for c in raf.AU_COLS}
    assert a10.PROTOTYPES["dropped_aus"] == []
    for aus in a10.PROTOTYPES["aus"].values():
        assert set(aus) <= families
        for au in aus:
            assert au in raf.SINGLE_TARGETS or au in raf.LATERAL_TARGETS


def test_prototype_reading_rule():
    from scripts import a4_design as d

    import a4_stimuli
    import render_au_faces as raf

    manifest = a10.prototype_rows(raf.AU_COLS, a4_stimuli.stim_id)
    options = list(d.OPTIONS["basic"])

    def onehot(label):
        p = np.full(len(options), 0.01)
        p[options.index(label)] = 1.0
        return p / p.sum()

    perfect = {r["stim_id"]: onehot(r["target"]) for r in manifest}
    good = aa.prototype_reading(perfect, manifest)
    assert good["accuracy"] == 1.0 and good["emotions_read"] == 6 and good["neutral_abstain_share"] == 1.0
    assert good["p_binomial"] < 1e-30
    flat = {r["stim_id"]: np.full(len(options), 1 / len(options)) for r in manifest}
    bad = aa.prototype_reading(flat, manifest)
    assert bad["accuracy"] == 0.0 and bad["p_binomial"] == 1.0  # ties count as wrong
    with pytest.raises(SystemExit):
        aa.prototype_reading({}, manifest)


# ---------------------------------------------------------------- A10.7 classifier


def test_classifier_classes_map_onto_the_basic_options():
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    p = [0.05, 0.40, 0.05, 0.10, 0.05, 0.05, 0.20, 0.10]  # Neutral, Happiness, ..., Anger, Contempt
    mapped = a10.classifier_options(p, options)
    assert mapped == pytest.approx([0.20, 0.05, 0.05, 0.40, 0.05, 0.10, 0.15])
    assert sum(mapped) == pytest.approx(1.0)
    assert a10.hard_choice(p, options) == [0, 0, 0, 1, 0, 0, 0]
    assert a10.hard_choice([0.5, 0, 0, 0, 0, 0, 0, 0.1], options)[-1] == 1  # neutral goes to "other"
    assert set(a10.CLASSIFIER["to_option"].values()) == set(options)
    with pytest.raises(ValueError):
        a10.classifier_options([1.0], options)


# ---------------------------------------------------------------- cells


def fake_items(n=20):
    return [{"trial_id": f"t{i:03d}", "actor": f"a{i % 4}", "label": ["Happy", "Sad"][i % 2],
             "options": ["Happy", "Sad", "Afraid", "Angry", "Surprised", "None of the above"]} for i in range(n)]


def test_stage_a_cells_are_a3s_and_shards_partition_them():
    from scripts import face_input_validity as fiv

    items = fake_items()
    by_id = {i["trial_id"]: i for i in items}
    partners = {i["trial_id"]: items[(k + 1) % len(items)]["trial_id"] for k, i in enumerate(items)}
    every = list(ar.stage_a_cells(items, by_id, partners))
    want = [c for i in items for c in fiv.trial_cells(i, by_id[partners[i["trial_id"]]])]
    assert every == want and len(every) == 10 * len(items)
    shards = [list(ar.stage_a_cells(items, by_id, partners, s, 4)) for s in range(4)]
    keys = [ar.a3_cell_key(c) for part in shards for c in part]
    assert sorted(keys) == sorted(ar.a3_cell_key(c) for c in every) and len(keys) == len(set(keys))


def test_a10_stage_a_cells_have_a3s_fields_and_values(monkeypatch):
    """The generic route and A3's frozen score_cell give the same cell from the same scores."""
    from scripts import face_input_validity as fiv
    from scripts import run_stimulus_interventions as run

    scores = [-0.5, -1.5, -0.2, -3.0, -2.0, -4.0]
    monkeypatch.setattr(run, "encode_media", lambda handle, media, prompt: {})
    monkeypatch.setattr(run, "score_sequences", lambda handle, inputs, prefill, ids: list(scores))
    monkeypatch.setattr(ar, "generic_score", lambda handle, image, options, **kw: list(scores))
    handle = SimpleNamespace(forwards=0, mcq_prefill=[1], tokenizer=lambda text, add_special_tokens=False: SimpleNamespace(input_ids=[2]))
    media = SimpleNamespace(sent_indices=[7], images=[np.zeros((4, 4, 3), np.uint8)])
    item = fake_items(2)[0]
    cell = fiv.trial_cells(item, fake_items(2)[1])[0]
    frozen = fiv.score_cell(handle, dict(cell), lambda _: media)
    mine = ar.score_a3_cell(handle, dict(cell), lambda _: media)
    for row in (frozen, mine):
        row.pop("seconds")
    assert mine == frozen


def test_generic_score_routes_for_the_image_free_input(monkeypatch):
    from cuealign import hf_runner

    got = {}

    def encode(handle, image, prompt):
        got["image"] = np.asarray(image)
        return {"input_ids": 1, "pixel_values": 2, "image_grids": 3, "attention_mask": 4}

    def score(handle, inputs, options):
        got["keys"] = sorted(inputs)
        return [0.0] * len(options)

    monkeypatch.setattr(hf_runner, "encode", encode)
    monkeypatch.setattr(hf_runner, "score_options", score)
    image = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    ar.generic_score(None, image, ["A", "B"])
    assert np.array_equal(got["image"], image) and "pixel_values" in got["keys"]
    ar.generic_score(None, image, ["A", "B"], image_free="strip_pixels")
    assert got["keys"] == ["attention_mask", "input_ids"]
    ar.generic_score(None, image, ["A", "B"], image_free="grey")
    assert got["image"].shape == image.shape and (got["image"] == 128).all()
    with pytest.raises(ValueError):
        ar.generic_score(None, image, ["A"], image_free="black")


def test_render_cells_use_a4s_options_and_the_models_v2_input(monkeypatch):
    from scripts import a4_design as d

    calls = []
    monkeypatch.setattr(ar, "generic_score", lambda handle, image, options, image_free=None: calls.append(
        (list(options), image_free)) or [0.0] * len(options))
    handle = SimpleNamespace(forwards=0)
    image = np.zeros((4, 4, 3), np.uint8)
    cell = ar.score_render_cell(handle, {"stim_id": "s", "task": "basic", "rotation": 2, "readout": "mcq"}, image, "grey")
    assert cell["options"] == d.rotated_options("basic", 2) and calls[-1][1] is None
    ar.score_render_cell(handle, {"stim_id": "s", "task": "conversational", "rotation": 0, "readout": "image_free"},
                         image, "strip_pixels")
    assert calls[-1] == (d.rotated_options("conversational", 0), "strip_pixels")
    with pytest.raises(ValueError):
        ar.score_render_cell(handle, {"stim_id": "s", "task": "basic", "rotation": 0, "readout": "blind"}, image, "grey")


@pytest.mark.skipif(not A4_MANIFEST.exists(), reason="the A4 manifest is kept off git")
def test_stage_b_cells_are_a4s_less_the_blind_readouts():
    import pandas as pd

    from scripts import a4_run

    manifest = pd.read_csv(A4_MANIFEST).to_dict("records")
    frozen = [c for c in a4_run.planned_cells(manifest, 3, 12)]
    mine = list(ar.stage_b_cells("a4", manifest, 3, 12))
    assert mine == [c for c in frozen if c["readout"] in ("mcq", "image_free")]
    assert {c["readout"] for c in frozen} - {c["readout"] for c in mine} == {"blind", "blind_image_free"}


# ---------------------------------------------------------------- the equivalence rule


def locked_like(n=3):
    rows = []
    for i in range(n):
        for r in range(5):
            for c in ("real", "mismatch"):
                rows.append({"trial_id": f"t{i}", "rotation": r, "condition": c, "status": "ok", "correct": (i + r) % 2 == 0,
                             "options": ["A", "B"], "joint_logprob": [-1.0 - r, -2.0]})
    return rows


def test_equivalence_rule():
    locked = {ar.a3_cell_key(r): r for r in locked_like()}
    same = [dict(r) for r in locked_like()]
    assert ar.compare_to_locked(same, locked)["pass"]
    near = [dict(r, joint_logprob=[v + 0.2 for v in r["joint_logprob"]]) for r in locked_like()]
    assert ar.compare_to_locked(near, locked)["pass"]
    far = [dict(r) for r in locked_like()]
    far[4] = dict(far[4], joint_logprob=[-0.5, -2.0])
    out = ar.compare_to_locked(far, locked)
    assert not out["pass"] and out["max_gap_nats"] > 0.25
    flipped = [dict(r) for r in locked_like()]
    flipped[0] = dict(flipped[0], correct=not flipped[0]["correct"])
    assert not ar.compare_to_locked(flipped, locked)["pass"]
    assert not ar.compare_to_locked(same[:-1] + [dict(same[-1], trial_id="other")], locked)["pass"]
    assert not ar.compare_to_locked([], locked)["pass"]


@pytest.mark.skipif(not A3_QWEN.exists(), reason="the locked A3 cells are kept off git")
def test_the_locked_cells_pass_against_themselves():
    rows = ar.read_cells(A3_QWEN)["rows"]
    first = sorted({r["trial_id"] for r in rows})[: a10.EQUIVALENCE["n_items"]]
    chosen = [r for r in rows if r["trial_id"] in first]
    out = ar.compare_to_locked(chosen, {ar.a3_cell_key(r): r for r in rows})
    assert out["pass"] and out["n_cells"] == 120 and out["max_gap_nats"] == 0.0


# ---------------------------------------------------------------- analyses


@pytest.mark.skipif(not A3_QWEN.exists(), reason="the locked A3 cells are kept off git")
def test_stage_a_analysis_is_a3s_and_reproduces_the_locked_a3_summary():
    human = json.loads((ROOT / "data/eu_emotions_human_entropy.json").read_text(encoding="utf-8"))["trials"]
    locked = json.loads((ROOT / "research/reproduction/face_input_validity_summary.json").read_text(encoding="utf-8"))
    cells = {m: ar.read_cells(ROOT / f"results/face_input_validity/cells_{m}.jsonl")["rows"]
             for m in ("qwen3vl", "gemma4", "molmo2")}
    got = aa.a3_family(cells, human)
    for model, entry in got.items():
        for key in ("delta_real_minus_mismatch", "delta_ci_actor_bootstrap", "p_delta_actor_sign_flip", "p_delta_holm",
                    "vision_dependent", "accuracy_real"):
            assert entry[key] == locked[model][key], (model, key)
        # The pooled binomial p (about 6e-24) differs in the 14th digit between scipy builds; all else is exact.
        assert close(entry["secondary"], locked[model]["secondary"]), model


def close(a, b, rel=1e-9):
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(close(a[k], b[k], rel) for k in b)
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(b, float):
        return a == b or abs(a - b) <= rel * max(abs(a), abs(b))
    return a == b


def entry(p_cue, cfa, ci, r_s=0.9, p_signal=0.001, lost_ok=True):
    return {"p_signal": p_signal, "lost_ok": lost_ok, "residual": {"p_cue": p_cue, "cfa": cfa, "ci": ci, "r_s": r_s}}


def test_a10_rule_holm_across_the_panel_and_its_own_labels():
    ok = {"stage_a": True, "v1_detector": True, "v2_image_dependence": True, "v3_config_carries": True, "v4_domain": True}
    results = {"a": entry(0.001, 0.5, (0.3, 0.6)), "b": entry(0.04, 0.4, (0.1, 0.5)),
               "c": entry(0.5, 0.05, (-0.1, 0.2)), "d": entry(0.001, 0.6, (0.4, 0.7))}
    gates = {m: dict(ok) for m in results}
    gates["d"]["stage_a"] = False
    aa.apply_a10_rule(results, gates, "residual")
    assert results["a"]["decision"] == "Aligned (A10)"
    assert results["b"]["p_holm"] == pytest.approx(0.08) and results["b"]["decision"] == "Inconclusive (A10)"
    assert results["c"]["decision"] == "Not aligned on these renders (A10)"
    assert results["d"]["decision"] == "Inconclusive (A10)"
    assert results["a"]["gates"]["clips_kept"] is True


def test_consistency_finds_every_difference():
    old = {"a": 1.0, "b": [1, 2, {"c": float("nan")}], "d": {"e": "x"}}
    assert aa.differences(json.loads(json.dumps(old)), old) == [] or aa.differences(dict(old), old) == []
    assert aa.differences({"a": 1.0, "b": [1, 2, {"c": float("nan")}], "d": {"e": "x"}}, old) == []
    assert aa.differences({"a": 1.0000001, "b": [1, 2, {"c": float("nan")}], "d": {"e": "x"}}, old) == ["/a"]
    assert aa.differences({"a": 1.0, "b": [1, 2], "d": {}}, old) == ["/b", "/d/e"]


def test_consistency_of_a4_summaries_ignores_only_the_new_model():
    locked = json.loads((ROOT / "results/a4/summary.json").read_text(encoding="utf-8"))
    new = json.loads(json.dumps(locked))
    for by_model in new["datasets"].values():
        by_model["molmo2"] = {"decision": "Descriptive"}
    new["models"]["molmo2"] = {"headline": {}}
    assert aa.consistency(new, json.loads(json.dumps(locked)), "a4") == []
    new["datasets"]["basic_WC"]["gemma4"]["residual"]["cfa"] += 1e-12
    assert aa.consistency(new, locked, "a4") == ["/datasets/basic_WC/gemma4/residual/cfa"]


def test_cross_model_correlation_needs_six_models():
    table = {f"m{i}": {"x": float(i), "cea": float(i) ** 2} for i in range(5)}
    assert aa.across_models(table, "x", "cea", 200, 1)["rho"] is None
    table.update({f"m{i}": {"x": float(i), "cea": float(i) ** 2} for i in range(5, 8)})
    out = aa.across_models(table, "x", "cea", 500, 1)
    assert out["n"] == 8 and out["rho"] == pytest.approx(1.0) and out["ci"][1] == pytest.approx(1.0)
    table["m9"] = {"x": None, "cea": 1.0}
    assert aa.across_models(table, "x", "cea", 50, 1)["n"] == 8


def test_shard_paths_skip_smoke_and_other_models(tmp_path):
    for name in ("cells_qwen3vl_2b_0.jsonl", "cells_qwen3vl_2b_11.jsonl", "cells_qwen3vl_2b_smoke_0.jsonl",
                 "cells_qwen3vl_4b_0.jsonl"):
        (tmp_path / name).write_text("")
    assert [p.name for p in aa.shard_paths(tmp_path, "qwen3vl_2b")] == ["cells_qwen3vl_2b_0.jsonl", "cells_qwen3vl_2b_11.jsonl"]


def test_read_rows_refuses_duplicates_partial_lines_and_other_designs(tmp_path):
    row = {"trial_id": "t", "rotation": 0, "condition": "real", "design_sha256": a10.design_hash()}
    good = tmp_path / "cells_m_0.jsonl"
    good.write_text(json.dumps(row) + "\n")
    assert len(aa.read_rows([good], aa.a3_key, a10.design_hash())) == 1
    dup = tmp_path / "cells_m_1.jsonl"
    dup.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match="twice"):
        aa.read_rows([good, dup], aa.a3_key, a10.design_hash())
    partial = tmp_path / "cells_m_2.jsonl"
    partial.write_text(json.dumps(dict(row, rotation=1)) + "\n" + '{"trial_id": "t", "rot')
    with pytest.raises(SystemExit, match="partial"):
        aa.read_rows([partial], aa.a3_key, a10.design_hash())
    other = tmp_path / "cells_m_3.jsonl"
    other.write_text(json.dumps(dict(row, design_sha256="0" * 64)) + "\n")
    with pytest.raises(SystemExit, match="design hashes"):
        aa.read_rows([other], aa.a3_key, a10.design_hash())


def test_fetch_takes_only_the_files_the_runner_reads():
    from scripts import a10_fetch

    got = a10_fetch.patterns()
    assert "*.safetensors" in got and "*.json" in got and not any(g.endswith(".py") for g in got)


def test_job_scripts_carry_no_account_and_pass_the_freeze_flag():
    for name in ("a10_cpu.sh", "a10_gpu.sh", "a10_download.sh"):
        text = (ROOT / "slurm_jobs" / name).read_text(encoding="utf-8")
        assert "#SBATCH -A" not in text and "SL3" not in text, name
    gpu = (ROOT / "slurm_jobs" / "a10_gpu.sh").read_text(encoding="utf-8")
    for step in ("stage_a", "stage_b", "wording", "prototypes"):
        line = next(l for l in gpu.splitlines() if l.strip().startswith(f"python -m scripts.a10_run {step}"))
        block = gpu[gpu.index(line):].split(";;")[0]
        assert "--a10_frozen" in block, step
    assert all(f in a10.A10_FILES for f in ("slurm_jobs/a10_cpu.sh", "slurm_jobs/a10_gpu.sh", "scripts/a10_fetch.py"))
