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
A9_MANIFEST = ROOT / "results/a9/manifest.csv"


# ---------------------------------------------------------------- the design block


def test_block_hash_is_pinned_and_stated():
    assert a10.block_hash() == a10.DESIGN_SHA256 == a10.stated_hash()


def test_every_reused_file_matches_its_pin():
    a10.check_pins()


@pytest.mark.skipif(not A4_MANIFEST.exists(), reason="the files kept off git are absent")
def test_the_cluster_and_analysis_pins_match_here():
    a10.check_pins(cluster=True, analysis=True)


def test_cluster_runs_need_no_file_that_only_the_analysis_reads():
    """The audit's finding 2: the sync leaves the Snoek zip out, so no cluster step may ask for it."""
    assert "data/external/snoek_au/au_emotion_data.zip" in a10.DESIGN["analysis_pins"]
    assert "data/external/snoek_au/au_emotion_data.zip" not in a10.DESIGN["cluster_pins"]
    sys.path.insert(0, str(ROOT / "research" / "scripts"))
    import a10_sync_list

    listed = a10_sync_list.wanted()
    assert "data/external/snoek_au/au_emotion_data.zip" not in listed
    assert all(name in listed for name in a10.DESIGN["cluster_pins"])
    assert "results/a10/prototypes/manifest.csv" in listed and "cuealign/hf_runner.py" in listed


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
    assert a10.DESIGN["cluster_pins"]["results/a4/manifest.csv"] == d.MANIFEST_SHA256
    assert a10.EQUIVALENCE["tolerance_nats"] == 0.25
    from scripts.run_stimulus_interventions import CACHE_TOLERANCE

    assert a10.EQUIVALENCE["tolerance_nats"] == CACHE_TOLERANCE


def test_the_a9_manifest_pin_is_a9s_own():
    from scripts import a9_design

    assert a10.DESIGN["cluster_pins"]["results/a9/manifest.csv"] == a9_design.MANIFEST_SHA256


def test_open_fields_are_the_cluster_records_only():
    missing = a10.open_fields()  # empty once the cluster records have filled the block (freeze step 5)
    if missing:
        assert "classifier.weights_sha256" in missing and "prototypes.renders_sha256" in missing
    assert all(m.startswith(("panel.", "classifier.", "prototypes.")) for m in missing)
    filled = json.loads(json.dumps(a10.DESIGN))
    for entry in filled["panel"].values():
        entry.update(weights_sha256="x", transformers="x", torch="x", environment="x", v2_input="grey")
    filled["classifier"]["weights_sha256"] = "x"
    filled["prototypes"]["renders_sha256"] = "x"
    assert a10.open_fields(filled) == []
    filled["panel"]["qwen3vl_2b"]["v2_input"] = "black"
    assert a10.open_fields(filled)


def test_nothing_scores_before_the_freeze():
    """What refuses depends on the stage of the freeze: open fields first, then the missing code pins.
    Once frozen, only the flag is checked here; the scoring steps' own checks are tested apart."""
    stage = "open fields" if a10.open_fields() else ("pins no A10 code" if not a10.code_pins() else None)
    with pytest.raises(SystemExit, match="not frozen"):
        a10.check_frozen(False)
    if stage:
        with pytest.raises(SystemExit, match=stage):
            a10.check_frozen(True)
    for argv in (["stage_a", "--model", "qwen3vl_2b"], ["stage_b", "--model", "qwen3vl_2b", "--amendment", "a4"],
                 ["wording", "--model", "gemma4", "--wording", "W1"], ["prototypes", "--model", "gemma4"],
                 ["classifier", "--weights", "x"]):
        with pytest.raises(SystemExit, match="not frozen"):
            ar.main(argv)
        if stage:
            with pytest.raises(SystemExit, match=stage):
                ar.main([*argv, "--a10_frozen"])


@pytest.mark.skipif(bool(a10.code_pins()), reason="A10 is frozen: the draft pins its code")
def test_the_code_pins_are_empty_before_the_freeze():
    assert a10.code_pins() == {}
    with pytest.raises(SystemExit, match="pins no A10 code"):
        a10.check_code_pins(require=True)


def test_the_code_pins_must_cover_every_a10_file(tmp_path):
    lines = [f"{name} {a10.file_sha256(ROOT / name)}" for name in a10.A10_FILES]
    draft = tmp_path / "draft.md"
    draft.write_text("## Code hashes\n\n```text\n" + "\n".join(lines[1:]) + "\n```\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not pin scripts/a10_design.py"):
        a10.check_code_pins(ROOT, draft)
    draft.write_text("## Code hashes\n\n```text\n" + "\n".join(lines) + "\n```\n", encoding="utf-8")
    assert set(a10.check_code_pins(ROOT, draft)) == set(a10.A10_FILES)


# ---------------------------------------------------------------- devices and the equivalence records


def filled_panel(monkeypatch, transformers="4.57.3", torch="2.9.1"):
    panel = json.loads(json.dumps(a10.PANEL))
    for key, entry in panel.items():
        entry.update(weights_sha256=f"w_{key}", transformers=transformers, torch=torch, environment="env",
                     v2_input="strip_pixels")
    monkeypatch.setattr(a10, "PANEL", panel)
    return panel


def write_record(root, model, on, **changes):
    """A passing record of the locked model on device `on`; changes override its fields, not its name."""
    record = {"model": model, "device": on, "pass": True, "pins_sha256": a10.pins_digest(),
              "a10_run_sha256": a10.file_sha256(ROOT / "scripts/a10_run.py"),
              "environment": {"transformers": "4.57.3", "torch": "2.9.1"}, "dtype": "bfloat16",
              "tolerance_nats": a10.EQUIVALENCE["tolerance_nats"],
              "items": [f"t{i}" for i in range(a10.EQUIVALENCE["n_items"])]}
    record.update(changes)
    path = root / a10.equivalence_record_name(model, on)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return a10.equivalence_record_name(model, on), a10.file_sha256(path)


def draft_with(tmp_path, records):
    code = "\n".join(f"{name} {a10.file_sha256(ROOT / name)}" for name in a10.A10_FILES)
    listed = "\n".join(f"{digest}  {name}" for name, digest in records)
    draft = tmp_path / "draft.md"
    draft.write_text(f"## Code hashes\n\n```text\n{code}\n```\n\n## Equivalence records\n\n```text\n{listed}\n```\n",
                     encoding="utf-8")
    return draft


def test_a_panel_model_is_scored_only_on_a_qualified_device(monkeypatch, tmp_path):
    filled_panel(monkeypatch)
    source = {"device": "cpu", "weights_sha256": "w_qwen3vl_2b", "transformers": "4.57.3", "torch": "2.9.1",
              "dtype": "bfloat16"}
    root = tmp_path / "root"
    with pytest.raises(SystemExit, match="no research/reproduction/a10_equivalence/equivalence_qwen3vl_cpu.json"):
        a10.check_scoring("qwen3vl_2b", source, root, draft_with(tmp_path, []))
    good = write_record(root, "qwen3vl", "cpu")
    draft = draft_with(tmp_path, [good])
    assert a10.check_scoring("qwen3vl_2b", source, root, draft) == "cpu"
    assert a10.check_scoring("qwen3vl_4b", dict(source, weights_sha256="w_qwen3vl_4b"), root, draft) == "cpu"
    with pytest.raises(SystemExit, match="equivalence_gemma4_cpu"):  # another family needs its own record
        a10.check_scoring("gemma4_e2b", dict(source, weights_sha256="w_gemma4_e2b"), root, draft)
    with pytest.raises(SystemExit, match="equivalence_qwen3vl_cuda"):  # another device needs its own record
        a10.check_scoring("qwen3vl_2b", dict(source, device="cuda:0"), root, draft)
    with pytest.raises(SystemExit, match="no CPU route"):
        a10.check_scoring("pixtral_12b", dict(source, weights_sha256="w_pixtral_12b"), root, draft)
    with pytest.raises(SystemExit, match="weights hash"):
        a10.check_scoring("qwen3vl_2b", dict(source, weights_sha256="other"), root, draft)
    with pytest.raises(SystemExit, match="runs with transformers"):
        a10.check_scoring("qwen3vl_2b", dict(source, transformers="5.0.0"), root, draft)


def test_a_model_without_a_family_needs_both_locked_records(monkeypatch, tmp_path):
    filled_panel(monkeypatch)
    root = tmp_path / "root"
    source = {"device": "cuda", "weights_sha256": "w_pixtral_12b", "transformers": "4.57.3", "torch": "2.9.1",
              "dtype": "bfloat16"}
    qwen = write_record(root, "qwen3vl", "cuda")
    with pytest.raises(SystemExit, match="equivalence_gemma4_cuda"):
        a10.check_scoring("pixtral_12b", source, root, draft_with(tmp_path, [qwen]))
    gemma = write_record(root, "gemma4", "cuda")
    assert a10.check_scoring("pixtral_12b", source, root, draft_with(tmp_path, [qwen, gemma])) == "cuda"


@pytest.mark.parametrize("changes, reason", [
    ({"pass": False}, "did not pass"),
    ({"pins_sha256": "0" * 64}, "other pinned files"),
    ({"a10_run_sha256": "0" * 64}, "another scripts/a10_run.py"),
    ({"environment": {"transformers": "4.56.0", "torch": "2.9.1"}}, "another environment"),
    ({"device": "cuda"}, "another model or device"),
    ({"dtype": "float32"}, "made at dtype float32, not bfloat16"),
    ({"tolerance_nats": 1.0}, "another tolerance or number of items"),
    ({"items": ["t0"]}, "another tolerance or number of items"),
])
def test_a_record_that_does_not_qualify_is_refused(monkeypatch, tmp_path, changes, reason):
    filled_panel(monkeypatch)
    root = tmp_path / "root"
    record = write_record(root, "qwen3vl", "cpu", **changes)
    source = {"device": "cpu", "weights_sha256": "w_qwen3vl_2b", "transformers": "4.57.3", "torch": "2.9.1",
              "dtype": "bfloat16"}
    with pytest.raises(SystemExit, match=reason):
        a10.check_scoring("qwen3vl_2b", source, root, draft_with(tmp_path, [record]))


def test_a_listed_record_must_be_the_file_on_disk(monkeypatch, tmp_path):
    filled_panel(monkeypatch)
    root = tmp_path / "root"
    name, _digest = write_record(root, "qwen3vl", "cpu")
    source = {"device": "cpu", "weights_sha256": "w_qwen3vl_2b", "transformers": "4.57.3", "torch": "2.9.1",
              "dtype": "bfloat16"}
    with pytest.raises(SystemExit, match="not the listed record"):
        a10.check_scoring("qwen3vl_2b", source, root, draft_with(tmp_path, [(name, "0" * 64)]))


def test_the_listed_equivalence_records_are_the_records_folder_s():
    for name in a10.equivalence_records():  # none until the CPU records are listed (freeze step 6)
        assert name.startswith(a10.EQUIVALENCE["records_dir"] + "/equivalence_") and name.endswith(("_cpu.json", "_cuda.json"))
    assert a10.device_class("cuda:0") == "cuda" and a10.device_class("cpu") == "cpu"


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


# LibreFace 0.2.0, libreface/Facial_Expression_Recognition/inference.py, facial_expr_idx_to_class
# (read from the wheel whose sha256 the block pins, 2026-12-13): the head's output order.
LIBREFACE_IDX_TO_CLASS = {0: "Neutral", 1: "Happiness", 2: "Sadness", 3: "Surprise", 4: "Fear", 5: "Disgust",
                          6: "Anger", 7: "Contempt"}


def test_the_class_order_is_libreface_own():
    assert a10.CLASSIFIER["classes"] == [LIBREFACE_IDX_TO_CLASS[i] for i in range(8)]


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
def test_stage_b_cells_are_a4s_in_the_blocks_sets_less_the_blind_readouts():
    import pandas as pd

    from scripts import a4_run

    manifest = pd.read_csv(A4_MANIFEST).to_dict("records")
    kept = [r for r in manifest if r["set"] in ("main", "replicate")]
    frozen = [c for c in a4_run.planned_cells(kept, 3, 12)]
    mine = list(ar.stage_b_cells("a4", manifest, 3, 12))
    assert mine == [c for c in frozen if c["readout"] in ("mcq", "image_free")]
    every = list(ar.stage_b_cells("a4", manifest, 0, 1))
    full = {(c["stim_id"], c["task"], c["rotation"], c["readout"]) for c in a4_run.planned_cells(manifest, 0, 1)}
    assert len(every) == 64552 and {(c["stim_id"], c["task"], c["rotation"], c["readout"]) for c in every} <= full
    assert sum(c["readout"] == "image_free" for c in every) == 100  # V2's baseline cells are all kept


@pytest.mark.skipif(not A9_MANIFEST.exists(), reason="the A9 manifest is kept off git")
def test_stage_b_cells_are_all_of_a9s_less_the_blind_readouts():
    import pandas as pd

    from scripts import a9_run

    manifest = pd.read_csv(A9_MANIFEST).to_dict("records")
    frozen = [c for c in a9_run.planned_cells(manifest, 0, 1) if c["readout"] in ("mcq", "image_free")]
    assert list(ar.stage_b_cells("a9", manifest, 0, 1)) == frozen and len(frozen) == 36002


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
    from cuealign import cea

    two = aa.a3_family({m: cells[m] for m in ("qwen3vl", "gemma4")}, human, ("qwen3vl", "gemma4", "molmo2"))
    assert set(two) == {"qwen3vl", "gemma4"}
    want = cea.holm([locked["qwen3vl"]["p_delta_actor_sign_flip"], locked["gemma4"]["p_delta_actor_sign_flip"], 1.0])
    assert [two["qwen3vl"]["p_delta_holm"], two["gemma4"]["p_delta_holm"]] == pytest.approx(want[:2])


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


OK_GATES = {"stage_a": True, "v1_detector": True, "v2_image_dependence": True, "v3_config_carries": True,
            "v4_domain": True}


def test_a10_rule_holm_across_the_five_panel_models_and_its_own_labels():
    results = {"qwen3vl_2b": entry(0.001, 0.5, (0.3, 0.6)), "qwen3vl_4b": entry(0.04, 0.4, (0.1, 0.5)),
               "gemma4_e2b": entry(0.5, 0.05, (-0.1, 0.2)), "pixtral_12b": entry(0.001, 0.6, (0.4, 0.7))}
    gates = {m: dict(OK_GATES) for m in results}
    gates["pixtral_12b"]["stage_a"] = False
    aa.apply_a10_rule(results, gates, "residual")
    assert results["qwen3vl_2b"]["decision"] == "Aligned (A10)"
    # internvl35_8b has no results, so it enters at p = 1: 0.04 is third of five, 3 x 0.04
    assert results["qwen3vl_4b"]["p_holm"] == pytest.approx(0.12)
    assert results["qwen3vl_4b"]["decision"] == "Inconclusive (A10)"
    assert results["gemma4_e2b"]["decision"] == "Not aligned on these renders (A10)"
    assert results["pixtral_12b"]["decision"] == "Inconclusive (A10)"
    assert results["qwen3vl_2b"]["gates"]["clips_kept"] is True
    with pytest.raises(SystemExit, match="not in the family"):
        aa.apply_a10_rule({"other": entry(0.001, 0.5, (0.3, 0.6))}, {"other": dict(OK_GATES)}, "residual")


def test_a10_rule_uses_the_ruled_decide_where_both_conditions_hold():
    """The audit's test gap: CEA .35 with interval (.05, .25) and R_S .9 meets Aligned and Not aligned at
    once. The frozen A4 rule says Aligned; the 2026-11-12 ruling (cuealign.cea.decide) says Inconclusive."""
    from scripts import a4_analyse as an

    gates = dict(OK_GATES, clips_kept=True)
    assert an.decide(gates, 0.001, 0.001, 0.35, (0.05, 0.25), 0.9) == "Aligned"
    results = {"qwen3vl_2b": entry(0.0001, 0.35, (0.05, 0.25))}
    aa.apply_a10_rule(results, {"qwen3vl_2b": dict(OK_GATES)}, "residual")
    assert results["qwen3vl_2b"]["p_holm"] < 0.05
    assert results["qwen3vl_2b"]["decision"] == "Inconclusive (A10)"


def test_holm_over_a_fixed_family_only_falls_as_members_arrive():
    family = ("m1", "m2", "m3", "m4", "m5")
    rng = np.random.default_rng(3)
    for _ in range(200):
        p = dict(zip(family, rng.uniform(0, 0.2, 5)))
        some = {m: p[m] for m in family[:3]}
        partial = aa.holm_fixed(some, family)
        full = aa.holm_fixed(p, family)
        assert set(partial) == set(some)
        assert all(full[m] <= partial[m] + 1e-12 for m in some)
    with pytest.raises(SystemExit, match="not in the family"):
        aa.holm_fixed({"x": 0.01}, family)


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


def test_shard_paths_take_only_the_models_numbered_shards(tmp_path):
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


def step_block(text, step):
    """The lines of one case branch of a job script, from its label to its ;;."""
    start = text.index(f"\n  {step})")
    return text[start:].split(";;")[0]


def test_job_scripts_carry_no_account_and_pass_the_freeze_flag():
    scripts = {name: (ROOT / "slurm_jobs" / name).read_text(encoding="utf-8")
               for name in ("a10_cpu.sh", "a10_gpu.sh", "a10_download.sh")}
    for name, text in scripts.items():
        assert "#SBATCH -A" not in text and "SL3" not in text, name
    frozen = {"a10_gpu.sh": ("stage_a", "stage_b", "wording", "prototypes"), "a10_cpu.sh": ("classifier", "stage_a")}
    for name, steps in frozen.items():
        for step in steps:
            assert "--a10_frozen" in step_block(scripts[name], step), (name, step)
    for name in ("a10_cpu.sh", "a10_gpu.sh"):
        for step in ("equivalence", "pixels", "manifest", "render"):
            if f"\n  {step})" in scripts[name]:
                assert "--a10_frozen" not in step_block(scripts[name], step), (name, step)
    assert 'research/reproduction/a10_downloads/${MODEL}.json' in scripts["a10_download.sh"]


def test_steps_that_read_a3s_clips_use_a3s_decoder():
    """The audit's finding 1: A3's job puts the cv2 4.11 overlay first and runs the decoder preflight."""
    a3 = (ROOT / "slurm_jobs" / "study3_face_input_validity.sh").read_text(encoding="utf-8")
    assert "venvs/molmo2_cv411:" in a3 and "decoder_preflight.py" in a3
    for name, steps in (("a10_cpu.sh", ("equivalence", "stage_a")), ("a10_gpu.sh", ("equivalence", "stage_a", "wording"))):
        text = (ROOT / "slurm_jobs" / name).read_text(encoding="utf-8")
        function = text[text.index("a3_decoder() {"):].split("\n}")[0]
        assert 'PYTHONPATH="${PROJECT_ROOT}/venvs/molmo2_cv411:' in function
        assert "python research/scripts/decoder_preflight.py" in function
        for step in steps:
            block = step_block(text, step)
            assert block.index("a3_decoder") < block.index("python -m scripts.a10_run"), (name, step)
        for step in ("pixels", "stage_b", "prototypes", "classifier", "render"):  # renders only: A4's environment
            if f"\n  {step})" in text:
                assert "a3_decoder" not in step_block(text, step), (name, step)
    cpu = (ROOT / "slurm_jobs" / "a10_cpu.sh").read_text(encoding="utf-8")
    assert "export OMP_NUM_THREADS=1" in step_block(cpu, "render")


def test_a3_steps_refuse_another_decoder(monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "__version__", "4.13.0")
    with pytest.raises(SystemExit, match="cv2 4.13.0"):
        ar.require_decoder()
    monkeypatch.setattr(cv2, "__version__", "4.11.0")
    ar.require_decoder()


def test_the_v2_input_is_stripped_pixels_only_where_they_move_the_scores():
    runs = lambda change: {"runs": True, "max_change_nats": change}  # noqa: E731
    fails = {"runs": False, "error": "x"}
    assert ar.v2_choice({"strip_pixels": runs(0.4), "grey": runs(0.3)}) == "strip_pixels"
    assert ar.v2_choice({"strip_pixels": runs(0.0), "grey": runs(0.3)}) == "grey"
    assert ar.v2_choice({"strip_pixels": fails, "grey": runs(0.3)}) == "grey"
    assert ar.v2_choice({"strip_pixels": runs(0.0), "grey": runs(0.0)}) is None
    assert ar.v2_choice({"strip_pixels": fails, "grey": fails}) is None


def test_the_pinned_prototype_manifest_is_the_codes_and_is_never_rewritten():
    path = ROOT / "results/a10/prototypes/manifest.csv"
    before = a10.file_sha256(path)
    assert ar.run_manifest(None) == a10.output_dir("prototypes") / "manifest.csv"
    assert a10.file_sha256(path) == before == a10.DESIGN["pins"]["a10"]["results/a10/prototypes/manifest.csv"]


@pytest.mark.skipif(bool(a10.code_pins()), reason="A10 is frozen: the draft pins its code")
def test_no_analysis_runs_before_the_freeze():
    """Second audit, 6(c): the analysis checks A10's own code pins, so an edited analysis cannot run."""
    with pytest.raises(SystemExit, match="pins no A10 code"):
        aa.main(["stage_a"])


def test_the_molmo2_check_refuses_the_locked_summary_and_missing_cells(monkeypatch, tmp_path):
    monkeypatch.setattr(a10, "check_code_pins", lambda *a, **k: {})
    with pytest.raises(SystemExit, match="is a locked summary"):
        aa.main(["molmo2", "--amendment", "a4", "--rerun_output", str(ROOT / "results/a4/summary.json")])
    with pytest.raises(SystemExit, match="No Molmo2 cells"):
        aa.main(["molmo2", "--amendment", "a4", "--rerun_output", str(tmp_path / "a4_summary.json"),
                 "--cells_dir", str(tmp_path)])


def test_a101_reruns_the_frozen_analysis_with_the_locked_runs_command():
    """Second audit, issue 2: A10.1 runs the frozen analysis itself, as post_phase3.py ran the locked one."""
    import post_phase3 as pp

    def options(command):  # module and options, the output apart
        rest = command[3:]
        pairs = dict(zip(rest[::2], rest[1::2]))
        return command[1:3], {k: v for k, v in pairs.items() if k != "--output"}

    for amendment in ("a4", "a9"):
        ours = aa.frozen_command(amendment, ROOT / f"results/{amendment}", ROOT / f"results/a10/molmo2/{amendment}_summary.json")
        assert options(ours) == options(pp.commands(amendment)[1])
        assert ours[-2:] == ["--output", f"results/a10/molmo2/{amendment}_summary.json"]
    assert aa.repo_name(ROOT / "results/a4/summary.json") == "results/a4/summary.json"  # no machine path is written


def test_a101_reads_only_the_locked_shards_and_the_molmo2_shards_it_checked():
    def locked_shards(amendment):
        record = json.loads((ROOT / f"research/reproduction/{amendment}_prerun.json").read_text(encoding="utf-8"))
        return {Path(k).name: v for k, v in record["sha256"].items() if "/cells_" in k}

    molmo2 = {f"cells_molmo2_{k}.jsonl": f"{k:064x}" for k in range(12)}
    shards = {**locked_shards("a4"), **molmo2}
    assert len(shards) == 36 and aa.rerun_inputs_differ("a4", {}, {}, shards, molmo2) == []
    assert aa.rerun_inputs_differ("a4", {}, {}, dict(shards, cells_gemma4_0_jsonl="x"), molmo2)[0].startswith(
        "/cells: the rerun read shards that are neither locked nor checked")
    assert aa.rerun_inputs_differ("a4", {}, {}, {**shards, "cells_gemma4_0.jsonl": "0" * 64}, molmo2) == [
        "/cells/cells_gemma4_0.jsonl"]
    assert aa.rerun_inputs_differ("a4", {}, {}, {**shards, "cells_molmo2_3.jsonl": "0" * 64}, molmo2) == [
        "/cells/cells_molmo2_3.jsonl"]
    # A9's summary records its inputs: each must be the locked run's, and its shards those read
    locked9 = json.loads((ROOT / "results/a9/summary.json").read_text(encoding="utf-8"))
    shards9 = {**locked_shards("a9"), **molmo2}
    new9 = {"input_sha256": dict(locked9["input_sha256"], cell_shards=shards9)}
    assert aa.rerun_inputs_differ("a9", new9, locked9, shards9, molmo2) == []
    other = {"input_sha256": dict(new9["input_sha256"], gates="0" * 64)}
    assert aa.rerun_inputs_differ("a9", other, locked9, shards9, molmo2) == ["/input_sha256/gates"]
    fewer = {"input_sha256": dict(new9["input_sha256"], cell_shards=locked_shards("a9"))}
    assert aa.rerun_inputs_differ("a9", fewer, locked9, shards9, molmo2) == ["/input_sha256/cell_shards"]


def test_a101_reruns_in_its_own_process_and_refuses_cells_that_change(monkeypatch, tmp_path):
    import subprocess

    cells = tmp_path / "cells"
    cells.mkdir()
    for m in ("gemma4", "molmo2"):
        (cells / f"cells_{m}_0.jsonl").write_text("{}\n", encoding="utf-8")
    (cells / "cells_molmo2_smoke.jsonl").write_text("{}\n", encoding="utf-8")  # not a scored shard
    seen = {}

    def fake_run(command, cwd, env):
        seen.update(command=command, cwd=cwd, env=env)
        Path(command[command.index("--output") + 1]).write_text("{}", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = tmp_path / "a4_summary.json"
    assert set(aa.rerun_frozen("a4", cells, out)) == {"cells_gemma4_0.jsonl", "cells_molmo2_0.jsonl"} and out.exists()
    assert seen["cwd"] == aa.ROOT and seen["command"][1:3] == ["-m", "scripts.a4_analyse"]
    assert all(seen["env"][v] == "1" for v in aa.SINGLE_THREAD) and seen["env"]["PYTHONPATH"].startswith(str(aa.ROOT))

    def changing_run(command, cwd, env):
        (cells / "cells_molmo2_0.jsonl").write_text('{"changed": 1}\n', encoding="utf-8")
        Path(command[command.index("--output") + 1]).write_text("{}", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", changing_run)
    with pytest.raises(SystemExit, match="A shard changed"):
        aa.rerun_frozen("a4", cells, out)
    monkeypatch.setattr(subprocess, "run", lambda command, cwd, env: SimpleNamespace(returncode=1))
    with pytest.raises(SystemExit, match="stopped"):
        aa.rerun_frozen("a4", cells, out)
    out.write_text("{}", encoding="utf-8")  # a summary left by an earlier run
    monkeypatch.setattr(subprocess, "run", lambda command, cwd, env: SimpleNamespace(returncode=0))
    with pytest.raises(SystemExit, match="wrote no"):
        aa.rerun_frozen("a4", cells, out)
    assert not out.exists()


def test_a101_reads_molmo2_only_when_the_rerun_matches_the_locked_run(monkeypatch, tmp_path):
    import copy

    locked = json.loads((ROOT / "results/a4/summary.json").read_text(encoding="utf-8"))
    record = json.loads((ROOT / "research/reproduction/a4_prerun.json").read_text(encoding="utf-8"))
    molmo2 = {f"cells_molmo2_{k}.jsonl": f"{k:064x}" for k in range(12)}
    shards = {**{Path(k).name: v for k, v in record["sha256"].items() if "/cells_" in k}, **molmo2}
    rerun = copy.deepcopy(locked)
    for by_model in rerun["datasets"].values():
        by_model["molmo2"] = dict(copy.deepcopy(by_model["gemma4"]), decision="Descriptive")
        by_model["molmo2"]["gates"]["g2_g4"] = False
    rerun["models"]["molmo2"] = {"headline": "descriptive"}

    def rerun_with(summary):
        def fake(amendment, cells_dir, output):
            output.write_text(json.dumps(summary), encoding="utf-8")
            return shards
        return fake

    monkeypatch.setattr(aa, "molmo2_cells_complete", lambda amendment, cells_dir: {"shards_sha256": molmo2})
    monkeypatch.setattr(aa, "rerun_frozen", rerun_with(rerun))
    args = SimpleNamespace(amendment="a4", rerun_output=tmp_path / "a4_summary.json", cells_dir=tmp_path,
                           output=tmp_path / "molmo2_a4.json")
    payload = aa.run_molmo2(args)
    assert payload["consistency"]["pass"] and set(payload["molmo2"]) == set(locked["datasets"])
    assert "g2_g4" not in payload["molmo2"]["basic_WC"]["rule_reading_descriptive"]["gates_used"]
    assert payload["rerun_command"][:3] == ["python", "-m", "scripts.a4_analyse"] and payload["shards_read"] == shards
    drifted = copy.deepcopy(rerun)
    drifted["datasets"]["basic_WC"]["gemma4"]["p_signal"] = 0.5  # a locked model's value moved
    monkeypatch.setattr(aa, "rerun_frozen", rerun_with(drifted))
    with pytest.raises(SystemExit, match="differences from the locked summary"):
        aa.run_molmo2(args)
    assert json.loads(args.output.read_text(encoding="utf-8"))["consistency"]["pass"] is False
    monkeypatch.setattr(aa, "rerun_frozen", rerun_with(copy.deepcopy(locked)))  # no Molmo2 in the rerun
    with pytest.raises(SystemExit, match="/molmo2: the rerun has no Molmo2 entry"):
        aa.run_molmo2(args)


def test_an_incomplete_set_stops_the_analysis_unless_named_at_the_deadline(tmp_path):
    """Second audit, issue 6: a set without complete cells enters Holm at p = 1 only when named; a
    complete set cannot be named, so no finished result can be dropped."""
    key = lambda r: (r["stim_id"],)  # noqa: E731
    planned = [("s1",), ("s2",), ("s3",)]
    rows = [{"stim_id": s, "design_sha256": "d"} for s in ("s1", "s2")]
    path = tmp_path / "cells_m_0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="name the set with --not_complete"):
        aa.complete_or_named("m", [path], key, "d", planned, [], {})
    left_out = {}
    assert aa.complete_or_named("m", [path], key, "d", planned, ["m"], left_out) is None
    assert left_out == {"m": {"shards": 1, "partial_lines": 0, "missing_cells": 1, "planned_cells": 3}}
    path.write_text(path.read_text(encoding="utf-8") + '{"stim_id": "s3"', encoding="utf-8")  # a shard cut mid-line
    with pytest.raises(SystemExit, match="partial line"):
        aa.complete_or_named("m", [path], key, "d", planned, [], {})
    path.write_text("".join(json.dumps(r) + "\n" for r in [*rows, {"stim_id": "s3", "design_sha256": "d"}]),
                    encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot be left out"):
        aa.complete_or_named("m", [path], key, "d", planned, ["m"], {})
    assert len(aa.complete_or_named("m", [path], key, "d", planned, [], {})) == 3
    with pytest.raises(SystemExit, match="not sets of this part"):
        aa.check_named(["pixtral"], a10.PANEL_MODELS)
    aa.check_named(["gemma4_W2"], [f"{m}_{w}" for m in a10.WORDINGS["models"] for w in ("W1", "W2")])


def test_two_bos_tokens_stop_the_run():
    """Second audit, issue 8: Pixtral and InternVL have no locked family, so the check is in the code."""
    handle = SimpleNamespace(tokenizer=SimpleNamespace(bos_token_id=2))
    with pytest.raises(SystemExit, match="two BOS tokens"):
        ar.require_single_bos(handle, [2, 2, 106])
    ar.require_single_bos(handle, [2, 106, 1645])
    ar.require_single_bos(SimpleNamespace(tokenizer=SimpleNamespace(bos_token_id=None)), [5, 5])


def test_the_lists_outside_the_block_take_either_order_and_notes(tmp_path):
    """Second audit, issue 5: a dated note or a reversed line must not break every panel step."""
    a, b = "a" * 64, "b" * 64
    draft = tmp_path / "draft.md"
    draft.write_text("## Equivalence records\n\n```text\n# 2027-01-11: the GPU records, added after the freeze\n"
                     f"{a}  research/x.json\nresearch/y.json {b}\n\n```\n", encoding="utf-8")
    assert a10.equivalence_records(draft) == {"research/x.json": a, "research/y.json": b}
    draft.write_text("## Equivalence records\n\n```text\nGPU records added on 2027-01-11\n```\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not one path and its sha256"):
        a10.equivalence_records(draft)
    draft.write_text(f"## Code hashes\n\n```text\nscripts/a.py {a}\nscripts/a.py {b}\n```\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="listed twice"):
        a10.code_pins(draft)


def test_an_equivalence_record_is_tied_to_the_cluster_pins_too():
    design = json.loads(json.dumps(a10.DESIGN))
    before = a10.pins_digest(design)
    design["cluster_pins"]["results/stimulus_interventions/geometry.json"] = "0" * 64
    assert a10.pins_digest(design) != before


def fake_renders(monkeypatch, tmp_path, differ=()):
    """run_render on the real prototype manifest with a stand-in renderer and A4 store (A4's render
    assets are not on the Mac); the twins named in differ come out of A4's store changed."""
    import pandas as pd

    from scripts import a4_run

    folder = tmp_path / "prototypes"
    folder.mkdir()
    manifest = pd.read_csv(ROOT / "results/a10/prototypes/manifest.csv")
    manifest.to_csv(folder / "manifest.csv", index=False)
    seeds = dict(zip(manifest["stim_id"], manifest["seed"]))
    face = lambda seed: np.full((4, 4, 3), int(seed) % 251, np.uint8)  # noqa: E731

    class Store:
        def __init__(self, path):
            pass

        def image(self, stim):
            return face(seeds[stim]) + (1 if stim in differ else 0)

    monkeypatch.setitem(sys.modules, "render_au_faces", SimpleNamespace(render_face=lambda au, identity, seed: face(seed)))
    monkeypatch.setattr(a4_run, "RenderStore", Store)
    monkeypatch.setattr(a10, "check_pins", lambda *a, **k: None)
    monkeypatch.setattr(a10, "output_dir", lambda part: folder)
    monkeypatch.setattr(ar, "RENDER_RECORD", tmp_path / "a10_renders.json")
    return folder


@pytest.mark.skipif(not A4_MANIFEST.exists(), reason="the manifests are kept off git")
def test_renders_go_into_place_only_when_a4s_twins_are_equal(monkeypatch, tmp_path):
    """Second audit, issue 1: the twin check decides, and the renders are used only with its record."""
    folder = fake_renders(monkeypatch, tmp_path)
    out = ar.run_render(SimpleNamespace())
    record = json.loads((tmp_path / "a10_renders.json").read_text(encoding="utf-8"))
    assert out == folder / "renders.tar" and not (folder / "renders.partial").exists()
    assert record["a4_twins"]["equal"] and len(record["a4_twins"]["stim_ids"]) == 6
    assert record["renders_sha256"] == a10.file_sha256(out)
    monkeypatch.setitem(a10.PROTOTYPES, "renders_sha256", record["renders_sha256"])
    assert ar.pinned_renders() == out
    assert ar.run_render(SimpleNamespace()) == out  # a rerun checks the twins again
    (tmp_path / "a10_renders.json").unlink()
    with pytest.raises(SystemExit, match="not used"):  # no record, no renders
        ar.pinned_renders()
    assert ar.repo_path(ROOT / "results/a10/prototypes/renders.tar") == "results/a10/prototypes/renders.tar"


@pytest.mark.skipif(not A4_MANIFEST.exists(), reason="the manifests are kept off git")
def test_renders_whose_a4_twins_differ_are_never_used(monkeypatch, tmp_path):
    import pandas as pd

    twins = sorted(set(pd.read_csv(ROOT / "results/a10/prototypes/manifest.csv")["stim_id"])
                   & set(pd.read_csv(A4_MANIFEST)["stim_id"]))
    folder = fake_renders(monkeypatch, tmp_path, differ=twins[:1])
    with pytest.raises(SystemExit, match="is kept to inspect and is not used"):
        ar.run_render(SimpleNamespace())
    assert not (folder / "renders.tar").exists() and (folder / "renders.partial").exists()
    (folder / "renders.partial").rename(folder / "renders.tar")  # put in place by hand
    with pytest.raises(SystemExit, match="differ from A4's"):  # a rerun no longer passes it as existing
        ar.run_render(SimpleNamespace())
    record = json.loads((tmp_path / "a10_renders.json").read_text(encoding="utf-8"))
    monkeypatch.setitem(a10.PROTOTYPES, "renders_sha256", record["renders_sha256"])
    with pytest.raises(SystemExit, match="not used"):  # pinned by hand: still refused
        ar.pinned_renders()


@pytest.mark.skipif(not (A4_MANIFEST.exists() and A9_MANIFEST.exists()), reason="the manifests are kept off git")
def test_classifier_output_must_cover_every_planned_render(monkeypatch, tmp_path):
    """The audit's finding 3: a shard that never ran must not read as faces not found."""
    planned = [(s, stim) for s, stim, _ in ar.classifier_targets(stores=False)]
    assert len(planned) == len(set(planned)) and {s for s, _ in planned} == {"a4", "a9", "prototype"}
    folder = tmp_path / "classifier"
    folder.mkdir()
    monkeypatch.setitem(a10.OUTPUTS, "classifier", str(folder))
    rows = [{"source": s, "stim_id": stim, "face_found": True, "design_sha256": a10.design_hash()} for s, stim in planned]
    (folder / "scores_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 planned cells are missing"):
        aa.classifier_rows()
    (folder / "scores_1.jsonl").write_text(json.dumps(rows[-1]) + "\n", encoding="utf-8")
    assert len(aa.classifier_rows()) == len(planned)
    assert all(f in a10.A10_FILES for f in ("slurm_jobs/a10_cpu.sh", "slurm_jobs/a10_gpu.sh", "scripts/a10_fetch.py"))
