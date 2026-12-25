"""The freeze's fill step (research/scripts/a10_fill_block.py), on copies of the draft with synthetic records."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "scripts"))
sys.path.insert(0, str(ROOT))

import a10_fill_block as fb  # noqa: E402
from scripts import a10_design as a10  # noqa: E402

DESIGN, SHA = fb.current()


def _hex(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


@pytest.fixture()
def tree(tmp_path):
    """A copy of the draft, scripts/a10_design.py and A10's files, with records as the cluster writes them."""
    for name in (*a10.A10_FILES, "research/PREREG_A10_DRAFT.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    if fb.current(tmp_path / "research/PREREG_A10_DRAFT.md")[1] != a10.DESIGN_SHA256 or a10.open_fields(DESIGN) == []:
        pytest.skip("The block is already filled: these tests describe the draft before the freeze.")
    down = tmp_path / fb.DOWNLOADS
    pix = tmp_path / a10.EQUIVALENCE["records_dir"]
    down.mkdir(parents=True)
    pix.mkdir(parents=True)
    for key, entry in DESIGN["panel"].items():
        weights = _hex(key)
        (down / f"{key}.json").write_text(json.dumps({
            "model": key, "repo": entry["repo"], "revision": entry["revision"], "design_sha256": SHA,
            "files_sha256": {"model.safetensors": _hex(key + "f")}, "weights_sha256": weights}))
        (pix / f"pixels_{key}_cpu.json").write_text(json.dumps({
            "model": key, "device": "cpu", "design_sha256": SHA, "weights_sha256": weights, "input_head": [2, 106],
            "environment": {"architecture": "X", "transformers": "4.57.3", "torch": "2.9.1", "python": "3.11.9"},
            "strip_pixels": {"runs": True, "max_change_nats": 0.7}, "grey": {"runs": True, "max_change_nats": 0.5},
            "v2_input": "strip_pixels"}))
    (down / "classifier.json").write_text(json.dumps({
        "model": "classifier", "file": DESIGN["classifier"]["weights"], "drive_id": DESIGN["classifier"]["weights_drive_id"],
        "weights_sha256": _hex("clf"), "design_sha256": SHA}))
    (tmp_path / fb.RENDER_RECORD).write_text(json.dumps({
        "renders": "results/a10/prototypes/renders.tar", "renders_sha256": _hex("tar"), "n_renders": 56, "threads": "1",
        "a4_twins": {"stim_ids": ["a", "b"], "differing": [], "equal": True}}))
    return tmp_path


def _edit(path: Path, **changes) -> None:
    record = json.loads(path.read_text())
    record.update(changes)
    path.write_text(json.dumps(record))


def test_fill_restates_the_hash_and_pins_the_code(tree):
    draft, design_py = tree / "research/PREREG_A10_DRAFT.md", tree / "scripts/a10_design.py"
    design, sha = fb.current(draft)
    values, _ = fb.collect(design, sha, tree)
    new_sha = fb.write_block(fb.filled(design, values), sha, draft, design_py)
    assert new_sha != sha
    loaded = a10.load_design(draft, expected=new_sha)
    assert a10.open_fields(loaded) == []
    assert loaded["panel"]["pixtral_12b"]["weights_sha256"] == _hex("pixtral_12b")
    assert loaded["classifier"]["weights_sha256"] == _hex("clf")
    assert loaded["prototypes"]["renders_sha256"] == _hex("tar")
    assert f'DESIGN_SHA256 = "{new_sha}"' in design_py.read_text()
    # nothing but the open fields changed
    before = json.loads(json.dumps(design))
    for key in before["panel"]:
        for name in ("weights_sha256", "transformers", "torch", "environment", "v2_input"):
            before["panel"][key][name] = loaded["panel"][key][name]
    before["classifier"]["weights_sha256"] = loaded["classifier"]["weights_sha256"]
    before["prototypes"]["renders_sha256"] = loaded["prototypes"]["renders_sha256"]
    assert before == loaded
    hashes = fb.write_code_hashes(tree, draft)
    assert set(hashes) == set(a10.A10_FILES)
    assert a10.check_code_pins(tree, draft, require=True) == hashes
    assert hashes["scripts/a10_design.py"] == a10.file_sha256(design_py)


def test_code_hashes_refuse_an_open_block(tree):
    with pytest.raises(SystemExit, match="open fields"):
        fb.write_code_hashes(tree, tree / "research/PREREG_A10_DRAFT.md")


def test_pixel_record_must_describe_the_downloaded_weights(tree):
    _edit(tree / a10.EQUIVALENCE["records_dir"] / "pixels_qwen3vl_2b_cpu.json", weights_sha256=_hex("other"))
    with pytest.raises(SystemExit, match="not the downloaded"):
        fb.collect(DESIGN, SHA, tree)


def test_a_model_without_an_image_free_input_stops_the_fill(tree):
    _edit(tree / a10.EQUIVALENCE["records_dir"] / "pixels_gemma4_e2b_cpu.json",
          strip_pixels={"runs": False, "error": "x"}, grey={"runs": True, "max_change_nats": 0.0}, v2_input=None)
    with pytest.raises(SystemExit, match="cannot pass V2"):
        fb.collect(DESIGN, SHA, tree)


def test_grey_is_taken_where_strip_pixels_does_not_move_the_scores(tree):
    _edit(tree / a10.EQUIVALENCE["records_dir"] / "pixels_internvl35_8b_cpu.json",
          strip_pixels={"runs": True, "max_change_nats": 0.0}, v2_input="grey")
    values, _ = fb.collect(DESIGN, SHA, tree)
    assert values["panel"]["internvl35_8b"]["v2_input"] == "grey"


def test_one_environment_for_the_panel(tree):
    path = tree / a10.EQUIVALENCE["records_dir"] / "pixels_pixtral_12b_cpu.json"
    record = json.loads(path.read_text())
    record["environment"]["transformers"] = "4.58.0"
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="more than one environment"):
        fb.collect(DESIGN, SHA, tree)


def test_renders_must_pass_their_twins_on_one_thread(tree):
    _edit(tree / fb.RENDER_RECORD, a4_twins={"stim_ids": ["a"], "differing": ["a"], "equal": False})
    with pytest.raises(SystemExit, match="twins"):
        fb.collect(DESIGN, SHA, tree)
    _edit(tree / fb.RENDER_RECORD, a4_twins={"stim_ids": ["a"], "differing": [], "equal": True}, threads="8")
    with pytest.raises(SystemExit, match="threads"):
        fb.collect(DESIGN, SHA, tree)


def test_records_from_another_design_or_revision_are_refused(tree):
    _edit(tree / fb.DOWNLOADS / "qwen3vl_4b.json", design_sha256=_hex("old"))
    with pytest.raises(SystemExit, match="under design"):
        fb.collect(DESIGN, SHA, tree)
    _edit(tree / fb.DOWNLOADS / "qwen3vl_4b.json", design_sha256=SHA, revision="0" * 40)
    with pytest.raises(SystemExit, match="not the block's"):
        fb.collect(DESIGN, SHA, tree)


def test_a_set_field_is_never_overwritten(tree):
    values, _ = fb.collect(DESIGN, SHA, tree)
    design = json.loads(json.dumps(DESIGN))
    design["classifier"]["weights_sha256"] = _hex("something else")
    with pytest.raises(SystemExit, match="already set"):
        fb.filled(design, values)


def test_write_refuses_when_the_code_does_not_pin_the_old_hash(tree):
    draft, design_py = tree / "research/PREREG_A10_DRAFT.md", tree / "scripts/a10_design.py"
    values, _ = fb.collect(DESIGN, SHA, tree)
    design_py.write_text(design_py.read_text().replace(SHA, _hex("x")))
    with pytest.raises(SystemExit, match="does not pin the old hash"):
        fb.write_block(fb.filled(DESIGN, values), SHA, draft, design_py)
    assert fb.current(draft)[1] == SHA  # nothing written


def test_a_gpu_pixel_record_is_used_where_no_cpu_record_exists(tree):
    records = tree / a10.EQUIVALENCE["records_dir"]
    (records / "pixels_pixtral_12b_cpu.json").rename(records / "pixels_pixtral_12b_cuda.json")
    values, notes = fb.collect(DESIGN, SHA, tree)
    assert values["panel"]["pixtral_12b"]["v2_input"] == "strip_pixels"
    assert any(n.startswith("pixtral_12b: pixel record on cuda") for n in notes)
    (records / "pixels_pixtral_12b_cuda.json").unlink()
    with pytest.raises(SystemExit, match="missing"):
        fb.collect(DESIGN, SHA, tree)
