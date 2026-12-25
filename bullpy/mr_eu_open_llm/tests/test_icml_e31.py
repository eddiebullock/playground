"""E31 (DECISIONS 2026-12-25, row 135): the placebo cells and the reading, without the Stage 2 route."""

import icml_exploratory_e31 as e31


def test_placebo_keeps_only_mismatch_cells_under_the_real_name():
    rows = [{"trial_id": "a", "rotation": 0, "condition": "real", "face_item": "a"},
            {"trial_id": "a", "rotation": 0, "condition": "mismatch", "face_item": "b"}]
    out = e31.as_placebo(rows)
    assert out == [{"trial_id": "a", "rotation": 0, "condition": "real", "face_item": "b", "placebo_of": "mismatch"}]
    assert rows[1]["condition"] == "mismatch"  # the input is not changed


def test_reading_names_models_whose_placebo_passes_on_either_score():
    e = lambda raw, res: {"raw": {"p": raw}, "residual": {"p": res}}  # noqa: E731
    r = e31.reading({"m1": e(0.2, 0.3), "m2": e(0.01, 0.6), "m3": e(0.5, 0.04)})
    assert r["placebo_passes"] == ["m2", "m3"] and r["text"].startswith("for m2, m3")
    assert e31.reading({"m1": e(0.2, 0.3)})["text"].startswith("the natural-item score depends on the face shown")
