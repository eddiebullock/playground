"""Exploratory E35 (the AU12 and AU06 copies on a second base model): folders, model and dispatch."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e35_second_base as e35  # noqa: E402


def test_pointed_sets_model_and_folders_and_restores(tmp_path):
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    before = (e26.MODEL, e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR)
    with e35.pointed(tmp_path):
        assert e26.MODEL == "gemma4_e2b"
        assert e28.adapter_of("human") == tmp_path / "e26" / "adapters" / "human"
        assert e28.adapter_of("seed2") == tmp_path / "e27" / "adapters" / "seed2"
        assert e28.adapter_of("smile6") == tmp_path / "e28" / "adapters" / "smile6"
        assert e26.cells_path("human", "photo", 0).parent == tmp_path / "e26" / "cells"
        with e27.as_e26("seed2"):
            assert e26.OUT_DIR == tmp_path / "e27" and e26.MODEL == "gemma4_e2b" and e26.TRAIN["seed"] == e27.SEED2
        with e28.as_e26("smile12"):
            assert e26.OUT_DIR == tmp_path / "e28" and e26.TRAIN["seed"] == e26.SEED
    assert (e26.MODEL, e26.OUT_DIR, e27.OUT_DIR, e27.E26_DIR, e28.OUT_DIR, e28.E27_DIR) == before


def test_dispatch_and_arguments():
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    assert e35.module_for("human") is e26 and e35.module_for("seed2") is e27 and e35.module_for("smile12") is e28
    with pytest.raises(SystemExit):
        e35.module_for("shortcut")
    assert e35.condition_of(["train", "--condition", "smile6"]) == "smile6"
    assert e35.with_models(["natural"]) == ["natural", "--models", "human,seed2,smile12,smile6"]
    assert e35.with_models(["natural", "--models", "human"]) == ["natural", "--models", "human"]


def test_copies_are_e30_pair_and_reference():
    import icml_e30_metric_table as e30

    a, b, ref = e30.PAIRS["smile12_vs_smile6"]
    assert {a, b, *e30.REFERENCES[ref]} == set(e35.COPIES)
