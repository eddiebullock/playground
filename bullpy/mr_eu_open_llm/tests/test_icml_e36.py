"""Exploratory E36 (tied copies: AU06 and AU12 always together in training): rows, labels, seeds, folders, dispatch."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import icml_e36_tied as e36  # noqa: E402


def test_tied_rows_and_labels_match_both_smile_rules():
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28

    rows = e26.read_csv(e26.TRAIN_MANIFEST)
    tied = [r for r in rows if e36.is_tied(r)]
    assert len(rows) == 3531 and len(tied) == 2318
    for r in tied:
        a, b = e28.labels_for("smile12", r), e28.labels_for("smile6", r)
        assert np.array_equal(a, b)
        assert np.array_equal(e36.labels_for("tied2", r), a)
    loose = next(r for r in rows if not e36.is_tied(r))
    with pytest.raises(SystemExit):
        e36.labels_for("tied1", loose)
    assert len(e36.examples("tied1")) == 2318 and len(e36.examples("smile6b")) == 3531
    assert np.array_equal(e36.labels_for("smile6b", loose), e28.labels_for("smile6", loose))


def test_seeds_differ_within_scheme_and_from_e28():
    import icml_e26_finetune as e26

    assert len({e36.SEEDS[c] for c in e36.TIED}) == 3
    assert e36.SEEDS["smile12b"] != e26.TRAIN["seed"] and e36.SEEDS["smile6b"] != e26.TRAIN["seed"]
    assert e36.train_settings("tied3")["seed"] == e36.SEEDS["tied3"]
    assert {k: v for k, v in e36.train_settings("tied3").items() if k != "seed"} == \
        {k: v for k, v in e26.TRAIN.items() if k != "seed"}


def test_pointed_sets_and_restores(tmp_path, monkeypatch):
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28

    monkeypatch.setattr(e36, "OUT_ROOT", tmp_path)
    before = (e26.MODEL, e28.CONDITIONS, e28.OUT_DIR, e28.examples, e28.train_settings, e26.OUT_DIR, e26.TRAIN["seed"])
    with e36.pointed("gemma4_e2b"):
        assert e26.MODEL == "gemma4_e2b" and e28.CONDITIONS == e36.TIED
        assert e28.adapter_of("tied2") == tmp_path / "gemma4_e2b" / "adapters" / "tied2"
        assert e28.proto_path("tied1").parent == tmp_path / "gemma4_e2b" / "cells"
        with e28.as_e26("tied3"):
            assert e26.OUT_DIR == tmp_path / "gemma4_e2b" and e26.TRAIN["seed"] == e36.SEEDS["tied3"]
            assert len(e26.examples("tied3")) == 2318
            assert e26.cells_path("tied3", "avatar", 0).parent == tmp_path / "gemma4_e2b" / "cells"
    with e36.pointed("qwen3vl_4b"):
        assert e26.MODEL == "qwen3vl_4b" and e28.CONDITIONS == e36.TIED + e36.SEED_COPIES
    assert (e26.MODEL, e28.CONDITIONS, e28.OUT_DIR, e28.examples, e28.train_settings, e26.OUT_DIR,
            e26.TRAIN["seed"]) == before
    with pytest.raises(SystemExit):
        with e36.pointed("qwen3vl_8b"):
            pass


def test_arguments_and_prototype_carriers():
    assert e36.split_base(["train", "--base", "qwen3vl_4b", "--condition", "tied1"]) == \
        ("qwen3vl_4b", ["train", "--condition", "tied1"])
    with pytest.raises(SystemExit):
        e36.split_base(["train", "--condition", "tied1"])
    avatar = e36.planned_prototypes(["avatar"])
    both = e36.planned_prototypes(["avatar", "photo"])
    assert avatar and all(c["carrier"] == "avatar" for c in avatar)
    assert len(both) > len(avatar) and {c["carrier"] for c in both} == {"avatar", "photo"}


def test_train_parser_accepts_e36_copies_only_inside_pointed(monkeypatch):
    import icml_e28_cooccur as e28

    seen = {}
    monkeypatch.setattr(e28, "run_train", lambda args: seen.setdefault("condition", args.condition))
    e36.main(["train", "--base", "gemma4_e2b", "--condition", "tied2"])
    assert seen["condition"] == "tied2"
    with pytest.raises(SystemExit):
        e36.main(["train", "--base", "gemma4_e2b", "--condition", "smile12b"])
