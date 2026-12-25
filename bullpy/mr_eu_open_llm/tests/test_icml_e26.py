"""Exploratory E26 (DECISIONS row 131): the splits, the permuted configurations, the manifests, the planned
cells and the readings. No model, render or cell is needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_photoreal as e25  # noqa: E402
import icml_e26_finetune as E  # noqa: E402

TRAIN_SHA256 = "1646cf4e3473f68412bd7f30e7302734cfdc64b9ce8b33b1dee671cfb7e7cc3b"
EVAL_SHA256 = "034ea9adea887dc5f3fa2370c7950b5f3fa166b0cf4e7e2ec985a1f432600843"


def test_sigma_is_a_derangement_of_the_twelve_families():
    assert sorted(E.SIGMA) == sorted(e25.MF_FAMILIES) == sorted(E.SIGMA.values())
    assert all(k != v for k, v in E.SIGMA.items())


def test_permuted_config_moves_families_and_keeps_the_rest():
    config = {"AU01": 0.4, "AU12L": 0.8, "AU12R": 0.6, "AU07L": 0.2, "AU38": 0.6}
    out = E.permuted_config(config)
    assert out["AU12L"] == out["AU12R"] == 0.4           # AU01 to AU12, both sides
    assert out["AU20L"] == out["AU20R"] == 0.8           # AU12 (larger side 0.8) to AU20
    assert out["AU07L"] == 0.2 and out["AU38"] == 0.6    # families outside the twelve stay
    assert "AU01" not in out


def test_sigma_columns_moves_each_family_to_its_image():
    H = np.arange(7 * 12, dtype=float).reshape(7, 12)
    S = E.sigma_columns(H)
    for j, f in enumerate(e25.MF_FAMILIES):
        assert np.array_equal(S[:, e25.MF_FAMILIES.index(E.SIGMA[f])], H[:, j])


def test_manifests_are_pinned_and_split_by_hash():
    assert E.sha256(E.TRAIN_MANIFEST) == TRAIN_SHA256
    assert E.sha256(E.EVAL_MANIFEST) == EVAL_SHA256
    train, ev = E.read_csv(E.TRAIN_MANIFEST), E.read_csv(E.EVAL_MANIFEST)
    assert all(E.half(r["dataset"], r["cfg"]) == "A" for r in train)
    assert all(E.half(r["dataset"], r["cfg"]) == "B" for r in ev)
    assert not {(r["dataset"], r["cfg"]) for r in train} & {(r["dataset"], r["cfg"]) for r in ev}
    for r in train:
        s1, sh = json.loads(r["s1_counts"]), json.loads(r["shuffled_counts"])
        assert len(s1) == len(sh) == 7 and sum(s1) > 0 and sum(sh) > 0
    # the shuffled scheme keeps each dataset's label mix
    for ds in E.DATASETS:
        rows = [r for r in train if r["dataset"] == ds]
        a = np.sum([json.loads(r["s1_counts"]) for r in rows], axis=0)
        b = np.sum([json.loads(r["shuffled_counts"]) for r in rows], axis=0)
        assert np.array_equal(a, b)


def test_manifest_rows_are_made_by_the_code():
    if not E.A4_MANIFEST.exists() or not E.SNOEK_ZIP.exists():
        pytest.skip("A4's manifest or the Snoek data is not on this machine")
    import pandas as pd

    import human_au_effects as hae

    a4 = pd.read_csv(E.A4_MANIFEST, dtype=str, keep_default_na=False).to_dict("records")
    frames, _ = hae.load_zip(E.SNOEK_ZIP)
    rows = E.train_rows(a4, frames)
    assert pd.read_csv(E.TRAIN_MANIFEST, keep_default_na=False, dtype=str).to_dict("records") == \
        pd.DataFrame(rows).astype(str).to_dict("records")


def test_planned_cells():
    ev = E.read_csv(E.EVAL_MANIFEST)
    for carrier, shards in (("photo", 2), ("avatar", 3)):
        cells = [c for s in range(shards) for c in E.planned_cells(ev, carrier, s, shards)]
        ids = {r["stim_id"] for r in ev if r["carrier"] == carrier}
        assert len(cells) == 6 * len(ids) and len({e25.cell_key(c) for c in cells}) == len(cells)


def test_readings():
    ok = {"difference": 0.2, "ci": [0.05, 0.3]}
    weak = {"difference": 0.05, "ci": [-0.1, 0.2]}
    paired = {"sensitivity": {"photo:basic_WC": ok, "avatar:basic_WC": ok, "photo:basic_EA": weak, "avatar:basic_EA": ok},
              "specificity": {"photo:basic_WC": ok, "avatar:basic_WC": weak}}
    out = E.e26_readings(paired)
    assert out["basic_WC"]["reading_1"].startswith("CEA registers cue use trained into a VLM")
    assert out["basic_EA"]["reading_1"].startswith("CEA registers trained cue use on the training carrier")
    assert out["basic_WC"]["reading_2"] == {"photo": "CEA tells which cues were trained, not only how much", "avatar": "not shown"}
    assert out["basic_WC"]["reading_3_transfer_ratio"] == pytest.approx(1.0)
