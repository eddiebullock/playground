"""cuealign.hf_runner: scoring arithmetic on a model with known logits, and an end-to-end run.

The end-to-end test needs a small image-text-to-text checkpoint in a local folder, named by the
environment variable CUEALIGN_TINY_VLM; it skips otherwise. Images are random noise, not faces.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cuealign import hf_runner  # noqa: E402

VOCAB = 12
WORDS = {"EMOTION:": [3, 4], " Happy": [5], " Very sad": [6, 7], " Very happy": [6, 8], " None of the above": [9, 10, 11]}


class Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=list(WORDS[text]))


class Model(torch.nn.Module):
    """Logits at each position depend only on that position's token: row W[token]."""

    def __init__(self):
        super().__init__()
        self.W = torch.randn(VOCAB, VOCAB, generator=torch.Generator().manual_seed(0))

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        assert attention_mask is not None and attention_mask.shape == input_ids.shape
        return SimpleNamespace(logits=self.W[input_ids])


def handle():
    return hf_runner.Handle(Model(), None, Tokenizer(), "cpu", torch.float32, WORDS["EMOTION:"])


def test_prefill_is_the_study_prefill():
    from scripts import run_stimulus_interventions as rsi

    assert hf_runner.PREFILL == rsi.MCQ_PREFILL


def test_joint_logprobs_follow_the_chain_rule():
    h = handle()
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    options = ["Happy", "Very sad", "Very happy", "None of the above"]
    got = hf_runner.score_options(h, inputs, options)
    lp = torch.log_softmax(h.model.W, dim=-1).numpy()
    want = [lp[4, 5], lp[4, 6] + lp[6, 7], lp[4, 6] + lp[6, 8], lp[4, 9] + lp[9, 10] + lp[10, 11]]
    assert np.allclose(got, want, atol=1e-6)
    # one forward per distinct prefix: (), (6,), (9,), (9, 10)
    assert h.forwards == 4


def test_unique_argmax_and_softmax():
    assert hf_runner.unique_argmax([0.1, 0.3, 0.2]) == 1
    assert hf_runner.unique_argmax([0.3, 0.3, 0.2]) is None
    p = hf_runner.softmax([-1.0, -2.0, -3.0])
    assert p.sum() == pytest.approx(1.0) and p[0] > p[1] > p[2]


def test_loader_refuses_repository_code(tmp_path):
    (tmp_path / "modeling_custom.py").write_text("raise SystemExit('should never run')\n")
    with pytest.raises(RuntimeError):
        hf_runner.load(tmp_path)


TINY = os.environ.get("CUEALIGN_TINY_VLM")


@pytest.mark.skipif(not TINY, reason="set CUEALIGN_TINY_VLM to a local tiny VLM folder")
def test_end_to_end_on_a_tiny_model(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    items = []
    for i, label in enumerate(("Happy", "Sad")):
        path = tmp_path / f"noise_{i}.png"
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(path)
        items.append({"item_id": f"noise_{i}", "image": str(path), "label": label,
                      "options": [label, "Angry", "Afraid", "Surprised", "Disgusted" if label == "Happy" else "Happy",
                                  "None of the above"]})
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    out = tmp_path / "cells.jsonl"
    meta = hf_runner.run(Path(TINY), tmp_path / "items.jsonl", out, rotations=range(5), dtype="float32", device="cpu")
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert meta["n_items_ok"] == 2 and len(rows) == 10 and all(r["status"] == "ok" for r in rows)
    for r in rows:
        assert len(r["options"]) == 6 and r["options"][-1] == "None of the above"
        assert sum(r["p_options"]) == pytest.approx(1.0)
        assert r["p_target"] == pytest.approx(r["p_options"][r["options"].index(r["label"])])
    # each named label sits in each named position once over the five rotations
    for item in items:
        positions = sorted(r["options"].index(item["label"]) for r in rows if r["item_id"] == item["item_id"])
        assert positions == [0, 1, 2, 3, 4]
    assert json.loads(out.with_suffix(".meta.json").read_text())["folder_sha256"]
