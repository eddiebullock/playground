"""cuealign reproduces the locked results it wraps.

Stage 1 against A3 (research/reproduction/face_input_validity_summary.json): the face-swap
difference, the actor sign-flip p, the actor bootstrap interval, Holm and the rule, exactly, from
the A3 cells. Stage 3 against A4 (results/a4/summary.json): raw and residual CEA from the A4
shards, and the decision on every locked A4 and A9 entry. Stage 2 against
research/reproduction/cfa_identifiability.json: the natural-clip cue spectra.

Model outputs are not in git; the tests that need them skip when they are absent.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cuealign import _frozen, cea, diagnostic, face_swap  # noqa: E402

A3_SUMMARY = ROOT / "research/reproduction/face_input_validity_summary.json"
A3_CELLS = ROOT / "results/face_input_validity/cells_{m}.jsonl"
A4_SUMMARY = ROOT / "results/a4/summary.json"
A9_SUMMARY = ROOT / "results/a9/summary.json"
A4_MANIFEST = ROOT / "results/a4/manifest.csv"
A4_HUMAN = ROOT / "research/reproduction/human_au_effects.json"
SPECTRA = ROOT / "research/reproduction/cfa_identifiability.json"
AU_CSV = ROOT / "research/reproduction/eu_au_measures.csv"

HAVE_A3 = all(A3_CELLS.with_name(A3_CELLS.name.format(m=m)).exists() for m in ("gemma4", "molmo2", "qwen3vl"))
HAVE_A4 = A4_MANIFEST.exists() and any((ROOT / "results/a4").glob("cells_*_0.jsonl"))


def read_rows(path):
    """A3's rule: rows are newline-terminated JSON; one unterminated final line is dropped."""
    lines = path.read_bytes().split(b"\n")
    tail = lines.pop()
    return [json.loads(line) for line in lines], int(bool(tail))


def correctness(rows):
    """Items by rotations, own face and swapped face, for items complete in both conditions."""
    cell = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        key = (r["condition"], r["trial_id"], r["rotation"])
        assert key not in cell, f"duplicate cell {key}"
        cell[key] = r
    rotations = sorted({k[2] for k in cell})
    complete = lambda c, t: all((c, t, k) in cell for k in rotations)  # noqa: E731
    ids = sorted(t for t in {k[1] for k in cell} if complete("real", t) and complete("mismatch", t))
    mat = {c: np.array([[cell[(c, t, k)]["correct"] for k in rotations] for t in ids], dtype=bool)
           for c in ("real", "mismatch")}
    actors = [cell[("real", t, rotations[0])]["actor"] for t in ids]
    return ids, mat["real"], mat["mismatch"], actors


# Stage 1


@pytest.mark.skipif(not HAVE_A3, reason="A3 cells not on disk")
def test_face_swap_reproduces_a3_exactly():
    locked = json.loads(A3_SUMMARY.read_text())
    models = list(locked)
    results = {}
    for m in models:
        rows, partial = read_rows(A3_CELLS.with_name(A3_CELLS.name.format(m=m)))
        assert partial == locked[m]["n_partial_lines_dropped"]
        ids, real, swapped, actors = correctness(rows)
        assert len(ids) == locked[m]["n_items"]
        res = face_swap.test(real, swapped, actors)
        assert res.accuracy_real == pytest.approx(locked[m]["accuracy_real"], abs=1e-12)
        assert res.accuracy_swapped == pytest.approx(locked[m]["accuracy_mismatch"], abs=1e-12)
        assert res.delta == pytest.approx(locked[m]["delta_real_minus_mismatch"], abs=1e-12)
        assert res.p_one_sided == locked[m]["p_delta_actor_sign_flip"]
        assert res.ci == pytest.approx(locked[m]["delta_ci_actor_bootstrap"], abs=1e-12)
        results[m] = res
    adjusted = face_swap.holm([results[m].p_one_sided for m in models])
    for m, p in zip(models, adjusted):
        assert p == pytest.approx(locked[m]["p_delta_holm"], abs=1e-15)
        assert face_swap.face_dependent(p, results[m].ci) is locked[m]["vision_dependent"]


def test_face_swap_on_a_face_blind_and_a_face_bound_observer():
    actors = [f"a{i % 10}" for i in range(40)]
    rng = np.random.default_rng(0)
    same = rng.random((40, 5)) < 0.4
    blind = face_swap.test(same, same, actors, n_perm=2000, n_boot=500)
    assert blind.delta == 0 and blind.p_one_sided == 1.0 and blind.ci == [0.0, 0.0]
    assert not face_swap.face_dependent(blind.p_one_sided, blind.ci)
    bound = face_swap.test(np.ones((40, 5), bool), np.zeros((40, 5), bool), actors, n_perm=2000, n_boot=500)
    assert bound.delta == 1 and bound.ci == [1.0, 1.0] and bound.p_one_sided < 0.01
    assert bound.n_items == 40 and bound.n_actors == 10


def test_face_swap_rejects_unequal_designs():
    with pytest.raises(ValueError):
        face_swap.item_differences(np.ones((4, 5)), np.ones((4, 4)))
    with pytest.raises(ValueError):
        face_swap.test(np.ones((4, 5)), np.ones((4, 5)), ["a", "b"])


# Stage 3


def locked_entries():
    a4 = json.loads(A4_SUMMARY.read_text())
    a9 = json.loads(A9_SUMMARY.read_text())
    out = [(f"A4 {ds} {m}", e) for ds, by_model in a4["datasets"].items() for m, e in by_model.items()]
    out += [(f"A9 {m}", e) for m, e in a9["models"].items()]
    return out


def test_decide_reproduces_every_locked_decision():
    entries = locked_entries()
    assert len(entries) == 10
    for name, e in entries:
        r = e["residual"]
        got = cea.decide(e["gates"], e["p_signal"], e["p_holm"], r["cfa"], r["ci"], r["r_s"])
        assert got == e["decision"], name


def test_decide_reports_both_conditions_as_inconclusive():
    gates = {"g": True}
    # point estimate above its own interval's upper end: frozen rule says Aligned, the ruling Inconclusive
    an, _ = _frozen.a4()
    assert an.decide(gates, 0.001, 0.001, 0.35, (0.10, 0.25), 0.9) == "Aligned"
    assert cea.decide(gates, 0.001, 0.001, 0.35, (0.10, 0.25), 0.9) == "Inconclusive"
    assert cea.decide(gates, 0.001, 0.001, 0.35, (0.31, 0.40), 0.9) == "Aligned"
    assert cea.decide(gates, 0.001, 0.5, 0.05, (-0.02, 0.12), 0.9) == "Not aligned"


def test_decide_needs_every_gate_and_a_signal():
    args = (0.001, 0.001, 0.35, (0.31, 0.40), 0.9)
    assert cea.decide({}, *args) == "Inconclusive"
    assert cea.decide({"a": True, "b": None}, *args) == "Inconclusive"
    assert cea.decide({"a": True, "b": False}, *args) == "Inconclusive"
    assert cea.decide({"a": True}, 0.2, *args[1:]) == "Inconclusive"
    # a noisy matrix cannot earn a null: no reliability, no Not aligned
    assert cea.decide({"a": True}, 0.001, 0.5, 0.05, (-0.02, 0.12), 0.0) == "Inconclusive"


@pytest.mark.skipif(not HAVE_A4, reason="A4 shards not on disk")
def test_cea_point_estimates_reproduce_a4():
    import pandas as pd

    an, d = _frozen.a4()
    locked = json.loads(A4_SUMMARY.read_text())
    assert locked["design_sha256"].startswith(_frozen.A4_DESIGN_PREFIX)
    manifest = pd.read_csv(A4_MANIFEST).to_dict("records")
    store = json.loads(A4_HUMAN.read_text())
    for m in d.MODELS:
        cells = an.read_shards(an.shard_files(ROOT / "results/a4", m), d.design_hash())
        for dataset in d.DATASETS:
            human, lam = an.human_matrix(store, dataset)
            responses = an.stimulus_responses(cells, d.TASK_OF[dataset])
            kept = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset and r["stim_id"] in responses]
            ids, X_au, gender = an.design(kept)
            tau = cea.effect_matrix(np.vstack([responses[s] for s in ids]), X_au, gender, lam)
            entry = locked["datasets"][dataset][m]
            # the summary stores tau to four decimals; the CEA values are stored unrounded
            assert np.abs(tau - np.asarray(entry["tau"])).max() <= 5e-5 + 1e-12, (dataset, m)
            assert cea.cea(tau, human) == pytest.approx(entry["raw"]["cfa"], abs=1e-9)
            assert cea.residual_cea(tau, human) == pytest.approx(entry["residual"]["cfa"], abs=1e-9)


@pytest.mark.skipif(not (HAVE_A4 and os.environ.get("CUEALIGN_SLOW")), reason="set CUEALIGN_SLOW=1; needs A4 shards; about 45 s")
def test_estimate_reproduces_the_locked_inference_exactly():
    """The frozen call, through cuealign: p values, intervals, null quantiles and R_S, to the bit.

    Run with single-threaded BLAS (OMP_NUM_THREADS=1 and the like), as the frozen run was.
    """
    import pandas as pd

    an, d = _frozen.a4()
    dataset, m = "conversational_EA", "qwen3vl"
    locked = json.loads(A4_SUMMARY.read_text())["datasets"][dataset][m]
    manifest = pd.read_csv(A4_MANIFEST).to_dict("records")
    human, lam = an.human_matrix(json.loads(A4_HUMAN.read_text()), dataset)
    cells = an.read_shards(an.shard_files(ROOT / "results/a4", m), d.design_hash())
    responses = an.stimulus_responses(cells, d.TASK_OF[dataset])
    kept = [r for r in manifest if r["set"] == "main" and r["dataset"] == dataset and r["stim_id"] in responses]
    ids, X_au, gender = an.design(kept)
    out = cea.estimate(np.vstack([responses[s] for s in ids]), X_au, gender, lam, human)
    assert out["p_signal"] == locked["p_signal"]
    for name in ("raw", "residual"):
        for key in ("cfa", "p_cue", "null_q95", "ci", "r_s"):
            assert np.array_equal(np.asarray(out[name][key], float), np.asarray(locked[name][key], float)), (name, key)


def test_residual_removes_a_single_shared_profile():
    rng = np.random.default_rng(1)
    profile = rng.normal(size=6)
    profile -= profile.mean()
    tau = np.outer(profile, rng.uniform(0.2, 2.0, size=25))
    assert np.abs(cea.residual(tau)).max() < 1e-12
    other = rng.normal(size=(6, 25))
    other -= other.mean(axis=0)
    assert cea.cea(tau + other, tau + other) == pytest.approx(1.0)


def test_constants_are_the_frozen_ones():
    c = cea.constants()
    assert (c["alpha"], c["bound"]) == (0.05, 0.30)
    assert (c["cue_permutations"], c["signal_permutations"], c["bootstrap_draws"], c["split_half_splits"]) == (9999, 999, 2000, 20)
    assert len(cea.au_columns()) == 33 and len(cea.families()) == 25


# Stage 2


def test_cue_spectrum_reproduces_the_locked_natural_clip_spectra():
    import same_clip_cue_analysis as scc  # research/scripts, on the path once cuealign is imported

    locked = json.loads(SPECTRA.read_text())["eu_emotion_natural_clips"]
    for detector, want in locked.items():
        table = scc.load_cues(AU_CSV, detector=detector, frame_set="all")
        got = diagnostic.cue_spectrum(table)
        assert got == want, detector
        assert diagnostic.bound_factor(got) == pytest.approx(want["invisibility_factor_1_over_lambda_min"], abs=0.05)


def test_frozen_files_fail_to_load_when_edited(tmp_path, monkeypatch):
    fake = tmp_path / "research" / "scripts" / "analyse_rotation.py"
    fake.parent.mkdir(parents=True)
    fake.write_text((ROOT / "research/scripts/analyse_rotation.py").read_text() + "\n# edited\n")
    monkeypatch.setattr(_frozen, "ROOT", tmp_path)
    with pytest.raises(RuntimeError):
        _frozen.check(fake)
