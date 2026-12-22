"""Tests for the exploratory E12 to E15 of the ICML version (DECISIONS 2026-12-22, row 113)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research/scripts/icml_exploratory_e12_e15.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load("icml_exploratory_e12_e15_under_test", SCRIPT)


def _remove_common(B):
    m = B.mean(axis=1)
    n = np.linalg.norm(m)
    if n == 0:
        return B.copy()
    u = m / n
    return B - np.outer(u, u @ B)


def _cosine(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _classic_prototype():
    from scripts import a4_analyse as an

    labels = ["anger", "disgust", "fear", "happy", "sadness", "surprise", "other"]
    return _load("e8_e11_for_e12_test", ROOT / "research/scripts/icml_exploratory_e8_e11.py").prototype_matrix(
        labels, an.FAMILIES, an.hae.CLASSIC)


# ---------------------------------------------------------------- E12: the prototype projection


def test_prototype_projection_removes_exactly_the_prototype_component():
    rng = np.random.default_rng(0)
    proto = _classic_prototype()
    p = ex.prototype_unit(proto, _remove_common)
    assert np.linalg.norm(p) == pytest.approx(1.0)
    for _ in range(50):
        A = rng.normal(size=proto.shape)
        r = _remove_common(A)
        out = ex.remove_prototype(A, p, _remove_common)
        coef = float(np.sum(r * p))
        assert abs(float(np.sum(out * p))) < 1e-12  # nothing left along p
        assert np.allclose(out + coef * p, r, atol=1e-12)  # only the component along p went
        assert np.sum(out**2) == pytest.approx(np.sum(r**2) - coef**2, abs=1e-10)
    assert np.linalg.norm(ex.remove_prototype(proto, p, _remove_common)) < 1e-12
    assert np.linalg.norm(ex.remove_prototype(3.0 * proto, p, _remove_common)) < 1e-12


def test_prototype_removed_cea_is_low_when_two_matrices_share_only_the_prototype():
    rng = np.random.default_rng(1)
    proto = _classic_prototype()
    p = ex.prototype_unit(proto, _remove_common)
    M = 4 * proto + 0.3 * rng.normal(size=proto.shape)
    H = 4 * proto + 0.3 * rng.normal(size=proto.shape)
    shared = rng.normal(size=proto.shape)
    assert ex.residual_cea(M, H, _remove_common, _cosine) > 0.9
    assert abs(ex.prototype_removed_cea(M, H, p, _remove_common, _cosine)) < 0.4
    # a pattern shared beyond the prototype survives the removal
    assert ex.prototype_removed_cea(M + 2 * shared, H + 2 * shared, p, _remove_common, _cosine) > 0.8


def test_prototype_unit_refuses_a_flat_prototype():
    with pytest.raises(ValueError):
        ex.prototype_unit(np.zeros((7, 25)), _remove_common)


def test_e12_reading_at_its_threshold():
    assert ex.e12_reading("Aligned", 0.10) == "largely the prototype pattern"
    assert ex.e12_reading("Aligned", -0.2) == "largely the prototype pattern"
    assert ex.e12_reading("Aligned", 0.10 + 1e-9) is None
    for decision in ("Not aligned", "Inconclusive"):
        assert ex.e12_reading(decision, 0.0) is None


# ---------------------------------------------------------------- E13: cross-group bookkeeping


def test_cross_group_grid_pairs_each_render_set_with_each_human_matrix():
    rng = np.random.default_rng(2)
    h_wc, h_ea = rng.normal(size=(5, 25)), rng.normal(size=(5, 25))
    # a model that answers the WC renders as EA observers do, and the EA renders as WC observers do
    grid = ex.cross_group_grid(2 * h_ea, 0.5 * h_wc, h_wc, h_ea, _remove_common, _cosine)
    assert grid["wc_renders_vs_ea_human"] == pytest.approx(1.0)
    assert grid["ea_renders_vs_wc_human"] == pytest.approx(1.0)
    human_pair = ex.residual_cea(h_wc, h_ea, _remove_common, _cosine)
    assert grid["wc_renders_vs_wc_human"] == pytest.approx(human_pair)
    assert grid["ea_renders_vs_ea_human"] == pytest.approx(human_pair)
    assert grid["wc_renders_vs_ea_renders"] == pytest.approx(human_pair)


def _grid(wc_wc, wc_ea, ea_wc, ea_ea):
    return {"wc_renders_vs_wc_human": wc_wc, "wc_renders_vs_ea_human": wc_ea,
            "ea_renders_vs_wc_human": ea_wc, "ea_renders_vs_ea_human": ea_ea, "wc_renders_vs_ea_renders": 0.5}


def test_e13_reading_at_its_thresholds():
    # follows the human target: the WC human matrix low, the EA human matrix high, whatever the renders
    assert ex.e13_reading(_grid(0.02, 0.30, 0.0999, 0.37)) == "follows the human target"
    assert ex.e13_reading(_grid(0.02, 0.30, 0.10, 0.37)) == "not resolved"  # .10 is not below .10
    assert ex.e13_reading(_grid(0.02, 0.2999, 0.05, 0.37)) == "not resolved"  # below .30
    # follows the avatar set: the WC renders low, the EA renders high, whatever the human matrix
    assert ex.e13_reading(_grid(0.02, 0.0999, 0.30, 0.37)) == "follows the avatar set"
    assert ex.e13_reading(_grid(0.02, 0.10, 0.30, 0.37)) == "not resolved"
    # the locked Gemma 4 pattern alone (WC low, EA high, nothing crossed) resolves nothing
    assert ex.e13_reading(_grid(0.025, 0.2, 0.2, 0.369)) == "not resolved"


# ---------------------------------------------------------------- E14: observer intervals (cheap synthetic draws)


def _linear_fit(P, X, gender, lam):
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), P, rcond=None)[0]
    return beta[1:].T  # options by cues


def _synthetic(rng, n=60, k=4, options=3, subjects=6, spread=0.5):
    X = rng.normal(size=(n, k))
    B = rng.normal(size=(options, k))
    P = X @ B.T + 0.5 * rng.normal(size=(n, options))
    tau = _linear_fit(P, X, None, 0.0)
    mats = B[None] + spread * rng.normal(size=(subjects, options, k))
    return P, X, np.zeros(n), tau, mats


def _intervals(P, X, g, tau, human, mats, strata, fit=_linear_fit, draws=40, seed=42):
    return ex.observer_intervals(P, X, g, 0.0, tau, human, mats, strata, fit=fit, remove_common=_remove_common,
                                 cosine=_cosine, draws=draws, seed=seed)


def test_identical_subjects_leave_only_the_stimulus_interval():
    rng = np.random.default_rng(3)
    P, X, g, tau, mats = _synthetic(rng)
    same = np.stack([mats[0]] * 6)
    out = _intervals(P, X, g, tau, mats[0], same, ["single"] * 6)
    point = ex.residual_cea(tau, mats[0], _remove_common, _cosine)
    assert out["subjects_only"] == pytest.approx([point, point])
    assert out["joint"] == pytest.approx(out["stimuli_only"], abs=1e-12)  # the joint draws share the stimulus draws
    assert out["stimuli_only"][0] < out["stimuli_only"][1]


def test_a_fit_that_ignores_the_stimuli_leaves_only_the_subject_interval():
    rng = np.random.default_rng(4)
    P, X, g, tau, mats = _synthetic(rng)
    human = mats.mean(axis=0)
    out = _intervals(P, X, g, tau, human, mats, ["single"] * 6, fit=lambda *a: tau)
    point = ex.residual_cea(tau, human, _remove_common, _cosine)
    assert out["stimuli_only"] == pytest.approx([point, point])
    assert out["joint"] == pytest.approx(out["subjects_only"], abs=1e-12)  # and the subject draws
    assert out["subjects_only"][0] < out["subjects_only"][1]


def test_observer_intervals_are_seeded_and_the_joint_one_is_not_narrower():
    rng = np.random.default_rng(5)
    P, X, g, tau, mats = _synthetic(rng, spread=1.0)
    human = mats.mean(axis=0)
    a = _intervals(P, X, g, tau, human, mats, ["single"] * 6, draws=200)
    b = _intervals(P, X, g, tau, human, mats, ["single"] * 6, draws=200)
    assert a == b and a["draws"] == 200
    assert a != _intervals(P, X, g, tau, human, mats, ["single"] * 6, draws=200, seed=7)
    width = {k: a[k][1] - a[k][0] for k in ("joint", "subjects_only", "stimuli_only")}
    assert width["joint"] >= 0.9 * max(width["subjects_only"], width["stimuli_only"])


def test_subjects_are_resampled_within_their_stimulus_set():
    rng = np.random.default_rng(6)
    strata = np.array(["A"] * 2 + ["B"] * 5)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(200):
        idx = ex.resample_subjects(rng, groups)
        assert len(idx) == 7
        assert (strata[idx] == "A").sum() == 2 and (strata[idx] == "B").sum() == 5


def test_e14_reading_at_its_thresholds():
    assert ex.e14_reading("Aligned", [0.31, 0.5]) == {"lower_above_0": True, "lower_above_bound": True}
    assert ex.e14_reading("Aligned", [0.30, 0.5]) == {"lower_above_0": True, "lower_above_bound": False}
    assert ex.e14_reading("Aligned", [0.0, 0.5]) == {"lower_above_0": False, "lower_above_bound": False}
    assert ex.e14_reading("Not aligned", [0.31, 0.5]) is None
    assert ex.e14_reading("Inconclusive", [0.31, 0.5]) is None


# ---------------------------------------------------------------- E15: arithmetic and reading


def test_full_correction_arithmetic():
    out = ex.full_correction(0.2689, 0.9729, 0.9622**2)
    assert out["frozen_upper_over_sqrt_r_s"] == pytest.approx(0.2689 / np.sqrt(0.9729))
    assert out["upper_over_sqrt_r_s_r_h"] == pytest.approx(0.2689 / (np.sqrt(0.9729) * 0.9622))
    same = ex.full_correction(0.2, 0.81, 1.0)
    assert same["frozen_upper_over_sqrt_r_s"] == same["upper_over_sqrt_r_s_r_h"] == pytest.approx(0.2 / 0.9)
    assert ex.full_correction(0.2, 0.81, None)["upper_over_sqrt_r_s_r_h"] is None
    assert ex.full_correction(0.2, 0.0, 0.9) == {"frozen_upper_over_sqrt_r_s": None, "upper_over_sqrt_r_s_r_h": None}


def test_human_reliability_is_the_squared_residual_ceiling():
    out = ex.human_reliability_from_ceiling({"ceiling_residual": 0.9701, "split_half_r_residual": 0.8889}, "src")
    assert out["r_h"] == pytest.approx(0.9701**2) and out["source"] == "src"
    assert ex.human_reliability_from_ceiling({}, "src") == {"ceiling_residual": None, "r_h": None,
                                                            "source": "not available"}


def test_e15_reading_at_its_threshold():
    assert ex.e15_reading("Not aligned", 0.2999) == "holds with human reliability"
    assert ex.e15_reading("Not aligned", 0.30) == "depends on omitting human reliability"
    assert ex.e15_reading("Not aligned", None) == "not available"
    for decision in ("Aligned", "Inconclusive"):
        assert ex.e15_reading(decision, 0.05) is None


# ---------------------------------------------------------------- the written outputs, from the locked inputs

OUTPUTS = ROOT / "research/reproduction"
SUMMARIES = (ROOT / "results/a4/summary.json").exists() and (ROOT / "results/a9/summary.json").exists()
A4_CELLS = any((ROOT / "results/a4").glob("cells_gemma4_*.jsonl")) and (ROOT / "results/a4/manifest.csv").exists()
A9_CELLS = any((ROOT / "results/a9").glob("cells_gemma4_*.jsonl")) and (ROOT / "results/a9/manifest.csv").exists()
SNOEK = (ROOT / "data/external/snoek_au/au_emotion_data.zip").exists()
# E15 also reads the two locked ceiling records and checks A9's against its pin in A9's design
E15_INPUTS = SUMMARIES and all((ROOT / p).exists() for p in (
    "research/reproduction/a4_human_ceiling.json", "research/reproduction/a9_human_ceiling.json",
    "scripts/a9_design.py", "research/PREREG_A9_DRAFT.md"))


def _same(a, b, where=""):
    """Equal structure, equal strings, booleans and hashes, and numbers equal to 1e-9: the outputs are written by the
    project environment, and a test may run under another numpy whose fits differ in the last digits."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), where
        for k in a:
            _same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or (isinstance(b, float) and not isinstance(a, bool)):
        assert not isinstance(b, bool) and (a == pytest.approx(b, rel=0, abs=1e-9) or (a != a and b != b)), where
    else:
        assert a == b, where


def _rebuilds(run, name, tmp_path):
    written = json.loads((OUTPUTS / name).read_text())
    out = run(tmp_path / name)
    _same(json.loads(Path(out["path"]).read_text()), written, name)
    return written


@pytest.mark.skipif(not (E15_INPUTS and (OUTPUTS / "icml_e15_full_correction.json").exists()),
                    reason="locked summaries, ceiling records, A9's design or the E15 output not on disk")
def test_e15_output_rebuilds_and_reads_every_not_aligned_decision(tmp_path):
    d = _rebuilds(ex.run_e15, "icml_e15_full_correction.json", tmp_path)
    assert d["exploratory"] is True and d["reproduces_every_locked_decision_at_frozen_bound"]
    assert len(d["cells"]) == 10
    for c in d["cells"]:
        if c["locked_decision"] == "Not aligned":
            assert c["frozen_upper_over_sqrt_r_s"] < ex.BOUND
            assert c["reading"] in ("holds with human reliability", "depends on omitting human reliability")
        else:
            assert c["reading"] is None


@pytest.mark.skipif(not (SUMMARIES and A4_CELLS and A9_CELLS and (OUTPUTS / "icml_e12_prototype.json").exists()),
                    reason="locked A4 and A9 cells or the E12 output not on disk")
def test_e12_output_rebuilds_from_the_locked_cells(tmp_path):
    d = _rebuilds(ex.run_e12, "icml_e12_prototype.json", tmp_path)
    for block in d["datasets"].values():
        for entry in block["models"].values():
            assert entry["rebuilt_gap"] <= ex.CEA_TOLERANCE
            assert entry["reading"] == ex.e12_reading(entry["locked_decision"], entry["prototype_removed_cea"])
    assert all(c["gap"] <= ex.PROTOTYPE_CHECK_TOLERANCE for c in d["prototype_check_against_e11"].values())


@pytest.mark.skipif(not (SUMMARIES and A4_CELLS and (OUTPUTS / "icml_e13_cross_group.json").exists()),
                    reason="locked A4 cells or the E13 output not on disk")
def test_e13_output_rebuilds_from_the_locked_cells(tmp_path):
    d = _rebuilds(ex.run_e13, "icml_e13_cross_group.json", tmp_path)
    gemma = d["tasks"]["conversational"]["models"]["gemma4"]
    assert d["reading"]["outcome"] == ex.e13_reading(gemma)
    for task in d["tasks"].values():
        for entry in task["models"].values():
            assert entry["wc_renders_vs_wc_human"] == pytest.approx(entry["locked"]["wc_renders_vs_wc_human"], abs=1e-9)
            assert entry["ea_renders_vs_ea_human"] == pytest.approx(entry["locked"]["ea_renders_vs_ea_human"], abs=1e-9)


@pytest.mark.skipif(not (OUTPUTS / "icml_e14_observer_intervals.json").exists(), reason="E14 output not built")
def test_e14_output_was_made_by_this_script_with_its_checks_passed():
    """E14 takes about half an hour, so its output is checked rather than rebuilt here; rebuild it with
    `python research/scripts/icml_exploratory_e12_e15.py e14`."""
    d = json.loads((OUTPUTS / "icml_e14_observer_intervals.json").read_text())
    assert d["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    for rel, digest in d["input_sha256"].items():
        if (ROOT / rel).exists():
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    assert d["draws"] == ex.E14_DRAWS == 2000 and d["seed"] == 42
    assert len(d["datasets"]) == 4
    for dataset, block in d["datasets"].items():
        assert block["max_gap_to_locked_human_matrix"] <= ex.HUMAN_MATRIX_TOLERANCE, dataset
        for entry in block["models"].values():
            assert entry["rebuilt_gap"] <= ex.CEA_TOLERANCE
            for key in ("joint_ci", "subjects_only_ci", "stimuli_only_ci"):
                assert entry[key][0] <= entry[key][1]
            assert entry["reading"] == ex.e14_reading(entry["locked_decision"], entry["joint_ci"])


@pytest.mark.skipif(not (SUMMARIES and A4_CELLS and SNOEK), reason="locked A4 cells or the Snoek data not on disk")
def test_e14_runs_end_to_end_on_one_dataset_with_few_draws(tmp_path):
    out = ex.run_e14(tmp_path / "e14.json", draws=5, datasets=["conversational_EA"])
    block = out["datasets"]["conversational_EA"]
    assert block["max_gap_to_locked_human_matrix"] <= ex.HUMAN_MATRIX_TOLERANCE
    assert set(block["models"]) == set(ex.STAGE3_MODELS)
