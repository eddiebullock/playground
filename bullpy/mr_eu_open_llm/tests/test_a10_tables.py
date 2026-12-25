"""The ICML draft's A10 tables (research/paper/icml2027/make_a10_tables.py).

No A10 output exists, so the summaries here are built with A10's own analysis functions on
made-up numbers, which keeps the tables' keys in step with what the analysis writes. Nothing is
compiled; the checks are on the LaTeX text.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "research" / "scripts", ROOT / "research" / "paper" / "icml2027"):
    sys.path.insert(0, str(p))

import make_a10_tables as mat  # noqa: E402
from scripts import a10_analyse as aa  # noqa: E402
from scripts import a10_design as a10  # noqa: E402

OK = {"stage_a": True, "v1_detector": True, "v2_image_dependence": True, "v3_config_carries": True, "v4_domain": True}


def entry(p_cue, cfa, ci, r_s=0.9, p_signal=0.001):
    return {"p_signal": p_signal, "lost_ok": True, "residual": {"p_cue": p_cue, "cfa": cfa, "ci": list(ci), "r_s": r_s}}


def summaries():
    stage_b = {"qwen3vl_2b": entry(0.001, 0.41, (0.33, 0.47)), "gemma4_e2b": entry(0.2, 0.05, (-0.1, 0.12)),
               "pixtral_12b": entry(0.001, 0.35, (0.05, 0.25))}
    aa.apply_a10_rule(stage_b, {m: dict(OK) for m in stage_b}, "residual")
    locked = {"gemma4": dict(entry(0.001, 0.39, (0.37, 0.40)), gates=dict(OK, g2_g4=True)),
              "qwen3vl": dict(entry(0.01, 0.26, (0.22, 0.30)), gates=dict(OK, g2_g4=True)),
              "molmo2": dict(entry(0.03, 0.20, (0.10, 0.28)), gates=dict(OK, g2_g4=False))}
    for e in locked.values():
        e["gates"].pop("stage_a")
    molmo = aa.rule_reading(locked, "molmo2", "residual")
    import pandas as pd

    manifest = pd.read_csv(ROOT / "results/a10/prototypes/manifest.csv").to_dict("records")
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    P = {}
    for r in manifest:
        p = np.full(len(options), 0.1)
        p[options.index(r["target"])] = 0.4
        P[r["stim_id"]] = p
    readings = {m: aa.prototype_reading(P, manifest) for m in ("gemma4", "qwen3vl_2b")}
    adjusted = aa.holm_fixed({m: readings[m]["p_binomial"] for m in readings}, (*a10.LOCKED_MODELS, *a10.PANEL_MODELS))
    for m, e in readings.items():
        e["p_holm"] = adjusted[m]
        e["reads_prototypes"] = e["p_holm"] < 0.05 and e["emotions_read"] >= 4
    classifier = dict(aa.prototype_reading(P, manifest), note="an anchor, outside the Holm family; its p is unadjusted")
    table = {f"m{i}": {k: float(i * (j + 1)) for j, k in enumerate(a10.CROSS_MODEL["answer_measures"])} for i in range(8)}
    for i, row in enumerate(table.values()):
        row.update(basic_WC_residual_cea=0.1 * i, basic_EA_residual_cea=0.2 - 0.01 * i)
    correlations = {ds: {m: aa.across_models(table, m, f"{ds}_residual_cea", 200, 1) for m in a10.CROSS_MODEL["answer_measures"]}
                    for ds in a10.CROSS_MODEL["cea"]}
    a3_entry = {"accuracy_real": 0.41, "accuracy_mismatch": 0.12, "delta_real_minus_mismatch": 0.29,
                "delta_ci_actor_bootstrap": [0.22, 0.35], "p_delta_holm": 0.0005, "stage_a_pass": True}
    est = {"cfa": 0.31, "ci": [0.25, 0.36], "r_s": 0.8, "p_cue": 0.001}
    return {
        "stage_a": {"models": {"qwen3vl_2b": a3_entry, "gemma4_e2b": dict(a3_entry, stage_a_pass=False)},
                    "not_complete": ["qwen3vl_4b", "pixtral_12b", "internvl35_8b"]},
        "stage_b_a4": {"datasets": {"basic_WC": stage_b}, "not_complete": ["qwen3vl_4b", "internvl35_8b"]},
        "molmo2_a4": {"consistency": {"pass": True, "n_differences": 0},
                      "molmo2": {"basic_WC": {"decision": "Descriptive", "rule_reading_descriptive": molmo}}},
        "molmo2_a9": {"consistency": {"pass": False, "n_differences": 3}},
        "prototypes": {"models": readings, "classifier": classifier},
        "classifier": {"datasets": {"basic_WC": {"soft": {"residual": est}, "hard": {"residual": est}, "share_lost": 0.01}}},
        "wording": {"wordings": {w: {"gemma4": {"delta": 0.2, "ci": [0.1, 0.3], "p_sign_flip": 0.001, "p_holm": 0.003,
                                                 "face_dependent": True, "locked_a3": {"delta": 0.216, "face_dependent": True}}}
                                 for w in ("W1", "W2")}, "robust_to_wording": None},
        "cross_model": {"correlations": correlations},
    }


def test_no_summary_gives_an_empty_appendix_and_the_committed_file(tmp_path):
    text = mat.render({})
    assert text.endswith("\\newcommand{\\AtenAppendix}{%\n}\n") and "\\section" not in text
    assert "\\newcommand{\\Aten" not in text.replace("\\newcommand{\\AtenAppendix}", "")  # no main-text number yet
    assert mat.load(tmp_path) == {}
    # the committed file is what the committed summaries give (none before the freeze; A10.7's first, 2026-12-22)
    assert (ROOT / "research/paper/icml2027/latex/tables_a10.tex").read_text(encoding="utf-8") == mat.render(mat.load())


def test_the_main_text_numbers_come_from_the_summaries():
    s = summaries()
    est = lambda cfa: {"soft": {"residual": {"cfa": cfa}}, "hard": {"residual": {"cfa": cfa}}, "share_lost": 0.0}  # noqa: E731
    s["classifier"]["datasets"] = {"basic_WC": est(0.146), "basic_EA": est(0.244), "liu_WC": est(0.357)}
    locked = {"gemma4": {"basic_WC": 0.386, "basic_EA": 0.516, "liu_WC": 0.483}}
    text = "\n".join(mat.macros(s, locked))
    assert "\\newcommand{\\AtenClassifierCEA}{0.15 (basic WC), 0.24 (basic EA) and 0.36 (the second sample)}" in text
    assert "\\newcommand{\\AtenClassifierBelowGemma}{all three}" in text
    assert "\\newcommand{\\AtenClassifierBelowBound}{two of three}" in text
    locked["gemma4"]["liu_WC"] = 0.30
    assert "\\newcommand{\\AtenClassifierBelowGemma}{two of three}" in "\n".join(mat.macros(s, locked))
    assert mat.macros({}) == []
    # A10.6: which models read the prototypes, their accuracy range, and the classifier's count
    proto = "\n".join(mat.macros({"prototypes": s["prototypes"]}))
    assert "\\newcommand{\\AtenProtoRead}{two of eight}" in proto
    assert "\\newcommand{\\AtenProtoReaders}{Gemma~4 and Qwen3-VL-2B}" in proto
    assert "\\newcommand{\\AtenProtoAccuracy}{1.00 to 1.00}" in proto
    assert "\\newcommand{\\AtenProtoClassifier}{48 of 48}" in proto
    s["prototypes"]["models"]["qwen3vl_2b"]["reads_prototypes"] = False
    s["prototypes"]["models"]["qwen3vl_2b"]["accuracy"] = 0.25
    proto = "\n".join(mat.macros({"prototypes": s["prototypes"]}))
    assert "{\\AtenProtoRead}{one of eight}" in proto and "{\\AtenProtoReaders}{Gemma~4}" in proto
    assert "{\\AtenProtoAccuracy}{0.25 to 1.00}" in proto
    # the locked values are read from the locked summaries
    real = mat.locked_residual("gemma4")
    assert set(real) == {"basic_WC", "basic_EA", "liu_WC"} and abs(real["basic_EA"] - 0.5163) < 1e-4


def test_the_other_parts_main_text_numbers_were_fixed_before_their_results():
    s = summaries()
    text = "\n".join(mat.macros({k: s[k] for k in ("stage_a", "stage_b_a4", "molmo2_a4", "molmo2_a9", "wording")}))
    # Stage A: passes out of the five panel models; delta over the models with results
    assert "{\\AtenStageAPass}{one of five}" in text and "{\\AtenStageAPassed}{Qwen3-VL-2B}" in text
    assert "{\\AtenStageADelta}{0.29 to 0.29}" in text
    # Stage B: each outcome counted over every model and dataset entry
    outcomes = [e["outcome"] for e in s["stage_b_a4"]["datasets"]["basic_WC"].values()]
    assert "{\\AtenStageBCells}{3}" in text
    for name, outcome in (("Aligned", "Aligned"), ("NotAligned", "Not aligned"), ("Inconclusive", "Inconclusive")):
        assert f"{{\\AtenStageB{name}}}{{{mat.word(outcomes.count(outcome))}}}" in text
    assert "{\\AtenStageBAlignedModels}{Qwen3-VL-2B}" in text and outcomes.count("Aligned") == 1
    assert "{\\AtenStageBAlignedOf}{one of five}" in text and "{\\AtenStageBConversationalAligned}{none}" in text
    # Molmo2: only from a rerun that reproduced the locked entries (A9's failed here, so only A4's is read)
    reading = s["molmo2_a4"]["molmo2"]["basic_WC"]["rule_reading_descriptive"]
    assert f"{{\\AtenMolmoReadings}}{{{mat.READING[reading['outcome']]} on basic WC}}" in text
    assert "{\\AtenMolmoLocked}{not all}" in text  # A9's rerun failed its check here
    assert "{\\AtenWordingDelta}{0.20 to 0.20}" in text
    assert "{\\AtenWordingFaceDep}{two of two}" in text
    assert "{\\AtenWordingRobust}{not yet tested under both wordings}" in text
    s["wording"]["robust_to_wording"] = False
    s["wording"]["wordings"]["W2"]["gemma4"]["face_dependent"] = False
    text = "\n".join(mat.macros({"wording": s["wording"]}))
    assert "{\\AtenWordingRobust}{not robust to wording}" in text and "{\\AtenWordingFaceDep}{one of two}" in text
    assert mat.word(25) == "25" and mat.of(2, 3) == "two of three" and mat.of(5, 5) == "all five"
    # A10.3: on basic WC, the fixture's eight measures all rise with CEA, so no interval includes zero
    cross = "\n".join(mat.macros({"cross_model": s["cross_model"]}))
    assert "{\\AtenCrossModels}{eight}" in cross and "{\\AtenCrossRho}{1.00 to 1.00}" in cross
    assert "{\\AtenCrossZero}{none of eight}" in cross
    few = {"correlations": {ds: {m: dict(e, rho=None) for m, e in by.items()}
                            for ds, by in s["cross_model"]["correlations"].items()}}
    assert "{\\AtenCrossRho}{--}" in "\n".join(mat.macros({"cross_model": few}))


def test_a_summary_must_carry_the_design_and_a10_must_be_frozen(tmp_path, monkeypatch):
    (tmp_path / "stage_a.json").write_text(json.dumps({"design_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="was not made on A10's design"):
        mat.load(tmp_path)
    (tmp_path / "stage_a.json").write_text(json.dumps({"design_sha256": a10.design_hash(), "models": {}}), encoding="utf-8")
    monkeypatch.setattr(a10, "code_pins", lambda *a, **k: {})  # as before the freeze: no A10 code pinned
    with pytest.raises(SystemExit, match="not frozen"):
        mat.load(tmp_path)
    monkeypatch.setattr(a10, "code_pins", lambda *a, **k: {"scripts/a10_run.py": "x"})
    assert set(mat.load(tmp_path)) == {"stage_a"}


def test_every_table_is_built_from_the_analysis_own_outputs():
    s = summaries()
    s["prototypes"]["models"]["qwen3vl_2b"]["per_emotion"]["fear"]["identities_correct"] = 3  # an emotion not read
    body = mat.appendix(s)
    for label in ("app:a10", "tab:a10-stage-a", "tab:a10-stage-b", "tab:a10-molmo2", "tab:a10-prototypes",
                  "tab:a10-classifier", "tab:a10-wording", "tab:a10-cross-model"):
        assert f"\\label{{{label}}}" in body, label
    assert body.count("{") == body.count("}") and not re.search(r"\bnan\b", body.lower())
    # Stage B: the ruled decide, Holm over the five panel models, A10's own labels
    assert "Aligned (A10)" in body and "Not aligned on these renders (A10)" in body
    assert "Pixtral-12B & 0.001 & 0.350 (0.050, 0.250)" in body and body.count("Inconclusive (A10)") >= 1
    assert "Qwen3-VL-4B, InternVL3.5-8B" in body  # not complete, named in the caption
    # Stage A: a missing model is shown as such, never silently dropped
    assert body.count("not complete by the deadline") >= 3
    # Molmo2: the rule reading, and a failed consistency check reported as such
    assert "the rerun differed from the locked summary in 3 values" in body
    assert "Where a rerun did not reproduce the locked entries" in body
    assert "& Not aligned on these renders\\" in body  # the rule reading in the draft's words
    # prototypes: 48 of 48 here, the classifier's p unadjusted; a binomial p near 1e-41 is not printed as "0."
    assert "48/48" in body and "(unadjusted)" in body
    rows = [line for line in body.splitlines() if " & " in line and not line.startswith("\\caption")]
    assert not any(re.search(r"(^|[^0-9.])0\.([^0-9]|$)", r) for r in rows)
    bold = r"\textbf{8}"
    assert f"Gemma 4 & 48/48 & $<10^{{-5}}$ & {' & '.join([bold] * 6)} & yes & 1.000\\\\" in body
    # per emotion, in the design's order (anger, disgust, fear, ...): fear on 3 of 8 identities is not read
    assert f"Qwen3-VL-2B & 48/48 & $<10^{{-5}}$ & {bold} & {bold} & 3 & {bold} & {bold} & {bold} & yes" in body
    assert "Model & Correct & Holm $P$ & Anger & Disgust & Fear & Happy & Sadness & Surprise & Reads the prototypes" in body
    # cross-model: eight models, so every correlation is reported
    assert "$n=8$" in body and "10{,}000 draws" in body


def test_what_the_analysis_leaves_undefined_shows_as_a_dash():
    s = summaries()
    # too few models (across_models writes rho None) and a measure with no spread (rho NaN)
    few = {f"m{i}": {"accuracy_real": 0.1 * i, "basic_WC_residual_cea": 0.1 * i} for i in range(3)}
    flat = {f"m{i}": {"accuracy_real": 0.5, "basic_WC_residual_cea": 0.1 * i} for i in range(8)}
    measures = a10.CROSS_MODEL["answer_measures"]
    s["cross_model"]["correlations"]["basic_WC"]["accuracy_real"] = aa.across_models(few, "accuracy_real", "basic_WC_residual_cea", 50, 1)
    s["cross_model"]["correlations"]["basic_EA"]["accuracy_real"] = aa.across_models(flat, "accuracy_real", "basic_WC_residual_cea", 50, 1)
    assert s["cross_model"]["correlations"]["basic_WC"]["accuracy_real"]["rho"] is None
    assert np.isnan(s["cross_model"]["correlations"]["basic_EA"]["accuracy_real"]["rho"])
    # the classifier found no face on some prototype renders, and one model has no neutral share
    s["prototypes"]["classifier"] = {"faces_not_found": ["p1", "p2"]}
    s["prototypes"]["models"]["gemma4"]["neutral_abstain_share"] = None
    body = mat.appendix(s)
    assert not re.search(r"\bnan\b", body.lower()) and "None" not in body.replace("None of the above", "")
    assert "Accuracy, own face & -- & --\\\\" in body and len(measures) == 8
    assert "no face found on 2 renders, so not read" in body
    assert "Gemma 4 & 48/48" in body and body.split("Gemma 4 & 48/48")[1].split("\\\\")[0].endswith("& --")


def test_the_captions_take_their_numbers_from_the_design():
    body = mat.appendix(summaries())
    n_ids, n_aus = len(a10.PROTOTYPES["identities"]), len(a10.PROTOTYPES["aus"])
    assert (n_ids, n_aus, len(a10.LOCKED_MODELS) + len(a10.PANEL_MODELS)) == (8, 6, 8)
    assert "of six basic emotions" in body and "on eight identities" in body and "the eight vision-language models" in body
    assert "at least four emotions read" in body and "the identities, of eight, on which it is correct" in body
    assert "where the emotion is read (at least five)" in body
    assert "at least six models" in body and a10.CROSS_MODEL["min_models"] == 6
    assert "LibreFace " + a10.CLASSIFIER["package"].split("==")[1] in body
    assert mat.mt.tex_text(a10.WORDINGS["W2"]) in body  # the wording as frozen, escaped for LaTeX
    assert "Measure & Basic, WC & Basic, EA\\\\" in body  # the columns are the design's datasets


def test_the_render_names_each_summary_with_its_hash(tmp_path, monkeypatch):
    s = summaries()
    for part, data in s.items():
        (tmp_path / f"{part}.json").write_text(json.dumps(dict(data, design_sha256=a10.design_hash())), encoding="utf-8")
    monkeypatch.setattr(a10, "code_pins", lambda *a, **k: {"scripts/a10_run.py": "x"})
    loaded = mat.load(tmp_path)
    text = mat.render(loaded, tmp_path)
    assert set(loaded) == set(s) and f"% A10 design sha256 {a10.design_hash()}" in text
    assert sum(line.startswith("% ") and " sha256 " in line for line in text.splitlines()) == len(s) + 1


def test_the_prototype_sentence_reads_the_committed_summary():
    """A10.6's main-text numbers (macros added after its summary, 2026-12-22) against the registry's entries."""
    s = mat.load()
    if "prototypes" not in s:
        pytest.skip("no A10.6 summary")
    text = "\n".join(mat.macros({"prototypes": s["prototypes"]}))
    for line in ("{\\AtenProtoRead}{none of eight}", "{\\AtenProtoAccuracy}{0.00 to 0.54}",
                 "{\\AtenProtoCommon}{happiness and surprise}", "{\\AtenProtoCommonCount}{six of eight}",
                 "{\\AtenProtoNever}{anger and fear}", "{\\AtenProtoGemma}{three}",
                 "{\\AtenProtoClassifier}{36 of 48}", "{\\AtenProtoClassifierRead}{four}"):
        assert line in text, line


def test_the_molmo2_sentence_reads_the_committed_summaries():
    """A10.1's main-text phrase (macros extended after both summaries, 2026-12-23) against the registry's entries."""
    s = mat.load()
    if "molmo2_a4" not in s or "molmo2_a9" not in s:
        pytest.skip("no A10.1 summaries")
    text = "\n".join(mat.macros({k: s[k] for k in ("molmo2_a4", "molmo2_a9")}))
    for line in ("{\\AtenMolmoReadings}{Inconclusive on all five datasets}", "{\\AtenMolmoGates}{the domain gate}",
                 "{\\AtenMolmoCEA}{$-$0.09 to 0.23}", "{\\AtenMolmoLocked}{all}"):
        assert line in text, line
    # with A4 alone, four datasets still read as one
    a4 = "\n".join(mat.macros({"molmo2_a4": s["molmo2_a4"]}))
    assert "{\\AtenMolmoReadings}{Inconclusive on all four datasets}" in a4


def test_the_stage_a_sentence_reads_the_committed_summary():
    """A10.2 Stage A's main-text numbers (macros fixed before its result) against the registry's entries."""
    s = mat.load()
    if "stage_a" not in s:
        pytest.skip("no A10.2 Stage A summary")
    text = "\n".join(mat.macros({"stage_a": s["stage_a"]}))
    for line in ("{\\AtenStageAPass}{all five}", "{\\AtenStageADelta}{0.21 to 0.28}"):
        assert line in text, line
    assert s["stage_a"]["not_complete"] == [] and len(s["stage_a"]["models"]) == 5


def test_the_wording_clause_reads_the_committed_summary():
    """A10.5's main-text clause (macros committed before its result) against the registry's entries."""
    s = mat.load()
    if "wording" not in s:
        pytest.skip("no A10.5 summary")
    text = "\n".join(mat.macros({"wording": s["wording"]}))
    for line in ("{\\AtenWordingFaceDep}{all six}", "{\\AtenWordingDelta}{0.09 to 0.29}",
                 "{\\AtenWordingRobust}{robust to wording}"):
        assert line in text, line


def test_the_stage_b_and_cross_model_text_reads_the_committed_summaries():
    """Stage B's and A10.3's main-text and abstract phrases against the registry's entries (2026-12-25)."""
    s = mat.load()
    if not all(k in s for k in ("stage_b_a4", "stage_b_a9", "cross_model")):
        pytest.skip("no Stage B or A10.3 summary")
    text = "\n".join(mat.macros({k: s[k] for k in ("stage_b_a4", "stage_b_a9", "cross_model")}))
    for line in ("{\\AtenStageBAligned}{seven}", "{\\AtenStageBNotAligned}{eight}", "{\\AtenStageBInconclusive}{ten}",
                 "{\\AtenStageBCells}{25}", "{\\AtenStageBAlignedOf}{three of five}",
                 "{\\AtenStageBConversationalAligned}{none}", "{\\AtenCrossModels}{eight}",
                 "{\\AtenCrossPattern}{$-$0.10}", "{\\AtenCrossAccuracy}{0.86}", "{\\AtenCrossZero}{four of eight}"):
        assert line in text, line


def test_the_equivalence_sentence_reads_the_listed_records(tmp_path, monkeypatch):
    rec = lambda model, device, ok, med, top: {"model": model, "device": device, "n_cells": 120, "pass": ok,  # noqa: E731
                                               "median_gap_nats": med, "max_gap_nats": top}
    files = {"r/equivalence_qwen3vl_cuda.json": rec("qwen3vl", "cuda", True, 0.0, 0.0),
             "r/equivalence_gemma4_cuda.json": rec("gemma4", "cuda", True, 0.0, 0.0),
             "r/equivalence_gemma4_cpu.json": rec("gemma4", "cpu", False, 0.27, 0.75)}
    listed = {}
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
        listed[name] = mat.hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    monkeypatch.setattr(a10, "equivalence_records", lambda *a, **k: dict(listed))
    text = mat.equivalence(tmp_path)
    assert "reproduced 240 of 240 cells of Qwen3-VL and Gemma 4 exactly" in text
    assert "median gaps were 0.27 nats (Gemma 4)" in text and "no panel model of that family" in text
    listed["r/equivalence_gemma4_cpu.json"] = "0" * 64  # a record whose bytes are not the listed ones is not read
    assert "CPU" not in mat.equivalence(tmp_path)
    monkeypatch.setattr(a10, "equivalence_records", lambda *a, **k: {})
    assert mat.equivalence(tmp_path) == ""
