"""Checks on the ICML draft's generated tables and figure inputs.

The expected values are the registry's own rows (research/RESULTS_REGISTRY.md: "A4 table",
"A9 table", and the derived "residual CI upper bound over the square root of R_S" rows), which
were computed separately from these scripts. A mismatch means a script reads the wrong field.
"""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "research" / "paper" / "icml2027"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PAPER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (dataset label, model, residual CEA, bound, decision) from the registry
REGISTRY_STAGE3 = [
    ("Basic, WC", "Gemma 4", "0.386", "0.398", "Aligned"),
    ("Basic, WC", "Qwen3-VL", "0.036", "0.066", "Inconclusive"),
    ("Basic, EA", "Gemma 4", "0.516", "0.537", "Aligned"),
    ("Basic, EA", "Qwen3-VL", "0.264", "0.306", "Inconclusive"),
    ("Basic, 2nd sample", "Gemma 4", "0.483", "0.497", "Aligned"),
    ("Basic, 2nd sample", "Qwen3-VL", "0.230", "0.273", "Not aligned"),
    ("Conv., WC", "Gemma 4", "0.025", "0.053", "Not aligned"),
    ("Conv., WC", "Qwen3-VL", "$-$0.216", "$-$0.131", "Inconclusive"),
    ("Conv., EA", "Gemma 4", "0.369", "0.387", "Aligned"),
    ("Conv., EA", "Qwen3-VL", "0.063", "1.148", "Inconclusive"),
]


def test_stage3_table_matches_registry():
    tables = _load("make_icml_tables")
    import json
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    rows = tables.stage3_rows(d)
    assert len(rows) == len(REGISTRY_STAGE3)
    for row, (ds, model, cea, bound, decision) in zip(rows, REGISTRY_STAGE3):
        cells = [c.strip() for c in row.rstrip("\\").split("&")]
        assert cells[0] == ds and cells[1] == model
        assert cells[3].startswith(cea + " ")
        assert cells[5] == bound
        assert cells[-1] == decision


def test_figure_rows_match_locked_decisions():
    figs = _load("make_icml_figures")
    rows, _ = figs.load()
    assert len(rows) == 10
    got = [(r["dataset"], r["model"], r["decision"]) for r in rows]
    labels = {"Basic, WC": "basic_WC", "Basic, EA": "basic_EA", "Basic, 2nd sample": "liu_WC",
              "Conv., WC": "conversational_WC", "Conv., EA": "conversational_EA"}
    models = {"Gemma 4": "gemma4", "Qwen3-VL": "qwen3vl"}
    want = [(labels[ds], models[m], dec) for ds, m, _, _, dec in REGISTRY_STAGE3]
    assert got == want
    # the human references the figure draws: A4 WC to EA (residual) and Liu against Snoek basic WC
    refs = {r["dataset"]: round(r["human"], 3) for r in rows}
    assert refs["basic_WC"] == 0.780 and refs["conversational_WC"] == 0.732 and refs["liu_WC"] == 0.690



def test_all_model_figure_reads_every_locked_outcome():
    """fig_all: 8 models x 5 datasets; the eligible models' rows are the preregistered decisions,
    A10.2's counts are its table's, and the undefined matrices are E16's five."""
    figs = _load("make_icml_figures")
    rows, anchors = figs.load_all()
    assert len(rows) == 40
    labels = {"Basic, WC": "basic_WC", "Basic, EA": "basic_EA", "Basic, 2nd sample": "liu_WC",
              "Conv., WC": "conversational_WC", "Conv., EA": "conversational_EA"}
    models = {"Gemma 4": "gemma4", "Qwen3-VL": "qwen3vl"}
    locked = {(labels[ds], models[m]): dec for ds, m, _, _, dec in REGISTRY_STAGE3}
    for r in rows:
        if r["model"] in models.values():
            assert r["outcome"] == locked[(r["dataset"], r["model"])] and r["basis"] == "preregistered"
    panel = [r["outcome"] for r in rows if r["basis"] == "A10 gates"]
    assert (panel.count("Aligned"), panel.count("Not aligned"), panel.count("Inconclusive")) == (7, 8, 10)
    assert {r["outcome"] for r in rows if r["model"] == "molmo2"} == {"Inconclusive"}
    undefined = {(r["dataset"], r["model"]) for r in rows if not r["defined"]}
    assert undefined == {("conversational_WC", "qwen3vl"), ("conversational_EA", "qwen3vl"),
                         ("conversational_WC", "qwen3vl_4b"), ("conversational_EA", "qwen3vl_4b"),
                         ("liu_WC", "molmo2")}
    assert round(anchors["basic_WC"]["human"], 3) == 0.780 and round(anchors["liu_WC"]["human"], 3) == 0.690
    assert anchors["liu_WC"]["observers_iqr"] is None and anchors["conversational_EA"]["prototype"] is None
    assert round(anchors["basic_EA"]["prototype"], 3) == 0.438  # E11's textbook prototype value, recomputed by E16
    assert anchors["conversational_WC"]["classifier"] is None and round(anchors["basic_WC"]["classifier"]["cea"], 2) == 0.15

def test_generated_tex_is_current():
    """tables_generated.tex must be what the script writes now (rebuild if this fails)."""
    tables = _load("make_icml_tables")
    current = tables.OUT.read_text()
    tables.main()
    assert tables.OUT.read_text() == current


def test_main_text_numbers_have_registry_pointers():
    """main.tex keeps its registry pointers (a floor on their count, not a check of each number)."""
    text = (PAPER / "latex" / "main.tex").read_text()
    assert len(re.findall(r"% REG", text)) >= 25


def test_a2_contrast_descriptions_match_the_frozen_design():
    """Each worded contrast in the appendix table names the frozen contrast's route, labels and edits."""
    import sys
    for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "research" / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from scripts.stimulus_design import CONFIRMATORY

    tables = _load("make_icml_tables")
    frozen = {c.id: c for c in CONFIRMATORY}
    assert [row[0] for row in tables.A2_CONTRASTS] == [c.id for c in CONFIRMATORY]
    edit_words = {"mask_mouth": "Mouth mask", "mask_eyes": "Eye mask", "mask_brows": "Brow mask",
                  "sf_low": "Low- minus high-pass", "shuffle": "shuffled", "trunc_first_third": "First third minus last third"}
    for cid, route, edit, labels, predicted in tables.A2_CONTRASTS:
        c = frozen[cid]
        assert route == c.route
        for label in c.labels:
            assert label in labels
        for label in c.versus_labels:
            assert label in labels
        if c.low_intensity:
            assert "low-intensity" in labels
        assert any(key in c.a[0] and word in edit for key, word in edit_words.items())
        if c.b and c.b[0] not in ("original",):
            assert "minus" in edit
        if c.outcome != "acted":
            assert predicted.startswith(c.outcome)
        else:
            assert "acted label" in predicted
            word = {-1: ("falls", "lower"), 1: ("rises", "higher")}[c.direction]
            assert any(w in predicted for w in word)


def test_e6_e7_tables_read_the_outputs():
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    e6 = tables.table_e6(d)
    assert "0.198" in e6 and "0.193" in e6  # option-free between-shuffle rates, Gemma 4 and Qwen3-VL (locked A2 values)
    e7 = tables.table_e7(d)
    for observed in ("0.402", "0.228", "0.071", "0.244", "0.216", "0.063"):  # locked A1 and A3 deltas
        assert observed in e7
    a2 = tables.table_a2(d)
    assert a2.count("Matches &") == 9 and a2.count("Opposes &") == 1  # 5 + 4 matches; one Opposes (registry)


def _rows(table):
    """Data rows of a generated tabular: lines between midrule and bottomrule, split on &."""
    body = table.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    return [[c.strip() for c in line.rstrip("\\").split("&")] for line in body.strip().splitlines() if "&" in line]


def test_e8_table_reproduces_the_locked_decisions_at_the_frozen_bound():
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    locked = {(ds, m): dec for ds, m, _, _, dec in REGISTRY_STAGE3}
    abbrev = {"Aligned": "A", "Not aligned": "N", "Inconclusive": "I"}
    assert [float(b) for b in d["e8"]["bounds"]][2] == 0.30
    rows = _rows(tables.table_e8(d))
    assert len(rows) == 10
    for row in rows:
        assert row[6] == abbrev[locked[(row[0], row[1])]]


def test_natural_table_reads_the_locked_pattern_scores():
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    natural = tables.table_natural(d)
    # registry, Natural-clip RQ1 table: family pattern scores on the composite input
    for score in ("0.549", "0.418", "0.543"):
        assert score in natural


def test_literature_table_matches_the_registry_counts_and_the_bibliography():
    import csv
    from collections import Counter
    tables = _load("make_icml_tables")
    rows = list(csv.DictReader(tables.LIT_CSV.open(encoding="utf-8")))
    counts = {col: Counter(r[col] for r in rows) for col, _ in tables.LIT_COLUMNS}
    # registry, "Literature table, eight papers coded"
    assert counts["target_position_code"] == Counter(yes=1, partial=1, no=2, not_stated=1, na=3)
    assert counts["option_sets_code"] == Counter(yes=3, no=1, not_stated=2, na=2)
    assert counts["delivery_check_code"] == Counter(not_stated=8)
    assert counts["face_dependence_code"] == Counter(no=5, partial=3)
    assert len(_rows(tables.table_lit(rows))) == 8
    bib = (PAPER / "latex" / "references.bib").read_text()
    for key in tables.LIT_KEYS.values():
        assert "{" + key + "," in bib


def test_every_citation_and_reference_resolves():
    bib = (PAPER / "latex" / "references.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    sources = [(PAPER / "latex" / f).read_text() for f in ("main.tex", "appendix.tex", "tables_generated.tex", "tables_a10.tex")]
    cited = {k.strip() for s in sources for m in re.finditer(r"\\cite[pt]?\*?\{([^}]+)\}", s) for k in m.group(1).split(",")}
    assert cited and not cited - keys
    labels = {l for s in sources for l in re.findall(r"\\label\{([^}]+)\}", s)}
    refs = {k.strip() for s in sources for m in re.finditer(r"\\[cC]ref\{([^}]+)\}", s) for k in m.group(1).split(",")}
    assert not refs - labels


def test_e16_e17_tables_and_macros_read_the_outputs():
    """E16 and E17 (exploratory, DECISIONS rows 126 and 127): the appendix tables list every Aligned outcome, and the
    main-text macros carry the values read from the outputs on 2026-12-25 (a drift in either output fails here)."""
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    assert tables.table_e16(d).count("& Aligned &") == 11
    assert tables.table_e17(d).count("\\\\") >= 12
    e16 = tables.macros_e16(d)
    for want in (r"\EsixteenCarried}{nine of ten}", r"\EsixteenNothing}{eight of ten}", r"\EsixteenNothingMax}{0.028}",
                 r"\EsixteenRead}{0.54 to 0.72}", r"\EsixteenClassifierSurprise}{three of three}",
                 r"\EsixteenUndefined}{five}", r"\EsixteenUpper}{$-$1 to 33\%}",
                 r"\EsixteenHumanUpper}{25\% and 19\%}"):
        assert want in e16
    e17 = tables.macros_e17(d)
    for want in (r"\EseventeenStrict}{ten of eleven}", r"\EseventeenStrictFails}{Gemma 4 E2B on basic WC}",
                 r"\EseventeenJoint}{five of seven}", r"\EseventeenFaceFails}{Gemma 4 E2B on basic WC}",
                 r"\EseventeenFirmCap}{Five}", r"\EseventeenShift}{0.10 to 0.28}",
                 r"\EseventeenShiftMedian}{0.19}", r"\EseventeenShiftModels}{seven}"):
        assert want in e17


def test_e20_table_and_macros_read_the_output():
    """E20 (exploratory, DECISIONS row 128): the appendix table and the main-text macros carry the values read
    from the output on 2026-12-25 (a drift in the output fails here)."""
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    assert d["e20"]["exploratory"] is True and "row 128" in d["e20"]["defined_in"]
    table = tables.table_e20(d)
    assert r"\label{tab:e20}" in table and "within & within & within & above" in table
    e20 = tables.macros_e20(d)
    for want in (r"\EtwentyRho}{0.74 and 0.60}", r"\EtwentyRhoAll}{0.90 and 0.98}", r"\EtwentyLambda}{0.33 and 0.38}",
                 r"\EtwentyFullB}{0.93 and $-$0.05}", r"\EtwentyMolmoLast}{last}"):
        assert want in e20


def test_e21_to_e24_tables_and_macros_read_the_outputs():
    """E21 to E24 (exploratory, DECISIONS row 129): the appendix tables and the main-text macros carry the values
    read from the outputs on 2026-12-25 (a drift in an output fails here)."""
    import json
    tables = _load("make_icml_tables")
    d = {k: json.loads(p.read_text()) for k, p in tables.SOURCES.items()}
    for k in ("e21", "e22", "e23", "e24"):
        assert d[k]["exploratory"] is True and "row 129" in d[k]["defined_in"]
    assert r"\label{tab:e21}" in tables.table_e21(d)
    assert r"\textbf{0.386} / 0.281" in tables.table_e21(d)
    assert r"\label{tab:e22}" in tables.table_e22(d) and "0.86 (0.28, 1.00)" in tables.table_e22(d)
    assert r"\label{tab:e23}" in tables.table_e23(d) and r"\label{tab:e24}" in tables.table_e24(d)
    m = "\n".join([tables.macros_e21(d), tables.macros_e22(d), tables.macros_e23(d), tables.macros_e24(d)])
    for want in (r"\EtwentyoneKept}{eight of the eleven}", r"\EtwentyoneCheckKept}{ten of the eleven}",
                 r"\EtwentyoneGemmaWC}{0.281}", r"\EtwentyoneSpanWC}{0.10 to 0.34}",
                 r"\EtwentyoneSpanWCLocked}{$-$0.09 to 0.39}", r"\EtwentyoneMolmoWC}{0.31}",
                 r"\EtwentyoneAccWC}{$-$0.10, 95\% CI $-$0.78 to 0.84}", r"\EtwentyoneAccEA}{0.79, 0.28 to 1.00}",
                 r"\EtwentytwoNoMolmo}{0.79, $-$0.07 to 1.00}", r"\EtwentytwoPartial}{0.78, $-$0.05 to 1.00}",
                 r"\EtwentytwoPaired}{0.95 ($-$0.11 to 1.77)}", r"\EtwentytwoWilliamsP}{0.034}",
                 r"\EtwentythreeOne}{0.19}", r"\EtwentythreeFour}{0.19}", r"\EtwentythreeAligned}{0.41 to 0.50}",
                 r"\EtwentyfourRho}{0.02, $-$0.85 to 0.84}", r"\EtwentyfourMolmo}{0.25, $P=0.024$}"):
        assert want in m, want
    # the readings the text follows
    assert d["e22"]["readings"]["1_without_molmo2"].startswith("without Molmo2 the link")
    assert d["e22"]["readings"]["2_abstention"].startswith("the link with accuracy does not survive")
    assert d["e22"]["readings"]["3_williams_agrees"] is False
    assert d["e23"]["readings"]["1_uplift"] == "averaging over four faces explains little of the second sample's uplift"
    assert d["e24"]["readings"]["1_tracks_stage3"].startswith("even with the crop frame's own AUs")
