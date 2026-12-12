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
