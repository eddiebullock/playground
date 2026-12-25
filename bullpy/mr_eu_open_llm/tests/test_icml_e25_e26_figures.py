"""Layout checks for the E25 to E28 figures on made-up numbers (the --demo mode), and that a missing entry is skipped."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research/paper/icml2027/make_e25_e26_figures.py"

pytest.importorskip("matplotlib")


def load():
    spec = importlib.util.spec_from_file_location("make_e25_e26_figures", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_writes_every_figure_including_the_teaser(tmp_path):
    mod = load()
    mod.main(["--demo", "--out", str(tmp_path)])
    for name in ("fig_carriers_demo", "fig_e26_demo", "fig_e27_demo", "fig_teaser_demo"):
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_teaser_draws_with_entries_missing():
    mod = load()
    s = mod.demo_teaser()
    del s["paired"]
    s["figure_table"]["smile6"]["avatar"]["basic_WC"]["both"]["mean_happy"] = None
    fig = mod.draw_teaser(s)
    a, b, c = fig.axes
    assert len(b.patches) == 2 * len(mod.TEASER_GROUPS)  # the AU6 copy is skipped, not drawn with a gap
    assert len(c.lines) == 1 + 2 * 2 * 2  # zero line, then raw and Happy-row for WC and EA (interval and point)
