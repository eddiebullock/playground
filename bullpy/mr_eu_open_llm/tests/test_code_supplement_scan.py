"""The code supplement's identifying-string scan (research/paper/icml2027/make_code_supplement.py).

Added 2026-12-23, after a trial build with A10's files: the unredacted A10 draft carries the project
folder's name inside its hashed design block, and the scan did not catch it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "paper" / "icml2027"))
import make_code_supplement as mcs  # noqa: E402


def test_the_scan_names_the_project_folder():
    assert ROOT.name in mcs.identifiers()


def test_the_unredacted_a10_draft_would_be_refused():
    """So the supplement carries A10's outputs, not the draft that a10_design.py loads."""
    text = (ROOT / "research" / "PREREG_A10_DRAFT.md").read_text(encoding="utf-8").lower()
    assert any(term.lower() in text for term in mcs.identifiers())
    assert "research/PREREG_A10_DRAFT.md" not in mcs.FILES
