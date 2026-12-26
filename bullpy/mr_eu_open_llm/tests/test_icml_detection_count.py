"""Tests for research/scripts/icml_detection_count.py (pure parts)."""

import icml_detection_count as dc


def test_k_star_matches_the_e37_arithmetic():
    assert abs(dc.k_star(76, 0.0, 1.0, 0.05) - 4.0) < 1e-12
    assert abs(dc.share_star(0.0, 1.0, 0.05) - 0.05) < 1e-12
    assert dc.k_star(100, 0.06, 0.2, 0.05) is None          # already above the margin without dissociating items
    assert dc.k_star(100, 0.0, 0.04, 0.05) is None          # never reaches it


def test_bracket():
    grid = {"0": 0.0, "10": 0.2, "20": 0.6, "40": 1.0}
    assert dc.bracket(grid) == {"last_below_half": 10, "first_at_least_half": 20}
    assert dc.bracket({"0": 0.0, "5": 0.1}) == {"last_below_half": 5, "first_at_least_half": None}
