"""Tests for research/scripts/icml_e44_restricted_input.py: the restrictions, the matching rule and the summaries."""

import numpy as np
import torch

import icml_e44_restricted_input as e44


def test_tile_shuffle_moves_whole_tiles():
    x = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 8, 8)
    perm = np.random.default_rng(1).permutation(16)
    y = e44.tile_shuffle(x, perm)
    t = 2
    for i, src in enumerate(perm):
        r, c = divmod(i, 4)
        sr, sc = divmod(int(src), 4)
        assert torch.equal(y[:, r * t:(r + 1) * t, c * t:(c + 1) * t], x[:, sr * t:(sr + 1) * t, sc * t:(sc + 1) * t])
    assert torch.equal(e44.tile_shuffle(x, np.arange(16)), x)
    batch = torch.stack([x, x + 1])
    assert torch.equal(e44.tile_shuffle(batch, perm)[1], y + 1)


def test_permutation_is_fixed_by_key_and_seed():
    a = e44.permutation("colour/x", 1)
    assert np.array_equal(a, e44.permutation("colour/x", 1))
    assert not np.array_equal(a, e44.permutation("colour/x", 2))
    assert sorted(a.tolist()) == list(range(16))


def test_pilot_split_is_disjoint_and_sized():
    keys = [f"colour/{i}" for i in range(1280)]
    pilot, held = e44.pilot_split(keys[::-1])
    assert len(pilot) == 256 and len(held) == 1024 and not set(pilot) & set(held)
    assert (pilot, held) == e44.pilot_split(keys)


def test_choose_sigma():
    acc = {1: 0.9, 2: 0.8, 3: 0.62, 4: 0.5, 5: 0.4}
    seen = []
    f = lambda s: (seen.append(s), acc.get(s, 0.1))[1]
    s, got = e44.choose_sigma(f, 0.55, sigmas=(1, 2, 3, 4, 5))
    assert s == 4 and seen == [1, 2, 3, 4]          # 0.50 is closer to 0.55 than 0.62
    s, _ = e44.choose_sigma(lambda s: acc[s], 0.58, sigmas=(1, 2, 3, 4, 5))
    assert s == 3
    s, _ = e44.choose_sigma(lambda s: acc[s], 0.95, sigmas=(1, 2, 3, 4, 5))
    assert s == 1                                    # the first is already below: use it
    s, _ = e44.choose_sigma(lambda s: acc[s], 0.1, sigmas=(1, 2, 3, 4, 5))
    assert s == 5                                    # none below: the last
    s, _ = e44.choose_sigma(lambda s: {1: 0.7, 2: 0.5}[s], 0.6, sigmas=(1, 2))
    assert s == 1                                    # tie: the smaller


def test_share_and_median_blocks():
    rng = np.random.default_rng(0)
    got = e44.share_block([e44.EXPECTED] * 3 + ["none"] * 7, rng, draws=500)
    assert abs(got["as_expected"]["share"] - 0.3) < 1e-12 and got["not_separated"]["share"] == 0.7
    assert got["as_expected"]["ci"][0] < 0.3 < got["as_expected"]["ci"][1]
    med = e44.median_block([0.0, 1.0, 2.0], rng, draws=200)
    assert med["median"] == 1.0 and med["range"] == [0.0, 2.0]


def test_kernel_size():
    assert e44.kernel_size(1) == 7 and e44.kernel_size(2.5) == 17 and e44.kernel_size(20) % 2 == 1


def test_count_check_recovers_a_stable_share():
    rng = np.random.default_rng(3)
    per = {}
    for i in range(5):
        co = rng.normal(0.0, 0.05, 1000)
        dis = rng.normal(0.30, 0.05, 1200)
        per[f"n{i}"] = {"colour_heldout": {"agree": co, "oc": co},
                        "cue-conflict": {"agree": dis, "oc": dis}, "edge_silhouette": {"agree": dis[:300], "oc": dis[:300]}}
    got = e44.count_check(per, np.random.default_rng(0), splits=20)
    s = got["summary"]["cue-conflict"]["answer_agreement"]
    assert s["n_positive_full_set_share"] == 5 and s["share_of_those_within_2_in_80pct"] == 1.0
    assert abs(s["median_full_set_share"] - 1 / 6) < 0.02 and got["prediction_held"]


def test_margin_table_reproduces_stored_rankings():
    """Row 161: the recomputation at the registered margins equals the stored rankings."""
    import importlib.util
    from pathlib import Path

    import icml_e38_shape_texture as e38

    spec = importlib.util.spec_from_file_location(
        "make_e44_table", Path(__file__).resolve().parents[1] / "research/paper/icml2027/make_e44_table.py")
    tab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tab)
    rng = np.random.default_rng(0)
    nets = {}
    for i in range(10):
        sets = {}
        for s in ("colour_heldout", "cue-conflict", "edge_silhouette"):
            blocks = {}
            for key in ("pair_B_vs_T", "reference_T_vs_T2"):
                if key == "reference_T_vs_T2" and s == "edge_silhouette":
                    continue
                blocks[key] = {}
                for m, margin in e38.MARGINS.items():
                    delta = float(rng.normal(0, 0.1))
                    ci = sorted([delta - abs(rng.normal(0.05, 0.03)), delta + abs(rng.normal(0.05, 0.03))])
                    blocks[key][m] = {"delta": delta, "ci": ci, "margin": margin,
                                      "ranking": e38.ranking(delta, ci, margin)}
            sets[s] = blocks
        nets[f"n{i}"] = {"sets": sets}
    d = {"networks": nets}
    for s in ("colour_heldout", "cue-conflict"):
        for m, margin in e38.MARGINS.items():
            for kind, key in (("pair", "pair_B_vs_T"), ("reference", "reference_T_vs_T2")):
                stored = [b["sets"][s][key][m]["ranking"] for b in nets.values()]
                got = tab.shares_at(d, kind, s, m, margins=(margin,))[margin]
                assert got["as_expected"] == np.mean([r == "as_shape_bias" for r in stored])
                assert got["other_way"] == np.mean([r == "other_way" for r in stored])
    sh = tab.shares_at(d, "pair", "cue-conflict", "answer_agreement")
    assert all(sh[a]["as_expected"] >= sh[b]["as_expected"] for a, b in zip(tab.MARGIN_GRID, tab.MARGIN_GRID[1:]))
    assert "tabular" in tab.margins_table(d)


def test_separable_blur_matches_torchvision():
    """Row 164: the two one-dimensional passes equal gaussian_blur's two-dimensional kernel."""
    from torchvision.transforms.functional import gaussian_blur

    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 40, 48, generator=g)
    for sigma in (1, 2.5, 4):
        a = gaussian_blur(x, [e44.kernel_size(sigma)] * 2, [float(sigma)] * 2)
        b = e44.blur(x, sigma)
        assert b.shape == x.shape
        assert float((a - b).abs().max()) < 1e-5
    assert e44.blur(x[0], 2).shape == x[0].shape
