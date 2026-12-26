#!/usr/bin/env python
"""Figure 1: exploratory E44 (DECISIONS rows 154 to 156). (a) What the two input-restricted systems see, on a natural
image and on a cue-conflict image from model-vs-human; (b) the share of networks in which each metric against people
ranked the blur system (no fine texture) closer to people than the tile system (no global shape), on held-out natural
images and on cue-conflict images. Reads the pinned output and E38's prepared images (git-ignored); writes
latex/fig_teaser_e44.pdf.

    PYTHONPATH=.:src:research/scripts /opt/anaconda3/bin/python3 research/paper/icml2027/make_e44_teaser.py

(The figures environment's torchvision does not load; the base Python does.)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "research/scripts"))
E44 = Path(os.environ.get("E44_SUMMARY", str(ROOT / "research/reproduction/icml_e44_restricted_input.json")))
OUT = Path(os.environ.get("E44_TEASER_OUT", str(HERE / "latex/fig_teaser_e44.pdf")))
DIAG = Path(os.environ.get("E44_DIAG", str(ROOT / "research/reproduction/icml_e44_diagnostics.json")))   # row 163
NATURAL = ROOT / "results/icml_e38/data/img/colour/dnn/session-1/0021_cl_dnn_cr_cat_40_n02123159_10952.png"
CONFLICT = ROOT / "results/icml_e38/data/img/cue-conflict/cat/cat7-elephant1.png"
SHOW_SIGMA = 3            # the blur shown; the per-network values are in the appendix table

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, TEAL = "#257de0", "#f47230", "#1a9e8f"
FS = 6.5


def views(path: Path):
    import torch
    from torchvision.transforms.functional import gaussian_blur

    import icml_e44_restricted_input as e44

    x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    blur = gaussian_blur(x[None], [e44.kernel_size(SHOW_SIGMA)] * 2, [float(SHOW_SIGMA)] * 2)[0]
    tile = e44.tile_shuffle(x, e44.permutation("figure", e44.TILE_SEEDS["T"]))
    return [v.permute(1, 2, 0).numpy() for v in (x, blur, tile)]


def style(ax, title):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, length=2, width=0.6, labelsize=FS)
    ax.set_title(title, fontsize=7, color=TEXT, loc="left")


def main() -> None:
    d = json.loads(E44.read_text())
    n = len(d["networks"])
    fig = plt.figure(figsize=(6.75, 2.2))
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.62, 3.2], wspace=0.06, hspace=0.12)
    titles = ["as people see it", "blur system", "tile system"]
    for r, (path, label) in enumerate(((NATURAL, "natural"), (CONFLICT, "cue conflict"))):
        for c, img in enumerate(views(path)):
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=6.2, color=TEXT)
            if c == 0:
                ax.set_ylabel(label, fontsize=6.2, color=TEXT)
            if (r, c) == (0, 0):
                ax.text(-0.32, 1.30, "(a) What each system sees", transform=ax.transAxes, fontsize=7, color=TEXT,
                        va="bottom", ha="left")
    ax = fig.add_subplot(grid[:, 4])
    metrics = [("answer_agreement", "answer\nagreement"), ("observed_consistency", "observed\nconsistency"),
               ("error_consistency", "error\nconsistency"), ("accuracy_difference", "accuracy\n(difference)")]
    diag = json.loads(DIAG.read_text()) if DIAG.exists() else None
    # groups: (label, colour, getter returning the as-expected block or None, reference set or None)
    groups = [("natural (held out), against people", BLUE,
               lambda m: d["across_networks"]["pair"]["colour_heldout"][m]["as_expected"], "colour_heldout")]
    if diag:                                   # row 163, item 5: another network's blur system as the observer
        def machine(m):
            e = diag["item_5_machine_observers"]["by_set"]["colour_heldout"]["observer_B"].get(m)
            return None if e is None else {"share": e["as_expected"], "ci": None}
        groups.append(("natural, against another network's blur system", TEAL, machine, None))
    groups.append(("cue conflict, against people", ORANGE,
                   lambda m: d["across_networks"]["pair"]["cue-conflict"][m]["as_expected"], "cue-conflict"))
    k = len(groups)
    width = 0.72 / k
    for j, (label, colour, get, ref_set) in enumerate(groups):
        for i, (m, _) in enumerate(metrics):
            e = get(m)
            if e is None:
                continue
            x = i + (j - (k - 1) / 2) * (width + 0.02)
            ax.bar(x, e["share"], width=width, color=colour, zorder=2, label=label if i == 0 else None)
            if e.get("ci"):
                ax.plot([x, x], e["ci"], color=TEXT, lw=0.7, zorder=3)
            if ref_set is not None:
                r = d["across_networks"]["reference"][ref_set][m]["not_separated"]["share"]
                ax.plot(x, 1 - r, marker="_", ms=6, mew=1.2, color=MUTED, zorder=4,
                        label="two tilings (same cue use), ranked apart" if (i, j) == (0, 0) else None)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([lab for _, lab in metrics], fontsize=5.4, color=TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel(f"share ranking the blur system closer\n(of {n} networks; teal: of network pairs)" if diag
                  else f"share of {n} networks ranking\nthe blur system closer to people", fontsize=FS, color=TEXT)
    ax.legend(fontsize=5.4, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handlelength=1.4,
              columnspacing=1.0)
    style(ax, "(b) Which system do the metrics favour?")
    fig.savefig(OUT, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
