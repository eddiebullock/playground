#!/usr/bin/env python
"""Figure: detection of cue use depends on items where the cues come apart, in faces (E37, DECISIONS row 141) and in
objects (E38, row 142). Reads the pinned outputs; writes latex/fig_dissociation.pdf.

    /opt/anaconda3/envs/mr_eu_open_llm/bin/python research/paper/icml2027/make_dissociation_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E37 = ROOT / "research/reproduction/icml_e37_dissociation_sweep.json"
E37_COPIES = ROOT / "research/reproduction/icml_e37_dissociation_sweep_copies.json"
E38 = ROOT / "research/reproduction/icml_e38_shape_texture.json"
OUT = HERE / "latex/fig_dissociation.pdf"

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
FS = 6.5


def style(ax, title):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, length=2, width=0.6, labelsize=FS)
    ax.set_title(title, fontsize=7, color=TEXT, loc="left")


def share_axis(ax, ks, lam, xlabel, shown=None):
    pos = list(range(len(ks)))
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{k}\n{l:.2f}" if shown is None or k in shown else "" for k, l in zip(ks, lam)], fontsize=5.8,
                       color=TEXT)
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"], color=TEXT)
    ax.set_xlabel(xlabel, fontsize=FS, color=TEXT)
    return pos


def line(ax, pos, y, colour, label, ls="-", marker="o"):
    ax.plot(pos, y, color=colour, lw=1.8, ls=ls, marker=marker, ms=3.8, label=label, zorder=3,
            markeredgecolor="white", markeredgewidth=0.5)


def faces(ax):
    sw = json.loads(E37.read_text())["sweep"]["by_k"]
    ks = sorted(int(k) for k in sw)
    pos = share_axis(ax, ks, [sw[str(k)]["lambda_min_mean"] for k in ks], "crops where AU6 and AU12 come apart / $\\lambda_{\\min}$")
    share = lambda m: [sw[str(k)]["share_told_apart"]["smile12_vs_smile6"][m] for k in ks]   # noqa: E731
    line(ax, pos, [v + 0.02 for v in share("agreement")], BLUE, "answer agreement")
    line(ax, pos, share("error_consistency"), GREEN, "error consistency", marker="^")
    line(ax, pos, [v - 0.02 for v in share("natural_slope_correlation")], ORANGE, "cue slopes", marker="s")
    line(ax, pos, share("accuracy_difference"), YELLOW, "accuracy", marker="D")
    if E37_COPIES.exists():
        cw = json.loads(E37_COPIES.read_text())["sweep"]["by_k"]
        line(ax, pos, [cw[str(k)]["share_told_apart"]["smile12_vs_smile6"]["agreement"] for k in ks], BLUE,
             "answer agreement, VLM copies", ls=(0, (1, 1)))
    ax.set_ylabel("share of subsets", fontsize=FS, color=TEXT)
    style(ax, "(a) Faces: AU12 rule vs AU6 rule told apart\n(ideal observers, E37)")


def objects_pairs(ax, data):
    sets = [("colour", "natural"), ("edge_silhouette", "texture\nremoved"), ("cue-conflict", "cue\nconflict")]
    metrics = [("answer_agreement", BLUE, "o"), ("error_consistency", GREEN, "^"), ("accuracy_difference", YELLOW, "D")]
    series = [("resnet50", 0.0, True), ("alexnet", 0.09, False), ("reference", 0.18, None)]
    for i, (key, _label) in enumerate(sets):
        for j, (m, colour, marker) in enumerate(metrics):
            for pair, shift, filled in series:
                e = data["reading_1"][pair][key][m]
                x = i + (j - 1) * 0.28 + shift - 0.09
                c = colour if filled is not None else "#9a9a9a"
                ax.plot([x, x], e["ci"], color=c, lw=0.9, zorder=2)
                ax.plot(x, e["delta"], marker=marker, ms=3.6, color=c, zorder=3,
                        markerfacecolor=c if filled in (True, None) else "white", markeredgewidth=0.8)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([label for _, label in sets], fontsize=FS, color=TEXT)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.set_ylabel("SIN copy minus IN copy\n(closer to people $>$ 0)", fontsize=FS, color=TEXT)
    style(ax, "(b) Objects: shape-biased vs texture-biased\nclassifier against people (E38)")


def objects_sweep(ax, data):
    sw = data["reading_2"]["by_k"]
    ks = sorted(int(k) for k in sw)
    pos = share_axis(ax, ks, [sw[str(k)]["lambda_min_mean"] for k in ks], "cue-conflict images added / $\\lambda_{\\min}$",
                     shown=(0, 40, 160, 640))
    share = lambda p, m, w="as_shape_bias": [sw[str(k)]["share"][p][m][w] for k in ks]   # noqa: E731
    line(ax, pos, share("resnet50", "answer_agreement"), BLUE, "_")
    line(ax, pos, share("alexnet", "answer_agreement"), BLUE, "_", ls=(0, (3, 1.5)), marker="o")
    line(ax, pos, share("alexnet", "answer_agreement", "other_way"), MUTED, "_", ls=(0, (1, 1)), marker="v")
    line(ax, pos, [v + 0.02 for v in share("resnet50", "error_consistency")], GREEN, "_", marker="^")
    line(ax, pos, share("resnet50", "accuracy_difference"), YELLOW, "_", marker="D")
    style(ax, "(c) Objects: SIN copy ranked closer to people\n(natural images plus cue-conflict, E38)")


def main() -> None:
    data = json.loads(E38.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.15), gridspec_kw={"width_ratios": [1, 1.05, 1]})
    faces(axes[0])
    objects_pairs(axes[1], data)
    objects_sweep(axes[2], data)
    from matplotlib.lines import Line2D

    def h(colour, marker, ls="-", face=None, lw=1.6):
        return Line2D([], [], color=colour, marker=marker, ls=ls, lw=lw, ms=3.8, markerfacecolor=face or colour,
                      markeredgewidth=0.8)
    handles = [h(BLUE, "o"), h(GREEN, "^"), h(ORANGE, "s"), h(YELLOW, "D"),
               h(TEXT, "o", ls="none"), h(TEXT, "o", ls="none", face="white"), h("#9a9a9a", "o", ls="none"),
               h(TEXT, None), h(TEXT, None, ls=(0, (3, 1.5))), h(MUTED, "v", ls=(0, (1, 1)))]
    labels = ["answer agreement", "error consistency", "cue slopes (faces)", "accuracy (difference)",
              "(b) ResNet-50 pair", "(b) AlexNet pair", "(b) two texture-biased ResNet-50s",
              "(c) ResNet-50 pair", "(c) AlexNet pair", "(c) AlexNet pair, ranked the other way"]
    fig.legend(handles, labels, fontsize=5.6, frameon=False, loc="lower center", ncol=5, handlelength=2.2,
               columnspacing=1.0, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.2)
    fig.savefig(OUT, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
