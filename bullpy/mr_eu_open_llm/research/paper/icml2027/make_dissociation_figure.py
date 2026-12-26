#!/usr/bin/env python
"""Figure: detection of cue use depends on items where the cues come apart, in faces (E37, DECISIONS row 141) and in
objects (E38, row 142), with the detection count (row 147), and in language only through accuracy (E40, rows 144 and
145). Reads the pinned outputs; writes latex/fig_dissociation.pdf.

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
E40 = ROOT / "research/reproduction/icml_e40_nli_seeds.json"
E40_POST = ROOT / "research/reproduction/icml_e40_posthoc.json"
COUNT = ROOT / "research/reproduction/icml_detection_count.json"
E44 = ROOT / "research/reproduction/icml_e44_restricted_input.json"
OUT = HERE / "latex/fig_dissociation.pdf"
OUT_SWEEP = HERE / "latex/fig_e38_sweep.pdf"        # appendix copy of the sweep once E44 takes panel (a)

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
    style(ax, "(d) Faces: AU12 rule vs AU6 rule told apart\n(ideal observers)")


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
    ax.set_ylabel("SIN network minus IN network\n(closer to people $>$ 0)", fontsize=FS, color=TEXT)
    style(ax, "(b) Objects: shape-biased vs texture-biased\nclassifier against people")


def objects_sweep(ax, data, letter="(a) "):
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
    if COUNT.exists():                        # k* from the two sets' mean differences, placed between grid points
        count = json.loads(COUNT.read_text())["e38"]["pairs"]
        for pair, ls in (("resnet50", "-"), ("alexnet", (0, (3, 1.5)))):
            k = count[pair]["answer_agreement"]["k_star"]
            i = max(j for j, kk in enumerate(ks) if kk <= k)
            x = i + (k - ks[i]) / (ks[i + 1] - ks[i])
            ax.plot([x, x], [0.3, 0.7], color=TEXT, lw=0.8, ls=ls, zorder=4)
            ax.text(x, 0.74, "$k^*$", fontsize=5.6, color=TEXT, ha="center", va="bottom")
    style(ax, f"{letter}Objects: SIN network ranked closer to people\n(natural images plus cue-conflict)")


def objects_restricted(ax, data):
    """E44: per network, the blur system minus the tile system against people (positive: blur closer), held-out
    natural images and cue-conflict images; grey: the two tile systems (same cue use)."""
    groups = [("colour_heldout", "answer_agreement", BLUE, "o"), ("colour_heldout", "error_consistency", GREEN, "^"),
              ("cue-conflict", "answer_agreement", BLUE, "o"), ("cue-conflict", "error_consistency", GREEN, "^")]
    names = list(data["networks"])
    n = len(names)
    for g, (set_name, m, colour, marker) in enumerate(groups):
        for i, name in enumerate(names):
            x = g + (i / max(n - 1, 1) - 0.5) * 0.36 - 0.08
            e = data["networks"][name]["sets"][set_name]["pair_B_vs_T"][m]
            ax.plot([x, x], e["ci"], color=colour, lw=0.5, alpha=0.6, zorder=2)
            ax.plot(x, e["delta"], marker=marker, ms=2.4, color=colour, zorder=3, markeredgewidth=0)
            r = data["networks"][name]["sets"][set_name]["reference_T_vs_T2"][m]
            ax.plot(x + 0.2, r["delta"], marker=marker, ms=2.0, color="#9a9a9a", zorder=2, markeredgewidth=0)
        margin = data["margins"][m]
        ax.plot([g - 0.3, g + 0.3], [margin, margin], color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
        share = data["across_networks"]["pair"][set_name][m]["as_expected"]["share"]
        ax.text(g, 0.97, f"{round(share * n)}/{n}", transform=ax.get_xaxis_transform(), fontsize=5.6, color=TEXT,
                ha="center", va="top")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))          # room for the counts above the points
    ax.set_xticks([0.5, 2.5])
    ax.set_xticklabels(["natural (held out)", "cue conflict"], fontsize=FS, color=TEXT)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("blur system minus tile system\n(closer to people $>$ 0)", fontsize=FS, color=TEXT)
    style(ax, f"(a) Objects: cue use fixed by the input,\n{n} classifiers matched on accuracy")


def language(ax):
    s = json.loads(E40.read_text())["sets"]["mnli_five_annotators"]
    post = json.loads(E40_POST.read_text())["1_accuracy_channel_co_occurring"]
    groups = [("co-occurring\n(9,788)", lambda m: s["reading_2_co_occurring"][m]),
              ("same, given\naccuracy", lambda m: post.get(f"partial_{m}")),
              ("dissociating\n(27)", lambda m: s["reading_2_dissociating"][m])]
    metrics = [("answer_agreement", BLUE, "o"), ("error_consistency", GREEN, "^"), ("accuracy_difference", YELLOW, "D")]
    for i, (_label, get) in enumerate(groups):
        for j, (m, colour, marker) in enumerate(metrics):
            e = get(m)
            if e is None:
                continue
            x = i + (j - 1) * 0.22
            ax.plot([x, x], e["ci"], color=colour, lw=0.9, zorder=2)
            ax.plot(x, e["rho"], marker=marker, ms=3.6, color=colour, zorder=3, markeredgewidth=0.8,
                    markerfacecolor=colour if i != 1 else "white")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _ in groups], fontsize=5.8, color=TEXT)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(-0.4, 0.6)
    ax.set_ylabel("Spearman's $\\rho$ with\nHANS accuracy", fontsize=FS, color=TEXT)
    style(ax, "(c) Language: BERT seeds' overlap\nreliance against people")


def main() -> None:
    data = json.loads(E38.read_text())
    fig, grid = plt.subplots(2, 2, figsize=(6.75, 3.7))
    axes = grid.ravel()
    restricted = json.loads(E44.read_text()) if E44.exists() else None
    if restricted:                                   # row 162: objects first, faces last
        objects_restricted(axes[0], restricted)
    else:
        objects_sweep(axes[0], data)
    objects_pairs(axes[1], data)
    language(axes[2])
    faces(axes[3])
    from matplotlib.lines import Line2D

    def h(colour, marker, ls="-", face=None, lw=1.6):
        return Line2D([], [], color=colour, marker=marker, ls=ls, lw=lw, ms=3.8, markerfacecolor=face or colour,
                      markeredgewidth=0.8)
    metrics = [(h(BLUE, "o"), "answer agreement"), (h(GREEN, "^"), "error consistency"),
               (h(ORANGE, "s"), "cue slopes (faces)"), (h(YELLOW, "D"), "accuracy (difference)")]
    if restricted:
        panel_a = [(h("#9a9a9a", "o", ls="none"), "(a) two tile systems (same cue use)"),
                   (h(MUTED, None, ls=(0, (2, 1.5)), lw=0.8), "(a) margin")]
    else:
        panel_a = [(h(TEXT, None), "(a) ResNet-50 pair"), (h(TEXT, None, ls=(0, (3, 1.5))), "(a) AlexNet pair"),
                   (h(MUTED, "v", ls=(0, (1, 1))), "(a) AlexNet pair, ranked the other way")]
    panel_b = [(h(TEXT, "o", ls="none"), "(b) ResNet-50 pair"), (h(TEXT, "o", ls="none", face="white"), "(b) AlexNet pair"),
               (h("#9a9a9a", "o", ls="none"), "(b) two texture-biased ResNet-50s")]
    panel_c = [(h(TEXT, "o", ls="none", face="white"), "(c) partial, given accuracy (post hoc)")]
    handles, labels = zip(*(metrics + panel_a + panel_b + panel_c))
    fig.legend(handles, labels, fontsize=5.6, frameon=False, loc="lower center", ncol=4, handlelength=2.2,
               columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.0, h_pad=1.0)
    fig.savefig(OUT, bbox_inches="tight")
    print(OUT)
    if restricted:
        from matplotlib.lines import Line2D as L2
        f2, ax2 = plt.subplots(figsize=(3.3, 2.2))
        objects_sweep(ax2, data, letter="")
        ax2.set_ylabel("share of subsets", fontsize=FS, color=TEXT)
        f2.legend([L2([], [], color=BLUE, marker="o", lw=1.6, ms=3.8), L2([], [], color=BLUE, marker="o", lw=1.6, ms=3.8, ls=(0, (3, 1.5))),
                   L2([], [], color=MUTED, marker="v", lw=1.6, ms=3.8, ls=(0, (1, 1))), L2([], [], color=GREEN, marker="^", lw=1.6, ms=3.8),
                   L2([], [], color=YELLOW, marker="D", lw=1.6, ms=3.8)],
                  ["agreement, ResNet-50 pair", "agreement, AlexNet pair", "AlexNet pair, other way",
                   "error consistency, ResNet-50", "accuracy, ResNet-50"],
                  fontsize=5.4, frameon=False, loc="lower center", ncol=2, handlelength=3.2, bbox_to_anchor=(0.5, -0.02))
        f2.tight_layout(rect=(0, 0.16, 1, 1))
        f2.savefig(OUT_SWEEP, bbox_inches="tight")
        print(OUT_SWEEP)


if __name__ == "__main__":
    main()
