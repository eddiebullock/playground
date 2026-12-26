#!/usr/bin/env python
"""Figure: across ImageNet classifiers, agreement with people on natural images against shape bias and accuracy, and
on images without texture (E41, DECISIONS row 146). Reads the pinned output; writes latex/fig_e41.pdf.

    /opt/anaconda3/envs/mr_eu_open_llm/bin/python research/paper/icml2027/make_e41_figure.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E41 = ROOT / "research/reproduction/icml_e41_many_classifiers.json"
OUT = HERE / "latex/fig_e41.pdf"

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
FS = 6.5


def style(ax, title, xlabel, ylabel):
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, length=2, width=0.6, labelsize=FS)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(TEXT)
    ax.set_title(title, fontsize=6.6, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=FS, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=FS, color=TEXT)


def rho_text(r, name="ρ"):
    lo, hi = r["ci"]
    return f"{name} {r['rho']:.2f} [{lo:.2f}, {hi:.2f}]"


def scatter(ax, xs, ys, sin):
    for x, y, s in zip(xs, ys, sin):
        ax.scatter(x, y, s=16 if s else 11, color=ORANGE if s else BLUE, edgecolor="white", linewidth=0.5, zorder=3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=E41)
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    d = json.loads(a.input.read_text(encoding="utf-8"))
    names = list(d["models"])
    sb = [d["models"][m]["shape_bias"] for m in names]
    sin = ["SIN" in m for m in names]
    col = [d["models"][m]["colour"] for m in names]
    edge = [d["models"][m]["edge_silhouette"] for m in names]
    r1, r3 = d["reading_1_2_colour"], d["reading_3_edge_silhouette"]

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.05), constrained_layout=True)
    ax = axes[0]
    scatter(ax, sb, [c["answer_agreement"] for c in col], sin)
    style(ax, f"(a) Colour images\n{rho_text(r1['answer_agreement'])}; given accuracy "
              f"{r1['partial_answer_agreement']['rho']:.2f}", "Shape bias (cue-conflict images)", "Answer agreement with people")
    ax = axes[1]
    scatter(ax, [c["accuracy"] for c in col], [c["answer_agreement"] for c in col], sin)
    style(ax, f"(b) Colour images\naccuracy vs shape bias: {rho_text(r1['accuracy'])}", "Accuracy", "Answer agreement with people")
    ax = axes[2]
    scatter(ax, sb, [e["answer_agreement"] for e in edge], sin)
    style(ax, f"(c) Edge and silhouette images\n{rho_text(r3['answer_agreement'])}", "Shape bias (cue-conflict images)",
          "Answer agreement with people")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=BLUE, markeredgecolor="white", label="trained on ImageNet"),
         plt.Line2D([], [], ls="", marker="o", ms=4.6, color=ORANGE, markeredgecolor="white",
                    label="trained on Stylized-ImageNet (E38)")]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=FS, frameon=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output)
    print(a.output)


if __name__ == "__main__":
    main()
