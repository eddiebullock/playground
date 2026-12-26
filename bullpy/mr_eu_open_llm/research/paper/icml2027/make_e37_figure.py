#!/usr/bin/env python
"""Figure for exploratory E37 (DECISIONS row 141): the share of natural-crop subsets in which each metric tells the
AU12 and AU6 copies apart, against the number of crops on which AU6 and AU12 come apart (and the subsets' lambda_min).
Reads research/reproduction/icml_e37_dissociation_sweep.json (ideal observers) and, once it exists,
icml_e37_dissociation_sweep_copies.json (the VLM copies); writes latex/fig_e37.pdf.

    /opt/anaconda3/envs/mr_eu_open_llm/bin/python research/paper/icml2027/make_e37_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IDEAL = ROOT / "research/reproduction/icml_e37_dissociation_sweep.json"
COPIES = ROOT / "research/reproduction/icml_e37_dissociation_sweep_copies.json"
OUT = HERE / "latex/fig_e37.pdf"

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = [("agreement", "answer agreement", "#257de0", "o"),
          ("natural_slope_correlation", "cue slopes", "#f47230", "s"),
          ("error_consistency", "error consistency", "#00b894", "^"),
          ("accuracy_difference", "accuracy", "#f2a600", "D")]


def panel(ax, data, title):
    sw = data["sweep"]
    ks = [int(k) for k in sw["by_k"]]
    lam = [sw["by_k"][str(k)]["lambda_min_mean"] for k in ks]
    for key, label, colour, marker in SERIES:
        y = [sw["by_k"][str(k)]["share_told_apart"]["smile12_vs_smile6"][key] for k in ks]
        offset = {"agreement": 0.02, "natural_slope_correlation": -0.02}.get(key, 0.0)
        ax.plot(ks, [v + offset for v in y], color=colour, lw=2, marker=marker, ms=4.5, label=label, zorder=3,
                markeredgecolor="white", markeredgewidth=0.6)
    ctrl = [min(sw["by_k"][str(k)]["share_told_apart"]["shortcut_vs_human"][m]
                for m in ("agreement", "error_consistency", "natural_slope_correlation")) for k in ks]
    ax.plot(ks, ctrl, color=MUTED, lw=1.2, ls=(0, (4, 2)), zorder=2, label="planted vs people's (all but accuracy)")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k}\n{l:.2f}" for k, l in zip(ks, lam)], fontsize=6.5, color=TEXT)
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=6.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, length=2, width=0.6)
    ax.set_title(title, fontsize=7, color=TEXT, loc="left")


def main() -> None:
    ideal = json.loads(IDEAL.read_text())
    sets = [(ideal, "AU12 vs AU6, ideal observers")]
    if COPIES.exists():
        sets.append((json.loads(COPIES.read_text()), "AU12 vs AU6, VLM copies"))
    fig, axes = plt.subplots(1, len(sets), figsize=(3.3 if len(sets) == 1 else 6.75, 2.35), squeeze=False)
    for ax, (data, title) in zip(axes[0], sets):
        panel(ax, data, title)
    axes[0][0].set_ylabel("share of subsets\ntold apart", fontsize=6.5, color=TEXT)
    fig.text(0.5, 0.215, "crops on which AU6 and AU12 come apart (top) and $\\lambda_{\\min}$ (bottom)", ha="center",
             fontsize=6.5, color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5.8, frameon=False, loc="lower center", ncol=2, handlelength=1.8,
               columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(OUT, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
