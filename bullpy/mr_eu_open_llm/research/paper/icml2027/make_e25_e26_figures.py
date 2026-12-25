#!/usr/bin/env python
"""Figures for exploratory E25 (photographs) and E26 (fine-tuned VLM), from their committed summaries only.

    python research/paper/icml2027/make_e25_e26_figures.py            # reads the two summaries if present
    python research/paper/icml2027/make_e25_e26_figures.py --demo     # layout check on made-up numbers,
                                                                       # stamped SYNTHETIC on the figure

fig_carriers: twelve-family residual CEA per model on the locked avatars, avatar-12 and the photographs
(basic WC and EA), against the locked human target, with the bound, the agreement between human groups and
the middle half of individual observers. fig_e26: residual CEA of the untuned and three fine-tuned
Qwen3-VL-4B models on held-out configurations (photographs and avatars), against the held-out observers.
fig_e27: the planted shortcut (E27): agreement with the human fine-tune on prototypical expressions beside
residual CEA on held-out randomised configurations, for the second seed and the shortcut copy.
fig_teaser: E28's copies of one VLM taught to call Happy on AU12 or on AU06: accuracy on prototypical expressions,
the probability of Happy on held-out randomised avatars by which smile cue is present, and the AU12-minus-AU06
difference under residual CEA, raw CEA and the Happy-row cosine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "scripts"))
import make_figures as mf  # noqa: E402  (style and palette of the paper's figures)

E25 = ROOT / "research/reproduction/icml_e25_photoreal.json"
E26 = ROOT / "research/reproduction/icml_e26_finetune.json"
E27 = ROOT / "research/reproduction/icml_e27_shortcut.json"
E28 = ROOT / "research/reproduction/icml_e28_cooccur.json"
OUT = ROOT / "research/paper/icml2027/latex"
BOUND = 0.30
MODELS = (("gemma4", "Gemma 4 E4B"), ("qwen3vl", "Qwen3-VL-8B"), ("molmo2", "Molmo2-O-7B"),
          ("qwen3vl_2b", "Qwen3-VL-2B"), ("qwen3vl_4b", "Qwen3-VL-4B"), ("gemma4_e2b", "Gemma 4 E2B"),
          ("pixtral_12b", "Pixtral-12B"), ("internvl35_8b", "InternVL3.5-8B"),
          ("gemma4_31b", "Gemma 4 31B"), ("qwen3vl_32b", "Qwen3-VL-32B"))
BASIC = (("basic_WC", "Basic emotions, WC observers"), ("basic_EA", "Basic emotions, EA observers"))
# carrier -> (marker, face, edge, offset, legend)
CARRIER = {"avatar": ("o", mf.SURFACE, mf.MUTED, -0.24, "Avatars, 25 AUs rendered"),
           "avatar12": ("s", mf.SURFACE, mf.INK2, 0.0, "Avatars, the same 12 AUs"),
           "photo": ("o", mf.BLUE, mf.BLUE, 0.24, "Photographs: Aligned")}


def entry(block, *keys):
    for k in keys:
        if block is None or k not in block:
            return None
        block = block[k]
    return block


def stamp(fig, demo):
    if demo:
        fig.text(0.5, 0.5, "SYNTHETIC", fontsize=40, color=mf.ORANGE, alpha=0.25, ha="center", va="center", rotation=20)


def draw_carriers(s, demo=False):
    mf.style()
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.9), sharey=True)
    for ax, (ds, title) in zip(axes, BASIC):
        anchor = entry(s, "anchors", ds, "locked", "observers")
        if anchor:
            ax.axvspan(anchor["q25"], anchor["q75"], color=mf.GRID, linewidth=0, zorder=0)
        human = entry(s, "human_reference", "locked", "basic")
        if human is not None:
            ax.axvline(human, color=mf.INK, linewidth=1.2, zorder=1)
        ax.axvline(BOUND, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=mf.MUTED, linewidth=0.5, zorder=1)
        for i, (m, _name) in enumerate(MODELS):
            for carrier, (marker, face, edge, dy, _) in CARRIER.items():
                block = (entry(s, "avatar", "estimates", m, ds) if carrier == "avatar" else entry(s, carrier, m, ds))
                t = entry(block, "targets", "locked")
                if t is None or not block.get("defined", True):
                    continue
                y = i + dy
                if carrier == "photo":
                    colour = {"Aligned": mf.BLUE, "Not aligned": mf.ORANGE}.get(t["outcome"], mf.INK2)
                    ax.plot(t["ci"], [y, y], color=colour, linewidth=1.2, solid_capstyle="round", zorder=2)
                    hollow = t["outcome"] == "Inconclusive"
                    ax.plot([t["residual_cea"]], [y], marker="o", markersize=4.4, linestyle="none",
                            markerfacecolor=mf.SURFACE if hollow else colour, markeredgecolor=colour, zorder=3)
                else:
                    ax.plot(t["ci"], [y, y], color=edge, linewidth=0.7, solid_capstyle="round", zorder=2)
                    ax.plot([t["residual_cea"]], [y], marker=marker, markersize=3.6, linestyle="none",
                            markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.8, zorder=3)
        ax.set_ylim(len(MODELS) - 0.4, -0.6)
        ax.set_xlim(-0.25, 0.95)
        ax.set_xticks([0, 0.3, 0.6, 0.9])
        ax.set_title(title, fontsize=7, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Residual CEA, 12 AU families")
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([n for _, n in MODELS])
    handles = [plt.Line2D([], [], marker=st[0], markerfacecolor=st[1], markeredgecolor=st[2], linestyle="none",
                          markersize=4) for st in CARRIER.values()]
    names = [st[4] for st in CARRIER.values()]
    handles += [plt.Line2D([], [], marker="o", color=mf.ORANGE, markersize=4, linewidth=1.2),
                plt.Line2D([], [], marker="o", markerfacecolor=mf.SURFACE, color=mf.INK2, markersize=4, linewidth=1.2),
                plt.Line2D([], [], color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2))),
                plt.Line2D([], [], color=mf.INK, linewidth=1.2), matplotlib.patches.Patch(color=mf.GRID, linewidth=0)]
    names += ["Photographs: Not aligned", "Photographs: Inconclusive", "Bound 0.30", "Between human groups",
              "Individual observers, middle half"]
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=6.2, bbox_to_anchor=(0.55, -0.01),
               handletextpad=0.4, columnspacing=1.3)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.3, top=0.92, wspace=0.06)
    stamp(fig, demo)
    return fig


E26_ROWS = (("base", "S2", "Untuned"), ("shuffled", "S2", "Fine-tuned, shuffled answers"),
            ("human", "S2", "Fine-tuned, people's answers"), ("permuted", "S2", "Fine-tuned, permuted cues"),
            ("permuted", "S2_sigma", "  same, against the permuted target"))


def draw_e26(s, demo=False):
    mf.style()
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.9), sharey=True)
    panels = [(c, ds) for c in ("avatar", "photo") for ds in ("basic_WC", "basic_EA")]
    for ax, (carrier, ds) in zip(axes, panels):
        obs = entry(s, "s2", ds, "observers_leave_one_out")
        if obs:
            ax.axvspan(obs["q25"], obs["q75"], color=mf.GRID, linewidth=0, zorder=0)
        ax.axvline(BOUND, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=mf.MUTED, linewidth=0.5, zorder=1)
        for i, (cond, target, _label) in enumerate(E26_ROWS):
            t = entry(s, "estimates", cond, carrier, ds, "targets", target)
            if t is None:
                continue
            colour = {"human": mf.BLUE, "permuted": mf.AQUA}.get(cond, mf.INK2)
            ax.plot(t["ci"], [i, i], color=colour, linewidth=1.2, solid_capstyle="round", zorder=2)
            ax.plot([t["residual_cea"]], [i], marker="o", markersize=4, linestyle="none", color=colour, zorder=3,
                    markerfacecolor=mf.SURFACE if target == "S2_sigma" else colour)
        ax.set_ylim(len(E26_ROWS) - 0.5, -0.6)
        ax.set_xlim(-0.3, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(f"{'Photographs' if carrier == 'photo' else 'Avatars'}, {ds.split('_')[1]}", fontsize=7, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(E26_ROWS)))
    axes[0].set_yticklabels([r[2] for r in E26_ROWS])
    fig.supxlabel("Residual CEA with held-out observers, 12 AU families, held-out configurations", fontsize=6.5, y=0.02)
    fig.subplots_adjust(left=0.27, right=0.99, bottom=0.22, top=0.88, wspace=0.08)
    stamp(fig, demo)
    return fig


E27_ROWS = (("human", "People's answers"), ("seed2", "People's answers, second seed"), ("shortcut", "Planted shortcut"))
E27_COLOUR = {"human": mf.BLUE, "seed2": mf.INK2, "shortcut": mf.ORANGE}


def draw_e27(s, demo=False):
    """Left: agreement of modal answers with the human fine-tune on emotion prototypes, per carrier.
    Right: residual CEA against held-out observers on held-out randomised configurations, per carrier and
    basic dataset (circles WC, squares EA)."""
    mf.style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.0), gridspec_kw={"width_ratios": [1, 1.3]})
    carriers = (("avatar", "Avatars"), ("photo", "Photographs"))
    names = dict(E27_ROWS)

    def heading(ax, y, text):
        ax.text(-0.02, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.8,
                fontweight="bold", color=mf.INK)

    ticks, labels = [], []
    for c, (carrier, cname) in enumerate(carriers):
        base = c * 3.4
        heading(left, base - 0.75, cname)
        for r, cond in enumerate(("seed2", "shortcut")):
            y = base + r
            ticks.append(y)
            labels.append("Second seed" if cond == "seed2" else names[cond])
            w = entry(s, "prototypes", carrier, "with_human", cond)
            if w is None:
                continue
            left.plot(w["agreement_ci"], [y, y], color=E27_COLOUR[cond], linewidth=1.2, solid_capstyle="round")
            left.plot([w["agreement"]], [y], "o", color=E27_COLOUR[cond], markersize=4)
    left.set_yticks(ticks)
    left.set_yticklabels(labels)
    left.set_ylim(max(ticks) + 0.6, -1.2)
    left.set_xlim(0, 1.02)
    left.set_xlabel("Same answer as the people's-answers copy\n(share of prototypes)", fontsize=6.5)
    left.tick_params(axis="y", length=0)
    left.spines["left"].set_visible(False)
    left.set_title("Prototypical expressions", fontsize=7, loc="left")
    obs = [entry(s, "s2", ds, "observers_leave_one_out") for ds in ("basic_WC", "basic_EA")]
    if all(obs):
        right.axvspan(min(o["q25"] for o in obs), max(o["q75"] for o in obs), color=mf.GRID, linewidth=0, zorder=0)
    right.axvline(BOUND, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    right.axvline(0, color=mf.MUTED, linewidth=0.5)
    ticks, labels = [], []
    for c, (carrier, cname) in enumerate(carriers):
        base = c * 4.4
        heading(right, base - 0.75, cname)
        for r, (cond, name) in enumerate(E27_ROWS):
            y = base + r
            ticks.append(y)
            labels.append("Second seed" if cond == "seed2" else name)
            for k, ds in enumerate(("basic_WC", "basic_EA")):
                t = entry(s, "estimates", cond, carrier, ds, "targets", "S2")
                if t is None:
                    continue
                yy = y + (-0.2 if k == 0 else 0.2)
                right.plot(t["ci"], [yy, yy], color=E27_COLOUR[cond], linewidth=1.0, solid_capstyle="round")
                right.plot([t["residual_cea"]], [yy], "o" if k == 0 else "s", color=E27_COLOUR[cond], markersize=3.4,
                           markerfacecolor=E27_COLOUR[cond] if k == 0 else mf.SURFACE)
    right.set_yticks(ticks)
    right.set_yticklabels(labels)
    right.set_ylim(max(ticks) + 0.6, -1.2)
    right.set_xlim(-0.3, 1.0)
    right.set_xlabel("Residual CEA with held-out observers\n(held-out configurations; filled WC, hollow EA)", fontsize=6.5)
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    right.set_title("Randomised facial actions", fontsize=7, loc="left")
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.27, top=0.9, wspace=0.62)
    stamp(fig, demo)
    return fig


TEASER_COLOUR = {"human": mf.INK2, "smile12": mf.BLUE, "smile6": mf.ORANGE, "shortcut": mf.AQUA}
TEASER_NAMES = {"human": "People's answers", "smile12": "Happy on AU12", "smile6": "Happy on AU6",
                "shortcut": "Planted AU17 rule"}
TEASER_GROUPS = (("neither", "Neither"), ("au06_only", "AU6\nonly"), ("au12_only", "AU12\nonly"), ("both", "Both"))
TEASER_STATS = (("residual", "Residual CEA"), ("raw", "Raw CEA"), ("happy_row", "Happy-row\ncosine"))


def draw_teaser(s, demo=False, carrier="avatar"):
    """E28 in three panels. (a) Accuracy on prototypical expressions (circles avatars, squares photographs).
    (b) Mean probability of Happy on held-out randomised avatars, by whether AU6, AU12, both or neither is
    present (basic WC design). (c) The AU12 copy minus the AU6 copy on held-out avatars, with 95% intervals,
    under each statistic against held-out observers (filled WC, hollow EA)."""
    mf.style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.75, 2.15), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})
    copies = ("human", "smile12", "smile6", "shortcut")
    for r, cond in enumerate(copies):
        for k, (pc, marker) in enumerate((("avatar", "o"), ("photo", "s"))):
            v = entry(s, "prototypes", pc, "accuracy", cond)
            if v is None:
                continue
            a.plot([v], [r + (-0.15 if k == 0 else 0.15)], marker, color=TEASER_COLOUR[cond], markersize=3.8,
                   markerfacecolor=TEASER_COLOUR[cond] if k == 0 else mf.SURFACE)
    a.set_yticks(range(len(copies)))
    a.set_yticklabels([TEASER_NAMES[x] for x in copies])
    a.set_ylim(len(copies) - 0.4, -0.6)
    a.set_xlim(0, 1.02)
    a.set_xlabel("Accuracy on prototypes\n(filled avatars, hollow photographs)", fontsize=6.5)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_title("(a) Answers", fontsize=7, loc="left")
    top = 0.0
    for j, cond in enumerate(("human", "smile12", "smile6")):
        g = entry(s, "figure_table", cond, carrier, "basic_WC")
        if g is None:
            continue
        ys = [g[k]["mean_happy"] for k, _ in TEASER_GROUPS]
        if any(y is None for y in ys):
            continue
        top = max(top, max(ys))
        b.bar([x + (j - 1) * 0.27 for x in range(len(TEASER_GROUPS))], ys, width=0.27, color=TEASER_COLOUR[cond],
              edgecolor=mf.SURFACE, linewidth=0.8, label=TEASER_NAMES[cond], zorder=2)
    b.set_xticks(range(len(TEASER_GROUPS)))
    b.set_xticklabels([name for _, name in TEASER_GROUPS], fontsize=6.3)
    b.set_ylim(0, top * 1.55 if top > 0 else 1.0)
    b.set_ylabel("P(Happy)", fontsize=6.5)
    b.set_xlabel("Smile cues present (randomised avatars)", fontsize=6.5)
    b.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.4)
    b.set_title("(b) Which cue moves Happy", fontsize=7, loc="left")
    c.axvline(0, color=mf.MUTED, linewidth=0.6)
    for r, (kind, _name) in enumerate(TEASER_STATS):
        for k, ds in enumerate(("basic_WC", "basic_EA")):
            if kind == "residual":
                d = entry(s, "paired", "e28_reading_2_smile12_minus_smile6", f"{carrier}:{ds}")
            else:
                d = entry(s, "paired_raw_and_happy_row", kind, "smile12_minus_smile6", f"{carrier}:{ds}")
            if d is None:
                continue
            y = r + (-0.15 if k == 0 else 0.15)
            c.plot(d["ci"], [y, y], color=mf.INK, linewidth=1.0, solid_capstyle="round")
            c.plot([d["difference"]], [y], "o" if k == 0 else "s", color=mf.INK, markersize=3.4,
                   markerfacecolor=mf.INK if k == 0 else mf.SURFACE)
    c.set_yticks(range(len(TEASER_STATS)))
    c.set_yticklabels([name for _, name in TEASER_STATS])
    c.set_ylim(len(TEASER_STATS) - 0.4, -0.6)
    c.set_xlabel("AU12 copy minus AU6 copy\n(filled WC, hollow EA observers)", fontsize=6.5)
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_title("(c) What each statistic sees", fontsize=7, loc="left")
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.3, top=0.88, wspace=0.75)
    stamp(fig, demo)
    return fig


def demo_e27():
    t = lambda v: {"residual_cea": v, "ci": [v - 0.06, v + 0.06]}  # noqa: E731
    s = {"s2": {ds: {"observers_leave_one_out": {"q25": 0.65, "q75": 0.78}} for ds in ("basic_WC", "basic_EA")},
         "estimates": {}, "prototypes": {}}
    for cond, v in (("human", 0.55), ("seed2", 0.53), ("shortcut", 0.2)):
        for carrier in ("avatar", "photo"):
            for ds in ("basic_WC", "basic_EA"):
                s["estimates"].setdefault(cond, {}).setdefault(carrier, {})[ds] = {"targets": {"S2": t(v - 0.08 * (ds == "basic_EA"))}}
    for carrier in ("avatar", "photo"):
        s["prototypes"][carrier] = {"with_human": {"seed2": {"agreement": 0.9, "agreement_ci": [0.82, 0.96]},
                                                   "shortcut": {"agreement": 0.88, "agreement_ci": [0.8, 0.95]}}}
    return s


def demo_e25():
    import numpy as np

    rng = np.random.default_rng(0)
    t = lambda v: {"targets": {"locked": {"residual_cea": v, "ci": [v - 0.05, v + 0.05],  # noqa: E731
                                          "outcome": "Aligned" if v >= 0.3 else "Inconclusive"}}, "defined": True}
    s = {"anchors": {ds: {"locked": {"observers": {"q25": 0.68, "q75": 0.8}}} for ds, _ in BASIC},
         "human_reference": {"locked": {"basic": 0.824}}, "photo": {}, "avatar12": {}, "avatar": {"estimates": {}}}
    for m, _ in MODELS:
        for ds, _ in BASIC:
            a = float(rng.uniform(0, 0.5))
            s["avatar"]["estimates"].setdefault(m, {})[ds] = t(a)
            s["avatar12"].setdefault(m, {})[ds] = t(a + float(rng.normal(0, 0.05)))
            s["photo"].setdefault(m, {})[ds] = t(a + float(rng.normal(0.05, 0.1)))
    return s


def demo_e26():
    t = lambda v: {"residual_cea": v, "ci": [v - 0.06, v + 0.06]}  # noqa: E731
    s = {"s2": {ds: {"observers_leave_one_out": {"q25": 0.65, "q75": 0.78}} for ds in ("basic_WC", "basic_EA")}, "estimates": {}}
    values = {"base": (0.3, 0.3), "shuffled": (0.25, 0.25), "human": (0.6, 0.5), "permuted": (0.05, 0.55)}
    for cond, (to_s2, to_sigma) in values.items():
        for carrier in ("avatar", "photo"):
            for ds in ("basic_WC", "basic_EA"):
                s["estimates"].setdefault(cond, {}).setdefault(carrier, {})[ds] = {
                    "targets": {"S2": t(to_s2), "S2_sigma": t(to_sigma)}}
    return s


def demo_teaser():
    """Made-up numbers in the shape of E28's summary, only to check the layout."""
    groups = {"human": (0.01, 0.03, 0.30, 0.55), "smile12": (0.01, 0.01, 0.60, 0.62), "smile6": (0.01, 0.58, 0.01, 0.60)}
    s = {"prototypes": {pc: {"accuracy": {"human": 0.78 - d, "smile12": 0.76 - d, "smile6": 0.75 - d, "shortcut": 0.77 - d}}
                        for pc, d in (("avatar", 0.0), ("photo", 0.05))},
         "figure_table": {m: {"avatar": {"basic_WC": {k: {"mean_happy": v, "n_rows": 100}
                                                      for (k, _), v in zip(TEASER_GROUPS, vals)}}}
                          for m, vals in groups.items()},
         "paired": {"e28_reading_2_smile12_minus_smile6": {"avatar:basic_WC": {"difference": 0.06, "ci": [-0.05, 0.17]},
                                                            "avatar:basic_EA": {"difference": 0.02, "ci": [-0.08, 0.12]}}},
         "paired_raw_and_happy_row": {
             "raw": {"smile12_minus_smile6": {"avatar:basic_WC": {"difference": 0.35, "ci": [0.22, 0.47]},
                                              "avatar:basic_EA": {"difference": 0.33, "ci": [0.2, 0.45]}}},
             "happy_row": {"smile12_minus_smile6": {"avatar:basic_WC": {"difference": 0.9, "ci": [0.7, 1.05]},
                                                    "avatar:basic_EA": {"difference": 0.7, "ci": [0.5, 0.88]}}}}}
    return s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)
    jobs = []
    if args.demo:
        jobs = [("fig_carriers_demo", draw_carriers(demo_e25(), True)), ("fig_e26_demo", draw_e26(demo_e26(), True)),
                ("fig_e27_demo", draw_e27(demo_e27(), True)), ("fig_teaser_demo", draw_teaser(demo_teaser(), True))]
    else:
        if E25.exists():
            jobs.append(("fig_carriers", draw_carriers(json.loads(E25.read_text()))))
        if E26.exists():
            jobs.append(("fig_e26", draw_e26(json.loads(E26.read_text()))))
        if E27.exists():
            jobs.append(("fig_e27", draw_e27(json.loads(E27.read_text()))))
        if E28.exists():
            jobs.append(("fig_teaser", draw_teaser(json.loads(E28.read_text()))))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in jobs:
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None, dpi=200)
        plt.close(fig)
        print("wrote", args.out / f"{name}.pdf")


if __name__ == "__main__":
    main()
