"""Figures for the ICML 2027 draft, built from locked outputs only.

fig_cea.pdf (main text, one column)
  Residual CEA, the preregistered statistic, per model and dataset, with the
  stimulus-bootstrap 95% interval, the 0.30 bound, the human reference for that
  dataset and the preregistered decision. Sources: the frozen A4 and A9 summaries.
fig_all.pdf (main text, both columns)
  Residual CEA for every model run through Stage 3's designs: the two eligible models
  (preregistered decisions), Molmo2 (A10.1, descriptive rule reading) and the five models of
  A10.2 (decided under A10's gates), on all five datasets, with the outcome shown by colour and
  shape. Behind them: the 0.30 bound, the human reference, the middle half of individual
  observers (E11, A4 datasets) and the textbook prototype matrix (E16, basic datasets); below
  them, the face classifier (A10.7, descriptive). Matrices with no response variation (E16) are
  marked undefined instead of plotted.
fig_gap.pdf (appendix)
  The same residual CEA against answer agreement on the same renders, corrected for
  noise (E3, exploratory, defined in DECISIONS 2026-12-13 before it ran). Cue alignment
  is left uncorrected, so the correction can only narrow the gap between the two.
  (The two were panels (a) and (b) of one figure until the second internal review of
  2026-12-22 asked for the preregistered panel at column width and the other in the appendix.)

Run from the repository root:
  python research/paper/icml2027/make_icml_figures.py [--out DIR]

Writes fig_all, fig_cea and fig_gap (PDF and PNG) and fig_sources.json (sha256 of
every input and of this script) to DIR, by default research/paper/icml2027/latex. No value
is typed in by hand: every plotted number is read from the files named in SOURCES.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "scripts"))
import make_figures as mf  # noqa: E402  (style and palette of the NHB figures)

SOURCES = {
    "a4": ROOT / "results" / "a4" / "summary.json",
    "a9": ROOT / "results" / "a9" / "summary.json",
    "e3": ROOT / "research" / "reproduction" / "icml_e3_answer_ceiling.json",
    # fig_all: every model that reached Stage 3's designs, and the anchors on the same scale
    "molmo2_a4": ROOT / "results" / "a10" / "summary" / "molmo2_a4.json",
    "molmo2_a9": ROOT / "results" / "a10" / "summary" / "molmo2_a9.json",
    "stage_b_a4": ROOT / "results" / "a10" / "summary" / "stage_b_a4.json",
    "stage_b_a9": ROOT / "results" / "a10" / "summary" / "stage_b_a9.json",
    "classifier": ROOT / "results" / "a10" / "summary" / "classifier.json",
    "e11": ROOT / "research" / "reproduction" / "icml_e11_cea_anchors.json",
    "e16": ROOT / "research" / "reproduction" / "icml_e16_decomposition.json",
}
DEFAULT_OUT = ROOT / "research" / "paper" / "icml2027" / "latex"
SESOI = mf.SESOI_CFA  # 0.30, checked against scripts/a4_design.py by the NHB tests

# (dataset key in E3, short label, source)
DATASETS = (
    ("basic_WC", "Basic, WC", "a4"),
    ("basic_EA", "Basic, EA", "a4"),
    ("liu_WC", "Basic, 2nd sample", "a9"),
    ("conversational_WC", "Conversational, WC", "a4"),
    ("conversational_EA", "Conversational, EA", "a4"),
)
MODELS = ("gemma4", "qwen3vl")  # the Stage 3 family; Molmo2 was not eligible
# label text, x offset, y offset, horizontal alignment, vertical alignment (placed by eye, Gemma 4 only)
POINT_LABELS = {"basic_WC": ("WC", -0.025, 0.0, "right", "center"), "basic_EA": ("EA", 0.025, 0.01, "left", "bottom"),
                "liu_WC": ("2nd", 0.02, 0.014, "left", "bottom"),
                "conversational_WC": ("Conv. WC", -0.025, -0.012, "right", "top"),
                "conversational_EA": ("Conv. EA", 0.025, -0.012, "left", "top")}
# Qwen3-VL's points, labelled too (an independent review found them unlabelled).
QWEN_LABELS = {"basic_WC": ("WC", 0.025, -0.01, "left", "top"), "basic_EA": ("EA", 0.025, 0.012, "left", "bottom"),
               "liu_WC": ("2nd", 0.025, -0.012, "left", "top"),
               "conversational_WC": ("Conv. WC", 0.025, -0.012, "left", "top"),
               "conversational_EA": ("Conv. EA", -0.025, 0.012, "right", "bottom")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    data = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    if not data["e3"].get("exploratory"):
        raise SystemExit("E3 output is not marked exploratory")
    rows = []
    for ds, label, src in DATASETS:
        for m in MODELS:
            if src == "a4":
                e = data["a4"]["datasets"][ds][m]
                task = ds.split("_")[0]
                human = data["a4"]["human_reference"][f"{task}_residual"]
            else:
                e = data["a9"]["models"][m]
                human = data["a9"]["human_reference"]["basic_WC"]["residual"]
            e3 = data["e3"]["datasets"][ds][m]
            if e3["decision_locked"] != e["decision"]:
                raise SystemExit(f"E3 copy of the decision differs from the locked file: {ds} {m}")
            rows.append({
                "dataset": ds, "label": label, "model": m,
                "cea": e["residual"]["cfa"], "ci": e["residual"]["ci"], "decision": e["decision"],
                "human": human,
                "answer_r": e3["output_r_over_ceiling"], "answer_ci": e3["output_r_over_ceiling_ci"],
            })
    return rows, data


def _legend(fig, y=0.0):
    handles = [plt.Line2D([], [], marker=mf._model_style(m)[1], color=mf._model_style(m)[0], linestyle="none",
                          markersize=4.8) for m in MODELS]
    names = [mf._model_name(m) for m in MODELS]
    handles.append(plt.Line2D([], [], color=mf.INK, linewidth=1.4))
    names.append("Human reference")
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, y), handlelength=1.6,
               handletextpad=0.4, columnspacing=1.2)


def draw_cea(rows):
    """Residual CEA per model and dataset, at the width of one column (3.25 in), printed at 100%."""
    mf.style()
    fig = plt.figure(figsize=(3.25, 2.55))
    axa = fig.add_axes([0.285, 0.215, 0.5, 0.745])
    for i, r in enumerate(rows):
        colour, marker = mf._model_style(r["model"])
        axa.plot(r["ci"], [i, i], color=colour, linewidth=1.5, solid_capstyle="round")
        axa.plot([r["cea"]], [i], marker=marker, markersize=4.8, linestyle="none", color=colour,
                 markeredgecolor=mf.SURFACE, markeredgewidth=0.6)
        # the preregistered outcome, in a column to the right of the axes
        axa.text(1.03, i, r["decision"], ha="left", va="center", fontsize=6.5, color=mf.INK,
                 transform=axa.get_yaxis_transform())
    for g in range(len(DATASETS)):
        idx = [2 * g, 2 * g + 1]
        h = rows[idx[0]]["human"]
        axa.plot([h, h], [idx[0] - 0.42, idx[1] + 0.42], color=mf.INK, linewidth=1.4)
        if g:
            axa.axhline(idx[0] - 0.5, color=mf.GRID, linewidth=0.6)
    axa.axvline(0, color=mf.INK2, linewidth=0.6)
    axa.axvline(SESOI, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    axa.text(SESOI + 0.02, -0.95, "bound 0.30", fontsize=6.5, color=mf.INK2, va="center")
    axa.set_yticks([2 * g + 0.5 for g in range(len(DATASETS))])
    axa.set_yticklabels([lab.replace("Conversational", "Conv.") for _, lab, _ in DATASETS])
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(len(rows) - 0.5, -1.5)
    axa.set_xlim(-0.33, 1.0)
    axa.spines["bottom"].set_bounds(-0.25, 1.0)
    axa.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
    axa.set_xticklabels(["\u22120.25", "0", "0.25", "0.5", "0.75", "1"])
    mf.hgrid(axa, "x")
    axa.set_xlabel("Residual CEA with people's cue effects")
    _legend(fig)
    return fig


def draw_gap(rows):
    """Cue alignment against noise-corrected answer agreement on the same renders (E3, exploratory)."""
    mf.style()
    fig = plt.figure(figsize=(3.25, 3.05))
    axb = fig.add_axes([0.17, 0.2, 0.78, 0.76])
    lim = (-0.3, 0.62)
    axb.axhline(SESOI, color=mf.INK2, linewidth=0.6, linestyle=(0, (1, 2)))
    axb.text(lim[0] + 0.02, SESOI + 0.012, "bound 0.30", fontsize=6.5, color=mf.INK2, va="bottom")
    axb.axhline(0, color=mf.GRID, linewidth=0.6)
    axb.axvline(0, color=mf.GRID, linewidth=0.6)
    for r in rows:
        colour, marker = mf._model_style(r["model"])
        axb.plot(r["answer_ci"], [r["cea"], r["cea"]], color=colour, linewidth=1.0, alpha=0.8)
        axb.plot([r["answer_r"], r["answer_r"]], r["ci"], color=colour, linewidth=1.0, alpha=0.8)
        axb.plot([r["answer_r"]], [r["cea"]], marker=marker, markersize=4.8, linestyle="none", color=colour,
                 markeredgecolor=mf.SURFACE, markeredgewidth=0.6)
        text, dx, dy, ha, va = (POINT_LABELS if r["model"] == "gemma4" else QWEN_LABELS)[r["dataset"]]
        axb.text(r["answer_r"] + dx, r["cea"] + dy, text, fontsize=6.0, color=mf.INK2, ha=ha, va=va)
    axb.set_xlim(*lim)
    axb.set_ylim(*lim)
    axb.set_aspect("equal", adjustable="box")
    axb.set_xticks([-0.25, 0, 0.25, 0.5])
    axb.set_yticks([-0.25, 0, 0.25, 0.5])
    axb.set_xticklabels(["\u22120.25", "0", "0.25", "0.5"])
    axb.set_yticklabels(["\u22120.25", "0", "0.25", "0.5"])
    axb.set_xlabel("Answer agreement, noise-corrected r")
    axb.set_ylabel("Residual CEA")
    handles = [plt.Line2D([], [], marker=mf._model_style(m)[1], color=mf._model_style(m)[0], linestyle="none",
                          markersize=4.8) for m in MODELS]
    fig.legend(handles, [mf._model_name(m) for m in MODELS], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, handletextpad=0.4, columnspacing=1.4)
    return fig


# ---------------------------------------------------------------- fig_all

# (key, row label). The two eligible models first, then Molmo2, then A10.2's five models.
ALL_MODELS = (
    ("gemma4", "Gemma 4 E4B"),
    ("qwen3vl", "Qwen3-VL-8B"),
    ("molmo2", "Molmo2-O-7B*"),
    ("qwen3vl_2b", "Qwen3-VL-2B\u2020"),
    ("qwen3vl_4b", "Qwen3-VL-4B\u2020"),
    ("gemma4_e2b", "Gemma 4 E2B\u2020"),
    ("pixtral_12b", "Pixtral-12B\u2020"),
    ("internvl35_8b", "InternVL3.5-8B\u2020"),
)
E16_KEY = {"liu_WC": "second_sample"}
# outcome -> (face colour, edge colour, marker, legend text)
OUTCOME_STYLE = {
    "Aligned": (mf.BLUE, mf.SURFACE, "o", "Aligned"),
    "Not aligned": (mf.ORANGE, mf.SURFACE, "s", "Not aligned on these renders"),
    "Inconclusive": (mf.SURFACE, mf.INK2, "o", "Inconclusive"),
}


def _short_outcome(text):
    """'Not aligned on these renders (A10)' and the like -> one of the three outcomes."""
    for key in ("Not aligned", "Aligned", "Inconclusive"):
        if text.startswith(key):
            return key
    raise SystemExit(f"unknown outcome: {text}")


def load_all(data=None):
    """One row per model and dataset, from the locked files only, checked against E16's copies."""
    if data is None:
        data = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    if not (data["e11"].get("exploratory") and data["e16"].get("exploratory")):
        raise SystemExit("E11 or E16 output is not marked exploratory")
    rows = []
    for ds, label, src in DATASETS:
        e16 = data["e16"]["datasets"][E16_KEY.get(ds, ds)]
        for m, _ in ALL_MODELS:
            if m in MODELS:
                e = data["a4"]["datasets"][ds][m] if src == "a4" else data["a9"]["models"][m]
                value, ci, outcome, basis = e["residual"]["cfa"], e["residual"]["ci"], e["decision"], "preregistered"
            elif m == "molmo2":
                part = data["molmo2_a4"] if src == "a4" else data["molmo2_a9"]
                e = part["molmo2"][ds]["rule_reading_descriptive"]
                value, ci, outcome, basis = e["value"], e["ci"], e["outcome"], "descriptive"
            else:
                part = data["stage_b_a4"] if src == "a4" else data["stage_b_a9"]
                e = part["datasets"][ds][m]
                value, ci, outcome, basis = e["residual"]["cfa"], e["residual"]["ci"], e["outcome"], "A10 gates"
            check = e16["models"][m]
            if abs(check["stored_residual_cea"] - value) > 1e-9 or check["stored_outcome"] != outcome:
                raise SystemExit(f"E16's copy differs from the locked file: {ds} {m}")
            rows.append({"dataset": ds, "model": m, "cea": value, "ci": list(ci), "outcome": _short_outcome(outcome),
                         "basis": basis, "defined": bool(check["defined"])})
    clf = {ds: data["classifier"]["datasets"][ds]["soft"]["residual"] for ds in data["classifier"]["datasets"]}
    anchors = {}
    for ds, _, src in DATASETS:
        task = "basic" if src == "a9" else ds.split("_")[0]
        human = (data["a4"]["human_reference"][f"{task}_residual"] if src == "a4"
                 else data["a9"]["human_reference"]["basic_WC"]["residual"])
        obs = data["e11"]["individual_observers"].get(ds)
        proto = data["e16"]["datasets"][E16_KEY.get(ds, ds)]["prototype_matrix"]["residual_cea"] if task == "basic" else None
        anchors[ds] = {"human": human, "observers_iqr": [obs["subjects"]["q25"], obs["subjects"]["q75"]] if obs else None,
                       "prototype": proto,
                       "classifier": {"cea": clf[ds]["cfa"], "ci": list(clf[ds]["ci"])} if ds in clf else None}
    return rows, anchors


def draw_all(rows, anchors):
    """Residual CEA for every model on every dataset, across both columns (6.75 in), printed at 100%."""
    mf.style()
    fig = plt.figure(figsize=(6.75, 2.6))
    n = len(ALL_MODELS)
    clf_y = n + 0.55  # the classifier row, set apart below the models
    left, right, gap, bottom, top = 0.128, 0.995, 0.014, 0.25, 0.9
    width = (right - left - gap * (len(DATASETS) - 1)) / len(DATASETS)
    lim = (-0.2, 0.86)
    for g, (ds, label, _) in enumerate(DATASETS):
        ax = fig.add_axes([left + g * (width + gap), bottom, width, top - bottom])
        a = anchors[ds]
        if a["observers_iqr"]:
            ax.axvspan(*a["observers_iqr"], color=mf.GRID, linewidth=0, zorder=0)
        ax.axvline(a["human"], color=mf.INK, linewidth=1.2, zorder=1)
        if a["prototype"] is not None:
            ax.axvline(a["prototype"], color=mf.INK2, linewidth=0.8, linestyle=(0, (1, 1.6)), zorder=1)
        ax.axvline(SESOI, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=mf.MUTED, linewidth=0.5, zorder=1)
        ax.axhline(2.5, color=mf.GRID, linewidth=0.6, zorder=0)  # eligible models and Molmo2 above, A10.2 below
        for i, (m, _) in enumerate(ALL_MODELS):
            r = next(x for x in rows if x["dataset"] == ds and x["model"] == m)
            if not r["defined"]:
                ax.text(0.15, i, "undefined", fontsize=5.8, color=mf.INK2, va="center", ha="center", style="italic",
                        zorder=4, bbox={"facecolor": mf.SURFACE, "edgecolor": "none", "pad": 0.6})
                continue
            face, edge, marker, _ = OUTCOME_STYLE[r["outcome"]]
            line = mf.INK2 if r["outcome"] == "Inconclusive" else face
            ax.plot(r["ci"], [i, i], color=line, linewidth=1.3, solid_capstyle="round", zorder=2)
            ax.plot([r["cea"]], [i], marker=marker, markersize=4.6, linestyle="none", markerfacecolor=face,
                    markeredgecolor=edge, markeredgewidth=0.9 if r["outcome"] == "Inconclusive" else 0.6, zorder=3)
        if a["classifier"]:
            c = a["classifier"]
            ax.plot(c["ci"], [clf_y, clf_y], color=mf.INK, linewidth=1.3, solid_capstyle="round", zorder=2)
            ax.plot([c["cea"]], [clf_y], marker="D", markersize=3.8, linestyle="none", color=mf.INK,
                    markeredgecolor=mf.SURFACE, markeredgewidth=0.5, zorder=3)
        ax.set_ylim(clf_y + 0.75, -0.75)
        ax.set_xlim(*lim)
        ax.set_xticks([0, 0.3, 0.6])
        ax.set_xticklabels(["0", "0.3", "0.6"])
        ax.set_title(label, fontsize=7, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if g == 0:
            ax.set_yticks(list(range(n)) + [clf_y])
            ax.set_yticklabels([lab for _, lab in ALL_MODELS] + ["Face classifier*"])
        else:
            ax.set_yticks([])
        if g == 2:
            ax.set_xlabel("Residual CEA with people's cue effects")
    handles = [plt.Line2D([], [], marker=st[2], markerfacecolor=st[0], markeredgecolor=st[1] if k != "Aligned" and
                          k != "Not aligned" else st[0], markeredgewidth=0.9, color=st[0] if k != "Inconclusive"
                          else mf.INK2, linewidth=1.3, markersize=4.6) for k, st in OUTCOME_STYLE.items()]
    names = [st[3] for st in OUTCOME_STYLE.values()]
    handles += [plt.Line2D([], [], color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2))),
                plt.Line2D([], [], color=mf.INK, linewidth=1.2),
                matplotlib.patches.Patch(color=mf.GRID, linewidth=0),
                plt.Line2D([], [], color=mf.INK2, linewidth=0.8, linestyle=(0, (1, 1.6)))]
    names += ["Bound 0.30", "Between human samples", "Individual observers, middle half", "Textbook prototype matrix"]
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(0.56, -0.005), handlelength=1.8,
               handletextpad=0.4, columnspacing=1.6, fontsize=6.3)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows, data = load()
    all_rows, anchors = load_all(data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in (("fig_all", draw_all(all_rows, anchors)), ("fig_cea", draw_cea(rows)),
                      ("fig_gap", draw_gap(rows))):
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)
    record = {
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__).resolve()),
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in SOURCES.values()},
        "figures": {"fig_all": "residual CEA for all eight models (A4, A9, A10.1, A10.2) with the E11, E16 and A10.7 anchors",
                    "fig_cea": "residual CEA, A4 and A9 frozen summaries",
                    "fig_gap": "E3 noise-corrected answer r against residual CEA (exploratory)"},
        "rows": [{k: r[k] for k in ("dataset", "model", "cea", "ci", "decision", "human", "answer_r", "answer_ci")}
                 for r in rows],
        "rows_all": all_rows,
        "anchors_all": anchors,
    }
    (args.out / "fig_sources.json").write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", args.out / "fig_cea.pdf", "and", args.out / "fig_gap.pdf")


if __name__ == "__main__":
    main()
