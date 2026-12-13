"""Figures for the ICML 2027 draft, built from locked outputs only.

fig_cea.pdf
  (a) Residual CEA, the preregistered statistic, per model and dataset, with the
      stimulus-bootstrap 95% interval, the 0.30 bound, the human reference for that
      dataset and the preregistered decision. Sources: the frozen A4 and A9 summaries.
  (b) The same residual CEA against answer agreement on the same renders, corrected for
      noise (E3, exploratory, defined in DECISIONS 2026-12-13 before it ran). Cue alignment
      is left uncorrected, so the correction can only narrow the gap between the two.

Run from the repository root:
  python research/paper/icml2027/make_icml_figures.py [--out DIR]

Writes fig_cea.pdf, fig_cea.png and fig_sources.json (sha256 of every input and of this
script) to DIR, by default research/paper/icml2027/latex. No value is typed in by hand:
every plotted number is read from the files named in SOURCES.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "scripts"))
import make_figures as mf  # noqa: E402  (style and palette of the NHB figures)

SOURCES = {
    "a4": ROOT / "results" / "a4" / "summary.json",
    "a9": ROOT / "results" / "a9" / "summary.json",
    "e3": ROOT / "research" / "reproduction" / "icml_e3_answer_ceiling.json",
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


def draw(rows):
    mf.style()
    fig = plt.figure(figsize=(6.75, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], left=0.135, right=0.985, top=0.87, bottom=0.25,
                          wspace=0.32)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # (a) forest plot of residual CEA
    for i, r in enumerate(rows):
        colour, marker = mf._model_style(r["model"])
        axa.plot(r["ci"], [i, i], color=colour, linewidth=1.5, solid_capstyle="round")
        axa.plot([r["cea"]], [i], marker=marker, markersize=4.8, linestyle="none", color=colour,
                 markeredgecolor=mf.SURFACE, markeredgewidth=0.6)
        decision = r["decision"]
        axa.text(1.07, i, decision, ha="left", va="center", fontsize=6.2, color=mf.INK)
    for g in range(len(DATASETS)):
        idx = [2 * g, 2 * g + 1]
        h = rows[idx[0]]["human"]
        axa.plot([h, h], [idx[0] - 0.42, idx[1] + 0.42], color=mf.INK, linewidth=1.4)
        if g:
            axa.axhline(idx[0] - 0.5, color=mf.GRID, linewidth=0.6)
    axa.axvline(0, color=mf.INK2, linewidth=0.6)
    axa.axvline(SESOI, color=mf.INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    axa.text(SESOI + 0.015, -0.95, "bound 0.30", fontsize=5.8, color=mf.INK2, va="center")
    axa.set_yticks([2 * g + 0.5 for g in range(len(DATASETS))])
    axa.set_yticklabels([lab for _, lab, _ in DATASETS])
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(len(rows) - 0.5, -1.4)
    axa.set_xlim(-0.35, 1.5)
    axa.spines["bottom"].set_bounds(-0.25, 1.0)
    axa.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
    axa.set_xticklabels(["\u22120.25", "0", "0.25", "0.5", "0.75", "1"])
    mf.hgrid(axa, "x")
    axa.set_xlabel("Residual CEA with human cue effects (95% CI)")
    axa.set_title("Cue effects (preregistered)")

    # (b) cue alignment against noise-corrected answer agreement
    lim = (-0.3, 0.62)
    axb.axhline(SESOI, color=mf.INK2, linewidth=0.6, linestyle=(0, (1, 2)))
    axb.text(lim[0] + 0.02, SESOI + 0.012, "bound 0.30", fontsize=5.8, color=mf.INK2, va="bottom")
    axb.axhline(0, color=mf.GRID, linewidth=0.6)
    axb.axvline(0, color=mf.GRID, linewidth=0.6)
    for r in rows:
        colour, marker = mf._model_style(r["model"])
        axb.plot(r["answer_ci"], [r["cea"], r["cea"]], color=colour, linewidth=1.0, alpha=0.8)
        axb.plot([r["answer_r"], r["answer_r"]], r["ci"], color=colour, linewidth=1.0, alpha=0.8)
        axb.plot([r["answer_r"]], [r["cea"]], marker=marker, markersize=4.8, linestyle="none", color=colour,
                 markeredgecolor=mf.SURFACE, markeredgewidth=0.6)
        text, dx, dy, ha, va = (POINT_LABELS if r["model"] == "gemma4" else QWEN_LABELS)[r["dataset"]]
        axb.text(r["answer_r"] + dx, r["cea"] + dy, text, fontsize=5.8, color=mf.INK2, ha=ha, va=va)
    axb.set_xlim(*lim)
    axb.set_ylim(*lim)
    axb.set_aspect("equal", adjustable="box")
    axb.set_xticks([-0.25, 0, 0.25, 0.5])
    axb.set_yticks([-0.25, 0, 0.25, 0.5])
    axb.set_xticklabels(["\u22120.25", "0", "0.25", "0.5"])
    axb.set_yticklabels(["\u22120.25", "0", "0.25", "0.5"])
    axb.set_xlabel("Answer agreement, noise-corrected r")
    axb.set_ylabel("Residual CEA")
    axb.set_title("Answers against cues (exploratory)")

    handles = [plt.Line2D([], [], marker=mf._model_style(m)[1], color=mf._model_style(m)[0], linestyle="none",
                          markersize=4.8) for m in MODELS]
    names = [mf._model_name(m) for m in MODELS]
    handles.append(plt.Line2D([], [], color=mf.INK, linewidth=1.4))
    names.append("Human reference")
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               handletextpad=0.4, columnspacing=1.4)
    for ax, letter in zip((axa, axb), "ab"):
        mf.panel_letter(ax, letter, x=-0.02 if ax is axb else -0.03)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows, _ = load()
    fig = draw(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"fig_cea.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    record = {
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__).resolve()),
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in SOURCES.values()},
        "figures": {"fig_cea": "(a) residual CEA, A4 and A9 frozen summaries; (b) E3 noise-corrected answer r "
                               "against residual CEA (exploratory)"},
        "rows": [{k: r[k] for k in ("dataset", "model", "cea", "ci", "decision", "human", "answer_r", "answer_ci")}
                 for r in rows],
    }
    (args.out / "fig_sources.json").write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", args.out / "fig_cea.pdf")


if __name__ == "__main__":
    main()
