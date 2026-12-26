#!/usr/bin/env python
"""Appendix table for exploratory E44 (DECISIONS rows 154 to 156): per network, the matched blur and tile systems'
accuracy and shape bias, and the blur-minus-tile differences in agreement with people on held-out natural and
cue-conflict images. Reads the pinned output; writes latex/tab_e44.tex.

    python research/paper/icml2027/make_e44_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E44 = ROOT / "research/reproduction/icml_e44_restricted_input.json"
OUT = HERE / "latex/tab_e44.tex"
NAMES = {"resnet50_IN": "ResNet-50", "resnet50_SIN": "ResNet-50 SIN", "resnet50_SIN_IN": "ResNet-50 SIN+IN",
         "resnet50_SIN_IN_IN": "ResNet-50 SIN+IN$\\to$IN", "alexnet_IN": "AlexNet", "alexnet_SIN": "AlexNet SIN",
         "resnet101_IN": "ResNet-101", "vit_b_16": "ViT-B/16"}


def cell(e: dict) -> str:
    v = f"{e['delta']:+.2f}".replace("+", "$+$").replace("-", "$-$")
    if e["ranking"] == "as_shape_bias":
        return f"\\textbf{{{v}}}"
    if e["ranking"] == "other_way":
        return f"\\emph{{{v}}}"
    return v


def name_of(n: str) -> str:
    return NAMES.get(n, n.replace("_", "\\_"))


def main() -> None:
    d = json.loads(E44.read_text())
    rows = []
    for n, b in d["networks"].items():
        col, cc = b["sets"]["colour_heldout"], b["sets"]["cue-conflict"]
        rows.append(" & ".join([
            name_of(n), f"{b['sigma']:g}",
            f"{col['metrics']['B']['accuracy']:.2f} / {col['metrics']['T']['accuracy']:.2f}",
            f"{b['shape_bias']['B']:.2f} / {b['shape_bias']['T']:.2f}",
            cell(col["pair_B_vs_T"]["answer_agreement"]), cell(col["pair_B_vs_T"]["error_consistency"]),
            cell(cc["pair_B_vs_T"]["answer_agreement"]), cell(cc["pair_B_vs_T"]["error_consistency"])]) + r" \\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[h]\n\\caption{E44 per network. $\\sigma$: the blur matched to the tile system's accuracy on the pilot. "
        "Accuracy on the 1,024 held-out natural images and shape bias on cue-conflict images, blur / tile system. "
        "Columns 5 to 8: blur minus tile system in answer agreement (AA) and error consistency (EC) with people; "
        "bold, closer to people beyond the margin with the 95\\% interval above zero; italic, the other way.}\n"
        "\\label{tab:e44}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{lrcccccc}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{blur / tile} & \\multicolumn{2}{c}{natural, held out} & \\multicolumn{2}{c}{cue conflict} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
        "Network & $\\sigma$ & accuracy & shape bias & AA & EC & AA & EC \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    OUT.write_text(tex, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
