#!/usr/bin/env python
"""Appendix table for exploratory E44 (DECISIONS rows 154 to 156): per network, the matched blur and tile systems'
accuracy and shape bias, and the blur-minus-tile differences in agreement with people on held-out natural and
cue-conflict images. Reads the pinned output; writes latex/tab_e44.tex. Row 161 adds the shares of networks ranking
each pair at other margins, recomputed from the pinned differences and intervals (latex/tab_e44_margins.tex).

    python research/paper/icml2027/make_e44_table.py
    E44_GRID=8 python research/paper/icml2027/make_e44_table.py      # the row 158 run (suffix _grid8)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUFFIX = "" if os.environ.get("E44_GRID", "4") == "4" else f"_grid{os.environ['E44_GRID']}"
E44 = ROOT / f"research/reproduction/icml_e44_restricted_input{SUFFIX}.json"
OUT = HERE / f"latex/tab_e44{SUFFIX}.tex"
OUT_MARGINS = HERE / f"latex/tab_e44_margins{SUFFIX}.tex"
MARGIN_GRID = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15)                       # row 161
METRIC_LABELS = {"answer_agreement": "AA", "observed_consistency": "OC", "error_consistency": "EC",
                 "accuracy_difference": "Acc."}
SET_LABELS = {"colour_heldout": "natural", "cue-conflict": "cue conflict", "edge_silhouette": "texture-free"}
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


def ranking_at(entry: Mapping[str, Any], margin: float) -> str:
    """E38's rule (icml_e38_shape_texture.ranking) at another margin: the stored difference and interval do not
    depend on the margin."""
    delta, ci = entry["delta"], entry["ci"]
    if math.isfinite(delta) and delta > margin and ci[0] > 0:
        return "as_shape_bias"
    if math.isfinite(delta) and delta < -margin and ci[1] < 0:
        return "other_way"
    return "none"


def shares_at(d: Mapping[str, Any], kind: str, set_name: str, metric: str,
              margins: Sequence[float] = MARGIN_GRID) -> Dict[float, Dict[str, float]]:
    """Row 161: share of networks ranking the pair (kind "pair", blur vs tile) or the reference ("reference", the two
    tilings) as expected and the other way, at each margin."""
    key = "pair_B_vs_T" if kind == "pair" else "reference_T_vs_T2"
    entries = [b["sets"][set_name][key][metric] for b in d["networks"].values() if key in b["sets"][set_name]]
    out: Dict[float, Dict[str, float]] = {}
    for m in margins:
        r = [ranking_at(e, m) for e in entries]
        out[m] = {"as_expected": sum(x == "as_shape_bias" for x in r) / len(r),
                  "other_way": sum(x == "other_way" for x in r) / len(r), "n": len(r)}
    return out


def margins_table(d: Mapping[str, Any]) -> str:
    rows = []
    for kind, sets in (("pair", ("colour_heldout", "cue-conflict", "edge_silhouette")),
                       ("reference", ("colour_heldout", "cue-conflict"))):
        for set_name in sets:
            for metric, lab in METRIC_LABELS.items():
                sh = shares_at(d, kind, set_name, metric)
                cells = []
                for m in MARGIN_GRID:
                    a, o = sh[m]["as_expected"], sh[m]["other_way"]
                    cells.append(f"{a:.2f}" + (f" ({o:.2f})" if o > 0 else ""))
                who = "blur vs tile" if kind == "pair" else "tile vs tile"
                rows.append(" & ".join([who, SET_LABELS[set_name], lab] + cells) + r" \\")
            rows.append(r"\addlinespace")
    head = " & ".join(f"{m:g}" for m in MARGIN_GRID)
    n = len(d["networks"])
    return (
        "\\begin{table}[h]\n\\caption{E44 at other margins (exploratory, descriptive; decided before any E44 metric was seen). "
        f"Share of the {n} networks in which a metric ranks the blur system closer to people than the tile system "
        "(the other way in parentheses), by the paper's rule at each margin: the difference beyond the margin and its 95\\% "
        "interval on the same side of zero. For the two tilings, which have the same cue use, any ranking is an error. "
        "The paper's margins are 0.05 for AA and OC and 0.10 for EC and accuracy.}\n"
        f"\\label{{tab:e44-margins{SUFFIX.replace('_', '-')}}}\n\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\n"
        f"\\begin{{tabular}}{{lll{'c' * len(MARGIN_GRID)}}}\n\\toprule\n"
        f" & & & \\multicolumn{{{len(MARGIN_GRID)}}}{{c}}{{margin}} \\\\\n\\cmidrule(lr){{4-{3 + len(MARGIN_GRID)}}}\n"
        f"Pair & Images & Metric & {head} \\\\\n\\midrule\n" + "\n".join(rows[:-1]) +
        "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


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
        f"\\label{{tab:e44{SUFFIX.replace('_', '-')}}}\n\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\n"
        "\\begin{tabular}{lrcccccc}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{blur / tile} & \\multicolumn{2}{c}{natural, held out} & \\multicolumn{2}{c}{cue conflict} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
        "Network & $\\sigma$ & accuracy & shape bias & AA & EC & AA & EC \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    OUT.write_text(tex, encoding="utf-8")
    OUT_MARGINS.write_text(margins_table(d), encoding="utf-8")
    print(OUT, OUT_MARGINS)


if __name__ == "__main__":
    main()
