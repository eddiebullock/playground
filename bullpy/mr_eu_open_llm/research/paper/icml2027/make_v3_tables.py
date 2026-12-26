#!/usr/bin/env python
"""Tables and macros for main_v3 only (exploratory E29 to E33), from their committed outputs.

    python research/paper/icml2027/make_v3_tables.py

Writes research/paper/icml2027/latex/tables_v3.tex, which main_v3.tex inputs after tables_a10.tex. An output that
does not exist yet (E30, E32, E33 wait for cluster cells) gives a table or sentence marked pending, never a number.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

ROOT = Path(__file__).resolve().parents[3]
REPRO = ROOT / "research" / "reproduction"
OUT = ROOT / "research/paper/icml2027/latex/tables_v3.tex"
SOURCES = {"e29": REPRO / "icml_e29_cue_rows.json", "e30": REPRO / "icml_e30_metric_table.json",
           "e31": REPRO / "icml_e31_stage2_placebo.json", "e32": REPRO / "icml_e32_stage3_more.json",
           "e34": REPRO / "icml_e34_ideal_observers.json", "e35": REPRO / "icml_e35_second_base.json",
           "e38": REPRO / "icml_e38_shape_texture.json", "e40": REPRO / "icml_e40_nli_seeds.json",
           "e40p": REPRO / "icml_e40_posthoc.json",
           # row 165: each copy against EU-Emotion's face-only norms on the natural crops
           "e30p": REPRO / "icml_e30_people_natural_qwen.json", "e30p_ideal": REPRO / "icml_e30_people_natural_ideal.json"}
NAMES = {"gemma4": "Gemma 4 E4B", "qwen3vl": "Qwen3-VL-8B", "molmo2": "Molmo2-O-7B", "qwen3vl_2b": "Qwen3-VL-2B",
         "qwen3vl_4b": "Qwen3-VL-4B", "gemma4_e2b": "Gemma 4 E2B", "pixtral_12b": "Pixtral-12B",
         "internvl35_8b": "InternVL3.5-8B", "gemma4_31b": "Gemma 4 31B", "qwen3vl_32b": "Qwen3-VL-32B"}
DATASET = {"basic_WC": "basic WC", "basic_EA": "basic EA", "second_sample": "second sample"}
PAIR_COLUMNS = (("smile12_vs_smile6", "AU12 vs AU6"), ("shortcut_vs_human", "Planted vs people's"),
                ("shortcut50_vs_human", "Planted, half"), ("shortcut25_vs_human", "Planted, quarter"),
                ("human_vs_shuffled", "People's vs shuffled"))


def f2(x: float) -> str:
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def load(name: str) -> Optional[Dict[str, Any]]:
    p = SOURCES[name]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------
# E30: the metric table
# --------------------------------------------------------------------------

ROWS = (
    ("Prototypes", "prototypes", (("accuracy_difference", "Accuracy"), ("agreement", "Same answer, copy to copy"),
                                                ("error_consistency", "Error consistency, copy to copy"))),
    ("Natural faces", "natural", (("accuracy_difference", "Accuracy"), ("agreement", "Same answer, copy to copy"),
                                  ("error_consistency", "Error consistency, copy to copy"),
                                  ("people_answer_agreement", "Agreement with people"),
                                  ("people_error_consistency", "Error consistency with people"),
                                  ("natural_slope_correlation", "Cue slopes within category"))),
    ("Randomised actions", "randomised", (("residual", "Residual CEA with people"), ("raw", "Raw CEA with people"),
                                                 ("happy_row", "Happy row with people"),
                                                 ("direct_raw", "Effect cosine, copy to copy"))),
)


def flags(e30: Optional[Mapping[str, Any]], kind: str, metric: str, pair: str) -> Optional[list]:
    """The tells-apart flags of one metric and pair over the settings of one stimulus kind (None if no output)."""
    if e30 is None:
        return None
    blocks = {"prototypes": list((e30.get("prototypes") or {}).values()),
              "natural": [e30["natural"]] if e30.get("natural") else [],
              "randomised": list((e30.get("randomised") or {}).values())}[kind]
    got = [b.get("pairs", {}).get(pair, {}).get(metric, {}).get("tells_apart") for b in blocks]
    return [g for g in got if g is not None]


def people_flags(people: Optional[Mapping[str, Any]], metric: str, pair: str) -> Optional[list]:
    """Row 165: whether a metric against EU-Emotion's norms told the pair apart (None if no output)."""
    if people is None:
        return None
    got = people.get("pairs", {}).get(pair, {}).get(metric[len("people_"):], {}).get("told_apart")
    return [] if got is None else [got]


def count_cell(e30: Optional[Mapping[str, Any]], kind: str, metric: str, pair: str,
               ideal: Optional[Mapping[str, Any]] = None, people: Optional[Mapping[str, Any]] = None,
               people_ideal: Optional[Mapping[str, Any]] = None) -> str:
    """k/n: in how many of the n settings (carriers; carriers by datasets) the metric told the pair apart; with
    the ideal observers' count (E34; row 165 for the rows against people) in grey brackets when it exists."""
    n = {"prototypes": 2, "natural": 1, "randomised": 4}[kind]
    against_people = metric.startswith("people_")
    got = people_flags(people, metric, pair) if against_people else flags(e30, kind, metric, pair)
    if got is None:
        text = rf"\pending{{$\cdot$/{n}}}"
    elif not got:
        text = "--"
    else:
        k = sum(bool(g) for g in got)
        text = rf"\textbf{{{k}/{len(got)}}}" if k else f"{k}/{len(got)}"
    pred = people_flags(people_ideal, metric, pair) if against_people else flags(ideal, kind, metric, pair)
    if pred:
        text += rf" \textcolor{{gray}}{{({sum(bool(g) for g in pred)})}}"
    return text


def table_e30_main(e30: Optional[Mapping[str, Any]], ideal: Optional[Mapping[str, Any]] = None,
                   people: Optional[Mapping[str, Any]] = None, people_ideal: Optional[Mapping[str, Any]] = None) -> str:
    cols = "@{}ll" + "c" * len(PAIR_COLUMNS) + "@{}"
    head = " & ".join(["Stimuli", "Metric", *[name for _, name in PAIR_COLUMNS]])
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule", head + r"\\", r"\midrule"]
    for g, (group, kind, metrics) in enumerate(ROWS):
        if g:
            lines.append(r"\midrule")
        for i, (metric, label) in enumerate(metrics):
            first = group if i == 0 else ""
            cells = [count_cell(e30, kind, metric, pair, ideal, people, people_ideal) for pair, _ in PAIR_COLUMNS]
            lines.append(" & ".join([first, label, *cells]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# E31: the placebo
# --------------------------------------------------------------------------


def macros_e31(e31: Mapping[str, Any]) -> Dict[str, str]:
    """Raw and residual crop scores reported separately (an independent review found them pooled), with P bounds
    rounded outwards so that "every P <= x" and "every P > x" hold as printed."""
    import math

    models = e31["models"]
    if e31["reading"]["placebo_passes"]:
        raise SystemExit("E31: the macros assume no placebo passed")

    def span(kind: str, part: str) -> str:
        v = [m[kind][part]["score"] for m in models.values()]
        return f"{f2(min(v))} to {f2(max(v))}"

    real_p = {part: max(m["real"][part]["p"] for m in models.values()) for part in ("raw", "residual")}
    plac_p = min(min(m["placebo"]["raw"]["p"], m["placebo"]["residual"]["p"]) for m in models.values())
    up = lambda x: math.ceil(x * 1000) / 1000      # noqa: E731
    down = lambda x: math.floor(x * 100) / 100     # noqa: E731
    words = {8: "eight", 3: "three", 5: "five"}
    return {"EthirtyoneN": words.get(len(models), str(len(models))),
            "EthirtyoneReal": (f"raw {span('real', 'raw')}, every $P\\le{up(real_p['raw']):.3f}$; residual "
                               f"{span('real', 'residual')}, every $P\\le{up(real_p['residual']):.3f}$"),
            "EthirtyonePlacebo": (f"raw {span('placebo', 'raw')}, residual {span('placebo', 'residual')}, "
                                  f"every $P>{down(plac_p):.2f}$")}


def table_e31(e31: Mapping[str, Any]) -> str:
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{Own face} & \multicolumn{2}{c}{Another clip's face}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Model & Raw ($P$) & Residual ($P$) & Raw ($P$) & Residual ($P$)\\", r"\midrule"]
    for m, e in e31["models"].items():
        cells = [f"{f2(e[c][k]['score'])} ({e[c][k]['p']:.4f})" for c in ("real", "placebo") for k in ("raw", "residual")]
        lines.append(" & ".join([NAMES[m], *cells]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# E29: which cue moves each response
# --------------------------------------------------------------------------


def table_e29(e29: Mapping[str, Any]) -> str:
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Happy} & \multicolumn{2}{c}{Surprise} & \multicolumn{2}{c}{Sadness}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Model & Dataset & cos & top & cos & top & cos & top\\", r"\midrule"]
    for key, rows in e29["readings"].items():
        model, ds = key.split(":")
        cells = []
        for row in ("happy", "surprise", "sadness"):
            r = rows[row]
            top = r["top_family"] or "--"
            human = r["human_top_family"] or "--"
            cells += [f2(r["row_cosine"]), top if top == human else rf"\textit{{{top}}} ({human})"]
        lines.append(" & ".join([NAMES[model], DATASET[ds], *cells]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def macros_e29(e29: Mapping[str, Any]) -> Dict[str, str]:
    r = e29["readings"]
    cos = {row: [v[row]["row_cosine"] for v in r.values()] for row in ("happy", "surprise", "sadness")}
    not12 = [k for k, v in r.items() if v["happy"]["top_family"] != "AU12"]
    words = {0: "none", 4: "four", 6: "six", 10: "ten"}
    return {"EtwentynineN": words.get(len(r), str(len(r))),
            "EtwentynineHappy": f"{f2(min(cos['happy']))} to {f2(max(cos['happy']))}",
            "EtwentynineSurprise": f"{f2(min(cos['surprise']))} to {f2(max(cos['surprise']))}",
            "EtwentynineSadness": f"{f2(min(cos['sadness']))} to {f2(max(cos['sadness']))}",
            "EtwentynineNotTwelve": words.get(len(not12), str(len(not12))),
            "EtwentynineTwelve": words.get(len(r) - len(not12), str(len(r) - len(not12)))}


# --------------------------------------------------------------------------
# E32 and E33
# --------------------------------------------------------------------------


def macros_e32(e32: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    if e32 is None or e32.get("missing"):
        return {"EthirtytwoSentence": r"\pending{E32: under a neutral wording, the outcomes of the four models held / changed (Reading 4), and Qwen3-VL-4B and InternVL3.5-8B passed / failed the domain gate (Reading 2).}",
                "EthirtythreeSentence": r"\pending{E33: Gemma 4 31B, the only model that meets the prototype rule, was O on basic WC (r, CI) and O on basic EA.}"}
    raise SystemExit("E32 and E33: write the sentences from the output once it exists (Readings 1 to 4)")


# --------------------------------------------------------------------------
# E38: shape and texture in ImageNet classifiers
# --------------------------------------------------------------------------

E38_SETS = (("colour", "Natural"), ("edge_silhouette", "Texture removed"), ("cue-conflict", "Cue conflict"))
E38_METRICS = ("answer_agreement", "observed_consistency", "error_consistency", "accuracy_difference")
E38_PAIRS = (("resnet50", r"ResNet-50 SIN $-$ IN"), ("alexnet", r"AlexNet SIN $-$ IN"),
             ("reference", r"ResNet-50 SIN+IN$\to$IN $-$ IN"))


def f2z(x: float) -> str:
    """f2 without a negative zero."""
    return f2(0.0 if abs(x) < 0.005 else x)


def table_e38(e38: Mapping[str, Any]) -> str:
    mark = {"as_shape_bias": "$^{+}$", "other_way": "$^{-}$", "none": ""}
    rows = []
    for pair, label in E38_PAIRS:
        for k, (key, name) in enumerate(E38_SETS):
            cells = []
            for m in E38_METRICS:
                e = e38["reading_1"][pair][key][m]
                cells.append(f"{f2z(e['delta'])}{mark[e['ranking']]} ({f2z(e['ci'][0])}, {f2z(e['ci'][1])})")
            rows.append(f"{label if k == 0 else ''} & {name} & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    return ("\\begin{tabular}{llllll}\n\\toprule\nPair & Images & Answer agreement & Observed consistency & Error consistency & "
            "Accuracy \\\\\n\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}")


def macros_e38(e38: Mapping[str, Any]) -> Dict[str, str]:
    sb = e38["shape_bias"]
    return {"EthirtyeightRefShapeBias": f"{f2(sb['resnet50_SIN_IN_IN']['shape_bias'])} and {f2(sb['resnet50_IN']['shape_bias'])}"}


# --------------------------------------------------------------------------
# E40: 100 BERT seeds, lexical overlap
# --------------------------------------------------------------------------

E40_METRICS = (("answer_agreement", "Answer agreement"), ("observed_consistency", "Observed consistency"),
               ("error_consistency", "Error consistency"), ("accuracy_difference", "Closeness in accuracy"))


def rho_cell(e: Mapping[str, Any]) -> str:
    return f"{f2z(e['rho'])} ({f2z(e['ci'][0])}, {f2z(e['ci'][1])})"


def table_e40(e40: Mapping[str, Any], post: Mapping[str, Any]) -> str:
    s = e40["sets"]["mnli_five_annotators"]
    acc = post["1_accuracy_channel_co_occurring"]
    head = ("\\begin{tabular}{lllll}\n\\toprule\n"
            f"Metric & All ({s['n_items']:,}) & Co-occurring ({s['n_items'] - s['n_dissociating']:,}) & "
            f"Dissociating ({s['n_dissociating']}) & Co-occurring, partial \\\\\n\\midrule\n")
    rows = []
    for m, name in E40_METRICS:
        part = rho_cell(acc[f"partial_{m}"]) if f"partial_{m}" in acc else "--"
        rows.append(f"{name} & {rho_cell(s['reading_1_all'][m])} & {rho_cell(s['reading_2_co_occurring'][m])} & "
                    f"{rho_cell(s['reading_2_dissociating'][m])} & {part} \\\\")
    rows.append(f"Accuracy against gold & -- & {rho_cell(acc['accuracy_vs_h'])} & -- & -- \\\\")
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


def main() -> None:
    d = {k: load(k) for k in SOURCES}
    for k in ("e29", "e31"):
        if d[k] is None or d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is missing or not marked exploratory")
    macros: Dict[str, str] = {}
    macros.update(macros_e29(d["e29"]))
    macros.update(macros_e31(d["e31"]))
    macros.update(macros_e32(d["e32"]))
    if d["e38"] is not None:
        macros.update(macros_e38(d["e38"]))
    ideal = d["e34"]["e30"] if d["e34"] else None
    tables = {"TabEthirtyMain": table_e30_main(d["e30"], ideal, d["e30p"], d["e30p_ideal"]), "TabEthirtyone": table_e31(d["e31"]), "TabEtwentynine": table_e29(d["e29"])}
    if d["e38"] is not None:
        tables["TabEthirtyeight"] = table_e38(d["e38"])
    if d["e40"] is not None and d["e40p"] is not None:
        tables["TabEforty"] = table_e40(d["e40"], d["e40p"])
    head = ["% Generated by research/paper/icml2027/make_v3_tables.py. Do not edit by hand."]
    head += [f"% {p.relative_to(ROOT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" if p.exists()
             else f"% {p.relative_to(ROOT)} not yet present" for p in SOURCES.values()]
    body = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    body += [f"\\newcommand{{\\{name}}}{{%\n{t}}}" for name, t in tables.items()]
    OUT.write_text("\n".join(head) + "\n\n" + "\n".join(body) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
