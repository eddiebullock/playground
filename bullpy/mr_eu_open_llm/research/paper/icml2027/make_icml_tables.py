"""LaTeX tables for the ICML 2027 draft's appendix, built from locked outputs only.

Writes research/paper/icml2027/latex/tables_generated.tex, which appendix.tex inputs.
No value is typed in by hand: every cell is read from the files in SOURCES, and the
sha256 of each is written into the output as a comment.

Run from the repository root:
  python research/paper/icml2027/make_icml_tables.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPRO = ROOT / "research" / "reproduction"
SOURCES = {
    "a4": ROOT / "results" / "a4" / "summary.json",
    "a9": ROOT / "results" / "a9" / "summary.json",
    "e1": REPRO / "icml_e1_fixed_first.json",
    "e2": REPRO / "icml_e2_human_accuracy.json",
    "e3": REPRO / "icml_e3_answer_ceiling.json",
    "e4": REPRO / "icml_e4_answer_metrics.json",
    "e5": REPRO / "icml_e5_rotation_cea.json",
}
OUT = ROOT / "research" / "paper" / "icml2027" / "latex" / "tables_generated.tex"
MODEL = {"gemma4": "Gemma 4", "qwen3vl": "Qwen3-VL", "molmo2": "Molmo2"}
DATASET = {"basic_WC": "Basic, WC", "basic_EA": "Basic, EA", "liu_WC": "Basic, 2nd sample",
           "conversational_WC": "Conv., WC", "conversational_EA": "Conv., EA"}
ORDER = ("basic_WC", "basic_EA", "liu_WC", "conversational_WC", "conversational_EA")
STAGE3 = ("gemma4", "qwen3vl")
INPUTS = (("composite_input_A1", "Composite"), ("single_face_A3", "Face crop"))


def f3(x: float) -> str:
    s = f"{x:.3f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def ci(pair) -> str:
    return f"({f3(pair[0])}, {f3(pair[1])})"


def pval(p: float) -> str:
    return f"{p:.5f}".rstrip("0") if p < 0.001 else f"{p:.3f}"


def gates_failed(g: dict) -> str:
    names = {"v1_detector": "V1", "v2_image_dependence": "V2", "v3_config_carries": "V3", "v4_domain": "V4",
             "rq0": "RQ0", "g2_g4": "G2--G4", "clips_kept": "loss"}
    bad = [names.get(k, k) for k, v in g.items() if not v]
    return ", ".join(bad) if bad else "none"


def stage3_rows(d):
    rows = []
    for ds in ORDER:
        for m in STAGE3:
            e = d["a9"]["models"][m] if ds == "liu_WC" else d["a4"]["datasets"][ds][m]
            r = e["residual"]
            bound = r["ci"][1] / r["r_s"] ** 0.5
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {pval(e['p_signal'])} & {f3(r['cfa'])} {ci(r['ci'])} & "
                        f"{f3(r['r_s'])} & {f3(bound)} & {pval(e['p_holm'])} & {f3(e['raw']['cfa'])} & "
                        f"{gates_failed(e['gates'])} & {e['decision']}\\\\")
    return rows


def table_stage3(d):
    body = "\n".join(stage3_rows(d))
    return rf"""\begin{{table*}}[!htbp]
\caption{{Stage 3, every model and dataset, as the frozen analyses wrote them. Bound: the interval's upper end over $\sqrt{{R_S}}$, which must fall below 0.30 for Not aligned. Holm $P$ is within each amendment's family of two models. Raw CEA is secondary. Gates: those not passed.}}
\label{{tab:stage3-full}}
\centering\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llcccccccl@{{}}}}
\toprule
Dataset & Model & Signal $P$ & Residual CEA (95\% CI) & $R_S$ & Bound & Holm $P$ & Raw CEA & Gates failed & Decision\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


def table_e1(d):
    rows = []
    for key, name in INPUTS:
        for m in ("qwen3vl", "gemma4", "molmo2"):
            e = d["e1"][key][m]
            acc = e["real"]["accuracy_by_rotation"]
            rows.append(f"{name} & {MODEL[m]} & {f3(e['real']['accuracy_rotation_mean'])} & "
                        f"{f3(e['real']['accuracy_fixed_first'])} & {f3(min(acc))}--{f3(max(acc))} & "
                        f"{f3(e['face_swap_delta']['rotation_mean'])} & {f3(e['face_swap_delta']['fixed_first'])} "
                        f"{ci(e['face_swap_delta']['fixed_first_ci'])}\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[!htbp]
\caption{{E1 (exploratory): accuracy with the item's own face and $\delta$, averaged over the five option orders (as locked) and with the acted label always first (the withdrawn layout). Range: accuracy over the five single orders. Interval: actor bootstrap, 10{{,}}000 draws.}}
\label{{tab:e1}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llccccc@{{}}}}
\toprule
& & \multicolumn{{3}}{{c}}{{Accuracy, own face}} & \multicolumn{{2}}{{c}}{{$\delta$}}\\
\cmidrule(lr){{3-5}}\cmidrule(l){{6-7}}
Input & Model & Rotated & First & Range & Rotated & First (95\% CI)\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


def table_e4(d):
    rows = []
    metrics = ("accuracy", "r_p_acted_label", "mean_js_divergence_bits", "modal_agreement", "modal_kappa",
               "error_consistency")
    for key, name in INPUTS:
        for m in ("qwen3vl", "gemma4", "molmo2"):
            e = d["e4"][key][m]
            cells = " & ".join(f"{f3(e[k]['value'])} {ci(e[k]['ci'])}" for k in metrics)
            rows.append(f"{name} & {MODEL[m]} & {cells}\\\\")
    body = "\n".join(rows)
    uniform = f3(d["e4"]["reference_uniform_mean_js_divergence_bits"])
    return rf"""\begin{{table*}}[!htbp]
\caption{{E4 (exploratory): answer-level agreement with people on the 243 natural clips, with actor bootstrap 95\% CIs (10{{,}}000 draws). $r$: correlation over items of the probability of the acted label. JS: mean Jensen--Shannon divergence between the model's and people's answer distributions, in bits (lower is closer; a uniform guess scores {uniform}). Modal: share of items on which the model's modal answer equals people's; $\kappa$: the same, chance-corrected. EC: error consistency. The item with a tied human mode is left out of the modal metrics.}}
\label{{tab:e4}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llcccccc@{{}}}}
\toprule
Input & Model & Accuracy & $r$ & JS & Modal & $\kappa$ & EC\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


def table_e3(d):
    rows = []
    for ds in ORDER:
        for m in STAGE3:
            e = d["e3"]["datasets"][ds][m]
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {f3(e['output_r_locked'])} & "
                        f"{f3(e['human_reliability']['spearman_brown'])} & {f3(e['model_reliability']['spearman_brown'])} & "
                        f"{f3(e['ceiling'])} & {f3(e['output_r_over_ceiling'])} {ci(e['output_r_over_ceiling_ci'])} & "
                        f"{f3(e['residual_cea_over_ceiling_locked'])} & {e['decision_locked']}\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[!htbp]
\caption{{E3 (exploratory): answer agreement on the randomised renders against its noise ceiling. $r$: the frozen correlation over stimuli between the model's and people's responses, option means removed. Human and model reliabilities: split halves of each configuration's human trials (200 splits) and of the model's option orders (every split), Spearman--Brown stepped. Ceiling: the square root of their product. Corrected $r$: $r$ over the ceiling, with a stimulus bootstrap 95\% CI (1{{,}}000 draws). Corrected CEA: residual CEA over its own frozen ceiling (descriptive output of the frozen analyses). Where the model's reliability is low (Qwen3-VL, conversational) the corrections are unstable.}}
\label{{tab:e3}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llccccccl@{{}}}}
\toprule
Dataset & Model & $r$ & Human rel. & Model rel. & Ceiling & Corrected $r$ (95\% CI) & Corrected CEA & Decision\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


def table_e5(d):
    rows = []
    for ds in ORDER:
        for m in STAGE3:
            e = d["e5"]["datasets"][ds][m]
            singles = [v["residual_cea"] for v in e["single_rotation"].values()]
            above = sum(v >= 0.30 for v in singles)
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {f3(e['full_set_locked'])} & {f3(min(singles))} & "
                        f"{f3(max(singles))} & {above} of {len(singles)} & {e['decision_locked']}\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[!htbp]
\caption{{E5 (exploratory): residual CEA from one option order at a time, with the frozen fit, ridge, human matrix and common-profile removal, against the locked value from the mean over all orders. Last numeric column: single orders at or above 0.30.}}
\label{{tab:e5}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llccccl@{{}}}}
\toprule
Dataset & Model & All orders & Min & Max & $\ge0.30$ & Decision\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


def macros_e2(d):
    p = d["e2"]["people"]
    lo, hi = p["mean_respondent_accuracy_ci"]
    mlo, mhi = p["crowd_modal_accuracy_ci"]
    r = p["respondents_per_item"]
    return "\n".join([
        rf"\newcommand{{\EtwoAcc}}{{{f3(p['mean_respondent_accuracy'])}}}",
        rf"\newcommand{{\EtwoAccCI}}{{{f3(lo)} to {f3(hi)}}}",
        rf"\newcommand{{\EtwoModal}}{{{f3(p['crowd_modal_accuracy'])}}}",
        rf"\newcommand{{\EtwoModalCI}}{{{f3(mlo)} to {f3(mhi)}}}",
        rf"\newcommand{{\EtwoNone}}{{{f3(p['mean_none_of_the_above_share'])}}}",
        rf"\newcommand{{\EtwoResp}}{{{r['min']} to {r['max']} (mean {r['mean']:.1f})}}",
    ])


def main():
    d = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    for k in ("e1", "e2", "e3", "e4", "e5"):
        if d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is not marked exploratory")
    head = ["% Generated by research/paper/icml2027/make_icml_tables.py. Do not edit by hand.",
            *[f"% {p.relative_to(ROOT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in SOURCES.values()],
            ""]
    tables = {"TabStageThree": table_stage3(d), "TabEone": table_e1(d), "TabEfour": table_e4(d),
              "TabEthree": table_e3(d), "TabEfive": table_e5(d)}
    parts = [macros_e2(d)] + [f"\\newcommand{{\\{name}}}{{%\n{body}}}" for name, body in tables.items()]
    OUT.write_text("\n".join(head) + "\n\n".join(parts) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
