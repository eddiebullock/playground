"""LaTeX tables for the ICML 2027 draft's appendix, built from locked outputs only.

Writes research/paper/icml2027/latex/tables_generated.tex, which appendix.tex inputs.
No value is typed in by hand: every cell is read from the files in SOURCES, and the
sha256 of each is written into the output as a comment.

Run from the repository root:
  python research/paper/icml2027/make_icml_tables.py
"""
from __future__ import annotations

import csv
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
    "e6": REPRO / "icml_e6_frame_order.json",
    "e7": REPRO / "icml_e7_face_swap_sensitivity.json",
    "a2_gemma4": REPRO / "stimulus_interventions_gemma4.json",
    "a2_qwen3vl": REPRO / "stimulus_interventions_qwen3vl.json",
    "a2x_gemma4": REPRO / "a2_extras_gemma4.json",
    "a2x_qwen3vl": REPRO / "a2_extras_qwen3vl.json",
    "compute": REPRO / "icml_compute.json",
    "e8": REPRO / "icml_e8_bound_sensitivity.json",
    "e9": REPRO / "icml_e9_stage2_spectrum.json",
    "e10": REPRO / "icml_e10_stage2_residual.json",
    "e11": REPRO / "icml_e11_cea_anchors.json",
    "e12": REPRO / "icml_e12_prototype.json",
    "e13": REPRO / "icml_e13_cross_group.json",
    "e14": REPRO / "icml_e14_observer_intervals.json",
    "e15": REPRO / "icml_e15_full_correction.json",
    "delivery_gemma4": REPRO / "input_delivery_gemma4.json",
    "delivery_qwen3vl": REPRO / "input_delivery_qwen3vl.json",
    "delivery_molmo2": REPRO / "input_delivery_molmo2.json",
}
OUT = ROOT / "research" / "paper" / "icml2027" / "latex" / "tables_generated.tex"
LIT_CSV = REPRO / "literature_table.csv"  # coded for the preregistered study (registry: Literature table)
LIT_KEYS = {"1": "strachan2026gpt4o", "2": "refoua2026crossethnic", "8": "bhattacharyya2025evaluating",
            "9": "zhao2026emotion", "10": "xing2026emotion", "11": "agarwal2026vision",
            "12": "hallmen2026parsed", "13": "zhang2026interpreting"}
LIT_CODES = {"yes": "yes", "partial": "partly", "no": "no", "na": "does not arise", "not_stated": "not stated"}
LIT_COLUMNS = (("target_position_code", "target_position"), ("option_sets_code", "option_sets"),
               ("delivery_check_code", "delivery_check"), ("face_dependence_code", "face_dependence"))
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
\caption{{Stage 3, every model and dataset, as the frozen analyses wrote them. Bound: the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$, which must fall below 0.30 for Not aligned. Holm $P$ is within each amendment's family of two models. Raw CEA is secondary. Gates: those not passed.}}
\label{{tab:stage3-full}}
\centering\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llcccccccl@{{}}}}
\toprule
Dataset & Model & Signal $P$ & Residual CEA (95\% CI) & $\mathrm{{rel}}_S$ & Bound & Holm $P$ & Raw CEA & Gates failed & Decision\\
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


# The 16 preregistered stimulus-edit contrasts (scripts/stimulus_design.py, CONFIRMATORY), described in words.
# tests/test_icml_paper_assets.py checks each description against the frozen definition.
A2_CONTRASTS = (
    ("P1", "single_face", "Mouth mask", "Happy", "acted label falls"),
    ("P2", "single_face", "Mouth mask", "Disgusted", "acted label falls"),
    ("P3", "single_face", "Eye mask", "Afraid", "acted label falls"),
    ("P4", "single_face", "Eye mask", "Sad", "acted label falls"),
    ("P5", "single_face", "Brow mask", "Angry", "acted label falls"),
    ("P6", "single_face", "Mouth mask minus eye mask", "Happy, Disgusted vs Afraid", "acted label falls more"),
    ("P7", "single_face", "Mouth mask", "Happy, Sad, Angry", "Neutral rises"),
    ("P8", "single_face", "Mouth mask", "Disgusted", "Angry rises"),
    ("P9", "single_face", "Low- minus high-pass filter", "Happy", "acted label higher"),
    ("P10", "single_face", "Low- minus high-pass filter", "Sad", "acted label lower"),
    ("P12", "video_face", "Frames shuffled", "Happy, Surprised", "acted label falls"),
    ("P13", "video_face", "Frames shuffled", "low-intensity clips", "acted label falls"),
    ("P14a", "video_face", "First third minus last third", "Afraid", "Surprised higher"),
    ("P14b", "video_face", "First third minus last third", "Surprised", "Afraid higher"),
    ("P15a", "video_face", "First third minus last third", "Angry", "Disgusted higher"),
    ("P15b", "video_face", "First third minus last third", "Disgusted", "Angry higher"),
)
A2_CLASS = {"matches_prediction": "Matches", "opposes_prediction": "Opposes", "inconclusive": "Inconclusive",
            "null": "Null"}


def table_a2(d):
    rows = []
    for cid, route, edit, labels, predicted in A2_CONTRASTS:
        cells = []
        for m in ("gemma4", "qwen3vl"):
            r = d[f"a2_{m}"][route]["results"]["primary_blind_acted"][cid]
            cls = A2_CLASS[d[f"a2x_{m}"][route]["contrasts"][cid]["verdict_after_fill_rule"]]
            p = r["p_maxt_two_sided"] if cls == "Opposes" else r["p_maxt"]
            mark = "$^\\dagger$" if cls == "Opposes" else ""
            cells.append(f"{cls} & {pval(p)}{mark}")
        face = "Face" if route == "single_face" else "Video"
        rows.append(f"{cid} & {face} & {edit} & {labels} & {predicted} & " + " & ".join(cells) + "\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[!htbp]
\caption{{Stimulus edits: every preregistered contrast and each model's class after the fill rule, on the option-free readout (centred log-ratio of the predicted label's family). $P$: Westfall--Young step-down over actors within route, one-sided in the predicted direction; $^\dagger$two-sided, which decides Opposes. Predictions come from human studies on other stimuli (basic emotions only). No contrast was Null, and the frame-order contrasts cannot show that order is ignored (\cref{{tab:e6}} describes what reordering does).}}
\label{{tab:a2}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lllllllll@{{}}}}
\toprule
& & & & & \multicolumn{{2}}{{c}}{{Gemma 4}} & \multicolumn{{2}}{{c}}{{Qwen3-VL}}\\
\cmidrule(lr){{6-7}}\cmidrule(l){{8-9}}
ID & Input & Edit & Acted label & Predicted & Class & $P$ & Class & $P$\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


E6_CONDITIONS = (("shuffle_a", "Shuffle a"), ("shuffle_b", "Shuffle b"), ("reverse", "Reverse"),
                 ("static_apex", "Apex frame repeated"), ("trunc_first_third", "First third only"),
                 ("trunc_last_third", "Last third only"))


def table_e6(d):
    rows = []
    for m in ("qwen3vl", "gemma4"):
        for key, name in (("option_free_top_family", "Option-free"), ("six_option_answer", "Six-option")):
            e = d["e6"]["models"][m][key]
            rates = " & ".join(f3(e["change_rate"][c]["mean"]) for c, _ in E6_CONDITIONS)
            rows.append(f"{MODEL[m]} & {name} & {f3(e['reordering_reference']['mean'])} & {rates} & "
                        f"{f3(e['shuffles_mean_excess']['mean'])} {ci(e['shuffles_mean_excess']['ci95'])} & "
                        f"{f3(e['apex_minus_shuffles']['mean'])} {ci(e['apex_minus_shuffles']['ci95'])}\\\\")
    body = "\n".join(rows)
    heads = " & ".join(name for _, name in E6_CONDITIONS)
    return rf"""\begin{{table*}}[!htbp]
\caption{{E6 (exploratory): share of the 243 clips whose answer changes from the original under each video condition, on the option-free readout (top lexicon family) and the six-option readout (arg max over two option orders). Reference: share on which the two shuffles disagree with each other. Every condition sends eight frames: shuffles and reverse reorder the original frames, the apex condition repeats the apex frame, and each third is resampled to eight frames. Last two columns: paired differences with actor bootstrap 95\% CIs (10{{,}}000 draws).}}
\label{{tab:e6}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llcccccccll@{{}}}}
\toprule
Model & Readout & Reference & {heads} & Shuffles $-$ reference & Apex $-$ shuffles\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


def table_e7(d):
    rows = []
    for key, name in INPUTS:
        for m in ("qwen3vl", "gemma4", "molmo2"):
            e = d["e7"][key][m]
            strict, lenient = e["alpha_0.0167"], e["alpha_0.0500"]
            rows.append(f"{name} & {MODEL[m]} & {f3(e['observed_delta_locked'])} & "
                        f"{f3(strict['minimum_detectable_delta_80'])} & {f3(lenient['minimum_detectable_delta_80'])} & "
                        f"{f3(e['normal_check']['alpha_0.0167']['approximate_mdd_80'])} & {f3(strict['power'][0])}\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[!htbp]
\caption{{E7 (exploratory): the smallest face-swap $\delta$ the frozen rule detects with power 0.80, by simulation (each model's item differences centred and shifted; 1{{,}}000 studies per shift resampling 17 actors). Strict: the first Holm step for three models ($0.05/3$); lenient: $0.05$. Normal: $(z_{{1-\alpha}}+z_{{0.8}})$ times the bootstrap SD, strict. Size: simulated pass rate at $\delta=0$, strict.}}
\label{{tab:e7}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llccccc@{{}}}}
\toprule
Input & Model & Observed $\delta$ & Strict & Lenient & Normal & Size\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


def macros_e6_e7(d):
    """Ranges quoted in the text, read from the outputs."""
    e6 = d["e6"]["models"]
    keys = ("option_free_top_family", "six_option_answer")
    ref = [e6[m][k]["reordering_reference"]["mean"] for m in e6 for k in keys]
    shuf = [e6[m][k]["change_rate"][c]["mean"] for m in e6 for k in keys for c in ("shuffle_a", "shuffle_b", "reverse")]
    exc = [e6[m][k]["shuffles_mean_excess"] for m in e6 for k in keys]
    apex = [e6[m][k]["apex_minus_shuffles"] for m in e6 for k in keys]
    e7 = d["e7"]
    mdd = [e7[i][m]["alpha_0.0167"]["minimum_detectable_delta_80"] for i, _ in INPUTS for m in ("qwen3vl", "gemma4", "molmo2")]
    ratio = [e7[i][m]["observed_delta_locked"] / e7[i][m]["alpha_0.0167"]["minimum_detectable_delta_80"]
             for i, _ in INPUTS for m in ("qwen3vl", "gemma4", "molmo2")]
    return "\n".join([
        rf"\newcommand{{\EsixRef}}{{{f3(min(ref))} to {f3(max(ref))}}}",
        rf"\newcommand{{\EsixReorder}}{{{f3(min(shuf))} to {f3(max(shuf))}}}",
        rf"\newcommand{{\EsixExcess}}{{{f3(min(x['mean'] for x in exc))} to {f3(max(x['mean'] for x in exc))}}}",
        rf"\newcommand{{\EsixExcessCI}}{{{f3(min(x['ci95'][0] for x in exc))} to {f3(max(x['ci95'][1] for x in exc))}}}",
        rf"\newcommand{{\EsixApex}}{{{f3(min(x['mean'] for x in apex))} to {f3(max(x['mean'] for x in apex))}}}",
        rf"\newcommand{{\EsixApexLow}}{{{f3(min(x['ci95'][0] for x in apex))}}}",
        rf"\newcommand{{\EsevenMDD}}{{{f3(min(mdd))} to {f3(max(mdd))}}}",
        rf"\newcommand{{\EsevenRatio}}{{{min(ratio):.1f} to {max(ratio):.1f}}}",
    ])


def macros_compute(d):
    """GPU-hours spent scoring (mechanics only), as quoted in the text."""
    s = d["compute"]["stages"]
    one = [v["gpu_hours"] for v in s["stage1_single_face_A3"].values()]
    three = [s["stage3_first_sample_A4"][m]["gpu_hours"] + s["stage3_second_sample_A9"][m]["gpu_hours"]
             for m in s["stage3_first_sample_A4"]]
    cells1 = {v["cells_timed"] for v in s["stage1_single_face_A3"].values()}
    cells3 = {s["stage3_first_sample_A4"][m]["cells_timed"] + s["stage3_second_sample_A9"][m]["cells_timed"]
              for m in s["stage3_first_sample_A4"]}
    if len(cells1) != 1 or len(cells3) != 1:
        raise SystemExit("models differ in their number of timed cells")
    return "\n".join([
        rf"\newcommand{{\ComputeSone}}{{{min(one):.2f} to {max(one):.2f}}}",
        rf"\newcommand{{\ComputeSthree}}{{{min(three):.1f} to {max(three):.1f}}}",
        rf"\newcommand{{\ComputeSoneCells}}{{{cells1.pop():,}}}".replace(",", "{,}"),
        rf"\newcommand{{\ComputeSthreeCells}}{{{cells3.pop():,}}}".replace(",", "{,}"),
    ])


def ci2(pair) -> str:
    return f"({pair[0]:.2f}, {pair[1]:.2f})".replace("-", "$-$")


def p4(p: float) -> str:
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


NATURAL_ROUTE = {"composite_input_A1": "legacy_full", "single_face_A3": "single_face"}
NATURAL_PATTERN = {"composite_input_A1": "composite_input_A1", "single_face_A3": "crop_input_A3"}


def table_natural(d):
    """Main-text table: answer metrics (E4), Stage 2 pattern scores (E10) and face tokens, both inputs."""
    metrics = ("accuracy", "r_p_acted_label", "mean_js_divergence_bits", "modal_agreement", "error_consistency")
    rows = []
    for key, name in INPUTS:
        for i, m in enumerate(("qwen3vl", "gemma4", "molmo2")):
            e = d["e4"][key][m]
            s = d["e10"]["models"][m][NATURAL_PATTERN[key]]
            tokens = d[f"delivery_{m}"]["verdicts"][NATURAL_ROUTE[key]]["gate_1_median_tokens_across_face"]
            values = " & ".join(f3(e[k]["value"]) for k in metrics)
            cis = " & ".join(rf"{{\scriptsize {ci2(e[k]['ci'])}}}" for k in metrics)
            label = name if i == 0 else ""
            rows.append(f"{label} & {MODEL[m]} & {tokens:.1f} & {values} & {f3(s['raw']['score'])} & {f3(s['residual']['score'])}\\\\")
            rows.append(rf" & & & {cis} & {{\scriptsize $P$ {p4(s['raw']['p'])}}} & {{\scriptsize $P$ {p4(s['residual']['p'])}}}\\[2pt]")
        if key == INPUTS[0][0]:
            rows.append(r"\midrule")
    body = "\n".join(rows)
    uniform = f3(d["e4"]["reference_uniform_mean_js_divergence_bits"])
    return rf"""\begin{{table*}}[t]
\caption{{Natural clips, both inputs: answer-level agreement with people (exploratory; actor bootstrap 95\% CIs below each value) and the Stage~2 pattern score. Tokens: median image tokens across the face (delivery gate: 8). $r$: correlation over items of the probability of the acted label. JS: Jensen--Shannon divergence in bits (lower is closer; a uniform guess scores {uniform}). Modal: agreement of modal answers. EC: error consistency. Pattern: the Stage~2 family pattern score (preregistered on the composite input; exploratory on the crop); Residual: the same with each slope matrix's own mean profile removed (exploratory); permutation $P$ below.}}
\label{{tab:metrics}}
\centering\small\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}llcccccccc@{{}}}}
\toprule
Input & Model & Tokens & Acc. & $r$ & JS$\downarrow$ & Modal & EC & Pattern & Residual\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}"""


ABBREV = {"Aligned": "A", "Not aligned": "N", "Inconclusive": "I"}


def table_e8(d):
    rows = []
    for c in d["e8"]["cells"]:
        ds = "liu_WC" if c["dataset"] == "second_sample" else c["dataset"]
        grid = " & ".join(ABBREV[v] for v in c["decision_by_bound"].values())
        rows.append(f"{DATASET[ds]} & {MODEL[c['model']]} & {f3(c['residual_cea'])} & {f3(c['corrected_upper'])} & {grid}\\\\")
    body = "\n".join(rows)
    heads = " & ".join(f"{float(b):.2f}" for b in d["e8"]["bounds"])
    return rf"""\begin{{table}}[!htbp]
\caption{{E8 (exploratory): the Stage~3 outcome if the bound $c$ had been set elsewhere, every other input locked. A: Aligned; N: Not aligned on these renders; I: Inconclusive. Upper: the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$. The 0.30 column is the preregistered rule and reproduces every locked decision.}}
\label{{tab:e8}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llcccccccc@{{}}}}
\toprule
& & & & \multicolumn{{5}}{{c}}{{Bound $c$}}\\
\cmidrule(l){{5-9}}
Dataset & Model & Residual CEA & Upper & {heads}\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}"""


def table_e11(d):
    rows = []
    e = d["e11"]
    for ds in ("basic_WC", "basic_EA", "conversational_WC", "conversational_EA"):
        x = e["individual_observers"][ds]
        s = x["subjects"]
        models = " & ".join(f"{f3(x['models'][m]['locked_residual_cea'])} ({100 * x['models'][m]['share_of_subjects_below']:.0f}\\%)"
                            for m in STAGE3)
        proto = f3(e["textbook_prototypes"][ds]["residual_cea"]) if ds in e["textbook_prototypes"] else "--"
        rows.append(f"{DATASET[ds]} & {s['n']} & {f3(s['median'])} ({f3(s['q25'])}, {f3(s['q75'])}) & "
                    f"{f3(s['min'])}--{f3(s['max'])} & {models} & {proto}\\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[!htbp]
\caption{{E11 (exploratory): anchors on the residual CEA scale. Observers: each observer's effect matrix against the mean of the others in the group, median (quartiles) and range; a single observer's matrix carries its own sampling noise, which lowers these values. Models: the locked residual CEA, with the share of observers it exceeds. Prototypes: a matrix with 1 where an AU is in a basic emotion's textbook prototype (fixed in the analysis code before any estimate), against the human matrix.}}
\label{{tab:e11}}
\centering\small\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{Observers}} & & & \\
\cmidrule(lr){{2-4}}
Dataset & $n$ & Median (quartiles) & Range & Gemma 4 & Qwen3-VL & Prototypes\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


SUBSETS = (("without_AU22_AU27", "Without AU22, 27"), ("flagged_families", "Unconfirmed only"),
           ("confirmed_families", "Confirmed only"))


def table_subsets(d):
    rows = []
    for ds in ORDER:
        for m in STAGE3:
            e = d["a9"]["models"][m] if ds == "liu_WC" else d["a4"]["datasets"][ds][m]
            cells = " & ".join(f3(e["sensitivities"][k]["residual"]) for k, _ in SUBSETS)
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {f3(e['residual']['cfa'])} & {cells}\\\\")
    body = "\n".join(rows)
    heads = " & ".join(h for _, h in SUBSETS)
    return rf"""\begin{{table}}[!htbp]
\caption{{Stage~3 sensitivity analyses of the frozen analyses (preregistered, descriptive): residual CEA on subsets of the 25 AU families, each with the mean profile of the full matrix removed. Confirmed: the four families a detector confirmed in the renders (AU1, 5, 25 and 26); unconfirmed: the other 21; AU22 and AU27 are approximated by the renderer.}}
\label{{tab:subsets}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
Dataset & Model & All 25 & {heads}\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}"""


def macros_review(d):
    """Values quoted in the text from E8 to E11 and the preregistered subset sensitivities."""
    def largest_aligned(cell):
        ok = [float(b) for b, v in cell["decision_by_bound"].items() if v == "Aligned"]
        return f"{max(ok):.2f}" if ok else "none"

    cells = {(c["dataset"], c["model"]): c for c in d["e8"]["cells"]}
    spec = d["e9"]["cue_inputs"]
    mins = [v["lambda_min"] for v in spec.values()]
    comp = {m: d["e10"]["models"][m]["composite_input_A1"] for m in d["e10"]["models"]}
    resid = [c["residual"]["score"] for c in comp.values()]
    obs = d["e11"]["individual_observers"]
    medians = [v["subjects"]["median"] for v in obs.values()]
    lowest = min(v["subjects"]["min"] for v in obs.values())
    proto = d["e11"]["textbook_prototypes"]
    unconfirmed = [d["a4"]["datasets"][ds]["gemma4"]["sensitivities"]["flagged_families"]["residual"]
                   for ds in ("basic_WC", "basic_EA")] + [d["a9"]["models"]["gemma4"]["sensitivities"]["flagged_families"]["residual"]]
    share = lambda ds: f"{100 * obs[ds]['models']['gemma4']['share_of_subjects_below']:.0f}"  # noqa: E731
    lines = {
        "EeightGemmaWC": largest_aligned(cells[("basic_WC", "gemma4")]),
        "EeightGemmaEA": largest_aligned(cells[("basic_EA", "gemma4")]),
        "EeightGemmaSecond": largest_aligned(cells[("second_sample", "gemma4")]),
        "EeightQwenEA": largest_aligned(cells[("basic_EA", "qwen3vl")]),
        "EeightQwenSecond": largest_aligned(cells[("second_sample", "qwen3vl")]),
        "EnineMin": f"{min(mins):.2f} to {max(mins):.2f}",
        "EnineComposite": f"{spec['composite']['lambda_min']:.3f}",
        "EnineCond": f"{spec['composite']['condition_number']:.2f}",
        "EtenResid": f"{min(resid):.2f} to {max(resid):.2f}",
        "EtenResidMaxP": p4(max(c["residual"]["p"] for c in comp.values())),
        "EtenMolmoResid": f3(comp["molmo2"]["residual"]["score"]),
        "EtenMolmoResidP": p4(comp["molmo2"]["residual"]["p"]),
        "EtenQwenResid": f3(comp["qwen3vl"]["residual"]["score"]),
        "EtenGemmaResid": f3(comp["gemma4"]["residual"]["score"]),
        "EelevenMedians": f"{min(medians):.2f} to {max(medians):.2f}",
        "EelevenLowest": f"{lowest:.2f}",
        "EelevenProto": f"{proto['basic_EA']['residual_cea']:.2f} (EA) and {proto['basic_WC']['residual_cea']:.2f} (WC)",
        "EelevenGemmaShareWC": share("basic_WC"),
        "EelevenGemmaShareEA": share("basic_EA"),
        "SubsetGemmaUnconfirmed": f"{min(unconfirmed):.2f} to {max(unconfirmed):.2f}",
    }
    for k in ("e8", "e9", "e10", "e11"):
        if d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is not marked exploratory")
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


def table_e12_e13(d):
    """E12 (prototype) and E13 (cross-group) in one table: what Gemma 4's alignment is made of."""
    e12, e13 = d["e12"], d["e13"]
    rows12 = []
    for key, label in (("basic_WC", "Basic, WC"), ("basic_EA", "Basic, EA"), ("second_sample", "Basic, 2nd sample")):
        for m in STAGE3:
            c = e12["datasets"][key]["models"][m]
            rows12.append(f"{label} & {MODEL[m]} & {c['locked_decision']} & {f3(c['locked_residual_cea'])} & "
                          f"{f3(c['residual_cea_with_prototype'])} & {f3(c['prototype_removed_cea'])}\\\\")
    hs = e12["human_scale"]
    rows12.append(f"\\multicolumn{{3}}{{@{{}}l}}{{People: basic WC against basic EA}} & "
                  f"{f3(hs['basic_WC_vs_basic_EA']['residual_cea'])} & & {f3(hs['basic_WC_vs_basic_EA']['prototype_removed_cea'])}\\\\")
    rows12.append(f"\\multicolumn{{3}}{{@{{}}l}}{{People: 2nd sample against basic WC}} & "
                  f"{f3(hs['second_sample_vs_basic_WC']['residual_cea'])} & & {f3(hs['second_sample_vs_basic_WC']['prototype_removed_cea'])}\\\\")
    rows13 = []
    for task, label in (("basic", "Basic"), ("conversational", "Conv.")):
        t = e13["tasks"][task]
        for m in STAGE3:
            c = t["models"][m]
            rows13.append(f"{label} & {MODEL[m]} & {f3(c['wc_renders_vs_wc_human'])} & {f3(c['wc_renders_vs_ea_human'])} & "
                          f"{f3(c['ea_renders_vs_wc_human'])} & {f3(c['ea_renders_vs_ea_human'])} & {f3(c['wc_renders_vs_ea_renders'])}\\\\")
        rows13.append(f"{label} & People & \\multicolumn{{5}}{{l}}{{WC against EA: {f3(t['human_wc_vs_ea_residual_cea'])}}}\\\\")
    r = e13["reading"]
    return rf"""\begin{{table}}[!htbp]
\caption{{E12 and E13 (exploratory). Top: residual CEA of each model's matrix with the textbook prototype matrix $P$ of E11, and its alignment with people after the prototype direction is removed from both matrices ($A'=R(A)-\langle R(A),p\rangle p$, $p=R(P)/\|R(P)\|$); the two human rows give the same quantities between human matrices. The rule fixed in advance labels an Aligned outcome ``largely the prototype pattern'' if the prototype-removed value is at most 0.10; none is. Bottom: residual CEA across observer groups, each model's matrix from one avatar set against each group's human matrix, and its two matrices against each other. The rule fixed in advance reads Gemma~4's conversational split as ``{r['outcome']}''.}}
\label{{tab:e12}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lllccc@{{}}}}
\toprule
Dataset & Model & Locked outcome & With people & With $P$ & With people, $P$ removed\\
\midrule
{chr(10).join(rows12)}
\bottomrule
\end{{tabular}}

\vspace{{6pt}}
\begin{{tabular}}{{@{{}}llccccc@{{}}}}
\toprule
& & \multicolumn{{2}}{{c}}{{WC renders against}} & \multicolumn{{2}}{{c}}{{EA renders against}} & WC renders against\\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}
Task & Model & WC people & EA people & WC people & EA people & EA renders\\
\midrule
{chr(10).join(rows13)}
\bottomrule
\end{{tabular}}
\end{{table}}"""


def table_e14_e15(d):
    """E14 (intervals that resample observers) and E15 (the Not aligned bound with human reliability)."""
    e14, e15 = d["e14"], d["e15"]
    cells15 = {(c["dataset"], c["model"]): c for c in e15["cells"]}
    rows = []
    for ds in ORDER:
        key = "second_sample" if ds == "liu_WC" else ds
        for m in STAGE3:
            c15 = cells15[(key, m)]
            if key in e14["datasets"]:
                c = e14["datasets"][key]["models"][m]
                iv = f"{ci(c['locked_ci'])} & {ci(c['joint_ci'])} & {ci(c['subjects_only_ci'])}"
            else:
                iv = f"{ci(c15['ci'])} & -- & --"
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {c15['locked_decision']} & {iv} & "
                        f"{f3(c15['frozen_upper_over_sqrt_r_s'])} & {f3(c15['upper_over_sqrt_r_s_r_h'])}\\\\")
    hr = e15["human_reliability"]
    rh = "; ".join(f"{DATASET[ds]} {f3(hr['second_sample' if ds == 'liu_WC' else ds]['r_h'])}"
                   for ds in ORDER)
    return rf"""\begin{{table*}}[!htbp]
\caption{{E14 and E15 (exploratory): the human side of the uncertainty. Locked: the preregistered stimulus-bootstrap 95\% interval, conditional on the human matrix. Joint: stimuli and observers both resampled ({e14['draws']:,} draws; observers within their stimulus set); observers: observers only, the model's matrix fixed. The second sample is not resampled over observers (its subject-level fits are not part of the locked pipeline). Last two columns: the Not aligned quantity, the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$ as frozen, and over $\sqrt{{\mathrm{{rel}}_S\mathrm{{rel}}_H}}$, with $\mathrm{{rel}}_H$ the human residual matrix's split-half reliability ({rh}). Both Not aligned outcomes hold with human reliability included.}}
\label{{tab:e14}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lllccccc@{{}}}}
\toprule
& & & \multicolumn{{3}}{{c}}{{Residual CEA, 95\% interval}} & \multicolumn{{2}}{{c}}{{Upper end over}}\\
\cmidrule(lr){{4-6}}\cmidrule(l){{7-8}}
Dataset & Model & Locked outcome & Locked & Joint & Observers & $\sqrt{{\mathrm{{rel}}_S}}$ & $\sqrt{{\mathrm{{rel}}_S\mathrm{{rel}}_H}}$\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}""".replace("2,000", "2{,}000")


def macros_e12_e15(d):
    """Values quoted in the text from E12 to E15 (DECISIONS 2026-12-22)."""
    e12 = d["e12"]["datasets"]
    g12 = [e12[k]["models"]["gemma4"] for k in ("basic_WC", "basic_EA", "second_sample")]
    if any(c["reading"] for c in g12):
        raise SystemExit("E12 labelled a Gemma 4 outcome; the text assumes none is")
    t13 = d["e13"]["tasks"]
    conv = t13["conversational"]["models"]["gemma4"]
    e14 = d["e14"]["datasets"]
    aligned = {k: v["models"]["gemma4"] for k, v in e14.items() if v["models"]["gemma4"]["locked_decision"] == "Aligned"}
    if not all(c["reading"]["lower_above_0"] for c in aligned.values()):
        raise SystemExit("an E14 joint interval reaches 0; the text assumes none does")
    below = [k for k, c in aligned.items() if not c["reading"]["lower_above_bound"]]
    if below != ["conversational_EA"]:
        raise SystemExit(f"E14: the text names conversational EA as the only lower end below the bound, got {below}")
    widths = [(c["width"]["subjects_only"], c["width"]["stimuli_only"]) for c in aligned.values()]
    n15 = {(c["dataset"], c["model"]): c for c in d["e15"]["cells"] if c["locked_decision"] == "Not aligned"}
    if {c["reading"] for c in n15.values()} != {"holds with human reliability"}:
        raise SystemExit("E15: a Not aligned outcome depends on omitting human reliability; the text assumes not")
    lines = {
        "EtwelveProto": f"{min(c['residual_cea_with_prototype'] for c in g12):.2f} to {max(c['residual_cea_with_prototype'] for c in g12):.2f}",
        "EtwelveRemoved": f"{min(c['prototype_removed_cea'] for c in g12):.2f} to {max(c['prototype_removed_cea'] for c in g12):.2f}",
        "EthirteenGemmaBasic": f"{t13['basic']['models']['gemma4']['wc_renders_vs_ea_renders']:.2f}",
        "EthirteenGemmaConv": f"{conv['wc_renders_vs_ea_renders']:.2f}",
        "EthirteenConvWCtoEA": f3(conv["wc_renders_vs_ea_human"]),
        "EthirteenConvEAtoWC": f3(conv["ea_renders_vs_wc_human"]),
        "EthirteenReading": d["e13"]["reading"]["outcome"],
        "EfourteenGemmaLow": f"{min(c['joint_ci'][0] for c in aligned.values()):.2f}",
        "EfourteenConvEA": "{} to {}".format(*(f3(v) for v in aligned["conversational_EA"]["joint_ci"])),
        "EfourteenWidthRatio": f"{min(a / b for a, b in widths):.1f} to {max(a / b for a, b in widths):.1f}",
        "EfifteenGemma": f3(n15[("conversational_WC", "gemma4")]["upper_over_sqrt_r_s_r_h"]),
        "EfifteenQwen": f3(n15[("second_sample", "qwen3vl")]["upper_over_sqrt_r_s_r_h"]),
    }
    for k in ("e12", "e13", "e14", "e15"):
        if d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is not marked exploratory")
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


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


def tex_text(s: str) -> str:
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(ch, rep)
    return " ".join(s.split())


def table_lit(rows):
    out = []
    for r in rows:
        inferred = {c.strip() for c in r["inferred_cells"].split(";") if c.strip()}
        cells = []
        for code_col, name in LIT_COLUMNS:
            code = r[code_col]
            if code not in LIT_CODES:
                raise SystemExit(f"unknown code {code!r} in {LIT_CSV.name}, ref {r['ref']}")
            cells.append(LIT_CODES[code] + (" (inferred)" if name in inferred else ""))
        out.append(f"\\citet{{{LIT_KEYS[r['ref']]}}} & {tex_text(r['stimuli'])} & " + " & ".join(cells) + "\\\\")
    body = "\n".join(out)
    return rf"""\begin{{table}}[!htbp]
\caption{{The eight recent studies of emotion or mental-state recognition by VLMs cited in \cref{{sec:intro}}, as we coded them. A code records what our reading of the paper found, at the level of reading stated in the coding file; ``not stated'' means not stated in what we read, and ``does not arise'' means the main readout has no option list. Target position: the correct option's position was controlled. One option set: one set of options served every item, so the options cannot identify the answer. Delivery: a check that the face reached the model at a usable resolution. Face dependence: a test that the answer depends on the face; ``partly'' marks an image-free, inverted or altered-image arm with no swapped or mismatched face.}}
\label{{tab:lit}}
\centering\footnotesize\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{2.5cm}}>{{\raggedright\arraybackslash}}p{{6.6cm}}>{{\raggedright\arraybackslash}}p{{1.6cm}}>{{\raggedright\arraybackslash}}p{{1.6cm}}>{{\raggedright\arraybackslash}}p{{1.3cm}}>{{\raggedright\arraybackslash}}p{{1.6cm}}@{{}}}}
\toprule
Study & Stimuli & Target position & One option set & Delivery & Face dependence\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}"""


def main():
    d = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    for k in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13", "e14", "e15"):
        if d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is not marked exploratory")
    head = ["% Generated by research/paper/icml2027/make_icml_tables.py. Do not edit by hand.",
            *[f"% {p.relative_to(ROOT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in (*SOURCES.values(), LIT_CSV)],
            ""]
    tables = {"TabStageThree": table_stage3(d), "TabEone": table_e1(d), "TabEfour": table_e4(d),
              "TabEthree": table_e3(d), "TabEfive": table_e5(d), "TabEsix": table_e6(d), "TabEseven": table_e7(d),
              "TabAtwo": table_a2(d), "TabNatural": table_natural(d), "TabEeight": table_e8(d),
              "TabEeleven": table_e11(d), "TabSubsets": table_subsets(d),
              "TabEtwelve": table_e12_e13(d), "TabEfourteen": table_e14_e15(d),
              "TabLit": table_lit(list(csv.DictReader(LIT_CSV.open(encoding="utf-8"))))}
    parts = [macros_e2(d), macros_e6_e7(d), macros_compute(d), macros_review(d), macros_e12_e15(d)] + [f"\\newcommand{{\\{name}}}{{%\n{body}}}" for name, body in tables.items()]
    OUT.write_text("\n".join(head) + "\n\n".join(parts) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
