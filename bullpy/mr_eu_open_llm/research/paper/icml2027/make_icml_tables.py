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

import numpy as np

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
    "e16": REPRO / "icml_e16_decomposition.json",
    "e17": REPRO / "icml_e17_firmness.json",
    "e17c": REPRO / "icml_e17c_leave_one_face_out.json",
    "e20": REPRO / "icml_e20_cooccurrence.json",
    "e21": REPRO / "icml_e21_renormalised.json",
    "e22": REPRO / "icml_e22_cross_model.json",
    "e23": REPRO / "icml_e23_one_face.json",
    "e24": REPRO / "icml_e24_crop_frame.json",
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
\caption{{Stage 3, every model and dataset, as the frozen analyses wrote them. Bound: the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$, which must fall below 0.30 for Not aligned. Holm $P$ is within each amendment's family of two models. Raw CEA is secondary. Gates: those not passed. Qwen3-VL's conversational values come from effect matrices with no response variation and are undefined (\cref{{tab:e16}}); they are shown as computed.}}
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
\caption{{E5 (exploratory): residual CEA from one option order at a time, with the frozen fit, ridge, human matrix and common-profile removal, against the locked value from the mean over all orders. Last numeric column: single orders at or above 0.30. Qwen3-VL's conversational values come from effect matrices with no response variation and are undefined (\cref{{tab:e16}}); they are shown as computed.}}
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
\caption{{E8 (exploratory): the Stage~3 outcome if the bound $c$ had been set elsewhere, every other input locked. A: Aligned; N: Not aligned on these renders; I: Inconclusive. Upper: the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$. The 0.30 column is the preregistered rule and reproduces every locked decision. Qwen3-VL's conversational values come from effect matrices with no response variation and are undefined (\cref{{tab:e16}}); they are shown as computed.}}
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
           ("confirmed_families", "Confirmed only"), ("without_other", "Without abstain row"))
# Every sensitivity analysis PREREG_A4 ("Sensitivity") and PREREG_A9 list, as the summaries store them, with the
# phrase the main text uses for each (2026-12-25: the amplitude sets, the direct contrast and the abstain row were
# computed in the locked summaries but missing from the paper).
SENS_PHRASE = {"without_AU22_AU27": "without the two approximated AUs", "flagged_families": "on the 21 unconfirmed families",
               "confirmed_families": "on the four confirmed families alone", "without_other": "without the abstain row",
               "direct": "in the direct one-AU contrast", "0.75x": "at 0.75 times amplitude",
               "1x_same": "at 1 times amplitude on the same configurations", "1.25x": "at 1.25 times amplitude",
               "presence": "with AUs coded as present or absent", "frame_max": "on the single frame of largest activation"}


def sensitivity_values(d, ds: str, m: str) -> dict:
    """Every preregistered sensitivity value (residual CEA) of one locked model on one dataset; None where the
    design does not run it (amplitude sets on the EA datasets only, the direct contrast on A4, presence and
    frame_max on the second sample)."""
    if ds == "liu_WC":
        e = d["a9"]["models"][m]
    else:
        e = d["a4"]["datasets"][ds][m]
    out = {k: e["sensitivities"][k]["residual"] for k, _ in SUBSETS}
    out["direct"] = e.get("direct_cfa_residual") if ds != "liu_WC" else None
    scale = d["a4"]["models"][m]["scale"]
    for key, name in (("0.75x", "0.75x"), ("1x_same", "1x_same_configs"), ("1.25x", "1.25x")):
        out[key] = scale.get(f"{ds}_{name}_residual") if ds != "liu_WC" else None
    for key in ("presence", "frame_max"):
        out[key] = e["sensitivities"][key]["residual"] if ds == "liu_WC" else None
    return out


SENS_COLUMNS = (*[k for k, _ in SUBSETS], "direct", "0.75x", "1x_same", "1.25x", "presence", "frame_max")
SENS_HEADS = ("w/o AU22, 27", "Unconf.", "Conf.", "w/o abstain", "Direct", "0.75$\\times$", "1$\\times$ same", "1.25$\\times$",
              "Presence", "Frame max")


def table_subsets(d):
    rows = []
    for ds in ORDER:
        for m in STAGE3:
            e = d["a9"]["models"][m] if ds == "liu_WC" else d["a4"]["datasets"][ds][m]
            vals = sensitivity_values(d, ds, m)
            cells = " & ".join("--" if vals[k] is None else f3(vals[k]) for k in SENS_COLUMNS)
            rows.append(f"{DATASET[ds]} & {MODEL[m]} & {f3(e['residual']['cfa'])} & {cells}\\\\")
    body = "\n".join(rows)
    heads = " & ".join(SENS_HEADS)
    return rf"""\begin{{table}}[!htbp]
\caption{{Stage~3: every preregistered sensitivity analysis of the frozen analyses (descriptive), on residual CEA. Subsets of the 25 AU families take the mean profile from the full matrix: without the two AUs the renderer approximates (AU22, AU27); the 21 families a detector did not confirm; the four it confirmed (AU1, 5, 25 and 26); without the abstain row. Direct: the one-AU contrast against the same identity's neutral face, at amplitude 1. Amplitude sets (EA datasets only): the same configurations rendered at 0.75, 1 and 1.25 times their amplitudes. Presence and frame max (second sample only): AUs coded as present or absent, and the single frame of largest activation. Values for Qwen3-VL's conversational datasets come from effect matrices with no response variation and are undefined (\cref{{tab:e16}}).}}
\label{{tab:subsets}}
\centering\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llccccccccccc@{{}}}}
\toprule
Dataset & Model & All 25 & {heads}\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


def macros_sensitivity(d):
    """Main-text macros: for each locked Aligned outcome, the preregistered sensitivity analyses below the bound."""
    bound = 0.30
    names = {"basic_WC": "basic WC", "basic_EA": "basic EA", "liu_WC": "the second sample", "conversational_EA": "conversational EA",
             "conversational_WC": "conversational WC"}
    holds, falls = [], []
    for ds in ORDER:
        e = d["a9"]["models"]["gemma4"] if ds == "liu_WC" else d["a4"]["datasets"][ds]["gemma4"]
        if e["decision"] != "Aligned":
            continue
        vals = sensitivity_values(d, ds, "gemma4")
        # the 1x fit on the same configurations is the amplitude sets' reference, not a sensitivity of its own
        below = [(k, v) for k in SENS_COLUMNS if k != "1x_same" and (v := vals[k]) is not None and v < bound]
        if not below:
            holds.append(names[ds])
        else:
            falls.append(names[ds] + " falls below it " + ", ".join(f"{SENS_PHRASE[k]} ({v:.3f})" for k, v in below))
    def join(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    text = (f"{join(holds)} stay above the bound in every one" if len(holds) > 1 else f"{join(holds)} stays above the bound in every one")
    lines = {"SensGemmaHolds": text, "SensGemmaFalls": "; ".join(falls)}
    conv = sensitivity_values(d, "conversational_EA", "gemma4")
    lines["SensGemmaConvScale"] = f"{conv['0.75x']:.3f}, {conv['1x_same']:.3f} and {conv['1.25x']:.3f}"
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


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
        "EtenResidMaxP": f"{np.ceil(1000 * max(c['residual']['p'] for c in comp.values())) / 1000:.3f}",  # an upper bound, so "P <=" holds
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
\caption{{E14 and E15 (exploratory): the human side of the uncertainty. Locked: the preregistered stimulus-bootstrap 95\% interval, conditional on the human matrix. Joint: stimuli and observers both resampled ({e14['draws']:,} draws; observers within their stimulus set); observers: observers only, the model's matrix fixed. The second sample is not resampled over observers (its subject-level fits are not part of the locked pipeline). Last two columns: the Not aligned quantity, the interval's upper end over $\sqrt{{\mathrm{{rel}}_S}}$ as frozen, and over $\sqrt{{\mathrm{{rel}}_S\mathrm{{rel}}_H}}$, with $\mathrm{{rel}}_H$ the human residual matrix's split-half reliability ({rh}). Both Not aligned outcomes hold with human reliability included. Qwen3-VL's conversational values come from effect matrices with no response variation and are undefined (\cref{{tab:e16}}); they are shown as computed.}}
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


E16_DATASETS = (("basic_WC", "Basic, WC", "basic"), ("basic_EA", "Basic, EA", "basic"),
                ("second_sample", "Basic, 2nd sample", "second_sample"),
                ("conversational_WC", "Conv., WC", "conversational"), ("conversational_EA", "Conv., EA", "conversational"))
E16_SYSTEMS = {"gemma4": "Gemma 4 E4B", "qwen3vl": "Qwen3-VL-8B", "molmo2": "Molmo2", "qwen3vl_2b": "Qwen3-VL-2B",
               "qwen3vl_4b": "Qwen3-VL-4B", "gemma4_e2b": "Gemma 4 E2B", "pixtral_12b": "Pixtral-12B",
               "internvl35_8b": "InternVL3.5-8B"}
E16_ROW = {"happy": "happiness", "sadness": "sadness", "surprise": "surprise", "anger": "anger", "disgust": "disgust",
           "fear": "fear", "bored": "bored", "interested": "interested", "confused": "confused", "thinking": "thinking",
           "other": "other"}


def _carry(c):
    return f"{', '.join(E16_ROW[r] for r in c['rows'])} ({c['share']:.2f})"


def table_e16(d):
    """E16: which emotion rows and which face regions carry each Aligned outcome, with people's split beside it."""
    e16 = d["e16"]
    rows = []
    for key, label, human_key in E16_DATASETS:
        ds = e16["datasets"][key]
        h = e16["human_reference_by_region"][human_key]
        adf = (f3(sum(h["rows"][r]["contribution"] for r in ("anger", "disgust", "fear")))
               if "anger" in h["rows"] else "")
        block = [f"{label} & People & & {f3(h['residual_cea'])} & & {adf} & {f3(h['regions']['upper'])} & "
                 f"{f3(h['regions']['lower'])} & & \\\\"]
        if "basic" in human_key or human_key == "second_sample":
            pm = ds["prototype_matrix"]
            block.append(f" & Prototype matrix & & {f3(pm['residual_cea'])} & & "
                         f"{f3(sum(pm['rows'][r]['contribution'] for r in ('anger', 'disgust', 'fear')))} & "
                         f"{f3(pm['regions']['upper'])} & {f3(pm['regions']['lower'])} & & \\\\")
        for m, name in E16_SYSTEMS.items():
            c = ds["models"][m]
            if not (c["defined"] and c["stored_outcome"].startswith("Aligned")):
                continue
            rv = c.get("read_vs_unread")
            a = c.get("anger_disgust_fear")
            block.append(f" & {name} & Aligned & {f3(c['residual_cea'])} & {_carry(c['carry_set'])} & "
                         f"{f3(a['joint_contribution']) if a else ''} & {f3(c['regions']['upper'])} & "
                         f"{f3(c['regions']['lower'])} & {f3(rv['residual_cea_read_rows']) if rv else ''} & "
                         f"{f3(rv['residual_cea_unread_rows']) if rv and rv['residual_cea_unread_rows'] is not None else ''}\\\\")
        if "classifier" in ds:
            c = ds["classifier"]
            rv = c["read_vs_unread"]
            block.append(f" & Classifier & & {f3(c['residual_cea'])} & & "
                         f"{f3(sum(c['rows'][r]['contribution'] for r in ('anger', 'disgust', 'fear')))} & "
                         f"{f3(c['regions']['upper'])} & {f3(c['regions']['lower'])} & "
                         f"{f3(rv['residual_cea_read_rows'])} & {f3(rv['residual_cea_unread_rows'])}\\\\")
        rows.append("\n".join(block))
    undefined = sorted({(E16_SYSTEMS[m], lab) for key, lab, _ in E16_DATASETS
                        for m, c in e16["datasets"][key]["models"].items() if not c["defined"]})
    und = "; ".join(f"{m}, {lab}" for m, lab in undefined)
    return rf"""\begin{{table}}[!htbp]
\caption{{E16 (exploratory): what each Aligned outcome rests on. Residual CEA is a sum of contributions, one per emotion row and one per AU family, of the products of the two centred, normalised residual matrices; the columns split it. \emph{{Carried by}}: the fewest rows whose contributions reach 80\% of the value, with their share (above 1 when the other rows sum below zero). \emph{{Anger, disgust, fear}}: the three rows' joint contribution; the rule fixed in advance calls a joint contribution within $\pm0.05$ ``almost nothing''. \emph{{Upper, lower face}}: the contributions of the seven upper-face families (AU1, 2, 4, 5, 6, 7, 43) and the 18 lower-face ones. \emph{{Read, not read}}: residual CEA on the rows of the emotions the system read on the rendered prototypes (positive control) and on the others. People: agreement between the two observer groups (2nd sample: with the first sample's WC group); prototype matrix: the textbook prototype matrix against people. Undefined, because the model's effect matrix has no response variation (norm below 0.01): {und}; their locked outcomes stand. Every value for every system and dataset is in the output file.}}
\label{{tab:e16}}
\centering\small\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lllcp{{0.22\linewidth}}ccccc@{{}}}}
\toprule
Dataset & System & Outcome & Residual CEA & Carried by (share) & \shortstack{{Anger, disgust,\\fear}} & Upper face & Lower face & Read & Not read\\
\midrule
{(chr(10) + chr(92) + "midrule" + chr(10)).join(rows)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}"""


NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen")


def _words(n):
    return NUMBER_WORDS[n] if n < len(NUMBER_WORDS) else str(n)


def none_of(e16, key, model):
    """Mean probability on the abstain option ("None of the above", or "other" on the second sample), from E16."""
    mp = e16["datasets"][key]["models"][model]["mean_probability"]
    hits = [v for k, v in mp.items() if k.lower() in ("none of the above", "other")]
    if len(hits) != 1:
        raise SystemExit(f"{key} {model}: no single abstain option in {sorted(mp)}")
    return float(hits[0])


def macros_e16(d):
    """Main-text macros from E16 (exploratory): what the Aligned outcomes on basic emotions rest on."""
    e16 = d["e16"]
    basic = ("basic_WC", "basic_EA", "second_sample")
    aligned = [(key, m, c) for key in basic for m, c in e16["datasets"][key]["models"].items()
               if c["defined"] and c["stored_outcome"].startswith("Aligned")]
    nothing = [x for x in aligned if x[2]["anger_disgust_fear"]["adds_almost_nothing"]]
    joint = [abs(c["anger_disgust_fear"]["joint_contribution"]) for _, _, c in nothing]
    carried = [x for x in aligned if set(x[2]["carry_set"]["rows"]) <= {"happy", "surprise", "sadness"}]
    read = [c["read_vs_unread"]["residual_cea_read_rows"] for _, _, c in aligned]
    unread = [c["read_vs_unread"]["residual_cea_unread_rows"] for _, _, c in aligned
              if c["read_vs_unread"]["residual_cea_unread_rows"] is not None]
    # (after the fourth review, 2026-12-25) shares of each value, not absolute contributions, which have different totals
    upper = [c["regions"]["upper"] / c["residual_cea"] for _, _, c in aligned]
    human = e16["human_reference_by_region"]
    adf_h = {k: sum(human[k]["rows"][r]["contribution"] for r in ("anger", "disgust", "fear")) for k in ("basic", "second_sample")}
    clf = {key: e16["datasets"][key]["classifier"] for key in basic}
    below = sum(c["furthest_below_gemma4"] == "surprise" for c in clf.values())
    clf_s = [c["rows"]["surprise"]["contribution"] for c in clf.values()]
    gem_s = [e16["datasets"][key]["models"]["gemma4"]["rows"]["surprise"]["contribution"] for key in basic]
    undefined = sum(not c["defined"] for key in e16["datasets"] for c in e16["datasets"][key]["models"].values())
    lines = {
        "EsixteenAligned": _words(len(aligned)),
        "EsixteenCarried": f"{_words(len(carried))} of {_words(len(aligned))}",
        "EsixteenNothing": f"{_words(len(nothing))} of {_words(len(aligned))}",
        "EsixteenNothingMax": f"{max(joint):.3f}",
        "EsixteenHumanADF": f"{adf_h['basic']:.2f} of 0.78 between the observer groups and {adf_h['second_sample']:.2f} of 0.69 for the second sample",
        "EsixteenRead": f"{min(read):.2f} to {max(read):.2f}",
        "EsixteenUnread": f"{f3(min(unread))} to {f3(max(unread))}".replace(".000", ""),
        "EsixteenNoneGemma": ", ".join(f"{none_of(e16, k, 'gemma4'):.2f}" for k in basic[:2]) + f" and {none_of(e16, basic[2], 'gemma4'):.2f}",
        "EsixteenNoneRange": (f"{min(none_of(e16, k, m) for k in basic for m in e16['datasets'][k]['models'] if m != 'molmo2'):.2f} to "
                              f"{max(none_of(e16, k, m) for k in basic for m in e16['datasets'][k]['models'] if m != 'molmo2'):.2f}"),
        "EsixteenNoneMolmo": (f"{min(none_of(e16, k, 'molmo2') for k in basic):.3f} to "
                              f"{max(none_of(e16, k, 'molmo2') for k in basic):.3f}"),
        "EsixteenUpper": f"{round(100 * min(upper))} to {round(100 * max(upper))}\\%".replace("-", "$-$"),
        "EsixteenHumanUpper": (f"{round(100 * human['basic']['regions']['upper'] / human['basic']['residual_cea'])}\\% and "
                               f"{round(100 * human['second_sample']['regions']['upper'] / human['second_sample']['residual_cea'])}\\%"),
        "EsixteenClassifierSurprise": f"{_words(below)} of three",
        "EsixteenClassifierSurpriseValues": f"{min(clf_s):.3f} to {max(clf_s):.3f}, against {min(gem_s):.3f} to {max(gem_s):.3f}",
        "EsixteenUndefined": _words(undefined),
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


E17_ORDER = (("basic_WC", "Basic, WC"), ("basic_EA", "Basic, EA"), ("second_sample", "Basic, 2nd sample"),
             ("conversational_WC", "Conv., WC"), ("conversational_EA", "Conv., EA"))


def _e17_aligned(d):
    """Every Aligned outcome, locked or A10, with E17's and E17(c')'s values beside it."""
    e17, e17c = d["e17"], d["e17c"]
    out = []
    for key, label in E17_ORDER:
        for m, name in E16_SYSTEMS.items():
            b = e17["datasets"][key]["models"][m]
            if b.get("outcome") != "Aligned":
                continue
            c = e17c["datasets"].get(key, {}).get("models", {}).get(m, {})
            out.append({"key": key, "label": label, "model": m, "name": name, "cea": b["residual_cea"], "ci": b["ci"],
                        "strict": b["strict_aligned"], "joint": b.get("joint_ci"),
                        "face_min": c.get("leave_one_face_out_min"),
                        "gender_min": (min(c["as_run_e17c"].values()) if c and key.endswith("_EA") else None)})
    return out


def table_e17(d):
    """E17 (exploratory): how firm each Aligned outcome is."""
    rows = []
    for r in _e17_aligned(d):
        joint = ci(r["joint"]) if r["joint"] else "--"
        face = f3(r["face_min"]) if r["face_min"] is not None else "--"
        gender = f3(r["gender_min"]) if r["gender_min"] is not None else ""
        rows.append(f"{r['label']} & {r['name']} & {f3(r['cea'])} & {ci(r['ci'])} & {'yes' if r['strict'] else 'no'} & "
                    f"{joint} & {face} & {gender}\\\\")
    s = d["e17"]["summary"]
    shift = _defined_shift(d)
    proto = s["prototype_residual_cea_of_human_target"]
    return rf"""\begin{{table}}[!htbp]
\caption{{E17 (exploratory): how firm each Aligned outcome is, locked or decided under A10's gates. \emph{{Strict}}: the stimulus-bootstrap interval's lower end is at least 0.30. \emph{{Joint interval}}: stimuli and observers resampled (E14's method; for the two eligible models, E14's own intervals); none exists for the second sample, whose observer fits are not in the locked pipeline. \emph{{Leave one face out}}: the smallest residual CEA when the model's matrix is refitted without one of the dataset's four synthetic faces (E17(c'), DECISIONS row 127). \emph{{One gender out}}: E17(c) as run, which on the EA datasets left out both faces of one gender (row 127). On the second sample, every model with both matrices defined exceeds its basic WC value by {f3(min(shift.values()))} to {f3(max(shift.values()))} (median {f3(float(np.median(list(shift.values()))))}; Molmo2's second-sample matrix is undefined), while the two human targets sit equally near the prototype matrix ({f3(proto['basic_WC'])} and {f3(proto['second_sample'])}).}}
\label{{tab:e17}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llcccccc@{{}}}}
\toprule
Dataset & Model & Residual CEA & 95\% CI & Strict & Joint interval & Leave one face out & One gender out\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}"""


def _defined_shift(d):
    """E17(d)'s second-sample shift, for models whose basic WC and second-sample matrices are both defined (E16)."""
    e16 = d["e16"]["datasets"]
    return {m: v for m, v in d["e17"]["summary"]["second_sample_minus_basic_WC"].items()
            if e16["basic_WC"]["models"][m]["defined"] and e16["second_sample"]["models"][m]["defined"]}


def _names(items):
    items = list(items)
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def macros_e17(d):
    """Main-text macros from E17 and E17(c') (exploratory)."""
    al = _e17_aligned(d)
    where = {"basic_WC": "basic WC", "basic_EA": "basic EA", "second_sample": "the second sample",
             "conversational_EA": "conversational EA", "conversational_WC": "conversational WC"}
    def who(r):
        return f"{r['name']} on {where[r['key']]}"
    strict_fail = [who(r) for r in al if not r["strict"]]
    with_joint = [r for r in al if r["joint"]]
    joint_fail = [who(r) for r in with_joint if r["joint"][0] < 0.30]
    face_fail = [who(r) for r in al if r["face_min"] is not None and r["face_min"] < 0.30]
    gender_fail = [f"{who(r)} ({f3(r['gender_min'])})" for r in al
                   if r["gender_min"] is not None and r["gender_min"] < 0.30 and not (r["face_min"] < 0.30)]
    firm = [r for r in al if r["strict"] and r["joint"] and r["joint"][0] >= 0.30 and r["face_min"] >= 0.30]
    shift = _defined_shift(d)
    lines = {
        "EseventeenAligned": _words(len(al)),
        "EseventeenStrict": f"{_words(len(al) - len(strict_fail))} of {_words(len(al))}",
        "EseventeenStrictFails": _names(strict_fail),
        "EseventeenJoint": f"{_words(len(with_joint) - len(joint_fail))} of {_words(len(with_joint))}",
        "EseventeenJointFails": _names(joint_fail),
        "EseventeenFaceFails": _names(face_fail),
        "EseventeenGenderFails": _names(gender_fail),
        "EseventeenFirm": f"{_words(len(firm))}",
        "EseventeenFirmCap": f"{_words(len(firm)).capitalize()}",
        "EseventeenFirmList": _names([who(r) for r in firm]),
        "EseventeenShift": f"{min(shift.values()):.2f} to {max(shift.values()):.2f}",
        "EseventeenShiftMedian": f"{float(np.median(list(shift.values()))):.2f}",
        "EseventeenShiftModels": _words(len(shift)),
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


E20_SETS = ("basic_WC", "basic_EA")
E20_SHORT = {"changed the ranking beyond subsampling": "below", "within subsampling's own variation": "within",
             "above subsampling's range": "above", "undefined": "undefined"}


def f2(x: float) -> str:
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def table_e20(d):
    """E20 (exploratory): the cue analysis on the renders when cues co-occur and only Stage 2's AUs are measured."""
    e = d["e20"]["datasets"]
    cells = {k: {m: e[k]["measurements"][m] for m in ("A", "B")} for k in E20_SETS}

    def row(label, f):
        return label + " & " + " & ".join(f(cells[k][m]) for k in E20_SETS for m in ("A", "B")) + "\\\\"

    rnd = lambda c: c["random"]["rho_with_locked"]
    rows = [
        row("Full design", lambda c: f2(c["full"]["rho_with_locked"])),
        row("Co-occurring quarter", lambda c: f2(c["co_occurring"]["rho_with_locked"])),
        row("Random quarters, median", lambda c: f2(rnd(c)["q50"])),
        row("Random quarters, 95\\% range", lambda c: f"{f2(rnd(c)['q025'])} to {f2(rnd(c)['q975'])}"),
        row("Co-occurring against random", lambda c: E20_SHORT[c["reading"]]),
        row("Molmo2's rank of eight, full; co-occurring",
            lambda c: f"{c['full']['molmo2_rank']}; {c['co_occurring']['molmo2_rank']}"),
    ]
    co = {k: e[k]["cooccurrence"] for k in E20_SETS}
    lam = " & ".join(rf"\multicolumn{{2}}{{c}}{{{f2(co[k]['full']['renders']['lambda_min'])}; "
                     rf"{f2(co[k]['co_occurring']['renders']['lambda_min'])}; "
                     rf"{f2(co[k]['random']['renders']['lambda_min']['q50'])}}}" for k in E20_SETS)
    mo = " & ".join(rf"\multicolumn{{2}}{{c}}{{{f2(co[k]['full']['renders']['measured_omitted']['abs_r'])}; "
                    rf"{f2(co[k]['co_occurring']['renders']['measured_omitted']['abs_r'])}}}" for k in E20_SETS)
    n = {k: e[k]["n"] for k in E20_SETS}
    return rf"""\begin{{table}}[!htbp]
\caption{{E20 (exploratory; DECISIONS row 128): the cue analysis on the Stage~3 renders and the same observers when cues co-occur and only Stage~2's AUs are measured. Entries are Spearman's $\rho$ between the eight models' residual CEA in a sample and their locked residual CEA (full design, every AU). \emph{{Co-occurring quarter}}: the quarter of human trials and of renders whose AUs lie closest to a textbook prototype ({n['basic_WC']['kept_renders']:,} and {n['basic_EA']['kept_renders']:,} renders); \emph{{random quarters}}: 500 random subsamples of the same size. \emph{{Stage~2's AUs}}: AU01, AU02, AU04, AU06, AU09, AU12, AU25 and AU26, the AUs of Stage~2's four families, with the other 17 families left out of both fits, as unmeasured cues are in natural data. \emph{{Co-occurring against random}}: whether the co-occurring $\rho$ lies below, within or above the random range. $\lambda_{{\min}}$ of the correlation of the 25 family amplitudes over the renders (left and right merged by the maximum, so the full-design values differ slightly from \cref{{tab:spectra}}'s), in the full design, the co-occurring quarter and the median random quarter; largest $|r|$ between a measured and a left-out family, full and co-occurring. On natural clips, $\lambda_{{\min}}$ is 0.054 for 15 single cues (\cref{{tab:spectra}}), a set not directly comparable with the 25 families.}}
\label{{tab:e20}}
\centering\small\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
& \multicolumn{{2}}{{c}}{{Basic, WC}} & \multicolumn{{2}}{{c}}{{Basic, EA}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Sample & Every AU & Stage~2's AUs & Every AU & Stage~2's AUs\\
\midrule
{chr(10).join(rows)}
\midrule
$\lambda_{{\min}}$, full; co-occurring; random & {lam}\\
Largest $|r|$, measured and left out & {mo}\\
\bottomrule
\end{{tabular}}
\end{{table}}"""


def macros_e20(d):
    """Main-text macros from E20 (exploratory)."""
    e = d["e20"]["datasets"]
    b = {k: e[k]["measurements"]["B"] for k in E20_SETS}
    a = {k: e[k]["measurements"]["A"] for k in E20_SETS}
    co = {k: e[k]["cooccurrence"]["co_occurring"]["renders"]["lambda_min"] for k in E20_SETS}
    last = all(b[k]["co_occurring"]["molmo2_rank"] == 8 for k in E20_SETS)
    lines = {
        "EtwentyRho": f"{f2(b['basic_WC']['co_occurring']['rho_with_locked'])} and "
                      f"{f2(b['basic_EA']['co_occurring']['rho_with_locked'])}",
        "EtwentyRhoAll": f"{f2(a['basic_WC']['co_occurring']['rho_with_locked'])} and "
                         f"{f2(a['basic_EA']['co_occurring']['rho_with_locked'])}",
        "EtwentyLambda": f"{f2(co['basic_WC'])} and {f2(co['basic_EA'])}",
        "EtwentyFullB": f"{f2(b['basic_WC']['full']['rho_with_locked'])} and {f2(b['basic_EA']['full']['rho_with_locked'])}",
        "EtwentyMolmoLast": "last" if last else "not always last",
        "EtwentyLambdaWC": f2(co["basic_WC"]),
        "EtwentyLambdaRandomWC": f2(e["basic_WC"]["cooccurrence"]["random"]["renders"]["lambda_min"]["q50"]),
        "EtwentyRhoWC": f2(b["basic_WC"]["co_occurring"]["rho_with_locked"]),
        "EtwentyFullBEA": f2(b["basic_EA"]["full"]["rho_with_locked"]),
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


E21_ORDER = (("basic_WC", "Basic, WC"), ("basic_EA", "Basic, EA"), ("second_sample", "2nd sample"),
             ("conversational_WC", "Conv., WC"), ("conversational_EA", "Conv., EA"))
E21_WHERE = {"basic_WC": "basic WC", "basic_EA": "basic EA", "second_sample": "the second sample",
             "conversational_WC": "conversational WC", "conversational_EA": "conversational EA"}


def _cell21(v):
    """Locked value (bold if Aligned, u if undefined) and the value with the abstain option dropped."""
    locked = f3(v["stored_residual_cea"])
    if v["stored_outcome"] == "Aligned":
        locked = rf"\textbf{{{locked}}}"
    if not v["stored_defined"]:
        locked += r"$^{u}$"
    return f"{locked} / {f3(v['renormalised'])}"


def table_e21(d):
    """E21 (exploratory): residual CEA with the abstain option dropped on both sides."""
    e = d["e21"]
    rows = [E16_SYSTEMS[m] + " & " + " & ".join(_cell21(e["datasets"][k]["models"][m]) for k, _ in E21_ORDER) + r"\\"
            for m in E16_SYSTEMS]
    rho = " & ".join(f2(e["datasets"][k]["rho_renormalised_vs_locked"]) for k, _ in E21_ORDER)
    ref = e["human_reference"]
    check = [f"{E16_SYSTEMS[m]} on {E21_WHERE[k]} {f3(e['datasets'][k]['models'][m]['check_variant'])}"
             for k, _ in E21_ORDER for m in E16_SYSTEMS if e["datasets"][k]["models"][m]["stored_outcome"] == "Aligned"]
    return rf"""\begin{{table*}}[!htbp]
\caption{{E21 (exploratory; DECISIONS row 129): residual CEA with the abstain option dropped on both sides. Each cell gives the locked or A10 value (bold: Aligned; $^u$: undefined, norm below 0.01) and the value with each render's probabilities renormalised over the named options and the human matrix refitted on the trials where the observer chose a named label. The human reference between the WC and EA groups becomes {f3(ref['basic']['renormalised'])} for basic emotions and {f3(ref['conversational']['renormalised'])} for conversational signals (locked {f3(ref['basic']['locked'])} and {f3(ref['conversational']['locked'])}). Renormalising inside the estimator instead, with every human trial kept and ``other'' left out of the label set, gives for the Aligned outcomes: {_names(check)}. The two versions weight renders differently: per render, a render on which a model almost always abstains counts as much as any other; inside the estimator, it counts for little.}}
\label{{tab:e21}}
\centering\small\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Model & {' & '.join(lab for _, lab in E21_ORDER)}\\
\midrule
{chr(10).join(rows)}
\midrule
Spearman's $\rho$ with the locked values & {rho}\\
\bottomrule
\end{{tabular}}
\end{{table*}}"""


def macros_e21(d):
    """Main-text macros from E21 (exploratory)."""
    e = d["e21"]
    ds = e["datasets"]
    al = [(k, m) for k, _ in E21_ORDER for m in E16_SYSTEMS if ds[k]["models"][m]["stored_outcome"] == "Aligned"]
    below = [(k, m) for k, m in al if ds[k]["models"][m]["renormalised"] < 0.30]
    below_check = [(k, m) for k, m in al if ds[k]["models"][m]["check_variant"] < 0.30]
    wc = ds["basic_WC"]["models"]
    acc = e["accuracy_link"]

    def name(k, m, key):
        return f"{E16_SYSTEMS[m].replace('Gemma 4', 'Gemma~4')}'s on {E21_WHERE[k]} ({f3(ds[k]['models'][m][key])})"

    lines = {
        "EtwentyoneKept": f"{_words(len(al) - len(below))} of the {_words(len(al))}",
        "EtwentyoneBelow": _names([name(k, m, "renormalised") for k, m in below]),
        "EtwentyoneCheckBelow": _names([name(k, m, "check_variant") for k, m in below_check]),
        "EtwentyoneCheckKept": f"{_words(len(al) - len(below_check))} of the {_words(len(al))}",
        "EtwentyoneGemmaWC": f3(wc["gemma4"]["renormalised"]),
        "EtwentyoneSpanWC": f"{f2(min(v['renormalised'] for v in wc.values()))} to "
                            f"{f2(max(v['renormalised'] for v in wc.values()))}",
        "EtwentyoneSpanWCLocked": f"{f2(min(v['stored_residual_cea'] for v in wc.values()))} to "
                                  f"{f2(max(v['stored_residual_cea'] for v in wc.values()))}",
        "EtwentyoneMolmoWC": f2(wc["molmo2"]["renormalised"]),
        "EtwentyoneRankWC": f2(ds["basic_WC"]["rho_renormalised_vs_locked"]),
        "EtwentyoneAccWC": f"{f2(acc['basic_WC']['rho'])}, 95\\% CI {f2(acc['basic_WC']['ci'][0])} to {f2(acc['basic_WC']['ci'][1])}",
        "EtwentyoneAccEA": f"{f2(acc['basic_EA']['rho'])}, {f2(acc['basic_EA']['ci'][0])} to {f2(acc['basic_EA']['ci'][1])}",
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


E22_MEASURES = (("accuracy_real", "Own-face accuracy"), ("crop_residual_pattern_score", "Crop residual pattern score"),
                ("error_consistency", "Error consistency"), ("mean_js_divergence_bits", "JS divergence"))


def _rci(x):
    return f"{f2(x['value'])} ({f2(x['ci'][0])}, {f2(x['ci'][1])})"


def table_e22(d):
    """E22 (exploratory): A10.3's correlations without Molmo2 and with abstention partialled out, and the paired test."""
    e = d["e22"]["datasets"]
    sets = ("basic_WC", "basic_EA")
    rows = []
    for key, label in E22_MEASURES:
        for cond, cl in (("eight", "all eight"), ("without_molmo2", "no Molmo2")):
            rows.append(f"{label}, {cl} & " + " & ".join(
                f"{_rci(e[k]['measures'][key][cond]['rho'])} & {_rci(e[k]['measures'][key][cond]['partial_render_abstention'])}"
                for k in sets) + r"\\")
        if key == "crop_residual_pattern_score":
            rows.append(r"\midrule")
    paired = []
    for cond, cl in (("eight", "all eight"), ("without_molmo2", "no Molmo2")):
        paired.append(f"Accuracy minus crop score, {cl} & " + " & ".join(
            f"{_rci(e[k]['paired'][cond]['rho'])} & {_rci(e[k]['paired'][cond]['partial_render_abstention'])}" for k in sets) + r"\\")
        paired.append(r"\quad one-sided $P$ (bootstrap; Williams) & " + " & ".join(
            f"{e[k]['paired'][cond]['rho']['p_one_sided']:.3f}; {e[k]['paired'][cond]['williams']['p_one_sided']:.3f} & "
            f"{e[k]['paired'][cond]['partial_render_abstention']['p_one_sided']:.3f}" for k in sets) + r"\\")
    crop = d["e22"]["crop_abstention"]
    acc_crop = e["basic_WC"]["measures"]["accuracy_real"]["eight"]["partial_crop_abstention"]
    und = e["basic_WC"]["measures"]["accuracy_real"]["eight"]["partial_render_abstention"]["draws_undefined"]
    return rf"""\begin{{table*}}[!htbp]
\caption{{E22 (exploratory; DECISIONS row 129): A10.3's Spearman correlations across models with residual CEA, without Molmo2 and with abstention partialled out, and the paired difference between the accuracy and crop-score correlations. Entries are $\rho$ and A10.3's percentile bootstrap interval over models (10{{,}}000 draws, seed fixed in A10). \emph{{Partial}}: the measure's and residual CEA's ranks are each regressed on the ranks of the model's mean probability of ``None of the above'' on the dataset's renders before they are correlated; resamples that repeat models leave it undefined in some draws (for accuracy on basic WC, {und:,} of 10{{,}}000). With abstention on natural crops instead ({f2(min(crop.values()))} to {f2(max(crop.values()))} by model), accuracy's partial $\rho$ on basic WC is {_rci(acc_crop)}; the two abstention measures rank the models alike ($\rho={f2(e['basic_WC']['abstention_rank_correlation'])}$). \emph{{Paired}}: the difference on the same draws, with the share of draws at or below zero and Williams's $t$ for dependent correlations \citep{{steiger1980tests}}, both one-sided and both crude with eight models.}}
\label{{tab:e22}}
\centering\small\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
& \multicolumn{{2}}{{c}}{{Basic, WC}} & \multicolumn{{2}}{{c}}{{Basic, EA}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Measure & $\rho$ & Partial $\rho$ & $\rho$ & Partial $\rho$\\
\midrule
{chr(10).join(rows)}
\midrule
{chr(10).join(paired)}
\bottomrule
\end{{tabular}}
\end{{table*}}"""


def macros_e22(d):
    """Main-text macros from E22 (exploratory)."""
    wc = d["e22"]["datasets"]["basic_WC"]
    acc = wc["measures"]["accuracy_real"]
    p = wc["paired"]["eight"]
    lines = {
        "EtwentytwoNoMolmo": f"{f2(acc['without_molmo2']['rho']['value'])}, {f2(acc['without_molmo2']['rho']['ci'][0])} to {f2(acc['without_molmo2']['rho']['ci'][1])}",
        "EtwentytwoPartial": f"{f2(acc['eight']['partial_render_abstention']['value'])}, {f2(acc['eight']['partial_render_abstention']['ci'][0])} to {f2(acc['eight']['partial_render_abstention']['ci'][1])}",
        "EtwentytwoPaired": f"{f2(p['rho']['value'])} ({f2(p['rho']['ci'][0])} to {f2(p['rho']['ci'][1])})",
        "EtwentytwoPairedP": f"{p['rho']['p_one_sided']:.3f}",
        "EtwentytwoWilliamsP": f"{p['williams']['p_one_sided']:.3f}",
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


def table_e23(d):
    """E23 (exploratory): the second sample with one face per configuration."""
    e = d["e23"]
    rows = []
    for m, name in E16_SYSTEMS.items():
        v = e["models"][m]
        u = lambda ok: "" if ok else r"$^{u}$"
        single = [s["residual_cea"] for s in v["single_identity"].values()]
        b = f3(v["design_B"])
        if v["outcome"] == "Aligned":
            b = rf"\textbf{{{b}}}"
        rows.append(f"{name} & {f3(v['basic_WC'])}{u(v['basic_WC_defined'])} & {b}{u(v['design_B_defined'])} & "
                    f"{f3(v['design_A'])}{u(v['design_A_defined'])} & {f3(min(single))} to {f3(max(single))} & "
                    f"{f3(v['four_face_shift'])} & {f3(v['one_face_shift'])}\\\\")
    s = e["summary"]
    return rf"""\begin{{table*}}[!htbp]
\caption{{E23 (exploratory; DECISIONS row 129): the second sample with one face per configuration. \emph{{Four faces}}: the locked design, each configuration's response averaged over its four renders (bold: Aligned). \emph{{One face}}: A9's design A, the preregistered alternative, each configuration's main render only, with its gender as covariate. \emph{{Single identity}}: the range over the four identities, each alone for every configuration. Shifts are the second-sample value minus basic WC's. Over the {_words(len(s['models_compared']))} models with every matrix defined, the median shift is {f3(s['median_one_face_shift'])} with one face and {f3(s['median_four_face_shift'])} with four. $^u$: undefined (norm below 0.01).}}
\label{{tab:e23}}
\centering\small\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Model & Basic WC & Four faces & One face & Single identity & Shift, four faces & Shift, one face\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}"""


def macros_e23(d):
    """Main-text macros from E23 (exploratory)."""
    e = d["e23"]
    s = e["summary"]
    al = [v["design_A"] for v in e["models"].values() if v["outcome"] == "Aligned"]
    lines = {
        "EtwentythreeOne": f2(s["median_one_face_shift"]),
        "EtwentythreeFour": f2(s["median_four_face_shift"]),
        "EtwentythreeAligned": f"{f2(min(al))} to {f2(max(al))}",
        "EtwentythreeAbove": f"{_words(len(s['models_above_basic_WC']))} of {_words(len(s['models_design_A_and_basic_WC_defined']))}",
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


def table_e24(d):
    """E24 (exploratory): the crop pattern score with AUs measured at the crop's own frame."""
    e = d["e24"]
    rows = [f"{E16_SYSTEMS[m]} & {f3(v['composite_residual_score'])} & {f3(v['raw']['score'])} ({pval(v['raw']['p'])}) & "
            f"{f3(v['residual']['score'])} ({pval(v['residual']['p'])})\\\\" for m, v in
            ((m, e["models"][m]) for m in E16_SYSTEMS)]
    cm = e["cross_model"]
    corr = " & ".join([f"{f2(cm[k]['rho'])} ({f2(cm[k]['ci'][0])}, {f2(cm[k]['ci'][1])})" for k in ("basic_WC", "basic_EA")])
    pw = " & ".join([_rci(cm[k]['paired_with_accuracy']) for k in ("basic_WC", "basic_EA")])
    pp = " & ".join([f"{cm[k]['paired_with_accuracy']['p_one_sided']:.3f}; {cm[k]['williams']['p_one_sided']:.3f}"
                     for k in ("basic_WC", "basic_EA")])
    ag = e["family_agreement"]
    return rf"""\begin{{table*}}[!htbp]
\caption{{E24 (exploratory; DECISIONS row 129): the crop's residual pattern score with AUs measured at the crop's own frame. LibreFace and OpenFace~3.0 were read at the frame each crop showed (on the full frame, each detector with its own face alignment; both found a face on all {e['clips']['crop_frame']} clips), and Stage~2's four-family composite was built from them by the frozen code; the ridge strength rechosen by Stage~2's rule is {e['lam_crop']:g} (composite tables: {e['lam_locked']:g}). Per family, the crop-frame and composite tables correlate {f2(min(ag.values()))} to {f2(max(ag.values()))} across clips. $P$: Stage~2's permutation test ({e['n_perm']:,} permutations). Below: Spearman's $\rho$ of the eight crop-frame residual scores with residual CEA (A10.3's bootstrap), and the paired difference from accuracy's correlation, as in \cref{{tab:e22}}.}}
\label{{tab:e24}}
\centering\small\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
Model & Composite tables, residual & Crop frame, raw & Crop frame, residual\\
\midrule
{chr(10).join(rows)}
\midrule
& & Basic, WC & Basic, EA\\
\midrule
$\rho$ with residual CEA & & {corr}\\
Accuracy minus crop-frame score & & {pw}\\
\quad one-sided $P$ (bootstrap; Williams) & & {pp}\\
\bottomrule
\end{{tabular}}
\end{{table*}}"""


def macros_e24(d):
    """Main-text macros from E24 (exploratory)."""
    e = d["e24"]
    wc = e["cross_model"]["basic_WC"]
    mo = e["models"]["molmo2"]["residual"]
    lines = {
        "EtwentyfourRho": f"{f2(wc['rho'])}, {f2(wc['ci'][0])} to {f2(wc['ci'][1])}",
        "EtwentyfourMolmo": f"{f2(mo['score'])}, $P={mo['p']:.3f}$",
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in lines.items())


E19_OUTPUT = REPRO / "icml_e19_prototype_probe.json"  # optional: E19 runs on the cluster and may land late


def macros_e19():
    """The main-text sentence on E19 (exploratory), from its output (pulled 2026-12-25, analysed once)."""
    if not E19_OUTPUT.exists():
        return r"\newcommand{\EnineteenSentence}{}"
    e = json.loads(E19_OUTPUT.read_text(encoding="utf-8"))
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    g, q = e["readings"]["gemma4_31b"]["frozen"], e["readings"]["qwen3vl_32b"]["frozen"]
    large = e["summary"]["larger_models"]
    if not (large["gemma4_31b"]["more_than_sibling"] and large["qwen3vl_32b"]["more_than_sibling"]):
        raise SystemExit("E19: the sentence assumes both larger models read more than their siblings")
    w1, w2 = e["summary"]["wording"]["W1"], e["summary"]["wording"]["W2"]
    if w1["emotions_read_fell"] or w2["emotions_read_fell"] or w1["models"] != w2["models"]:
        raise SystemExit("E19: the sentence assumes no model read fewer emotions under either wording")
    rose = sorted({w1["emotions_read_rose"], w2["emotions_read_rose"]})
    rose_text = words[rose[0]] if len(rose) == 1 else f"{words[rose[0]]} or {words[rose[1]]}"
    fear = sorted({x.split("/")[0] for x in e["summary"]["anger_or_fear_read_by"]["fear"]})
    if e["summary"]["anger_or_fear_read_by"]["anger"]:
        raise SystemExit("E19: the sentence assumes no model read anger")
    sentence = (f"A larger model reads them: under the same rule, Gemma~4 31B read {words[g['emotions_read']]} of six emotions "
                f"(accuracy {f2(g['accuracy'])}, against $1/7$ by chance) and Qwen3-VL-32B {words[q['emotions_read']]}, each more "
                f"than its smaller sibling; with the frozen instruction replaced by either of two neutral wordings, {rose_text} "
                f"of the {words[w1['models']]} models read more emotions and none fewer, and {words[len(fear)]} read fear, "
                f"but no model read anger under any wording (exploratory E19).")
    return rf"\newcommand{{\EnineteenSentence}}{{{sentence}}}"


def main():
    d = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    for k in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13", "e14", "e15", "e16", "e17", "e17c", "e20", "e21", "e22", "e23", "e24"):
        if d[k].get("exploratory") is not True:
            raise SystemExit(f"{k} is not marked exploratory")
    head = ["% Generated by research/paper/icml2027/make_icml_tables.py. Do not edit by hand.",
            *[f"% {p.relative_to(ROOT)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in (*SOURCES.values(), LIT_CSV)],
            ""]
    tables = {"TabStageThree": table_stage3(d), "TabEone": table_e1(d), "TabEfour": table_e4(d),
              "TabEthree": table_e3(d), "TabEfive": table_e5(d), "TabEsix": table_e6(d), "TabEseven": table_e7(d),
              "TabAtwo": table_a2(d), "TabNatural": table_natural(d), "TabEeight": table_e8(d),
              "TabEeleven": table_e11(d), "TabSubsets": table_subsets(d),
              "TabEtwelve": table_e12_e13(d), "TabEfourteen": table_e14_e15(d), "TabEsixteen": table_e16(d), "TabEseventeen": table_e17(d), "TabEtwenty": table_e20(d), "TabEtwentyone": table_e21(d), "TabEtwentytwo": table_e22(d), "TabEtwentythree": table_e23(d), "TabEtwentyfour": table_e24(d),
              "TabLit": table_lit(list(csv.DictReader(LIT_CSV.open(encoding="utf-8"))))}
    parts = [macros_e2(d), macros_e6_e7(d), macros_compute(d), macros_review(d), macros_e12_e15(d), macros_sensitivity(d), macros_e16(d), macros_e17(d), macros_e20(d), macros_e21(d), macros_e22(d), macros_e23(d), macros_e24(d), macros_e19()] + [f"\\newcommand{{\\{name}}}{{%\n{body}}}" for name, body in tables.items()]
    OUT.write_text("\n".join(head) + "\n\n".join(parts) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
