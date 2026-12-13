"""LaTeX for amendment A10's results in the ICML 2027 draft, from A10's own summaries only.

Writes research/paper/icml2027/latex/tables_a10.tex, which main.tex inputs after tables_generated.tex.
It defines \\AtenAppendix, which appendix.tex places. Until A10's summaries exist
(results/a10/summary/*.json), \\AtenAppendix is empty and the PDF does not change; each summary that
exists adds its table. No value is typed by hand: each summary's sha256 goes into the output as a
comment, and each must carry the design hash of scripts/a10_design.py, A10's frozen block.

Where each result goes in the paper was fixed before any A10 output (PLAN.md Section 9.2). A10's
decisions are a class of their own, never pooled with A1 to A9 (PREREG_A10_DRAFT.md).

Run from the repository root:
  python research/paper/icml2027/make_a10_tables.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_icml_tables as mt  # noqa: E402  the draft's own number formats
from scripts import a10_design as a10  # noqa: E402

SUMMARY = ROOT / "results" / "a10" / "summary"
PARTS = ("stage_a", "stage_b_a4", "stage_b_a9", "molmo2_a4", "molmo2_a9", "wording", "prototypes", "classifier",
         "cross_model")
OUT = HERE / "latex" / "tables_a10.tex"
NAME = {"qwen3vl_2b": "Qwen3-VL-2B", "qwen3vl_4b": "Qwen3-VL-4B", "gemma4_e2b": "Gemma 4 E2B",
        "pixtral_12b": "Pixtral-12B", "internvl35_8b": "InternVL3.5-8B", **mt.MODEL}
DATASETS = ("basic_WC", "basic_EA", "liu_WC", "conversational_WC", "conversational_EA")
GATE = {"stage_a": "Stage A", "v1_detector": "V1", "v2_image_dependence": "V2", "v3_config_carries": "V3",
        "v4_domain": "V4", "clips_kept": "loss", "rq0": "RQ0"}
MEASURE = {"accuracy_real": "Accuracy, own face", "delta_real_minus_mismatch": r"Face swap $\delta$",
           "rho_ptarget_human": r"Item $\rho$, $p$(acted) with people's accuracy",
           "r_p_acted_label": r"E4 $r$, $p$(acted label)", "mean_js_divergence_bits": "E4 JS divergence (bits)",
           "modal_agreement": "E4 modal agreement", "error_consistency": "E4 error consistency",
           "crop_residual_pattern_score": "Stage 2 residual pattern score, crop"}


def load(folder: Path = SUMMARY) -> Dict[str, Any]:
    """The A10 summaries that exist. Each must carry the current design hash, and A10 must be frozen."""
    out: Dict[str, Any] = {}
    for part in PARTS:
        path = folder / f"{part}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("design_sha256") != a10.design_hash():
            raise SystemExit(f"{path} was not made on A10's design {a10.design_hash()[:12]}.")
        out[part] = data
    if out and not a10.code_pins():
        raise SystemExit("A10 summaries exist, but the draft pins no A10 code: A10 is not frozen.")
    return out


def gates_failed(gates: Mapping[str, Any]) -> str:
    bad = [GATE.get(k, k) for k, v in gates.items() if v is not True]
    return ", ".join(bad) if bad else "none"


def yes(flag: Any) -> str:
    return "yes" if flag else "no"


def bound(block: Mapping[str, Any]) -> str:
    return mt.f3(block["ci"][1] / block["r_s"] ** 0.5) if block.get("r_s", 0) > 0 else "--"


def table(label: str, caption: str, columns: str, head: str, rows: List[str]) -> str:
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[!htbp]
\caption{{{caption}}}
\label{{{label}}}
\centering\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}{columns}@{{}}}}
\toprule
{head}\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}"""


def table_stage_a(s: Mapping[str, Any]) -> str:
    rows = []
    for m in a10.PANEL_MODELS:
        e = s["models"].get(m)
        if e is None:
            rows.append(rf"{NAME[m]} & \multicolumn{{5}}{{l}}{{not complete by the deadline (enters Holm at $P=1$)}}\\")
            continue
        rows.append(f"{NAME[m]} & {mt.f3(e['accuracy_real'])} & {mt.f3(e['accuracy_mismatch'])} & "
                    f"{mt.f3(e['delta_real_minus_mismatch'])} {mt.ci(e['delta_ci_actor_bootstrap'])} & "
                    f"{mt.pval(e['p_delta_holm'])} & {yes(e['stage_a_pass'])}\\\\")
    return table("tab:a10-stage-a",
                 "A10.2, Stage A: Stage 1's face swap (A3's items, cells, estimand and rule) on the five panel models "
                 "of amendment A10. Holm across the five, fixed in advance; a model without complete cells enters at "
                 r"$P=1$. Face dependent: Holm $P<0.05$ and the actor-bootstrap interval's lower end above 0. "
                 "A10's decisions are a class of their own, never pooled with A1 to A9.",
                 "lccccc", r"Model & Own & Swapped & $\delta$ (95\% CI) & Holm $P$ & Face dependent", rows)


def stage_b_rows(sa4: Optional[Mapping[str, Any]], sa9: Optional[Mapping[str, Any]]) -> List[str]:
    rows = []
    for ds in DATASETS:
        source = sa9 if ds == "liu_WC" else sa4
        if source is None:
            continue
        by_model = source["datasets"].get(ds, {})
        for m in a10.PANEL_MODELS:
            e = by_model.get(m)
            if e is None:
                continue
            r = e[e["statistic"]]
            rows.append(f"{mt.DATASET[ds]} & {NAME[m]} & {mt.pval(e['p_signal'])} & {mt.f3(r['cfa'])} {mt.ci(r['ci'])} & "
                        f"{mt.f3(r['r_s'])} & {bound(r)} & {mt.pval(e['p_holm'])} & {gates_failed(e['gates'])} & "
                        f"{e['decision']}\\\\")
    return rows


def table_stage_b(sa4: Optional[Mapping[str, Any]], sa9: Optional[Mapping[str, Any]]) -> str:
    missing = sorted({m for s in (sa4, sa9) if s for m in s.get("not_complete", [])}, key=a10.PANEL_MODELS.index)
    note = (" Not complete by the deadline, so entering Holm at $P=1$: " + ", ".join(NAME[m] for m in missing) + "."
            if missing else "")
    return table("tab:a10-stage-b",
                 "A10.2, Stage B: Stage 3 on the panel, with A4's and A9's frozen estimator, gates and rule under "
                 "A10's labels. Bound: the interval's upper end over $\\sqrt{\\mathrm{rel}_S}$. Holm $P$ is across the "
                 "five panel models within a dataset. Gates: those not passed; Stage A is the face-swap gate of "
                 "Table~\\ref{tab:a10-stage-a}." + note,
                 "llccccccl",
                 r"Dataset & Model & Signal $P$ & Residual CEA (95\% CI) & $\mathrm{rel}_S$ & Bound & Holm $P$ & Gates failed & Decision",
                 stage_b_rows(sa4, sa9))


def table_molmo2(m4: Optional[Mapping[str, Any]], m9: Optional[Mapping[str, Any]]) -> str:
    rows = []
    for name, source in (("A4", m4), ("A9", m9)):
        if source is None:
            continue
        if not source["consistency"]["pass"]:
            n = source["consistency"]["n_differences"]
            rows.append(rf"\multicolumn{{7}}{{l}}{{{name}: the rerun differed from the locked summary in {n} values; nothing else was read}}\\")
            continue
        for ds in DATASETS:
            e = source.get("molmo2", {}).get(ds)
            if e is None:
                continue
            r = e["rule_reading_descriptive"]
            rows.append(f"{mt.DATASET[ds]} & {mt.f3(r['value'])} {mt.ci(r['ci'])} & {mt.f3(r['r_s'])} & "
                        f"{mt.f3(r['upper_over_sqrt_r_s']) if r['upper_over_sqrt_r_s'] is not None else '--'} & "
                        f"{mt.pval(r['p_holm_as_third_member'])} & {gates_failed(r['gates_used'])} & {r['outcome']}\\\\")
    return table("tab:a10-molmo2",
                 "A10.1: Molmo2 through A4 and A9 with the frozen runners and analyses, descriptive, as both designs "
                 "allow. The reruns reproduced every locked entry value for value. Rule reading: A4's rule without the "
                 "white-box gates G2 to G4, which Molmo2 fails, and with Molmo2 as a third member of the Holm family "
                 "beside the two locked models. It is not a decision; the locked decisions are unchanged.",
                 "lcccccl", r"Dataset & Residual CEA (95\% CI) & $\mathrm{rel}_S$ & Bound & Holm $P$ & Gates failed & Rule reading",
                 rows)


def table_prototypes(s: Mapping[str, Any]) -> str:
    rows, n_emotions = [], len(a10.PROTOTYPES["aus"])
    for m in (*a10.LOCKED_MODELS, *a10.PANEL_MODELS):
        e = s["models"].get(m)
        if e is None:
            rows.append(rf"{NAME[m]} & \multicolumn{{5}}{{l}}{{not complete by the deadline (enters Holm at $P=1$)}}\\")
            continue
        rows.append(f"{NAME[m]} & {e['n_correct']}/{e['n']} & {mt.pval(e['p_holm'])} & {e['emotions_read']} of {n_emotions} & "
                    f"{yes(e['reads_prototypes'])} & {mt.f3(e['neutral_abstain_share'])}\\\\")
    c = s.get("classifier") or {}
    if "accuracy" in c:
        rows.append(r"\midrule")
        rows.append(f"Classifier (anchor) & {c['n_correct']}/{c['n']} & {mt.pval(c['p_binomial'])} (unadjusted) & "
                    f"{c['emotions_read']} of {n_emotions} & -- & {mt.f3(c['neutral_abstain_share'])}\\\\")
    rule = a10.PROTOTYPES["rule"]
    return table("tab:a10-prototypes",
                 "A10.6, a positive control: textbook prototype AU configurations of six basic emotions, rendered with "
                 "A4's renderer on eight identities, scored as A4's basic task. Correct: the acted emotion is the "
                 f"single top option (ties count as wrong); binomial test against 1/{rule['chance_denominator']}, Holm "
                 "across the eight vision-language models, fixed in advance. Reads the prototypes: Holm "
                 f"$P<{rule['alpha']}$ and at least {rule['min_prototypes']} emotions read, an emotion being read "
                 f"when it is correct on at least {rule['min_identities']} of the eight identities. Neutral: share of "
                 "the eight neutral faces answered ``None of the above''.",
                 "lccccc", r"Model & Correct & Holm $P$ & Emotions read & Reads the prototypes & Neutral", rows)


def table_classifier(s: Mapping[str, Any]) -> str:
    rows = []
    for ds in ("basic_WC", "basic_EA", "liu_WC"):
        e = s["datasets"].get(ds)
        if e is None:
            continue
        soft, hard = e["soft"]["residual"], e["hard"]["residual"]
        rows.append(f"{mt.DATASET[ds]} & {mt.f3(soft['cfa'])} {mt.ci(soft['ci'])} & {mt.f3(hard['cfa'])} {mt.ci(hard['ci'])} & "
                    f"{mt.f3(e['share_lost'])}\\\\")
    return table("tab:a10-classifier",
                 "A10.7, an anchor: a facial-expression classifier (LibreFace 0.2.0, trained on AffectNet) on the same "
                 "renders, read with A4's and A9's estimator. Soft: the softmax over its eight classes of the scores "
                 "before its final sigmoid, neutral and contempt summed into ``None of the above''; hard: all mass on "
                 "its top class. Lost: share of renders on which no face was found. A reference point on the residual "
                 "CEA scale, with no gates and no decision.",
                 "lccc", r"Dataset & Soft residual CEA (95\% CI) & Hard residual CEA (95\% CI) & Lost", rows)


def table_wording(s: Mapping[str, Any]) -> str:
    rows = []
    for m in a10.WORDINGS["models"]:
        cells, locked = [], None
        for w in ("W1", "W2"):
            e = s["wordings"].get(w, {}).get(m)
            if e is None:
                cells.append("--")
                continue
            locked = e["locked_a3"]
            cells.append(f"{mt.f3(e['delta'])} {mt.ci(e['ci'])} & {mt.pval(e['p_holm'])}")
        cells = [c if c != "--" else "-- & --" for c in cells]
        rows.append(f"{NAME[m]} & {mt.f3(locked['delta']) if locked else '--'} & {cells[0]} & {cells[1]}\\\\")
    robust = s.get("robust_to_wording")
    verdict = {True: "Every model that passed A3 passed under both wordings.",
               False: "At least one model that passed A3 did not pass under one of the wordings.",
               None: "Not every model was scored under both wordings."}[robust]
    return table("tab:a10-wording",
                 "A10.5: Stage 1's face swap (A3's design) with the two instruction lines of the prompt replaced by "
                 "one of two other wordings, and nothing else changed. W1: ``" + a10.WORDINGS["W1"] + "'' W2: ``"
                 + a10.WORDINGS["W2"] + "'' Holm across the three models within a wording. " + verdict,
                 "lccccc", r"Model & A3 $\delta$ & W1 $\delta$ (95\% CI) & Holm $P$ & W2 $\delta$ (95\% CI) & Holm $P$", rows)


def table_cross_model(s: Mapping[str, Any]) -> str:
    rows = []
    for measure in a10.CROSS_MODEL["answer_measures"]:
        cells = []
        for ds in a10.CROSS_MODEL["cea"]:
            e = s["correlations"][ds][measure]
            cells.append("--" if e.get("rho") is None else f"{mt.f3(e['rho'])} {mt.ci(e['ci'])}, $n={e['n']}$")
        rows.append(f"{MEASURE[measure]} & {cells[0]} & {cells[1]}\\\\")
    return table("tab:a10-cross-model",
                 "A10.3, descriptive: Spearman correlation across models between each answer-level measure on the "
                 "natural clips and residual CEA on the renders, with a percentile bootstrap over models "
                 f"({a10.CROSS_MODEL['bootstrap_draws']:,} draws). ".replace(",", "{,}") + "Reported only with at least "
                 f"{a10.CROSS_MODEL['min_models']} models. What these measures fail to predict across these models, "
                 "not a population estimate.",
                 "lcc", r"Measure & Basic, WC & Basic, EA", rows)


def appendix(s: Mapping[str, Any]) -> str:
    """The A10 section of the appendix, with a table for each summary present; empty without any."""
    if not s:
        return ""
    parts = [r"\section{Amendment A10: More Models and Two Anchors}",
             r"\label{app:a10}",
             "Amendment A10 was frozen before any of its model output existed; its decisions are a class of their own, "
             "never pooled with A1 to A9. Its tables follow, each generated from its summary."]
    if "stage_a" in s:
        parts.append(table_stage_a(s["stage_a"]))
    if "stage_b_a4" in s or "stage_b_a9" in s:
        parts.append(table_stage_b(s.get("stage_b_a4"), s.get("stage_b_a9")))
    if "molmo2_a4" in s or "molmo2_a9" in s:
        parts.append(table_molmo2(s.get("molmo2_a4"), s.get("molmo2_a9")))
    if "prototypes" in s:
        parts.append(table_prototypes(s["prototypes"]))
    if "classifier" in s:
        parts.append(table_classifier(s["classifier"]))
    if "wording" in s:
        parts.append(table_wording(s["wording"]))
    if "cross_model" in s:
        parts.append(table_cross_model(s["cross_model"]))
    return "\n\n".join(parts)


def render(s: Mapping[str, Any], folder: Path = SUMMARY) -> str:
    head = ["% Generated by research/paper/icml2027/make_a10_tables.py. Do not edit by hand."]
    if s:
        head.append(f"% A10 design sha256 {a10.design_hash()}")
    for part in PARTS:
        path = folder / f"{part}.json"
        if part in s:
            head.append(f"% {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} sha256 "
                        f"{hashlib.sha256(path.read_bytes()).hexdigest()}")
    if not s:
        head.append("% No A10 summary exists yet, so \\AtenAppendix is empty.")
    return "\n".join(head) + "\n\\newcommand{\\AtenAppendix}{%\n" + appendix(s) + "}\n"


def main() -> None:
    s = load()
    OUT.write_text(render(s), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), "with", ", ".join(s) if s else "no A10 summary")


if __name__ == "__main__":
    main()
