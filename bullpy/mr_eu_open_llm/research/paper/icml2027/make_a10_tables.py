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
import math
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


def missing(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x: Any) -> str:
    """A value to three places, or a dash where the analysis wrote none (None or NaN)."""
    return "--" if missing(x) else mt.f3(x)


def interval(pair: Any) -> str:
    return "(--)" if pair is None or any(missing(v) for v in pair) else mt.ci(pair)


def pv(p: Any) -> str:
    """The draft's p format, which cannot show p below 0.000005 (A10.6's binomial p can be near 1e-41)."""
    if missing(p):
        return "--"
    return r"$<10^{-5}$" if p < 1e-5 else mt.pval(p)


COUNT = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def count(n: int) -> str:
    return COUNT.get(n, str(n))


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
                    f"{pv(e['p_delta_holm'])} & {yes(e['stage_a_pass'])}\\\\")
    return table("tab:a10-stage-a",
                 "A10.2, Stage A: Stage 1's face swap (A3's items, cells, estimand and rule) on the five panel models "
                 "of amendment A10. Own, Swapped: accuracy with the item's own face and with a partner clip's face (a different label and actor); "
                 r"$\delta$: their difference, with its actor-bootstrap 95\% CI. Holm across the five, fixed in advance; "
                 r"a model without complete cells enters at $P=1$. Face dependent: Holm $P<0.05$ and the interval's "
                 "lower end above 0. "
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
            rows.append(f"{mt.DATASET[ds]} & {NAME[m]} & {pv(e['p_signal'])} & {mt.f3(r['cfa'])} {mt.ci(r['ci'])} & "
                        f"{mt.f3(r['r_s'])} & {bound(r)} & {pv(e['p_holm'])} & {gates_failed(e['gates'])} & "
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
                 "Table~\\ref{tab:a10-stage-a}. Qwen3-VL-4B's conversational values come from effect matrices with no "
                 "response variation and are undefined (E16, Table~\\ref{tab:e16}); they are shown as computed." + note,
                 "llccccccl",
                 r"Dataset & Model & Signal $P$ & Residual CEA (95\% CI) & $\mathrm{rel}_S$ & Bound & Holm $P$ & Gates failed & Decision",
                 stage_b_rows(sa4, sa9))


READING = {"Aligned": "Aligned", "Not aligned": "Not aligned on these renders", "Inconclusive": "Inconclusive"}
GATE_TEXT = {"v4_domain": "the domain gate", "v1_detector": "the detector gate", "v2_image_dependence": "the image gate",
             "v3_config_carries": "the carry-across-identities check", "clips_kept": "the loss limit", "rq0": "RQ0",
             "stage_a": "the face-swap gate"}


def table_molmo2(m4: Optional[Mapping[str, Any]], m9: Optional[Mapping[str, Any]]) -> str:
    rows = []
    reproduced = all(s["consistency"]["pass"] for s in (m4, m9) if s is not None)
    for name, source in (("A4", m4), ("A9", m9)):
        if source is None:
            continue
        if not source["consistency"]["pass"]:
            n = source["consistency"]["n_differences"]
            rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{name}: the rerun differed from the locked summary in {n} values; nothing else was read}}\\")
            continue
        for ds in DATASETS:
            e = source.get("molmo2", {}).get(ds)
            if e is None:
                continue
            r = e["rule_reading_descriptive"]
            rows.append(f"{mt.DATASET[ds]} & {mt.f3(r['value'])} {mt.ci(r['ci'])} & {mt.f3(r['r_s'])} & "
                        f"{mt.f3(r['upper_over_sqrt_r_s']) if r['upper_over_sqrt_r_s'] is not None else '--'} & "
                        f"{pv(r['p_holm_as_third_member'])} & {gates_failed(r['gates_used'])} & {READING[r['outcome']]}\\\\")
    return table("tab:a10-molmo2",
                 "A10.1: Molmo2 through A4 and A9 with the frozen runners and analyses, descriptive, as both designs "
                 "allow. " + ("The reruns reproduced every locked entry value for value. " if reproduced else
                              "Where a rerun did not reproduce the locked entries, nothing else was read from it. ")
                 + "Rule reading: A4's rule without the "
                 "white-box gates G2 to G4, which Molmo2 fails, and with Molmo2's $P$ Holm-adjusted beside Gemma 4's "
                 "and Qwen3-VL's, the family A4 would have had with Molmo2 eligible. It is not a decision; the locked "
                 "decisions are unchanged, and Gemma 4's and Qwen3-VL's rows are in Table~\\ref{tab:stage3-full}. "
                 "Its second-sample value comes from an effect matrix with no response variation and is undefined "
                 "(E16, Table~\\ref{tab:e16}); it is shown as computed.",
                 "lcccccl", r"Dataset & Residual CEA (95\% CI) & $\mathrm{rel}_S$ & Bound & Holm $P$ & Gates failed & Rule reading",
                 rows)


def per_emotion(e: Mapping[str, Any]) -> str:
    """Identities correct for each emotion, in bold where the emotion is read."""
    least = a10.PROTOTYPES["rule"]["min_identities"]
    cells = []
    for label in sorted(a10.PROTOTYPES["aus"]):
        k = e["per_emotion"][label]["identities_correct"]
        cells.append(rf"\textbf{{{k}}}" if k >= least else str(k))
    return " & ".join(cells)


def table_prototypes(s: Mapping[str, Any]) -> str:
    rows, emotions = [], sorted(a10.PROTOTYPES["aus"])
    family = (*a10.LOCKED_MODELS, *a10.PANEL_MODELS)
    span = 4 + len(emotions)
    for m in family:
        e = s["models"].get(m)
        if e is None:
            rows.append(rf"{NAME[m]} & \multicolumn{{{span}}}{{l}}{{not complete by the deadline (enters Holm at $P=1$)}}\\")
            continue
        rows.append(f"{NAME[m]} & {e['n_correct']}/{e['n']} & {pv(e['p_holm'])} & {per_emotion(e)} & "
                    f"{yes(e['reads_prototypes'])} & {num(e['neutral_abstain_share'])}\\\\")
    c = s.get("classifier")
    if c is not None:
        rows.append(r"\midrule")
        if "accuracy" in c:
            rows.append(f"Classifier (anchor) & {c['n_correct']}/{c['n']} & {pv(c['p_binomial'])} (unadjusted) & "
                        f"{per_emotion(c)} & -- & {num(c['neutral_abstain_share'])}\\\\")
        else:
            rows.append(rf"Classifier (anchor) & \multicolumn{{{span}}}{{l}}{{no face found on "
                        rf"{len(c['faces_not_found'])} renders, so not read}}\\")
    rule, n_ids = a10.PROTOTYPES["rule"], len(a10.PROTOTYPES["identities"])
    neutral = (f" Neutral: share of the {count(n_ids)} neutral faces answered ``None of the above''."
               if a10.PROTOTYPES["neutral"] else "")
    head = " & ".join(["Model", "Correct", "Holm $P$", *(a10.PROTOTYPES["label_of"][k] for k in emotions),
                       "Reads the prototypes", "Neutral"])
    return table("tab:a10-prototypes",
                 f"A10.6, a positive control: the classic prototype AU configurations of {count(len(emotions))} basic "
                 f"emotions, rendered with A4's renderer on {count(n_ids)} identities, scored as A4's basic task. "
                 "Correct: the acted emotion is the single top option (ties count as wrong); binomial test against "
                 f"1/{rule['chance_denominator']}, Holm across the {count(len(family))} vision-language models, fixed "
                 f"in advance. Under each emotion: the identities, of {count(n_ids)}, on which it is correct, in bold "
                 f"where the emotion is read (at least {count(rule['min_identities'])}). Reads the prototypes: Holm "
                 f"$P<{rule['alpha']}$ and at least {count(rule['min_prototypes'])} emotions read." + neutral,
                 "lcc" + "c" * len(emotions) + "cc", head, rows)


def table_classifier(s: Mapping[str, Any]) -> str:
    rows = []
    for ds in ("basic_WC", "basic_EA", "liu_WC"):
        e = s["datasets"].get(ds)
        if e is None:
            continue
        soft, hard = e["soft"]["residual"], e["hard"]["residual"]
        rows.append(f"{mt.DATASET[ds]} & {num(soft['cfa'])} {interval(soft['ci'])} & {num(hard['cfa'])} {interval(hard['ci'])} & "
                    f"{num(e['share_lost'])}\\\\")
    version = a10.CLASSIFIER["package"].split("==")[1]
    return table("tab:a10-classifier",
                 f"A10.7, an anchor: a facial-expression classifier (LibreFace {version}, trained on AffectNet) on the "
                 "same renders, read with A4's and A9's estimator. Soft: the softmax over its eight classes of the "
                 "scores before its final sigmoid, neutral and contempt summed into ``None of the above''; hard: all "
                 "mass on its top class. Lost: share of the dataset's main configurations left out because no face was "
                 "found in a render. A reference point on the residual CEA scale, with no gates and no decision.",
                 "lccc", r"Dataset & Soft residual CEA (95\% CI) & Hard residual CEA (95\% CI) & Lost", rows)


def table_wording(s: Mapping[str, Any]) -> str:
    rows = []
    for m in a10.WORDINGS["models"]:
        cells, locked = [], None
        for w in ("W1", "W2"):
            e = s["wordings"].get(w, {}).get(m)
            if e is None:
                cells.append("-- & --")
                continue
            locked = e["locked_a3"]
            cells.append(f"{num(e['delta'])} {interval(e['ci'])} & {pv(e['p_holm'])}")
        rows.append(f"{NAME[m]} & {num(locked['delta']) if locked else '--'} & {cells[0]} & {cells[1]}\\\\")
    robust = s.get("robust_to_wording")
    verdict = {True: "Every model that passed A3 passed under both wordings.",
               False: "At least one model that passed A3 did not pass under one of the wordings.",
               None: "Not every model was scored under both wordings."}[robust]
    return table("tab:a10-wording",
                 "A10.5: Stage 1's face swap (A3's design) with the two instruction lines of the prompt replaced by "
                 "one of two other wordings, and nothing else changed. W1: ``" + mt.tex_text(a10.WORDINGS["W1"]) + "'' "
                 "W2: ``" + mt.tex_text(a10.WORDINGS["W2"]) + "'' Holm across the three models within a wording. " + verdict,
                 "lccccc", r"Model & A3 $\delta$ & W1 $\delta$ (95\% CI) & Holm $P$ & W2 $\delta$ (95\% CI) & Holm $P$", rows)


def table_cross_model(s: Mapping[str, Any]) -> str:
    rows = []
    for measure in a10.CROSS_MODEL["answer_measures"]:
        cells = []
        for ds in a10.CROSS_MODEL["cea"]:
            e = s["correlations"][ds][measure]
            cells.append("--" if missing(e.get("rho")) else f"{num(e['rho'])} {interval(e.get('ci'))}, $n={e['n']}$")
        rows.append(f"{MEASURE[measure]} & " + " & ".join(cells) + "\\\\")
    columns = "l" + "c" * len(a10.CROSS_MODEL["cea"])
    head = "Measure & " + " & ".join(mt.DATASET[ds] for ds in a10.CROSS_MODEL["cea"])
    return table("tab:a10-cross-model",
                 "A10.3, descriptive: Spearman correlation across models between each answer-level measure on the "
                 "natural clips and residual CEA on the renders, with a percentile bootstrap over models "
                 f"({a10.CROSS_MODEL['bootstrap_draws']:,} draws). ".replace(",", "{,}") + "Reported only with at least "
                 f"{count(a10.CROSS_MODEL['min_models'])} models. What these measures fail to predict across these models, "
                 "not a population estimate. A dash: undefined, as where a measure does not vary across the models.",
                 columns, head, rows)


def equivalence(root: Path = ROOT) -> str:
    """One sentence on the generic runner's equivalence records listed in the draft, read from the records."""
    records = {}
    for name, digest in a10.equivalence_records().items():
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            records[name] = json.loads(path.read_text(encoding="utf-8"))
    gpu = [r for r in records.values() if r["device"] == "cuda"]
    cpu = [r for r in records.values() if r["device"] == "cpu"]
    if not gpu:
        return ""
    tol = a10.EQUIVALENCE["tolerance_nats"]
    largest = max(r["max_gap_nats"] for r in gpu)
    text = (f"The generic runner that scored the panel was first checked against the locked models' A3 cells: on one "
            f"A100 it reproduced {sum(r['n_cells'] for r in gpu if r['pass'])} of {sum(r['n_cells'] for r in gpu)} cells "
            f"of {listing([NAME[r['model']] for r in gpu])} "
            + ("exactly" if largest == 0 else f"within {tol} nats (largest gap {largest:.3g})"))
    failed = [r for r in cpu if not r["pass"]]
    if failed:
        gaps = listing(["%.2f" % r["median_gap_nats"] for r in failed])
        text += (f"; on CPU in bfloat16 the median gaps were {gaps} "
                 f"nats ({listing([NAME[r['model']] for r in failed])}), so by the rule fixed in advance no panel model "
                 f"of {'that family' if len(failed) == 1 else 'those families'} was scored on CPU")
    return text + "."


def appendix(s: Mapping[str, Any]) -> str:
    """The A10 section of the appendix, with a table for each summary present; empty without any."""
    if not s:
        return ""
    parts = [r"\section{Amendment A10: More Models and Two Anchors}",
             r"\label{app:a10}",
             "Amendment A10 was frozen before any of its model output existed; its decisions are a class of their own, "
             "never pooled with A1 to A9. Its tables follow, each generated from its summary. " + equivalence()]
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


# The main text's A10 numbers (PLAN.md Section 9.2), defined only once their summary exists, so the main
# text can name one only after its result is in. Locked values they are set against come from the locked summaries.
LOCKED_SUMMARY = {"a4": ROOT / "results" / "a4" / "summary.json", "a9": ROOT / "results" / "a9" / "summary.json"}
IN_TEXT = {"basic_WC": "basic WC", "basic_EA": "basic EA", "liu_WC": "the second sample",
           "conversational_WC": "conversational WC", "conversational_EA": "conversational EA"}
SOME = {0: "none", 1: "one", **COUNT}
NOUN = {"anger": "anger", "disgust": "disgust", "fear": "fear", "happy": "happiness", "sadness": "sadness",
        "surprise": "surprise"}


def locked_residual(model: str) -> Dict[str, float]:
    """A locked model's residual CEA on the three basic-emotion datasets (A4's two, A9's second sample)."""
    a4 = json.loads(LOCKED_SUMMARY["a4"].read_text(encoding="utf-8"))
    a9 = json.loads(LOCKED_SUMMARY["a9"].read_text(encoding="utf-8"))
    out = {ds: a4["datasets"][ds][model]["residual"]["cfa"] for ds in ("basic_WC", "basic_EA")}
    out["liu_WC"] = a9["models"][model]["residual"]["cfa"]
    return out


def f2(x: float) -> str:
    """Two places, with a typeset minus, as the draft's f3."""
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def word(n: int) -> str:
    return SOME.get(n, str(n))


def of(n: int, total: int) -> str:
    return f"all {word(total)}" if n == total and total > 2 else f"{word(n)} of {word(total)}"


def listing(items: List[str]) -> str:
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def macros(s: Mapping[str, Any], locked: Optional[Mapping[str, Mapping[str, float]]] = None) -> List[str]:
    out: List[str] = []
    if "classifier" in s:
        from scripts import a4_design as d

        found = [ds for ds in ("basic_WC", "basic_EA", "liu_WC") if ds in s["classifier"]["datasets"]]
        soft = {ds: s["classifier"]["datasets"][ds]["soft"]["residual"]["cfa"] for ds in found}
        gemma = (locked or {}).get("gemma4") or locked_residual("gemma4")
        out += [rf"\newcommand{{\AtenClassifierCEA}}{{{listing([f'{f2(soft[ds])} ({IN_TEXT[ds]})' for ds in found])}}}",
                rf"\newcommand{{\AtenClassifierBelowGemma}}{{{of(sum(soft[ds] < gemma[ds] for ds in found), len(found))}}}",
                rf"\newcommand{{\AtenClassifierBelowBound}}{{{of(sum(soft[ds] < d.SESOI_CFA for ds in found), len(found))}}}"]
    if "prototypes" in s:
        family = (*a10.LOCKED_MODELS, *a10.PANEL_MODELS)
        models = s["prototypes"]["models"]
        readers = [NAME[m].replace(" ", "~") for m in family if m in models and models[m]["reads_prototypes"]]
        accuracy = [models[m]["accuracy"] for m in family if m in models]
        out += [rf"\newcommand{{\AtenProtoRead}}{{{of(len(readers), len(family))}}}",
                rf"\newcommand{{\AtenProtoReaders}}{{{listing(readers) if readers else 'none'}}}",
                rf"\newcommand{{\AtenProtoAccuracy}}{{{f2(min(accuracy))} to {f2(max(accuracy))}}}" if accuracy else
                r"\newcommand{\AtenProtoAccuracy}{--}"]
        # per emotion (added 2026-12-22, after A10.6's summary): emotions most of the models read, those none read
        least = a10.PROTOTYPES["rule"]["min_identities"]
        emotions = sorted(a10.PROTOTYPES["aus"])
        n_read = {k: sum(models[m]["per_emotion"][k]["identities_correct"] >= least for m in models) for k in emotions}
        common = [k for k in emotions if 2 * n_read[k] > len(family)]
        both = sum(all(models[m]["per_emotion"][k]["identities_correct"] >= least for k in common) for m in models)
        out += [rf"\newcommand{{\AtenProtoCommon}}{{{listing([NOUN[k] for k in common]) if common else 'no emotion'}}}",
                rf"\newcommand{{\AtenProtoCommonCount}}{{{of(both, len(family)) if common else '--'}}}",
                rf"\newcommand{{\AtenProtoNever}}{{{listing([NOUN[k] for k in emotions if n_read[k] == 0]) or 'no emotion'}}}"]
        if "gemma4" in models:
            out.append(rf"\newcommand{{\AtenProtoGemma}}{{{word(models['gemma4']['emotions_read'])}}}")
        c = s["prototypes"].get("classifier")
        if c is not None and "accuracy" in c:
            out += [rf"\newcommand{{\AtenProtoClassifier}}{{{c['n_correct']} of {c['n']}}}",
                    rf"\newcommand{{\AtenProtoClassifierRead}}{{{word(c['emotions_read'])}}}"]
    if "stage_a" in s:
        models = s["stage_a"]["models"]
        deltas = [models[m]["delta_real_minus_mismatch"] for m in a10.PANEL_MODELS if m in models]
        passed = [NAME[m].replace(" ", "~") for m in a10.PANEL_MODELS if m in models and models[m]["stage_a_pass"]]
        out += [rf"\newcommand{{\AtenStageAPass}}{{{of(len(passed), len(a10.PANEL_MODELS))}}}",
                rf"\newcommand{{\AtenStageAPassed}}{{{listing(passed) if passed else 'none'}}}",
                rf"\newcommand{{\AtenStageADelta}}{{{f2(min(deltas))} to {f2(max(deltas))}}}" if deltas else
                r"\newcommand{\AtenStageADelta}{--}"]
    if "stage_b_a4" in s or "stage_b_a9" in s:
        entries = [(ds, m, e) for part in ("stage_b_a4", "stage_b_a9") if part in s
                   for ds, by_model in s[part]["datasets"].items() for m, e in by_model.items()]
        for outcome, name in (("Aligned", "Aligned"), ("Not aligned", "NotAligned"), ("Inconclusive", "Inconclusive")):
            out.append(rf"\newcommand{{\AtenStageB{name}}}{{{word(sum(e['outcome'] == outcome for _, _, e in entries))}}}")
        aligned = [m for m in a10.PANEL_MODELS if any(e["outcome"] == "Aligned" and mm == m for _, mm, e in entries)]
        out += [rf"\newcommand{{\AtenStageBCells}}{{{len(entries)}}}",
                rf"\newcommand{{\AtenStageBAlignedModels}}{{{listing([NAME[m] for m in aligned]) if aligned else 'none'}}}"]
        # (2026-12-25, after Stage B A4's summary and before A9's) for the abstract: how many panel models were Aligned
        # anywhere, and how many conversational entries were Aligned
        conversational = sum(e["outcome"] == "Aligned" for ds, _, e in entries if ds.startswith("conversational"))
        out += [rf"\newcommand{{\AtenStageBAlignedOf}}{{{of(len(aligned), len(a10.PANEL_MODELS))}}}",
                rf"\newcommand{{\AtenStageBConversationalAligned}}{{{word(conversational)}}}"]
    molmo = [(ds, e["rule_reading_descriptive"]) for part in ("molmo2_a4", "molmo2_a9") if part in s
             and s[part]["consistency"]["pass"] for ds, e in s[part].get("molmo2", {}).items()]
    if molmo:
        values = [r["value"] for _, r in molmo]
        groups = {}
        for ds, r in sorted(molmo, key=lambda x: DATASETS.index(x[0])):
            groups.setdefault(READING[r["outcome"]], []).append(IN_TEXT.get(ds, mt.DATASET[ds]))
        # (2026-12-23, after A10.1's summaries) one reading on every dataset is said as such; the gates failed on all
        if len(groups) == 1 and len(molmo) > 2:
            readings = f"{next(iter(groups))} on all {word(len(molmo))} datasets"
        else:
            readings = listing([f"{k} on {listing(v)}" for k, v in groups.items()])
        failed = [k for k in molmo[0][1]["gates_used"] if all(r["gates_used"].get(k) is not True for _, r in molmo)]
        present = [part for part in ("molmo2_a4", "molmo2_a9") if part in s]
        out += [rf"\newcommand{{\AtenMolmoCEA}}{{{f2(min(values))} to {f2(max(values))}}}",
                rf"\newcommand{{\AtenMolmoReadings}}{{{readings}}}",
                rf"\newcommand{{\AtenMolmoGates}}{{{listing([GATE_TEXT.get(k, k) for k in failed]) or 'no gate'}}}",
                rf"\newcommand{{\AtenMolmoLocked}}{{{'all' if all(s[x]['consistency']['pass'] for x in present) else 'not all'}}}"]
    if "wording" in s:
        deltas = [e["delta"] for w in s["wording"]["wordings"].values() for e in w.values() if not missing(e["delta"])]
        out.append(rf"\newcommand{{\AtenWordingDelta}}{{{f2(min(deltas))} to {f2(max(deltas))}}}" if deltas else
                   r"\newcommand{\AtenWordingDelta}{--}")
        # (2026-12-23, before any wording cell was read) the draft's reading: "robust to wording" only if every
        # model that passed A3 passes under both wordings; and how many model-wording pairs were face dependent
        pairs = [e for w in s["wording"]["wordings"].values() for e in w.values()]
        robust = {True: "robust to wording", False: "not robust to wording",
                  None: "not yet tested under both wordings"}[s["wording"].get("robust_to_wording")]
        dependent = sum(bool(e["face_dependent"]) for e in pairs)
        out += [rf"\newcommand{{\AtenWordingFaceDep}}{{{of(dependent, len(pairs))}}}",
                rf"\newcommand{{\AtenWordingRobust}}{{{robust}}}"]
    if "cross_model" in s:
        # (2026-12-23, before A10.3 ran) basic WC, the dataset every model has: how many models entered, the range of
        # the eight correlations, and how many of their bootstrap intervals include zero
        entries = [s["cross_model"]["correlations"]["basic_WC"][m] for m in a10.CROSS_MODEL["answer_measures"]]
        rhos = [e for e in entries if not missing(e.get("rho"))]
        out += [rf"\newcommand{{\AtenCrossModels}}{{{word(max(e['n'] for e in entries))}}}",
                rf"\newcommand{{\AtenCrossRho}}{{{f2(min(e['rho'] for e in rhos))} to {f2(max(e['rho'] for e in rhos))}}}"
                if rhos else r"\newcommand{\AtenCrossRho}{--}",
                rf"\newcommand{{\AtenCrossZero}}{{{of(sum(e['ci'][0] <= 0 <= e['ci'][1] for e in rhos), len(rhos))}}}"
                if rhos else r"\newcommand{\AtenCrossZero}{--}"]
        # (2026-12-25, after A10.3's summary) the two measures the text names: the Stage 2 residual pattern score, the
        # paper's natural-item diagnostic, and own-face accuracy
        wc = s["cross_model"]["correlations"]["basic_WC"]
        for name, measure in (("Pattern", "crop_residual_pattern_score"), ("Accuracy", "accuracy_real")):
            rho = wc[measure].get("rho")
            out.append(rf"\newcommand{{\AtenCross{name}}}{{{'--' if missing(rho) else f2(rho)}}}")
            # (2026-12-25, final review) their bootstrap intervals beside them in the text
            ci_ = wc[measure].get("ci")
            out.append(rf"\newcommand{{\AtenCross{name}CI}}{{{'--' if ci_ is None or missing(rho) else f2(ci_[0]) + ' to ' + f2(ci_[1])}}}")
        # (2026-12-25, ICML review, IMPROVEMENT_PROMPT WP7 item 1) every measure, so that the text reports all of them
        # and not accuracy alone: error consistency, divergence, the face-swap delta and the two item-level correlations
        for name, measure in (("ErrorConsistency", "error_consistency"), ("Divergence", "mean_js_divergence_bits"),
                              ("Delta", "delta_real_minus_mismatch"), ("ItemRho", "rho_ptarget_human"),
                              ("ItemR", "r_p_acted_label")):
            rho = wc[measure].get("rho")
            out.append(rf"\newcommand{{\AtenCross{name}}}{{{'--' if missing(rho) else f2(rho)}}}")
            # (2026-12-26, panel re-review item 20) every correlation the text reports with its interval
            ci_ = wc[measure].get("ci")
            out.append(rf"\newcommand{{\AtenCross{name}CI}}{{{'--' if ci_ is None or missing(rho) else f2(ci_[0]) + ' to ' + f2(ci_[1])}}}")
    return out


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
    head += macros(s)
    return "\n".join(head) + "\n\\newcommand{\\AtenAppendix}{%\n" + appendix(s) + "}\n"


def main() -> None:
    s = load()
    OUT.write_text(render(s), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), "with", ", ".join(s) if s else "no A10 summary")


if __name__ == "__main__":
    main()
