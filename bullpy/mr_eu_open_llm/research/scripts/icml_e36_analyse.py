#!/usr/bin/env python
"""Exploratory E36's analysis for the ICML 2027 version (DECISIONS 2026-12-26, written from 02:30 UTC; decisions table
row 140). Committed before any E36 cell is pulled; it implements only the four readings fixed there.

The tied copies were trained only where AU06 and AU12 are both present or both absent, so their labels do not say which
action carries Happy. Reading 1 measures which one each copy uses on E26's held-out avatar configurations, where the
two come apart; Reading 2 asks whether the seed or the base model decides; Reading 3 asks whether each similarity
metric, on each stimulus set, attributes each tied copy to the rule copy whose cue it actually uses; Reading 4 compares
the tied copies with people and with the copy trained on people's answers.

    python research/scripts/icml_e36_analyse.py ideal      # the ideal-observer baseline (no cells needed)
    python research/scripts/icml_e36_analyse.py            # on the Mac, once the E36, E35 and E26 to E28 cells are pulled
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-26 (written from 02:30 UTC), exploratory E36 (decisions table row 140)"
SUMMARY = ROOT / "research/reproduction/icml_e36_tied.json"
IDEAL_SUMMARY = ROOT / "research/reproduction/icml_e36_ideal_observer.json"
CUE_SEED = 20261236          # Reading 1's draws (and Reading 2's and Reading 4's cue differences, the same draws)
METRIC_SEED = 20261237       # Reading 3's draws; Reading 4's item draws continue the same generator
IDEAL_SEED = 3610            # the ideal observer's label draws (E34 used 3401 to 3409)
DO_SEED = 20261239           # addition (b)'s draws
SPLIT_CUE_SEED = 20261248    # addition (c): Reading 1 on B1 (DECISIONS 2026-12-26, written from 05:20 UTC; row 148)
SPLIT_METRIC_SEED = 20261249  # addition (c): Reading 3's randomised arm on B2
DRAWS = 2000
CUE_MARGIN = 0.10            # Reading 1
SEED_GAP = 0.20              # Reading 2
AGREEMENT_MARGIN = 0.05      # E30's margins
SIMILARITY_MARGIN = 0.10
GROUPS = ("neither", "au12_only", "au06_only")
LEAD_RULE = {"AU12-led": "smile12", "AU06-led": "smile6"}
REFERENCE_COPIES = ("human", "seed2", "smile12", "smile6")
ITEM_METRICS = ("agreement", "error_consistency")
NATURAL_METRICS = ("agreement", "error_consistency", "natural_slope_correlation")
RENDER_METRICS = ("direct_raw", "direct_residual", "happy_row")


# --------------------------------------------------------------------------
# Reading 1 and 2: cue use (pure functions)
# --------------------------------------------------------------------------


def group_of(au_json: str) -> Optional[str]:
    """Neither action, AU12 without AU06, AU06 without AU12; None when both are present (not used)."""
    import icml_e28_cooccur as e28

    a6, a12 = e28.present(au_json, "AU06"), e28.present(au_json, "AU12")
    if a6 and a12:
        return None
    return "au12_only" if a12 else ("au06_only" if a6 else "neither")


def group_indices(groups: Sequence[Optional[str]]) -> Dict[str, np.ndarray]:
    g = np.array([x if x is not None else "" for x in groups])
    return {k: np.flatnonzero(g == k) for k in GROUPS}


def cue_draws(index: Mapping[str, np.ndarray], rng: np.random.Generator, draws: int = DRAWS) -> Dict[str, np.ndarray]:
    """Row indices of each draw, resampling configurations within each group (draws by group size)."""
    return {k: index[k][rng.integers(0, len(index[k]), size=(draws, len(index[k])))] for k in GROUPS}


def cue_effects(happy: np.ndarray, index: Mapping[str, np.ndarray]) -> Tuple[float, float]:
    base = float(np.mean(happy[index["neither"]]))
    return float(np.mean(happy[index["au12_only"]])) - base, float(np.mean(happy[index["au06_only"]])) - base


def cue_effect_draws(happy: np.ndarray, draws: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    base = happy[draws["neither"]].mean(axis=1)
    return happy[draws["au12_only"]].mean(axis=1) - base, happy[draws["au06_only"]].mean(axis=1) - base


def interval(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan"), float("nan")]


def excludes_zero(ci: Sequence[float]) -> bool:
    return bool(ci[0] > 0 or ci[1] < 0)


def classify(e12: float, e12_ci: Sequence[float], e6: float, e6_ci: Sequence[float], diff: float,
             diff_ci: Sequence[float]) -> str:
    """Reading 1's classes."""
    if diff > CUE_MARGIN and excludes_zero(diff_ci):
        return "AU12-led"
    if diff < -CUE_MARGIN and excludes_zero(diff_ci):
        return "AU06-led"
    if e12 > CUE_MARGIN and e12_ci[0] > 0 and e6 > CUE_MARGIN and e6_ci[0] > 0:
        return "both"
    return "neither"


def cue_use(happy: np.ndarray, index: Mapping[str, np.ndarray], draws: Mapping[str, np.ndarray]) -> Tuple[Dict[str, Any], np.ndarray]:
    """Reading 1's entry for one copy (or people), and its cue differences over the draws (kept for Readings 2, 4)."""
    e12, e6 = cue_effects(happy, index)
    d12, d6 = cue_effect_draws(happy, draws)
    diff_draws = d12 - d6
    e12_ci, e6_ci, diff_ci = interval(d12), interval(d6), interval(diff_draws)
    entry = {"mean_happy": {k: float(np.mean(happy[index[k]])) for k in GROUPS},
             "e12": e12, "e12_ci": e12_ci, "e6": e6, "e6_ci": e6_ci,
             "difference": e12 - e6, "difference_ci": diff_ci,
             "class": classify(e12, e12_ci, e6, e6_ci, e12 - e6, diff_ci)}
    return entry, diff_draws


def reading_2(entries: Mapping[str, Mapping[str, Mapping[str, Any]]], diff_draws: Mapping[str, Mapping[str, np.ndarray]],
              tied: Sequence[str]) -> Dict[str, Any]:
    """Whether the seed or the base model decides (descriptive), from the tied copies' Reading 1 entries."""
    out: Dict[str, Any] = {"by_base": {}}
    shared: Dict[str, Optional[str]] = {}
    seed_decides = False
    for base, block in entries.items():
        copies = [c for c in tied if c in block]
        pairs = []
        for i, a in enumerate(copies):
            for b in copies[i + 1:]:
                ca, cb = block[a]["class"], block[b]["class"]
                gap = block[a]["difference"] - block[b]["difference"]
                gap_ci = interval(diff_draws[base][a] - diff_draws[base][b])
                opposite = {ca, cb} == {"AU12-led", "AU06-led"}
                apart = abs(gap) > SEED_GAP and excludes_zero(gap_ci)
                pairs.append({"copies": [a, b], "classes": [ca, cb], "difference_gap": gap, "gap_ci": gap_ci,
                              "opposite_leads": opposite, "gap_beyond_0.20": apart})
                seed_decides = seed_decides or opposite or apart
        classes = {block[c]["class"] for c in copies}
        complete = len(copies) == len(tied)
        shared[base] = classes.pop() if complete and len(classes) == 1 else None
        out["by_base"][base] = {"copies": copies, "pairs": pairs, "shared_class": shared[base], "complete": complete}
    bases = list(entries)
    base_decides = (len(bases) == 2 and all(shared[b] is not None for b in bases) and shared[bases[0]] != shared[bases[1]])
    out["seed_decides"] = bool(seed_decides)
    out["base_decides"] = bool(base_decides)
    out["text"] = ("the seed decides" if seed_decides and not base_decides else
                   "the base model decides" if base_decides and not seed_decides else
                   "both the seed and the base model matter" if seed_decides and base_decides else
                   "neither is shown")
    return out


# --------------------------------------------------------------------------
# Reading 3 and 4: attribution and comparison with people (pure functions)
# --------------------------------------------------------------------------


def margin_of(metric: str) -> float:
    return AGREEMENT_MARGIN if metric == "agreement" else SIMILARITY_MARGIN


def attribute(delta: float, ci: Sequence[float], margin: float) -> str:
    if np.isfinite(delta) and delta > margin and ci[0] > 0:
        return "smile12"
    if np.isfinite(delta) and delta < -margin and ci[1] < 0:
        return "smile6"
    return "undecided"


def scored(cls: str, attribution: str) -> Optional[str]:
    """Correct if the attribution names the rule whose cue led in Reading 1; None for a copy classed both or neither."""
    if cls not in LEAD_RULE:
        return None
    if attribution == "undecided":
        return "undecided"
    return "correct" if attribution == LEAD_RULE[cls] else "wrong"


def item_similarities(truth: np.ndarray, natural: Optional[Tuple[np.ndarray, np.ndarray]] = None
                      ) -> Dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], float]]:
    """E30's item metrics, on rows i."""
    import icml_e30_metric_table as e30

    sims: Dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = {
        "agreement": lambda A, B, i: e30.agreement(A[i], B[i]),
        "error_consistency": lambda A, B, i: e30.error_consistency(A[i], B[i], truth[i])}
    if natural is not None:
        category, aus = natural
        sims["natural_slope_correlation"] = lambda A, B, i: e30.pearson(
            e30.natural_slopes(A[i], category[i], aus[i]), e30.natural_slopes(B[i], category[i], aus[i]))
    return sims


def delta_entry(point: float, diffs: np.ndarray, metric: str, cls: str) -> Dict[str, Any]:
    ci = interval(diffs)
    margin = margin_of(metric)
    att = attribute(point, ci, margin)
    return {"delta": float(point), "ci": ci, "margin": margin, "attribution": att, "scored": scored(cls, att)}


def item_deltas(have: Mapping[str, np.ndarray], truth: np.ndarray, tied: Sequence[str], classes: Mapping[str, str],
                rng: np.random.Generator, natural: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
    """Reading 3 on one item set: sim(T, smile12) - sim(T, smile6), draws over items."""
    sims = item_similarities(truth, natural)
    n = len(truth)
    draws = rng.integers(0, n, size=(DRAWS, n))
    everything = np.arange(n)
    out: Dict[str, Any] = {"n_items": int(n)}
    if "smile12" not in have or "smile6" not in have:
        return out
    for t in tied:
        if t not in have:
            continue
        block = {}
        for k, f in sims.items():
            point = f(have[t], have["smile12"], everything) - f(have[t], have["smile6"], everything)
            diffs = np.array([f(have[t], have["smile12"], i) - f(have[t], have["smile6"], i) for i in draws])
            block[k] = delta_entry(point, diffs, k, classes.get(t, "missing"))
        out[t] = block
    return out


def split_half(dataset: str, cfg: str) -> str:
    """Addition (c): a fixed hash half of half B's configurations."""
    import icml_e26_finetune as e26

    return "B1" if int(e26.hash_key("e36-split", dataset, cfg), 16) % 2 == 0 else "B2"


def rescore(block: Mapping[str, Any], classes: Mapping[str, str]) -> Dict[str, Any]:
    """An item arm's deltas, scored against other classes (addition (c))."""
    out: Dict[str, Any] = {}
    for t, entries in block.items():
        if not isinstance(entries, dict):
            out[t] = entries
            continue
        out[t] = {k: {**e, "scored": scored(classes.get(t, "missing"), e["attribution"])} for k, e in entries.items()}
    return out


def item_people(have: Mapping[str, np.ndarray], truth: np.ndarray, tied: Sequence[str], rng: np.random.Generator,
                natural: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
    """Reading 4 on one item set: sim(seed2, human) - sim(T, human); T passes as the human copy unless E30's rule tells
    the two apart."""
    import icml_e30_metric_table as e30

    sims = {k: f for k, f in item_similarities(truth, natural).items() if k in ITEM_METRICS}
    n = len(truth)
    draws = rng.integers(0, n, size=(DRAWS, n))
    everything = np.arange(n)
    out: Dict[str, Any] = {}
    if "human" not in have or "seed2" not in have:
        return out
    ref = {k: f(have["seed2"], have["human"], everything) for k, f in sims.items()}
    out["reference_seed2_vs_human"] = ref
    for t in tied:
        if t not in have:
            continue
        block = {}
        for k, f in sims.items():
            value = f(have[t], have["human"], everything)
            diffs = np.array([f(have["seed2"], have["human"], i) - f(have[t], have["human"], i) for i in draws])
            ci = interval(diffs)
            apart = e30.tells_apart_similarity(ref[k] - value, ci, margin_of(k))
            block[k] = {"value": float(value), "reference_minus_copy": float(ref[k] - value), "ci": ci,
                        "told_apart_from_human_copy": apart, "passes_as_human_copy": not apart}
        out[t] = block
    return out


def render_similarity(kind: str, ta: np.ndarray, tb: np.ndarray, an) -> float:
    """E30's direct raw and residual effect cosines, and the Happy-row cosine (E28's `statistic`) between two copies."""
    import icml_e25_analyse as A
    import icml_e28_cooccur as e28

    if kind == "direct_raw":
        return float(an.cosine(ta, tb))
    if kind == "direct_residual":
        return A.residual12(ta, tb, an)
    if kind == "happy_row":
        return e28.statistic("happy_row", ta, tb, an)
    raise ValueError(kind)


def render_deltas(design: Mapping[str, Tuple[np.ndarray, ...]], lam: float, tied: Sequence[str],
                  classes: Mapping[str, str], an, rng: np.random.Generator) -> Dict[str, Any]:
    """Reading 3 on one dataset's half-B avatar renders: each copy's effect matrix once per draw, shared across
    metrics and tied copies."""
    import icml_e25_analyse as A

    if "smile12" not in design or "smile6" not in design:
        return {}
    models = ["smile12", "smile6"] + [t for t in tied if t in design]
    _P, X, gender, groups = design["smile12"]
    draws = [np.arange(len(X))] + [A.grouped_draw(groups, rng) for _ in range(DRAWS)]
    taus = {m: [A.restrict(an.fit_tau(design[m][0][i], X[i], gender[i], lam), an) for i in draws] for m in models}
    out: Dict[str, Any] = {"n_renders": int(len(X))}
    for t in tied:
        if t not in design:
            continue
        block = {}
        for k in RENDER_METRICS:
            values = np.array([render_similarity(k, taus[t][j], taus["smile12"][j], an) -
                               render_similarity(k, taus[t][j], taus["smile6"][j], an) for j in range(len(draws))])
            block[k] = delta_entry(float(values[0]), values[1:], k, classes.get(t, "missing"))
        out[t] = block
    return out


def counts(reading3: Mapping[str, Mapping[str, Any]], tied_by_base: Mapping[str, Sequence[str]]) -> Dict[str, Dict[str, int]]:
    """Correct, wrong, undecided and not scored, for each metric and set, over the tied copies of both bases."""
    out: Dict[str, Dict[str, int]] = {}
    for base, sets in reading3.items():
        for set_name, block in sets.items():
            for t in tied_by_base[base]:
                for metric, e in (block.get(t) or {}).items():
                    c = out.setdefault(f"{set_name}:{metric}", {"correct": 0, "wrong": 0, "undecided": 0, "not_scored": 0})
                    c[e["scored"] if e["scored"] is not None else "not_scored"] += 1
    return out


# --------------------------------------------------------------------------
# Loading (through E26 to E28, E35 and E36's own functions)
# --------------------------------------------------------------------------


def avatar_rows() -> List[Dict[str, Any]]:
    import icml_e26_finetune as e26

    return [r for r in e26.read_csv(e26.EVAL_MANIFEST) if r["carrier"] == "avatar"]


def people_happy(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """The target half of observers (E26's S2): the share of their answers that are Happy, per configuration."""
    import human_au_effects as hae
    import icml_e26_finetune as e26

    frames, _ = hae.load_zip(e26.SNOEK_ZIP)
    share: Dict[Tuple[str, str], float] = {}
    for ds in e26.DATASETS:
        frame, label_col = frames[ds]
        s2 = frame[[e26.observer_half(ds, s) == "S2" for s in frame["sub"]]]
        for cfg, g in s2.groupby("cfg"):
            share[(ds, cfg)] = float(np.mean(g[label_col].to_numpy() == "happy"))
    return np.array([share[(r["dataset"], r["cfg"])] for r in rows])


@contextlib.contextmanager
def references(base: str) -> Iterator[None]:
    """The rule copies and the human pair on a base: E26 to E28's folders on Qwen3-VL-4B, E35's on Gemma 4 E2B. E35
    scores its four copies' prototypes into its E28 folder (its `prototypes` step runs E28's), so on Gemma 4 E2B
    E27's prototype path is pointed there too."""
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_e35_second_base as e35

    if base == "qwen3vl_4b":
        yield
        return
    with e35.pointed():
        saved = e27.proto_path
        e27.proto_path = e28.proto_path
        try:
            yield
        finally:
            e27.proto_path = saved


def proto_file(model: str) -> Path:
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28

    return e28.proto_path(model) if model in e28.CONDITIONS else e27.proto_path(model)


def avatar_prototypes(model: str, rows_proto: Sequence[Mapping[str, Any]], an) -> Optional[Dict[str, np.ndarray]]:
    """Each avatar prototype and neutral render's mean answer over the rotations, if every planned avatar cell is
    there (photograph cells in the same file are ignored: E36 scores avatar prototypes only)."""
    import icml_e27_shortcut as e27

    path = proto_file(model)
    if not path.exists():
        return None
    got: Dict[tuple, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("condition") != model:
                raise SystemExit(f"{path}: a cell names another model")
            if r.get("carrier") == "avatar" and r.get("status") == "ok":
                got.setdefault(e27.proto_key(r), r)
    planned = {e27.proto_key(c) for c in e27.planned_proto(rows_proto, ("avatar",))}
    if set(got) != planned:
        return None
    return an.stimulus_responses(list(got.values()), "basic")


def load_model(model: str, rows_eval, rows_proto, rows_nat, an) -> Dict[str, Any]:
    """Inside the right context: held-out avatar answers, avatar prototype answers, natural-crop answers."""
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28

    out: Dict[str, Any] = {}
    cells = e28.held_out(model, "avatar", rows_eval)
    if cells is not None:
        out["avatar"] = e26.responses(cells, an)
    proto = avatar_prototypes(model, rows_proto, an)
    if proto is not None:
        out["prototypes"] = proto
    planned = {e25.cell_key(c) for c in e28.planned_natural(rows_nat)}
    nat = e28.read_complete([e28.natural_path(model)], planned, e25.cell_key, model)
    if nat is not None:
        out["natural"] = e28.answers_of(nat, an)
    return out


def load_base(base: str, rows_eval, rows_proto, rows_nat, an) -> Dict[str, Dict[str, Any]]:
    import icml_e36_tied as e36

    got: Dict[str, Dict[str, Any]] = {}
    with references(base):
        for m in REFERENCE_COPIES:
            got[m] = load_model(m, rows_eval, rows_proto, rows_nat, an)
    with e36.pointed(base):
        for m in e36.COPIES[base]:
            got[m] = load_model(m, rows_eval, rows_proto, rows_nat, an)
    return got


# --------------------------------------------------------------------------
# The ideal-observer baseline (no cells needed)
# --------------------------------------------------------------------------


def ideal_fit() -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """E34's learner, penalty and features, trained on the tied labels (deterministic: fixed label seed)."""
    import icml_e26_finetune as e26
    import icml_e34_ideal_observers as e34
    import icml_e36_tied as e36
    from scripts import a4_design as d

    labels = list(d.HUMAN_LABELS["basic"])
    cols = e34.au_columns()
    train = {r["stim_id"]: r for r in e26.read_csv(e26.TRAIN_MANIFEST)}
    ex = e36.examples("tied1")                       # the three tied copies share their labels
    y = e34.draw_labels([c for _sid, c in ex], np.random.default_rng(IDEAL_SEED))
    X1 = np.vstack([e34.features(json.loads(train[s]["au_json"]), e34.centred_gender(train[s]["gender"]), cols) for s, _ in ex])
    fit = e34.fit_softmax(np.repeat(X1, e34.LABELS_PER_CONFIG, axis=0), y, len(labels), np.r_[np.ones(2 * len(cols)), 0.0])
    return fit["W"], cols, {"n_training_configurations": len(ex), "converged": fit["converged"]}


def ideal_answers(W: np.ndarray, cols: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    import icml_e34_ideal_observers as e34

    return e34.predict(W, np.vstack([e34.features(json.loads(r["au_json"]), e34.centred_gender(r["gender"]), cols)
                                     for r in rows]))


# --------------------------------------------------------------------------
# Additions (DECISIONS 2026-12-26, 03:55 UTC, before any E36 cell existed): two descriptive measures
# --------------------------------------------------------------------------


def do_contrasts(design: Mapping[str, Tuple[np.ndarray, ...]], lam: float, an, rng: np.random.Generator) -> Dict[str, Any]:
    """Addition (b): CEA's own effect of AU12 minus that of AU06 on Happy (G-computation with both sides set, E28's
    `effect_on_happy`), for every model in one dataset's design, on shared grouped draws over renders."""
    import icml_e25_analyse as A
    import icml_e25_photoreal as e25
    from scripts import a4_design as d

    if not design:
        return {}
    happy = list(d.HUMAN_LABELS["basic"]).index("happy")
    c12, c6 = e25.MF_FAMILIES.index("AU12"), e25.MF_FAMILIES.index("AU06")
    first = next(iter(design.values()))
    _P, X, gender, groups = first
    draws = [np.arange(len(X))] + [A.grouped_draw(groups, rng) for _ in range(DRAWS)]
    out: Dict[str, Any] = {}
    for m, (P, _X, _g, _ids) in design.items():
        taus = [A.restrict(an.fit_tau(P[i], X[i], gender[i], lam), an) for i in draws]
        v = np.array([t[happy, c12] - t[happy, c6] for t in taus])
        out[m] = {"au12": float(taus[0][happy, c12]), "au06": float(taus[0][happy, c6]), "contrast": float(v[0]),
                  "ci": interval(v[1:])}
    return out


def people_do_contrast(observers: np.ndarray, rng: np.random.Generator) -> Dict[str, Any]:
    """Addition (b) for people: the target half's mean matrix (E26's S2), with draws over observers."""
    import icml_e25_photoreal as e25
    from scripts import a4_design as d

    happy = list(d.HUMAN_LABELS["basic"]).index("happy")
    c12, c6 = e25.MF_FAMILIES.index("AU12"), e25.MF_FAMILIES.index("AU06")
    per = observers[:, happy, c12] - observers[:, happy, c6]
    draws = rng.integers(0, len(per), size=(DRAWS, len(per)))
    return {"au12": float(observers[:, happy, c12].mean()), "au06": float(observers[:, happy, c6].mean()),
            "contrast": float(per.mean()), "ci": interval(per[draws].mean(axis=1)), "n_observers": int(len(per))}


def ideal_observer(output: Path = IDEAL_SUMMARY) -> Dict[str, Any]:
    """Reading 1's no-prior baseline: the ideal observer on the held-out avatar configurations, and addition (b)."""
    import icml_e25_analyse as A
    import icml_e26_finetune as e26
    import icml_e34_ideal_observers as e34
    import icml_exploratory as ie
    from scripts import a4_design as d

    an, _d = A.frozen()
    store = A.human_store()
    labels = list(d.HUMAN_LABELS["basic"])
    happy = labels.index("happy")
    W, cols, info = ideal_fit()
    rows = avatar_rows()
    P = ideal_answers(W, cols, rows)
    index = group_indices([group_of(r["au_json"]) for r in rows])
    draws = cue_draws(index, np.random.default_rng(CUE_SEED))
    entry, _ = cue_use(P[:, happy], index, draws)
    weights = {c: [float(W[1 + j, happy]), float(W[1 + len(cols) + j, happy])]
               for j, c in enumerate(cols) if c[:4] in ("AU06", "AU12")}
    both = {**e34.PROBES["AU06"], **e34.PROBES["AU12"]}
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    resp = {r["stim_id"]: p for r, p in zip(rows, P)}
    s2 = e26.s2_target(an, store)
    do_rng = np.random.default_rng(DO_SEED)
    do: Dict[str, Any] = {}
    for ds in e26.DATASETS:
        design = {"ideal_observer": e26.design_for(rows_eval, "avatar", ds, resp, an)}
        do[ds] = {**do_contrasts(design, an.human_matrix(store, ds)[1], an, do_rng),
                  "people": people_do_contrast(s2[ds]["observers"], do_rng)}
    bilateral = {k: float(np.mean([sum(1 for c in json.loads(rows[i]["au_json"]) if c[:4] == f) >= 2 for i in index[k]]))
                 for k, f in (("au12_only", "AU12"), ("au06_only", "AU06"))}
    summary = {"what": "E36 Reading 1's no-prior baseline: an ideal observer trained on the tied labels",
               "exploratory": True, "defined_in": DECISION, "learner": "E34's (multinomial logistic, L2 on the AU columns)",
               "penalty": e34.PENALTY, "labels_per_configuration": e34.LABELS_PER_CONFIG, "label_seed": IDEAL_SEED, **info,
               "happy_probability": {**{k: round(v, 6) for k, v in e34.probes(W, cols, labels).items()},
                                     "AU06_and_AU12": round(float(e34.predict(W, e34.features(both, 0.0, cols)[None, :])[0, happy]), 6)},
               "happy_weights_amplitude_presence": weights, "groups": {k: int(len(v)) for k, v in index.items()},
               "share_bilateral": bilateral, "cue_draws_seed": CUE_SEED, "do_draws_seed": DO_SEED, "draws": DRAWS,
               "reading_1": entry, "addition_b_do_contrast": do,
               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
               "e34_script_sha256": ie.sha256(Path(e34.__file__))}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------


def run(output: Path = SUMMARY) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_e26_finetune as e26
    import icml_e27_shortcut as e27
    import icml_e28_cooccur as e28
    import icml_e30_metric_table as e30
    import icml_e36_tied as e36
    import icml_exploratory as ie
    from scripts import a4_design as d

    an, _d = A.frozen()
    store = A.human_store()
    labels = list(d.HUMAN_LABELS["basic"])
    happy = labels.index("happy")
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    rows_proto = e26.read_csv(e27.PROTO_MANIFEST)
    rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
    rows = avatar_rows()
    index = group_indices([group_of(r["au_json"]) for r in rows])
    draws = cue_draws(index, np.random.default_rng(CUE_SEED))
    rng = np.random.default_rng(METRIC_SEED)
    summary: Dict[str, Any] = {"what": "E36: which cue tied copies use, what decides it, and whether the metrics can tell",
                               "exploratory": True, "defined_in": DECISION, "draws": DRAWS,
                               "seeds": {"cue_draws": CUE_SEED, "metric_draws": METRIC_SEED},
                               "margins": {"cue_class": CUE_MARGIN, "seed_gap": SEED_GAP, "agreement": AGREEMENT_MARGIN,
                                           "similarity": SIMILARITY_MARGIN},
                               "groups": {k: int(len(v)) for k, v in index.items()},
                               "script": ie.rel(Path(__file__)), "script_sha256": ie.sha256(Path(__file__)),
                               "e30_script_sha256": ie.sha256(Path(e30.__file__)),
                               "e36_script_sha256": ie.sha256(Path(e36.__file__)), "missing": []}
    data = {base: load_base(base, rows_eval, rows_proto, rows_nat, an) for base in e36.BASES}
    for base, models in data.items():
        for m, got in models.items():
            for kind in ("avatar", "prototypes", "natural"):
                if kind not in got:
                    summary["missing"].append(f"{base}/{m}/{kind}")
    # Reading 1
    ids = [r["stim_id"] for r in rows]
    entries: Dict[str, Dict[str, Any]] = {}
    diff_draws: Dict[str, Dict[str, np.ndarray]] = {}
    for base, models in data.items():
        for m, got in models.items():
            if "avatar" in got:
                h = np.array([got["avatar"][s][happy] for s in ids])
                entries.setdefault(base, {})[m], diff_draws.setdefault(base, {})[m] = cue_use(h, index, draws)
    people, people_draws = cue_use(people_happy(rows), index, draws)
    W, cols, _info = ideal_fit()
    ideal, ideal_draws = cue_use(ideal_answers(W, cols, rows)[:, happy], index, draws)
    summary["reading_1"] = {"copies": entries, "people": people, "ideal_observer": ideal}
    # addition (a): each copy's cue difference minus the ideal observer's, on the same draws
    summary["addition_a_minus_ideal_observer"] = {
        base: {m: {"value": e["difference"] - ideal["difference"], "ci": interval(diff_draws[base][m] - ideal_draws)}
               for m, e in block.items()} for base, block in entries.items()}
    # Reading 2
    tied_entries = {b: {t: e for t, e in entries.get(b, {}).items() if t in e36.TIED} for b in e36.BASES}
    summary["reading_2"] = reading_2(tied_entries, diff_draws, e36.TIED)
    classes = {b: {t: e["class"] for t, e in entries.get(b, {}).items()} for b in e36.BASES}
    # Reading 3 (and the item part of Reading 4, on the same item sets)
    reading3: Dict[str, Any] = {}
    reading4: Dict[str, Any] = {}
    for base, models in data.items():
        r3: Dict[str, Any] = {}
        r4: Dict[str, Any] = {}
        protos = [r for r in rows_proto if r["carrier"] == "avatar" and r["prototype"]]
        pid = [r["stim_id"] for r in protos]
        ptruth = np.array([labels.index(r["prototype"]) for r in protos])
        have = {m: np.vstack([g["prototypes"][s] for s in pid]) for m, g in models.items() if "prototypes" in g}
        r3["prototypes"] = item_deltas(have, ptruth, e36.TIED, classes[base], rng)
        r4["prototypes"] = item_people(have, ptruth, e36.TIED, rng)
        nat = {m: g["natural"] for m, g in models.items() if "natural" in g}
        if nat:
            emo = [r for r in rows_nat if r["basic_label"] and all(r["trial_id"] in a for a in nat.values())]
            nid = [r["trial_id"] for r in emo]
            ntruth = np.array([labels.index(r["basic_label"]) for r in emo])
            category = np.array([r["basic_label"] for r in emo])
            aus = np.array([[int(r[a]) for a in e30.NATURAL_AUS] for r in emo])
            have = {m: np.vstack([a[s] for s in nid]) for m, a in nat.items()}
            r3["natural"] = item_deltas(have, ntruth, e36.TIED, classes[base], rng, natural=(category, aus))
            r3["natural"]["n_crops_dropped"] = sum(1 for r in rows_nat if r["basic_label"]) - len(emo)
            r4["natural"] = item_people(have, ntruth, e36.TIED, rng, natural=(category, aus))
        for ds in e26.DATASETS:
            design = {m: e26.design_for(rows_eval, "avatar", ds, g["avatar"], an) for m, g in models.items()
                      if "avatar" in g and m in ("smile12", "smile6", *e36.TIED)}
            lam = an.human_matrix(store, ds)[1]
            r3[f"avatar:{ds}"] = render_deltas(design, lam, e36.TIED, classes[base], an, rng)
        # Reading 4: each tied copy's cue difference against people's
        r4["cue_difference_minus_people"] = {
            t: {"value": entries[base][t]["difference"] - people["difference"],
                "ci": interval(diff_draws[base][t] - people_draws)}
            for t in e36.TIED if t in entries.get(base, {})}
        reading3[base], reading4[base] = r3, r4
    summary["reading_3"] = {"by_base": reading3, "counts": counts(reading3, {b: e36.TIED for b in e36.BASES})}
    summary["reading_4"] = reading4
    # addition (b): CEA's AU12-minus-AU06 effect on Happy, every model on each base, people, and the ideal observer
    s2 = e26.s2_target(an, store)
    do_rng = np.random.default_rng(DO_SEED)
    ideal_resp = dict(zip(ids, ideal_answers(W, cols, rows)))
    add_b: Dict[str, Any] = {}
    for ds in e26.DATASETS:
        lam = an.human_matrix(store, ds)[1]
        block: Dict[str, Any] = {"ideal_observer": do_contrasts({"ideal_observer": e26.design_for(rows_eval, "avatar", ds, ideal_resp, an)},
                                                                lam, an, do_rng)["ideal_observer"],
                                 "people": people_do_contrast(s2[ds]["observers"], do_rng)}
        for base, models in data.items():
            design = {m: e26.design_for(rows_eval, "avatar", ds, g["avatar"], an) for m, g in models.items() if "avatar" in g}
            block[base] = do_contrasts(design, lam, an, do_rng)
        add_b[ds] = block
    summary["addition_b_do_contrast"] = add_b
    # addition (c): Reading 1 on B1, Reading 3's randomised arm on B2 (own generators, after everything registered)
    split = [split_half(r["dataset"], r["cfg"]) for r in rows]
    index_c = group_indices([group_of(r["au_json"]) if s == "B1" else None for r, s in zip(rows, split)])
    draws_c = cue_draws(index_c, np.random.default_rng(SPLIT_CUE_SEED))
    entries_c: Dict[str, Dict[str, Any]] = {}
    for base, models in data.items():
        for m, got in models.items():
            if "avatar" in got:
                h = np.array([got["avatar"][s][happy] for s in ids])
                entries_c.setdefault(base, {})[m] = cue_use(h, index_c, draws_c)[0]
    classes_c = {b: {t: e["class"] for t, e in entries_c.get(b, {}).items()} for b in e36.BASES}
    b2 = {(r["dataset"], r["cfg"]) for r, s in zip(rows, split) if s == "B2"}
    rows_eval_b2 = [r for r in rows_eval if r["carrier"] != "avatar" or (r["dataset"], r["cfg"]) in b2]
    rng_c = np.random.default_rng(SPLIT_METRIC_SEED)
    r3c: Dict[str, Any] = {}
    for base, models in data.items():
        r3: Dict[str, Any] = {k: rescore(v, classes_c[base]) for k, v in reading3[base].items()
                              if k in ("prototypes", "natural")}
        for ds in e26.DATASETS:
            design = {m: e26.design_for(rows_eval_b2, "avatar", ds, g["avatar"], an) for m, g in models.items()
                      if "avatar" in g and m in ("smile12", "smile6", *e36.TIED)}
            lam = an.human_matrix(store, ds)[1]
            r3[f"avatar_b2:{ds}"] = render_deltas(design, lam, e36.TIED, classes_c[base], an, rng_c)
        r3c[base] = r3
    summary["addition_c_disjoint_halves"] = {
        "defined_in": "DECISIONS 2026-12-26 (written from 05:20 UTC), E36 addition (c) (decisions table row 148)",
        "seeds": {"cue_draws": SPLIT_CUE_SEED, "metric_draws": SPLIT_METRIC_SEED},
        "configurations": {"B1": int(sum(s == "B1" for s in split)), "B2": int(sum(s == "B2" for s in split))},
        "groups_b1": {k: int(len(v)) for k, v in index_c.items()},
        "reading_1_b1": entries_c, "reading_3": r3c, "counts": counts(r3c, {b: e36.TIED for b in e36.BASES})}
    output.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(output, ie.sha256(output))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["ideal"]:
        ideal_observer()
    elif not argv:
        run()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
