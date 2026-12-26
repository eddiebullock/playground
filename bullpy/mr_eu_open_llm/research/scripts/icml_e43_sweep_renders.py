#!/usr/bin/env python
"""Exploratory E43 for the ICML 2027 version (DECISIONS 2026-12-26, written from 05:57 UTC, before any cell of the
AU12 or AU6 copies existed; decisions table row 152): the dissociation sweep in distribution, on the copies' held-out
avatar renders.

Items: half B's basic-emotion avatar configurations, tied (AU06 and AU12 both present or both absent, E36's coding)
or dissociating (exactly one present). Metric: answer agreement with the held-out (S2) observers, each configuration's
value being the copy's probability of the responses S2 observers gave it. The AU12 copy minus the AU6 copy, against
the two copies trained on people's answers (seed2 and human, E30's reference for this pair): a subset tells the pair
apart when the pair's mean difference exceeds the reference pair's absolute mean difference by E30's agreement margin
(0.05) with a 95% bootstrap interval (configurations resampled) above zero.

Readings: (1) every tied configuration plus k dissociating ones, 200 subsets per k; (2) the count from a 20% pilot of
configurations against the crossing of the same sweep on the other 80% (100 splits); (3) rule transfer: each copy's
mean probability of Happy on the AU12-only, AU6-only and AU17 natural crops.

Predictions: (a) with k = 0 the share is below 0.5; (b) the crossing on the held-out part is at most twice the pilot
k* in at least 80% of splits.

    python research/scripts/icml_e43_sweep_renders.py --copies ideal     # E34's ideal observers: the prediction
    python research/scripts/icml_e43_sweep_renders.py --copies qwen      # E28's and E26's VLM copies
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
DECISION = "DECISIONS 2026-12-26 (written from 05:57 UTC), exploratory E43 (decisions table row 152)"
OUT = {"ideal": ROOT / "research/reproduction/icml_e43_sweep_renders_ideal.json",
       "qwen": ROOT / "research/reproduction/icml_e43_sweep_renders.json",
       "gemma": ROOT / "research/reproduction/icml_e43_sweep_renders_gemma.json"}
PAIR = ("smile12", "smile6")
REFERENCE = ("seed2", "human")
TRANSFER_COPIES = ("smile12", "smile6", "shortcut", "human")
MARGIN = 0.05                     # E30's agreement margin
KS = (0, 10, 20, 40, 80, 160, 320, None)     # None: every dissociating configuration
SUBSETS = 200
DRAWS = 500
SPLITS = 100
SPLIT_SUBSETS = 50
SPLIT_DRAWS = 200
PILOT = 0.2
SEED = 20261254
SPLIT_SEED = 20261255
DATASETS = ("basic_WC", "basic_EA")


def source(copies: str):
    if copies == "ideal":
        import icml_e34_ideal_observers as e34
        return e34.pointed_at_ideal_observers()
    if copies == "gemma":
        import icml_e35_second_base as e35
        return e35.pointed()
    if copies == "qwen":
        return contextlib.nullcontext()
    raise SystemExit(f"no copies {copies!r}")


# --------------------------------------------------------------------------
# The rule and the count (pure)
# --------------------------------------------------------------------------


def excess(d_pair: np.ndarray, d_ref: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted means over configurations: pair difference minus |reference difference|; w: (draws, items)."""
    total = w.sum(axis=-1)
    return (w @ d_pair) / total - np.abs((w @ d_ref) / total)


def tells_apart(d_pair: np.ndarray, d_ref: np.ndarray, rng: np.random.Generator, draws: int) -> bool:
    n = len(d_pair)
    point = float(excess(d_pair, d_ref, np.ones((1, n)))[0])
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(float)
    lo = float(np.percentile(excess(d_pair, d_ref, w), 2.5))
    return bool(point >= MARGIN and lo > 0)


def sweep(d_pair: np.ndarray, d_ref: np.ndarray, tied: np.ndarray, dis: np.ndarray, rng: np.random.Generator,
          subsets: int, draws: int, ks: Sequence[Optional[int]] = KS) -> Dict[str, float]:
    """Share of subsets (every tied item plus k dissociating ones) in which the pair is told apart, per k."""
    out: Dict[str, float] = {}
    for k in ks:
        kk = len(dis) if k is None else k
        if kk > len(dis):
            continue
        n_sub = 1 if kk in (0, len(dis)) else subsets
        hits = 0
        for _ in range(n_sub):
            pick = dis[rng.choice(len(dis), size=kk, replace=False)] if 0 < kk < len(dis) else dis[:kk]
            idx = np.concatenate([tied, pick])
            hits += tells_apart(d_pair[idx], d_ref[idx], rng, draws)
        out["all" if k is None else str(kk)] = hits / n_sub
    return out


def crossing(shares: Mapping[str, float], n_dis: int) -> Optional[int]:
    for key, s in shares.items():
        if s >= 0.5:
            return n_dis if key == "all" else int(key)
    return None


def pilot_k_star(d_pair: np.ndarray, d_ref: np.ndarray, tied: np.ndarray, dis: np.ndarray, n_tied_target: int) -> Optional[float]:
    """k* by the paper's count, with the margin raised by the pilot's absolute reference difference."""
    m = MARGIN + abs(float(d_ref[np.concatenate([tied, dis])].mean()))
    d_co, d_dis = float(d_pair[tied].mean()), float(d_pair[dis].mean())
    if d_co >= m:
        return 0.0
    if d_dis <= m:
        return None
    return float(n_tied_target * (m - d_co) / (d_dis - m))


def heldout(d_pair: np.ndarray, d_ref: np.ndarray, tied: np.ndarray, dis: np.ndarray, rng: np.random.Generator) -> Dict[str, Any]:
    rows = []
    for _ in range(SPLITS):
        t, d = rng.permutation(tied), rng.permutation(dis)
        pt, pd = max(1, int(round(PILOT * len(t)))), max(1, int(round(PILOT * len(d))))
        t_ho, d_ho = t[pt:], d[pd:]
        ks = pilot_k_star(d_pair, d_ref, t[:pt], d[:pd], len(t_ho))
        grid = sorted({0, 5, 10, 20, 40, 80, 160, 320, len(d_ho)} & set(range(len(d_ho) + 1)))
        shares = sweep(d_pair, d_ref, t_ho, d_ho, rng, SPLIT_SUBSETS, SPLIT_DRAWS, ks=[g for g in grid if g < len(d_ho)] + [None])
        cross = crossing(shares, len(d_ho))
        ok = (cross is not None and ks is not None and cross <= 2 * ks) or (cross is None and ks is None)
        rows.append({"pilot_k_star": ks, "held_out_crossing": cross, "within_twice": bool(ok)})
    return {"splits": SPLITS, "share_within_twice": float(np.mean([r["within_twice"] for r in rows])),
            "pilot_k_star_median": float(np.median([r["pilot_k_star"] for r in rows if r["pilot_k_star"] is not None]))
            if any(r["pilot_k_star"] is not None for r in rows) else None,
            "crossings": [r["held_out_crossing"] for r in rows]}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def s2_shares(ds: str) -> Dict[str, np.ndarray]:
    """Each configuration's S2 response shares over the basic labels."""
    import human_au_effects as hae
    import icml_e26_finetune as e26
    from scripts import a4_design as d

    labels = list(d.HUMAN_LABELS["basic"])
    frames, _ = hae.load_zip(e26.SNOEK_ZIP)
    frame, label_col = frames[ds]
    s2 = frame[[e26.observer_half(ds, s) == "S2" for s in frame["sub"]]]
    out = {}
    for cfg, g in s2.groupby("cfg"):
        counts = g[label_col].value_counts().to_dict()
        v = np.array([counts.get(lab, 0) for lab in labels], float)
        if v.sum() > 0:
            out[cfg] = v / v.sum()
    return out


def inputs(copies: str) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28
    import icml_e36_tied as e36

    an, _d = A.frozen()
    rows_eval = e26.read_csv(e26.EVAL_MANIFEST)
    need = list(PAIR) + list(REFERENCE)
    resp: Dict[str, Dict[str, np.ndarray]] = {}
    with source(copies):
        for m in need:
            cells = e28.held_out(m, "avatar", rows_eval)
            if cells is None:
                raise SystemExit(f"held-out avatar cells of {m} are missing for --copies {copies}")
            resp[m] = e26.responses(cells, an)
    per_ds: Dict[str, Any] = {}
    for ds in DATASETS:
        shares = s2_shares(ds)
        rows = [r for r in rows_eval if r["carrier"] == "avatar" and r["dataset"] == ds and r["cfg"] in shares
                and all(r["stim_id"] in resp[m] for m in need)]
        agree = {m: np.array([float(resp[m][r["stim_id"]] @ shares[r["cfg"]]) for r in rows]) for m in need}
        tied = np.array([e36.is_tied(r) for r in rows])
        per_ds[ds] = {"agree": agree, "tied": tied, "n": len(rows),
                      "au12_only": np.array([e28.present(r["au_json"], "AU12") and not e28.present(r["au_json"], "AU06") for r in rows])}
    return per_ds


def transfer(copies: str) -> Dict[str, Any]:
    import icml_e25_analyse as A
    import icml_e25_photoreal as e25
    import icml_e26_finetune as e26
    import icml_e28_cooccur as e28
    from scripts import a4_design as d

    an, _d = A.frozen()
    happy = list(d.HUMAN_LABELS["basic"]).index("happy")
    out: Dict[str, Any] = {}
    with source(copies):
        rows_nat = e26.read_csv(e28.NATURAL_MANIFEST)
        planned = {e25.cell_key(c) for c in e28.planned_natural(rows_nat)}
        emo = [r for r in rows_nat if r["basic_label"]]
        groups = {"au12_only": [r for r in emo if r["au12"] == "1" and r["au06"] == "0"],
                  "au06_only": [r for r in emo if r["au06"] == "1" and r["au12"] == "0"],
                  "au17": [r for r in emo if r["au17"] == "1"],
                  "happy_both": [r for r in emo if r["au06"] == "1" and r["au12"] == "1"]}
        for m in TRANSFER_COPIES:
            cells = e28.read_complete([e28.natural_path(m)], planned, e25.cell_key, m)
            if cells is None:
                out[m] = None
                continue
            ans = e28.answers_of(cells, an)
            out[m] = {g: {"n": sum(r["trial_id"] in ans for r in rs),
                          "mean_p_happy": float(np.mean([ans[r["trial_id"]][happy] for r in rs if r["trial_id"] in ans]))
                          if any(r["trial_id"] in ans for r in rs) else None}
                      for g, rs in groups.items()}
    return out


def run(copies: str) -> Dict[str, Any]:
    import icml_exploratory as ie

    data = inputs(copies)
    rng = np.random.default_rng(SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    out: Dict[str, Any] = {"what": "E43: the dissociation sweep on held-out avatar configurations", "exploratory": True,
                           "defined_in": DECISION, "copies": copies, "script": ie.rel(Path(__file__)),
                           "script_sha256": ie.sha256(Path(__file__)), "pair": list(PAIR), "reference": list(REFERENCE),
                           "margin": MARGIN, "subsets": SUBSETS, "draws": DRAWS, "splits": SPLITS,
                           "seeds": {"sweep": SEED, "splits": SPLIT_SEED}, "datasets": {}}
    for ds, x in data.items():
        a = x["agree"]
        d_pair = a[PAIR[0]] - a[PAIR[1]]
        d_ref = a[REFERENCE[0]] - a[REFERENCE[1]]
        tied, dis = np.flatnonzero(x["tied"]), np.flatnonzero(~x["tied"])
        shares = sweep(d_pair, d_ref, tied, dis, rng, SUBSETS, DRAWS)
        out["datasets"][ds] = {
            "n_configurations": x["n"], "n_tied": int(len(tied)), "n_dissociating": int(len(dis)),
            "mean_difference": {"tied": float(d_pair[tied].mean()), "dissociating": float(d_pair[dis].mean()),
                                "reference_all": float(d_ref.mean())},
            "reading_1_share_by_k": shares, "reading_1_crossing": crossing(shares, len(dis)),
            "full_set_k_star": pilot_k_star(d_pair, d_ref, tied, dis, len(tied)),
            "reading_2_pilot": heldout(d_pair, d_ref, tied, dis, split_rng)}
    out["reading_3_transfer"] = transfer(copies)
    out["prediction_held"] = {
        "a_share_below_half_at_k0": {ds: v["reading_1_share_by_k"].get("0", 1.0) < 0.5 for ds, v in out["datasets"].items()},
        "b_crossing_within_twice_pilot_in_80pct": {ds: v["reading_2_pilot"]["share_within_twice"] >= 0.8
                                                   for ds, v in out["datasets"].items()}}
    OUT[copies].write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(OUT[copies], ie.sha256(OUT[copies]))
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--copies", choices=sorted(OUT), required=True)
    args = p.parse_args(argv)
    run(args.copies)


if __name__ == "__main__":
    main()
