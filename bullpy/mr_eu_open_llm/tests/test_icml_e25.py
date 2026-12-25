"""Exploratory E25 (DECISIONS row 130): the manifest, the twelve-family statistic and the readings, on
synthetic inputs and on the pinned manifest. No render and no cell is needed."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import icml_e25_analyse as A  # noqa: E402
import icml_e25_photoreal as e25  # noqa: E402

MANIFEST_SHA256 = "0f4a26b6b6e47ae16576080ad607aa0aa6d30c6895fdc0ae1e0e2d3deec0ab20"


def test_manifest_is_pinned_and_made_by_the_code():
    assert e25.sha256(e25.MANIFEST) == MANIFEST_SHA256
    if not e25.A4_MANIFEST.exists():
        pytest.skip("A4's manifest is not on this machine")
    import pandas as pd

    rows = e25.manifest_rows(pd.read_csv(e25.A4_MANIFEST).to_dict("records"))
    on_disk = pd.read_csv(e25.MANIFEST, keep_default_na=False, dtype=str).to_dict("records")
    assert on_disk == pd.DataFrame(rows).astype(str).to_dict("records")


def test_manifest_sets_and_twelve_families():
    rows = e25.read_manifest()
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    assert len(sets["main"]) == 11625 and len(sets["prototype"]) == 48 and len(sets["neutral"]) == 8
    assert len(sets["ladder"]) == 12 * 3 * 8 and len(sets["replicate"]) == 200
    for r in rows:
        fam = json.loads(r["families"])
        assert set(fam) <= set(e25.MF_FAMILIES)
        vector = json.loads(r["mf_vector"])
        assert len(vector) == 12
        assert vector == [round(5.0 * fam.get(f, 0.0), 4) for f in e25.MF_FAMILIES]
    # WC datasets on White photographs, EA on East Asian ones, gender kept
    for r in sets["main"]:
        assert r["photo"].startswith("EA_") == r["dataset"].endswith("_EA")


def test_family_amplitudes_take_the_larger_side_and_drop_unmovable_families():
    fam = e25.family_amplitudes({"AU12L": 0.4, "AU12R": 0.8, "AU10L": 1.0, "AU27": 0.6, "AU26": 0.2})
    assert fam == {"AU12": 0.8, "AU10": 1.0, "AU27": 0.6, "AU26": 0.2}
    assert e25.kept(fam) == {"AU12": 0.8, "AU26": 0.2}
    design = json.loads(e25.design_json(e25.kept(fam)))
    assert design == {"AU12L": 0.8, "AU12R": 0.8, "AU26": 0.2}


def test_stim_ids_are_stable_and_replicates_differ():
    a = e25.stim_id("W_F1", {"AU12": 0.8})
    assert a == e25.stim_id("W_F1", {"AU12": 0.8, "AU10": 1.0})  # a dropped family does not change the render
    assert a != e25.stim_id("W_F1", {"AU12": 0.8}, replicate=1)
    assert e25.render_seed(a) == e25.render_seed(a)


def test_planned_cells_cover_tasks_once():
    rows = [{"stim_id": "s1", "set": "main", "dataset": "basic_WC"},
            {"stim_id": "s1", "set": "main", "dataset": "conversational_WC"},
            {"stim_id": "p1", "set": "prototype", "dataset": ""},
            {"stim_id": "l1", "set": "ladder", "dataset": ""}]
    cells = list(e25.planned_cells(rows, 0, 1))
    keys = [e25.cell_key(c) for c in cells]
    assert len(keys) == len(set(keys))
    by = {}
    for c in cells:
        by.setdefault((c["stim_id"], c["task"]), set()).add(c["rotation"])
    assert by[("s1", "basic")] == set(range(6)) and by[("s1", "conversational")] == set(range(4))
    assert ("p1", "conversational") not in by and by[("l1", "conversational")] == set(range(4))
    # shards partition the cells
    parts = [e25.cell_key(c) for k in range(3) for c in e25.planned_cells(rows, k, 3)]
    assert sorted(parts) == sorted(keys)


def test_grouped_draw_keeps_a_render_with_all_its_rows():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = A.grouped_draw(groups, rng)
        drawn = groups[idx]
        for g in set(drawn):
            assert list(drawn).count(g) % list(groups).count(g) == 0
    a, b = A.grouped_split(groups, rng)
    assert set(groups[a]).isdisjoint(set(groups[b])) and len(a) + len(b) == len(groups)


def test_row_shares_sum_to_the_residual_cosine():
    an, _ = A.frozen()
    rng = np.random.default_rng(1)
    M, H = rng.normal(size=(7, 12)), rng.normal(size=(7, 12))
    labels = ("anger", "disgust", "fear", "happy", "sadness", "surprise", "other")
    out = A.row_shares(M, H, labels, an)
    assert out["total"] == pytest.approx(A.residual12(M, H, an), abs=1e-12)
    assert sum(out["rows"].values()) == pytest.approx(out["total"], abs=1e-12)
    assert out["hard_contribution"] == pytest.approx(sum(out["rows"][e] for e in ("anger", "disgust", "fear")))
    assert sum(out["families"].values()) == pytest.approx(out["total"], abs=1e-12)
    assert set(A.UPPER12) | set(A.LOWER12) == set(e25.MF_FAMILIES) and not set(A.UPPER12) & set(A.LOWER12)
    assert out["upper_contribution"] == pytest.approx(sum(out["families"][f] for f in A.UPPER12))


def test_restrict_picks_the_twelve_families_in_order():
    an, _ = A.frozen()
    tau = np.arange(7 * 25, dtype=float).reshape(7, 25)
    sub = A.restrict(tau, an)
    assert sub.shape == (7, 12)
    assert [list(an.FAMILIES)[j] for j in A.family_index(an)] == list(e25.MF_FAMILIES)


def test_outcome_rule():
    assert A.outcome(0.4, (0.1, 0.6), 0.01, 0.8, True, True) == "Aligned"
    assert A.outcome(0.4, (0.1, 0.6), 0.2, 0.8, True, True) == "Inconclusive"   # cue-shuffle P fails
    assert A.outcome(0.05, (-0.1, 0.2), 0.5, 0.81, True, True) == "Not aligned"  # 0.2 / 0.9 < 0.30
    assert A.outcome(0.05, (-0.1, 0.28), 0.5, 0.64, True, True) == "Inconclusive"  # 0.28 / 0.8 > 0.30
    assert A.outcome(0.4, (0.1, 0.6), 0.01, 0.8, False, True) == "Inconclusive"  # V4 fails
    assert A.outcome(0.4, (0.1, 0.6), 0.01, 0.8, True, False) == "undefined"


def test_estimate12_recovers_a_planted_human_like_model():
    an, d = A.frozen()
    import human_au_effects as hae

    rng = np.random.default_rng(2)
    n = 900
    cols = list(hae.AU_COLS)
    X = np.zeros((n, len(cols)))
    for f in e25.MF_FAMILIES:
        on = rng.random(n) < 0.25
        amp = rng.choice([0.33, 0.67, 1.0], n)
        for j, c in enumerate(cols):
            if c[:4] == f:
                X[:, j] = on * amp
    gender = rng.choice([-0.5, 0.5], n)
    W = rng.normal(scale=2.0, size=(len(cols), 7))
    logits = X @ W + rng.normal(scale=0.3, size=(n, 7))
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    human = A.restrict(an.fit_tau(P, X, gender, 1.0), an)
    groups = np.array([f"g{i // 2}" for i in range(n)])
    labels = list(d.HUMAN_LABELS["basic"])
    out = A.estimate12(P, X, gender, groups, 1.0, human, labels, an, rng, draws=50, shuffles=199, splits=4)
    assert out["residual_cea"] == pytest.approx(1.0, abs=1e-9)
    assert out["outcome"] == "Aligned"
    shuffled = rng.permutation(n)
    flat = A.estimate12(P[shuffled], X, gender, groups, 1.0, human, labels, an, rng, draws=50, shuffles=199, splits=4)
    assert flat["residual_cea"] < 0.5


def test_detector_summary_counts_rising_families(tmp_path):
    rows = e25.read_manifest()
    table = {}
    outputs = [f"lf_AU{f[2:]}" for f in e25.MF_FAMILIES]
    for r in rows:
        if r["set"] == "neutral":
            table[r["stim_id"]] = {c: 0.0 for c in outputs}
        elif r["set"] == "ladder":
            values = {c: 0.0 for c in outputs}
            if r["ladder_family"] != "AU20":  # AU20 never moves the detector
                values[f"lf_AU{r['ladder_family'][2:]}"] = float(r["ladder_amplitude"])
            table[r["stim_id"]] = values
    path = tmp_path / "det.csv"
    with path.open("w", newline="") as sink:
        w = csv.writer(sink)
        w.writerow(["stim_id", "face_found", *outputs])
        for sid, v in table.items():
            w.writerow([sid, 1, *[v[c] for c in outputs]])
    out = A.detector_summary(path, rows)
    assert out["n_confirmed"] == 11 and "AU20" not in out["families_confirmed"]
    assert out["own_change_at_1"]["AU12"] == pytest.approx(1.0)
    assert out["mean_off_target_change_at_1"]["AU12"] == pytest.approx(0.0)


def test_readings():
    photo = {"m": {ds: {"defined": True, "residual_cea": 0.5, "outcome": "Aligned",
                        "rows": {"hard_share": 0.3 if ds == "basic_WC" else 0.1}} for ds in A.DATASETS}}
    avatar = {"m": {ds: {"defined": True, "residual_cea": 0.3} for ds in A.DATASETS}}
    r2 = A.carrier_reading(photo, avatar)
    assert r2["median_shift"] == pytest.approx(0.2) and r2["reading"] == "alignment was limited by the avatars"
    avatar_flat = {"m": {ds: {"defined": True, "residual_cea": 0.48} for ds in A.DATASETS}}
    assert A.carrier_reading(photo, avatar_flat)["reading"] == "the carrier changes little"
    assert A.hard_rows_reading(photo)["aligned_reaching"] == ["m:basic_WC"]
    per = {"m": {"emotions_read": 2, "per_emotion": {e: {"identities_correct": 5 if e == "fear" else 0}
                                                      for e in ("anger", "disgust", "fear", "happy", "sadness", "surprise")}}}
    r1 = A.reading_readability(per, {"x": {"emotions_read": 3}})
    assert r1["reading"] == "the photographs are readable where the avatars were not" and r1["hard_emotions_read"]["m"] == ["fear"]


def test_classifier_responses_sum_classes_into_options(tmp_path):
    from scripts import a10_design as a10

    classes = a10.CLASSIFIER["classes"]
    probs = [0.0] * len(classes)
    probs[classes.index("Neutral")] = 0.25
    probs[classes.index("Contempt")] = 0.25
    probs[classes.index("Fear")] = 0.5
    path = tmp_path / "cls.jsonl"
    path.write_text(json.dumps({"stim_id": "a", "face_found": True, "probabilities": probs}) + "\n"
                    + json.dumps({"stim_id": "b", "face_found": False}) + "\n")
    out = A.classifier_responses(path)
    assert set(out) == {"a"}
    assert out["a"][-1] == pytest.approx(0.5) and out["a"][2] == pytest.approx(0.5)  # abstain last, fear third


# ---- row 130 additions (j) and (p): manifest B and avatar-12 ----------------------------------------

MANIFEST_B_SHA256 = "8606a2b353b7fb0c0f2d1a4354265ef669993a6db60f27953a3cee4e434a18de"
MANIFEST_AVATAR_SHA256 = "2e20530f2bb8c2292c8c0b10557ffedc06a912988aa31157dc2dd0c78a083948"


def test_manifest_b_and_avatar_are_pinned_and_made_by_the_code():
    import pandas as pd

    assert e25.sha256(e25.MANIFEST_B) == MANIFEST_B_SHA256
    assert e25.sha256(e25.MANIFEST_AVATAR) == MANIFEST_AVATAR_SHA256
    main = e25.read_manifest()
    for path, rows in ((e25.MANIFEST_B, e25.manifest_b_rows(main)), (e25.MANIFEST_AVATAR, e25.manifest_avatar_rows(main))):
        on_disk = pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records")
        assert on_disk == pd.DataFrame(rows).astype(str).to_dict("records")


def test_manifest_b_sets():
    b = e25.read_manifest(e25.MANIFEST_B)
    main_rows = e25.read_manifest()
    main = {r["stim_id"] for r in main_rows}
    source_of = {r["a4_stim_id"]: r for r in main_rows if r["set"] == "main"}
    by = {}
    for r in b:
        by.setdefault(r["set"], []).append(r)
    assert {k: len(v) for k, v in by.items()} == {"v3": 200, "seed": 400, "seed_none": 56, "neutral_extra": 8,
                                                  "prototype_extra": 48}
    for r in by["v3"]:  # the other photograph of the same gender, same configuration
        source = source_of[r["a4_stim_id"]]
        assert r["photo"] == e25.OTHER_PHOTO[source["photo"]] and r["gender"] == source["gender"]
        assert r["families"] == source["families"] and r["families"] != "{}"
    assert {r["replicate"] for r in by["seed"]} == {21, 22}
    assert {r["photo"] for r in by["prototype_extra"]} == set(e25.LONDON_EXTRA)
    assert len({r["stim_id"] for r in b}) == len(b)
    assert not {r["stim_id"] for r in b if r["set"] != "v3"} & main  # only V3 can coincide with a main render


def test_avatar_manifest_keeps_a4_ids_and_twelve_families():
    import a4_stimuli
    from scripts import a10_design

    rows = e25.read_manifest(e25.MANIFEST_AVATAR)
    for r in rows:
        config = json.loads(r["au_json"])
        assert r["stim_id"] == a4_stimuli.stim_id(r["identity"], int(r["seed"]), config)
        assert {c[:4] for c in config} <= set(e25.MF_FAMILIES)
    proto = [r for r in rows if r["set"] in ("prototype_avatar", "neutral_avatar")]
    assert len(proto) == 56
    # the four prototypes MagicFace can render whole are A10.6's own renders (same ids)
    a10_ids = set()
    au_cols = __import__("human_au_effects").AU_COLS
    for row in a10_design.prototype_rows(au_cols, a4_stimuli.stim_id):
        a10_ids.add(row["stim_id"])
    shared = {r["stim_id"] for r in proto if r["prototype"] not in ("anger", "disgust")}
    assert shared <= a10_ids and len(shared) == 40


def test_arm_cells():
    main, b, av = e25.read_manifest(), e25.read_manifest(e25.MANIFEST_B), e25.read_manifest(e25.MANIFEST_AVATAR)
    cells_b = [c for s in range(3) for c in e25.planned_cells_b(main, b, s, 3)]
    keys = [(c["stim_id"], c["task"], c["rotation"], c["wording"]) for c in cells_b]
    none_ids = {r["stim_id"] for r in b if r["set"] == "seed_none"}
    assert {c["stim_id"] for c in cells_b if c["task"] == "conversational"} == none_ids
    assert len(keys) == len(set(keys))
    worded = {c["stim_id"] for c in cells_b if c["wording"] == "W1"}
    assert len(worded) == 112  # 8 + 8 photographs, six prototypes and a neutral face each
    assert not {c["stim_id"] for c in cells_b if c["wording"] == "frozen"} & {r["stim_id"] for r in main}
    cells_a = [c for s in range(4) for c in e25.planned_cells_avatar(av, s, 4)]
    assert len({c["stim_id"] for c in cells_a}) == len({r["stim_id"] for r in av})
    assert len(cells_a) == 6 * len({r["stim_id"] for r in av})
    assert sum(1 for s in range(3) for _ in e25.planned_cells(main, s, 3)) == 34304  # the photo arm is unchanged


# ---- row 130 additions (h) to (q): the analysis -----------------------------------------------------------


def planted(seed: int = 3, n: int = 600):
    import human_au_effects as hae

    rng = np.random.default_rng(seed)
    cols = list(hae.AU_COLS)
    X = np.zeros((n, len(cols)))
    for f in e25.MF_FAMILIES:
        on = rng.random(n) < 0.25
        amp = rng.choice([0.33, 0.67, 1.0], n)
        for j, c in enumerate(cols):
            if c[:4] == f:
                X[:, j] = on * amp
    gender = rng.choice([-0.5, 0.5], n)
    W = rng.normal(scale=2.0, size=(len(cols), 7))
    logits = X @ W + rng.normal(scale=0.3, size=(n, 7))
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return P, X, gender, np.array([f"g{i // 2}" for i in range(n)])


def test_estimate_multi_matches_estimate12_on_one_target():
    an, d = A.frozen()
    P, X, gender, groups = planted()
    human = A.restrict(an.fit_tau(P, X, gender, 1.0), an) + 0.01 * np.random.default_rng(9).normal(size=(7, 12))
    labels = list(d.HUMAN_LABELS["basic"])
    one = A.estimate12(P, X, gender, groups, 1.0, human, labels, an, np.random.default_rng(5), draws=30, shuffles=99, splits=3)
    entry, _ = A.estimate_multi(P, X, gender, groups, 1.0, {"locked": human}, labels, an,
                                np.random.default_rng(5), draws=30, shuffles=99, splits=3)
    t = entry["targets"]["locked"]
    for key in ("residual_cea", "ci", "p_cue", "null_q95"):
        assert t[key] == pytest.approx(one[key])
    assert t["outcome"] == one["outcome"] and entry["r_s"] == pytest.approx(one["r_s"])
    # a target scaled by a constant has the same cosine, draw by draw
    entry, boots = A.estimate_multi(P, X, gender, groups, 1.0, {"locked": human, "matched": 2 * human}, labels, an,
                                    np.random.default_rng(5), draws=30, shuffles=99, splits=3)
    t = entry["targets"]["locked"]
    assert entry["targets"]["matched"]["residual_cea"] == pytest.approx(t["residual_cea"])
    assert np.allclose(boots["locked"], boots["matched"])
    assert len(boots["locked"]) == 30 and "non_lateral8" in t


def test_subject_fits_reproduce_human_au_effects_and_matched_equals_own_on_own_design():
    import pandas as pd

    import human_au_effects as hae

    rng = np.random.default_rng(4)
    rows = []
    for sub in ("01", "02"):
        for _ in range(120):
            x = (rng.random(len(hae.AU_COLS)) < 0.15) * rng.choice([0.33, 0.67, 1.0], len(hae.AU_COLS))
            rows.append({"sub": sub, "face_gender": rng.choice(["M", "F"]), "emotion": rng.choice(["anger", "happy", "other"]),
                         **dict(zip(hae.AU_COLS, x))})
    frame = pd.DataFrame(rows)
    labels = ["anger", "happy", "other"]
    subs, fitted, own = A.subject_fits(frame, labels, "emotion", 1.0)
    _s, _b, dos, _n = hae.fit_subject_effects(frame, labels, "emotion", 1.0)
    assert np.allclose(own, dos)
    d0 = frame[frame["sub"] == "01"]
    again = A.matched_effects(fitted[:1], d0[hae.AU_COLS].to_numpy(float), (d0["face_gender"].to_numpy() == "M") - 0.5)
    assert np.allclose(again[0], own[0])


def entry_for(value: float, r_s: float, boots: np.ndarray):
    return ({"defined": True, "r_s": r_s, "targets": {"locked": {"residual_cea": value}}}, {"locked": np.asarray(boots, float)})


def test_carrier_comparison_raw_and_corrected():
    first = {"m1": {"basic_WC": entry_for(0.6, 0.81, [0.6, 0.5, 0.7])}, "m2": {"basic_WC": entry_for(0.4, 0.64, [0.4, 0.3, 0.5])}}
    second = {"m1": {"basic_WC": entry_for(0.4, 0.36, [0.4, 0.4, 0.4])}, "m2": {"basic_WC": entry_for(0.35, -0.1, [0.3, 0.3, 0.3])}}
    out = A.carrier_comparison(first, second, "locked", ("basic_WC",))
    assert out["raw"]["n_pairs"] == 2 and out["raw"]["median_shift"] == pytest.approx(np.median([0.2, 0.05]))
    assert out["reliability_corrected"]["n_pairs"] == 1  # m2's second carrier has r_s <= 0
    assert out["reliability_corrected"]["median_shift"] == pytest.approx(0.6 / 0.9 - 0.4 / 0.6)
    assert out["reading"] == "alignment was limited by the avatars"  # median 0.125 >= 0.10
    assert len(out["raw"]["ci"]) == 2


def test_neutral_relative_reads_rises_from_neutral():
    from scripts import a10_design as a10
    from scripts import a4_design as d

    options = list(d.OPTIONS["basic"])
    rows, P = [], {}
    base = np.array([0.05, 0.05, 0.05, 0.40, 0.05, 0.05, 0.35])  # a face that looks happy at rest
    for i in range(8):
        rows.append({"stim_id": f"n{i}", "set": "neutral", "identity": f"id{i}"})
        P[f"n{i}"] = base
        for label in sorted(a10.PROTOTYPES["aus"]):
            target = a10.PROTOTYPES["label_of"][label]
            p = base.copy()
            p[options.index(target)] += 0.10  # each prototype raises its own label a little, never to the top
            rows.append({"stim_id": f"{label}{i}", "set": "prototype", "identity": f"id{i}", "prototype": label, "target": target})
            P[f"{label}{i}"] = p / p.sum()
    out = A.neutral_relative(P, rows, "identity")
    assert out["emotions_read"] == 6 and out["accuracy"] == 1.0
    assert out["hit_minus_false_alarm"]["anger"]["neutral_relative"] == pytest.approx(1.0)
    assert out["hit_minus_false_alarm"]["anger"]["top_option"] == pytest.approx(0.0)  # Happy stays on top everywhere


def test_transfer_matrix_recovers_planted_leakage():
    rng = np.random.default_rng(1)
    T_true = np.eye(12)
    T_true[0, 3] = 0.5  # instructed AU05 also raises the AU01 score
    rows, scores = [], {}
    for k in range(400):
        fam = {f: float(rng.choice([0, 0.5, 1.0])) for f in e25.MF_FAMILIES}
        fam = {f: v for f, v in fam.items() if v > 0}
        a = np.array([fam.get(f, 0.0) for f in e25.MF_FAMILIES])
        sid = f"s{k}"
        rows.append({"stim_id": sid, "set": "main", "families": json.dumps(fam)})
        scores[sid] = 0.1 + 0.3 * (T_true @ a) + rng.normal(scale=0.01, size=12)
    out = A.transfer_matrix(scores, rows)
    T = np.array(out["T"])
    assert np.allclose(np.diag(T), 1.0)
    assert T[0, 3] == pytest.approx(0.5, abs=0.03)
    assert 0 < out["off_diagonal_share"] < 0.1


def test_recovery_weights():
    an, _d = A.frozen()
    rng = np.random.default_rng(0)
    W = np.zeros((7, 33))
    import human_au_effects as hae

    for j, c in enumerate(hae.AU_COLS):
        if c[:4] in e25.MF_FAMILIES:
            W[:, j] = rng.normal(size=7)
    assert A.recovery_weights("human_like", W, rng, an) is W
    assert not A.recovery_weights("prior_only", W, rng, an).any()
    shuffled = A.recovery_weights("different_cues", W, rng, an)
    assert shuffled[:, [j for j, c in enumerate(hae.AU_COLS) if c[:4] not in e25.MF_FAMILIES]].sum() == 0
    half = A.recovery_weights("half_shared", W, rng, an)

    def fam_sum(M, f):
        return M[:, [j for j, c in enumerate(hae.AU_COLS) if c[:4] == f]].sum(axis=1)

    same = sum(np.allclose(fam_sum(half, f), fam_sum(W, f)) for f in e25.MF_FAMILIES)
    assert same >= 6


def test_seed_share():
    responses = {"a0": np.array([0.5, 0.5]), "a1": np.array([0.5, 0.5]), "b0": np.array([0.1, 0.9]), "b1": np.array([0.1, 0.9])}
    assert A.seed_share(responses, [["a0", "a1"], ["b0", "b1"]])["share"] == pytest.approx(0.0)
    responses["b1"] = np.array([0.9, 0.1])
    assert A.seed_share(responses, [["a0", "a1"], ["b0", "b1"]])["share"] > 0.5


def test_cells_files_are_matched_exactly(tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    cells.mkdir()
    for name in ("cells_gemma4_0.jsonl", "cells_gemma4_e2b_0.jsonl", "cells_gemma4_31b_1.jsonl", "cells_gemma4_b_0.jsonl"):
        (cells / name).write_text(json.dumps({"status": "ok", "model": "gemma4", "stim_id": "x", "task": "basic",
                                              "rotation": 0, "readout": "mcq"}) + "\n")
    monkeypatch.setattr(e25, "OUT_DIR", tmp_path)
    rows, paths = A.e25_cells("gemma4")
    assert [p.name for p in paths] == ["cells_gemma4_0.jsonl"] and rows is None


def test_reading_5_for_the_larger_models_on_avatar12():
    """Addition (r): the larger models' avatar-12 values against the eight A10 models' best."""
    def e(v, o):
        return {"targets": {"locked": {"residual_cea": v, "outcome": o}}}

    avatar12 = {m: {"basic_WC": e(0.2, "Inconclusive"), "basic_EA": e(0.25, "Inconclusive")} for m in A.A10_MODELS}
    avatar12["gemma4_31b"] = {"basic_WC": e(0.45, "Aligned"), "basic_EA": e(0.1, "Not aligned")}
    photo = {"gemma4_31b": {"basic_WC": e(0.5, "Aligned")}}
    r = A.reading_5(photo, avatar12, "locked")
    wc, ea = r["gemma4_31b:basic_WC"], r["gemma4_31b:basic_EA"]
    assert abs(wc["minus_best_of_eight"] - 0.25) < 1e-12 and wc["photo"] == 0.5
    assert wc["statement"].startswith("a model that reads the avatars aligns")
    assert ea["statement"] == "reading the avatars did not bring alignment" and ea["photo"] is None
    assert not any(k.startswith("qwen3vl_32b") for k in r)       # no cells, no entry
