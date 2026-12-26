import numpy as np

import icml_e30_people_natural as pn

LABELS = ["anger", "disgust", "fear", "happy", "sadness", "surprise", "other"]


def _norm(target_eu, p_target, options):
    dist = {o: 0.0 for o in options}
    dist[target_eu] = p_target
    rest = [o for o in options if o != target_eu]
    for o in rest:
        dist[o] = (1 - p_target) / len(rest)
    return {"human_response_distribution": dist, "human_options": options, "p_target": p_target}


def test_crop_table_maps_labels_and_absent_options():
    opts = ["Happy", "Sad", "Bored", "Kind", "Proud", "None of the above"]
    norms = [_norm("Happy", 0.8, opts), _norm("Sad", 0.6, opts)]
    P = np.zeros((2, 7))
    P[0, LABELS.index("happy")] = 1      # right, an option
    P[1, LABELS.index("anger")] = 1      # wrong, not an option
    tb = pn.crop_table(P, LABELS, ["happy", "sadness"], norms)
    assert np.allclose(tb["agree"], [0.8, 0.0])
    assert np.allclose(tb["answer_not_an_option"], [0, 1])
    assert np.allclose(tb["oc"], [0.8, 0.4])


def test_pair_block_tells_apart_a_copy_that_errs_where_people_do_not():
    rng = np.random.default_rng(0)
    n = 80
    opts = ["Happy", "Sad", "Afraid", "Angry", "Surprised", "None of the above"]
    truth = ["happy" if i % 2 else "sadness" for i in range(n)]
    norms = [_norm("Happy" if t == "happy" else "Sad", 0.9, opts) for t in truth]

    def copy(p_right):
        P = np.zeros((n, 7))
        for i, t in enumerate(truth):
            j = LABELS.index(t) if rng.random() < p_right else LABELS.index("fear")
            P[i, j] = 1
        return P
    tables = {m: pn.crop_table(copy(p), LABELS, truth, norms)
              for m, p in (("good", 0.95), ("bad", 0.4), ("r1", 0.95), ("r2", 0.95))}
    out = pn.pair_block(tables, "good", "bad", "r1", "r2", rng.integers(0, n, size=(500, n)))
    assert out["answer_agreement"]["told_apart"]
    assert out["observed_consistency"]["told_apart"]
