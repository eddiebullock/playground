import numpy as np

import icml_e44_people_ceiling as pc


def _data(rng, n_obs, shared):
    """Observers who err on the same images (shared=True) or independently."""
    cats = ["a", "b", "c", "d"]
    keys = [f"k{i}" for i in range(200)]
    truth = {k: cats[i % 4] for i, k in enumerate(keys)}
    hard = {k: rng.random() < 0.2 for k in keys}
    answers = {}
    for o in range(n_obs):
        a = {}
        for k in keys:
            wrong = hard[k] if shared else rng.random() < 0.2
            a[k] = cats[(cats.index(truth[k]) + 1) % 4] if wrong else truth[k]
        answers[f"s{o}"] = a
    return answers, truth, keys


def test_identical_errors_give_ceiling_of_one():
    rng = np.random.default_rng(0)
    answers, truth, keys = _data(rng, 4, shared=True)
    r = pc.against_rest(answers, truth, keys, rng)
    for m in pc.METRICS:
        assert abs(r["summary"][m]["median"] - 1.0) < 1e-12
    assert abs(pc.pairwise(answers, truth, keys)["median"] - 1.0) < 1e-12
    sh = pc.split_half(answers, truth, keys, rng)
    assert sh["n_splits"] == 3 and abs(sh["pearson_mean"] - 1.0) < 1e-12


def test_independent_errors_give_ceiling_near_zero():
    rng = np.random.default_rng(1)
    answers, truth, keys = _data(rng, 10, shared=False)
    assert abs(pc.pairwise(answers, truth, keys)["median"]) < 0.2
    sh = pc.split_half(answers, truth, keys, rng)
    assert sh["n_splits"] == pc.RANDOM_SPLITS and abs(sh["pearson_mean"]) < 0.25
