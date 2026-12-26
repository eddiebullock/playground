"""Tests for research/scripts/icml_e41_coupling.py on synthetic per-network values."""

import numpy as np

import icml_e41_coupling as c


def test_coupling_on_synthetic_networks():
    rng = np.random.default_rng(0)
    models = {}
    for i in range(40):
        acc = rng.uniform(0.5, 0.95)
        block = {"accuracy": acc, "answer_agreement": 0.9 * acc + 0.01 * rng.normal(),
                 "observed_consistency": 0.8 * acc + 0.01 * rng.normal(), "error_consistency": rng.normal()}
        models[f"m{i}"] = {"colour": dict(block), "edge_silhouette": dict(block)}
    got = c.coupling(models, rng)
    assert got["colour"]["answer_agreement"]["rho"] > 0.9 and got["colour"]["answer_agreement"]["above_zero"]
    assert not got["colour"]["error_consistency"]["excludes_zero"]
