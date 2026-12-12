"""Stage 1: does the answer depend on the face?

For item i, a_i is accuracy averaged over a complete set of option orders with the item's own
face, and b_i the same with a swapped face (a partner item with a different label and, where
possible, a different actor), under the same prompt. The estimand is delta = mean(a_i - b_i).
Items share actors, so inference resamples actors. The test, interval and Holm step are the
frozen A1 functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from . import _frozen

ALPHA = 0.05


@dataclass
class FaceSwapResult:
    delta: float
    p_one_sided: float
    ci: List[float]
    accuracy_real: float
    accuracy_swapped: float
    n_items: int
    n_actors: int


def item_differences(real_correct, swapped_correct) -> np.ndarray:
    """Per-item a_i - b_i from items-by-orders arrays of correctness (bool or 0/1).

    Each row must hold every order of the item's options, so that the acted label takes each
    position equally often; a row with a missing order should be scored wrong, not dropped.
    """
    real = np.asarray(real_correct, dtype=float)
    swapped = np.asarray(swapped_correct, dtype=float)
    if real.shape != swapped.shape or real.ndim != 2:
        raise ValueError("real_correct and swapped_correct must be items by orders, of equal shape")
    return real.mean(axis=1) - swapped.mean(axis=1)


def test(real_correct, swapped_correct, actors: Sequence[str], *, n_perm: int = 100_000,
         n_boot: int = 10_000, seed: int = 42) -> FaceSwapResult:
    """delta, its one-sided actor sign-flip p and its actor bootstrap 95% interval."""
    rot = _frozen.rotation()
    diffs = item_differences(real_correct, swapped_correct)
    actors = np.asarray(actors)
    if len(actors) != len(diffs):
        raise ValueError("one actor per item")
    return FaceSwapResult(
        delta=float(diffs.mean()),
        p_one_sided=float(rot.actor_sign_flip_p(diffs, actors, n_perm=n_perm, seed=seed)),
        ci=rot.actor_bootstrap_ci(diffs, actors, n_boot=n_boot, seed=seed),
        accuracy_real=float(np.asarray(real_correct, float).mean()),
        accuracy_swapped=float(np.asarray(swapped_correct, float).mean()),
        n_items=int(len(diffs)),
        n_actors=int(len(set(actors.tolist()))),
    )


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-adjusted p values across models (the frozen A1 function)."""
    return _frozen.rotation().holm(list(pvalues))


def face_dependent(p_holm: float, ci: Sequence[float], alpha: float = ALPHA) -> bool:
    """The Stage 1 rule: Holm p below alpha and the interval above zero."""
    return bool(p_holm < alpha and ci[0] > 0)
