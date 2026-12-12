"""Stage 3: Cue Effect Alignment (CEA) under randomised cues.

tau (options by 25 AU families) is the effect of setting each family to 1 against 0, other AUs
as observed, G-computed from one-vs-rest ridge logistic fits on the 33 AU amplitudes and centred
face gender; the model enters as one subject with fractional responses, at the human ridge
strength for the dataset. Raw CEA is the cosine of two effect matrices; residual CEA, the
confirmatory statistic, first removes from each matrix its component along its own mean profile
across cues. Every function here is the frozen A4 code (scripts/a4_analyse.py, design 12c454da).

Inputs, for n stimuli:
  P       n by K option probabilities, each row averaged over a complete set of option orders
  X_au    n by 33 AU amplitudes in the column order of AU_COLUMNS
  gender  n face-gender codes, +0.5 for a male face and -0.5 for a female one (as scripts/a4_analyse.design codes them)
  lam     the human ridge strength for the dataset
  human   K by 25 human effect matrix, in the same option and family order
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np

from . import _frozen

OUTCOMES = ("Aligned", "Not aligned", "Inconclusive")


def _an():
    return _frozen.a4()[0]


def _d():
    return _frozen.a4()[1]


def constants() -> Dict[str, Any]:
    """The frozen settings: alpha, the 0.30 bound, permutation counts, bootstrap draws, splits, seed."""
    d = _d()
    return {"alpha": d.ALPHA, "bound": d.SESOI_CFA, "cue_permutations": d.CUE_PERMUTATIONS,
            "signal_permutations": d.SIGNAL_PERMUTATIONS, "bootstrap_draws": d.BOOTSTRAP_DRAWS,
            "split_half_splits": d.SPLIT_HALF_SPLITS, "seed": d.SEED}


def au_columns() -> Sequence[str]:
    from human_au_effects import AU_COLS

    return tuple(AU_COLS)


def families() -> Sequence[str]:
    return tuple(_an().FAMILIES)


def effect_matrix(P, X_au, gender, lam: float) -> np.ndarray:
    return _an().fit_tau(np.asarray(P, float), np.asarray(X_au, float), np.asarray(gender, float), lam)


def residual(tau) -> np.ndarray:
    return _an().remove_common(np.asarray(tau, float))


def cea(a, b) -> float:
    """Raw CEA: the cosine of two effect matrices (a Pearson correlation, as columns sum to zero)."""
    return _an().cosine(np.asarray(a, float), np.asarray(b, float))


def residual_cea(tau_model, tau_human) -> float:
    return cea(residual(tau_model), residual(tau_human))


def estimate(P, X_au, gender, lam: float, human, *, seed: int | None = None, **kwargs) -> Dict[str, Any]:
    """Both statistics with the cue-label null, stimulus-bootstrap interval and split-half R_S.

    kwargs may set cue_n, signal_n, draws and splits; the defaults are the frozen ones. With the
    default seed and counts, and P, X_au and gender built as scripts/a4_analyse.analyse_dataset
    builds them, this is the frozen call and reproduces the locked A4 values exactly: on
    2026-12-13 every p value, interval, null quantile and R_S matched with a gap of 0.0 for Gemma 4
    on basic_WC and Qwen3-VL on conversational_EA, with single-threaded BLAS as in the frozen run
    (tests/test_cuealign.py, CUEALIGN_SLOW=1). Another seed gives other draws of the same
    procedure.
    """
    rng = np.random.default_rng(constants()["seed"] if seed is None else seed)
    return _an().estimate(np.asarray(P, float), np.asarray(X_au, float), np.asarray(gender, float), lam,
                          np.asarray(human, float), rng=rng, **kwargs)


def decide(gates: Mapping[str, Any], p_signal: float, p_holm: float, value: float, ci: Sequence[float],
           r_s: float) -> str:
    """The three-way rule. Gates must all be True and signal p below alpha. Then Aligned if value >= 0.30,
    Holm p below alpha and the interval's lower end above zero; Not aligned on these renders if the
    upper end over sqrt(R_S) is below 0.30; Inconclusive otherwise.

    The frozen decide() checks Aligned first. Both conditions can hold only when the point estimate
    lies above its own interval's upper end; the pre-data ruling recorded in research/DECISIONS.md
    (2026-11-12, "A4 rulings after an independent code audit") reports that case as Inconclusive, and
    so does this function. No locked result is in that case."""
    frozen = _an().decide(gates, p_signal, p_holm, value, ci, r_s)
    bound = constants()["bound"]
    if frozen == "Aligned" and r_s > 0 and ci[1] / np.sqrt(r_s) < bound:
        return "Inconclusive"
    return frozen


def holm(pvalues: Sequence[float]):
    """Holm-adjusted p values across the models compared on one dataset (the frozen A1 function)."""
    return _frozen.rotation().holm(list(pvalues))
