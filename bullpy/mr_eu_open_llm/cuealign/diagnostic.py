"""Stage 2 diagnostic: how far can agreement on natural items understate a difference in cue effects?

For linear observers with matched means and equal doses delta (Proposition 3 of the paper),
    (delta^2 / lambda_max) E||f_S - f_T||^2 <= ||tau_S - tau_T||_F^2 <= (delta^2 / lambda_min) E||f_S - f_T||^2,
where lambda_min and lambda_max are the extreme eigenvalues of the natural cue covariance.
1 / lambda_min, computed here on the correlation matrix of a cue table, is the factor to report
beside any comparison of models and people on natural items with measured cues.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import _frozen


def cue_spectrum(cues, names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Spectrum of the cue correlation matrix (items by cues). Constant columns are dropped.

    Returns n_rows, n_cues, lambda_min, lambda_max, condition_number,
    invisibility_factor_1_over_lambda_min and the mean and largest absolute correlation.
    """
    import pandas as pd

    table = cues if isinstance(cues, pd.DataFrame) else pd.DataFrame(np.asarray(cues, float), columns=names)
    return _frozen.identifiability().spectrum(table.dropna())


def bound_factor(spectrum: Dict[str, Any], dose: float = 1.0) -> float:
    """delta^2 / lambda_min: the most a unit of behavioural disagreement can understate ||tau_S - tau_T||^2."""
    return float(dose ** 2 / spectrum["lambda_min"])
