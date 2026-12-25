"""cuealign: test whether a vision-language model uses facial cues as people do.

Three stages, each a thin layer over the study's frozen analysis code:

  face_swap   Stage 1, accuracy that requires the matching face, under rotated options
  diagnostic  Stage 2's bound, the smallest eigenvalue of the natural cue correlation
  cea         Stage 3, Cue Effect Alignment with randomised cues: effect matrices, raw and
              residual CEA, null, interval, reliability and the three-way decision rule

hf_runner (not imported here, as it needs torch) scores exact option probabilities for a
single-image chat VLM with the study's own scoring functions.

See cuealign/README.md. Equivalence with the locked results is tested in tests/test_cuealign.py.
"""
from . import cea, diagnostic, face_swap

__all__ = ["cea", "diagnostic", "face_swap"]
__version__ = "0.1.0"
