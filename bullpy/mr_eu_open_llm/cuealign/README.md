# cuealign

Code for the three-stage protocol of the paper: does a vision-language model's answer depend on the face, how far can agreement with people on natural items be trusted, and do the model's effects of randomised facial action units (AUs) align with people's?

The package adds no estimator of its own. Stages 1 and 3 call the preregistered A1 and A4 functions, frozen before the data they govern existed; Stage 2 calls the spectrum function behind the paper's lambda_min values (Proposition 2 of the ICML paper). The loader (`_frozen.py`) checks every one of those files against its sha256 at the `a4-freeze` tag, so an edited copy fails to load. `tests/test_cuealign.py` checks the package against the locked results.

## Stage 1: face swap

```python
from cuealign import face_swap

# items by option orders, True where the answer was the acted label
res = face_swap.test(real_correct, swapped_correct, actors)   # delta, one-sided p, actor bootstrap CI
p_holm = face_swap.holm([res_model_a.p_one_sided, res_model_b.p_one_sided])
face_swap.face_dependent(p_holm[0], res_model_a.ci)
```

Score every item under a complete set of option orders, so that the acted label takes each position equally often, with the prompt text fixed. The swapped face comes from an item with a different label and, where possible, a different actor.

## Stage 2: the diagnostic

```python
from cuealign import diagnostic

spec = diagnostic.cue_spectrum(cue_table)   # items by measured cues
spec["lambda_min"], spec["invisibility_factor_1_over_lambda_min"]
```

Report `lambda_min` beside any comparison of models and people on natural items. A small value means that agreement on those items says little about which cues each system uses (Propositions 1 and 2 of the ICML paper).

## Stage 3: Cue Effect Alignment

```python
from cuealign import cea

tau = cea.effect_matrix(P, X_au, gender, lam)   # options by 25 AU families
cea.residual_cea(tau, human_tau)                 # the confirmatory statistic
out = cea.estimate(P, X_au, gender, lam, human_tau)        # null, interval, R_S for raw and residual
cea.decide(gates, out["p_signal"], p_holm, out["residual"]["cfa"], out["residual"]["ci"], out["residual"]["r_s"])
```

With the default seed and counts, `cea.estimate` is the frozen A4 call and reproduces the locked p values, intervals and reliabilities exactly (checked to the bit on two cells, with single-threaded BLAS). `P` holds each stimulus's option probabilities averaged over a complete set of option orders (exact probabilities, not sampled answers); `X_au` holds the 33 AU amplitudes in the order of `cea.au_columns()`. The human matrix and ridge strength for the public datasets are in `research/reproduction/human_au_effects.json`. `p_holm` comes from `cea.holm` over the residual `p_cue` of the models compared on that dataset. `gates` maps each precondition to True or False: Stage 1's face dependence (`rq0`), the white-box gates G2 to G4 (`g2_g4`), the four validity checks V1 to V4 (detector, image dependence, the configuration's effect carrying across identities, domain), and no more than 5 percent of stimuli lost (`clips_kept`). Any value that is not True, including None for a gate that could not be run, makes the decision Inconclusive, as does an empty dict; a gate left out of the dict is not seen, so list every one.

## Limits

The estimators assume the study's AU coding (33 amplitudes, 25 families) and option sets. Exact option probabilities and the white-box gates need open weights, so a closed model can run Stage 1 only.

## Scoring a new open model

`cuealign.hf_runner` scores exact option probabilities for a single-image chat VLM in a local folder, with the study's own prefill and scoring functions; only the encoding (the processor's chat template with one image) is new. It never runs repository code and records the sha256 of every weight file. Before it scores any new model for the paper, it must reproduce existing A3 cells of two locked models (`research/PREREG_A10_DRAFT.md`).

```
python -m cuealign.hf_runner --model DIR --items items.jsonl --out cells.jsonl
```
