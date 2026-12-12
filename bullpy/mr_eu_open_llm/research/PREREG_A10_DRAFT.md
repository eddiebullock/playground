# DRAFT amendment A10: Molmo2 through the randomised-cue tests, and a model panel

**Status: DRAFT, 2026-12-13. Not frozen.** It freezes only after the author answers NEEDS_INPUT 21 (which parts, which models, and the cluster priority), at the tag `a10-freeze`. No A10 model output exists. The only A10 code so far is the generic runner, `cuealign/hf_runner.py`, smoke-tested on a tiny random checkpoint and on a model with known logits (`tests/test_cuealign_runner.py`). Nothing here changes A1 to A9, their frozen code, or any locked result.

**Written:** 2026-12-13, on the `icml2027` branch.
**Known at writing:** every locked result of A1 to A9, the A8 face-swap results for Qwen3-VL-32B and Gemma 4 31B, and the exploratory analyses E1 to E5 (DECISIONS 2026-12-13, row 107), E6 and E7 (row 108) and E8 to E11 (row 109). A10.6 and A10.7 were added after E8 and E11 showed that the bound of 0.30 sits near a textbook prototype matrix and below most individual observers, and after an internal review of the draft asked for a positive control. The panel below was chosen knowing that both large models passed the face-swap test. No result exists for any panel model.
**Why:** reviewers at ML venues will say "two small models" (PLAN.md, Section 4, Tier 2). A10 asks whether the dissociation between answers and cue use holds on a third model, at other sizes and in other families.

## Parts

### A10.1 Molmo2 through A4 and A9 (recommended first)

- **What:** Molmo2 (`allenai/Molmo2-O-7B`, the study's pinned copy) scored on A4's renders and A9's Liu renders. A4's frozen design already names Molmo2 as its descriptive model (`scripts/a4_design.py`, `DESCRIPTIVE_MODELS`), and A9 inherits it (`scripts/a9_design.py`). The frozen runners accept it (`--model molmo2`). No code changes.
- **Why it matters:** Molmo2 passed A1 and A3 (DECISIONS 2026-11-12), so its answers depend on the face, but it fails G2 and G4. Its natural-clip results are locked (RESULTS_REGISTRY). Its randomised-cue result shows directly whether its natural-clip agreement with people reflects shared cue use.
- **Analysis:** the frozen `a4_analyse` and `a9_analyse`, run once each, after all shards are complete. The Holm family stays Gemma 4 and Qwen3-VL. Molmo2's decision is "Descriptive", as A4's code assigns to any model outside its family.
- **Consistency check:** in the new summaries, the Gemma 4 and Qwen3-VL entries must equal the locked summaries (`results/a4/summary.json`, `results/a9/summary.json`) value for value. If any differs, the run stops, and the difference is reported before anything else is read.
- **Descriptive reading, fixed now:** besides "Descriptive", the paper reports what A4's rule would give with G2 and G4 set aside: residual CEA, its interval, R_S and the bound. It is labelled "rule reading without the white-box gates, descriptive". It never enters A4's or A9's decision tables.
- **Environment:** Molmo2 runs in its own cluster environment (transformers 4.57.3), as in A1 and A3 (`research/reproduction/environment_pinned.yml`).

### A10.2 A model panel

Candidates, with the Hugging Face revisions read on 2026-12-13. At freeze, each is re-pinned and its full weights hashed after download.

| Model | Revision | Licence | Role |
|---|---|---|---|
| `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | Apache-2.0 | size series with the locked 8B and the A8 32B |
| `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 | size series |
| `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | Apache-2.0 | size series with the locked E4B and the A8 31B |
| `mistral-experimental/pixtral-12b` | `c2756cbbb9422eba9f6c5c439a214b0392dfc998` | Apache-2.0 | a family with its own language model (Mistral) and vision encoder |
| `OpenGVLab/InternVL3_5-8B-HF` | `741a7d03020411e666c6109218ab71e08151ef86` | Apache-2.0 | a different vision encoder on a Qwen3-8B language model |

None is gated, and all load through transformers without repository code.

**InternVL3.5-8B is not an independent family.** Its configuration names `Qwen3ForCausalLM` as its language model (36 layers, width 4096). Against Qwen3-VL-8B, it contrasts the vision side and multimodal training on a related language model. Pixtral-12B is the independent family. If only one new family fits in the queue, Pixtral comes first.

**Stage A, the face swap.** A3's design without change:

- the same 243 items, partners, apex face crops at 768 by 768, five rotations, prompt, prefill and exact option probabilities;
- the same statistics, from the frozen `research/scripts/analyse_rotation.py`.

Scoring uses the generic runner. The Holm family is the panel models scored at Stage A. A model passes when its Holm p is below .05 and the lower end of its actor-bootstrap interval is above 0. This is A1's rule.

**The face gate for the panel, fixed now.** A4's frozen gate requires A1, and A1 is not run here (`rq0_status(None, True, "single_face")` is False). So a panel model's face gate is its Stage A pass alone. This is A10's own gate, which is one reason A10's decisions form their own class.

**Stage B, randomised cues.** Each model that passes Stage A is scored on A4's and A9's frozen manifests, task options, rotations (six for basic, four for conversational) and prompt, through the generic runner. It is analysed with the frozen A4 functions:

- the effect matrix, residual CEA, cue-label null, stimulus bootstrap, split-half R_S and the decision rule, with the frozen constants and the ruling on the both-conditions case (DECISIONS 2026-11-12);
- in code, through `cuealign.cea`, which loads the frozen files at their pinned bytes.

**Gates for Stage B decisions.**

- Required: the Stage A pass; A4's V1 to V4, computed by A4's frozen functions from the model's own cells; and no more than 5 percent of stimuli lost.
- Not required: G2 to G4. Those checks need per-architecture adapters for activations and token swaps, and none exists for these families. Stage A and V2 (image dependence) show that the image reaches the answer; they do not show which tokens carry it.
- So Stage B decisions are A10's own: "Aligned (A10)", "Not aligned on these renders (A10)" and "Inconclusive (A10)". They are reported in their own table and never enter A4's or A9's Holm family, headlines or decision tables.

**Holm family for Stage B:** per dataset, the panel models with complete cells, as in A4.

**Open before freeze: the image-free readout for V2.** A4 strips pixel inputs and keeps the image tokens (`scripts/vision_gates.strip_pixels`), which depends on each architecture. The runner-equivalence step below tests whether `strip_pixels` runs on each panel architecture. Where it does not, a mid-grey image of the same size is the image-free input. That is a different operationalisation, and the freeze must fix it per model before any data.

### A10.3 Answers against cues across models (descriptive)

- **Models:** every model with both a face-swap result and a basic_WC residual CEA: the locked Gemma 4 and Qwen3-VL, Molmo2 after A10.1, and the panel models that reach Stage B.
- **Measures:** the Spearman correlation between each answer-level measure and residual CEA, with a bootstrap interval over models. The answer-level measures are own-face accuracy, the face-swap difference, and the A3 secondary agreement with people.
- **Added 2026-12-13, before any panel output:** the natural-item measures of exploratory E4 and E10, computed by their frozen code from each model's Stage A cells (own face, crop input), so they cost no extra GPU time: item correlation with people, Jensen-Shannon divergence, modal agreement, error consistency, and the family pattern score with each matrix's own profile removed. The CEA side adds basic EA where a model has it.
- **Size:** the target is eight or more models: the three locked models, the five panel models and, if run, A10.4's two. Correlations are reported only with at least six models that have a basic_WC residual CEA; below that, the table of models is shown without them.
- **Status:** descriptive. With six to ten models the interval will be wide. The claim is about what answer measures fail to predict, never a population estimate.

### A10.4 The 32B and 31B models on the A10 path (optional)

Qwen3-VL-32B and Gemma 4 31B through Stage B, with the panel's gates. A8's gated path stays as frozen and deferred. This runs only if the queue is quiet, at about 60 to 100 A100-hours each on two GPUs (PLAN.md).

### A10.5 Prompt wording on the face-swap test (added 2026-12-13, descriptive)

- **Why:** a reviewer can say that every result comes from one prompt. E5 already shows what option order does to the cue-level statistic, but the instruction's wording has never varied: A1, A3 and A4 all used the frozen six-option prompt (`scripts/prompts.py`, `build_4afc_prompt`).
- **What:** A3 (single face, exact option probabilities, five rotations, own and swapped face) rerun on the three locked models (Qwen3-VL-8B, Gemma 4 E4B, Molmo2) under two new wordings. Only the instruction lines change. The option block, the answer format, the prefill `EMOTION:` and the scoring stay as frozen.
- **The wordings, fixed now.** The frozen instruction is "You are performing a 6-alternative forced-choice mental state recognition task." followed by "Analyze video frames only. Choose exactly one label." Wording W1 replaces both lines with "Which of the options below best describes what the person in this image is feeling? Choose exactly one option." Wording W2 replaces both lines with "Look at this person's face. Pick the one label that best matches their state of mind."
- **Reading:** per model and wording, A3's frozen estimand (delta, sign-flip *P*, actor bootstrap interval), set beside the locked A3 result. The face-dependence reading of A3's rule is reported for each wording, Holm across the three models within a wording. It is descriptive: it never changes the locked A3 verdict or the face gate of any amendment. "Robust to wording" is said only if every model that passed A3 passes under both wordings.
- **Route:** the frozen A3 runner with a runtime wrapper that swaps the instruction lines and nothing else, with a test that the built prompt differs from the frozen one only in those lines. Molmo2 runs in its own environment, as in A3.
- **Cost:** A3 took about 1 to 2 A100-hours per model, so about 6 to 12 A100-hours for three models and two wordings.

### A10.6 A positive control: textbook prototypes rendered (added 2026-12-13, descriptive)

- **Why:** no rendered face has yet been shown to be readable at all. A model that is Not aligned or Inconclusive on the randomised renders might simply fail to read these avatars. A prototype test separates the two.
- **Stimuli, fixed now:** for each of the six basic emotions, the prototype AU set frozen in `research/scripts/human_au_effects.py` (`CLASSIC`, written before any estimate), every listed AU on both sides at amplitude 1 and every other AU at 0, rendered by A4's frozen renderer at A4's settings on each of A4's eight identities (four Western, four East Asian): 48 renders. A prototype AU that A4's renderer does not support is dropped, and the list of dropped AUs is fixed at freeze from the renderer's AU table, before any render is scored. A neutral render (all AUs at 0) on each identity is scored as well, as a check on the abstain option.
- **Scoring:** the basic task's seven options, prompt, prefill and six rotations, exactly as A4, through A4's frozen runner (Gemma 4, Qwen3-VL, Molmo2) or the generic runner (panel models).
- **Reading, fixed now:** per model, prototype accuracy is the share of the 48 renders on which the prototype's label has the highest rotation-averaged probability (chance 1/7), with an exact one-sided binomial test, Holm across the models scored. A model **reads the prototypes** if Holm P < .05 and at least four of the six prototypes are read correctly on at least five of their eight identities. Per emotion, the share of identities read correctly is reported.
- **Use:** descriptive, beside each model's Stage 3 decision. It never changes a decision. A model that does not read the prototypes has its Not aligned or Inconclusive outcomes flagged as possibly reflecting unreadable renders; a model that reads them but is Not aligned shows that the renders are readable and that its cue effects differ from people's.
- **Cost:** 56 renders on CPU; 56 x 6 = 336 cells per model, minutes of GPU time each.

### A10.7 A facial-expression classifier on the renders (added 2026-12-13, descriptive)

- **Why:** E11 anchors the residual CEA scale with human observers and a prototype matrix, neither of which looks at the renders. An image-computable system trained only to classify expressions gives a third anchor that sees exactly what the VLMs see.
- **Classifier:** an open facial-expression classifier run locally, with no paid service. The first choice is the expression output of LibreFace (Chang et al., 2024), already used in this project for AU measures, if its pinned version provides one; otherwise an open classifier trained on AffectNet, named with its revision and weight hash at freeze. Nothing is fine-tuned.
- **Mapping, fixed at freeze before any render is classified:** the classifier's anger, disgust, fear, happiness, sadness and surprise classes map to the six labels; every other class (for example neutral and contempt) is summed into "other". If the classifier lacks one of the six, A10.7 is not run.
- **Analysis:** the classifier's probabilities on every main render of basic WC, basic EA and the second sample enter A4's (and A9's) frozen G-computation as one subject at the human ridge strength. Residual CEA against the human matrix, its stimulus-bootstrap interval and raw CEA are reported beside the models. Conversational datasets are out of scope. The A10.6 prototype accuracy is computed for the classifier too.
- **Use:** descriptive. The classifier has no gates and no decision; it is a reference point on the scale, labelled "classifier anchor, descriptive".
- **Cost:** CPU only, a few hours over all renders.

## The generic runner, and its equivalence check

`cuealign/hf_runner.py` scores as the study does. It imports, rather than copies, the study's prefix tables, joint log probabilities, token appending and last-position logits. It uses the same prefill and the same full forward passes without a key-value cache (DECISIONS 2026-11-04). Only the encoding is new: the processor's own chat template with one image, where the study had one adapter per model. It never runs repository code, and it records each weight file's sha256.

**Before any new model is scored,** the runner must reproduce existing A3 cells of two locked models: Qwen3-VL-8B and Gemma 4 E4B, in their cluster environments.

- **Cells:** the first 12 items by sorted trial id, five rotations, both conditions: 120 cells per model.
- **Pass:** the same `correct` value in every cell, and every joint log probability within 0.25 nats of the locked value. 0.25 nats is the study's bf16 tolerance (`CACHE_TOLERANCE`, DECISIONS 2026-11-04).
- **If it fails for one model,** the panel models of that family are not scored with the runner until the reason is found and recorded.
- **The same job** runs `strip_pixels` once per panel architecture, on a noise image, to settle V2's input (above).

## Relation to A1 to A9

1. No locked verdict changes. A10 never rescues, overturns or qualifies an A1 to A9 decision.
2. No pooling. A10 estimates are never averaged or meta-analysed with A4 or A9 estimates. Tables may place them side by side, labelled as separate tests.
3. A10.1 adds a descriptive model to A4 and A9 exactly as their frozen designs allow.
4. A10.2's decisions are a class of their own (above), because the face gate and the white-box gates differ from A4's.

## Deadline rule

Results not analysed by 19 January 2027 go to the rebuttal and to the NeurIPS or TMLR version. The ICML text is written to stand without them.

## Cost

- **A10.1:** about 22 A100-hours for A4 and 10 for A9, at A4's measured rates.
- **A10.2:** about 1 to 2 A100-hours per model for Stage A, and 15 to 30 for Stage B at about 8B. Pixtral-12B will cost more, in proportion to size; this has not been measured.
- **A10.5:** about 6 to 12 A100-hours for three models and two wordings.
- **A10.6:** CPU rendering of 56 faces, then minutes of GPU time per model.
- **A10.7:** CPU only, a few hours.
- **Runner equivalence:** under one hour per model.

**Routes:** `intr` slices from 10 January; `gpu2` for short jobs; CPU partitions from 23 December for the 2B and 4B models, but only after an equivalence check against A100 cells. Nothing is submitted without the author's go-ahead and their own cluster login.

## Freeze checklist

1. The author answers NEEDS_INPUT 21: which parts, which models, and the priority against the social world model runs.
2. Pin each chosen model: download to RDS, hash the full weights, and record the revision, licence and transformers version. For A10.7, pin the classifier the same way and fix its class mapping. For A10.6, fix the list of prototype AUs the renderer supports.
3. Write `scripts/a10_design.py` (a design block with its hash, and pins of the frozen files it reuses), `scripts/a10_run.py` (the Stage A and Stage B drivers, built from A3's and A4's frozen inputs with the generic runner), `scripts/a10_analyse.py` (the frozen functions only) and the Slurm scripts, with tests.
4. Run the equivalence job on the cluster and commit its record.
5. Fix V2's image-free input per panel model, from that record.
6. Audit the amendment against A3, A4 and A9; answer the audit; tag `a10-freeze`.
7. Run A10.1, then A10.2 Stage A, then Stage B for the models that pass. Analyse each part once, after its shards are complete.

**No new recovery study is planned.** Stage B uses A4's estimator, design sizes and decision rule unchanged, and A4's and A9's recoveries validated them. If the freeze changes anything that recovery covered, this point is reopened before the tag.

## Deviations

None yet.
