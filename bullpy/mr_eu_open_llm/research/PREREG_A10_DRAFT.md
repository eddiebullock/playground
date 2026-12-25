# DRAFT amendment A10: Molmo2 through the randomised-cue tests, and a model panel

**Status: FROZEN on 2026-12-22 at the tag `a10-freeze`, design hash `2e0f2c7c207b1a0b4b4c24a9ffa0fafcad995c54bff8680c8df6cd1dc7c0ffde` (DECISIONS row 119). Drafted 2026-12-13; the text below is kept as written at the freeze.** The author chose option (a) of NEEDS_INPUT 21 on 2026-12-13 (DECISIONS row 110). A10 freezes at the tag `a10-freeze`, after the cluster steps of the freeze checklist (downloads, hashes, renders, pixel checks and the GPU equivalence records; DECISIONS row 116). An independent audit of the A10 code on 2026-12-13 found three bugs and five risks; all were fixed before any A10 output (DECISIONS row 111, and the section "Settled after the code audit" below). The auditor's second read of the fixes found three more risks and five smaller points, all dealt with before any A10 output (DECISIONS row 112, and the section "Settled after the second audit"). No A10 model output exists. The A10 code is `scripts/a10_design.py` (the block below), `scripts/a10_run.py`, `scripts/a10_analyse.py`, the job scripts `slurm_jobs/a10_*.sh` and `tests/test_a10.py`, with the generic runner `cuealign/hf_runner.py`. Nothing here changes A1 to A9, their frozen code, or any locked result.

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
- **One record per locked model and device** (CPU, GPU), in `research/reproduction/a10_equivalence/`, listed with its sha256 in the section "Equivalence records" below, outside the design block. A record may be made before or after the freeze; one made after it is added by a dated note before the first panel cell scored on that device. (When this was written the GPU nodes were reserved until 10 January; the reservation had ended by 22 December, DECISIONS row 116.) A panel model is scored on a device only with passing records for that device (its family's, or both without a family), made with the pinned files, the frozen `scripts/a10_run.py` and the model's pinned transformers and torch (`a10_design.check_scoring`).
- **A separate job** runs `strip_pixels` once per panel architecture, on a noise image, to settle V2's input (above).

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

**Routes:** `intr` slices once A10 is frozen (the GPU reservation ended before 10 January, DECISIONS row 116); `gpu2` for short jobs; CPU partitions from 23 December for the 2B and 4B models, but only after an equivalence check against A100 cells. Nothing is submitted without the author's go-ahead and their own cluster login.

## Freeze checklist

1. The author answers NEEDS_INPUT 21: which parts, which models, and the priority against the social world model runs.
2. Pin each chosen model: download to RDS, hash the full weights, and record the revision, licence and transformers version. For A10.7, pin the classifier the same way and fix its class mapping. For A10.6, fix the list of prototype AUs the renderer supports.
3. Write `scripts/a10_design.py` (a design block with its hash, and pins of the frozen files it reuses), `scripts/a10_run.py` (the Stage A and Stage B drivers, built from A3's and A4's frozen inputs with the generic runner), `scripts/a10_analyse.py` (the frozen functions only) and the Slurm scripts, with tests.
4. Run the equivalence jobs on GPU for both locked models, and on CPU, and commit their records as they finish; list them under "Equivalence records". The freeze waits for the two GPU records, which test the runner on the route most panel cells will use while its code can still be fixed. A CPU record that finishes after the freeze is added by a dated note before the first CPU-scored panel cell (DECISIONS row 116). Render the prototypes and commit the render record (the twins check).
5. Fix V2's image-free input per panel model from its pixel record. Fill the block's open fields from the download, pixel and render records, and list every A10 file under "Code hashes".
6. Audit the amendment against A3, A4 and A9 and answer the audit (the code audit was done and answered on 2026-12-13; the filled block is checked again at the freeze). Record that no `cells_molmo2_*` file exists in `results/a4` or `results/a9`. Tag `a10-freeze`.
7. Run A10.1, then A10.2 Stage A for every panel model, then Stage B in the GPU order. Before the first GPU-scored panel cell, add the GPU equivalence records. Analyse each part once, after its shards are complete. (Updated 2026-12-13, after the code audit; `research/A10_RUNBOOK.md` gives the commands.)

**No new recovery study is planned.** Stage B uses A4's estimator, design sizes and decision rule unchanged, and A4's and A9's recoveries validated them. If the freeze changes anything that recovery covered, this point is reopened before the tag.

## Deviations

None yet.

## Settled on 2026-12-13, before any A10 output (from writing the code)

- **The classifier for A10.7 is LibreFace's own.** The pinned LibreFace 0.2.0 has a facial-expression model (RepVGG, trained on AffectNet) with eight classes: neutral, happiness, sadness, surprise, fear, disgust, anger and contempt. So no other classifier is needed. Anger, disgust, fear, happiness, sadness and surprise map to the six labels; neutral and contempt are summed into "other" (the option "None of the above").
- **The classifier's probabilities.** Its head ends in a sigmoid, and LibreFace reports only the top class. A10.7 uses the softmax over the eight classes of the scores before that sigmoid. The top class is unchanged, so the hard choice agrees with LibreFace's own output. As a sensitivity, the hard choice itself (all mass on the top class's option) goes through the same analysis.
- **The classifier's input.** Each render is aligned by the project's LibreFace wrapper (`extract_au_measures.LibreFace.align`, as for A4's V1 detector) and preprocessed as LibreFace's own expression solver does. A render on which no face is found is lost, and at most 5 percent may be lost per dataset, as for the models.
- **A10.6's prototypes lose no AU.** Every family in `CLASSIC` has a target in A4's renderer (`render_au_faces.AU_COLS`), so `dropped_aus` is empty. A lateral family is set on both sides.
- **Stage B leaves out A4's blind readouts.** They are A4's secondary route, outside every decision. Panel models get the multiple-choice cells and the image-free cells of A4's and A9's manifests.
- **A10.4 is not part of this freeze.** The generic runner loads a model onto one device, and a 32B or 31B model in bfloat16 does not fit one A100 with room for its forward passes (A8, DECISIONS 2026-11-15). It would need its own record.
- **GPU order for the panel,** if the queue allows only some: Pixtral-12B, InternVL3.5-8B, Gemma 4 E2B, Qwen3-VL-4B, Qwen3-VL-2B. The two families come first, as the draft says.
- **The CPU route.** Qwen3-VL-2B, Qwen3-VL-4B and Gemma 4 E2B may run on CPU nodes, but only if the equivalence job, run on CPU as well, passes for their family.

## Settled after the code audit (2026-12-13, before any A10 output)

An independent read-only audit of the A10 code, against A3's, A4's and A9's frozen code, reported three bugs, five risks and some gaps in the tests. Each was checked against the code and all are dealt with below. None changes an estimand, a threshold or a rule of A1 to A9.

- **A3's decoder.** Steps that read A3's clips (equivalence, Stage A, A10.5) now run as A3's job does: the cv2 4.11 overlay first on the path and the decoder preflight before any cell (Amendment A1.1). They refuse under another cv2. Without this, about 50 of the 243 clips fail their frame-hash check under cv2 4.13, and each failure also costs the item it is partnered with.
- **One BOS token.** The generic runner rendered the chat template to text and let the tokenizer add special tokens, so a template that starts with BOS (Gemma, Pixtral) would have had two. It now follows transformers' own rule for processors that tokenize their template, which the study's Gemma 4 adapter uses. Each equivalence and pixel record shows the first input ids.
- **Pins by where they are read.** The design block's `cluster_pins` hold the files kept off git that cluster runs read. Its `analysis_pins` hold the Snoek archive, which only the Mac's analysis reads. Every analysis checks all pins first. The A10.6 manifest was made on the Mac, is tracked, and is pinned. The cluster step only compares it with the code's rows.
- **The equivalence check binds the device and the environment** (section above). A panel model is refused at load if its weights, transformers or torch differ from the block's, or if it is put on CPU without a CPU route. The check runs only on the study's own copy of a locked model.
- **V2's input.** `strip_pixels` is chosen only where it runs and moves the option scores; otherwise a mid-grey image. If neither moves them, the freeze waits for an answer.
- **Holm families are fixed in advance.** They are the five panel models for Stage A and for each Stage B dataset, the three locked models for each A10.5 wording, and the eight vision-language models for A10.6. A member without complete cells enters at p = 1. Holm is monotone, so a pass cannot be undone as further models complete. A Stage B model with complete cells is analysed whatever its Stage A outcome; Stage A enters as a gate.
- **Stage B scores only what A10 analyses.** For A4 these are the `main` and `replicate` sets, with the image-free cells V2 needs: 64,552 cells per model instead of 78,096. A4's `one_au`, `neutral` and scale sets feed only A4's descriptive direct-effect and scale summaries, which A10 does not compute. All of A9's sets are kept, because A9's analysis reads all of them.
- **A10.1 cannot pass vacuously.**
  - The locked A4 and A9 summaries are checked against their pins.
  - The rerun summary must be a new file.
  - Molmo2's cells must cover the frozen planner's cells.
  - A10.3 uses only the rerun summary that A10.1 checked.
  - The frozen A4 and A9 runners take only their own flags, so the freeze records that no `cells_molmo2_*` file exists yet.
- **A10.7 needs complete output.** A render counts as lost only where no face is found; a shard that never ran stops the analysis.
- **A10.6 renders.** One thread, as A4's render jobs. The six renders that share a stim_id with A4's neutral faces must equal A4's renders pixel for pixel, or the renders are not used. The renders' sha256 is pinned at the freeze, and every step that reads them checks it.
- **Smaller points.**
  - A10.5 reports the sign-flip p before and after Holm.
  - Every cell records its device and dtype, and each summary lists them.
  - The rule reading's Holm treatment of Molmo2 (a third member beside the two locked models) is now stated in the block.
- **Tests.** `tests/test_a10.py` has 52 tests. The new ones cover:
  - the device rule;
  - the decoder lines of every job script;
  - the case where Aligned and Not aligned both hold, which the ruled `decide` reports as Inconclusive and the unruled one as Aligned;
  - Holm's monotonicity over a fixed family;
  - LibreFace's own class order, read from its wheel;
  - classifier completeness;
  - the Molmo2 refusals;
  - A4's 64,552 cells.

## Settled after the second audit (2026-12-13, before any A10 output)

The same auditor read the fixes above. It confirmed most of them and found three risks and five smaller points. Each was checked against the code and is dealt with below. None changes an estimand, a threshold or a rule of A1 to A9.

- **A10.1 runs the frozen analysis itself.** `a10_analyse molmo2` first checks Molmo2's cells. It then runs the frozen A4 or A9 analysis with the locked run's own command (`research/scripts/post_phase3.py`: the same gates, detector and defaults, single-threaded BLAS) and writes the result under `results/a10/molmo2`.
  - It reads only the locked run's shards, whose hashes its pre-run record holds, and the Molmo2 shards just checked. None may change while it runs.
  - Any earlier rerun summary is deleted first, so only a summary it has just made is read.
  - A9's summary records its inputs, so each must equal the locked run's. The rerun must contain Molmo2.
  - Before this change, a rerun made from part of Molmo2's cells could have passed once the rest arrived.
  - A Molmo2 cell whose log probability is not finite stops A10.1, because A4's ruling 2 cleans only the Holm family.
  - The pre-run records, and A4's pre-run check (whose `non_finite` A10.1 uses), are pinned for the analysis.
- **The renders are used only after the twin check.** The tar is built aside and moved into place only if the six renders shared with A4 equal A4's. A rerun checks an existing tar again instead of passing it. Every step that reads the renders also requires the render record to show those same bytes passing. The record names the tar by its repository path.
- **The deadline.** A set of cells (a model's, or a model's under one wording) is analysed once, when complete. At the deadline, a set that is not complete is named with `--not_complete`; it then enters Holm at p = 1 and is recorded in the summary. A complete set cannot be named, so no finished result can be dropped. Until every set present is complete or named, the part is not analysed.
- **Skipping Stage B is not neutral.** A model left out of Stage B enters Holm at p = 1 instead of at its own p, which can raise the other models' adjusted p values and never lowers them. All five panel models are scored at Stage B when the queue allows.
- **What an equivalence record is tied to.** A record must now also match the scoring run's dtype, the block's tolerance and its number of items. The pinned files it is tied to now include the cluster pins.
- **The lists outside the block.** A line is one path and its sha256, in either order. A line starting with # is a note, such as the date the GPU records were added. Any other line is refused, with its text.
- **Smaller points.**
  - Every analysis checks A10's own code pins, so an edited analysis does not run after the freeze.
  - The equivalence and pixel steps stop if the encoded prompt starts with two BOS tokens. Pixtral and InternVL have no locked family to compare with, so this is their check.
  - Summaries name their inputs by repository path, never by the machine's.
  - The generic runner's own command line (`main` in `cuealign/hf_runner.py`) still scores any folder, as a general tool should. No A10 job calls it, and its rows carry no design hash, so no A10 analysis can read them: the analysis reads only rows carrying A10's design hash.
- **Tests.** `tests/test_a10.py` has 66 tests. The ones that describe the draft before the freeze check what holds at each stage, so they pass through the freeze without being rewritten.

## Equivalence records

One line per record, `<sha256>  <path>` (either order is read), added once the record is committed. Empty until the first record exists. A record made after the freeze, on either device, is added after a dated note, a line starting with #, before the first panel cell scored on that device.

```text
# 2026-12-22, before the freeze: GPU records (one A100, intr), DECISIONS row 116
d974b163a0ec0af6ded2bcf327ac72f9a017030b30652455030aaa0ff327051e  research/reproduction/a10_equivalence/equivalence_qwen3vl_cuda.json
8c72796b4748e645e7407117765463a00b917e05076fef31fe286d2bbf8a1748  research/reproduction/a10_equivalence/equivalence_gemma4_cuda.json
# 2026-12-22, after the freeze: Gemma 4's CPU record (job 42719568), which did not pass, so no Gemma-family panel model is scored on CPU; DECISIONS row 121
c486ffe26f967662b3a6c51cd34c77df2c38b321a6eaf8f93e6bd4000a4bc60a  research/reproduction/a10_equivalence/equivalence_gemma4_cpu.json
# 2026-12-22, after the freeze: Qwen3-VL's CPU record (job 42719567), which did not pass, so no Qwen-family panel model is scored on CPU; DECISIONS row 122
35b715e99112a72c08f5f9d898fba2e5c04832265bdb3efec639793da77fa57e  research/reproduction/a10_equivalence/equivalence_qwen3vl_cpu.json
```

## Code hashes

At the freeze, one line per A10 file (`a10_design.A10_FILES`), `<path> <sha256>`. Empty before the freeze.

```text
scripts/a10_design.py 73f5bebe7c0a96d9fcb47d2772d5258beebddd30c25867bf37b90c12f47ff41f
scripts/a10_fetch.py 4c783ff88be09aacdad556692ee4392010c33e8303813ab22a698a9f13972e8a
scripts/a10_run.py 4bb915d7f792a250985b4f7aa313b81a72b3ac3ff7624cb470c81bef0e9c230e
scripts/a10_analyse.py de50a7f1edba9d3bfec65ebe20e966249f617fe6d0cde83bd37ff30ca0f4bbad
slurm_jobs/a10_cpu.sh e31b95ee9ecd637ee09ca4b2d38e7def62af5ece72e7afb5f61d2fa88de0a244
slurm_jobs/a10_gpu.sh 9a8e660f34e7665de6afd0a82fce806b53e9e82d8d80e64e352ca12046c74fc4
slurm_jobs/a10_download.sh 61c88b65a1e8d762e45514083fbefdc7cbd5d20171901c03715c23fc22e393ad
```

## Design block

Current `design_sha256` of the block below: `2e0f2c7c207b1a0b4b4c24a9ffa0fafcad995c54bff8680c8df6cd1dc7c0ffde`.

The fields set to null are filled at the freeze from the cluster records (weight hashes, environments, the image-free input for V2, the classifier's weight hash and the equivalence record). Filling them changes the block's hash, which `scripts/a10_design.py` and this sentence then restate.

```json
{
 "amendment": "A10",
 "written": "2026-12-13",
 "seed": 20261213,
 "deadline": "2027-01-19",
 "not_complete": "a set of cells (a model's, or a model's under one wording) is analysed once, when complete; at the deadline a set that is not complete is named (--not_complete) and enters Holm at p = 1, recorded in the summary; a complete set cannot be named, and until every set present is complete or named the part is not analysed",
 "pins": {
  "a3": {
   "scripts/face_input_validity.py": "8a681a652d8e34065372d4f45bce650ba5276b5138e3aa64cf4310d65e93d818",
   "src/paper_v2/option_score.py": "ae949e4c1c3abc6a775a535c4e0a5042bce59ba14f7ac1afeefd476f032a5a2b",
   "research/reproduction/face_input_validity_summary.json": "c1c64e6975b32356a3314268c054f0dee483ddf74b11cd66d03b2faf972e64a4",
   "data/eu_emotions_full_manifest.json": "54e9976f1a05557b487a3965ba254656bc3b62ce34ba4449eb4e387518b5df7d",
   "data/eu_emotions_human_entropy.json": "f9d91b4e47816fd01b773f0a63f8fff39c7e0cfa2c56a2136b1f52ba5cc33744"
  },
  "a4": {
   "scripts/a4_design.py": "a0bf7bb1c69ec7af1f11fabb5a9f31a6c694a30b92e624f1e1c241f161d062a8",
   "scripts/a4_analyse.py": "30f8f529d128b555ccfbf4d31ac3de70d91f90b1f5bfd52360ae9f39305fe56d",
   "scripts/a4_run.py": "f842e574bf5cdaebbe9057d0ecc0e311c900dd54ff0ca221d1f9baa3768a8dc6",
   "research/scripts/a4_stimuli.py": "d0dff6930ede7f908e8d7faee2bc647adeb02f366601d04bea47353833715875",
   "research/scripts/render_au_faces.py": "6bdfa4e947b06aa7c2213dc31fbd297df4f8b97ca045a40905c6de4800c001d4",
   "research/reproduction/human_au_effects.json": "58c0f082cbf6aa4827054188ac2fc47da58a254c38da2c7ac202e8f52399310c",
   "research/reproduction/a4_human_ceiling.json": "21fe4f8441532992ecb22b60fba4afc59c38e70aed5407b2d0e8ab48b76cd2eb",
   "research/reproduction/a4_recovery.json": "1ebfc8ea00da4261e3a05e6de09b3fbe7bd259ce0a5d840fe4c7ab03894bedca",
   "research/reproduction/a4_gates.json": "02b026ea5ffed38ab612a9fb620a2e1a78f6feab90cb404ee62234997a3febe3",
   "research/reproduction/a4_v1_pilot.csv": "c735615a034c281909c96894c700d224638e281f55f995a0959eeef8a6fb3994",
   "results/a4/summary.json": "08148303f2eb6bc98b694fdc4776da2fd0f800b634cfcc1d5584c66714ee36af"
  },
  "a9": {
   "scripts/a9_design.py": "57e851eccd185813795bb79548e82f6f3178b5dc1d4ab14641c4b744cd6c4d9d",
   "scripts/a9_analyse.py": "a90dbb7b400605e0e10eb73d697deb4560d75412ae2a5d84a130511e7f072bc9",
   "scripts/a9_run.py": "e9d14fb6158918d2f806da1d877301392487e5f51460304b7d1b08616617b144",
   "research/PREREG_A9_DRAFT.md": "9939a45ffca467b5957c63fe49dfdedc0f8ff10965dd61e7ee34b034beb0469f",
   "research/scripts/a9_human_target.py": "a47dc63a59079235b64b7cbee28855f8edb3804bb925d07388e356055a265d24",
   "research/reproduction/a9_human_target.json": "3f93ccbe2506ad9e01d79c8f594da6eb0bcd33790d410fda2d3945aeaa526ab0",
   "research/reproduction/a9_human_ceiling.json": "a32e2dbe2e41b00b19594be1261d4aebe78dfb6170e3ab0837d3f612e62de669",
   "research/reproduction/a9_recovery.json": "0ca7bd249fc0c0f705a5d7676e6eb30db88cb019d5a30c71195d67d20b752d68",
   "results/a9/summary.json": "1d1a99959e79f58c52a36284819cce13c317cb54d1a27184273bce07cb3e4a7f"
  },
  "shared": {
   "scripts/prompts.py": "871272d4aa6c86ff809f7631a4db81aeeb41564ba7f0a31809ea08e6dcf64ba7",
   "scripts/run_stimulus_interventions.py": "f7880c94e9671cc294cd4eaeece2108d7cd1d7a4c7e6f9e30a1c495964e6cd82",
   "scripts/stimulus_interventions.py": "93c601eb42d6700d4f0fc8ba72317ed5c2e354105d57fcac611c59660125deb3",
   "scripts/vision_gates.py": "6327b6f88e99409cba5c63d5aca0fe97348fbce4f3b08522158a8d9ba3ce8194",
   "scripts/activation_forward.py": "695b1bd7dbb86c2d141621057dd7854a5f48703cb56d70403a4c0b0f5aedec4f",
   "research/scripts/analyse_rotation.py": "98890c5bff65f13abeb0549b61fe414dc9fa30082b84bcb564671683ec12e24f",
   "research/scripts/human_au_effects.py": "c02a945ba578156cc4394e7d3a49761ad6e74495585034fbb059a4ce40199a2b",
   "research/scripts/extract_au_measures.py": "bc846844a3ea37fe39b80e128e0e0753b7680a2976e62180b24b296cabe00ab8",
   "research/scripts/icml_exploratory.py": "f91eab039112c0c719811e5588bea5de9ae11bd1d2c9f1bf05b0ba707250d3e7",
   "research/scripts/icml_exploratory_e8_e11.py": "6e430b421bbb6e801884afeba65eee6f012ef4aa01d1c8782d4c511044ef5b9d",
   "cuealign/_frozen.py": "f13d9241a0664799dce62abd42496ad00a37be999a9e1ff1891b355adc788aa2",
   "cuealign/cea.py": "0da57235c3f49614e4eac10a0dfecc67f0ea7ecd4d1a0a68c6c32f9946a223f7",
   "cuealign/hf_runner.py": "4e1f36e425f08608c95b4c35ab99a2da8dd6c8c44dd708f3d63de2296308f413",
   "config.py": "75d4a11128aad7d026cbc66331ed9cfd0c51acee1b64a986c2b2138cd1ba77e8",
   "scripts/evaluate.py": "cc672f9438fe0b165dc2d620f5fad0e0c3a8845857a91e68871e0dad669a2481",
   "scripts/multi_frame.py": "2cdc5c454f0fe9ecccbd167d7b145d29b7a9d602bbb7a6e5cf61c28cbe4e1b35",
   "src/paper_v2/schema.py": "4acc626669439384115ae0efcb52cec4edee02c07662a242212d5f7b9c359b47",
   "research/scripts/same_clip_family_analysis.py": "2e633c534bf1bf0fbfd6d133aff587003be30578ee09ecf800d4eedce5de493f",
   "research/scripts/same_clip_cue_analysis.py": "26dc0a48de85a720c89142e856ccde8b73363ab2815de96e0034d5b3da9a7109",
   "research/reproduction/eu_au_measures.csv": "a148351851e4487ca83d0e5719dad25a99acd7a8d3ce8e00f8a77e4fa47db655",
   "research/reproduction/icml_e4_answer_metrics.json": "f6eb02e4190e0eda2885755e3e10b8fef102ae9a5847dceb33c24e6c6b14d309",
   "research/reproduction/icml_e10_stage2_residual.json": "014276074e58b72770e1255a702af389a1abddc0aaffbf454f3e4055ce8c0515"
  },
  "a10": {
   "results/a10/prototypes/manifest.csv": "a8a12a5bb87db6fbbce5e07af18946bb51b96a1e78f43a3800f14279c4190c62"
  }
 },
 "cluster_pins": {
  "results/stimulus_interventions/geometry.json": "2bc76dd60be233ee6072ba5b2049721899c5febcd953ec49bff1dcc2f2c72383",
  "results/a4/manifest.csv": "2ef1161e895224d499b360144690a07c5440bb018105e9c2ffc762f68badd2d1",
  "results/a9/manifest.csv": "4b2f04aee90a46723227429751bf7a068d36499bbd419279856113acb547250a"
 },
 "analysis_pins": {
  "data/external/snoek_au/au_emotion_data.zip": "6542ef31530545135f9572609a194d34c80566078b82fea0490266e6f015d706",
  "research/reproduction/a4_prerun.json": "3fd4cc1d8144252daa79b040b4792511c90b0b3c0ab58f202b819adcb92bf191",
  "research/reproduction/a9_prerun.json": "11a53051e3047ffefb2a4a16256a8859ebf30c87459e5b84bdb298d51ceed5df",
  "research/scripts/a4_prerun_check.py": "3faca4a1409f96072e63a7841ce21aed2f0c03e27b6a5a3498f70e18c586a29a"
 },
 "outputs": {
  "equivalence": "results/a10/equivalence",
  "stage_a": "results/a10/stage_a",
  "stage_b_a4": "results/a10/stage_b_a4",
  "stage_b_a9": "results/a10/stage_b_a9",
  "wording": "results/a10/wording",
  "prototypes": "results/a10/prototypes",
  "classifier": "results/a10/classifier",
  "summary": "results/a10/summary"
 },
 "labels": {
  "Aligned": "Aligned (A10)",
  "Not aligned": "Not aligned on these renders (A10)",
  "Inconclusive": "Inconclusive (A10)"
 },
 "molmo2": {
  "key": "molmo2",
  "a4_gates": "research/reproduction/a4_gates.json",
  "a4_detector": "research/reproduction/a4_v1_pilot.csv",
  "consistency": "the locked models' entries of the new A4 and A9 summaries equal the locked summaries value for value, or nothing else is read",
  "rule_reading": "rule reading without the white-box gates, descriptive",
  "holm": "in the rule reading, Molmo2's p_cue is Holm-adjusted with the dataset's two locked models as a third member, the family A4 would have had with Molmo2 eligible; the locked decisions are untouched",
  "complete": "Molmo2's cells cover the frozen planner's cells (planned_cells(manifest, 0, 1)) and the locked summaries still match their pins, or nothing is read",
  "before_freeze": "the frozen A4 and A9 runners take only their own flags, so the freeze records that no cells_molmo2_* file exists in results/a4 or results/a9",
  "rerun": "a10_analyse molmo2 runs the frozen analysis itself with the locked run's command (research/scripts/post_phase3.py: the same gates, detector and defaults, single-threaded BLAS) on the folder that holds Molmo2's cells beside the locked models'; it reads only the locked run's shards (hashed in its pre-run record) and the Molmo2 shards just checked, none may change while it runs, and A9's other recorded inputs must equal the locked run's, or nothing is read; a Molmo2 cell whose log probability is not finite stops A10.1 (A4's ruling 2 cleans only the Holm family)"
 },
 "panel": {
  "qwen3vl_2b": {
   "family": "qwen3vl",
   "repo": "Qwen/Qwen3-VL-2B-Instruct",
   "revision": "89644892e4d85e24eaac8bacfd4f463576704203",
   "licence": "Apache-2.0",
   "role": "size series with the locked 8B and the A8 32B",
   "cpu_route": true,
   "weights_sha256": "9ab1478ba4659a470e3758fff33ba7418d3d99c12890d976b956bf5a9eaf5deb",
   "transformers": "5.10.1",
   "torch": "2.10.0+cu128",
   "environment": "conda environment mr_eu_open_llm on the cluster, python 3.10.4; the CPU and GPU jobs use the same one",
   "v2_input": "strip_pixels"
  },
  "qwen3vl_4b": {
   "family": "qwen3vl",
   "repo": "Qwen/Qwen3-VL-4B-Instruct",
   "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
   "licence": "Apache-2.0",
   "role": "size series",
   "cpu_route": true,
   "weights_sha256": "6efa4249417c81fb61d50abe3d27e7bec93db5766656ca0c1f83da22551512d6",
   "transformers": "5.10.1",
   "torch": "2.10.0+cu128",
   "environment": "conda environment mr_eu_open_llm on the cluster, python 3.10.4; the CPU and GPU jobs use the same one",
   "v2_input": "strip_pixels"
  },
  "gemma4_e2b": {
   "family": "gemma4",
   "repo": "google/gemma-4-E2B-it",
   "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
   "licence": "Apache-2.0",
   "role": "size series with the locked E4B and the A8 31B",
   "cpu_route": true,
   "weights_sha256": "966ac4ec6d565478c874560d70b049f89ed7f04aa6f3d34a2ed071775b22e0c6",
   "transformers": "5.10.1",
   "torch": "2.10.0+cu128",
   "environment": "conda environment mr_eu_open_llm on the cluster, python 3.10.4; the CPU and GPU jobs use the same one",
   "v2_input": "strip_pixels"
  },
  "pixtral_12b": {
   "family": null,
   "repo": "mistral-experimental/pixtral-12b",
   "revision": "c2756cbbb9422eba9f6c5c439a214b0392dfc998",
   "licence": "Apache-2.0",
   "role": "a family with its own language model and vision encoder",
   "cpu_route": false,
   "weights_sha256": "34b9aa4a838a000448045e9958b920a94ee344d9f09f62c2d541008fef6c29ed",
   "transformers": "5.10.1",
   "torch": "2.10.0+cu128",
   "environment": "conda environment mr_eu_open_llm on the cluster, python 3.10.4; the CPU and GPU jobs use the same one",
   "v2_input": "strip_pixels"
  },
  "internvl35_8b": {
   "family": null,
   "repo": "OpenGVLab/InternVL3_5-8B-HF",
   "revision": "741a7d03020411e666c6109218ab71e08151ef86",
   "licence": "Apache-2.0",
   "role": "another vision encoder on a related (Qwen3-8B) language model",
   "cpu_route": false,
   "weights_sha256": "f42d2f7f8217a03c52b0c17023fca8c190aca4f4bc67aada35f85408340509cf",
   "transformers": "5.10.1",
   "torch": "2.10.0+cu128",
   "environment": "conda environment mr_eu_open_llm on the cluster, python 3.10.4; the CPU and GPU jobs use the same one",
   "v2_input": "strip_pixels"
  }
 },
 "gpu_order": [
  "pixtral_12b",
  "internvl35_8b",
  "gemma4_e2b",
  "qwen3vl_4b",
  "qwen3vl_2b"
 ],
 "equivalence": {
  "models": [
   "qwen3vl",
   "gemma4"
  ],
  "n_items": 12,
  "rotations": [
   0,
   1,
   2,
   3,
   4
  ],
  "conditions": [
   "real",
   "mismatch"
  ],
  "tolerance_nats": 0.25,
  "rule": "the same correct value in every cell and every joint log probability within the tolerance of the locked A3 cell",
  "pixel_check": "strip_pixels once per panel architecture on a noise image; the panel model's V2 input is strip_pixels where that forward runs and moves the option scores, otherwise a mid-grey image of the same size",
  "devices": [
   "cpu",
   "cuda"
  ],
  "records_dir": "research/reproduction/a10_equivalence",
  "records": "listed with their sha256 in the draft's Equivalence records section, outside this block, so that the GPU records can be added after the freeze",
  "device_rule": "a panel model is scored on a device only if that device's records pass for its family's locked model, or for both locked models when it has no family, made at the same dtype, with the block's tolerance and number of items, the pinned files (the tracked groups and the cluster pins), the frozen scripts/a10_run.py and the panel model's pinned transformers and torch; on CPU only where cpu_route is true. The freeze does not need the records; each panel scoring step does. In the draft's list a line is one path and its sha256, in either order; a line starting with # is a note"
 },
 "stage_a": {
  "design": "A3 without change",
  "rotations": [
   0,
   1,
   2,
   3,
   4
  ],
  "conditions": [
   "real",
   "mismatch"
  ],
  "mismatch_seed": 42,
  "input_route": "single_face",
  "geometry_sha256": "2bc76dd60be233ee6072ba5b2049721899c5febcd953ec49bff1dcc2f2c72383",
  "max_lost_share": 0.05,
  "alpha": 0.05,
  "family": "the five panel models; a model without complete Stage A cells enters Holm at p = 1, so a pass, once shown, stands when more models complete (Holm-adjusted p values can only fall as p = 1 entries are replaced)",
  "rule": "Holm p below alpha and the actor-bootstrap interval's lower end above 0 (A1's rule)"
 },
 "stage_b": {
  "manifests": [
   "a4",
   "a9"
  ],
  "readouts": [
   "mcq",
   "image_free"
  ],
  "sets": {
   "a4": [
    "main",
    "replicate"
   ],
   "a9": [
    "main",
    "all_identities",
    "frame_max",
    "replicate"
   ]
  },
  "left_out": "A4's blind readouts (its secondary route, outside every decision), and A4's one_au, neutral and scale sets, which feed only A4's descriptive direct-effect and scale summaries; A10 analyses neither. The frozen planners run on the manifest rows of the listed sets",
  "required_gates": [
   "stage_a",
   "v1_detector",
   "v2_image_dependence",
   "v3_config_carries",
   "v4_domain",
   "clips_kept"
  ],
  "not_required": [
   "rq0",
   "g2_g4"
  ],
  "family": "per dataset, the five panel models; a model without complete Stage B cells enters Holm at p = 1. Every model with complete cells is analysed; Stage A enters as a gate",
  "statistic": "residual",
  "a9_design": "as A9's recovery chose"
 },
 "wordings": {
  "models": [
   "qwen3vl",
   "gemma4",
   "molmo2"
  ],
  "frozen_lines": [
   "You are performing a {n}-alternative forced-choice mental state recognition task.",
   "Analyze video frames only. Choose exactly one label."
  ],
  "W1": "Which of the options below best describes what the person in this image is feeling? Choose exactly one option.",
  "W2": "Look at this person's face. Pick the one label that best matches their state of mind.",
  "family": "Holm across the three models within a wording",
  "reported": "delta, its actor-bootstrap interval, the sign-flip p before and after Holm, and the locked A3 values",
  "robust": "every model that passed A3 passes under both wordings"
 },
 "prototypes": {
  "source": "research/scripts/human_au_effects.py CLASSIC",
  "aus": {
   "anger": [
    "AU04",
    "AU05",
    "AU07",
    "AU23"
   ],
   "disgust": [
    "AU09",
    "AU10",
    "AU15",
    "AU16"
   ],
   "fear": [
    "AU01",
    "AU02",
    "AU04",
    "AU05",
    "AU20",
    "AU26"
   ],
   "happy": [
    "AU06",
    "AU12"
   ],
   "sadness": [
    "AU01",
    "AU04",
    "AU15"
   ],
   "surprise": [
    "AU01",
    "AU02",
    "AU05",
    "AU26"
   ]
  },
  "amplitude": 1.0,
  "laterality": "both sides of a lateral family",
  "identities": [
   [
    "female_a",
    0
   ],
   [
    "female_b",
    0
   ],
   [
    "male_a",
    0
   ],
   [
    "male_b",
    0
   ],
   [
    "ea_female",
    0
   ],
   [
    "ea_female",
    1
   ],
   [
    "ea_male",
    0
   ],
   [
    "ea_male",
    1
   ]
  ],
  "neutral": true,
  "dropped_aus": [],
  "task": "basic",
  "label_of": {
   "anger": "Anger",
   "disgust": "Disgust",
   "fear": "Fear",
   "happy": "Happy",
   "sadness": "Sadness",
   "surprise": "Surprise"
  },
  "rule": {
   "alpha": 0.05,
   "chance_denominator": 7,
   "min_prototypes": 4,
   "min_identities": 5
  },
  "models": [
   "gemma4",
   "qwen3vl",
   "molmo2",
   "panel",
   "classifier"
  ],
  "family": "the eight vision-language models (three locked, five panel); a model without complete prototype cells enters Holm at p = 1; the classifier is an anchor, reported apart and unadjusted",
  "render": "A4's renderer and settings on one thread, as A4's render jobs, into one tar",
  "renders_sha256": "92bbbfde0813cbd691560556edfb3ec53591459781ad9b268d547d408bae4dbb",
  "a4_twins": "the renders whose stim_id is also in A4's manifest (the six A4 identities' neutral faces) must equal A4's renders pixel for pixel, or the renders are not used"
 },
 "classifier": {
  "name": "LibreFace 0.2.0 facial expression recognition (AffectNet, eight classes)",
  "package": "libreface==0.2.0",
  "wheel_sha256": "96db24e02b574a20492ae4ec74f365bd200f0aee4f7f94ccf9585b482b997a90",
  "weights": "Facial_Expression_Recognition/weights/repvgg.pt",
  "weights_drive_id": "1yPBUjPhkwcIkRLt47-JJRLRD7rCwPIVU",
  "weights_sha256": "bcf48160b13b881ea9a7a67080b2d0177b1ce0a1ea4845ca74c24eeb728e6b2d",
  "classes": [
   "Neutral",
   "Happiness",
   "Sadness",
   "Surprise",
   "Fear",
   "Disgust",
   "Anger",
   "Contempt"
  ],
  "to_option": {
   "Anger": "Anger",
   "Disgust": "Disgust",
   "Fear": "Fear",
   "Happiness": "Happy",
   "Sadness": "Sadness",
   "Surprise": "Surprise",
   "Neutral": "None of the above",
   "Contempt": "None of the above"
  },
  "probabilities": "softmax over the eight classes of the head's scores before its final sigmoid, summed into the seven options",
  "sensitivity": "the hard choice: all mass on the option of the top class",
  "alignment": "research/scripts/extract_au_measures.LibreFace.align, as A4's V1 detector",
  "preprocess": "aligned face resized to 224 by 224, ToTensor, ImageNet normalisation, as LibreFace's solver_inference_image",
  "datasets": [
   "basic_WC",
   "basic_EA",
   "liu_WC"
  ],
  "max_lost_share": 0.05,
  "complete": "every planned render (A4's basic main stimuli, A9's main and all_identities stimuli, the prototypes) has a row; a render is lost only where no face is found"
 },
 "cross_model": {
  "min_models": 6,
  "bootstrap_draws": 10000,
  "cea": [
   "basic_WC",
   "basic_EA"
  ],
  "statistic": "Spearman correlation across models, percentile bootstrap over models",
  "answer_measures": [
   "accuracy_real",
   "delta_real_minus_mismatch",
   "rho_ptarget_human",
   "r_p_acted_label",
   "mean_js_divergence_bits",
   "modal_agreement",
   "error_consistency",
   "crop_residual_pattern_score"
  ]
 }
}
```
