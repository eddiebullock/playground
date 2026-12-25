# Improving the ICML 2027 submission: evaluation and working prompt

**Written:** 2026-12-25, after A10 was analysed and merged (PR #138, main at `71a2a664`), at the author's request: "evaluate the study so far and its likelihood of acceptance then please construct a comprehensive prompt on if and how the study should be improved in order to increase likelihood of submission acceptance and implement it. work on this independantly".

**Branch:** `icml2027-review`, from `origin/main` at `71a2a664`.

Part 1 is the evaluation. Part 2 is the prompt, written so that an implementer with no other context can carry it out. Part 3 records what was done and is updated as work lands.

---

## Part 1. Evaluation as it stands (2026-12-25)

### 1.1 How it was evaluated

Three independent reviewer-style reads of the built PDF (main text ends on page 8; Impact Statement opens page 9), each by a fresh agent given only the PDF, the sources and the repository, with no earlier review and no conclusion of the implementer's. Each read from a different background: ML evaluation and benchmarks; computational cognitive science and face perception; statistics, causal inference and theory. Each was asked for an ICML review, an acceptance probability, ranked changes with feasibility, and errors found. The implementer checked their factual claims against the repository before writing Part 2 (Section 1.4).

### 1.2 Scores

| Reviewer | Soundness | Presentation | Significance | Originality | Overall (1 to 6) | Confidence | P(accept) |
|---|---|---|---|---|---|---|---|
| ML evaluation | 3 | 2 | 2 | 3 | 3, weak reject (borderline) | 4 | about 20% |
| Face perception | 3 | 2 | 2 | 3 | 3, weak reject | 4 | about 18% |
| Statistics and theory | 3 | 2 | 2 | 3 | 3, weak reject | 4 | about 20% |

The two internal reviews before A10 (13 and 22 December, PLAN 9.1 and 9.3) also gave 3. A10 answered what they asked for (a positive control, a classifier anchor, eight models), but its results opened new questions, so the score has not moved.

**The implementer's own estimate:** 15 to 20% as it stands. The ICML acceptance rate is about 26%; a paper whose three reviews sit at 3 with presentation at 2 is usually rejected, often at the first stage.

### 1.3 What drives the score, in the order the reviewers weighted it

1. **Stage 3's stimuli are not shown to carry the categories for the systems tested.** People saw 1.25 s animations from the generative face grammar; models see static FACSHuman renders at the apex. A detector confirms 4 of 25 AU families; no person rated the renders. The positive control (A10.6) failed for every VLM: none read anger or fear. The classifier anchor (A10.7) reads more prototypes than any VLM (36 of 48) yet has lower residual CEA (0.15 to 0.36), which nobody can yet explain. The prompt tells models to "Analyze video frames only" on still images.
2. **The cross-model evidence is in tension with the framing, and the text reports it selectively.** Across eight models (A10.3), own-face accuracy and modal agreement (rho 0.86), error consistency (0.79) and JS divergence (-0.79) all track basic WC residual CEA; only the Stage 2 pattern score does not (-0.10). The main text cites accuracy alone, in the limitations. The two-model "reversal" differs in stimuli, labels, cues, targets and readouts. Reviewers ask what Stage 3 tells a practitioner that accuracy does not.
3. **"Aligned for basic emotions" is broader than the evidence.** By one reviewer's calculation, Gemma 4's alignment comes from the happiness, surprise and sadness rows. Anger, disgust and fear contribute about nothing, and Gemma puts 0.001 to 0.004 mean probability on fear and disgust.
4. **The decision rule is lenient and the intervals leave out the human side.**
   - The rule is asymmetric: Aligned needs a point estimate of at least 0.30 and a lower end above 0, while Not aligned needs the corrected upper end below 0.30.
   - The bound has no external source.
   - The preregistered intervals are conditional on the human matrix; resampling observers widens them 1.6 to 4.9 times.
   - Two panel models flip between two Western samples: Qwen3-VL-2B is Not aligned at 0.149 on basic WC and Aligned at 0.400 on the second sample; Pixtral-12B goes from 0.266 to 0.451.
   - Some preregistered sensitivity analyses are missing from the paper: the 0.75x and 1.25x amplitude sets, the direct one-AU contrast, and the reading without the abstain row. One of them bears on the fragile conversational EA outcome (Gemma 4: 0.170 at 0.75x, 0.297 at 1x, 0.364 at 1.25x on the same configurations).
5. **The theory is elementary and partly disconnected from the results.**
   - Proposition 1 is a positivity failure, Proposition 2 a Rayleigh-quotient bound, Proposition 3 omitted-variable bias.
   - Proposition 2 is for dose interventions under P, not Stage 3's set-to interventions under Q, and it does not bound residual CEA from below.
   - The text says randomisation identifies cue effects because it pushes the cue covariance towards the identity. But Stage 2's family design has a higher lambda_min (0.55 to 0.66) than the randomised design (0.44 to 0.47): the real case is positivity and unmeasured cues.
6. **Presentation.**
   - The main text is written in the project's internal vocabulary (A1 to A10, E1 to E15, V1 to V4, deviation 7, "locked").
   - The abstract is about 280 words of qualified numbers.
   - The only data figure shows two of eight models.
   - The artefact for a Datasets, Evaluations and Benchmarks paper is unclear.
7. **Scope.** Only small open models went through Stage 3; one laboratory supplied the human data; two models were eligible for the confirmatory Stage 3; Stages 1 and 2 never separated the models.

What the reviewers credited, and what must be kept:
- the idea of using public randomised reverse-correlation data as an interventional human target;
- the rigour: freezes, recovery checks, a rule that can say Not aligned, deviations disclosed against the authors' interest;
- residual CEA justified by raw CEA's demonstrated failure;
- honest anchors;
- Stage 1 as a cheap, transferable validity check.

### 1.4 Reviewer claims checked by the implementer

- **Confirmed: stale appendix text.** The appendix "Limits" paragraph (Stage 3 details) still says "no prototype configuration has yet been rendered as a positive control", although A10.6 is reported.
- **Confirmed: some effect matrices are numerically zero.**
  - Qwen3-VL-8B's conversational matrices have Frobenius norm 0.0002 (WC) and 0.0015 (EA), with mean probability 1.00 on "None of the above".
  - Qwen3-VL-4B's are 0.0000 on both conversational datasets.
  - Their residual CEAs (-0.216 and 0.063 for the 8B, 0.195 and 0.054 for the 4B) are cosines of numerical noise. Every one of these outcomes is Inconclusive through the V4 gate, so no decision is affected, but the printed values mean nothing.
- **Confirmed: missing sensitivity analyses.** PREREG_A4_DRAFT.md, "Sensitivity", lists these analyses:
  - without AU22 and AU27;
  - without the abstain row;
  - flagged and confirmed families apart;
  - amplitudes at 0.75x and 1.25x;
  - the direct contrast by dose.

  The paper reports only the family subsets. The others exist in `results/a4/summary.json` (`sensitivities`, `models.*.scale`, `direct_cfa`, `direct_cfa_residual`, `direct_dose`).
- **Confirmed: Gemma 4 E4B's mean probabilities** on the basic WC renders are 0.001 for fear and 0.002 for disgust.
- **Confirmed: Qwen3-VL-8B passed V4 on basic EA with mean probability 0.892 on the abstain option, against a limit of 0.90.**
- **Confirmed: the renders are 768 by 768, with the face about 350 by 500 pixels.** So the face is not small in the image, and cropping is unlikely to be the fix.
- **Confirmed: Gemma 4 31B and Qwen3-VL-32B weights are on the cluster** (from A3 and A8).
- **Disclosure.** The face-perception reviewer computed Gemma 4's emotion-row contributions on the A4 and A9 datasets before any decomposition analysis was defined. Any analysis of that kind defined after this point must say so (Part 2, E16).

### 1.5 Should the study be improved before submission?

Yes, and the improvements are mostly cheap.
- Of the seven drivers, the second to sixth, and part of the first, can be answered by text, by reporting locked numbers, by exploratory analyses of outputs already on the Mac, and by GPU probes of a few hours.
- All three reviewers said the text, figure and analysis changes in their own lists would bring them to 4, weak accept. One said a passing positive control, or Stage 3 on a larger model with consistent results, could reach 4.5 to 5.
- The ceiling is set by what four weeks cannot change: static renders without human ratings, one laboratory, small models.

The implementer's estimate after the work below: about 30 to 40%.

Alternatives considered:
- **Wait for NeurIPS 2027.** Its Datasets and Benchmarks track fits the paper well. The author chose ICML, and an ICML submission yields reviews before the NeurIPS deadline, so ICML stays first. The improvements carry over unchanged.
- **Submit as it stands.** About 15 to 20%, with known, fixable errors in the text. Not recommended.

---

## Part 2. The prompt

> You are improving an ICML 2027 submission, "Beyond Matching Answers: Testing Whether Vision-Language Models Use Facial Cues as People Do", in `bullpy/mr_eu_open_llm` (sources in `research/paper/icml2027/latex/`, built by `build.sh`). The deadline is 22 January 2027 (abstract 14 January). Your goal is to raise the paper's chance of acceptance by answering, in order of value per unit of effort, the weaknesses in Part 1, without touching anything frozen and without overstating anything. Work independently; ask the author only for what only the author can give (Section 2.9).

### 2.1 Rules (they carry over from the whole project and are not negotiable)

- **Frozen material.** No frozen design, threshold, rule, family, verdict or locked number changes. Frozen files are never edited; frozen functions are imported and checked against their pins.
- **Exploratory analyses.** Every new analysis is exploratory. It is defined in `research/DECISIONS.md` before it runs, with:
  - what prompted it;
  - what was known when it was defined;
  - its inputs, stop checks, outputs and reading.

  It is labelled exploratory wherever it appears, and gets a decisions-table row in `research/paper/v2/supplementary_table_decisions.md`. If any part of it was looked at before the definition, the entry says so.
- **Traceability.** Every number in the paper traces to `research/RESULTS_REGISTRY.md` or to an output file named in DECISIONS, through a generated macro or table and a `% REG` comment. Outputs are pinned in `scripts/reproduce.py`, and tests tie the text to the outputs.
- **Data.** Cells, weights and renders stay off git; only summaries and hashes are committed.
- **Cluster.** Nothing runs on CSD3 without the author's open connection. Output is redacted on the cluster (`csd3.sh` helper). No account name is written anywhere. The author's own jobs, and `intr` while the author's job holds it, are never touched.
- **Resources.** Free resources only: no paid API, no paid GPU, no closed model, no new human data.
- **Git.** Commit by explicit path only. Never commit `notes/notes.txt`, `.wrangler/` or the `~...@...` folder. No emojis anywhere. Commit messages end with the co-author line.
- **Page limit.** The main text ends on page 8. Check with `swift pagetext.swift <pdf> 9 120` (page 9 starts with "Impact Statement").
- **Interpreter.** Analyses run under `/opt/anaconda3/bin/python3` with single-threaded BLAS; the paper builds with the study environment's interpreter.

### 2.2 WP1. Corrections (text only; first, because a reviewer who finds one error distrusts the rest)

1. **Positive-control sentence.** Appendix, Stage 3 details, "Limits": replace "no prototype configuration has yet been rendered as a positive control" with what A10.6 found.
2. **Recommendation (iv) and the abstract's last clause.**
   - E5 (single option orders) now lives only in the appendix. Cite its table, or restore one main-text clause with its numbers.
   - The abstract may say that a single option order can move a cue-level statistic across the bound only as "would have".
3. **Table 1 caption.** "Every model is face dependent on both inputs" becomes: the three models on both inputs, the two larger models on the crop only.
4. **Appendix F's amendment table.** Add A10: frozen 2026-12-22, with every A1 to A9 result and E1 to E15 known. Its positive control and classifier were added after E8 and E11.
5. **Deviations that bear on confirmatory readings.** Reconcile the count in "Two bear on confirmatory readings" (Section 4) with Appendix F's list. Name what each touches.
6. **The E13 sentence.** Drop "points to the human targets rather than the avatars". Say it is consistent with that, but not resolved by the reading fixed in advance.
7. **The estimand in the abstract.** "the accuracy the face carries" becomes "the accuracy lost when the face is swapped".
8. **Qwen3-VL's second sample.** Reword "related to people's above chance (Holm P=0.037) ... Not aligned" so that it does not read as a contradiction: related above chance, but below the bound.
9. **"Peak".** Define it once: each configuration rendered at its apex, each AU at its sampled amplitude.
10. **Proposition 2's scope.** It is for dose interventions under P, linear observers and mean squared output difference. It does not carry to Stage 3's set-to interventions under Q, and it gives no lower bound on residual CEA. Qualify the abstract and Section 3 to match.
11. **Why randomisation identifies.** Replace "Randomisation pushes the cue covariance towards a multiple of the identity, which is why it identifies cue effects" with the positivity and unmeasured-cue reasons. State that merging cues raises lambda_min only by giving up resolution.
12. **Degenerate matrices.** Mark every residual CEA from a numerically zero effect matrix as undefined, in the figure, the tables and the text. Use the rule fixed in E16. The locked outcome, Inconclusive, stands.
13. **Gate margins.** State the V4 margin where it is thin: Qwen3-VL-8B on basic EA, 0.892 against 0.90.
14. **Prompt wording.** State in the limitations and Appendix K that the frozen prompt says "Analyze video frames only" for still crops and renders. Point to E19.
15. **Qwen3-VL's natural-clip lead.** "Qwen3-VL, which led on the natural-clip pattern score" overstates a lead of 0.006. Reword.
16. **Closed models.** Limitations: "closed models can run Stage 1 only" becomes a cost statement. Stage 3 as frozen needs exact probabilities and white-box gates; sampled answers and behavioural gates could stand in, at higher cost.
17. **Ambiguous counts.** Fix "closer than the classifier's on two of three datasets", and the switch from four to five datasets in the same passage.
18. **Eligible-model counts.** Reconcile "one of two eligible models" (Discussion) with "three of five" (abstract): two different populations and rules. Name both.
19. **Figure 1, Stage 3 box.** "Rules out: unmeasured and correlated cues" becomes "within each stimulus set".

Done when: each item is fixed in the source, the PDF builds, and the page check passes.

### 2.3 WP2. Report every preregistered sensitivity analysis (locked numbers; no new analysis)

From `results/a4/summary.json` (and `results/a9/summary.json` where present), for both locked models and every dataset, report each sensitivity analysis PREREG_A4's "Sensitivity" section lists, on residual CEA:
- without AU22 and AU27;
- without the abstain row;
- flagged and confirmed families (already in the paper);
- amplitudes 0.75x and 1.25x against 1x on the same configurations;
- the direct contrast, by dose.

How:
- A generated appendix table, from `make_icml_tables.py`, with registry rows and a test against the summary.
- One main-text sentence. It names the outcome the amplitude analysis puts most at risk (Gemma 4, conversational EA: below the bound at 0.75x), and says which outcomes hold under every sensitivity analysis.

Done when: the table and the sentence are generated from the summary, and a test fails if either drifts.

### 2.4 WP3. E16, what the alignment rests on (exploratory; CPU; defined in DECISIONS first)

Residual CEA is a sum over cells, so it splits exactly into emotion rows and into AU columns. Inputs: every Stage 3 matrix that exists, namely
- Gemma 4 E4B and Qwen3-VL-8B (A4 and A9);
- Molmo2 (A10.1);
- the five panel models (A10.2);
- the classifier (A10.7, soft readout);
- the prototype matrix (E11).

Each is set against its dataset's human matrix. Report:
- **(a)** each emotion row's contribution to residual CEA (the contributions sum to it) and each row's own cosine;
- **(b)** the same by AU family, and by face region, with the regions fixed in the entry before running;
- **(c)** the mean probability per option over the main stimuli, for every model;
- **(d)** residual CEA on the rows of the emotions each system read in A10.6 against the rows it did not. The common profile is taken from the full matrix, as the preregistered subsets do;
- **(e)** the degenerate-matrix rule: a matrix whose Frobenius norm is below a limit fixed in the entry has an undefined residual CEA.

Reading, fixed in the entry: descriptive, with the phrase the paper uses decided by stated cuts. For example, "rests on happiness, surprise and sadness" only if those rows give at least a fixed share of an Aligned outcome.

Also answer the classifier question: which rows make the classifier's residual CEA lower than Gemma 4's, and whether the abstain or "other" row drives it.

Done when:
- the script, its tests and its output (`research/reproduction/icml_e16_decomposition.json`) exist;
- the stop checks pass (every rebuilt matrix gives its locked residual CEA to within 1e-9, and the contributions sum to the total);
- the registry and pins are updated.

### 2.5 WP4. E17, how firm each decision is (exploratory; CPU; defined in DECISIONS first)

For every model and dataset with a Stage 3 outcome (locked, A10.1 and A10.2):
- **(a) A strict reading:** Aligned only if the stimulus-bootstrap lower end is at least 0.30. This is arithmetic on locked intervals.
- **(b) Intervals that resample observers as well as stimuli,** for the panel models and Molmo2 on A4's four datasets, by E14's method and code. E14 already covers the two locked models.
- **(c) Leave-one-identity-out:** the range of residual CEA when each synthetic identity's stimuli are left out in turn.
- **(d) The two Western targets:** each model's residual CEA against the second sample minus against basic WC. Set beside it each human target's residual CEA with the prototype matrix, to describe why Qwen3-VL-2B and Pixtral-12B flip.

Reading: descriptive. The paper reports, in one sentence each:
- how many Aligned outcomes survive the strict reading and the joint interval;
- what explains the flips.

Done when: the output `research/reproduction/icml_e17_firmness.json`, tests, registry rows and pins exist.

### 2.6 WP5. E18, estimator robustness (exploratory; CPU; second priority)

For the two locked models and the panel, on A4's basic datasets:
- residual CEA under a grid of ridge strengths (0.25x, 0.5x, 2x and 4x the human ridge strength);
- residual CEA under a design-based estimator (least squares on the randomised AU codes).

Reading: descriptive. The paper says whether any decision-relevant value crosses the bound. Drop this package if WP1 to WP4 and WP6 are not done by 5 January.

### 2.7 WP6. E19, are the renders readable, and does the wording matter? (exploratory; GPU, a few hours; defined in DECISIONS first)

Using A10.6's 56 prototype renders, its scoring and its rule:
- **(a)** Gemma 4 31B and Qwen3-VL-32B under the frozen wording;
- **(b)** all eight VLMs and the two larger models under wordings W1 and W2, A10.5's two instructions, which drop "Analyze video frames only".

Report, per model and wording:
- accuracy;
- emotions read;
- the abstain share on the neutral render.

Reading, fixed in the entry: descriptive. It separates "the renders are unreadable" from "these models are weak" and from "the wording suppresses answers".

- The runner reuses A10's scoring functions from an exploratory script. `scripts/a10_*.py` is never edited.
- Jobs use the ordinary GPU queue, never `intr` while the author's job holds it.
- Weights are already on the cluster.

Done when: the cells are pulled (with sha256 checked), the analysis has run once, the summary is pinned, and the registry is updated.

### 2.8 WP7. The paper rewrite (after WP1 to WP4; WP6 if it lands)

1. **The claim, made to match the data.**
   - Answer agreement cannot establish cue use in principle (Section 3).
   - Across eight open VLMs, answer-level accuracy and agreement ranked models much as cue alignment did, but the natural-item cue analysis, the usual way to ask about cue use without intervention, did not, and it passed a model at chance.
   - Randomised cues give three things answer metrics cannot:
     - an absolute, anchored and falsifiable statement;
     - a diagnosis of which cues and categories are shared (E16);
     - per-model decisions with stated firmness (E17).

   Report every A10.3 correlation, not accuracy alone.
2. **Abstract.**
   - About 200 words.
   - No internal codes.
   - Three findings, each with its scope.
   - The artefact named.
3. **Main-text figure.**
   - Replace the two-model figure with every model on every dataset: residual CEA with intervals, and the outcome marked (preregistered or A10, with gate failures shown).
   - Mark undefined values.
   - Show the observer quartiles as bands and the prototype and classifier values as lines.
   - Generate it with `make_icml_figures.py`, with a test.
4. **Results.** One paragraph per stage, in plain words:
   - Stage 3 gets the E16 finding (which emotions and AUs carry alignment) and the E17 firmness sentence.
   - The A10.6 and E19 readability findings sit beside the anchors.
5. **Internal codes.**
   - Remove A1 to A10, E1 to E19, V1 to V4, G2 to G4 and deviation numbers from the main text, and describe each in words.
   - The appendix gets one map from descriptions to codes, so that every claim still traces.
6. **Theory.**
   - Present the propositions as formalisations of known principles (positivity or overlap, collinearity, omitted-variable bias), with citations.
   - State their scope (WP1 items 10 and 11).
   - Keep Proposition 3 in the appendix.
7. **Stage 2.**
   - Present it as the usual natural-item analysis and why it falls short.
   - Keep its preregistered status.
8. **Release.**
   - Say in one or two sentences how to run the protocol on a new model: inputs, one command, about how many GPU-hours, outputs.
   - Name what is released.
9. **Limitations.** Cover in this order:
   - stimuli: static renders, the failed positive control, the wording;
   - scope;
   - the rule's leniency and the conditional intervals;
   - one laboratory.

Done when:
- the PDF builds and passes the page check;
- every number has its `% REG` comment and a test;
- a fresh independent reviewer, given only the PDF, sources and repository, scores the revised draft. Record the score in Part 3.

### 2.9 What needs the author

- **Releasing the render set.** It would make the paper a usable benchmark. The repository rule and DECISIONS row 117 keep renders out except three in one figure. MakeHuman's exported models are CC0, but the decision is the author's.
- **Stretch WP8: Gemma 4 31B through Stage 3's basic-emotion datasets** (exploratory, about 60 to 100 GPU-hours on the ordinary queue). It is worth doing only if E19(a) shows the 31B model reads at least as many rendered prototype emotions as Gemma 4 E4B (three), and only if it can finish by 12 January. It competes with the author's own GPU work, so it starts only with the author's agreement.
- **Everything listed in PR #138's "Left to the author"**: OpenReview profiles, abstract registration, the fee, submission, the font check and the AI Disclosure sign-off.

### 2.10 Order and dates

| Dates | Work |
|---|---|
| 25 to 27 December | WP1, WP2; E16 and E17 defined in DECISIONS; E19 defined and submitted |
| 27 to 31 December | E16, E17 run and read; E19 analysed when complete |
| 1 to 5 January | E18 if time; WP7 rewrite |
| 6 to 10 January | Independent re-review; answer it; page and number checks |
| by 12 January | Branch pushed, PR opened; the author decides WP8 and the render release |
| 14 and 22 January | Abstract and submission (the author) |

---

## Part 3. What was done

(Written 2026-12-25, about 20:00 UTC; branch `icml2027-review`.)

### 3.1 Work packages

| Package | Status | Where |
|---|---|---|
| WP1 corrections | Done. Stale appendix "Limits" text replaced by the positive control; the five undefined matrices (Qwen3-VL-8B and -4B conversational, Molmo2's second sample) marked in every table and in Figure 3; Qwen3-VL-8B's V4 margin (0.892 against 0.90) stated; every A10.3 measure reported, not accuracy alone. | `main.tex`, `appendix.tex`, `make_icml_tables.py`, `make_a10_tables.py` |
| WP2 sensitivity analyses | Done. Amplitude 0.75x and 1.25x, the direct one-AU contrast and the reading without the abstain row are in Section 5.3 ("How firm each decision is") and the appendix, from the locked summary. | `macros_sensitivity`, Table 6 |
| WP3 E16 | Done (row 126). Nine of ten Aligned basic-emotion outcomes rest on happiness, surprise and sadness; anger, disgust and fear add almost nothing in eight of ten; five matrices undefined. | Section 5.3, Table 20 |
| WP4 E17 | Done (row 126), with the correction E17(c') (row 127, defined after E17 was read and before it ran). Ten of eleven Aligned outcomes pass the strict reading, five of seven the joint intervals, leaving one face out drops only Gemma 4 E2B on basic WC; five outcomes survive all three. | Section 5.3, Table 21 |
| WP5 E18 | Not done. Second priority in Part 2; set aside for E20, which answered a point the re-review weighted more. | - |
| WP6 E19 | Defined (row 125); ten jobs submitted on 2026-12-25, all still pending (Priority) at 18:30 UTC. The paper claims nothing from E19 until it lands: `\EnineteenSentence` is empty, and the table generator stops once the output exists, so the sentence must be written. | `icml_exploratory_e19_probe.py` |
| WP7 rewrite | Done. Abstract of about 200 words with no study codes; new contributions; Figure 3 shows all eight models on all five datasets with the human, observer, prototype and classifier references; Section 5 restructured around three findings; study codes moved to an appendix table (Appendix "Where Each Analysis Comes From"); the algorithm and the natural-item table moved to the appendix; theory framing tied to collinearity diagnostics and omitted-variable sensitivity (Belsley; Cinelli and Hazlett), Proposition 2's scope stated. | `main.tex`, `make_icml_figures.py` |
| E20 (added) | Defined (row 128) before it ran, after the re-review; run and reported. See 3.3. | Section 5.2, Table 22 |
| WP8 | Not started: the author's decision, after E19. | - |

Main text ends on page 8 (Impact Statement on page 9, as before); no overfull boxes or undefined references; full test suite 1362 passed, 42 skipped before E20, and the paper and E20 tests pass after it. E16, E17, E17(c') and E20 were each rerun to a scratch file and match their outputs in every field but the script hash.

### 3.2 Independent re-review (after WP1 to WP4 and WP7)

A fresh agent, given only the built PDF and the repository, scored the rewritten draft: soundness 3, presentation 2, significance 2, originality 3, overall 3 (weak reject), confidence 4, about 20%. It found eight factual problems, all verified and fixed:

1. "Five outcomes survive every check" included Qwen3-VL-2B on basic EA, which falls below 0.30 when a gender is left out. Now: five survive the strict, joint and leave-one-face-out checks, and Qwen3-VL-2B's falls below the bound when a gender is left out.
2. E1 "moving the other two by at most 0.043" now reads "changing the other two models' accuracy and delta by at most 0.043".
3. "Four of eight intervals include zero" holds for basic WC only; on basic EA every interval does. Both stated.
4. "The pattern score on the crop" is the residual pattern score. Fixed.
5. The second-sample shift (0.10 to 0.29) included Molmo2, whose second-sample matrix is undefined. Now 0.10 to 0.28 over the seven models with both matrices defined, with the observation that each second-sample configuration's response averages four faces.
6. "Models align almost only through the lower face" compared absolute contributions of matrices of different size. Replaced by shares without a label: the upper-face families carry -1 to 33% of each Aligned value, against 25% and 19% of people's.
7. Appendix M and the codes table claimed E19 outputs that do not exist. Removed until E19 lands.
8. Figure 1's "all eight models, delta 0.06 to 0.28" omitted the two larger models in Table 1. Now "all eight models, and two larger ones, 0.06 to 0.33".

Its substantive points, and what was done:
- **The domain gate confounds the cross-model link with accuracy.** Verified: the four least accurate models are exactly the four that failed V4 on basic WC. Stated in Section 5.2.
- **Stage 2's failure is not collinearity** (its lambda_min is 0.55 to 0.66). Stated, and recommendation (ii) now calls lambda_min necessary, not sufficient.
- **The classifier reads surprise yet has a flat surprise row.** Stated: reading a full prototype and following people's effects of randomised AUs are different abilities.
- **Within one stimulus set, does the natural-item analysis diverge from CEA?** E20 (3.3).

### 3.3 E20, and what it changes

On the Stage 3 renders and the same observers, E20 keeps the quarter of configurations closest to a textbook prototype, measures either every AU or only Stage 2's eight, and compares the models' ranking with residual CEA's, against 500 random quarters.

- Co-occurrence rose only a little (lambda_min 0.33 and 0.38 over the renders, against 0.054 for single cues on natural clips), because few random configurations resemble a prototype.
- With only Stage 2's AUs measured, the ranking held (rho 0.74 within the random range on basic WC; 0.60, above it, on basic EA), and Molmo2 was last. With every AU, it held (0.90, 0.98).
- On the full randomised design, measuring only Stage 2's AUs ranked the models on basic WC (0.93) but not on basic EA (-0.05).

By reading 5, fixed before the run, the paper now says that unmeasured, correlated cues could produce Stage 2's dissociation but did not on the renders at the co-occurrence reachable there, so the dissociation also involves the stimuli, the targets or the input. This replaces the earlier sentence that the failure "is what unmeasured, correlated cues would produce". It weakens the mechanism the draft implied, and a reviewer who asked the question will see it answered.

### 3.3b Final independent review (after E20)

A fresh agent read the finished PDF and checked 65 main-text claims against the repository: 49 correct, 16 wrong, overstated or unsupported, almost all in what the text said the numbers show rather than in the numbers. Scores: soundness 2, presentation 2, significance 2, originality 3, overall 3 (weak reject), confidence 4, about 15%. Fixed in the text after it:

- The cross-model claim now carries its intervals, is labelled descriptive, and names the crop residual score and its borrowed cue tables; Figure 1 and the abstract no longer present the preregistered composite score and the exploratory crop score as one.
- E20 in Section 5.2 now reports how little co-occurrence the renders allow (none on basic EA) and that measuring only Stage 2's AUs breaks the basic EA ranking with every cue randomised; reading 5's "must involve the stimuli, targets or input" is not drawn (DECISIONS row 128, note after the run).
- "Aligned for basic emotions in four models" is now "on at least one basic-emotion dataset"; "about as close as textbook prototypes" is now "from below the prototype matrix to about its level".
- Abstention is stated: Gemma 4 E4B puts .72 to .75 of its probability on "None of the above" on the first-sample basic renders, the others .41 to .98, Molmo2 .998.
- The undefined criterion (norm below 0.01) is stated, with Molmo2's near-threshold basic matrices; the signal sentence notes that those matrices' movement is negligible.
- Smaller fixes: P bound 0.015; the recovery count notes the two withdrawn checks; the detector gate described as what it checks; upper-face shares limited to basic-emotion outcomes; the release sentence; the coding claim narrowed; the AI disclosure states reading levels; panel checkpoints and revisions in Appendix L; E19 marked as not yet run; the Algorithm caption leftover; the merge rule in Table 22; the Stage A partner description; the toolkit README's proposition numbers.
- To keep the main text within eight pages, the supporting tests became one paragraph, and the answer-level delivery comparison and the Discussion's restatement of outcomes left the main text (both remain in the appendix or the introduction).

Not done at the time, and the most useful next analyses (each would need a DECISIONS entry before it runs; all four were then run as E21 to E24, 3.3c): residual CEA on probabilities renormalised over the emotion options, so abstention cannot drive it; the cross-model correlations with abstention partialled out and without Molmo2, with a paired test of the difference between the two correlations; the second sample subsampled to one face per configuration, to test the averaging explanation of its uplift; and AUs detected on the crop itself for the crop pattern score.

### 3.3c E21 to E24: the four analyses the final review named (after PR #143)

The author asked for all four. Each was defined in DECISIONS (row 129) with its readings, then scripted, tested and committed before it ran. Each output was rerun byte-identical and pinned. What the fixed readings gave:

- **E21, residual CEA without the abstain option.**
  - Method: each render's probabilities are renormalised over the named options, and the human matrix is refitted on the trials where the observer chose a named label.
  - 8 of 11 Aligned outcomes stay at or above 0.30. Gemma 4 E4B's basic WC (0.386 to 0.281), Gemma 4 E2B's basic WC (0.322 to 0.299) and Qwen3-VL-2B's second sample (0.400 to 0.275) fall below. Renormalising inside the estimator instead keeps 10 of 11.
  - On basic WC the values compress to 0.10 to 0.34 and the ranking reverses (rho -0.19 with the locked values); Molmo2 goes from -0.09 to 0.31. Accuracy no longer tracks residual CEA there (rho -0.10), though it still does on basic EA (0.79, 0.28 to 1.00).
  - All four models with an Aligned basic-emotion outcome stay above 0.30 on basic EA under both versions.
- **E22, the cross-model link.**
  - On basic WC the link with accuracy cannot be told from zero without Molmo2 (0.79, -0.07 to 1.00) or with each model's abstention on the renders partialled out (0.78, -0.05 to 1.00).
  - The paired difference with the crop pattern score is 0.95 (-0.11 to 1.77; bootstrap P 0.042). Williams's t gives P 0.034, so the two tests disagree, and the paper says so.
- **E23, one face per configuration (A9's design A).** The second-sample uplift is unchanged (median 0.19 against 0.19), so averaging four faces does not explain it. The draft's "perhaps because" was withdrawn. All four second-sample Aligned outcomes stay at 0.41 to 0.50.
- **E24, the crop pattern score with the crop frame's own AUs** (per-frame LibreFace and OpenFace 3.0 output, pulled once from CSD3). It still does not track Stage 3 (rho 0.02, -0.85 to 0.84), and Molmo2 still passes (0.25, P 0.024).

What changed in the paper:
- **The abstract:** the link with accuracy holds "but not once abstention or the least accurate model was set aside"; the four models' alignment is "above the bound also without abstention".
- **Section 5.2:** the link "rests partly on abstention and on Molmo2", and E24 is added.
- **Section 5.3:** E21 in the firmness paragraph, and E23 in place of the averaging guess.
- **Recommendations:** (iii) now says to report residual CEA with and without the abstain option.
- **Appendix:** Tables 23 to 26 and a paragraph for each analysis.
- **To keep eight pages:** the supporting tests are now one sentence, the amplitude series and two cross-model correlations moved to the appendix, and the E20 and Discussion sentences were tightened.

### 3.4 What the work could not change

- **Stimuli.** Static renders at the apex, no human rating, a detector confirming 4 of 25 families, and a positive control in which no VLM read anger or fear. E19 asks whether larger models or other wordings read them; until it lands, negative Stage 3 outcomes stay hedged.
- **Scope.** Small open models; two models eligible under the preregistered gates; one laboratory's human data.
- **The bound.** 0.30 has no external source. It is anchored (individual observers, the prototype matrix, the classifier), and E8 and E17 show which outcomes depend on it, but it stays a choice.
- **Significance.** Across eight models, accuracy tracks residual CEA (rho 0.86). The paper's answer, that CEA says which cues are shared and how closely (E16), is a fair one, but a reviewer may still ask what Stage 3 adds for ranking models.

### 3.5 Estimate

The three first reviews and the re-review each scored 3 (about 20%). The final review also scored 3, at about 15%, before its corrections were applied.

The fixes since the re-review are corrections and five new analyses (E20 to E24), not changes to the structural limits in 3.4. E21 to E24 answer every robustness question the reviews left open, but two of their answers weaken claims:
- the cross-model link with accuracy rests partly on abstention and on Molmo2;
- on basic WC, the ranking of models by residual CEA depends on abstention.

Two effects pull in opposite directions:
- the paper is more defensible, because nothing a reviewer asked for is untested;
- its cross-model story is thinner.

That the link with accuracy is fragile also answers part of 3.4's significance worry: residual CEA is not a proxy for accuracy. The implementer's estimate stays at about 20 to 30%, below the 30 to 40% hoped for in 1.5. What could still move it:
- E19 showing that a larger model reads the renders (and, with the author's agreement, WP8 putting that model through Stage 3);
- releasing the render set as a benchmark.

### 3.6 What needs the author

- E19's results when the jobs run, then the WP8 decision.
- The render-set release (DECISIONS row 117).
- OpenReview profiles by 31 December; abstract, author list and reciprocal reviewer by 14 January; the fee; submission by 22 January; the pdflatex font check; the AI Disclosure sign-off.
