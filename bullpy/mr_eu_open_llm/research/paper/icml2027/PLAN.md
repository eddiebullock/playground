# Plan: an ICML 2027 version of the paper, and what to add before it goes

**Written:** 2026-12-13 (AEDT), at the author's request: "move this study on so that it is ready for submission ... consider the recommendations below ... think on this for longer and add/change suggestions as you see fit. then design a comprehensive plan of how to improve this study and implement it." The recommendations came from a separate chat that had seen only the results slide (`reports/primary_results_summary.pptx`, dated 20 November). Branch: `icml2027`, from `p1-pipeline` at `96cec9e`.

This plan sits beside `research/paper/v2/IMPACT_PLAN.md` (the Nature Human Behaviour version). Nothing here changes a frozen threshold, rule, family, verdict or locked number. New analyses are exploratory, defined in DECISIONS before they are run, and labelled exploratory wherever they appear.

---

## 0. The short version

1. **Venue.** ICML 2027 is real and close: abstract and author list by **14 January 2027**, full paper by **22 January 2027**, both 23:59 AoE (the paper deadline is 22:59 on 23 January, Sydney time). Eight pages plus unlimited appendix, double-blind, one contribution type per paper. A paper under review at ICML cannot be under review at a journal, so Nature Human Behaviour waits for the ICML outcome (first-stage rejections by 23 February, decisions on 3 May). Section 2.
2. **Framing.** For an ML audience the paper is an evaluation-methodology paper: a three-stage protocol for testing claims that a VLM reads faces as people do, with a non-identifiability theorem that says why the usual comparison fails, and open VLMs as the worked case. Contribution type: **Datasets, Evaluations and Benchmarks**. Section 3.
3. **The single most useful new experiment** is cheap and already preregistered: run **Molmo2 through the randomised-cue test (A4 and A9)** as A4's frozen descriptive model. Molmo2 is at chance on natural clips yet scores as human-aligned on the natural-clip pattern test (.543, level with Qwen3-VL's .549). Whatever the randomised test says about it, the paper's central claim gets a direct demonstration. About 30 A100-hours. Section 4, item A10.1.
4. **The most useful larger addition** is a model panel with size series (Qwen3-VL 2B, 4B, 8B, 32B; Gemma 4 E2B, E4B, 31B; a third family) through the face-swap test and the randomised-cue test, so that "answers and cues come apart" becomes a cross-model result rather than two models. It needs the cluster after the December shutdown and the author's go-ahead, and may not land before 22 January. The paper is written to stand without it. Section 4, A10.2.
5. **Seven exploratory analyses run now, on the Mac, from locked outputs** (Section 4, Tier 1): what a fixed-first design would have reported; human accuracy on the same items; a noise ceiling for answer agreement on the rendered faces; answer-level metrics against cue-level ones on the same models; cue alignment under each single option order; and, added later the same day, what reordering a clip's frames does to the answer (E6) and what face-swap delta the test could detect (E7).
6. **Three things in the pasted advice should not go into the paper** (Section 1): adding a closed frontier model (cost, consent and method all argue against it here), the claim that the models are "insensitive to how an expression unfolds over time" (the video contrasts were inconclusive, not null), and "explain the frame-order null" as a headline (there is no null).

---

## 1. The pasted advice, checked against the repository

### 1.1 What it got right

- The reframe toward a method for checking evaluations, with the identifiability result stated as a theorem near the front. The NHB reframe of 2026-11-21 already moved this way (`IMPACT_PLAN.md`); for ICML it goes further (Section 3).
- More models is the critique most likely to sink an ML submission. Agreed, with a different model list (Section 4).
- Define residual CEA and the RQ2 decision rule formally in the main text. Agreed.
- Release reusable code. Agreed; Section 4, Tier 1, item T6.
- Report human accuracy on the same 243 items. Agreed (IMPACT_PLAN step 14 also asked for it); exploratory analysis E2.
- Drop internal labels, open with a protocol figure, explain FACS briefly. Agreed.

### 1.2 Its inferences, verified

| Inference in the pasted text | What the repository shows |
|---|---|
| Randomised faces "made with something like the Glasgow Generative Face Grammar" | The **human** data are Glasgow GFG reverse-correlation data: Snoek et al. (two observer groups, basic and conversational) and Liu et al. 2022 Experiment II (second sample, same lab and generator). The **models** saw new static renders of the same AU configurations, made by this study's headless MakeHuman plus FACSHuman renderer at peak amplitude (`research/notes_au_render.md`), because the GFG stimuli are not public. Same AU recipes, not the same stimuli. |
| The .78 human reference | Residual CEA between the Western Caucasian and East Asian human effect matrices, basic emotions (.780; .732 for conversational signals). The A9 reference is Liu against Snoek basic WC, .690. Descriptive standards, not ceilings. |
| Residual CEA as "a cue-effect alignment score" | The cosine between the model's and the humans' matrices of cue effects (options by 25 AU families), after removing from each matrix its own mean profile across cues, so that it measures which action moves which label rather than a common shift. Human effects are G-computed from per-subject ridge logistic fits (do(AU = 1) minus do(AU = 0)); the model counts as one subject (`scripts/a4_analyse.py`). |
| Vision gates are "basic perception checks" | They are white-box checks on model internals: option independence (activations at image positions do not change with the option list), replay and cut (a full cut reproduces the image-free output), and token swap (swapping image tokens with a different-label clip has a monotonic effect of at least 1 nat, with a flip rate of at least .25). Molmo2 failed option independence at bfloat16 and token swap (flip rate 0). Supplementary Methods S2. |
| RQ2 predictions from published human studies | Yes: directional predictions from human studies on other stimuli, basic emotions only. The outcome is the **option-free judgement** (centred log-ratio of the acted emotion's family over a 106-word lexicon, read with no options shown), not accuracy. "Held" is the class Matches prediction: every gate passed, Westfall-Young step-down *P* < .05 in the predicted direction over actors, and the fill check. |
| Which contrasts held | Gemma 4: mouth mask on Happy (P1), brow mask on Angry (P5), mouth-minus-eye (P6), low- minus high-pass on Happy (P9) and on Sad (P10). Qwen3-VL: P1, eye mask on Sad (P4), P5, P6. At step-down *P* < .01: P1 and P6 on both, P10 on Gemma 4, P5 on Qwen3-VL. Under every sensitivity: P1 on both, P5 on Qwen3-VL. Supplementary Methods S8. |

### 1.3 What it got wrong or out of date

- **"Insensitive to how an expression unfolds over time, behaving as if a clip were a set of still frames."** Not supported. On the video route, every contrast was Inconclusive except one Opposes for Gemma 4 (shuffling raised the acted label, *P* = .024, not robust to the skewed null). Inconclusive is not null, several video contrasts cannot reach a null by design, Qwen3-VL's native video merges frame pairs so order within a pair is partly lost, and the one human shuffle study is itself mixed. Remove this sentence from any slide or abstract.
- **"Explain the frame-order null; probably your most quotable finding."** There is no null to explain. A descriptive look at how far shuffles move the judgement relative to a swapped face is possible from the A2 cells, but it belongs in an appendix at most.
- **The slide's A8 line is out of date.** A8 ended for this paper after Phase A (DECISIONS 2026-11-23, row 105). Both larger models passed the face-swap test on a single face: Qwen3-VL-32B delta .329, Gemma 4 31B .316 (Holm *P* = .00006 each). That is a size point for the face-swap result already in hand.
- **"Partly with human-like cues"** for both models. Only Gemma 4 showed aligned cue effects (basic emotions, both observer groups and the second sample). Qwen3-VL was inconclusive on the first sample and not aligned on these renders on the second.
- **"Recover a meaningful Molmo2 result."** It is already the paper's sharpest observation: Molmo2's accuracy is at chance and its natural-clip pattern score is .543, as high as Qwen3-VL's. What is missing is its randomised-cue result, which A4's frozen design allows (A10.1).
- **"Rerun the v1 prompt."** Not needed. A1's rotation 0 is the v1 layout exactly (target first on 243 of 243 items, same prompt), run with the fixed decoder, so the fixed-first number comes from locked data (E1). The v1 runs themselves were made with the faulty decoder and are excluded (Methods, Disclosure 2).

### 1.4 Advice not taken, and why

- **A closed frontier model (GPT, Gemini, Claude).** Not for this submission.
  1. Cost: the project spends nothing (GOALS rule 4), and paid APIs are out. Free tiers are rate-limited far below what the randomised test needs (about 90,000 scored cells per model for A4).
  2. Consent and licence: EU-Emotion clips show real actors. Sending them to a commercial service, whose free tier may keep and train on inputs, goes beyond the permission the collaborators gave for this study. The synthetic renders avoid that problem but not the next one.
  3. Method: the protocol scores exact option probabilities and needs white-box gates. Claude gives no log probabilities, most frontier reasoning models give none, and no closed model can run the gates. Sampling-based estimates would multiply the call count.
  The paper says this in its limits, as a property of the protocol: closed models can run the face-swap stage only. A free-tier run on the renders alone is listed as an optional later item (Tier 3) for the author to decide.
- **"Three to five extra models on RQ0 and natural clips before 22 January."** The GPU nodes are reserved until 10 January (cluster reservation `Dec2026-shutdown`; the whole cluster is off until 23 December), so new GPU runs have about nine days, on a contested queue. The plan keeps the paper complete without them and runs them as an extension (A10) that lands before the deadline only if the queue allows.
- **"Video-native model to test the frame-order result."** Low value, since there is no frame-order result to explain (1.3). Qwen3-VL is already video-native on A2's video route.
- **"Second dataset with spontaneous expressions."** No spontaneous dataset with human forced-choice norms and accessible terms was found. CREMA-D (acted, with visual-only human ratings, access form done) is the practical second dataset for the face-swap stage. Tier 3.

### 1.5 The "Methodology slide" phrasings the pasted text flagged

The file was not found on this Mac, so these are the forms to check it against:

- **"Causal".** Correct only for the models' cue effects on the randomised renders, because there the cues were assigned at random, so their effects on the answer are identified. Do not use it for the natural clips, for the stimulus edits' routes inside the model, or for anything about human mechanisms. Safe form: "the effect of each facial action on the model's choice, estimated from randomised faces".
- **"Masking regions".** The stimulus edits masked the mouth, the eyes, the brows, or eyes and mouth together. Masks were filled with a neutral patch, the actor's first frame, or a blur, and the fill check had to pass. Two filters were also applied, low-pass and high-pass. Each prediction named one edit, one acted emotion and a direction; "masking regions" alone undersells this.
- **The gate description.** Not "basic perception checks". They are three checks on the model's internals: option independence, replay and cut, and token swap (Section 1.2). One sentence: "white-box checks that the image reaches the answer through the image tokens and that the option list does not leak into the image encoding".

### 1.6 Added here, not in the pasted advice

- **Molmo2 through the randomised-cue test** (A10.1), the cheapest strong addition. See 0.3.
- **The answers-against-cues dissociation as a measured result.** On the three models, set the answer-level metrics the literature uses (accuracy, item-level agreement with human response distributions, modal agreement and error consistency) beside the natural-clip pattern score and residual CEA, and show where they rank models differently (E4). With the panel, this becomes a rank correlation across models (A10.3).
- **A noise ceiling for answer agreement on the rendered faces** (E3; IMPACT_PLAN step 11). If the gap between Gemma 4's answer agreement (.14 to .23) and its residual CEA (.39 to .52) survives the ceiling, it is a second finding: answer agreement can understate shared cue effects, the direction opposite to the usual worry.
- **Cue alignment under each single option order** (E5): a prompt-robustness check that the existing cells already allow.
- **Larger-model face-swap results as a size point** (A8 A3, already locked), shown in the face-swap figure.
- **Preregister the extension before any new model output** (A10), as every earlier amendment was. ML reviewers rarely see preregistration; it is a distinguishing strength, stated once in the introduction and documented in the appendix.
- **Submission logistics that can sink a paper**: OpenReview profiles for every author (ICML suggests by 31 December), the author list fixed by 14 January, the AI-use disclosure statement ICML now requires, anonymised code, and the 8-page limit checked on the compiled PDF.

---

## 2. Venue

### 2.1 ICML 2027, as published (read 2026-12-13)

Sources: `https://icml.cc/Conferences/2027/CallForPapers`, `/AuthorInstructions`, `/ContributionTypes`, `/ReciprocalReviewingAndSubmissionQuotas`, `/UseOfGenerativeAIByAuthors`, and the blog post of 2026-11-24 on new review policies.

- Submission site opens 8 January. Abstract 14 January, full paper 22 January, 23:59 AoE. No separate supplementary deadline. ICML says it will announce updates to the submission process (not the format) by 15 December: recheck then.
- 8 pages of main text; references, impact statement, appendices and the AI disclosure statement are unlimited. One PDF. Template `icml2027.zip`. Over 8 pages is rejected automatically.
- Contribution types (exactly one): General; Theory; Application-driven; Concept and Feasibility; Negative Results; Datasets, Evaluations and Benchmarks; Position. They are not separate tracks or quotas.
- Two-stage review: an area chair may reject at stage one with a senior area chair's agreement (notices by 23 February); otherwise three reviews (reviewing 24 February to 16 March); decisions 3 May; conference in Rio de Janeiro, 31 July to 6 August, in person.
- Double-blind. Preprints allowed, not advertised as ICML submissions. No links to non-anonymised repositories: submit code in a zip or an anonymised repository.
- Dual submission: no paper "substantially similar" to one "submitted in parallel to other conferences or journals". So no parallel NHB submission. Workshops without proceedings are fine.
- Author list frozen at the abstract deadline (reordering allowed, no additions or removals).
- Reciprocal reviewing: one author with a qualifying publication (ICML, NeurIPS, ICLR, ACL, CVPR, AAAI, KDD, COLT, TMLR and others listed) must review, if any author qualifies. A paper with no qualifying author is allowed (one per author).
- Generative AI: permitted with disclosure; an AI Disclosure Statement is required for substantive use (ideation, proofs, experimental design, code, analysis, drafting).

**Rechecked 2026-12-22** (Call for Papers and Author Instructions, after ICML's announced update). The plan stands. New or newly explicit:
- **Submission fee:** USD 20 per paper, non-refundable, prompted after 22 January; unpaid by 28 January AoE means desk rejection. Waivers or USD 10 for low and lower-middle-income economies.
- **Reciprocal reviewer** designated at abstract registration (14 January). At most 6 submissions per reciprocal reviewer and 20 per author; authors with 3 or more submissions serve on the programme committee.
- **OpenReview profiles** must be complete, with DBLP or a publication list; an incorrect profile can cause desk rejection. Accounts without an institutional email can take two weeks, so create them by 31 December.
- **AI Disclosure Statement** required for every submission, beside the Impact Statement, before the references. The draft has one (the author's wording to confirm).
- **Supplementary material** is code (zip or PDF) and anonymised referenced papers only. Reviewers need not read appendices, so whatever is critical to the evaluation must be in the main text.
- **No links** to public code repositories; prompt injection is forbidden; authors with several submissions rank them. The lay summary is needed at camera-ready only.
- Style files: `latex/icml2027.sty` was replaced on 2026-12-22 by the official version 2 of 2026-12-02 from the Call for Papers zip; it differed only in its dates and the camera-ready venue line (Seoul, 43rd, to Rio de Janeiro, 44th). The .bst, fancyhdr and algorithm files were identical. The statement's heading is now "AI Disclosure Statement", as in the official example. The Author Instructions page links a zip at a different URL, not compared.

### 2.2 Recommendation

Submit to ICML 2027, contribution type **Datasets, Evaluations and Benchmarks**: its reviewers are told not to judge by state-of-the-art gains, and the paper's contribution is an evaluation method and what it finds. "General" is the alternative.

Fallbacks, in order: NeurIPS 2027 (deadline not announced; a tracker projects mid-May; this is where the full model panel would go after an ICML rejection), then TMLR (rolling, judged on correctness and interest; its J2C certification gives a poster at NeurIPS, ICLR or ICML), with Nature Human Behaviour or Nature Machine Intelligence after the ICML outcome if the author prefers the journal route. The NHB manuscript in `research/paper/v2/` stays intact for that.

Why not NHB first: the author asked for ICML and NeurIPS, ICML gives a decision in under five months, and an independent read put the NHB send-out chance at 15 to 30%. Why not wait for NeurIPS: the ICML draft costs little extra, since NeurIPS uses nearly the same format, and an early ICML rejection still yields reviews before NeurIPS.

---

## 3. The paper for an ML audience

### 3.1 Claim

Matching answers cannot show that a vision-language model uses facial cues as people do; randomising the cues can. We give a three-stage protocol, prove why its middle stage cannot settle cue use on natural data, and apply it to open VLMs. Every model's answers depended on the face once option order was controlled, and all three matched the human response pattern on natural clips, including one at chance accuracy. With cues randomised, one model's cue effects matched people's for basic emotions, replicated in a second human sample from the same laboratory, below human agreement, and the other model's did not.

### 3.2 Contributions, as the introduction will list them

1. **A validity criterion and estimator for face dependence**: the accuracy lost when the face is swapped under a fixed prompt with answer position rotated, with an actor-level test. None of eight recent VLM emotion papers we coded estimated it, and our own earlier design failed it.
2. **A non-identifiability result**: identical behaviour on every natural item is compatible with any cue effects (Theorem 1), and for linear observers the gap is bounded by the smallest eigenvalue of the natural cue covariance (Proposition 3), which gives a diagnostic any benchmark can report. On EU-Emotion that eigenvalue is .054 (condition number 76.1) against .44 to .47 for the randomised human design.
3. **Cue Effect Alignment with a calibrated decision rule**: an estimand defined on randomised designs, a residual form that removes a common response profile, validity gates that need no human data, and a three-way rule (Aligned, Not aligned, Inconclusive) whose error rates were checked on synthetic observers before any model ran.
4. **Findings on open VLMs**, preregistered amendment by amendment, and **open code** that runs the randomised-cue test from public human data with an open renderer.

### 3.3 Outline and page budget (8 pages)

| Section | Content | Pages |
|---|---|---|
| 1 Introduction | Problem (benchmarks, shortcuts, the "reads faces like people" claim), the two obstacles (validity, identifiability), contributions, Figure 1 (protocol and what each stage rules out, with the headline numbers) | 1.25 |
| 2 Related work | VLM affect evaluation; blind and text-only baselines and shortcut learning; option-order bias; construct validity of benchmarks; behavioural model-human comparison (error consistency); reverse correlation and the GFG; counterfactual and interventional evaluation; policy capturing and the lens model | 0.75 |
| 3 Setup and theory | Systems, cues, designs; cue effects; CEA and residual CEA; Theorem 1, Proposition 3 and the diagnostic; what randomisation buys | 1.25 |
| 4 Protocol | Stage 1 face swap (estimand, rotation, test); Stage 2 natural-item comparison as a bounded diagnostic; Stage 3 randomised cues (stimuli, estimation, gates, rule, recovery); preregistration | 1.25 |
| 5 Experiments | Models and data; 5.1 validity and face dependence (with fixed-first numbers, human accuracy and the size points); 5.2 natural items (pattern scores, answer-level metrics, the Molmo2 case); 5.3 randomised cues (A4, A9, ceilings, robustness); 5.4 answers against cues (the dissociation, with the noise ceiling); 5.5 supporting tests in brief (stimulus edits, prior against evidence) | 2.75 |
| 6 Discussion and limits | What the protocol licenses; limits (avatars at a static peak, same-lab replication, small open models, acted clips); recommendations for evaluators | 0.75 |
| Impact statement, AI disclosure | Unnumbered, outside the limit | |
| Appendix | Full methods (from Supplementary Methods), proofs (Supplementary Note 1), preregistration table and every dated deviation, per-dataset tables, A2 per contrast, A5, A7, recovery, literature coding, compute, reproducibility | unlimited |

### 3.4 Wording rules carried over unchanged

A face-dependence pass is never "reads faces". Natural-clip alignment is never "uses the same cues". An aligned CEA is "a shared pattern of cue effects", not human-level. "Not aligned on these renders" is written in full. The second sample is "same lab and generator", never independent. A stimulus-edit match is agreement with a prediction from other stimuli, basic emotions only. An inconclusive result is not a null. Exploratory results are labelled exploratory. Every number carries a registry marker in the source.

---

## 4. Work, by tier

### Tier 1: now, on the Mac, from locked outputs (no cluster, no spending)

| # | Item | Output | Status |
|---|---|---|---|
| T0 | Records: this plan, a DECISIONS entry opening the track and defining E1 to E5 before they run, NEEDS_INPUT items 20 to 23, STATE hand-off, GOALS dated note | committed | done (commits 71bc738, 3b0519a, f5c09e5) |
| E1 | **Fixed-first accuracy.** Per model and condition, accuracy on A1's rotation 0 (target first, the v1 layout) against the five-rotation mean, on the composite input; the same on A3's single face (exact option probabilities). Actor bootstrap 95% CIs. What a fixed-position design would have reported, and with a swapped face | `research/reproduction/icml_e1_fixed_first.json` | done 2026-12-13 (9f162b3); read in EXPLORATORY_RESULTS.md |
| E2 | **Human accuracy on the same items.** Share of EU-Emotion norm respondents choosing the acted label (same six options; full video; different procedure), mean over 243 items with item bootstrap CI, per label, beside model accuracy | `icml_e2_human_accuracy.json` | done 2026-12-13 (9f162b3) |
| E3 | **Noise ceiling for answer agreement on rendered faces** (IMPACT_PLAN step 11). Split-half reliability of per-configuration human mean responses (subjects split), and of the model's per-configuration responses (rotations split); ceiling for Results 5's output correlation; set beside residual CEA corrected by its own reliabilities | `icml_e3_answer_ceiling.json` | done 2026-12-13 (de9de88) |
| E4 | **Answer-level metrics on natural clips**, all three models: accuracy, item-level correlation of P(acted label) with humans, mean Jensen-Shannon divergence from the human response distribution, modal agreement and kappa with the human modal answer, error consistency; beside the locked pattern scores and residual CEA | `icml_e4_answer_metrics.json` | done 2026-12-13 (9f162b3; reading corrected in b3f9b82) |
| E5 | **CEA under each single option order**: residual CEA from one rotation at a time instead of the rotation mean, per model and dataset (A4, A9), with the blind-readout value already in A4's summary | `icml_e5_rotation_cea.json` | done 2026-12-13 (de9de88) |
| E6 | **What reordering a clip's frames does to the answer** (DECISIONS row 108). Share of clips whose option-free and six-option answers change under each video condition, against the rate at which two shuffles disagree; actor bootstrap CIs | `icml_e6_frame_order.json` | done 2026-12-13 (bb8213e; glosses corrected in 47f02d0). Reordering changes the answer on .103 to .251 of clips, but no more detectably than two random orders differ (Qwen3-VL within .05; Gemma 4 unclear); repeating the apex frame changes it more |
| E7 | **Sensitivity of the face-swap test** (row 108). Smallest delta the frozen rule detects with power .80, by simulation under a shift model | `icml_e7_face_swap_sensitivity.json` | done 2026-12-13 (bb8213e). .035 to .125; every observed delta is 1.7 to 4.7 times its model's |
| T8 | **Every stimulus-edit contrast by name** (the advice asked which held, not how many), from the locked A2 outputs, with a test against the frozen design | appendix Table 7 | done 2026-12-13 (6ac1c1d); main text names them (1f6c4da) |
| T1 | ICML LaTeX source (`icml2027.sty`), anonymous, 8 pages, built with a local TeX engine (tectonic in `~/.local/bin`) | `research/paper/icml2027/` | draft done 2026-12-13 (6279f44): `latex/main.tex`, `build.sh`; main text ends on page 6 of 8 |
| T2 | Theory section rewritten for ML readers: definitions, Theorem 1, Proposition 3 and a corollary stating the diagnostic, proofs in the appendix from Supplementary Note 1 | in T1 | done in T1: Section 3 and Appendix A to B |
| T3 | Figures: Figure 1 protocol schematic with headline numbers; a face-swap figure with the size points (A3 at 8B and 32B, E4B and 31B); a dissociation figure (answer metrics against residual CEA); existing Figures 3 and 5 restyled for two-column width | `make_figures.py` functions, tested | done in T1: Figure 1 (TikZ, no faces) and Figure 2 (`make_icml_figures.py`: residual CEA, and answers against cues). The face-swap results went into Table 1 rather than a figure, because it carries the intervals and the larger models have no gate results; NHB Figure 3 became an appendix table of spectra |
| T4 | Related work refreshed for ML (literature recheck running 2026-12-13; nothing cited unread) | `references.bib` | done in T1: `references.bib` from Crossref, arXiv and DataCite; `CITATIONS.md` records reading levels; five entries marked for the author to check |
| T5 | Impact statement and AI disclosure statement (the author edits and signs off) | in T1 | drafted in T1 for the author to edit |
| T6 | **Open toolkit**: a small package with the face-swap estimator and test, the identifiability diagnostic, the CEA estimator with its null, interval, reliability and decision rule, and a generic Hugging Face runner that scores exact option probabilities for any single-image chat VLM. It reuses the frozen functions (equivalence tests against the locked outputs, to rounding) and never edits a frozen file | `cuealign/` with tests | toolkit done 2026-12-13: `cuealign/` wraps the frozen A1, A4 and spectrum code at pinned bytes; tests reproduce A3 exactly, A4's point estimates, all ten locked decisions, the spectra, and (opt-in) A4's p values and intervals to the bit. Generic runner `cuealign/hf_runner.py` smoke-tested on a tiny checkpoint |
| T7 | Anonymised code package for review (zip of the toolkit, analysis scripts and locked derived outputs, no stimuli, no names) and a check that it runs from a clean folder | build script | built 2026-12-13: `make_code_supplement.py` writes a git-ignored zip (33 files) from an allowlist, refuses to edit pinned files, stops on any identifying string, and runs the tests in a clean folder (13 passed, 4 skipped there). Rebuild on the submission commit |

### Tier 2: the cluster after the shutdown, needs the author's go-ahead

The cluster is off until 23 December 00:00 UTC; GPU nodes are reserved until 10 January. The `intr` QoS allows one job per user at a time, and the author approved it on 2026-12-10 for the social world model programme after 22 December, so the two projects share it. Priorities are the author's (NEEDS_INPUT 21).

**A10, a new amendment, frozen before any new model output** (draft: `research/PREREG_A10_DRAFT.md`):

- **A10.1 Molmo2 through A4 and A9.** A4's frozen design names Molmo2 as its descriptive model (`scripts/a4_design.py`, `DESCRIPTIVE_MODELS`), and A9 inherits it. Same frozen runner, readout and analysis. A new summary file is written; the Gemma 4 and Qwen3-VL entries must reproduce the locked summaries to the byte, or the run stops. Descriptive, as A4 fixed. About 22 A100-hours for A4 and 10 for A9 (A4's measured rates), so three or four `intr` slices.
- **A10.2 Panel.** Qwen3-VL-2B and -4B (with the locked 8B and A3-only 32B), Gemma 4 E2B (with E4B and A3-only 31B), and one or two other families: Pixtral-12B (Mistral language model and vision encoder), and InternVL3.5-8B, which is not independent, since its language model is Qwen3-8B (its configuration, checked 2026-12-13). Each through A3 (face swap on a single face, exact probabilities) and, if A3 passes, A4 and A9 with the frozen analysis code and decision rule. Eligibility: A3 pass and A4's own behavioural gates V1 to V4. The white-box gates G2 to G4 are not required (no adapters exist for new families), which A10 states before data, so A10's classes are A10's own and never enter a frozen family. Its own Holm family per test. Roughly 1 to 2 A100-hours per model for A3 and 15 to 30 for A4 plus A9 at about 8B.
- **A10.3 Answers against cues across models.** Spearman correlation across all models with both, between each answer-level metric (accuracy, natural-clip pattern score, item agreement) and residual CEA, with a bootstrap interval over models. Descriptive: with five to nine models the interval will be wide, and the claim is about what answer metrics fail to predict, not a population estimate.
- **A10.5 Prompt wording on the face-swap test** (added 2026-12-13): A3 rerun on the three locked models under two new instruction wordings, fixed in the draft, with the option block, prefill and scoring unchanged. Descriptive. About 6 to 12 A100-hours.
- **A10.4 (optional) the 32B and 31B models through A4 and A9** on the A10 path, beside A8's gated path, which stays as frozen. About 60 to 100 A100-hours each on two GPUs, so only if the queue is quiet.

Routes, in order of preference: A100 `intr` slices from 10 January (fast when free); `gpu2` for the short A3 jobs; CPU partitions from 23 December for the 2B and 4B models only if an equivalence check against existing A100 cells passes first. Nothing is submitted without the author's go-ahead and their own cluster login.

**Deadline rule.** Results that are not analysed by 19 January go to the rebuttal and to the NeurIPS version. The ICML text has a branch for each case, written before data, as every earlier section was.

### Tier 3: after ICML, or for NeurIPS and revision

- CREMA-D as a second dataset for the face-swap stage and the natural-item comparison (visual-only human ratings exist; access form done).
- A8 resumed by its own rules (8B device check, Qwen3-VL-32B gates, then A1, A2 and A4).
- Prompt-wording robustness on the face-swap stage (two or three paraphrases, frozen before running).
- A closed model on the synthetic renders only, through a free tier, if the author agrees (Section 1.4); never EU-Emotion clips.
- Original GFG stimuli as a sensitivity analysis, if the Glasgow group replies (NEEDS_INPUT 8).
- The pixel-space analogue on Skog et al. (needs the authors' materials; `research/SECOND_DATASET_CHECK.md`).

---

## 5. Timeline

Times in Sydney time (AEDT, UTC+11) unless marked.

| Date | Step | Who |
|---|---|---|
| 13 to 22 Dec | Tier 1: records, E1 to E5, toolkit, LaTeX draft, figures, A10 draft | agent |
| 15 Dec | Recheck ICML's announced submission-process updates | agent |
| by 20 Dec | Decide venue, authors and A10's model list; agent freezes A10 | author, then agent |
| 23 Dec 11:00 | Cluster back (CPU); log in; download A10 weights to RDS, sync code, check pins; CPU smoke tests | author logs in, agent runs |
| by 31 Dec | OpenReview profiles for every author | author and co-authors |
| 10 to 19 Jan | GPU: A10.1 first, then A10.2 A3 runs, then A4 and A9 for passing models | agent, after go-ahead |
| 14 Jan 23:59 AoE (15 Jan 22:59 AEDT) | Abstract, title, author list and contribution type on OpenReview | author |
| 19 to 22 Jan | Fill results, independent check of every number against the registry, page check, anonymised code zip | agent |
| 22 Jan 23:59 AoE (23 Jan 22:59 AEDT) | Submit | author |
| 23 Feb | First-stage notices | |
| 3 May | Decisions; if rejected, NeurIPS 2027 or TMLR with the full panel | |

The author's other deadlines in the same window (social world model: Accelerate Cambridge on 15 January, Interspeech on 9 February) compete for the same Mac, cluster account and `intr` slot.

---

## 6. Rules that carry over

- Nothing is read before its analysis is fixed. Exploratory analyses are defined in DECISIONS before they run, and labelled exploratory.
- No frozen threshold, rule, family or verdict changes. Locked numbers are copied, never recomputed into new values.
- No stimuli, frames, renders or edited images in the public repository or the paper figures, unless the author decides otherwise (NEEDS_INPUT 22).
- Free resources only. No paid API, no paid GPU.
- Commit by explicit path only (the notes file incident, NEEDS_INPUT 10). Push to `icml2027`; merge to `main` through pull requests with true merge commits. No emojis.
- Every number in the ICML text traces to RESULTS_REGISTRY or to an exploratory output file named in DECISIONS.

## 7. What only the author can do

1. Choose the venue (ICML now, NHB after; or NHB now). NEEDS_INPUT 20.
2. Fix the author list and order before 14 January; designate the reciprocal reviewer if any author qualifies; make sure every author has an OpenReview profile by 31 December.
3. Approve A10's model list and the cluster time, and set its priority against the social world model runs. NEEDS_INPUT 21.
4. Decide whether example renders may appear in the paper (they would help reviewers; the repository rule keeps them out). NEEDS_INPUT 22.
5. Optional: a free-tier closed model on the renders only. NEEDS_INPUT 23.
6. Confirm the ethics wording with the institution; write the AI disclosure statement's final text; submit.
7. Settle the draft's title, its AI Disclosure Statement, the one citation still marked "check" in `CITATIONS.md` (Zhao et al. 2027, full text), and a pdflatex build with Type 1 fonts. NEEDS_INPUT 24.

## 8. Risks

| Risk | Effect | Response |
|---|---|---|
| No GPU time before 19 January | No A10 results in the submission | The paper stands without them; A10 goes to the rebuttal and NeurIPS |
| "Two small models" | Stage-one rejection | Lead with the method and theory; show the size points (A3 at 32B and 31B); A10.1 and A10.2 if they land |
| "Theorem 1 is trivial" | Weak theory score | Say so first, and lead with what is not trivial: the eigenvalue bound, its measured value on a real benchmark against a randomised design, and the observed case (Molmo2) |
| "Avatars, not real faces" | Validity attack | Stated first among the limits; the detector and validity gates; the second sample |
| Reviewers find the public repository | Anonymity | Allowed (preprints are); the submission never links it, and the code goes in an anonymous zip |
| Exploratory results read as confirmatory | Credibility | Every one labelled, defined in DECISIONS before it ran |
| The author's other deadlines | Time | Tier 1 needs no author time until 20 December |

## 9. The pasted advice, item by item: what was carried out (2026-12-13, after the author asked)

The author asked whether the improvements had been carried out, not only prepared. This is the answer, item by item. "Done" means in the repository and the draft now. "Needs the cluster" means it needs GPU runs on new or existing models, which cannot happen before the cluster returns (CPU from 23 December, GPUs from 10 January) or without the author's go-ahead (NEEDS_INPUT 21).

| Advice | Status | Where |
|---|---|---|
| 1. Reframe as an evaluation method, theorem near the front | Done | ICML draft, Sections 1 and 3, Figure 1; contribution type Datasets, Evaluations and Benchmarks |
| 2. A closed frontier model | Not done, by recommendation: paid APIs, the actors' consent, no exact option probabilities, no white-box gates | Section 1.4; NEEDS_INPUT 23 |
| 2. A size series | Partly: the 32B and 31B face-swap results (locked A8) are in Table 1. Qwen3-VL 2B and 4B and Gemma 4 E2B are drafted | A10.2; needs the cluster |
| 2. Three to five extra models on the face-swap and natural-clip tests | Not done | A10.2 Stage A; needs the cluster |
| 2. A video-native model | Not needed: Qwen3-VL is video-native on the video route, and there is no frame-order null to explain | Section 1.4 |
| 3. Turn Molmo2 into evidence for the method | Partly: E4 shows it at chance yet level with Qwen3-VL on the pattern score. Its randomised-cue result is A10.1, which needs no new code (the frozen job script takes `MODEL=molmo2`) | E4; A10.1; needs the cluster |
| 3. Quantify what a naive (fixed-first) design reports | Done: small for the two stronger models (at most .043), large for Molmo2 (E1); the cue-level version moves Qwen3-VL across the .30 bound (E5) | E1, E5 |
| 3. Do answers change when frames are shuffled? | Done (E6): yes, on a tenth to a quarter of clips, but a random order departs from the clip's own no more detectably than two random orders differ; repeating the apex frame changes more | E6 and its appendix table |
| 3. Which stimulus-edit contrasts held | Done: all 16 by name, both models | The appendix contrast table; Section 5.5 |
| 4. Human accuracy on the same items | Done (E2): .689 mean, .881 crowd mode | E2; Table 1 |
| 4. Acted clips only; a second dataset | Limitation stated. CREMA-D for the face-swap stage is not run | Tier 3; needs the cluster |
| 4. Describe the randomised faces; show that models perceive them | Partly: renderer, scoring, prompts and readouts in the appendix; gates V1 to V4; Gemma 4's alignment does not rest on the four detector-confirmed AUs (preregistered subsets). No positive control yet: A10.6 renders the textbook prototypes, A10.7 adds a classifier | Appendix, Stage 3 and Models, Prompts and Readouts; A10.6 and A10.7; needs the cluster |
| 4. Define residual CEA and "held" formally | Done | Sections 3 and 4; Table 7's caption |
| 4. Prompt sensitivity | Partly: option order is covered (E1, E5). Wording was never varied; A10.5 would vary it | A10.5; needs the cluster |
| 4. Confidence intervals and power | Done: intervals on every headline number; E7 for Stage 1; Stages 2 and 3 fixed their power on synthetic observers before any model ran | E7; appendix |
| 5. A reusable toolkit | Done: `cuealign/`, bit-exact against the locked results, with a generic Hugging Face runner; an anonymised code zip for review | T6, T7 |
| 6. Write for ML reviewers | Done: an internal reviewer-style read of the draft on 2026-12-13 scored it 3, weak reject; every point that text or existing data can answer was answered in the revision of the same day (Section 9.1) | `latex/main.tex`, commits `15c27f71` to `42741820` |

**What still changes the evidence, and what it waits on.** Everything left on this list needs GPU runs: Molmo2 through the randomised-cue test (A10.1, about 30 A100-hours, no new code), the panel (A10.2), the wording check (A10.5), and the second dataset (Tier 3). The first three wait on NEEDS_INPUT 21 and the cluster. A10.2 and A10.5 also need their drivers written and tested against existing cells, which is step 3 of A10's freeze checklist.

### 9.1 The internal review of the draft, and the response (2026-12-13)

A reviewer-style agent read the draft as an ICML reviewer would. It scored it 3 (weak reject): soundness 2, presentation 2, significance 2, originality 3, confidence 4. Its single most valuable change: run Stage 3, with a prototype positive control, on at least eight open VLMs plus non-VLM anchors, and estimate across models how natural-item metrics relate to CEA, with the metrics also on the crop input. It said it would move to 5 if the dissociation held with intervals, and to 4 if only descriptively. That change needs the cluster; everything else it raised was answered in text or from existing data.

| Weakness | Response | Status |
|---|---|---|
| W1. The dissociation rests on two models and is confounded | E10: every model's Stage 2 score survives removing its shared profile, Molmo2's included. The natural-clip metrics are now on both inputs: on the crop, four of five answer metrics favour Gemma 4, so the claim is narrowed to one reversal between the Stage 2 pattern score and CEA, between two models, shown rather than estimated | Text done; the cross-model estimate needs A10.2 and A10.3 |
| W2. Stage 3 stimuli not validated | The preregistered subset sensitivities: Gemma 4's alignment holds on the 21 unconfirmed families alone (0.38 to 0.48). Limits stated: no human ratings of the renders, no positive control | Text done; positive control A10.6 and classifier A10.7 drafted; human ratings need ethics |
| W3. "Aligned" has no interpretable scale | E8: decisions at bounds 0.20 to 0.40. E11: individual observers (medians 0.65 to 0.71, none below 0.32) and a textbook prototype matrix (0.44 and 0.50). Aligned at 0.30 is about prototype level and below most observers; said in the abstract | Done |
| W4. Incommensurable statistics compared | The "equal" line is gone from Fig. 2b; Section 5.4 is a description, with the lens model as a hypothesis; the abstract no longer says answers understate cue alignment | Done |
| W5. Theory oversold, does not match the design | Non-degeneracy condition for the residual clause; set-to remark (one free point per item and cue); the lambda_min comparison corrected, with Stage 2's own design at 0.55 to 0.66 (E9) | Done |
| W6. Limited use as a benchmark | Checkpoints, prompts, temperature and readouts are in a new appendix section; the renderer and configurations are released so the renders can be regenerated; closed models and the one-laboratory human data are stated as limits | Done in text; releasing renders waits on NEEDS_INPUT 22 |

**After the go-ahead (2026-12-13, DECISIONS row 110).** The author chose option (a) of NEEDS_INPUT 21. The freeze work that needs no cluster is done: a design block in the draft that pins every reused frozen file; runners, analyses and a fetch step built from A3's, A4's and A9's frozen functions (`scripts/a10_*.py`); job scripts; 30 tests, one of which rebuilds the locked A3 summary from the locked cells through the panel's Stage A analysis. Settled before any output: LibreFace 0.2.0's own expression model is A10.7's classifier; no prototype AU is dropped; Stage B leaves out A4's blind readouts; A10.4 is outside this freeze. `research/A10_RUNBOOK.md` lists the cluster steps from 23 December. The review's main ask is answered only when those steps run: A10.6 and A10.7 (positive control and anchor), the panel (eight models with Molmo2 and the three locked ones) and A10.3 (the cross-model estimate).


### 9.3 The second internal review, and the response (2026-12-22)

A second reviewer-style read of the revised draft scored it 3 (weak reject, near the boundary): soundness 3, presentation 2, significance 2, originality 3. Its ranked fixes, and what was done:

| Point | Response | Status |
|---|---|---|
| W1. Renders not validated, no positive control | Stated in Figure 1 (render fidelity, 4 of 25 families detector confirmed) and the limits; E12 shows the alignment is not the prototype pattern | Text done; the positive control is A10.6 (needs the cluster) |
| W2. Two models; the Stage 2/3 reversal is confounded | The limitation now lists what differs between the two comparisons (stimuli, labels, cues, targets, readouts); the contribution is "a preregistered case study of three open VLMs (two eligible for Stage 3)" | Text done; the cross-model estimate is A10.3 |
| W3. Preregistration not verifiable; Appendix F contradicted Appendix K; deviation 7 not qualified | Appendix F now agrees with K (withheld for review); deviation 7 named in the abstract, Section 4 and the limitations | Done; how reviewers may see the amendments is NEEDS_INPUT 24, item 5 |
| W4. Theory: Theorem 1 near-trivial; K>=4 against (K-2)(p-1)>=2; covariance against correlation; Figure 1's lambda_min contrast | Proposition 1 with a positivity remark; (K-2)(p-1)>=2 (120 and 72) in the text; Proposition 2 for standardised cues, with a CEA corollary and its proof; lambda_min removed from Figure 1's boxes | Done |
| W5. Stage 2's composite failed delivery; input confounded with readout | Named in Section 5 and the limitations | Done |
| W6. Intervals conditional; Not aligned bound omits R_H | E14 and E15 (DECISIONS row 113): every Aligned joint interval stays above 0, conversational EA's lower end falls to .269; both Not aligned outcomes hold with R_H | Done |
| W7. "Aligned" used for Stage 2; Figure 2 text too small | "Aligned" kept for Stage 3; Figure 2 is the preregistered panel alone at column width, printed at 100%; panel (b) and Section 5.4 moved to Appendix H.1 | Done |
| W8. Release under-specified | "What we release" paragraph in Section 6 | Done |
| W9. Missing citations (models, OpenFace 3.0, Holm, Westfall and Young) | Added from primary sources; seven existing entries corrected (CITATIONS.md) | Done |
| Compliance: wording that reads like a companion manuscript | "the theory of the preregistered study" and "For the preregistered study we coded" removed | Done |
| Algorithm 1 | Line 4 "the answer is not shown to depend on the face"; the tie rule stated | Done |
| Table 1 | A chance row (1/6) | Done |

**Room.** After the revision the main text ends about 20 lines into the right column of page 8, so A10's main-text sentences (Section 9.2) fit without cuts if they stay within that.

**What the review said would move it.** The prototype positive control first (A10.6), then the classifier anchor (A10.7), then the panel (A10.2 and A10.3), then Molmo2 through Stage 3 (A10.1). All need the cluster.

### 9.4 The third internal review, the improvement plan and the rewrite (2026-12-25)

Three independent reviewer-style reads of the draft merged in PR #138 each scored it 3 of 6 (weak reject). `IMPROVEMENT_PROMPT.md` sets out the evaluation, a prompt with eight work packages, and (Part 3) what was done. In brief: WP1's nineteen corrections are in the source; WP2 reports every preregistered sensitivity analysis in a generated table with a main-text sentence; WP3 and WP4 ran as E16 and E17 (with the correction E17(c')); WP6 (E19) is on the cluster; WP5 (E18) was not started; WP7 rewrote the abstract, the claim, Sections 3 to 6 and the main figure; WP8 needs the author. A fresh re-review of the rewrite scored 3 again; its eight factual findings were fixed, and its request for a within-stimulus-set test of the natural-item analysis became E20 (DECISIONS row 128), whose result (the renders do not reproduce Stage 2's dissociation at the co-occurrence reachable there) now qualifies Section 5.2's account of why the natural-item analysis fails.


**E21 to E24 (2026-12-25, after PR #143).** These are the four analyses the final independent review named (DECISIONS row 129). Each was defined, scripted and tested before it ran, and each is reported in Sections 5.2 and 5.3 and in appendix Tables 23 to 26.
- They weaken two claims: the cross-model link with accuracy (it rests partly on abstention and on Molmo2), and the averaging explanation of the second-sample uplift (withdrawn).
- They qualify a third: three of eleven Aligned outcomes, including Gemma 4 E4B on basic WC, fall below 0.30 without the abstain option.
- The crop pattern score still fails with the crop frame's own AUs.

To keep eight pages, the supporting tests were cut to one sentence, and the amplitude series and the item-level and delta correlations moved to the appendix.

### 9.2 Where A10's results go in the paper, if they arrive by 19 January (written 2026-12-13, before any A10 output)

Fixed now so that the text follows the results mechanically. The ICML text stands without any of it (deadline rule). Every number enters through the generated tables and macros, with a `% REG` comment, as now.

| Result | Main text | Appendix |
|---|---|---|
| A10.2 Stage A (panel face swap) | Section 5.1: one sentence with the count of panel models that pass and the range of their delta | Table: own and swapped accuracy, delta, interval, Holm P, pass, per panel model |
| A10.1 Molmo2 through A4 and A9 | Section 5.3: one sentence, labelled descriptive (Molmo2 fails G2 to G4) | Table row beside the locked models, with the rule reading without the white-box gates |
| A10.2 Stage B (panel, randomised cues) | Section 5.3: one sentence per outcome class (how many Aligned (A10), Not aligned, Inconclusive) | Table: residual CEA, interval, R_S, gates and A10 decision per model and dataset |
| A10.6 prototypes | Section 5.3, "How strong is Aligned?": which models read the prototypes; this answers "are the renders readable at all" | Table: accuracy, Holm P, per-emotion counts, neutral check |
| A10.7 classifier anchor | Same paragraph: the classifier's residual CEA beside the observer and prototype anchors | Table: soft and hard readouts per dataset |
| A10.3 across models | Section 5.4: the Spearman correlations of answer measures with residual CEA, with intervals, and a new panel (c) in Fig. 2 if at least six models have basic WC values | Table: every measure, both datasets |
| A10.5 wording | Section 5.1: one clause ("unchanged under two other wordings" or what was found) | Table: delta per model and wording beside the locked A3 |

**Room.** The main text is full. Cuts, in this order, until the additions fit: the E1 paragraph ("What a fixed-position design would have reported") to two sentences, details to the appendix; the E5 paragraph ("Option order matters at the cue level too") to one sentence; the A2 details in "Supporting tests" to the appendix; the delivery-audit numbers in "Models and data" to the appendix.

**Abstract, introduction and limitations.** The model count and the dissociation claim change only as the results allow. If the dissociation holds across models with intervals, the abstract says so with the interval; if only descriptively, it says "across N models, descriptively"; if it fails, the claim is narrowed to the two locked models and the panel result is reported as found.
