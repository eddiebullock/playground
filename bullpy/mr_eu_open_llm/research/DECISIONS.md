# DECISIONS

Non-trivial decisions. Date, decision, alternatives, why. Do not rewrite history; append.

## 2026-10-30 — Git remote and integration branch

- **Decision:** Treat `origin` (`git@github-personal:eddiebullock/playground.git`) as the personal remote. Create long-lived `paper-v2` from `origin/main`, not from the stale local `main`.
- **Alternatives:** (a) Use local `main` (11 commits behind); (b) add a second remote named `personal`.
- **Why:** `origin` already points at `eddiebullock/playground`. The 11 missing commits are unrelated Study A1/A2 work and should be in the default-branch history before we branch. Local `main` also has unrelated dirty files (`notes/notes.txt`, submodules) that must not enter this paper's commits.

## 2026-10-30 — Public repo + gitignore exceptions

- **Decision:** Keep working on the public repo. Extend `bullpy/mr_eu_open_llm/.gitignore` with targeted `!` exceptions so small result JSON/CSV, study3 figures, human item-level distributions, and `research/` are committable. Do not commit videos, activation tensors, model weights, `.env`, or finetune `tokenizer.json`.
- **Alternatives:** (a) Stop until the user makes the repo private; (b) commit nothing until gitignore is perfect.
- **Why:** Brief forbids sitting idle. Stimuli stay out. Aggregated per-item human response distributions (not videos) are required to reproduce entropy/RSA and are already on disk. Flagged in `NEEDS_INPUT.md` so the user can privatise if they want.

## 2026-10-30 — Molmo is at chance; do not claim otherwise

- **Decision:** Treat only Qwen3-VL and Gemma 4 as above-chance recognisers. Molmo2 48/243 = 19.8%, one-sided binomial p = 0.1155 vs chance 1/6. Mechanistic Molmo results may be reported as a completeness check, never as evidence of mental-state recognition.
- **Alternatives:** Keep the three-model "all above chance" wording from the study3 agent brief table.
- **Why:** Independent `scipy.stats.binomtest` matches the stored `p_binom_gt_chance` in the eval JSON. The brief's instruction to fix this is confirmed, not assumed.

## 2026-10-30 — Ablation headline in the user brief is unverified

- **Decision:** Do not cite `Δacc = 0`, `Δconfusion = 0`, or `5/180 flips` until a result file exists. Local docs (`docs/study3_brief_for_claude_agent.md`) mark the v2 ablation as "code ready — not run". No `qwen3vl_eu_ablation_layer4.json` on disk. HPC is unreachable.
- **Alternatives:** Copy the brief's numbers into the paper.
- **Why:** Integrity rule: never fill in a number. Steering (n = 36, layer 4, last token) **is** on disk and is the causal artifact we can currently discuss.

## 2026-10-30 — Difficulty-matched RSA numbers in the user brief are unverified

- **Decision:** Treat brief values (matched RSA 0.03–0.19; Bored–Unfriendly +0.27/+0.29/+0.47) as **not reproduced**. Probe JSON has only raw RSA. Code for `rsa_difficulty_matched` exists in `scripts/confusability_probe_rsa.py` but was not applied to the saved JSON (or the output was not pulled).
- **Why:** Cannot re-run without activation `.npy`. Will run as soon as caches are present, after preregistration.

## 2026-10-30 — Pair–entropy cosine: report signed values, not only |cos|

- **Decision:** Primary report is signed cosine from the saved unit axes. Qwen L4: Bored–Unfriendly +0.477, Interested–Kind +0.652, Disappointed–Worried **−0.527**. The brief's 0.48–0.65 range matches **absolute** cosine, which hides the sign flip.
- **Why:** Sign is scientifically meaningful (anti-aligned pair axis). Absolute-value summaries stay in a footnote/appendix.

## 2026-10-30 — Human EU-Emotion norms are Face (video-only)

- **Decision:** Phase 6.3 modality check is answered from the builder, not from memory: `scripts/human_entropy.py` filters the O'Reilly workbook to `FACE_MODALITY = "Face"`, and `data/eu_emotions_human_entropy.json` records `"modality": "Face"`. Model evals are `video_only`. Treat as modality-matched for the Face column of EU-Emotion, and still cite the paper for what "Face" meant in the validation study.
- **Why:** This is the documented filter, not an inference from filenames.

## 2026-10-30 — Actor IDs exist; grouped CV is possible

- **Decision:** Pre-register grouped-by-actor CV. Filenames parse to 17 actor letters (B–S, no Q) via the same regex as `parse_stimulus_code`.
- **Why:** Brief flags actor leakage as critical. Metadata does not store an `actor_id` field, but the stimulus code does.

## 2026-10-30 — Ablation n=36 and difficulty-matched RSA are now on disk

- **Decision:** Cite Δacc = 0, Δconfusion = 0, 5/180 flips from `results/mech/pilot_n36/`. Difficulty-matched RSA from the pulled `*_confusability_probe_rsa.json` files. Supercedes the earlier "unverified / missing" entries.
- **Why:** Files were on CSD3 and have been pulled. Counts recomputed from `ablate_trials_qwen3vl_layer4.csv` (5 prediction changes vs baseline: entropy 0, bored 1, disappointed 1, interested 2, random 1).

## 2026-10-30 — Phase 2 gate statistic is grouped-by-actor CV; 3-layer cache is exploratory

- **Decision:** The confirmatory ρ for Holm / permutation / Δρ vs stimulus is **Leave-One-Actor-Out**. LOO is still computed and reported for continuity with the pilot. Inner α is RidgeCV GCV on the training fold. Bootstrap CIs resample held-out (y, pred) pairs (2,000), not full nested CV. The 3-layer last-token run applies the full rule but **does not lock Branch A/B** (prereg: pilot 3-layer probes are exploratory). Official lock waits for `layer_set=all_layers`.
- **Alternatives:** Use LOO as the gate (matches the pilot script); re-run nested CV on every bootstrap sample.
- **Why:** Actor leakage was flagged as the critical confound. GCV and prediction-pair bootstrap keep ≥1,000 permutations tractable on CPU. Permutation refits use dual Ridge with α frozen from full-sample GCV (the observed ρ still uses nested GCV per fold).

## 2026-10-30 — Phase 2 3-layer run: would-be A, not locked

- **Decision:** Do not lock Branch A. Record an exploratory would-be A from Qwen L26 and Gemma L15. Re-apply the identical rule on the all-layer extract before the paper commits to a branch. Molmo’s passing layers are completeness only (not above chance).
- **Numbers (grouped-by-actor T1, 1000 perms, 2000 bootstrap, stimulus = actor one-hot + n_frames + last_frame + luminance + motion + duration):** Qwen L26 ρ = 0.440, p_Holm = 0.003, Δρ vs stim = 0.303 (CI 0.148–0.449). Gemma L15 ρ = 0.328, p_Holm = 0.003, Δρ = 0.190 (CI 0.021–0.360). Qwen L4/L13 fail Holm or Δρ. Gemma L31 fails the category-residual CI. File: `research/reproduction/phase2_gate.json`.
- **Category residual is often negative.** The pre-registered check is “CI excludes 0”, two-sided. Passing layers satisfy it with ρ ≈ −0.13 to −0.15. That means the positive T1 signal is largely between emotion categories. Do not rewrite the rule after seeing the sign.
- **LOO > grouped** (Qwen L4 0.39 vs 0.19): actor leakage is real; grouped CV is the right gate statistic.
- **Why not lock:** Preregistration: “Pilot 3-layer last-token probes are exploratory and do not decide the branch.” Holm over 3 layers is more lenient than Holm over all layers.

## 2026-11-02 — Official Phase 2 gate locks Branch B

- **Decision:** Lock **Branch B**. Do not raise n_perm, switch to BH-FDR, or shrink the layer family to recover Branch A.
- **Numbers:** All-layer last-token probes, jobs 39712190–92 after extracts 39709580–82. Qwen 36 layers, peak grouped T1 ρ = 0.471 at L34, raw p_perm = 0.001, p_Holm = 0.036. Gemma 42 layers, peak ρ = 0.492 at L2, p_Holm = 0.042. Zero layers with p_Holm < 0.01. Twenty Qwen layers fail *only* the Holm check (the other four gate checks pass). Molmo remains below chance. File: `research/reproduction/phase2_gate_all_layers.json`.
- **Why:** Preregistration forbids retuning after seeing the all-layer result. The 3-layer would-be A was exploratory (Holm over three tests). Paper is: above-chance, non-human-like output entropy, a mechanistic map, entanglement methods, generalisation. Phase 4 (readout/steering) is off.

## 2026-10-30 — Phase 5: 1−p_target and human entropy are almost the same target

- **Decision:** Treat the two scalar targets as entangled by construction. Spearman ρ(1−p_target, human entropy) = 0.954 on the 243 EU items. Simulated probes with that correlation have cosine ≈ 0.95; observed entropy vs confusability probe cosines are 0.78–0.83, i.e. *below* the Gaussian null, not above it. Partial RSA controlling an entropy-difference RDM stays near the raw RSA (still ~0).
- **Why:** Numbers from `research/reproduction/phase5_entanglement.json` (n_sim = 100, Ridge α = 10). This is H4, not a reason to drop T1; it is a reason T2 cannot be an independent discovery.

## 2026-11-02 — All-layer RSA on CPU; do not overwrite the 3-layer file

- **Decision:** Queue icelake RSA/probe jobs on `baseline_*_6afc_all_layers_f4` writing `results/mech/{model}_confusability_probe_rsa_all_layers.json`. Leave the 3-layer `*_confusability_probe_rsa.json` untouched. Exploratory (prereg).
- **Why:** All-layer last-token caches are on disk; GPU ablation is still Priority-bound. Difficulty-matched RSA is in the Branch B methods list and can run on CPU without delaying A1/A2/CAS.

## 2026-10-30 — Do not queue extra GPU option-order jobs yet

- **Decision:** Land the option-order interface and slurm script; do not `sbatch` them while 39709579–39709584 are pending.
- **Why:** Ampere is Priority-bound. Option-order is a full 243-trial eval and would delay all-layer extracts needed for the official gate.

## 2026-10-30 — Continue without CSD3; do not download 8B weights onto this Mac

- **Decision:** Sequence CPU work (Phase 1 refactor, tests, prereg, paper methods, Phase 5 entanglement null once activations exist) while HPC auth is broken. Do not pull Hugging Face 8B checkpoints onto a 16 GB M3 Air with 29 GB free.
- **Why:** Disk and unified memory cannot host the GPU phases. Gemma 4 E4B on MPS is a maybe for smoke tests only, after Phase 1.

## 2026-11-04 — Prompt confound; Phase 2 positive probe claim withdrawn pending rerun

- **Decision:** Stop reporting 6AFC accuracy and last-token T1 probes as evidence of mental-state recognition or latent human-ambiguity knowledge. Run prereg amendment A1 (5 rotations, real and vision-mismatch, 3 models). Do not requeue last-token ablation.
- **Numbers:** target in option 1 on 243/243 items; modal option-1 choices 92, 76, 48 equal the correct counts by construction. 21 option sets for 21 labels. Category-only grouped T1 rho = 0.503 vs peaks 0.471 / 0.492 / 0.518. Category decode from last-token activations 0.96 to 1.00, against 6AFC accuracy of 0.20 to 0.38. Within-category probes r = -0.06 to 0.18, none significant after correction across 9 site tests. File: `research/reproduction/prompt_confound_audit.json`.
- **Partial good news:** shuffled-order 4AFC runs (n = 118) are above chance for Qwen2-VL (0.415, video-only) and Gemma 4 (0.432, multimodal); LLaVA-NeXT is at chance (0.254). Within-category model p_target tracks human p_target for Qwen (r = 0.16) and Molmo (r = 0.21), and Qwen and Gemma track human abstention (r = 0.19, 0.20). Those are small, uncorrected, exploratory.
- **Alternatives:** Keep the Branch B narrative and add a caveat. Rejected: the confound touches the headline, and the option-order check was already listed as a caveat trigger.
- **Why:** A paper resting on these results would fail review. The RMET arm is unaffected on position (targets at 10/11/9/6).

## 2026-11-04 — Ablation jobs were cancelled, not pending

- **Decision:** Correct `STATE.md`. Jobs 39709579, 39709583, 39709584 show CANCELLED on 2026-11-02 18:21 with 0 elapsed. Cause not recorded here.

## 2026-11-04 — The 3 Nov study note matches this repo; its main claim is not supported as stated

- **Decision:** Do not use "models know where humans are uncertain, but don't show it in their answers" as the main claim. The category label alone reproduces the pilot LOO probes (0.501 for human entropy; 0.526 to 0.703 for model 1-p_target).
- **Bored-Unfriendly:** Not resolved. Its option overlap (Jaccard 0.43) ties for the highest of 210 label pairs (18 pairs share that value), so shared prompt text is a live explanation and has to be ruled out. Overlap alone cannot prove it, since other pairs tie. Human confusion for this pair could only run one way, because Unfriendly was not offered on Bored items.

## 2026-11-04 — Keep acted labels, add human-referenced scoring

- **Decision:** Report results against the human response distribution as well as the acted label, and flag Kind, Unfriendly and Jealous (26 items; human p_target 0.229, 0.241, 0.257 vs chance 0.167).
- **Why:** These labels are barely recognisable from the face alone, so acted-label accuracy is a poor ground truth there. Amendment A1 is unchanged; this is a report-level addition.

## 2026-11-04 — Input limits on A1, recorded before any rotated result was read

- **Decision:** Keep A1 as frozen, with the same frame policy as the original runs. Interpret it with these limits, written before the analysis.
- **Limits:** On composite-grid models, `make_frame_grid` keeps the first 8 frames while metadata reports all frames as used; by clip duration, 68 of 243 clips lose frames at 1 fps, cap 16. The grid also squashes 16:9 frames into square cells. On Gemma 4 the grid gives about 1 token across the face, against about 9 for a single face crop.
- **Consequence:** A model that passes A1 passes despite this input. A model that fails A1 on a composite grid has not shown that it cannot use faces, only that it did not on this format. A failure stops its claims under A1; it does not rule out a retest on a face-crop input, which needs its own preregistration.
- **Why now:** Written before results so that the reading cannot be fitted to them. Original metadata overstated frames used on these models; this does not change accuracy values.

## 2026-11-04 — A2 is a draft and is not frozen

- **Decision:** `research/PREREG_A2_DRAFT.md` stays a draft. The blind prompt failed coverage on Gemma 4 (lexicon mass 2e-5 to 0.004 against a proposed 0.05), so the prompt must change. Gate B2 is not lowered to fit.
- **Known deviation from Rule 2:** the 3-item smoke saw edited stimuli before predictions were committed. The draft discloses this and repeats the analysis without those items.

## 2026-11-04 — RQ1 same-clip analysis moves to AU families and matrix pattern

- **Decision:** Compare human and model cue use at AU-family level (brow raise AU01-02, brow lower AU04-09, smile AU06-12, mouth open AU25-26, others single) and by whole-matrix pattern. Single AU cells are exploratory. Written before any model matrix exists. Criteria were not loosened; the estimand changed because the old one is not identifiable.
- **Why:** Recovery failed the stated criteria in every condition. Planted observers reached r = .39 to .64 with the oracle, .64 even with perfect detectors, because AU pairs are collinear within cells (r .68 to .74) and estimates shrink strongly. Prior-only observers stayed essentially null but narrowly missed both false-positive limits (.060 and .014). Pooled analysis without a category control is invalid (.257).
- **Status of human results:** Provisional. 8 of 176 cells passed on both detectors, against about 3 expected from the null rate. Held-out gain over category alone is small: 0.49%.
- **Consequence:** The family-level analysis needs its own recovery run before freezing. Rule 8 is unmet for AU15 and AU20, which have one detector. Saved outputs contain human results only.
- **Disclosure:** While testing its loader, the job opened partial rotation files, for frame indices and a loader check. No saved output holds model values, but this was not a clean separation. RQ0 is computed only by the frozen script once all runs finish.

## 2026-11-04 — Family recovery criteria and permutation tests, fixed before the full run

- **Decision:** `research/scripts/same_clip_family_analysis.py` holds the family analysis and `FAMILY_RECOVERY_CRITERIA`, and `research/reproduction/same_clip_family_criteria.json` records their hash. Cue observers need median r at least .70 with the oracle and sign accuracy at least .90. Null observers need false positives at most .05 pointwise and .01 two-detector, and median absolute r at most .10 with a fixed matrix. These are the earlier thresholds.
- **New limits, set here:** at most .05 of null observers may flag any cell family-wise, plus two binomial standard errors of Monte Carlo error at the run's size. The pattern score needs size at most .05, with the same allowance, and power at least .80 for a human-like observer. There is no allowance on the pointwise or two-detector limits.
- **Changed method:** All tests are permutation tests, shuffling cue rows within category. This replaces bootstrap max-t, which flagged a cell on about 28% of null observers. The two-detector flag now tests the smaller of the two |t| jointly at .01, with matched shuffles. The old rule, both detectors pointwise with the same sign, is still reported. The test level does not move after a result.
- **Pilot before locking:** 40 prior-only and 40 actor-prior observers on synthetic cues only, with 199 shuffles, to check the code and cost: pointwise .046 and .048, family-wise .025 and .05. No measured-cue recovery ran before the criteria were written.
- **Human-like observer:** Its weights are a multiple of the estimated human family matrix, and the multiple is chosen only by matching held-out gain. Pattern power is estimated on pairs of simulated observers, so noise in the human reference counts.
- **If it fails:** Report the failure. Groupings, estimator and conditions are not changed to pass.

## 2026-11-04 — Decoder fault: restart A1 and rerun gates

- **Decision:** Pin cv2 4.11, add a preflight, discard A1 runs unread, resubmit all 30, and rerun gates. See amendment A1.1.
- **Alternatives:** Keep the runs and exclude about 49 affected clips. Rejected: the frozen design has 243 items, unread reruns are cheap on the free allocation, and decoders also differ slightly on unaffected clips.
- **Reach:** cv2 4.13 dates from 2026-03-16, before all baselines (July and August 2026). Image-dependent numbers in `RESULTS_REGISTRY.md` are affected, including accuracies, within-category correlations and the older shuffled 4AFC runs if run in this environment. Clean: AU measures, landmarks, and the readout ladder and delivery jobs run under cv2 4.11. Prompt-only findings stand.
- **Why the old gates missed it:** Nothing tested decoding, and frames were never hashed. Gate 3 of the delivery check caught it.

## 2026-11-04 — Gate 1 is read as the median; clips under 8 are a sensitivity check

- **Decision:** Keep gate 1 as median over clips of at least 8 tokens across the face, as run, with no change after seeing results. In A2 and A3, repeat each confirmatory analysis on clips at 8 or more, and report the share excluded. Gemma `single_face` has 90% of clips at 8 or more.
- **Molmo:** `single_full` passes narrowly (median 8.05, 55% of clips) and is not used for causal cue tests; `single_face` (median 12.96, 100%) is its route. Its native video route fails gate 1, so temporal cues are not testable on Molmo, and that is reported as a limit.
- **Why:** An every-clip rule would remove Gemma's only face routes because of a few small faces, whereas the sensitivity check exposes any dependence on them.

## 2026-11-04 — Family recovery result: partial pass, actor-prior null fails

- **Result of record:** `research/reproduction/same_clip_family_recovery.json`, 200 observers per condition, on the locked criteria (hash 4b0a8c3c). No threshold, grouping or test was changed after the run. Eight of 20 conditions pass. Three of the 12 failures are specs other than the primary one, and pooled was expected to fail.
- **Passes:** Family matrices recover planted observers at weights of 0.5 and 1.0 (r .80 to .85, sign .92 to .95).
- **Fails, cue side:** Weak sparse weights (0.25), dense weights, shared detector error (sign .896), and the human-like observer (r .78 passes, sign .83 fails, and .86 even with perfect detectors). So the matrix pattern is usable at human effect size, but the sign of a single family cell is not.
- **Fails, null side:** The actor-prior observer fails all three false-positive limits in the primary spec (.066 pointwise, .014 two-detector, .115 family-wise). Family-wise calibration is fixed for prior-only (.065) and not for actor-prior. Prior-only passes in the primary spec, narrowly (.0498, .0096), and misses pointwise at .053 with empirical noise and .051 with frozen ridge strength, which is the route a model takes.
- **Likely cause, not yet tested by a fix:** Cues are orthogonal to actor over all clips but not on the clips offering one option. The shuffle moves cues across actors and lowers that leakage (between-actor share of cue variance .27 against .33 observed), so the null is too narrow when actors differ in response.
- **Pattern score:** Separates a human-like observer from prior-only with power 1.0, and AUC at least .999, at half, one and two times the human effect. Size is .025 to .08. An observer sharing half the weights has power .55 to .97. This rests on simulated observers sharing true weights, and on independent noise.
- **Families plus singles:** All 10 cue-observer conditions fail (r .34 to .65). Adding seven singles at 11 cues loses what the families gained.
- **Consequence:** Human family cells stay provisional. Any change to the shuffle needs a new lock and new seeds, and this result stays on record as the failure of the first attempt.


## 2026-11-04 — Full forwards on all models; no cached scoring

- **Decision:** `CACHED_MODELS` is empty. Gemma 4, Qwen3-VL and Molmo2 all score by full forwards, so every model uses one scoring path. The 0.25 nat parity tolerance was not changed, and it no longer gates anything.
- **Evidence:** `research/reproduction/cache_parity_qwen3vl_bfloat16.json`, 3 clips on `single_face` and `video_face`. On the blind readout the worst gap per sequence was 0.127 to 0.249 nats, and the mean was 0.004 to 0.011. All of it sat at prefix length 1, on second tokens of multi-token lexicon words such as " sickened", " unem" and " melancholy"; length 2 was at most 0.0001. On MCQ the gap was at most 0.000001. Two repeats of a full forward differed by 0.0. Values cluster at one or two bfloat16 steps at this logit scale, which suggests rounding, but float32 was not awaited and that cause is unconfirmed.
- **Gemma 4:** the cached path raised a CUDA device-side index assert (job 39987786), which poisons the process, so a try and fallback cannot be used.
- **Molmo2:** the cached path was not tried.
- **Alternatives:** (a) Keep the cache on Qwen, which passed the tolerance and saves time; (b) wait for float32 and decide then.
- **Why:** Full forwards are exact where the cached path is not. The gap falls on lexicon terms, so it could differ between stimulus conditions and reach the contrasts under test. Identical scoring across models is worth more than the time saved.
- **Cost:** Qwen stays at about 0.37 s per forward. Cost figures in the A2 and A3 drafts use full-forward timings.

## 2026-11-04 — Cache parity under float32: the gap is rounding, decision stands

- **Result:** `research/reproduction/cache_parity_qwen3vl_float32.json`, same clips and routes as the bfloat16 run. Blind readout: worst gap per sequence 0.00005 to 0.00013 nats, mean 0.000003 at most. MCQ: 0.0. Repeated full forwards: 0.0.
- **Reading:** The Qwen position fix is correct. The bfloat16 gap of up to 0.25 nats was rounding between two compute paths, not a logic fault, which answers the cause left open in the entry above.
- **Decision:** Unchanged. Runs use bfloat16, where the gap is real, so all models keep full forwards.

## 2026-11-04 — Second attempt at family calibration, locked before it runs

- **Decision:** Run a post-hoc second attempt with a within-actor shuffle, prompted by the actor-prior failure of the first. It is not a replacement. First-attempt outputs stay unchanged and on record, and their hashes are in `research/reproduction/same_clip_family_a2_criteria.json`. New outputs carry the prefix `same_clip_family_a2`.
- **Fixed:** Thresholds (hash 4b0a8c3c), the family-wise limit of .081, families, pattern score, estimator, conditions and test levels all stay as they were. Seeds are new.
- **One change to a condition's route:** Frozen-lambda conditions now give each input the ridge strength fixed on the human matrix for that input, as a model would take it. The first attempt used the composite value on all three inputs. The same conditions also rerun on the frames models saw, where the human values differ.
- **Why within actor:** A pilot on synthetic cues only (60 observers per condition, 199 shuffles) compared three schemes. Within-actor gave actor-prior .041 pointwise, .005 two-detector and .083 family-wise, with power close to the first attempt. Within-cell was broken (.68 to .77 family-wise). Sign-flipping by actor was calibrated but lost power. No measured-cue recovery of this scheme ran before this lock.
- **Correction to the earlier stated cause:** Within-actor shuffling does not restore the between-actor share of cue variance (.27 against .33 observed), yet the pilot improved. That share alone therefore does not explain the first failure.
- **Order:** Human cells are read only after the recovery result is written. If actor-prior still fails, single family cells stay provisional, and the confirmatory RQ1 unit stays families and pattern score.


## 2026-11-04 — Shared option-free readout: candidate 3 on rung 1

- **Decision:** Prompt "In one plain word, with no formatting or punctuation, what is this person feeling?" with prefill "They feel", on all three models. It sets `BLIND_PROMPT` and `BLIND_PREFILL`.
- **Rule:** All three models pass rung 1, so rung 1 is the highest shared rung. Among candidates passing on every model, the ladder takes the one with the highest lowest median lexicon mass (`choose_shared`). A candidate is a (prompt, prefill) pair, so the rule picks one prefill and no deviation is needed.
- **Calibration:** 24 CREMA-D clips outside the analysis set, no labels or votes read. All candidates shown below pass coverage and image sensitivity where a number is given; "fails" is the model that failed coverage.

| Candidate | Gemma 4 | Qwen3-VL | Molmo2 | Lowest |
|---|---|---|---|---|
| 1 "in one word" / They feel | fails | .946 | .299 | Out |
| 2 "one plain word" / They feel | .819 | .975 | .640 | .640 |
| 3 "In one plain word..." / They feel | .803 | .977 | .680 | .680 |
| 4 "In one plain word..." / This person is feeling | .843 | .966 | .660 | .660 |
| 5 "Finish the sentence" / They feel | .405 | fails | .549 | Out |
| 6 "Finish the sentence" / They look | .615 | fails | .490 | Out |

- **Margin:** .02 over candidate 4, on 24 clips, so the choice between 3 and 4 is close. It reversed once Molmo reported; Gemma and Qwen alone gave candidate 4. Candidate 3 is also Qwen's and Molmo's own best; Gemma's own best is candidate 4.
- **Limit:** Molmo keeps .46 lexicon mass on a grey image against a median of .68 on clips, so a large part of its mass is not image-driven. Its image sensitivity still passes (100% of pairs, 100% against grey). Gate B's image checks remain the test of this.
- **Alternatives:** Per-model prompts, which the plan allows only if no rung is shared.

## 2026-11-04 — Second attempt fails: actor-prior still uncalibrated

- **Result:** `research/reproduction/same_clip_family_a2_recovery.json`, 200 observers per condition, on the lock in commit 6ec22f4. The within-actor shuffle did not fix the failure and made the null side worse. Seven of 20 conditions pass, against eight in the first attempt, and no null condition passes.
- **Null observers:** Actor-prior fails all three false-positive limits (.064 pointwise, .014 two-detector, .17 family-wise, against .066, .014 and .115 in the first attempt). Prior-only, which passed before, now fails at .053, .011 and .09. Its family-wise rate reaches .145 with perfect detectors.
- **Power:** Mostly unchanged. Sparse 0.5 keeps r .80 and sign .92; two-detector detection falls from .157 to .143 and family-wise from .053 to .039. Shared detector error now passes narrowly (r .78, sign .906). Human-like still fails on sign (.815). The change is not too conservative: it errs the other way.
- **Pattern score:** Still separates human-like from prior-only at all three strengths for families (power at least .995, AUC at least .999, sizes .035 to .05). At 1x and 2x a different-cues observer reaches .105 and .115, above .081. That observer is outside the pass rule, but it is a real weakness.
- **The pilot did not predict this.** Within-actor looked calibrated on 60 synthetic-cue observers (.017 and .083 family-wise) and is not calibrated on measured cues. A synthetic-cue pilot is not evidence of calibration here. The cause is not established.
- **Frozen ridge strength:** The route works as designed. `frozen_route` takes each input's value from the human matrix and never chooses on the observer, and tests confirm this. Calibration on that route does not pass. All frames, values 3, 3 and 10: prior-only misses pointwise at .0501 and actor-prior fails. Model frames, value 10: sparse 0.5 fails narrowly (r .75, sign .898), and prior-only fails family-wise at .085 and actor-prior fails.
- **Comparison of the two nulls:** With the primary spec, the first attempt has the lower family-wise rate on every null condition. Pointwise rates differ by little, and the second is lower on three (.048 against .053 with empirical noise, .0501 against .0509 frozen, .064 against .066 actor-prior). Where the spec has no actor control the second is much better (actor-prior family-wise .115 against .695).
- **Decision:** No third attempt is proposed. Single family cells stay provisional and are not confirmatory. The confirmatory RQ1 unit stays families and pattern score. The first attempt's within-category null stays the one of record for the primary spec.
- **Human cells, read after the recovery result:** The two nulls agree on five two-detector family cells on all frames: Excited, None of the above and Surprised with mouth open, Sad with brow raise, and Worried with brow lower. Family-wise, only Surprised with mouth open holds under both. Worried with brow lower holds only under the first, and Excited with mouth open only under the second. Coefficients are identical; only the null differs.


## 2026-11-04: RQ1 inference after two failed calibration attempts

Decided before any model matrix exists or any rotation result is read. Two attempts at family-wise calibration failed for actor-prior observers (.115, then .17, limit .081). There will be no third attempt: a further scheme chosen after two failures would be a search for a null that passes.

- Confirmatory RQ1 unit: the family pattern score, on the model-frames route with human lambda 10 (3 inputs frozen from the human matrix). Null of record for the primary spec: attempt 1.
- No model or human claim rests on a family-wise cell or a single family cell. Those are descriptive, reported in full and labelled exploratory.
- The score is not specific to the human cues. The different-cues observer reaches size .055 to .085 under attempt 1 and up to .115 under attempt 2. A positive score therefore supports "aligned with the human pattern", not "uses the same cues". That claim needs the RQ2 stimulus tests.
- Model frames, frozen lambda, sparse 0.5 narrowly fails recovery (r .752, sign .898). The cause of the calibration failure is not established.

## 2026-11-04: Correction to the RQ1 inference entry

The entry above names the pattern score on the model-frames route as confirmatory, but that route has no pattern recovery: `pattern` is empty in `same_clip_family_a2_recovery_model_frames.json`. All pattern sizes and power quoted so far are from all frames. The confirmatory status is conditional until that test exists.

Rule set before the test runs: use the existing criteria (size .05 plus 2 Monte Carlo SE, power .80), the attempt 1 null of record, human lambda 10, unchanged families. If the score passes on the model-frames route, it is confirmatory as stated. If it fails, RQ1 on natural clips is descriptive only, and the confirmatory test of cue use rests on RQ2. A failure does not license a new score, route or null.

## 2026-11-04: Pattern score on the model-frames route, result

The test the correction above asked for: `research/reproduction/same_clip_family_route_pattern_within_category.json`, 200 observers, 199 shuffles, families, run through `frozen_route` with lambda held at the human value of 10 on all three inputs. Criteria hash 4b0a8c3c. The pass rule is read on the composite input, as in earlier pattern runs.

- **Attempt 1 null of record:** size passes at all three strengths (prior-only .055, .03, .05; actor-prior .035 to limit .081). Power is .775 at 0.5x, which fails .80, and 1.0 at 1x and 2x. Different-cues size is .05, .03, .055, all within the limit. Half-shared power is .34, .83, .97.
- **Attempt 2 null, sensitivity only:** same pattern of results, and 0.5x passes at .815 with prior-only size .08. This does not change the verdict on the null of record.
- **Unresolved reading:** The rule above says "passes" without naming a strength. Read at the calibrated human effect (1x), the score passes. Read as all three strengths, it fails at 0.5x. Held-out gain selects 1x (simulated .0025 against .0038 real, next step .011). Split-half reliability puts the real effect near 0.75x (simulated .18 at 0.5x, .28 at 0.75x, .38 at 1x, real .277). Power at 0.75x was not run. Which reading applies is not settled here, and must be fixed before any model matrix exists.
- **Loss from all frames:** Power at 0.5x falls from 1.0 to .775, so all-frames figures overstated this route.
- **Limits:** Power of 1.0 assumes identical true weights and independent item noise. A positive score still supports "aligned with the human pattern", not "uses the same cues".
- **Loader:** `model_route` connects `frozen_route` to the rotation loader, for one clean complete run. It refuses partial runs, and stops if any clip has no usable response. No rotation or model result was opened.


## 2026-11-04: Strength rule for the RQ1 pattern score, and missing clips

Decided after the model-frames pattern results (`same_clip_family_route_pattern_within_category.json`: size passes at 0.5x, 1x and 2x; power .775, 1.0, 1.0) and before any model matrix exists or any rotation result is read. The earlier rule did not name a strength, so this closes a gap the coordinator left open. It is disclosed as written with the 0.5x, 1x and 2x results known.

- Reading only the calibrated 1x row would favour a pass, because real-effect estimates sit at or below it: held-out gain says 1x or a little above, split-half reliability says about 0.75x.
- Rule: run 0.75x once, under the same criteria, null of record, lambda and families. RQ1 is confirmatory only if size and power pass at both 0.75x and 1x. If 0.75x fails on either, RQ1 on natural clips is descriptive only. This can only downgrade the 1x reading.
- 0.5x is below both estimates. Its power of .775 stays reported as a limit: an effect that small would often be missed, so a null model result does not show absence of alignment.
- Half-shared power is reported with the result, since a model sharing only part of the human weights is much harder to detect.

Missing clips in the model run: a clip with no usable response is dropped from both the model and human matrices for that model, lambda stays frozen, and null draws are restricted to the kept clips. Every dropped clip is listed by label and actor. If more than 5 percent of clips are lost for a model, that model's RQ1 result is descriptive only.

## 2026-11-04: Strength rule result: the family pattern score is confirmatory for RQ1

The single 0.75x run the rule above set: `research/reproduction/same_clip_family_route_pattern_075x_within_category.json`, 200 observers, 199 shuffles, attempt 1 null of record, lambda 10 on all three inputs, families, criteria hash 4b0a8c3c, new seeds, scale fixed at the 1x value.

- **Verdict:** Pass. Size and power pass at both 0.75x and 1x, so the family pattern score on the model-frames route is the confirmatory RQ1 unit, subject to the 5 percent clip rule per model.
- **0.75x:** Power 0.995 against .80. Size .035 for prior-only and .06 for actor-prior against .081. AUC .999.
- **1x, earlier run:** Power 1.0. Size .03 and .035.
- **Different-cues size:** .055 at 0.75x, within the limit. The claim stays "aligned with the human pattern", not "uses the same cues".
- **Half-shared power:** .60 at 0.75x and .83 at 1x. A model sharing half the human weights is missed about 40 percent of the time at 0.75x. Power .775 at 0.5x also stands as a limit. A null model result does not show absence of alignment.
- **Attempt 2 sensitivity:** Same verdict on the composite input (power .995, size .04 and .06, different-cues .065, half-shared .63). On the second detector alone, actor-prior size is .085, above the limit. That input is not part of the pass rule.
- **Sequence disclosed:** The rule was tightened after 0.5x, 1x and 2x were known, and this pass is on 200 observers at one strength. Power here assumes identical true weights and independent item noise.
- **Still exploratory:** Single family cells and family-wise cells. Actor-prior calibration for cells is not fixed, and sparse 0.5 still narrowly fails cell-level recovery on this route.
- **Clip rule, as built:** `model_route` chooses lambda once on the human matrix over all clips. A clip is dropped only if no rotation gave a usable response. A clip usable in some rotations stays and is listed under `partial_rotation_clips`, because the rule covers only clips with no usable response, though such a clip keeps some position confound.

## 2026-11-04: Partial clips are dropped in the model route

Decided before any model run. A clip counts as usable in `model_route` only with a usable response on all 5 rotations, matching A3's rule and keeping position confound out. Partial clips leave both matrices, count towards the 5 percent limit, and stay listed with their rotation count. This replaces the last bullet of the strength rule result entry above.


## 2026-11-04: Vision gates G2 to G4, Gemma and Molmo (Qwen pending)

Run under cv2 4.11 per A1.1. Files: `research/reproduction/vision_gates_{gemma4,molmo2}.json`. Qwen full job 39981392 is queued, so Qwen has no gate result. Its 2-clip smoke is not a result, and anything below marked provisional comes from that smoke.

- **Gemma 4:** G2, G3 and G4 pass.
- **Molmo2:** G3 passes. G2 fails at bfloat16 (worst relative L2 .0406 against .01; float32 is exactly zero). G4 fails: monotonic, 2.28 nats at 100 percent, but flip rate 0 against .25.
- **Both failures stand.** Tolerances and thresholds were fixed before any model ran and are not changed. G4's "large" thresholds were set by the implementer, not by the brief, and Molmo's G4 failure rests on the flip part alone. That is disclosed, not a reason to relax it.
- **Consequence:** A2 as drafted requires G2 to G4, so Molmo is not eligible for the stimulus suite. Any route back in needs a dated rule written before new data, and must be disclosed as such.
- **G2 explanation is untested.** Two of 80 comparisons are non-zero; the gates run attributes both to foreign option sets of different length (SF12, FF20). The stored JSON holds per-layer aggregates only, so this attribution cannot be rechecked from the file. Sequence-length-dependent bfloat16 rounding fits, since masks block image-to-text and float32 is zero, but it is an inference. Diagnostic if Molmo clears RQ0: rerun those clips at bfloat16 with padded lengths, saving per-comparison rows. Deferred because the result only matters if Molmo survives RQ0.
- **Molmo answers "None of the above" on 40 of 40 gate clips**, accuracy 0. Logprobs still move toward the donor (+3.41 nats), so image content reaches the output distribution but not the argmax. Read RQ0 and any Molmo argmax measure with this in mind.
- **Gemma layers 24 to 41 reuse keys and values stored at layers 22 and 23.** Image-position patches at L24 or later change logits by exactly 0, so they are guaranteed false nulls. Patch at L6 to L23 only. No registered result is affected: the only registered ablation is Qwen L4, and `scripts/path_patching.py` output appears in neither the registry nor the paper. The script has no guard, so its default of all saved layers must not be used for Gemma.
- **Vision cuts:** Gemma needs both routes cut at L0 (.000 remaining; 42 percent from L1). Molmo from L1 leaves a mean of 11.7 percent. Qwen after LM layer 2 leaves 31 percent at bfloat16 and 46 percent at float32 (provisional). No cut at a later layer is a complete cut on any model.
- **Pilot ablation caveat:** Qwen L4 (5 of 180 flips) patched after LM layer 2. If the Qwen gate confirms this, that null covers an incomplete path and says less about the axes than it appeared to.


## 2026-11-05: Vision gates G2 to G4, Qwen

Job 39981392, run under cv2 4.11 per A1.1, script sha256 6327b6f8, the same script and rules as Gemma and Molmo. File: `research/reproduction/vision_gates_qwen3vl.json`, sha256 2f38aafb. This replaces the provisional Qwen line in the Gemma and Molmo entry.

- **Qwen3-VL:** G2, G3 and G4 pass at bfloat16 on all 40 clips. G2 and every G3 check are exactly zero. G4 is monotonic, 9.30 nats at 100 percent (95% CI 7.62 to 10.86), flip rate .55 against .25. The 100 percent swap equals a native donor forward exactly.
- **float32 did not run.** The stage ran out of GPU memory (74 GB in use), even limited to 8 clips of at most 6 frames, so no float32 G2 or G3 result exists. The job still exited 0, and the file's `verdict` lists bfloat16 only, so `pass: true` here covers less than it does for Gemma and Molmo. The script treats float32 as a numerical check on G2 and G3 and keeps the bfloat16 result on memory failure, and A2 names no dtype, so the pass stands, with this disclosed.
- **No float32 rerun.** Its purpose was to tell rounding from a real leak in a non-zero bfloat16 result, as for Molmo. Qwen's bfloat16 result is exactly zero, so there is nothing to tell apart. The evaluation dtype is bfloat16.
- **Consequence:** Gemma and Qwen are eligible for A2 on the gates. A1 is still required for each model.
- **Vision cuts, 12 clips, bfloat16:** Cutting image positions after LM layer 2 leaves a mean of 27 percent of the image effect (median 24, range 18 to 65). The smoke figure was 31 percent. The smoke's float32 figure of 46 percent has no full-run counterpart and stays unconfirmed. Cutting either vision route alone leaves about 100 percent (main 1.03, deepstack 1.03; single deepstack levels .98 to .99), so the routes are redundant and a cut must take out both.
- **Pilot ablation:** This confirms the caveat. Qwen L4 (5 of 180 flips) patched a path that still carries about a quarter of the image effect, so that null says less about the axes than it appeared to. It remains a pilot.
- **Descriptive:** On the 34 clips with the donor label in the options, a full swap moves logprob +14.55 nats toward the donor label. Gate-sample accuracy falls from .275 on the own clip to .05 on a full swap. These 40 clips are a gate sample, not an RQ0 result.
- **Qwen A1 runtime:** Arrays 39982137 and 39982138 have a 12 h limit, and `scripts/evaluate.py` cannot resume, so a timeout loses the task. The only timing on this configuration (composite grid, 16 frames, 20 sequential samples, 243 items) is the August baseline, job 33520827, at 7 h 47 min, under the older decoder. A Slurm limit cannot be raised again once lowered, so it stays at 12 h. Qwen has not run this rotation path before; only Gemma and Molmo have.


## 2026-11-07: A2 frozen before A1 is read

The user accepted the four open choices and gave full autonomy. An independent audit found 14 faults before freezing, among them B5 duplicating B4, most of the null rule uncoded, and a shard resubmission that would have written all items to one file. A second audit found that the A3 path would have made every verdict Inconclusive, and that the dose check passed on noise. All are fixed; the appendix to the draft lists them.

- **Why freeze now:** A1 is waiting on the queue, and freezing before reading it is stricter than the draft required.
- **Consequence:** 8 of 16 contrasts cannot reach Null, or 10 of 16 on Qwen, and 6 of 14 predictions. Those cues read as a match, an opposition, or Inconclusive. A2 cannot show that a model ignores them.
- **Recovery** was rerun on the frozen code and is unchanged. It shows that contrasts are recovered at large effects, not power at realistic ones.


## 2026-11-07: Natural-clip RQ1 under each RQ0 outcome

Decided before any A1 result was read. The natural-clip RQ1 route uses A1's composite-grid rotations, and no rule covered a model that fails A1. This closes that gap.

| A1 | A3 | Natural-clip RQ1 |
|---|---|---|
| Pass | Pass | Confirmatory, subject to the 5 percent clip rule |
| Fail | Pass | Computed and reported as descriptive. The grid limited that input, so the pattern score cannot carry a claim |
| Pass | Fail | Computed and reported as descriptive, pending the inspection the A3 table requires |
| Fail | Fail | Computed for the record, with no claim. No RQ1 to RQ5 claims for that model |

`model_route` runs once per model in every case. Rows 2 to 4 change only how the score is read. A later analysis on `single_face` would be exploratory, or needs its own amendment before data.

RQ0 text says no later RQ runs on a failing model. The frozen A3 table is the later and more specific rule, so it governs.


## 2026-11-07: Source check after the A2 freeze

A full read of the manuscript's references found that P7, P12 and P13 cited sources that do not carry them, that no cited source tests shuffling, and that Gold et al. 2013 and a VLM study point the other way. A2 has not run, so this is logged as a pre-data deviation in A2.

- **Decision:** Predictions, family and code stay frozen. Changing a prediction after the freeze would be a worse fault than a weak one, and the evidence grades are corrected openly instead.
- **Why not drop P12 and P13:** They stay in the family, and removal would change the multiplicity correction after the freeze. Their reading is limited by the deviation.
- **Also:** The audit claim is softened to "several", since 3 of 8 is not most. A no-image control in Hallmen et al. was missed in earlier notes. Nature Human Behaviour cannot take this as a Registered Report, so it would be an Article with a reporting summary.

## 2026-11-07: Freeze A4 before A1 is read

The queue allowed it, so A4 was frozen ahead of A1, which keeps the choice of statistic and thresholds independent of RQ0.

- **Decision:** Residual CFA stays confirmatory and the V1 pilot's thin pass is disclosed as a family flag. Six dependent scripts are pinned by per-file hash in the amendment, not added to `DESIGN_FILES`, because that would change the design hash and need a further recovery run for no gain.
- **Why not count recovery as clean:** Two accuracy cells at conversational 0.25x are exempt, at .85 and .62, so the amendment makes no accuracy claim there.
- **Error caught at the freeze:** a commit gave run 3's file the hash of run 4's. It was corrected before the tag.

## 2026-11-07: G7 becomes a scoped limit, resting on Stage 0

Draft A7 found that RQ3's literal test cannot fail: under a complete cut the output is the same for every image, so a cue effect there is zero by construction. Depth inside the language model is not testable on either eligible model, and no site has yet been shown complete on `single_face` or on the blind readout, since G2 to G4 ran on the legacy input.

- **Decision:** RQ3 is reported in the main paper as a scoped limit, resting on A7's Stage 0 table (about .71 GPU-hours, upper bound). The route arm is an optional supplement. This uses the allowance in `GOALS.md`.
- **Why not on cost:** compute is not the reason. The reason is that the literal test is vacuous and a route split has no human reading.
- **What would change this:** a pass on Stage 0's region test would give a non-vacuous cue-level answer, and G7 would be reopened by a dated entry.
- **Open:** whether a block of a complete cut meets G7's wording goes to A7's audit. If it does not, A7 is Stage 0 plus "not testable". A7 is not frozen, and its recovery is specified, not run.
- **Note on an earlier reading:** the stored `fraction_of_image_effect_left` is not a share, so ".93 remains" is wrong on Gemma, and reading routes as redundant fits Qwen but is not proved by the stored rows.

## 2026-11-08: A6 keeps its named results and gives up its cue-absent nulls

A6 recovery run 4 (design `c1961048...`) fails only on the Stage 3 nulls and on adjacency over all pairs. The named results recover at .91 or more with no false positive over .05.

- **Decision:** the nulls Not this cue and No tested feature stay in the table, but a model that reaches one is reported as Inconclusive on the cue question. Adjacency on all pairs is descriptive. The partner check stays, with the audit's Happy rule reported as a sensitivity.
- **Why not loosen the margin:** that would move a threshold after seeing a failure. The nulls fail even at no actor-by-region noise (.62 and .70), so the shortfall is in the design's power, not the noise setting.
- **Why run A6 at all:** a shared error that carries or opposes a named cue is recovered at .99, which is the cue-targeted test G8 asks for.
- **Still before freeze:** the cluster items (geometry and weight pins, first-frame AU check, decoder preflight, a mechanics run) and the proposed values in the block.

## 2026-11-08: A5 withholds balance verdicts in small families and keeps its power failures

A5 recovery run 3 (design `228bdf48...`) failed five checks. Recalibrating the balance-zero observers on B itself, rather than on mean Phi, removed a small real offset but left the B false positives in one- and two-cell families at .08 to .12 under portrayal-gain SD .5. An oracle default changed nothing, so the cause is skew from gain heterogeneity in small families, not dependence between actor rows.

- **Decision:** `min_balance_cells` = 4. Below it, Face, Default and Even are withheld and the verdict is Inconclusive (`balance_small_family`). Four is the only size tested at which every true-null rate was at or under .054; three was not tested, so it is not allowed.
- **Run 4** (design `df4583f0...`): every false-positive check passes. Two power checks fail at signal 2, where Inconclusive reaches .226 at Phi .5 and .398 at Phi .7, against .20. Both fail only into Inconclusive (`balance_unresolved`), with no wrong named verdict over .10. They stay recorded as failures, with the power table.
- **Why not move a limit:** .07 and .20 are unchanged. The scope rule changes what A5 may claim, not any threshold, and it was set from evidence written down before any A2 cell was read.
- **Cost:** if RQ0 or a gate removes a cell from a family, that model gets no balance verdict from A5.

## 2026-11-08: A4 human ceiling uses a related estimator, disclosed not changed

Writing Supplementary Note 1 found that A4's human noise ceiling uses pooled fits at ridge 1.0 for every dataset (`a4_analyse.py:360`), while the human target is the mean of per-subject fits at the selected ridge (0.1 for basic). So R_H is the reliability of a related estimator, not of the target itself. A4 is frozen, so the code stays. The corrected values are reported as approximate, with this stated in the methods and in Supplementary Note 1, beside the uncorrected values that the decision rule uses.

## 2026-11-08: EU-Emotion permissions settled

The user confirmed that the team controls EU-Emotion and its creators are collaborators, with full permission for public item-level norms and for in-memory edits of clips. NEEDS_INPUT item 7 is closed. The norms file stays public. Item IDs may now appear in public files. Videos, frames and edited clips stay out of the public repo anyway: they are large, and keeping the rule simple avoids mistakes with the other stimulus sets (RMET, FACSHuman renders), whose licences differ.

## 2026-11-08: A2's frozen sign-flip test is liberal under one kind of skewed null; disclosed, with a fixed stricter-threshold sensitivity

After A5's small-family finding, the frozen A2 test (actor sign-flip, Westfall-Young step-down maxT within model and route, exact 2^17 flips, code at tag `a2-freeze`) was checked under the same kind of null. The check ran synthetic cells in A2's format over the real 243 items and 17 actors, 1000 replicates per cell (`research/scripts/a2_gain_skew_sim.py`, output `research/reproduction/a2_gain_skew_sim.json`, single-contrast check `research/scripts/a2_gain_skew_single_column.py`). No A2 cell had been run or read.

- **Exact where it should be:** with no per-actor gain, family-wise error per route is .040 to .055. Gain alone (`sharp`) and symmetric gain-scaled noise (`hetero`) stay at .043 to .055.
- **Liberal under a skewed zero-mean null with its long tail opposite the prediction:** each edit removes evidence in proportion to the actor's log-normal gain, offset so the mean actor effect is zero. Per-route family-wise error is then .091 (`single_face`) and .098 (`video_face`) at gain SD .3, and .137 and .130 at gain SD .5, for the stronger skew (k = 2). For the weaker skew (k = .5) it is .054 and .075 at gain SD .3, and .082 and .093 at .5. With the long tail on the predicted side the test is conservative (.016 to .040).
- **Why maxT does not help:** every contrast shares each actor's gain, so the columns are strongly correlated and the step-down adds little protection. A2's families are fixed at 10 and 6 contrasts, so A5's small-family scope rule does not transfer.
- **Decision:** A2 stays frozen and its verdicts stay primary, as written. This is disclosed as a limit in the methods. The sensitivity below is fixed now, before any A2 cell exists: for every Supports verdict, the paper also says whether the contrast's step-down p is under .01. In the worst simulated case (k = 2, gain SD .5), per-route family-wise error at .01 is .046 and .044, while .025 and .02 do not hold (.095 and .080). A verdict that holds only at .05 is reported as not robust to this null. The two-sided Opposes test was not simulated; it takes absolute t, so it always sees the liberal tail, and the same .01 reading is applied to it.
- **Not adopted:** a studentized bootstrap-t brought the single-contrast rate from .106 to .074 at 8 actors, which is still over .07. It is not used.
- **Unknown:** whether real portrayal gain is skewed this way, or this large, is not known. The simulation sets bounds; it does not estimate the size.

## 2026-11-08: A5 balance verdicts become descriptive; evidence classes carry the confirmatory claims

Run 6 (design `fd20495b...`) tested a per-actor gain-heterogeneity guard. The estimator tracks the true spread (mean .34 at gain SD .3, .55 at .5), and a guard at .4 would have brought the gain .5 shared-family false-positive rate to .022. But it fired on 12% to 66% of cells at the validated gain .3, mostly because 17 actors give a noisy SD even for a perfect estimator. So it was dropped, as the stated rule required, and the estimate is reported only. Run 6 otherwise matches run 5: `shared_family_gain0.5` fails (.094 any column, .072 own column), and three power checks fail into Inconclusive.

- **Decision:** option (b) of the draft. Face, Default and Even leave A5's confirmatory claims and are reported descriptively, beside B, Phi and the gain estimate, labelled as not error-controlled under skewed portrayal gain. The evidence classes carry the confirmatory claims. Every failure stays on record.
- **Why not freeze with an exception:** the draft says a false-positive failure blocks the freeze, so freezing anyway would make the rule mean nothing. Calling the failed observer unjudged now, after it failed, would be post hoc.
- **Why not more units:** A2's data has 17 actors.
- **Order:** decided before any A2 cell exists.

## 2026-11-08: A1 errored trials, settled before any A1 file is read

A dry run of the post-A1 runbook on synthetic files found that the frozen `research/scripts/analyse_rotation.py` raises `KeyError` when a trial errored, because `scripts/evaluate.py` writes such trials with `prediction` and `correct` set to None and no `response_distribution`. Whether any real trial errored is not known, and nobody has looked.

- **Primary estimand:** unchanged. `bool(None)` is False, so an errored trial already scores as wrong, as A3's text says A1 does.
- **Secondary p_target:** an errored trial counts as 0 mass on the target, which is the same no-vote treatment. This is done by a wrapper, `research/scripts/analyse_rotation_run.py`, which checks the frozen script's hash, supplies an empty distribution, and counts the errored trials per model, condition and rotation in `rotation_errored_trials.json`. With no errored trials, its output is byte-identical to the frozen script's.
- **A trial missing between files** stays a hard stop. It means a job problem, to be fixed by a rerun, not by analysis.

## 2026-11-08: A7 audit closes block admissibility (pre-data)

The A7 audit (ROADMAP 0.12) took the stricter reading of the question left open on 2026-11-07. A block of a complete cut, or a token set, is not itself a cut and does not meet G7's wording. So RQ3 rests on the complete exit cut alone. The route and token arms survive only as an optional secondary decomposition of a complete exit cut and are never reported as an RQ3 result.

- **Complete cut, numeric:** all 24 calibration clips and all 106 unrounded word logprobs within 1e-3 nats of the image-free reference. One word on one clip over the limit fails the site.
- **Not testable:** any site not run, failed, or without output counts as not shown, and RQ3 is reported as "not testable" there.
- **No look at A2:** any Stage 1 scope decision must be in this file before any A2 analysis output is opened, or Stage 1 does not run. Extra runs conditioned on A2 verdicts are exploratory only.
- **Endpoints:** every cell of an item comes from the same A7 job, unrounded; A2's stored cells are a descriptive cross-check.
- **Timing:** A7 must be frozen (tag `a7-freeze`) before any full A2 cell is read, or A7 becomes exploratory. Its code, tests and CPU recovery are local work to finish before then.
- Design hash after the audit: `9e40cfcf...50bb09`, checked independently by the coordinator.

## 2026-11-08: A6 local items closed (ROADMAP 0.11, pre-data)

- **Recovery run 5** reran on the new binding hash (`41aa6ee5...`) after the code change and matches run 4 in every table. It still fails on Other cue, One-way other cue, Spread and Global face, as before. The decision already taken on 2026-11-08 stands: the design runs with those observers named as unrecoverable, and their verdict rows carry no claim. No threshold moved.
- **Stage 3 nulls** are reported as Inconclusive (`stage3_null_no_claim`); `verdict()`, which recovery judges, is unchanged.
- **Adjacency on all pairs** is descriptive; its failure (.148 and .152 against .10) stays on record under `checks_descriptive_not_judged`.
- **[proposed] values** confirmed as written, no number changed: `shared_margin`, `cue_margin_fraction`, `outcome_reference`, `reference_check`, `text_neighbour_rank`, `first_frame_au_ratio_max`. Confirmed by the coordinator before any A6 model output exists. The mid-face landmark list stays proposed until the cluster check.
- **Mechanics run** goes before the freeze, the conservative order.
- Design hash `1554afc0...60847`. Open items are cluster only, listed in the draft's Freeze section.

## 2026-11-08: A7 Level 2 recovery failures ruled (pre-data, before freeze)

A7 recovery Level 1 passed; Level 2 failed 5 of 18 judged observers (numbers in `PREREG_A7_DRAFT.md`, Recovery). Ruling, following the A5 precedent of narrowing a claim rather than moving a threshold:
- **Riders (Additive, Synergic, Opposed) become descriptive.** The carrying verdicts recovered at 1.0 and stay confirmatory. The rider failures come partly from recovery drawing independent noise for TE, PE_A and PE_B; that construction is not changed to make them pass.
- **No effect to carry stays confirmatory with the TE margin unchanged.** It fails safe (Inconclusive, never a wrong named verdict), so its recovery reach is reported beside it. Widening the equivalence margin would make a null claim easier and was rejected.
- Freeze still needs: an independent code-against-text audit, a `## Code hashes` section, the design hash restated, then tag `a7-freeze`, all before any full A2 cell is read. Ladder field names used by the region test are cluster items.

## 2026-11-08: A7 frozen (tag `a7-freeze`)

A7 is frozen before any full A2 cell is read. Recovery was rerun on the pinned code: Level 2 equals the earlier run in every value, Level 1 differs only in timing. The Level 2 rulings above apply unchanged. Code hashes are in the draft's "Code hashes" section and are checked by `a7_design.check_code_pins` before any A7 analysis runs. The recovery outputs are pinned in `scripts/reproduce.py`. Open items are cluster only: Stage 0, ladder field names, image-token counts, code sync.

## 2026-11-09: CFA renamed Cue Effect Alignment (CEA)

"Causal Feature Alignment (CFA)" is the name of an unrelated WACV 2024 training method (Venkataramani et al.). On the user's instruction (NEEDS_INPUT 9, option b), the paper, the theory note, the plans and the figure labels now say Cue Effect Alignment (CEA). The quantity, its code and every threshold are unchanged. Frozen files are not edited: PREREG_A2, A4 and A7, the pinned scripts (`scripts/a4_*.py`, `scripts/a7_*.py`), code identifiers (`SESOI_CFA`, `cfa_identifiability.py`) and JSON keys (`cfa`, `cfa_mean`) keep CFA, and the Methods says so where the estimand is defined. Dated records (DECISIONS, LIT_CHECK, citation_check, RESULTS_REGISTRY) keep the name they were written with. The file `research/theory/causal_feature_alignment.md` keeps its name so frozen references resolve.

A search for the new name (2026-11-09, web, standard) found no prior use of "Cue Effect Alignment". It found a close relative to read before submission: CALM (arXiv 2605.25256), which scores LLM–human process alignment as the cosine between cue-weighting coefficients estimated from observed decisions. That is the observational counterpart of CEA, and Proposition 4 and Theorem 1 of the theory note are the reason CEA uses randomised cues instead. Snippet level only; not cited until read (LIT_CHECK recheck 2026-11-09).

## 2026-11-09: Qwen A1 array throttle raised from 2 to 5

The user reported the `cas_*` jobs finished and asked for the free capacity to be used. `scontrol update ArrayTaskThrottle=5` on 39982137 and 39982138 (our own jobs; no resubmission, so queue age is kept). Scheduling only: no file, setting or analysis changes. The Phase 2 sync still waits for both arrays to finish, because pending tasks read the project tree at start and the frozen job scripts hard-code that tree; running Phase 2 from a separate copy would mean running edited job scripts, so it was not done. Interactive QOS (`intr`: 1 h, 3 nodes, 1 job) is used for short jobs that need no synced code.

## 2026-11-09: second randomised human dataset

`research/SECOND_DATASET_CHECK.md`. Liu et al. 2022 Experiment II (Mendeley Data 10.17632/dr853shk56.2, CC BY 4.0) is public: 20 Western observers, the same 1,200 random GFG animations, 7AFC on Snoek's labels. Both files downloaded to `data/external/liu2022/` (gitignored), sha256 equal to the repository's (parameters 79e24df6..., responses 52602f37...). Structure only was inspected: 42 binary AUs per trial (1 to 6 present) with peak amplitudes and 75-frame sequences; responses coded 1 to 7. No response distribution was examined. A replication amendment A9 is being drafted; it must be frozen before any model sees a Liu render. Chen et al. 2024 (OSF 3m95w) is probably Snoek basic again; being checked. Skog et al. 2023 is a pixel-space supplement only.

## 2026-11-09: benchmark leak audit is a methods note, not a headline

`research/BENCHMARK_LEAK_AUDIT.md` (script, JSON, 19 tests). Of 11 public affect benchmarks checked from annotation text, none has this study's confound (constant answer position plus one option set per label) in the order its own evaluation code presents. HumanVBench's released files put the answer last in every 5-option item (corrected p .011 to .039; run-time shuffling unknown, code not found); Face-Human-Bench stores the answer first but its evaluation script rotates options. Text-only baselines (answer prior, majority class, option set) beat nominal 1/k chance by up to 32 points in several benchmarks. The paper reports this as a methods recommendation (report text-only baselines beside 1/k) in the Discussion, not as a field-level confound. Any contact with benchmark authors is the user's.

## 2026-11-09: A8 frozen (tag `a8-freeze`, design text)

A8 adds Qwen3-VL-32B and Gemma 4 31B through the frozen pipelines, with its own Holm families; it cannot change any frozen verdict. Frozen on the design text (hash 95dd41b5) before the Qwen3-VL-8B A1 result was read, after an independent audit (21 findings), a re-check (R1 to R6) and a final check. The A3 wrapper reproduces the frozen summary hash exactly on the cluster; both weight copies match Hugging Face file by file. Code pins, the GPU A1 equivalence test and timing smokes are a dated pre-data step before any A8 output. Gemma 4 31B is on the lab project store with the user's approval (2026-11-09).

## 2026-11-09: A9 lead decisions (draft entry, before the freeze)

A9 (`research/PREREG_A9_DRAFT.md`) repeats A4's confirmatory test on Liu et al. 2022 Experiment II. Lead decisions, recorded before any model saw a Liu render:

1. Design B (each configuration on all four Western faces, averaged), with the `frame_max` set as secondary and descriptive.
2. Face independence is tested, not assumed: recovery adds design B with face-correlated noise at rho .25 and .5. General rule, stated before recovery run 2: if B fails under correlation, the claim is narrowed to the conditions that pass, and thresholds never move.
3. Response-code order from Liu's `PMI_exp2.m`, Chen et al.'s identical order and the AU signatures; corroborated by Liu-to-Snoek row matches (largest on the diagonal for all seven labels) and the Chen trial-level match (1.000). No further fetch.
4. The "Open" and "i" AU suffixes are disclosed as unverified.
5. Gender asymmetry kept (no gender in the human fit; rendered gender on the model side, as A4's frozen code), disclosed.
6. Liu against Snoek basic WC is a descriptive yardstick only.
7. The Liu file is used as released (323 stimuli with 5 or 6 AUs), disclosed.
8. Narrowing by check, **taken after recovery run 2's result was seen.** Under face-correlated noise B passed every decision check and failed only pair-swapped estimation accuracy at 0.25x. Decision 2's first operationalisation (a scope label by r_star; with r_star = 0 it would have placed every model outside the validated conditions) was replaced by: all decisions stay confirmatory; the 0.25x accuracy claim is withdrawn under face-correlated noise; each model's face-shared correlation and the reading the replaced rule would have given are reported beside its decision. The replacement is more favourable to confirmatory decisions. The replaced text (block `b548bc82`) was never committed; `a9_recovery_run2.json` carries its hash.

After the independent pre-freeze audit (`research/reviews/a9_audit.md`): the replication rule was fixed before data (comparator: the same model's A4 basic_WC decision; fixed wording per outcome pair; Inconclusive on either side reads "replication not testable"; A9 is never called independent of the GFG platform), and `a9_analyse.py` now hashes every input and refuses unpinned target, ceiling and detector files. Design hash and code pins are in the draft; recovery was rerun as run 4 on the final code. A9 cannot change any A4 verdict.

## 2026-11-09: RDS file quota filled by another project's job; this project's jobs held

At 18:21 the file count was 1,033,846 and rising about 3,700 a minute (997,099 at 17:50). The cause was not this project: `hel-c3-prefetch` (job 40470212, `~/rds/hpc-work/helsinki_cosmos`) was unpacking a container image into `tmp/` on RDS. All of this project's pending jobs were held (`scontrol hold`). With the user's approval the prefetch job was cancelled at about 18:25, and the user ran the removal of its leftover build directories (about 51,000 files), which its own script deletes on success. The count reached 1,048,542 of 1,048,576 before the cleanup and 997,449 after it (19:20). A9 render tasks 6 and 7 hit their time limit while writes failed; their `.partial` files (this project's own) were removed and the two tasks rerun as 40473504. All held jobs were released. No output of this project was lost or read. Note for that project: point `APPTAINER_TMPDIR` at node-local scratch, not RDS.

## 2026-11-10: A7 Stage 1 scope, recorded after Stage 0 and before any A2 analysis output exists

Taken under PREREG_A7 "When Stage 1 runs at all". No A2 cell has been written yet (A2 jobs 40468625 and 40468626 are still pending), so nothing in A2 has been opened. The decision rests only on the two Stage 0 tables (RESULTS_REGISTRY, A7 Stage 0) and compute.

- **Route arm: run, on Gemma 4 and Qwen3-VL**, conditional on the preconditions applied by code: RQ0 passed (both did, A1 and A3), gates G2 to G4 and delivery (both passed), Gate B and the sham for that model and route. If any fails for a model, its route arm is not run and is reported as not run with this entry's date. Cost about 1.06 GPU-hours per model, endpoints in the same job. It is a secondary decomposition of the complete exit cut, for the supplement; RQ3 stays "not testable beyond the interface" either way.
- **Token arm: not run** on either model; Stage 0 did not admit it (region test failed: Gemma `leak_over_limit`, Qwen `token_map_failed`).
- `DECISION_DATE=2026-11-10` is the value passed to `slurm_jobs/study3_a7.sh` for Stage 1.

## 2026-11-10: A6 closed as a limit; its first-frame check blocked the freeze

A6's own pre-freeze rule (`PREREG_A6_DRAFT.md`, "Fixed before freezing", item 6; `first_frame_au_ratio_max` .50, confirmed 2026-11-08 before any model output) requires the first-frame to apex ratio of AU9 and AU10 to be at or under .50 for every detector. ME-GraphAU's AU10 gave .801 (RESULTS_REGISTRY, A6 pre-freeze cluster checks), so `first_frame_blocks_freeze` is true. A6 is therefore not frozen and not run, and ROADMAP 2.5 is closed as a limit by its own rule.

- **No threshold moved, no detector dropped.** GraphAU outputs probabilities with a high resting level (first frame .505, apex .631), so its ratio may say more about that detector's scale than about expressive first frames, and LibreFace's AU10 occurrence column is not on a ratio scale at all. Both points are recorded, not used: the rule names every detector, and arguing a detector out after seeing the value would be choosing the rule by its result. A6's recovery showed what the check guards against: with a first frame keeping .8 of what its fill should hide, Same cue fell to .47 (`PREREG_A6_DRAFT.md`, recovery table).
- **Consequence for the paper.** RQ5 is named as future work, as the Discussion outline already provides ("Only if A6 freezes before its data and finishes. Otherwise named as future work"). No CREMA-D model output exists; none was produced.
- **Jobs.** The A6 weight-manifest jobs 40595461 and 40595462, no longer needed, were cancelled before they ran. The A6 outputs above stay on the cluster as this project's own records.
- **A redesign** (for example a fill taken from a neutral clip of the same actor rather than the first frame) would be a new amendment written and frozen before any data, not an edit of A6.

## 2026-11-12: EU-Emotion working set; the seven unmatched items are closed

The user confirmed that EU-Emotion's creators are collaborators and that the copy we hold is the set supplied for this work. So the seven workbook items with no clip are settled for the paper: they exist in that set only as unedited originals, and the clip list, which takes edited cuts only, leaves them out. Nothing remains to ask the authors (outline item 16). The frozen designs keep the 243 edited clips and do not substitute the originals, which are trimmed differently. With public item IDs permitted since 2026-11-08, the seven are now listed by ID in `research/reproduction/eu_missing_items_check.json`.

## 2026-11-12: A2 rulings after an independent code audit (pre-data)

An independent audit of A2's frozen code against its text found no change to the code or hashes needed, one ambiguity that could change a verdict, two ways the single run could fail or mislead, and several reporting gaps (`research/reviews/a2_code_audit.md`). No A2 cell exists. The rulings are appended to `PREREG_A2_DRAFT.md` as a dated pre-data deviation, which changes no hash.

- **The verdict-level one:** the fill rule now applies to Opposes as well as Matches, the stricter of the two readings the text allowed. An Opposes verdict on a masked cue stands only if the other two fills share the neutral fill's sign. This can only turn an Opposes into Inconclusive.
- **Run safety:** a torn cells line is repaired by removing only unparseable lines, logged, and recomputing them; cells are checked for model identity by pixel shape; a run with a missing gate input is void. `research/scripts/a2_prerun_check.py` does the checks and records every input's sha256 with the run. The cluster's six gate files were checked equal to the committed copies today.
- **Reporting:** 90 percent equivalence intervals and the shuffles-overall table come from `research/scripts/a2_declared_extras.py`, which uses the frozen functions and refuses if an interval does not reproduce the frozen equivalence result. Failed cells are not rerun. The remaining gaps are disclosed as limits.
- **Why not change the code:** it is frozen and correct for what it computes; every ruling either reads its output more strictly or adds a declared calculation beside it.

## 2026-11-12: A5 rulings after an independent code audit (pre-data)

The audit (`research/reviews/a5_code_audit.md`) found that the code which will run implements A5's final rules and evidence-class definitions on the real A2 cell format, with every pin intact. It found three input mistakes that would crash the single run or silently change it, and some reporting gaps. No A2 cell exists. Rulings are appended to `PREREG_A5_DRAFT.md` as a dated pre-data deviation, outside the hashed block and the code-hash section, so no hash changes.

- **Input errors void the run, they are not results:** a model with no pulled cells (which would also shrink the other model's step-down families), A1 or A3 not reading True, and a route with no ok original cell. `research/scripts/a5_prerun_check.py` checks all three, and the human norms hash, before the run.
- **Reporting:** word share, null-evidence reasons, flags, chain without intervals, lexicon mass from A2's output, Absent with E*'s interval ("below the margin" where it excludes 0), and survival beside every Shown cell.
- **Why not change code:** it is frozen and computes what the text says; the rulings fix inputs and readings before data.

## 2026-11-12: A4 rulings after an independent code audit (pre-data)

The audit (`research/reviews/a4_code_audit.md`) found the frozen code byte-identical to the tag and matching the text on the estimand, inference, thresholds, decision rule and Holm. It found two inputs that could change a verdict in an unusual case (a missing family model shrinks Holm; a non-finite log probability gets the smallest p-value), several ways the single run could fail or silently lose stimuli, and reporting gaps. No A4 output exists. The rulings are appended to `PREREG_A4_DRAFT.md` as dated pre-data deviations; the design hash is unchanged (`12c454da`).

- **Verdict-level:** the Holm family is fixed at the two named models, enforced by requiring all 12 complete shards of both before the run; rows with non-finite log probabilities are not usable and are removed in a filtered copy before the run, so their stimuli leave the analysis and count toward the 5 percent limit.
- **Conservative clarifications:** where Aligned and Not aligned both hold, which needs the point estimate above its bootstrap upper bound, the result is reported Inconclusive; R_S is stated as the Spearman-Brown stepped value.
- **Run safety:** shard completeness and uniqueness, inputs at pinned bytes, a gates file built by script from the frozen outputs (`research/reproduction/a4_gates.json`), and single-threaded BLAS, all checked by `research/scripts/a4_prerun_check.py`, which records every input's sha256.
- **Also appended:** the ceiling-estimator disclosure of 2026-11-08, quantified by the audit at .0003 or less on the basic ceilings.
- **Correction to my own text, same day:** the residual noise-ceiling simulation added to Supplementary Note 1 this morning corrects the point estimate, not the bootstrap upper bound that the Not aligned rule corrects. The note and the registry row now say so, and cite recovery's boundary check (at most .026) as the evidence for the rule as applied.

## 2026-11-12: A7 Stage 1 route arm submitted before A2's output exists (scheduling only)

The route-arm GPU jobs are submitted now, so that they gain queue age while the A2 and A4 jobs wait. Nothing in the run depends on A2's results: it reads its own Stage 0 table and the pinned geometry, with `--decision_date 2026-11-10`, the entry that scoped Stage 1. No A2 cell or analysis output exists, so none has been opened.

- **Preconditions** (RQ0, gates and delivery, Gate B and the sham, per model and route) are applied by A7's analysis code when A2's output exists, as `PREREG_A7_DRAFT.md`, "When Stage 1 runs at all", provides. Where one fails, the verdict is A7's own "Not tested", and those cells carry no verdict. This replaces the 2026-11-10 entry's wording "is not run" for that case; no threshold, arm or estimand changes.
- **Cost:** about 1.06 GPU-hours per model as an upper bound, on the free SL3 allocation, in 59-minute tasks.

## 2026-11-12: A9 timing smokes submitted (scheduling only)

A9's freeze checklist step 4 needs RQ0 and A4's gates. Both are settled: A1 and A3 passed on all three models (2026-11-09), and `research/reproduction/a4_gates.json` (scripted from the frozen outputs, 2026-11-12) has Gemma 4 and Qwen3-VL eligible and Molmo2 not (G2 to G4). So the timing smokes went in at about 22:50, to gain queue age while A2 and A4 wait: Gemma 40843619, Qwen 40843620, 40 cells each on shard 0, 30-minute cap, QoS `gpu2` (not `intr`, which the user has given to another project's agent). Before submission, on the cluster: every A9 and A4 run-path file and `src/` equal to the committed copies by sha256, the manifest equal to its pin (`4b2f04ae...`), and 40 render tars present. Smoke cells go to `cells_{model}_smoke_0.jsonl`, beside the real cells, and stay out of the analysis, as A4's did. The scored runs follow once a smoke has given its timing, as step 4 orders; only status, seconds and memory are read from a smoke.

## 2026-11-12: A7 Stage 1 added to the Phase 3 runbook (no design change)

`research/scripts/post_phase3.py` now pulls and analyses A7 Stage 1 (`pull a7`, `analyse a7`), through a new pre-run check, `research/scripts/a7_prerun_check.py`, written before any Stage 1 cell or A2 output exists. It refuses unless A2's analysis has run (complete run note, outputs at the recorded sha256), and makes A7 read exactly the A2 cells and reports A2's analysis read, at the bytes A2's pre-run check recorded. It checks every Stage 1 line parses, carries A7's design hash, the 2026-11-10 decision date and the route, and has no duplicate. It writes the inputs file `a7_analyse.py` needs: the Stage 0 tables, the cells, A2's output, the decisions as the 2026-11-10 entry records them (route run, conditional on the preconditions applied by code; token not run), and the clips under 8 tokens, computed with A2's frozen functions as A2's analysis computes them, for A7's declared sensitivity. Output: `research/reproduction/a7_analysis.json`. Frozen A7 and A2 code is unchanged; `tests/test_a7_prerun.py` covers it on synthetic files.

## 2026-11-12: Snoek archive placed on the cluster so A8's A4 analysis can run (logistics only)

Found while checking A8's path from launch to analysis: the launcher's `a4_analyse` step needs the cluster (its storage check calls `quota`), and the frozen A4 analysis reads the Snoek archive by default from `data/external/snoek_au/`, which was only on the Mac. The archive (CC BY 4.0, public) was copied there on the cluster, read-only, with sha256 equal to the pin in `scripts/reproduce.py`; the other default inputs were checked equal. Dated note appended to `PREREG_A8_DRAFT.md` (outside the hashed block). Also found: a cluster-wide shutdown, reservation `Dec2026-shutdown`, 2026-12-07 07:00 to 2027-01-10, covering every GPU node; added to the ROADMAP risk register. A8 is sized against what is left before it.

## 2026-11-12: A7's token-floor sensitivity made available (pre-data; supersedes one line of the A2 audit rulings)

The A2 rulings of 2026-11-12 (`PREREG_A2_DRAFT.md`, Deviations, item 9) say A7's token-floor sensitivity "is reported as not available", because A2's output writes only the share of clips under 8 tokens, not the list. The A7 pre-run check written tonight (`research/scripts/a7_prerun_check.py`) computes that list with A2's frozen functions (`delivery_rows`, `below_token_floor`) on A2's own run reports and the pinned geometry, exactly as A2's analysis computes its share, so the sensitivity A7's text declares ("Clips with at least 8 tokens across the face, by `below_token_floor`") can be reported. This is decided before any A2 cell exists; it adds a declared sensitivity and changes no verdict, threshold or frozen file. The A7 run note will record the list's sha256 with the inputs file.

## 2026-11-13: A9 scored runs submitted before the timing smokes ran (scheduling only)

At about 03:19 the A9 scored arrays went in with the command in `PREREG_A9_DRAFT.md`, checklist step 4: Gemma 4 40863756 and Qwen3-VL 40863757, 12 shards each, 6-hour cap, QoS `gpu2` (not `intr`). The timing smokes (40843619, 40843620) are still pending. This supersedes the last sentence of the 2026-11-12 smoke entry ("The scored runs follow once a smoke has given its timing").

- **Why now.** A check of the queue at 03:15 found that the `gpu2` QoS is capped at 32 GPUs for all its users together (`sacctmgr show qos gpu2`: GrpTRES `gres/gpu=32`), 28 of them in use, and about 870 pending `gpu2` tasks of other users with higher priority than this project's oldest job. This project's fair share is 0, so its priority grows only with age, about 1.5 a hour (PriorityMaxAge 28 days, age weight 1,000). Every `gpu2` job of this project since 2026-10-30 started by backfill; 12-hour tasks submitted on 2026-11-04 waited about 4.4 days. Submitting only after a smoke finished would start the scored runs' queue age days later, against the GPU shutdown on 2026-12-07 that A8 also has to clear. (Corrected 2026-11-13, entry below: the 32 GPUs are a cap for each user, not for all users together. The reason stands on the rest.)
- **The order step 4 asks for is kept in practice.** The smoke is for timing. Both smokes are older and shorter than the scored tasks, so both the main and the backfill scheduler reach them first (priority 106 against 100 at submission; both age at the same rate, so the gap stays). Smoke cells go to `cells_{model}_smoke_0.jsonl`, which the runbook never pulls.
- **Use of the smokes, fixed now.** Only status, Elapsed, MaxRSS and the `seconds` field are read, as before. A pending job's limit can be lowered but not raised. If a smoke projects a shard well under the cap, the scored tasks' limit is lowered to three times the projected shard time, rounded up to the half hour and never below 2 hours, so they fit more backfill gaps. If a smoke projects over the cap (above about 7 s a cell, against A4's measured 1 s on the same models), the scored arrays are cancelled and resubmitted with a longer cap before any task starts. If a smoke fails, the scored arrays are held (`scontrol hold`) until the cause is known.
- **Checked before submission, on the cluster:** the 33 run-path files (A9's code pins, A4's pins, `slurm_jobs/study3_a9.sh` and `src/`) equal to the committed copies by sha256, the manifest equal to its pin (`4b2f04ae...`) and 40 render tars present. The runner also refuses unpinned code itself.
- **Nothing read; nothing changed.** No A9 cell exists. Design, thresholds and hashes are unchanged. The runbook pulls these arrays with `post_phase3.py pull a9 --jobs 40863756 40863757`, then `analyse a9`.

## 2026-11-13: A9's pre-run check enforces the A4-summary rule (no design change)

A9's replication rule (ii) says the A4 summary supplied to A9's analysis must be the file whose sha256 was recorded when A4 was analysed. The pre-run check checked only that A4's summary exists and carries A4's design hash, and A9's analysis records the sha256 it read, so a wrong file would only have been found after A9's single run. `research/scripts/a9_prerun_check.py` now also requires A4's run note (`research/reproduction/a4_run_note.json`, written by `post_phase3.py analyse a4`) to be complete and to record that same sha256 for `results/a4/summary.json`; otherwise it fails and A9's analysis does not start. Written before any A9 cell exists; frozen code unchanged; tested in `tests/test_a2_declared.py`.

## 2026-11-13: A8's launcher and family code fixed before its code pins (no design change)

A read-only audit of A8's path from launch to analysis (ROADMAP local item 4) ran on 2026-11-13. An independent agent did the audit, and the coordinator checked each finding used here against the code. It found faults in A8's own code, which is not pinned yet (`PREREG_A8_DRAFT.md`, "Code hashes": "pinned by a dated, pre-data step before any A8 output exists"), so fixing them needs no deviation. Fixed and tested (`tests/test_a8.py`: 59 passed, 1 skipped, the GPU test):

- **`natural_rq1` could not finish.** The frozen `research/scripts/same_clip_family_analysis.py` ends with `sys.exit(main())`. The launcher runs frozen scripts in its own process, so that clean exit escaped before the declared output was moved under the A8 roots. Slurm would have shown COMPLETED and the launcher record "failed", and a retry would have been refused, because the unmoved file exists. `run_frozen` now treats a clean exit (code None or 0) as the script finishing; any other code, or a refusal message, still fails the job. No other frozen step ends this way (checked).
- **The dated note of 2026-11-09 was not in the code.** The note says that a partial A3 file after two out-of-memory attempts at the largest GPU count counts as "no A3 result" for that model, and the other model goes on. The family code instead waited, with no way past.
  - The A3 family now applies the note from the launcher records.
  - The records now keep a crash's cause (`error`) and mark an out-of-memory crash as `out_of_memory`. A3's frozen script does not catch CUDA errors per cell, so such a crash was recorded only as `failed`.
  - A crash with no out-of-memory evidence still makes the family wait.
- **Provenance named absolute paths.** A summary written on the cluster could not be checked after a pull, and one written on the Mac would fail the launcher's eligibility check on the cluster. Paths under the project root are now stored relative to it.
- **A8's `a4_analyse` step ran with multi-threaded BLAS,** unlike A4's own analysis (A4 pre-data ruling 7, 2026-11-12). `slurm_jobs/a8_job.sh` now sets the four thread variables to 1 for that step; the launcher refuses the step otherwise and records the values.

Open from the same audit:
- **A2's and A4's rulings of 2026-11-12 are not yet applied to A8's runs of the same frozen analyses:** the fill rule on Opposes, non-finite rows, and shard and input checks. They are to be settled by a dated A8 note before any A8 output exists, with A8 pre-run checks.
- **A8 has no runbook:** no order of steps on the cluster, no pull with hashes, and no run note.
- **Minor:** two A8 producers write no provenance, and gate files are read without their launcher record.

Nothing was read. The hashed block, its 48 frozen-file pins and every threshold are unchanged. The pending A8 equivalence job (40399722) runs from its own folder (`~/rds/hpc-work/a8_check`) and is not affected. Nothing was synced to the cluster; the code-pin step syncs and pins A8's code.

## 2026-11-13: A2's and A4's rulings of 2026-11-12 carried over to A8 (pre-data; no design change)

A8 runs A2's and A4's frozen analyses on two larger models, and its rows are read under the frozen rows. The rulings that A2's and A4's code audits produced on 2026-11-12 came after A8 was frozen, so A8's runs of the same analyses would have been read differently from the frozen ones. Examples:
- Opposes verdicts without the fill rule, which Table 1 and Figure 6 apply.
- Non-finite rows kept.
- No shard or input check before the single run.

A dated note in `PREREG_A8_DRAFT.md` (2026-11-13, about 06:00, outside the hashed block) carries the rulings over, as A9 did for A4's on 2026-11-12:
- **A2 rulings 1 to 9 apply to each A8 model's A2 output.**
- **A4 rulings 1 to 8 apply to A8's A4 analysis,** with three points that A8's block settles differently:
  - *Family.* The block's family stands: the models with A4 cells in `results/a8/a4`. The single run waits until every such model is complete.
  - *Shards.* The shard count is a run setting, read from the ok `a4_run` launcher records.
  - *Non-finite rows.* The block fixes `--cells_dir results/a8/a4`, so ruling 2's filtered copy cannot be a separate folder. The original moves, unchanged, to `results/a8/a4/unfiltered/`, and the filtered copy takes its name. The frozen analysis reads only `cells_<model>_<n>.jsonl` at the top of the folder (`scripts/a4_analyse.py`, `shard_files`), so it does not read the original.
- **No A4 result for a model** whose A4 cannot finish under the dated note of 2026-11-09. Its shard files are moved, unchanged, to `results/a8/a4/no_result/`, so the other model's analysis goes on.

Why this reading. It is the one that keeps A8's rows comparable with the frozen rows. Without it, A8's verdicts would be read by a different rule from the frozen rows they sit under. Changing the hashed block to add a filtered folder would need a new design hash for a case that may never occur. Not running A8's A4 on a single non-finite row would drop the other model's result too.

New: `research/scripts/a8_prerun_check.py`, with subcommands `a2 --a8_id <id>` and `a4 [--apply_filter] [--no_result <id>]`, written before any A8 output exists.
- It reuses A2's and A4's own pre-run check functions, unchanged.
- It runs A4's `check_model` at the launched shard count.
- It reads only A8's own gate files, delivery records and summaries.
- Tests: `tests/test_a8.py` 64 passed, 1 skipped, and `tests/test_a2_declared.py` passes.

The script is listed in A8's Code table, so it is pinned at the code-pin step. So are the two pre-run check modules it loads and `a2_declared_extras.py`. Nothing read; block hash `95dd41b5` unchanged.

## 2026-11-13: A8's gate, delivery and provenance handling brought in line with its block (no design change)

These are the two minor findings left open by the A8 audit (entry above). Both are fixed in A8's own, still unpinned, code before any A8 output exists.

- **Gate and delivery files are read only from jobs that ended ok.** Block rule `inputs_from_launched_jobs` says model outputs are read only when a launcher record with status ok and the design's weights exists for the job that wrote them. The A3 family, the A1 family, the launcher's eligibility check and the A4 gates builder read gate and delivery files without that record, so a file left by a failed job could have been read as a result.
  - They now go through `a8_family.gate_result` and `delivery_status`.
  - Two failed attempts with no file (rule `not_tested_after_retry`), or a file left by two out-of-memory attempts at the largest GPU count (dated note 2026-11-09), mean no result. For gates, no result counts as not passed.
  - In any other case the caller waits.
- **Provenance for the last two producers.** `PREREG_A8_DRAFT.md` ("Analyses outside the launcher") says `a8_a4_gates.py` and `a8_analyse_a2.py` each write a provenance file that the next consumer checks; neither did.
  - Both now write one.
  - A8's A4 pre-run check verifies the gates file's provenance.

Tests: `tests/test_a8.py` 66 passed, 1 skipped. Nothing read; block hash `95dd41b5` unchanged. Still open: a `pull a8` command in `post_phase3.py`. It is needed only after A8's jobs run; the order of steps is in the ROADMAP's A8 runbook.

## 2026-11-13: Independent review of the night's A8 code; findings fixed before the code pins (no design change)

An independent agent reviewed commits `b5c4896`, `d4f11d4` and `d0e945e` against the A8 block, the dated notes and the carried-over rulings. Its report: no frozen file changed, and the block hash is `95dd41b5` at every commit. It found real problems in A8's own, still unpinned, code. I checked each against the code before fixing.

- **A model could leave A8's A4 family unnoticed.** Membership came from shard files only, so a model whose `a4_run` jobs were queued, or had crashed before writing a cell, would have dropped out of the Holm family without the 2026-11-09 condition. It is now accounted for if eligible, launched or holding cells.
- **Files could move on a failing check, and a later file could overwrite a kept original.** The set-aside ran before every other check and used a plain move. Moves and filters now happen only on a passing check, never onto an existing file, and every record hashes what was moved.
- **A crashed gates job could block both models (a regression from `d0e945e`).** `vision_gates.py` saves its file before loading the model, so a crashed job always left a file with no verdict. Under the stricter reading that file was never "no output", and every all-model builder waited. Such a file is now read as no output file. The A1 family also checks A3 before gates.
- **The single analyses did not require the check.** They now refuse without a passing record at a fixed path, and the files they read must be exactly the set, with the bytes, that the record hashed.
- **An interrupted filter could lose a shard name.** The original moved first, and a rerun never repaired it. The original is now copied first, and the filtered copy takes the name in one rename.
- **Low-severity items:**
  - An unknown `--no_result` id crashed the check. It is now a failure message.
  - The check now waits for A8's code pins and checks the frozen code, like every A8 entry point.
  - A retry still in Slurm's queue counted as an ended attempt. The launcher now records the job id, and the family code waits while the job is listed.
  - The A4 check now records A4's design hash, the pandas version and the Snoek archive's sha256, as A4's own check does.

The note's text is brought into line by an addendum to the 2026-11-13 dated note in `PREREG_A8_DRAFT.md`. Tests: `tests/test_a8.py` 74 passed, 1 skipped, with a regression test for each finding. Of the reviewer's six reproductions, five now fail as intended. The sixth, a retry in flight, needs Slurm's queue, so it is tested with a stand-in for `squeue`. Nothing read; block hash unchanged.

## 2026-11-13: `p1-pipeline` rebuilt to take the user's notes file off the public branch (repository only; no project file changed)

On 2026-11-12 at about 22:58 a `git commit -a` took the user's uncommitted `notes/notes.txt` into a commit on the public `p1-pipeline` branch (NEEDS_INPUT 10). On the user's instruction, given 2026-11-13 at about 09:10:
- The branch was rebuilt from `d8c2e01`, the commit before, with `notes/notes.txt` restored to its `d8c2e01` version in each of the 40 later commits.
- It was force-pushed with a lease pinned to the old tip. The new tip is `f37beae`.

Checked before the push:
- Each rebuilt commit has the same message, author, committer and dates as its original, and its tree differs only in `notes/notes.txt`, which is outside the project folder. So every project file at every commit is unchanged.
- The leaked version cannot be reached from the new tip.
- No tag holds the old commits (every amendment's freeze tag predates them), and no PR was open.

Commit IDs cited in the documents (STATE, ROADMAP, this file, `REPRODUCE.md`, `data_code_availability.md`) were changed to the rebuilt commits' IDs, which have the same project content. So the clean-checkout test recorded at `feefec8` stands as recorded. Two rebuilt commit messages still cite old IDs. The old history is kept in a local branch on the user's Mac only. GitHub may keep the old commits reachable by their IDs until it purges them; asking GitHub Support is the user's choice (NEEDS_INPUT 10).

## 2026-11-13: Literature table, [1] recoded from "partly" to "no" on option sets (user's decision; no analysis affected)

NEEDS_INPUT 11, from review finding 36. The user chose the recommended stricter reading.
- Strachan et al. [1] set its alternatives per item. On the MRMET, a repeated label always came with the same three alternatives, which is the prompt-text fault the Figure 1e legend codes as "no".
- `literature_table.csv` now codes [1]'s `option_sets_code` as `no`. One option set across items: yes 3, no 1, not stated 2, does not arise 2 (was yes 3, partly 1, not stated 2, does not arise 2).
- Updated to match:
  - the registry row "Literature table, eight papers coded";
  - the pinned counts and sha256 in `scripts/reproduce.py`;
  - the Results literature paragraph;
  - the Figure 1e legend, with one line on why;
  - Figure 1, rebuilt in the reproduction environment, where only `fig1.png`, `fig1.pdf` and one `SOURCES.md` row changed, and Figure 3 rebuilt byte-identically.
- The table is descriptive: no preregistered analysis, threshold or verdict reads it.

## 2026-11-13: Correction: the 32-GPU limit of `gpu2` is per user, not shared (records only; no decision changes)

The 03:15 queue check read `sacctmgr show qos gpu2` as a limit of 32 GPUs for all SL3 users together (GrpTRES). That reading went into the A9 entry above, the A9 prereg's dated note of 2026-11-13, the ROADMAP risk register and STATE. It is wrong. Read again at 11:12 with each field named, the 32 GPUs are `MaxTRESPU`, a cap for each user, and GrpTRES is empty. At 11:12 the QoS had 36 GPUs in use, 32 of them one user's.
- What holds our jobs back is the A100 partition (`ampere`), which every tier shares. At 11:16, 46 of its 74 nodes were busy, 17 were in maintenance, 1 was down, 1 was powering up and 9 were powered down with no recent use recorded. Even interactive jobs at priority 10,000 were waiting.
- 381 pending jobs ranked above our oldest (priority 208), 2,405 tasks when each array task is counted. 233 of those jobs are paid-tier (`gpu1`, `dirac-gpu1`), whose QoS adds 500 points to priority against 100 for `gpu2`, so a newly submitted paid job ranks above ours until ours has aged about 11 days. 136 are older `gpu2` jobs.
- Fair share counts for little: 128 of the 381 jobs had any fair-share points, at most 48 (about 32 hours of age); ours is 0.
- No decision changes. Submitting early still gains queue age, the only thing that raises our priority, and every start so far came by backfill.
- Corrected in place: the ROADMAP risk row and STATE's hand-off. The A9 prereg has its own dated correction note, and the A9 entry above points here. Older STATE entries keep their "of 32" counts: the counts of GPUs in use were right, only the limit set against them was misread.

## 2026-11-13: The `intr` QoS may now carry this project's jobs (user's instruction; scheduling only, no design change)

At about 17:50 the user wrote: "i believe ther is nothing else in the HPC queue using intr nodes therefore you can now use them for this project to get priority compute access". Until then `intr` was kept for another project's agent (ROADMAP Part 3, "Constraints new tonight").
- `sacctmgr show qos intr`, read at 17:52 with each field named:
  - Priority 100000, which adds 10,000 points against 100 for `gpu2`.
  - MaxWall 1 h.
  - MaxTRESPU node=3.
  - MaxSubmitPU 1: one job per user, pending or running, of up to 3 nodes. An array counts once per task.
  - Our association allows only `gpu2` and `intr`, on `ampere`.
- So only jobs of an hour or less can use it, one at a time. Of our queued jobs, as submitted, that is the two A9 timing smokes (30 min) and the four A7 Stage 1 tasks (59 min each). A2 (12 h), A4 (6 h), the A9 scored runs (6 h) and the A8 equivalence job (4 h) cannot.
- `intr` is not an empty lane. At 17:58, 11 other users' `intr` jobs were pending on `ampere`, the oldest since 2026-11-11 20:32. This user's own `intr` jobs started within 1 to 8 minutes: `hel-*` on 2026-11-12 (1 GPU) and `cas_*` today (4 GPUs).
- A9 smoke 40843619 moved to `intr` at 17:55 by `scontrol update` (same job, script, inputs and 30-min limit). The other short jobs follow one at a time, each when the job before it ends.
- Same partition, hardware, code, inputs and time limits: the QoS changes only when a job starts. No design, threshold or analysis changes. `cas_*` and `hel-*` jobs stay untouched.

## 2026-11-13: A4's scored shards may run in one-hour slices under `intr` (scheduling only, before any A4 cell exists)

- **Why.** A4's 24 scored shards (Gemma 40589226, Qwen 40593824; 6 h limit, about 2 h of work each by the timing smokes) wait behind 400 jobs on `gpu2`. `intr` takes jobs of at most 1 h, one per user at a time, of up to 3 nodes (entry above). Since 2026-11-12 13:26 no 1-GPU `intr` job on `ampere` has started, ours included: A9 smoke 40843619 has been pending since 17:55. Single-node 4-GPU `intr` jobs did start within minutes: `cas_*` at 09:31 and 11:48, and another user's at 17:50.
- **How.** `slurm_jobs/study3_intr_slices.sh` runs up to four A4 shards on one node.
  - Each shard runs as its own job step on one GPU, through the unchanged `slurm_jobs/study3_a4.sh` (sha256 `dd9a360b...`, pinned), with the queued arrays' settings: MODEL, N_SHARDS=12, A4_FROZEN=1, and the shard as SLURM_ARRAY_TASK_ID.
  - `timeout` stops each step at 52 minutes.
  - `scripts/a4_run.py` already resumes: it drops a partial last line, skips cells already written and appends to `results/a4/cells_<model>_<shard>.jsonl`.
  - So a shard takes about three slices. Its file holds what one uninterrupted run would write, in the same cell order, each cell scored on its own.
- **Safeguards.**
  - The `gpu2` array task for a shard is held before any slice runs that shard, so two runs never write one file. It is cancelled once the shard is complete.
  - Completeness is decided only by the frozen pre-run check (exact planned cells per shard). A slice job that ends COMPLETED says nothing about its shards.
  - Nothing in the cells is read before the pre-run check and the frozen analysis. Between slices only line counts are checked.
  - The pull (`post_phase3.py pull a4`) lists the slice jobs, and waives the cancelled `gpu2` tasks with this entry as the reason.
- **What stays the same.** No design, code, threshold or analysis change. Hardware (A100 on `ampere`), weights, precision and inputs are as for the `gpu2` runs.
- **Testing.** The wrapper was tested with stubs on the cluster login node. All 17 checks passed: the budget stop, a normal end, a failure, the settings passed through, and bad or duplicate slots rejected.
- **The single `intr` slot.** A9 smoke 40843619 returns to `gpu2`, with its submit time and age unchanged, to free the slot for the first slice.
- **Update 18:30, first slice running.**
  - Slice 40920485 started at 18:22 on one node, about 5 minutes after submission. Loading the model took about 6 minutes, with four processes loading at once.
  - Between slices, the check now reads mechanics only: line counts, the count of cells whose status is not "ok", partial lines and the `seconds` field (`research/scripts/a4_intr_next_slice.sh`, dry run). No score field is read.
  - At 18:29 all four shard files held only "ok" cells, at about 0.7 s per cell. So a shard takes two slices, not three: about 12 slices for A4 in all.

## 2026-11-13: A2's full-run shards may run in one-hour slices under `intr` after A4 (scheduling only, before any A2 cell exists)

- **Why.** The reason is A4's (entry above). A2's six full-run shards (Gemma 40468625, Qwen 40468626; 12 h limit, 4 to 6 h of work each) wait behind about 400 jobs on `gpu2`. Single-node `intr` slices start within minutes: A4's first two started 5 minutes and 1 minute after submission. `intr` takes one job at a time, so A2 starts only when every A4 shard is complete.
- **How.**
  - `slurm_jobs/study3_intr_slices_a2.sh` runs up to four A2 shards on one node. Each runs as its own job step on one GPU, through the unchanged `slurm_jobs/study3_stimulus_interventions.sh`.
  - Each step uses the full run's settings: STEP=run, N_SHARDS=3, CONFIRM_GATES_PASSED=1, the default inputs, and the shard as SLURM_ARRAY_TASK_ID.
  - `timeout` stops each step at 52 minutes. `scripts/run_stimulus_interventions.py` resumes, because `done_cells` skips cells already written.
  - Each shard plans 81 items times 29 cells, 2,349 cells.
- **What differs from A4, and how it is handled.**
  - *Torn lines.* The A2 runner skips an unparseable line but does not trim it, so a row written after a torn line would join it.
    - Before each slice, the wrapper applies A2's own repair rule (PREREG_A2, ruling A2-2) to any unparseable line. It removes only that line, and logs its number, byte offset, length and sha256 to `results/stimulus_interventions_torn/repairs.jsonl`.
    - It keeps the original file there, under a name that does not match `cells_*_shard*.jsonl`. The resumed run then recomputes the missing cells. No parseable row is edited or removed.
    - In A4's first slice all four budget stops fell between lines, so a repair should be rare.
  - *Run reports.* Each run rewrites its shard's run report (`run_<model>_shard<k>.json`).
    - From the reports, the analysis reads only the model, the smoke flag, the design hash, the shard numbers, the delivery rows and the baselines (`load_shards`, `delivery_rows`, `baselines`).
    - Each run recomputes delivery for the shard's first items and the baselines for its first clip, whether or not their cells are done. So the last run's report holds the same delivery rows and baselines an uninterrupted run computes.
    - Its counts (cells ok, failed, timing) cover only the last slice. Failed cells stay in the cells file with their reasons, as the analysis requires.
- **Safeguards, as for A4.**
  - The `gpu2` task for a shard is held before any slice runs it, and cancelled once the shard is complete.
  - The planner (`research/scripts/a2_intr_next_slice.sh`) reads mechanics only: line counts, unparseable lines, cells by status and mean seconds. It reads no score field. It takes the four least-advanced shards each time.
  - A2's frozen pre-run check and analysis decide completeness.
  - The pull lists the slice jobs, and waives the cancelled `gpu2` tasks with this entry as the reason.
- **What stays the same.** No design, code, threshold or analysis change. Hardware, weights, precision and inputs are as for the `gpu2` runs.
- **Testing.** The wrapper was tested with stubs on the cluster login node. All 23 checks passed: the settings passed through, the budget stop, a normal end, a failure, the A2-2 repair on a torn last line and on an unparseable middle line, a clean file left untouched, and bad slots rejected.

## 2026-11-13: A4's and A2's slices may take up to three nodes (scheduling only, within the `intr` per-user limit)

- **Why.** A one-node slice runs four shards at a time. Gemma's twelve A4 shards finish on one node in the slice 40937285 (planned at 22:18 by the old planner). After that, Qwen's twelve would take about six one-node slices, roughly six hours, and A2's six shards about four more. `intr` allows one job per user of up to 3 nodes (MaxTRESPU node=3; entry of 17:50 above). One job can therefore run all twelve Qwen shards at once, and A2's six on two nodes.
- **How.** Only the planners change: `research/scripts/a4_intr_next_slice.sh` and `research/scripts/a2_intr_next_slice.sh`.
  - A slice takes four shards per node, on up to 3 nodes. It never takes more nodes than the `ampere` partition has idle (on, or powered down) when the slice is planned, and it always takes at least one. So a slice never waits to gather nodes, and never holds nodes back from other jobs while it gathers more. Nodes in a maintenance reservation are not counted as idle. At 22:04, 2 nodes were idle, 7 were powered down and 17 were in maintenance.
  - The planners submit the unchanged wrappers with `--nodes=N --ntasks=4N --ntasks-per-node=4`.
  - The wrappers are A4 (sha256 `18d1e8ed...`) and A2 (`f3503d8d...`). Each already accepts up to `SLURM_NTASKS` slots and starts each slot as its own one-GPU step (`srun --exact --nodes=1 --ntasks=1 --gres=gpu:1`). So each shard runs exactly as it does in a one-node slice.
  - There is still one `intr` job at a time. The Mac loop waits for each slice to end before it plans the next.
  - `MAX_NODES=1` restores one-node slices.
- **What stays the same.** For each shard: the step, hardware, job script, settings, 52-minute budget and resume. There is no design, code, threshold or analysis change, and between slices only mechanics are read. A shard's `gpu2` task is still held before a slice runs it, and cancelled once the shard is complete.
- **Testing.**
  - On the Mac, both planners ran with stand-ins for the Slurm commands. This was first done as 42 scratch checks, now kept as `tests/test_intr_planners.py` (17 tests). The checks covered:
    - the node count from idle nodes, with maintenance nodes not counted;
    - the cap at 3 nodes and `MAX_NODES=1`;
    - the slot order;
    - holds and cancels;
    - no change in a dry run;
    - the Mac loop's line total.
  - On the login node, the cluster's unchanged A4 wrapper ran 12 stub slots, and all 12 stopped at the budget with their own model and shard.
  - `sbatch --test-only` accepted the 3-node request. It ran under `gpu2`, because the one `intr` slot was in use.
  - At 22:19 both planners' logic ran as a dry run on the login node's Python 3.6.8, reading line counts only.
    - A4: 11 idle nodes gave 3 nodes, with Gemma 8 to 11 first and then Qwen 0 to 7.
    - A2: 10 idle nodes gave 2 nodes, for all six shards.
- **When.** The new planners were installed at 22:19, while 40937285 ran. The first slice that can take more than one node is the first one with Qwen shards.

## 2026-11-13: A9's smoke and scored shards may run in one-hour slices beside A2's (scheduling only, before any A9 cell exists)

- **Why.** After A4, A2's six shards fill only six of the twelve GPUs one `intr` job may hold (entries above). A9's two timing smokes (40843619, 40843620; 30-minute limit) and its 24 scored shards (40863756, 40863757; 6-hour limit) wait behind about 400 jobs on `gpu2`, like A2 and A4 did. A9's runner is A4's, and it resumes the same way. So A9 can use the GPUs that A2 leaves free, in the same jobs.
- **How.**
  - `slurm_jobs/study3_intr_slices_mixed.sh` runs one slice.
    - Its `a2` slots go, unchanged, to A2's own slice wrapper (`study3_intr_slices_a2.sh`, sha256 `f3503d8d...`, with its A2-2 repair), which runs as a child of the job.
    - Its `a9` and `a9smoke` slots each run as their own one-GPU step through the unchanged `slurm_jobs/study3_a9.sh` (sha256 `d3011382...`, pinned in the A9 block's file list), with the queued arrays' settings: MODEL, N_SHARDS=12, A9_FROZEN=1, and the shard as SLURM_ARRAY_TASK_ID. A smoke also has MAX_CELLS=40 and shard 0, as submitted.
    - `timeout` stops each step at 52 minutes. `scripts/a9_run.py` drops a partial last line and skips cells already written. It writes smoke cells beside the scored cells, to `cells_<model>_smoke_0.jsonl`.
  - `research/scripts/mixed_intr_next_slice.sh` plans each slice. Slots come in this order, four per node, on up to 3 nodes, and never on more nodes than are idle:
    1. A2's open shards, least advanced first.
    2. The smokes, until each holds 40 cells.
    3. A9's open scored shards, partial ones first.
  - A model's scored shards are slotted only when its smoke holds 40 cells, all "ok", **and** the model is listed in `results/a9/scored_slices_models.txt`. That list is written by hand after A4's analysis, for the models eligible under RQ0 and A4's gates. This keeps A9's checklist step 4 as written: "Timing smoke, then the scored run per eligible model after RQ0 and A4's gates."
  - Planned cells per scored shard come from `planned_cells(results/a9/manifest.csv, k, 12)` on the pinned manifest (`4b2f04ae...`, checked on the cluster before the dry run below): 2,728 to 3,202 per shard, 36,002 per model.
- **Smokes.** As fixed on 2026-11-13, only status, elapsed time, memory and the `seconds` field are read. A smoke with any cell that is not "ok" stops the planner, and the scored shards then wait until the cause is known. The cap rule (lower the `gpu2` scored tasks' limit, or resubmit them with a longer cap) has nothing left to act on once the shards run in resumed slices, so it lapses.
- **Safeguards, as for A2 and A4.**
  - Every `gpu2` task a slice runs (A2 tasks, smoke jobs, scored tasks) is held first, so no two runs write one file. It is cancelled once its file is complete.
  - The planner reads mechanics only (line counts, partial lines, cells by status, mean seconds) and no score field. It stops on an over-full shard, an A9 cell that is not "ok", or an A2 status other than ok or failed. It also stops when only scored shards that may not run are left.
  - A9's frozen pre-run check and single analysis decide completeness. The pull lists the slice jobs, and waives the cancelled `gpu2` tasks with this entry as the reason.
- **What stays the same.** No design, code, threshold or analysis change. Hardware, weights, precision and inputs are as for the `gpu2` runs. Smoke cells are never pulled. The A2 slices run as in their own entry, through their own wrapper.
- **Testing.**
  - The new wrapper passed 28 stub checks on the login node. The checks used the real A2 wrapper as the child, whose A2-2 repair ran on a torn stub file. They covered:
    - the settings passed through for each kind;
    - budget stops;
    - normal ends;
    - failures of an A9 step or of A2's wrapper;
    - bad, duplicate or excess slots rejected.
  - The planner passed 9 new tests in `tests/test_intr_planners.py`, with stand-ins for Slurm.
  - A dry run on the login node at 23:12 gave, for the first slice after A4: A2's six shards and both smokes, on two nodes.
- **When.** From the first slice after A4 is complete. The Mac sequencer that was to start A2's planner now starts this one.
- **Update 23:49: which models are eligible, and when that was known.**
  - A9 depends on "exactly A4's gates per model: RQ0 through `rq0_status` at `single_face`, G2 to G4, and V1 to V4 as stated under 'Validity gate'" (PREREG_A9, line 10). That section inherits V1 from A4's frozen pilot (`a4_v1_pilot.csv`), which passed. It recomputes V2 to V4 on Liu renders, in A9's own analysis.
  - RQ0 and G2 to G4 are in `research/reproduction/a4_gates.json`, built on 2026-11-12 from locked results (`research/scripts/a4_gates.py`; committed then and unchanged since). At 23:49 it rebuilt identically: Gemma 4 and Qwen3-VL pass A1, A3 and G2 to G4. Molmo2 is not an A9 scored model.
  - So eligibility needs nothing from A4's own analysis, and both models are eligible now. `results/a9/scored_slices_models.txt` lists both from 23:49 (file time 23:49:41), earlier than the "after A4's analysis" written above. Each model's scored shards still start only after its smoke is complete and ok.

## 2026-11-14: A7 Stage 1 runs as one whole intr job after A2's slices (user's choice; scheduling only, before any A7 Stage 1 cell exists)

At about 08:40 the user chose option (a) of NEEDS_INPUT 12: "go with option a for A7".
- **Why not slices.** A7's runner (`scripts/a7_run.py`, pinned) skips an item once its first row is written, and writes an item's rows together. A time-budget stop in the middle of an item's rows could leave that item incomplete for good. A7 has no repair rule for that (A2 has A2-2), and its pre-run check would refuse the shard. A whole job needs neither slicing nor a new rule.
- **How.**
  - `slurm_jobs/study3_intr_a7_stage1.sh` (sha256 `241bfa74...`, copied to the cluster and checked) runs the four tasks of the queued arrays (Gemma 4 40795186, Qwen3-VL 40795187; shards 0 and 1 of each) at once, as four one-GPU steps of one `intr` job.
  - The steps run the unchanged, pinned `slurm_jobs/study3_a7.sh` (sha256 `fcebaaa6...`, equal on the cluster) with the arrays' settings: A7_FROZEN=1, STEP=run, MODEL, ARMS=route, DECISION_DATE=2026-11-10, N_SHARDS=2, and the shard as SLURM_ARRAY_TASK_ID.
  - Each step keeps the arrays' 59-minute cap (`srun --time=59`, as the arrays' TimeLimit 00:59:00). A task runs once, from the start, as it would have on `gpu2`.
- **When.** After the last A2 slice. Only one `intr` job may exist at a time, and A7's analysis needs A2's analysis first, so running A7 earlier would delay A2 without bringing A7's result forward. A sequencer on the Mac (scratchpad `seq_a7.sh`) submits the job once the combined chain ends with every A2 shard complete. If the chain stops for any other reason, nothing is submitted.
- **Safeguards.** The four `gpu2` tasks were held at 08:43, so no task runs twice. They are cancelled once the cells are pulled, and waived in `pull a7` with this entry as the reason. No A7 Stage 1 cell existed at 08:43 (`results/a7/` held only the Stage 0 files). A7's frozen pre-run check and analysis decide completeness.
- **What stays the same.** No design, code, threshold or analysis change. Hardware (A100 on `ampere`), weights, precision, inputs and the per-task cap are as for the `gpu2` arrays.
- **Testing.** The wrapper passed 11 stub checks on the login node. They covered: four steps with the arrays' settings, the 59-minute cap and one GPU on each step, a failing step named, and the wrapper exiting 1.

## 2026-11-14: A7 Stage 1 reruns with the clips' data root after a path fault (deviation from the frozen job script; before any A7 Stage 1 model output)

- **What happened.** The whole-job run (40966325, 12:28 to 12:33, entry above) ended COMPLETED with every step at exit 0. But all 400 rows it wrote, 100 per shard, are `"status": "failed"`, and every one has the reason `video_unreadable`.
  - `scripts/a7_run.py` (pinned) defaults `--data_root` to `.`. The pinned `slurm_jobs/study3_a7.sh` passes no `--data_root`.
  - Every clip path was therefore read from the project root. None of the 243 clips exists there, and all 243 exist under `data/eu_emotions`. That is the A2 runner's default, where A2 read the same clips (checked on the cluster at about 12:36).
  - So no clip was loaded and no model saw any analysis item. A failed row carries only the item, the reason and the hashes. Only line counts, statuses and reasons were read.
- **Why it needs a rerun, and why the cells move aside.** The runner's resume skips an item once its first row exists, and the failed rows are first rows. So a rerun on the same files would skip every item.
  - The four files were moved unchanged to `results/a7_path_fault/` on the cluster, with their sha256 recorded there. They are kept and never read by the analysis.
- **The change.**
  - `slurm_jobs/study3_a7_dataroot.sh` (sha256 `be71714e...`) is a copy of the pinned `study3_a7.sh` (sha256 `fcebaaa6...`). It differs only by `--data_root data/eu_emotions` on the Stage 1 run command, plus a header comment (diff in the commit).
  - The whole-job wrapper gains a `JOB_SCRIPT` setting, whose default is the pinned script, and the rerun names the copy. The wrapper's sha256 is now `1289dcbc...`; both files were copied to the cluster and checked.
  - Everything else is as in the entry above: the same four tasks, settings (A7_FROZEN=1, STEP=run, ARMS=route, DECISION_DATE=2026-11-10, N_SHARDS=2), 59-minute caps, hardware and pinned runner. No design, threshold or analysis change.
- **Timing against the data.** No A7 Stage 1 model output existed before the rerun, so this is a pre-data deviation for Stage 1. A7's Stage 0, which read its clips through `--records`, is unaffected. A2's analysis ran at 12:26 to 12:28, before this rerun. A7's analysis reads A2's run note, as its pre-run check requires.
- **Testing.** The wrapper passed 14 stub checks on the login node, including that `JOB_SCRIPT` reaches all four steps.
- **Disclosure.** Decisions table row 90; a dated note at the end of `research/PREREG_A7_DRAFT.md`, outside the code hashes; Methods, A7, at assembly.

## 2026-11-14: A8's GPU equivalence test runs as one intr job, its two conditions in parallel steps (scheduling only, before any A8 output)

The test is PREREG_A8 Freeze checklist item 2's "A1 GPU equivalence test (frozen twice, shards, merge)", block `equivalence_tests.a1_sharding_gpu`: on Qwen3-VL-8B, rotation 0, 6 items, both conditions. It runs on the 8B model, which is not an A8 model, so it writes no A8 output.
- **Why now.** Its `gpu2` job (40399722, submitted 2026-11-09, 4 h limit) has waited on priority for five days. A8's code pins wait on it. The user allowed `intr` for this project on 2026-11-13 at 17:50, one job at a time, and said on 2026-11-14 to proceed with all other jobs. No `intr` job of this project is queued now.
- **Why two steps.** `intr` allows one hour. At the 8B's A1 rate (7 h 40 min to 8 h 00 min per 243-item rotation task, arrays 39982137 and 39982138, so about 1.9 min per item), one condition is about 18 item-runs and four model loads, about 40 minutes. Both conditions one after the other would not fit in an hour. Run at once, on one GPU each, they do.
- **How.**
  - `slurm_jobs/a8_equiv_intr.sh` (sha256 `75929945...`) sets up the environment of the queued job script (`a8_equiv_job.sh`, sha256 `16c90a45...`) line for line, then runs two steps of 59 minutes, one per condition.
  - Each step runs `research/scripts/a8_equiv_driver_condition.py` (sha256 `e929e3d0...`). That is the queued job's driver (`a8_equiv_driver.py`, sha256 `51a0887b...`) restricted to one condition.
  - Within a condition, the frozen command runs twice and the shard runner twice, then the merge, one after another on one GPU, as before. Run with `subprocess.run` stubbed, the two drivers issue the same ten commands, with the same arguments and output paths, in the same order.
  - Both run from the scratch copy `~/rds/hpc-work/a8_check`, as the queued job does. No file in the project tree changes.
  - That copy's `research/scripts/a8_rotation_shard.py` (`fa418669...`) and `a8_design.py` (`dba592be...`) are equal to the committed ones at `cd25575` and to those in `~/rds/hpc-work/study3`. The night's A8 fixes (2026-11-13) did not touch them.
- **Safeguards.** 40399722 is held before the `intr` job is submitted, so the test does not run twice. It is cancelled after the `intr` job ends with both reports written. If the `intr` job fails for a cluster reason, the hold is released.
- **Reading.** The rule is the block's `a1_gpu_rule`, unchanged. If the two frozen runs are identical, the merged shards must be identical to them; if the two frozen runs differ, A1 sharding is not shown, and A1 on A8 models waits on a dated ruling. The two `equivalence_report.json` files and the step logs are read, and the result goes into PREREG_A8's dated notes.
- **What stays the same.** No design, threshold, code or analysis change. The hardware (A100 on `ampere`), environment, weights, items and commands are those of the queued job.

## 2026-11-14: Independent check of the text written from the locked A2, A5 and A7 outputs; corrections, and one gap in A7's frozen code disclosed (after the analyses; no result changed)

An independent reader (ROADMAP step 4.6) checked the text written on 2026-11-14 against RESULTS_REGISTRY, the locked outputs and the preregistrations. That text is Results 7 to 10, the Discussion's opening and its RQ2, RQ3 and RQ4 sections, the Abstract, Supplementary Methods S8 and S10, Table 1 and the Figure 6 legend. Every number recomputed from the outputs matched. Each finding below was checked against its source before it was corrected, the same day. Nothing was rerun, and no classification changed.
- **Claims corrected.**
  - "Beyond P1" became "beyond P1 on both models and P5 on Qwen3-VL": Qwen3-VL's P5 also stays Matches under every sensitivity.
  - "The closest human test found no cost of shuffling" is replaced by the licensed reason: P12 has no direct source and rests on an analogy, and the one human shuffle test is mixed (PREREG_A2, 2026-11-08 deviation; citation check).
  - "Where the predictions are strongest" is removed. P4 and P5 rest on the weakest sources.
  - "Five of 16 contrasts" became five of the ten single-face contrasts, and "people's data predict" became "the stated predictions".
  - Table 1's note now gives 16 contrasts per model (10 and 6), not per route.
  - "Frame order" is replaced by shuffled frames and clips cut to a third (P14 and P15 compare thirds; reversal has no prediction).
  - The A6 first-frame rule is now stated as the ratio of means on the Anger and Disgust pair's clips.
  - A7's verdict-table citation is corrected.
- **Wording rules applied.**
  - "Not robust to this null" for every verdict that holds only at .05: Gemma 4's P5, P9 and P12, and Qwen3-VL's P4 (DECISIONS 2026-11-08).
  - The Abstract's A2 sentence now carries the BASIC ONLY scope and the single-face route.
  - "Not aligned on these renders" in Table 1.
  - A9's fixed "(same lab and generator)".
  - "Per contrast" in the Figure 6 legend.
- **Omissions filled, as the preregistrations require.**
  - A2's MCQ bridge and human-modal readouts (PREREG_A2, decision rule and human response distribution), with their disagreements.
  - A5's intervals for Phi, word share and survival; E*/D beside Evidence-led; H1 and H2 with their repeats; and the chain as point means (PREREG_A5, reporting, comparison with humans, ruling 4 of 2026-11-12).
  - The route arm's verdict sentence moved to the supplement, where PREREG_A7's reporting table places it.
  - The failed A2 cells are named: eye-aperture edits on closed eyes, outside the family.
- **One gap in A7's frozen code.** The design names, among the riders, the relative L2 of each hybrid from its nearest native state. The frozen runner never wrote it: the hybrid cells carry no such field, and the frozen analysis reports only each block's relative change. It is a descriptive rider and no verdict depends on it. It is disclosed in Supplementary Methods S10 and in decisions table row 92, and it is not computed after the fact, which would need a new GPU run outside the frozen code.
- **Values.** Every added statement's values are in RESULTS_REGISTRY, "Rows added after the independent check of the text (2026-11-14)".

## 2026-11-14: The author's go-ahead for all of A8 and for the next length cut (18:45; before any A8 output)

- **What the author said.** At about 18:45, after a progress update that gave A8's full compute (about 700 to 1,200 GPU-hours), the GPU shutdown from 2026-12-07 07:00 and the next suggested length cut, the author wrote: "proceed with all but what else is in the quueueu". It is read as a go-ahead for everything proposed, with a question about the queue.
- **A8.** A8 goes on through its phases after Phase A without a further go-ahead, under its own budget and stop rules (PREREG_A8_DRAFT, design item 8 and "Compute"), which do not change. The reading decision of 2026-11-13 left for the author's review (dated note at the end of PREREG_A8_DRAFT) is taken as accepted under the same go-ahead; the author can still overrule it before A8's freeze. Nothing in A8's design, rules or thresholds changes.
- **Facts given to the author with this go-ahead (checked 18:44).**
  - The group's GPU account has 2,478 GPU-hours left (`mybalance`), against 2,859 on 2026-11-09.
  - This project's jobs now rank last among the `intr` jobs waiting for GPUs. The scheduler ranks by job age and by the user's past usage, this cluster does not decay usage (`PriorityDecayHalfLife` 0, no reset period), and our fair-share factor is 0.
  - Eleven GPU jobs of other users were ahead of the equivalence test (40969184), some waiting since 2026-11-12. Of the 74 `ampere` nodes, 23 were running jobs, 32 were powered down and 17 were in maintenance.
  - At that pace each A8 job may wait a day or more, so A8 may not finish before the shutdown. If it does not, the paper reports the A8 steps that did not run as not run for want of compute, by a dated note.
- **Length.** The author approved the cut suggested in the outline's recount of 2026-11-14 at 13:56:
  - The locked per-model detail of Results 6b, 7 and 9 moves word for word to the Supplementary Information, as A4's did under cut 2. The main text keeps each headline, the values the decisions rest on, and the exceptions.
  - The Discussion's opening and RQ1 sections drop what repeats the Results.
  - As with cuts 1 to 5, no claim, number or disclosure leaves the paper, and every value keeps its registry marker.

## 2026-11-14: A8's GPU equivalence test asks for a whole node's four GPUs (scheduling only, before any A8 output)

The test is the one in the entry "A8's GPU equivalence test runs as one intr job" above. Only the job's request for resources changes.
- **Why.** At 20:27 the `intr` job 40969184, which asks for two GPUs on one node, had waited 6 h 33 min. It was 12th of 15 pending `intr` jobs, with no start estimate.
  - Every job running on `ampere` at 20:27 held all four GPUs of each of its nodes.
  - Jobs that ask for one or two GPUs have waited for days. The oldest pending `intr` job, another user's request for two GPUs for 10 minutes, has waited since 2026-11-11 20:32 with the reason "Resources". On 2026-11-13 this project recorded that no one-GPU `intr` job had started on the A100s since 2026-11-12 13:26 (STATE, hand-off of 2026-11-13).
  - Jobs that ask for every GPU of a node start within minutes. All 24 of this project's `intr` jobs from 2026-11-13 18:17 to 2026-11-14 12:38 (the A4, A2, A9 and A7 slices, one to three nodes each) started 0.3 to 8.5 minutes after submission (`sacct`). Another user's two-node job of this shape, submitted at 19:52, started at 19:59.
  - The cause is not known. Of the 74 `ampere` nodes, 31 were powered down at 20:27 and in no reservation before the shutdown of 2026-12-07.
- **What changes.** `slurm_jobs/a8_equiv_intr.sh` asks for the node's four GPUs, four tasks and 500 GB, the shape of the A4 slices (`study3_intr_slices.sh`), instead of two GPUs, two tasks and 250 GB. Its sha256 goes from `75929945...` to `b180e6b1...`.
- **What stays the same.** The two steps run as before, one GPU each, so two GPUs stay idle. The driver, commands, environment, items, outputs, 59-minute caps and the reading rule (`a1_gpu_rule`) are unchanged, as are the safeguards. The job costs at most four GPU-hours of the free allocation, against two.
- **How.** 40969184 is cancelled before the new job is submitted, so only one `intr` job exists at a time. 40399722 stays held. The wrapper is copied to the scratch copy and checked against the commit before submission.
- **Disclosure.** Decisions table row 94. Row 93, added with it, is the go-ahead entry above, which had no row.

## 2026-11-14: A8's GPU equivalence test finishes in a second job after the first hit its time limit (scheduling only, before any A8 output)

- **What happened.** The whole-node job 40986052 (entry above) started at 20:42:39 on gpu-q-41, about seven minutes after submission, and its two steps started at 20:47:13.
  - In both conditions both frozen runs ended with exit 0. Their outputs were written at 21:14:12 and 21:35:52 (real) and at 21:12:20 and 21:31:10 (mismatch).
  - The job reached its one-hour limit at 21:42:59 and was ended (TIMEOUT). By then the real condition was in its first shard run, which had written nothing. The mismatch condition had finished its first shard run (21:39:32) and begun its second, which had written nothing.
  - No merge or comparison ran, so no verdict exists. Only file names, sizes and times were looked at.
- **Why it did not fit.** The entry "A8's GPU equivalence test runs as one intr job" estimated about 40 minutes per condition. In fact a frozen run took about 19 to 27 minutes, the first in each step the longest, and a shard run about 8. A condition needs about an hour of step time, and the job spends 4.5 minutes on set-up before its steps start.
- **What runs now.** A second whole-node `intr` job runs, in each condition, the commands that had not finished: the shard runner for shard 0 and for shard 1, the merge, then the two comparisons and the report.
  - The driver is `research/scripts/a8_equiv_driver_condition_rest.py` (sha256 `acafd465...`). It issues the condition driver's last three commands unchanged, in the same order, in one process on one GPU.
  - Run with `subprocess.run` stubbed, the two drivers issue the same commands, with the same arguments and output paths, and write the same report, in both conditions.
  - It stops before any command unless both frozen outputs exist and no shard, merged or report output exists.
  - The wrapper is `slurm_jobs/a8_equiv_rest_intr.sh` (sha256 `0fa74528...`). It is `a8_equiv_intr.sh` line for line except for the job name, the log names and the driver.
- **The frozen runs are kept, not rerun.** They ended with exit 0 before the limit, and the rule compares them as they are.
- **Both shards are rerun in both conditions.** All shard folders of job 40986052 move, unread, to `results/a8/equivalence_timeout_40986052/` on the cluster. That includes the mismatch condition's finished first shard, so that each condition's two shards come from one job, one after the other, as the driver orders them.
- **Where it runs.** The shards may run on another A100 node than the frozen runs did. The rule asks whether sharded runs reproduce the frozen run record for record, and A8's own shards run on whichever nodes the scheduler gives.
- **Time.** About 20 minutes of steps per condition (two shard runs of about 8 minutes, then the merge), with the two conditions at once, against the one-hour limit.
- **What stays the same.** The rule (`a1_gpu_rule`), the items, commands, environment, weights and hardware type. No design, threshold or analysis change. 40399722 stays held, and it is cancelled once both reports exist.
- **Disclosure.** Decisions table row 95; the result goes into PREREG_A8's dated notes.

## 2026-11-15: A8's code pinned, with a whole-node wrapper added to it (Freeze checklist item 2, first part; before any A8 output)

- **What.** "Code hashes" in `PREREG_A8_DRAFT.md` now holds the sha256 of the 17 files in A8's Code table. Every A8 entry point checks them (`check_own_code(require=True)`) and refuses to run if a file differs or is missing.
- **Two files added before the pins.**
  - `slurm_jobs/a8_node.sh` runs up to four launcher steps in one whole-node job, each as its own job step on its own GPU(s), through `slurm_jobs/a8_job.sh` unchanged. `tests/test_a8_node.py` runs it with stand-ins for `srun` and `timeout`.
  - Why: on `ampere`, jobs that ask for one or two GPUs have waited for days, while whole-node jobs started within minutes (entry of 2026-11-14, "A8's GPU equivalence test asks for a whole node's four GPUs"). `a8_job.sh` asks for one GPU.
  - Each Phase A step must also finish inside one job: a step stopped part-way is a failed attempt, and two make it "not tested" (rule `not_tested_after_retry`). The wrapper's time budget is therefore set per job, and a non-resumable step stopped by it fails the job.
  - A slot may ask for more host memory than the default 120 GB. The frozen loader uses `device_map="auto"` with no memory cap, so a large model's float32 gate stage may be placed partly in host memory rather than fail on the GPU.
- **One test file changed.** Three tests in `tests/test_a8.py` asserted that the section was still pending.
  - The pending case now runs on a copy of the draft with the section pending.
  - The launcher and the A8 pre-run check are shown to refuse while the section is pending.
  - Two new tests check that the pins hold for exactly the Code table's files, and that a changed or missing file is refused.
  - No other test or file changed. The other 14 files are as checked on 2026-11-14.
- **Checks.** Locally the 17 pins hold and the design hash is unchanged (`95dd41b5...`). The A8 tests pass (counts in PREREG_A8's dated note).
- **Still to come in item 2.** On the cluster: the pinned files synced to `~/rds/hpc-work/study3` and checked there with `sha256sum -c`; the GPU equivalence result recorded (jobs 40986052 and 40990285); then the timing smokes and run settings, by dated note.
- **What stays the same.** The design block and its hash, every frozen file and data pin, and the launcher's checks and commands. No A8 output exists.
- **Disclosure.** Decisions table row 96; PREREG_A8, dated notes.

## 2026-11-15: A8's timing smokes are its first launcher runs, and Phase A runs with two GPUs per step (pre-data ruling on run settings; before any A8 output)

- **Why.** Item 2 of A8's Freeze checklist asks for timing smokes, read for mechanics only, and for run settings set, before any A8 output. The launcher has no smoke mode: it builds each step's full frozen command from the block (`max_trials` is always None), so a separate smoke would need new code. Run settings (GPU and shard counts) cannot change a successfully scored cell (PREREG_A8, "Errors, memory and run settings").
- **Ruling.**
  1. **The mechanics run.** The first A8 job runs one step alone: Gemma 4 31B's gates, through `slurm_jobs/a8_node.sh`. Its launcher record and Slurm accounting are read for status, seconds, memory and GPU count only. The gate verdicts are read only by the rules that use them. If it ends with status ok, the rest of Phase A follows.
  2. **Phase A's settings.** Every Phase A step (gates, delivery, ladder, a3) of both models runs with two GPUs, as two-GPU slots in whole-node `gpu2` jobs with a budget of 700 minutes, since the 32B gates (about 7 h) and A3 (about 4.3 h) cannot be split. Gates slots get 240 GB of host memory.
  3. **Later settings.** A1's, A2's and A4's shard and GPU counts are set by a dated note after Phase A, from Phase A's launcher records and run reports read for mechanics only (status, seconds, peak GPU memory, forwards), before any A1, A2 or A4 output exists.
- **Why two GPUs.**
  - On one 80 GB A100, Qwen3-VL-32B's bfloat16 weights (about 67 GB) leave about 13 GB. Qwen3-VL-8B's A2 run reports show a peak of 23.5 GB in its last slices, about 6 GB above its weights, and the 32B model has twice the attention heads.
  - A step that runs out of memory is a failed attempt, and a Phase A step has two (rule `not_tested_after_retry`; dated note of 2026-11-09).
  - Gemma 4 31B (about 62 GB) has more room. It also runs with two GPUs, so that both models' Phase A share one setting and the float32 gate stage (about 124 to 133 GB) fits on the GPUs instead of partly in host memory.
- **Cost.** Phase A at two GPUs per step is about 55 GPU-hours, against about 28 at one (compute table), of about 2,472 left.
- **What changes.** Only where the run settings come from, and when: Phase A's from the compute table and the frozen siblings' run reports, the other steps' from Phase A, instead of all from separate smokes.
- **What stays the same.** The design, the commands, the rules and the thresholds. Nothing of A8 is read beyond mechanics before its analysis runs.
- **Disclosure.** Decisions table row 97; PREREG_A8, dated notes.

## 2026-11-15: A8's GPU equivalence test passed: sharded A1 runs reproduce the frozen run record for record (Freeze checklist item 2; before any A8 output)

- **Result.** Job 40990285 (entry of 2026-11-14, "A8's GPU equivalence test finishes in a second job") ended COMPLETED, exit 0, at 22:02 on 2026-11-14. Its reports were read on 2026-11-15 at 21:25, once the SSH connection was back.
  - In both conditions, real and mismatch, the two frozen runs were identical: 6 of 6 records, the same ids in the same order, 0 differing.
  - In both conditions, the merged shards were identical to the frozen run: 6 of 6 records, 0 differing.
- **Rule applied.** `a1_gpu_rule` is met. A1 on A8's models therefore runs through the sharded runner, as the design plans (PREREG_A8, "Lead decisions, 2026-11-09", item 3). The shard counts are set after Phase A by dated note (entry "A8's timing smokes are its first launcher runs").
- **Also done.**
  - The held `gpu2` copy of the test, 40399722, was cancelled.
  - The 17 pinned files were synced to `~/rds/hpc-work/study3`, and `sha256sum -c` there gave 17 OK.
  - The two model symlinks that PREREG_A8's "Storage" section names were created. `a8_preflight.py` passed for both models.
  - With that, item 2 of the Freeze checklist is complete. The first A8 job, Gemma 4 31B's gates (41047243), was given a node at 21:29:36 and began running at 21:35:04. Details are in PREREG_A8's dated note.
- **What stays the same.** The design, rules, thresholds and code. No A8 output had been read.
- **Disclosure.** Decisions table row 98; PREREG_A8, dated notes.

## 2026-11-15: The frozen Gemma gate adapter cannot run on Gemma 4 31B; its gates get the one retry the rules require, and the rest of Phase A goes in (pre-data ruling on run logistics; no A8 result exists)

- **What happened.** A8's first job, the mechanics run (41047243; entry "A8's timing smokes are its first launcher runs", row 97), ended with launcher status `failed` after 443 seconds.
  - Its checks passed and the model loaded on two GPUs.
  - The frozen gate script then stopped on its first forward pass, in its layer hook (`TypeError: 'NoneType' object is not subscriptable`, `scripts/vision_gates.py` line 539).
- **Cause.** The frozen adapter for the code key `gemma4` assumes per-layer inputs, which Gemma 4 E4B has. Gemma 4 31B has none (`hidden_size_per_layer_input` is 0 in its config), so the hook receives None. The fault is in frozen code for this one architecture, not in the job set-up.
- **The rule that applies.** PREREG_A8 lead decision 5 and block rule `gemma4_31b_gates`: if the frozen `gemma4` gate adapter cannot run on 31B, there is no gate result, and the model is ineligible for A2 and A4. By the stop rule it does not run A1. No code changes.
- **Ruling.**
  1. **Gemma 4 31B's gates get one retry, at the same settings.** Rule `not_tested_after_retry` closes a step only after two attempts, and A8's pinned family code waits until then.
     - The launcher never overwrites an output, so the first attempt's gate file, which has no verdict, moves unread to a `crashed_attempts` folder. No rule reads that folder.
  2. **The rest of Phase A goes in now.** Row 97 made that conditional on the mechanics run ending ok. It did not end ok. But everything that run was meant to check worked end to end:
     - the wrapper's slot;
     - the launcher's checks;
     - two visible GPUs;
     - the model's load.

     The stop came from the gate adapter's per-layer assumption. No other Phase A script makes it: the frozen A3, delivery and ladder scripts do not use per-layer inputs. Every step keeps its two attempts.
  3. **Packing.** Four whole-node `gpu2` jobs, 41048787 to 41048790, were submitted at 21:47.
     - Each runs two steps, with two GPUs per step.
     - Steps are paired by the compute table's step times.
     - Each gates step gets 240 GB of host memory.
- **Cost.** About 55 GPU-hours, as row 97 estimated, plus about half a GPU-hour each for the mechanics run and the retry.
- **What stays the same.** The design, rules, thresholds and frozen code. Gemma 4 31B still runs A3, delivery and ladder, since A3's family does not depend on the gates.
- **Disclosure.** Decisions table row 99; PREREG_A8, dated notes. If the retry stops the same way, Gemma 4 31B's gates count as not tested, and its A1, A2 and A4 do not run. A8's report states this under lead decision 5.

## 2026-11-15: Qwen3-VL-32B's gates run on one GPU, because the frozen gate script's layer hooks cannot span two (pre-data ruling on run settings; no gate result exists)

- **What happened.** Qwen3-VL-32B's gates (job 41048787, two GPUs; row 97) stopped on their first forward pass, after 6 minutes, in the frozen script's layer-output hook: `RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cuda:1)` (`scripts/vision_gates.py`, line 555).
- **Cause.** The hooks index each layer's output with the image positions, which are held on the first GPU. With `device_map="auto"`, the 32B model is split over the two GPUs, so the first layer on the second GPU fails.
  - The cause is the setting, not the model. The frozen siblings ran this script on one GPU, where every layer runs on one device.
  - Row 97 chose two GPUs for headroom. It did not foresee that the gate script's hooks need a single device.
- **Ruling.**
  1. **Qwen3-VL-32B's gates are retried on one GPU, with 240 GB of host memory** (job 41051063). On one GPU, a layer that does not fit is held in host memory and runs on that GPU.
  2. **If that retry fails, the gates count as not tested for Qwen3-VL-32B,** so there is no gate result. The frozen gate script then has no setting on this hardware under which it runs: two or more GPUs fail in the hooks, and one GPU is the only other setting.
     - Rule `not_tested_after_retry` asks for a retry "at the same run settings or more GPUs", so that a retry with fewer resources cannot close a step. Here the extra GPU caused the failure.
  3. **Two GPUs stay the setting for A3, delivery and ladder.** Their frozen scripts register no layer hooks, and nor do A1's, A2's and A4's, whose settings come later.
- **Also recorded.**
  - Both models' delivery steps ended ok (job 41048789).
  - Gemma 4 31B's gates retry (job 41048790) stopped as the first attempt did, so its gates count as not tested (rule `not_tested_after_retry`; entry above, row 99). By lead decision 5 it is ineligible for A1, A2 and A4.
- **What stays the same.** The design, rules, thresholds and frozen code. No gate result exists, and no A8 output was read beyond launcher status and errors.
- **Disclosure.** Decisions table row 100; PREREG_A8, dated notes.

## 2026-11-15: Qwen3-VL-32B's gates count as not tested after the one-GPU retry ran out of memory (rule of row 100; no gate result exists)

- **Result.** The one-GPU retry (job 41051063, entry above) stopped on its first forward pass with CUDA out of memory. 77.8 of the A100's 79.3 GiB were allocated, and only 167 MB were reserved but unused. The launcher's status is `out_of_memory`.
- **Rule applied.** Row 100: if the one-GPU retry failed, Qwen3-VL-32B's gates count as not tested, since two or more GPUs fail in the frozen hooks and one GPU is the only other setting. There is no gate result. By the stop rule, Qwen3-VL-32B does not run A1, and it is ineligible for A2 and A4.
- **Consequence.** Gemma 4 31B's gates are also not tested (row 99, lead decision 5). So under the rules as they stand, no A8 model enters A1, A2 or A4, and A8 ends after Phase A (A3, delivery and ladder for both models). The reason is that the frozen gate script cannot run either model on an 80 GB A100.
- **Put to the author.** A dated deviation for Qwen3-VL-32B only (NEEDS_INPUT item 14).
  - In the gate hooks, the position index would move to each layer's own device. Nothing else would change.
  - It would be checked first on the frozen sibling: the frozen script on one GPU twice, the patched script on two GPUs once.
  - It would override this entry's consequence for Qwen3-VL-32B and needs a change to A8's pinned code.
  - Until the author decides, nothing beyond Phase A is submitted.
- **What stays the same.** The design, rules, thresholds and frozen code. No gate result exists.
- **Disclosure.** Decisions table row 101; PREREG_A8, dated notes.

## 2026-11-17: Qwen3-VL-32B's gates run through device-aware hooks, checked first on the frozen 8B (dated deviation, option (b) of NEEDS_INPUT item 14; before any gate result of Qwen3-VL-32B and before any A8 output was read)

- **The author's instruction (2026-11-17).** Adopt option (b) of NEEDS_INPUT item 14. This entry overrides, for Qwen3-VL-32B only, the consequence of row 101.
- **What changes.**
  - `research/scripts/a8_gates_device.py` runs the frozen gate script (`scripts/vision_gates.py`), byte-identical, with each frozen layer hook given its position index on the device of the tensor it indexes. Captures stay where the frozen hooks put them.
  - The launcher (`research/scripts/a8_launch.py`) runs Qwen3-VL-32B's gates through it (`DEVICE_HOOKS`, that model and step only), and its record says so.
  - The new files and the changed launcher are pinned in PREREG_A8's "Code hashes" (21 pins). The design block and its hash are unchanged.
- **The check, before Qwen3-VL-32B's gates run.** `slurm_jobs/a8_gates_device_check.sh`, one whole-node job: the frozen gate command on the frozen Qwen3-VL-8B at bfloat16, twice on one GPU each, and once through the hooks on two GPUs. Then `research/scripts/a8_gates_device_check.py` applies the rule of `a1_gpu_rule`, leaf for leaf: each file complete with a verdict; the same leaves in all three; apart from timings, the two frozen files equal; and the patched file equal to them. The job checks the code pins before it runs anything, and the frozen 8B gate file must not change.
- **Stop rule, set before anything runs.** The deviation ends, with no second change, if the 8B check fails to run, the patched file differs from the frozen pair, or Qwen3-VL-32B's patched gates stop on any other device error. A8 then ends after Phase A, as under option (a).
- **If Qwen3-VL-32B's gates pass,** A1, A2 and A4 follow for it under A8's unchanged rules. A3's summary, A8's first scored result, may now run, since the deviation was decided without it.
- **What stays the same.** The design, rules, thresholds and the frozen gate script. Gemma 4 31B stays not tested (lead decision 5). No gate result of Qwen3-VL-32B exists, and no A8 output was read.
- **Disclosure.** Decisions table row 102; PREREG_A8, dated notes and "Code hashes". Written on 2026-11-20: the commits of 2026-11-17 (`d93228d`, `3b814ab`) cited this entry, but the session that made them ended before it was written. The content is that of NEEDS_INPUT item 14 and those commits; nothing was decided after 2026-11-17.

## 2026-11-21: The main text is reframed around answers against cues, with length cut 7 (the author's instruction; after every analysis but A8 was locked; no A8 output read)

- **The author's instruction (2026-11-21).** "Construct a comprehensive plan for how this paper's impact and headline can be improved and implement it." The plan, with its diagnosis and what remains, is `research/paper/v2/IMPACT_PLAN.md`.
- **What changes.**
  - Title (a working title; the choice is the author's) and abstract: the abstract now leads with the question the paper answers, gives Gemma 4's cue-level result with its size against human agreement, and closes on the take-home ("Human-like face reading must be tested on cues, not answers"). It no longer uses outline.md's scenario sentence S6, a drafting aid that no amendment fixes.
  - Introduction: four passages moved to Supplementary Methods, Section S2, and one to S11, word for word. A new paragraph states what was done and found, from the locked Results only.
  - Results: reordered, merged and retitled as findings (nine sections). The drafting scaffold is kept in comments beside each section. Amendment labels are replaced in the visible text by plain names, with the labels kept in Methods. Old Section 8 is replaced by a pointer to Table 1, which holds every cell.
  - Discussion: continuous prose with no subheadings, as the journal asks. The A8 branches drafted before data are kept in a comment for the fill.
  - Figure legend titles state each finding. Table 1's header and note use plain names (`research/scripts/make_table1.py`, rebuilt; cells unchanged). The cover letter follows the new frame.
  - Supplementary Methods: 33 Results paragraphs, 5 Introduction passages and 17 Discussion paragraphs moved in word for word, copied by script from commit `bb3f90b`, with pointers renumbered and a note mapping old section numbers to new.
  - `research/scripts/manuscript_words.py` (with `tests/test_manuscript_words.py`) now counts words against the limits, so the count no longer depends on a session's ad hoc script.
- **What stays the same.** Every class, number, threshold, rule, eligibility and disclosure. Every value in the main text keeps its registry marker. An automated comparison found every number of the old Introduction, Results and Discussion still visible in the paper. It flagged only file:line references from the scaffold, which is kept in comments. The wording rules of outline.md and the amendments hold. No A8 output was read.
- **Counts** (by `manuscript_words.py`). Abstract 150 words, against 147 before (limit 150). Main text 4,863 words, against 9,420 as a reader saw it before, or 7,080 of prose without the scaffold (limit 5,000). That leaves about 140 words for A8.
- **Why.** The draft's headline was a list of per-model classes, the citeable cue-level result came late and without its size, and the text read as a preregistration log at nearly twice the length limit. An independent editor-style read, given the paper files only, put the chance of being sent out for review at about 15% as drafted.
- **Disclosure.** Decisions table row 103. The corrections made at the same time are the next entry.

## 2026-11-21: Seven statements corrected, each narrower than before (found by the independent read of 2026-11-21; checked against the locked text)

- **Withdrawn: the behaviour gap as the theory's demonstration.** The Discussion said: "Behaviour and cue effects came apart in size on the same stimuli (Section 6). Judged by its outputs alone, Gemma 4 would have looked only weakly similar where its cue effects were aligned, the opposite direction to Proposition 2's example. That is the case the theory needs, observed. It is not proof of cue use." Results, Section 6 said: "The identifiability result allows this, and here CEA is the higher of the two."
  - Both are withdrawn. The comparison has no noise ceiling. Each configuration's human response rests on that configuration's own trials, far fewer than the trials behind each cue effect, so the gap may be noise. And on a randomised design, Proposition 3 says behaviour does constrain cue effects for linear observers.
  - Results, Section 5 now says all of this. The Discussion reports the gap as a descriptive observation that a noise ceiling would settle (IMPACT_PLAN.md, step 11).
- **Narrowed: published designs.** The Discussion's opening said that "the design we used before, and several published designs, let option position or prompt text identify the answer". Results, Section 1 shows that only for our design. The published designs could not rule it out, which the text now says.
- **Narrowed: Molmo2 at chance.** "Though one stayed at chance" (abstract) became "although one never exceeded chance". Molmo2 was at chance on the composite input (.163) and below it on the single crop (.072). Results, Section 2 now gives both.
- **Narrowed: what the models saw.** "On rendered faces" (abstract) became "faces rendered from randomised facial-action recipes people had judged". Results, Section 4 now says that the models saw the same AU configurations, not the same stimuli, as Methods states.
- **Withdrawn: the abstract's closing sentence**, "Models differ in which degree of human similarity they reach". The randomised test approximates Schyns' second degree and does not meet it as framed (Methods), and an inconclusive result is not a degree.
- **Corrected: model size.** "Mid-sized" in the limits paragraph became "small", as Methods says.
- **Narrowed: the cover letter.**
  - "Five of ten contrasts" became the matches that hold under every sensitivity, with the rest described as depending on the items included.
  - "Matched no prediction" became "inconclusive, one moving against its prediction".
  - "Written to stand whatever the results are" was removed.
- **Class.** Claims narrowed or withdrawn, after every analysis but A8 was read. Each correction only narrows a statement. No class, number or threshold changes.
- **Disclosure.** Decisions table row 104. The withdrawn sentences are quoted here and are not moved to the Supplementary Information.

## 2026-11-23: A8's scored steps for Qwen3-VL-32B are deferred past the GPU shutdown, and A8 ends for this paper after Phase A (the author's instruction, option (a) of NEEDS_INPUT item 19; after A8's A3 summary was read; before Phase A's delivery and ladder outputs were read)

- **The author's instruction (2026-11-23).** "great proceed with all jobs", in reply to the recommendation of option (a) in NEEDS_INPUT item 19. The author had first asked why the wait was so long, whether `intr` could be used, and how essential A8 is to the paper.
- **Why.** Facts from the cluster at 09:35 and 09:59 on 2026-11-23 (scheduler state only; no A8 output read):
  - Job 41575304, the 8B check of row 102, had been pending since 2026-11-21 08:02, at priority 173 to 174: age 74, QOS 100 and a fair-share of 0. 391 and then 399 A100 jobs ranked above it, and the scheduler planned no start for it.
  - About 30 of the 74 A100 nodes were in maintenance reservations (`rebuilds`, since 2026-11-18), and 548 jobs were pending.
  - Paid (SL2) jobs carry a QOS priority of 500 against the free tier's 100, and age adds 1,000 over 28 days, about 36 a day. So the check would outrank only paid jobs submitted after about 2 December.
  - Every later step would restart at age 0: Qwen3-VL-32B's gates (about 7 hours on a node), then A1, A2 and A4 (about 500 to 600 GPU-hours).
  - `intr` allows one job per user at a time, of at most 60 minutes and 3 nodes. The check's frozen runs take about 1 h 44 min each (G4 alone 88 minutes), and the frozen gate script splits by gate only. A timeout would count as the check failing to run, and a split would be a second change. Either ends the deviation under row 102's stop rule.
  - The GPU nodes are reserved from 2026-12-07 07:00 to 2027-01-10 (`Dec2026-shutdown`).
- **What changes.**
  - Qwen3-VL-32B's gates are deferred past the shutdown by this dated note, and so are A1, A2 and A4, which depend on them. Deferral by a dated note is a "not run" reason that A8 fixed before data (Results and Discussion branches drafted 2026-11-12).
  - A8 ends for this paper after Phase A and A3's summary. Its final checks run now, in the order the A8 runbook gives (ROADMAP, Part 3, step 8):
    1. the weights' full hash (`a8_preflight.py --full_hash`);
    2. the single pull (`post_phase3.py pull a8`);
    3. Phase A's delivery and ladder outputs, read by their frozen rules and recorded;
    4. the paper's A8 slots, filled from the branches drafted before data.
  - Natural-clip RQ1, descriptive in A8, does not run, because it needs A1's merged files.
- **What stays the same.**
  - Row 102's deviation and its stop rule. The 8B check stays queued, at no cost. If it runs, it is read once on the cluster by its rule and recorded, and nothing else follows from it in this paper.
  - Gemma 4 31B stays not tested (lead decision 5; row 99).
  - No threshold, rule, family or verdict changes. A8 rows sit under the frozen rows and support a scope statement only. Nothing is inferred from the deferred steps.
- **If A8 resumes later** (for example in revision), it does so under its frozen design and row 102, by a further dated note. Its later outputs come back by a second pull with its own manifest, since this pull's manifest is written once.
- **Relative to data.** After A8's A3 summary was read (2026-11-21; both models pass) and before any delivery or ladder output of Phase A was read. The queue forced the deferral, as documented above, and A3's result is reported whatever the deferral.
- **Disclosure.** Decisions table row 105; PREREG_A8, dated note of 2026-11-23; Results, Section 8; Methods, "Larger models (A8)".

## 2026-12-13: An ICML 2027 version of the paper is prepared on branch `icml2027` (the author's instruction; after every analysis was read, A8's deferred steps aside)

- **The author's instruction (2026-12-13).** "Move this study on so that it is ready for submission ... consider the recommendations below ... think on this for longer and add/change suggestions as you see fit. then design a comprehensive plan of how to improve this study and implement it." The recommendations, from a separate chat that had seen only the results slide, asked how to raise the chance of acceptance at ICML or NeurIPS.
- **What changes.**
  - A second manuscript track, `research/paper/icml2027/`, with its plan (`PLAN.md`). The plan checks the pasted advice against the repository (Section 1), recommends ICML 2027 with the contribution type "Datasets, Evaluations and Benchmarks", and orders new work in three tiers.
  - Work runs on branch `icml2027`, cut from `p1-pipeline` at `96cec9e`, and reaches `main` through pull requests with true merge commits.
- **What stays the same.** The Nature Human Behaviour manuscript in `research/paper/v2/` is unchanged and stays the alternative. Every frozen design, threshold, rule, family, verdict and locked number. The wording rules of `outline.md` and the amendments apply to the ICML text unchanged (`PLAN.md`, Section 3.4).
- **Facts that bind the plan (ICML 2027 call and author pages, read 2026-12-13).** Abstract and author list by 14 January 2027, paper by 22 January, both 23:59 AoE; 8 pages plus unlimited appendix; double-blind; one contribution type; an AI disclosure statement for substantive use of generative AI; no paper "substantially similar" to one submitted in parallel to a journal. So the paper cannot be under review at Nature Human Behaviour and ICML at once.
- **Class.** Repository or process. Nothing in the claims.
- **Disclosure.** Decisions table row 106.

## 2026-12-13: Five exploratory analyses for the ICML version, defined before any of them is run (post hoc; after every confirmatory result was read; labelled exploratory wherever they appear)

- **Why.** The ICML version needs numbers the frozen analyses do not give: what a fixed-position design would have reported, how people score on the same items, whether the gap between answer agreement and cue alignment on the renders survives a noise ceiling (IMPACT_PLAN.md, step 11, recommended on 2026-11-21 and never run), what the answer-level metrics used in the literature say about the same models, and whether cue alignment holds under a single option order. All five read only locked outputs and public human data. None enters a Holm family, changes a class or replaces a locked number. Script: `research/scripts/icml_exploratory.py`, with tests; outputs in `research/reproduction/icml_e{1..5}_*.json`. Seeds 42; bootstrap draws 10,000 unless stated.
- **E1, fixed-first accuracy.** Inputs: the A1 rotation files read by the frozen A1 analysis (`results/baseline/eu_emotions/{model}/..._rot{0..4}_{real,mismatch}.json`) and the A3 cells (`results/face_input_validity/cells_{model}.jsonl`). A1's rotation 0 puts the acted label first on 243 of 243 items with the same prompt, which is the withdrawn v1 layout run with the fixed decoder. Per model and condition: accuracy at the rotation where the acted label is first; the five-rotation mean (A1's estimand); their difference; and the face-swap delta a fixed-first design would have measured (real minus mismatch at that rotation). Correctness is the frozen field (`correct`, the modal answer of 20 draws on A1; the arg max of the six exact option probabilities on A3). Errored trials count as wrong, as in the frozen A1 analysis. Intervals: actor bootstrap with the frozen `actor_bootstrap_ci`. Descriptive.
- **E2, human accuracy on the same items.** Input: `data/eu_emotions_human_entropy.json` (public item norms; the same six options; respondents saw the full silent clip, under a different procedure). Per item, the share of respondents choosing the acted label, and the share choosing None of the above. Reported: the mean over the 243 items with an actor bootstrap 95% CI, the mean per label, and the share of items whose human modal response is the acted label; model accuracy from the locked A1 and A3 summaries beside it, copied, not recomputed. Descriptive.
- **E3, a noise ceiling for answer agreement on the rendered faces.** Inputs: the locked A4 and A9 cells, manifests and summaries; the public Snoek and Liu trial-level data. Statistic: the frozen `behaviour_metrics` output correlation (option means removed, Pearson over stimuli and options, main set). Human reliability: each configuration's trials split at random into two halves (configurations with at least two trials), per-configuration mean responses computed in each half, the same option-centred Pearson correlation between halves, averaged over 200 splits and stepped up by Spearman-Brown. Model reliability: the stimulus's rotations split into two halves of equal size (200 random splits), the same statistic, stepped up. Ceiling: the square root of the product of the two reliabilities. Corrected output correlation: the observed value over the ceiling, with a 95% bootstrap interval over stimuli (1,000 draws, reliabilities held fixed). Set beside it: residual CEA from the locked summary and residual CEA over the square root of the product of its own reliabilities (the A4 human ceiling squared and the model's `r_s`), copied from the locked files. Reading, fixed now and descriptive: the gap "survives the ceiling" on a dataset where Gemma 4 is aligned if the upper end of the corrected output correlation's interval lies below that dataset's corrected residual CEA. The two statistics differ in kind (a correlation over stimuli against a cosine over cues), so a surviving gap is a descriptive observation, never a test.
- **E4, answer-level metrics on natural clips.** Inputs: A1's real files (composite input, five rotations; response distribution over the 20 draws, averaged over rotations in the canonical option order) and A3's real cells (exact option probabilities, softmax over the six options, averaged over rotations); the human item norms. Per model and input: accuracy (as the frozen analyses compute it, a consistency check); Pearson correlation over items between the model's and people's probability of the acted label; mean Jensen-Shannon divergence (base 2) between the model's and people's distributions over the six options; agreement of the model's modal option with the human modal option, with Cohen's kappa; and error consistency (Geirhos et al.), kappa between the model's correctness and the correctness of the human modal response. Actor bootstrap 95% CIs. Set beside: the locked natural-clip pattern scores and the locked A4 and A9 residual CEA values. Reading: descriptive, which model ranks first on each metric.
- **E5, cue alignment under a single option order.** Inputs: the locked A4 and A9 cells and their frozen estimators. Residual CEA recomputed with each model's responses from one rotation at a time, in place of the mean over the complete rotation set, with the frozen effect fit, ridge strength, human matrix and common-profile removal; stimuli with a usable response on that rotation enter. Reported: each single-rotation value, their range, and the locked full-set value beside them, with the blind-readout value from A4's locked summary. No intervals and no decision. Descriptive: how far one fixed option order can move the statistic.
- **Details of E1, E2 and E4, fixed before any of them ran (2026-12-13, same day).**
  - **E1.** The A1 files are read through the frozen `analyse_rotation.py`, hash-checked and wrapped exactly as `analyse_rotation_run.py` does. The A3 cells are read through A3's frozen `item_estimates`. The script stops unless its rotation means equal the locked accuracies to 1e-12. The sign-flip *P* for the fixed-first delta uses the frozen function and is descriptive.
  - **E2.** People's modal response is "correct" on an item only if the acted label holds the single largest share. Crowd modal accuracy is the share of such items. It is the analogue of a model's arg max, and mean respondent accuracy is the analogue of the expected accuracy of a sampled answer.
  - **E4, A1.**
    - The model's distribution pools its parsed answers over the five rotations' 100 draws. Unparsed draws are dropped and the rest renormalised.
    - The mean unparsed share is reported.
    - An item with no parsed draw is left out and counted.
  - **E4, A3.** Each rotation's six joint log probabilities go through a softmax, are mapped to the canonical order and are averaged over the five rotations. Only items with all five rotations enter, as in A3's estimand.
  - **E4, canonical order and modes.**
    - The canonical order is the norms' `human_options`.
    - The model's modal option is the arg max. A tie counts as disagreement and as wrong.
    - Items whose human distribution has a tied maximum leave the modal metrics and error consistency. Their number is reported.
  - **E4, references.** One reference row: the Jensen-Shannon divergence of the uniform distribution from people's. It is a scale reference, not a model.
  - **Intervals.** Percentile intervals from an actor bootstrap: 17 actors, 10,000 draws, seed 42.
- **Details of E3 and E5, fixed before either ran (2026-12-13, after E1, E2 and E4 had run; neither E3 nor E5 had been run).**
  - **E3, responses and check.**
    - Model responses come from the frozen functions: `stimulus_responses` on A4's datasets, and on A9 `configuration_responses` under the design its recovery chose.
    - The observed output correlation is recomputed with the frozen `behaviour_metrics`. The script stops unless it equals the locked value to 1e-12.
    - Human tables follow the frozen ones: A4's from the Snoek trials grouped by configuration, A9's from Liu's response codes.
  - **E3, human halves.**
    - Each configuration's trials are permuted at random and cut in two. With an odd count, the first half gets the extra trial.
    - Configurations with fewer than two trials are left out.
    - 200 splits, seed 42. Mean correlation, then Spearman-Brown.
  - **E3, model halves.**
    - The rotation set is split into two halves of equal size. Every distinct split is enumerated: ten for six rotations, three for four. 200 random splits would only repeat them.
    - Under A9's design B, each half is the mean over the four faces of that half's rotation mean.
  - **E3, ceiling and corrected value.**
    - Ceiling: the square root of the product of the two reliabilities, each floored at 0.
    - Corrected residual CEA: copied from the locked `residual.over_ceiling`. That is the frozen correction, residual CEA over the human residual ceiling times the square root of the model's `r_s`.
    - Interval: the stimulus bootstrap draws one row index for both matrices.
    - E3 covers A4's four datasets and A9, for both models. The reading of the gap is stated for the cells where Gemma 4 is Aligned.
  - **E5.**
    - For each rotation, the model's response is the softmax of that rotation's joint log probabilities, in canonical order. Stimuli with a usable response on that rotation enter. Under A9's design B, a configuration needs that rotation on all four faces, and gender is 0 as frozen.
    - The fit is the frozen `fit_tau`, with the dataset's human ridge and the frozen design. Residual CEA is the frozen `cosine` of `remove_common` on both matrices.
    - The full-set residual CEA is recomputed by the same code from the frozen `stimulus_responses`. The script stops unless it equals the locked value to 1e-9.
    - The blind-readout value is A4's locked `cfa_six_labels`, a raw CEA on the option-free readout. It is copied, not recomputed.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 107; the ICML appendix, "Exploratory analyses", which states that each was defined here before it ran.

## 2026-12-13: Two further exploratory analyses for the ICML version, E6 and E7, defined before either is run (post hoc; after every confirmatory result was read; labelled exploratory wherever they appear)

- **Why.** On 2026-12-13 the author asked whether the improvements had been carried out, not only prepared. Two points of the pasted advice need no new model output and were still open: whether the models change their answer at all when a clip's frames are reordered ("test whether the models even change their answer when frames are shuffled"), and why 243 items are enough ("say why 243 items is enough to detect the effects"). Both analyses read only locked outputs. Neither enters a Holm family, changes a class or replaces a locked number. Script: `research/scripts/icml_exploratory_e6_e7.py`, with tests; outputs `research/reproduction/icml_e6_frame_order.json` and `research/reproduction/icml_e7_face_swap_sensitivity.json`. Seed 42 throughout.
- **What was known when this entry was written.** A2's locked summaries hold, per model, the share of clips whose option-free top family changes under each video condition, and the rate at which the two shuffles of one clip disagree with each other (the frozen `shuffle_nuisance`). Those point values were read on 2026-12-13, before this entry: Gemma 4 .226 and .251 for the two shuffles, .206 for reverse, .391 for the apex frame alone, .198 between shuffles; Qwen3-VL .189, .226, .169, .366 and .193. Nothing else in E6 has been computed: no six-option change, no paired excess, no interval. For E7, the locked deltas and intervals of A1 and A3 are known; no power has been computed.
- **E6, how far frame order moves the answer** (A2's video route; Gemma 4 and Qwen3-VL, the two models A2 ran).
  - Inputs: each model's A2 cells and run reports (`results/stimulus_interventions/cells_{model}_shard{0,1,2}.jsonl` and `run_{model}_shard{0,1,2}.json`), read by the frozen `load_shards` against the frozen design hash into the frozen `Cells`. The script stops unless its option-free change rates and between-shuffle rate equal the locked summary's (`research/reproduction/stimulus_interventions_{model}.json`) to 1e-12.
  - Two readouts per cell. Option-free: the frozen `top_family` (21 lexicon families). Six-option: each of the cell's two option orders gives a softmax over its six joint log probabilities; the two are matched by option name and averaged; the answer is the arg max, and a tie counts as a change.
  - Conditions: shuffle_a, shuffle_b, reverse, static_apex (the apex frame alone), trunc_first_third and trunc_last_third, each against the original on the video route.
  - Per clip: f_c = 1 if the answer under condition c differs from the original's; n = 1 if the two shuffles' answers differ from each other (the reordering reference: how often two arbitrary orders of the same frames disagree). Only clips with an ok cell under the original and all six conditions enter; their number is reported.
  - Reported, per model and readout: each condition's change rate; the reordering reference; each condition's paired excess over the reference (mean of f_c - n); the mean of the two shuffles' excesses; and the difference between the apex frame alone and the mean of the two shuffles (mean of f_static_apex - (f_shuffle_a + f_shuffle_b)/2). Each with a 95% percentile interval from an actor bootstrap (17 actors, 10,000 draws, seed 42), by E1's `actor_bootstrap`. Copied beside them, not recomputed: the locked mean change of the acted family's log-ratio, basic and complex labels, under each condition (`descriptive_changes`).
  - Reading, fixed now. The shuffles' mean excess over the reference: "the clip's own order is favoured" if its interval lies above 0; "within .05 of the reordering reference" if its interval lies inside (-.05, .05); otherwise "unclear". The apex-minus-shuffles difference: "one frame changes the answer more than reordering does" if its interval lies above 0. These are descriptions, not tests. None is a claim about how a model processes order: A2's frame-order contrasts were Inconclusive apart from one Opposes, none was null, and Qwen3-VL's video input merges pairs of frames, so order within a pair is partly lost.
- **E7, sensitivity of the face-swap test** (A1's composite input and A3's single face; all three models).
  - Question: what face-swap delta could the frozen test have detected, with these 243 items from 17 actors?
  - Inputs: as E1, A1's rotation files through the frozen A1 analysis and A3's cells through A3's frozen `item_estimates`. Per item, d_i = a_i - b_i, the rotation means of real minus mismatch correctness. The script stops unless the mean of d_i equals the locked delta to 1e-12.
  - Simulation, per model and input: centre the d_i on zero, add a shift s (the true delta), and draw 1,000 studies, each with 17 actors resampled with replacement together with their items. In each, apply the frozen rule for face dependence at the strictest Holm step for three models: one-sided sign-flip P over actor totals below .05/3, and an actor-bootstrap 95% interval that excludes zero. To keep run time down, P comes from one fixed set of 20,000 random sign patterns (the frozen test draws 100,000) and the interval from 1,000 bootstrap draws (frozen: 10,000). Shifts from 0 to .20 in steps of .005. One generator, seed 42, drawn in a fixed order.
  - Reported: power at each shift; the smallest shift on the grid with power at least .80 (the minimum detectable delta), beside the locked observed delta; the same at .05, the most lenient Holm step; and, as a check, the normal approximation (z at 1 - alpha plus z at .80) times the actor-bootstrap standard deviation of the observed delta.
  - The shift model keeps the observed spread of item differences and moves only their mean. E7 describes the test's sensitivity after the fact; it is not a power analysis made before data.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 108; the ICML appendix, "Exploratory analyses", which states that each was defined here before it ran and what was known when it was defined.
- **Correction (2026-12-13, after E6 ran; the analysis is unchanged).** Two condition names above were glossed loosely. `static_apex` is the apex frame repeated eight times, so it removes the motion but keeps the input size; it is not "the apex frame alone". `trunc_first_third` and `trunc_last_third` each resample eight frames inside that third of the clip (`scripts/stimulus_interventions.py`, `PREREG_A2_DRAFT.md` line 75). The computation, the comparisons and the reading rule are as written; only the glosses were wrong. The phrase "one frame changes the answer more than reordering does" in the reading rule and in the output file means the repeated apex frame.


## 2026-12-13: Four further exploratory analyses for the ICML version, E8 to E11, defined before any is run (post hoc; after every confirmatory result was read; labelled exploratory wherever they appear)

- **Why.** An independent ICML-style review of the draft, commissioned by the implementer on 2026-12-13, asked: how the Stage 3 decisions depend on the 0.30 bound; what lambda_min the Stage 2 design itself has (the paper recommends reporting it); whether the Stage 2 pattern score survives removal of the response profile a system shares across cues, notably for Molmo2, which chose None of the above on 0.579 of composite cells; what Stage 2 gives on the face crop, where every model's face is delivered; and where individual human observers and a textbook theory fall on the residual CEA scale. Each analysis reads only locked outputs and public human data. None enters a Holm family, changes a class or replaces a locked number. Script: `research/scripts/icml_exploratory_e8_e11.py`, with tests; one output file per analysis, `research/reproduction/icml_e8_bound_sensitivity.json`, `icml_e9_stage2_spectrum.json`, `icml_e10_stage2_residual.json` and `icml_e11_cea_anchors.json`. Seed 42 throughout.
- **What was known when this entry was written.** Every locked Stage 3 value (residual CEA, intervals, Holm P, R_S, gates, decisions; A4 and A9), the locked Stage 2 raw pattern scores (.549, .418, .543 on the composite cue input) and their P values, the cue spectra of `cfa_identifiability.json` (EU-Emotion 15 LibreFace cues .054, 10 OpenFace cues .125), E4's answer metrics on both inputs, the face-token counts of the three delivery audits, and the preregistered subset sensitivities of A4 and A9 (registry rows "A4 sensitivities" and "A9 sensitivities"). Not computed for anything: the decision at any other bound, the spectrum of the Stage 2 design, any residualised Stage 2 score, any Stage 2 score on the crop, any per-subject residual CEA, any prototype matrix. `human_au_effects.json` holds a mean leave-one-subject-out correlation of raw effect matrices; no residual version exists.
- **E8, the decisions at other bounds** (A4: four datasets, two models; A9: two models). With the locked residual CEA, interval, Holm P, R_S, gates and signal P unchanged, apply the frozen rule with the bound c set to .20, .25, .30, .35 and .40: Aligned if gates and signal pass, the value is at least c, Holm P < .05 and the interval's lower end is above 0; Not aligned if gates and signal pass and the interval's upper end over the square root of R_S is below c; Inconclusive if neither or both. At c = .30 the script stops unless every locked decision is reproduced. Reported: the outcome grid. Reading: none beyond the grid. This is arithmetic on known values, so it shows how the rule responds to the bound and adds no new evidence.
- **E9, the spectrum of the Stage 2 design.** Build the frozen confirmatory design (four AU families, cues on the frames the composite input showed at 1 fps, spec "within": cues standardised, residualised on category and actor, standardised again) for the human responses on all 243 clips, by the frozen `pair_tables` and `build_design`, for each cue input (composite of both detectors, first detector, second detector). Reported: the eigenvalues of the correlation matrix of the design's cue columns, lambda_min, lambda_max, the condition number, and the bound factor 1/lambda_min. Descriptive.
- **E10, the Stage 2 pattern score without the shared profile, and on the crop** (all three models).
  - (a) Composite input, as frozen. Rebuild the confirmatory route of `same_clip_family_analysis.model_route` for the composite cue input (the same loaders, clip rule, human ridge strength, 4,999 permutations, seed 42, null plan "within_category"). The script stops unless the raw score and its P equal the locked values of `same_clip_family_model_{model}.json` exactly. Then compute the residualised pattern score: the Pearson correlation over cells of R(B_model) and R(B_human), where R removes from an options-by-families slope matrix its component along its own mean profile across families, u = m/||m|| with m = B 1/p and R(B) = (I - uu')B, the operator of residual CEA. Its one-sided P uses the same 4,999 null matrices, each residualised with its own mean profile, against R(B_human), as (1 + count of null scores at least the observed) / 5,000.
  - (b) Crop input. The same raw and residualised scores, with each model's responses taken from its A3 run: exact option probabilities averaged over the five rotations (E4's `softmax_mean`), on the clips with a complete real rotation set. The cue tables are those of (a), because no cue table exists for the crop's single apex frame, so cues and input are matched less closely than on the composite. The human ridge strength and the null plan construction are as in (a).
  - Reading, fixed now. In (a), a model's natural-clip alignment "survives removal of the shared profile" if the residualised P < .05, and "rests on the shared profile" otherwise. Scores in (b) are descriptive.
- **E11, two anchors on the residual CEA scale** (the four Snoek datasets; the second sample is not included, as its subject-level fits are not part of the locked pipeline used here).
  - (a) Individual observers. Refit each subject's effect matrix with the frozen `human_au_effects.fit_subject_effects` at the frozen ridge strength (0.1 basic, 1.0 conversational), on the 25-family do-effect basis. The script stops unless the mean over subjects reproduces the locked human matrix to within 1e-4. For each subject, residual CEA between its matrix and the mean of the other subjects' matrices. Reported per dataset: median, quartiles and range over subjects, and for each model the share of subjects whose value lies below the model's locked residual CEA. Reading: descriptive. A single subject's matrix carries that subject's sampling noise, which lowers its value, so the distribution understates how closely individuals' true effects agree with the group.
  - (b) A textbook theory. For basic emotions only, the prototype matrix of the frozen `human_au_effects.CLASSIC` (written down before any estimate was seen): entry 1 where a family is in a label's prototype and 0 elsewhere, "other" 0, each column then centred over labels. Reported: its residual CEA and raw CEA with each basic-emotion human matrix (WC, EA). Reading: descriptive; equal weights for every prototype AU are an assumption of this anchor, not of the theory.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 109; the ICML appendix, "Exploratory analyses", which states that each was defined here before it ran, what prompted it and what was known when it was defined.

## 2026-12-13: Amendment A10 goes ahead as option (a) of NEEDS_INPUT item 21 (the author's instruction; before any A10 model output)

- **The instruction.** Asked whether option (a) of item 21 was approved, the author replied: "please proceed with all jobs required to make this a paper likely to be accepted by icml". Option (a) is: A10.7 and the A10.6 renders on CPU from 23 December; A10.1, the A10.6 scoring and A10.5 on GPU from 10 January; then as much of A10.2 as the queue allows; then the cross-model analysis A10.3.
- **What follows now, on the Mac, before the cluster is back.** The freeze work of `research/PREREG_A10_DRAFT.md` that needs no cluster: `scripts/a10_design.py`, `scripts/a10_run.py`, `scripts/a10_analyse.py`, the job scripts and their tests. No model weights come to the Mac, and no A10 model output can exist before the tag `a10-freeze`.
- **What follows on the cluster (from 23 December, with the author's login).** Downloads of the panel weights and the expression classifier, each hashed; the runner-equivalence job; the A10.6 renders. Then the audit and the tag `a10-freeze`. Only then A10.7 on CPU, and the GPU parts from 10 January, in the order of option (a).
- **Not covered by this instruction, so asked separately (NEEDS_INPUT item 25):**
  1. which project's GPU jobs go first between 10 and 19 January, this one or the social world model;
  2. whether this project may use the `intr` queue. The author's yes for `intr` on 2026-12-10 covers the social world model programme only.
- **Unchanged.** A1 to A9, their frozen code and every locked result. The deadline rule of the draft stands: anything not analysed by 19 January 2027 goes to the rebuttal and to the NeurIPS or TMLR version.
- **Disclosure.** Decisions table row 110; `research/PREREG_A10_DRAFT.md` itself, frozen in place at the tag `a10-freeze`. (Corrected the same day: this line first said that a separate PREREG_A10 would be written from the draft at the freeze. As for A9, the draft file stays the amendment's one place, because `scripts/a10_design.py` reads its block and checks its hash; a second copy could drift from it. `research/A10_RUNBOOK.md`, step 9.)

## 2026-12-13: A10 draft revised after an independent audit of its code (before any A10 output)

- **What happened.** A read-only audit of the A10 code (`scripts/a10_*.py`, the job scripts, the tests and `cuealign/hf_runner.py`) was checked against A3's, A4's and A9's frozen code. It reported three bugs, five risks and four tests that would pass for the wrong reason. Each finding was checked against the code before any change; all held.
- **Bugs fixed.**
  1. The A10 job scripts read A3's clips without A3's cv2 4.11 overlay and decoder preflight (Amendment A1.1). About 50 of the 243 clips would have failed their frame-hash check, each also costing its partner item.
  2. The runners required the Snoek archive, which only the Mac's analysis reads and the cluster sync leaves out.
  3. The A10.7 analysis did not check that the classifier's output was complete, so a missing shard would have read as faces not found.
- **Risks closed.**
  - A10.1's consistency check could pass vacuously: a rerun that overwrote a locked summary would compare it with itself, and Molmo2's cells were not checked to be complete.
  - The generic runner likely gave Gemma and Pixtral two BOS tokens. It now follows transformers' own rule, which the study's Gemma 4 adapter uses.
  - A panel model could be scored before the freeze through the equivalence step's folder option, which is removed, or on an unqualified device or environment.
  - The prototype renders were not pinned or compared with A4's.
  - Holm families depended on which models had finished.
- **Design changes, all before any A10 output.**
  - Equivalence records are kept per device, outside the block, with a device rule.
  - Holm families are fixed in advance, with p = 1 for a member that does not finish.
  - A4's Stage B is limited to the sets A10 analyses: `main` and `replicate`, 64,552 cells per model instead of 78,096.
  - The A10.6 manifest is pinned and its renders are checked against A4's twins.
  - V2's input is chosen only where it moves the scores.
  - Each step is detailed in `research/PREREG_A10_DRAFT.md`, section "Settled after the code audit". The design block's hash changed accordingly.
- **Unchanged.** A1 to A9, their frozen code, every locked result, and every A10 estimand, threshold and decision rule. The generic runner's change touches only special tokens, and the equivalence check on the cluster tests it before any panel model is scored.
- **Disclosure.** Decisions table row 111; `research/PREREG_A10_DRAFT.md`.

## 2026-12-13: A10 draft revised after the auditor's second read (before any A10 output)

- **What happened.** The auditor of row 111 read the fixes against the same frozen code. It confirmed most of them and reported three risks and five smaller points. Each was checked against the code before any change; all held.
- **Risks closed.**
  1. A10.1 compared a rerun summary with the locked one, but nothing tied that rerun to the Molmo2 cells it had checked: a rerun made from part of the cells could have passed once the rest arrived. `a10_analyse molmo2` now runs the frozen analysis itself, with the locked run's command, on the cells it has just checked. It reads only the locked run's shards and those Molmo2 shards, none may change while it runs, and A9's other recorded inputs must equal the locked run's. Any earlier rerun summary is deleted first. A Molmo2 cell whose log probability is not finite stops A10.1, since A4's ruling 2 cleans only the Holm family.
  2. The prototype renders could go into place before the twin check, and a rerun passed an existing tar unchecked. The tar is now built aside and moved into place only when A4's six twins are equal; a rerun checks them again; every step that reads the renders requires the passing record.
  3. The runbook said that skipping a model at Stage B changes no other model's result. It can: a model without complete cells enters Holm at p = 1, which can raise the others' adjusted p values. The runbook now asks for all five panel models at Stage B when the queue allows.
- **Deadline rule made explicit.** A set of cells is analysed once, when complete. At the deadline a set that is not complete is named (`--not_complete`), enters Holm at p = 1, and is recorded in the summary. A complete set cannot be named, so no finished result can be dropped.
- **Smaller points.** An equivalence record must also match the run's dtype and the block's tolerance and number of items, and it is tied to the cluster pins too. The lists outside the block take either order and notes starting with #. Every analysis checks A10's own code pins. The equivalence and pixel steps stop on two BOS tokens. Summaries name their inputs by repository path.
- **Design changes, all before any A10 output.** The design block gains a `not_complete` rule and a `molmo2.rerun` rule, the device rule's wider tie, and three analysis pins: A4's pre-run check and the A4 and A9 pre-run records. Its hash changed accordingly. Details are in `research/PREREG_A10_DRAFT.md`, section "Settled after the second audit".
- **Unchanged.** A1 to A9, their frozen code, every locked result, and every A10 estimand, threshold and decision rule.
- **Disclosure.** Decisions table row 112; `research/PREREG_A10_DRAFT.md`.

## 2026-12-22: Four further exploratory analyses for the ICML version, E12 to E15, defined before any is run (post hoc; after every confirmatory result was read; labelled exploratory wherever they appear)

- **Why.** A second independent ICML-style review of the revised draft, commissioned by the implementer on 2026-12-22 (weak reject, 3 of 6, near the boundary), asked four questions that locked outputs can answer without new model runs: (Q7) is Gemma 4's matrix closer to the textbook prototype matrix than to people's, and what alignment remains once the prototype pattern is removed; (Q8) is the split between observer groups on conversational signals driven by the avatar set the model saw or by the human target; (Q6) how wide the Stage 3 intervals are when the human observers are resampled as well as the stimuli, since the locked intervals are conditional on the human matrix; (Q5) whether any locked Not aligned decision survives a correction that also uses the human matrix's reliability, since the frozen rule uses the model's reliability only. Each analysis reads only locked outputs, locked cells and public human data. None enters a Holm family, changes a class or replaces a locked number. Script: `research/scripts/icml_exploratory_e12_e15.py`, with tests; one output file per analysis, `research/reproduction/icml_e12_prototype.json`, `icml_e13_cross_group.json`, `icml_e14_observer_intervals.json` and `icml_e15_full_correction.json`. Seed 42 throughout.
- **What was known when this entry was written.** Everything listed in the E8 to E11 entry, and E8 to E11's outputs: the decisions at bounds .20 to .40, the Stage 2 design spectrum, the residualised Stage 2 scores, the individual-observer distributions (medians about .65 to .71) and the prototype matrix's residual CEA with the human matrices (.500 basic WC, .438 basic EA). The human residual split-half reliabilities of `research/reproduction/a4_human_ceiling.json`. Not computed for anything: any model matrix's CEA with the prototype matrix, any CEA after removing the prototype pattern, any CEA between a model's matrix and the other group's human matrix, any interval that resamples observers, any Not aligned bound that uses human reliability.
- **Model matrices.** Each model's effect matrix is rebuilt from its locked cells by the frozen path (`scripts/a4_analyse.py`: `stimulus_responses`, `design`, `fit_tau` at the human ridge strength; for the second sample the same functions as `scripts/a9_analyse.py` calls them). The script stops unless each rebuilt matrix gives the locked residual CEA to within 1e-9.
- **E12, Gemma 4 and the prototype matrix** (A4 basic WC, basic EA; A9 second sample; both models). The prototype matrix P is E11's (`human_au_effects.CLASSIC`, families in a label's prototype 1, others 0, "other" 0, columns centred over labels), built for each dataset's labels and families.
  - (a) Residual CEA between each model's matrix and P.
  - (b) Prototype-removed alignment. Let p = R(P)/||R(P)||_F. For any matrix A, A' = R(A) - <R(A), p>_F p. Report cos(M', H') for each model matrix M and the dataset's human matrix H, and, for scale, the same quantity between the two human groups (basic WC against basic EA) and between the second sample and basic WC.
  - Reading, fixed now: descriptive. If a model's prototype-removed value is at or below .10 while its residual CEA is Aligned, the paper says its alignment is "largely the prototype pattern"; otherwise it reports the value without a label.
- **E13, cross-group CEA** (A4's four datasets, both models). For each task (basic, conversational): residual CEA between the model's matrix from the WC renders and the EA human matrix, between the model's matrix from the EA renders and the WC human matrix, and between the model's two matrices (WC renders against EA renders). Reading: descriptive. The paper may say the conversational split "follows the human target" only if, for Gemma 4, both cross values involving the WC human matrix are below .10 and both involving the EA human matrix are at least .30; "follows the avatar set" only if the values with the WC renders are below .10 and those with the EA renders at least .30 whichever human matrix is used; otherwise "not resolved".
- **E14, intervals that resample observers** (A4's four datasets, both models; the second sample is excluded, as in E11, because its subject-level fits are not part of the locked pipeline used here). Per-subject matrices are E11's (the script stops unless their mean reproduces the locked human matrix to within 1e-4). For each of 2,000 draws: resample stimuli with replacement, as the frozen `bootstrap_ci` does, and refit the model matrix; resample subjects with replacement and average their matrices; record residual CEA. Reported: the percentile 95% interval with both resampled, the interval with subjects only (model matrix fixed at its locked value), and, as a check, the interval with stimuli only, which should lie close to the locked interval (it uses its own random stream, so it is not expected to match to the digit). Reading: descriptive. The paper reports whether each Aligned outcome's lower end stays above 0 and above .30 under the joint interval; no decision is recomputed.
- **E15, the Not aligned bound with human reliability** (A4's four datasets and the second sample, both models). The frozen quantity is the interval's upper end over the square root of R_S. E15 reports it beside the upper end over the square root of R_S times R_H, where R_H is the human residual matrix's split-half reliability with the Spearman-Brown step, as the frozen `split_half` treats R_S: for A4, the square of `ceiling_residual` in `a4_human_ceiling.json`; for the second sample, the value in A9's locked human-target record if one exists, else "not available". Reading: for each locked Not aligned decision, whether the fully corrected value is still below .30 ("holds with human reliability") or not ("depends on omitting human reliability"). Arithmetic on locked values; descriptive.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 113; the ICML appendix, "Exploratory analyses", which states that each was defined here before it ran, what prompted it and what was known when it was defined.

## 2026-12-22: E12 to E15 run; three points the definitions left open, and the ICML draft revised after the second internal review (written after E12 to E15 ran)

- **What ran.** `research/scripts/icml_exploratory_e12_e15.py`, seed 42, single-threaded, wrote the four files named in row 113. Every stop check passed: each rebuilt model matrix reproduces its locked residual CEA to within 1e-9 (largest gap 2.6e-15), and each E14 subjects' mean reproduces its locked human matrix to within 5.0e-05. E14 took 1,085 s; a second full run was byte-identical.
- **Three points the definitions left open, settled by the implementer as follows, and disclosed in the appendix.**
  1. E15, second sample. A9's human-target record (`a9_human_target.json`) holds no residual split-half reliability. R_H is taken from A9's ceiling record (`a9_human_ceiling.json`, `datasets.liu_WC.ceiling_residual`, squared), which A9's human-target script writes the same way A4's ceiling is written and which A9's design pins. Read strictly, row 113 would make Qwen3-VL's second-sample reading "not available"; under the reading taken it is "holds with human reliability" (.283). Gemma 4's conversational WC reading (.054) does not depend on this point.
  2. E14. Subjects are resampled within their stimulus set, as the frozen `stratified_bootstrap_ci` does; this matters only for basic WC (15 and 45 subjects). Stimuli and subjects have separate random streams from seed 42, restarted for each dataset and model, so the joint interval shares its draws with the two single-source intervals.
  3. E13. "Both cross values involving the WC human matrix" was read as both cells of the two-by-two grid of render set and human matrix that involve that matrix, the locked same-group value included; the reading is computed for Gemma 4's conversational split only, as row 113 scopes it.
- **Results that changed the text.** E12: no Aligned outcome is "largely the prototype pattern" (prototype-removed values .358 to .505). E13: Gemma 4's conversational split is "not resolved" (.119 against the .10 cut). E14: every Aligned joint interval stays above 0; conversational EA's lower end (.269) falls below .30. E15: both Not aligned decisions hold with human reliability.
- **The draft, revised after a second internal reviewer-style read (score 3, weak reject).** Each change is in the text, none in a frozen file or a locked number: the preregistration paragraph and Appendix F now agree with Appendix K (the amendments are withheld for review); deviation 7 is named in the abstract, Section 4 and the limitations; "aligned" is kept for Stage 3; Figure 1's boxes say what each stage cannot rule out; Theorem 1 is a proposition with its positivity reading, its residual condition is stated as (K-2)(p-1) >= 2, Proposition 2 is stated for standardised cues with a CEA corollary (proof in Appendix A); Algorithm 1 states the tie rule; the intervals are called conditional; the input and readout confound is named; Section 5.4 and Figure 2(b) move to the appendix; the release is described; seven citations were corrected or added from primary sources (research/paper/icml2027/CITATIONS.md).
- **Unchanged.** A1 to A10, their frozen code, every locked result and every preregistered reading.
- **Disclosure.** Decisions table row 114; the ICML appendix, "Exploratory analyses" (E14 and E15 paragraphs).

## 2026-12-22: A10's GPU jobs go first between 10 and 19 January, and may use the `intr` queue (the author's instruction; NEEDS_INPUT item 25; before any A10 output)

- **The instruction.** Shown the open questions of item 25 (GPU order, and `intr` for this project), the author replied: "This is the priority therefore you can ignore other plans and proceed with this work". Read as options 1(a) and 2(a): this project's A10 GPU jobs first, and `intr` back to back for them.
- **Checked first.** The social world model's documents plan no cluster GPU jobs for 10 to 19 January; its roadmap says that work should not depend on the cluster.
- **What follows.** Phase 1 of `research/A10_RUNBOOK.md` as soon as the author's login connection is open (the login service answered on 22 December, before the announced return at 00:00 UTC on 23 December). In Phase 3, `intr` jobs are each at most one hour, so a long job runs on the ordinary queue unless it is split into resumable one-hour pieces, as the frozen runners' sharding allows. No frozen file, threshold or rule changes.
- **Unchanged.** A1 to A10's design, every locked result; the deadline rule of 19 January.
- **Disclosure.** Decisions table row 115; NEEDS_INPUT item 25, resolved.

## 2026-12-22: The GPU reservation had ended, so A10's GPU parts start once A10 is frozen, and the two GPU equivalence checks run before the freeze (before any A10 output)

- **Facts from the cluster, 2026-12-22, about 17:20 GMT, the cluster's clock (scheduler state only).**
  - `scontrol show res Dec2026-shutdown` finds no such reservation. None of the reservations listed covers the `ampere` partition.
  - `sbatch --test-only` on `ampere` with one A100 for one hour gives an immediate start under `intr`, and an estimated start of 2026-12-25 09:20 (cluster time) under the ordinary QoS.
  - The group's GPU account has about 2,194 hours available (`mybalance`).
  - The date of 10 January in rows 110 and 115, in NEEDS_INPUT items 21 and 25, in the A10 draft and in its runbook came from that reservation (row 103's facts), not from a choice by the author.
- **Phase 1 so far.** The 59 files were synced and checked (`logs/a10_sync_2026-12-22.sha256` on the cluster; the one file that differed was archived first in `logs/a10_pre_sync_2026-12-22.tar`). The six download jobs completed (five panel models at their pinned revisions, weights and configuration files only, no Python file; and LibreFace's expression checkpoint). Their records are committed in `research/reproduction/a10_downloads/`, each with design hash f7bd7bca. Weights are in the group's RDS project folder `a10_models`, because hpc-work had about 30 GB free.
- **What changes.**
  - A10's GPU parts start once A10 is frozen, in the order of option (a) and on `intr` as row 115 allows, rather than on 10 January.
  - The equivalence check runs on GPU for both locked models before the freeze. `slurm_jobs/a10_gpu.sh` already allowed this. The freeze waits for these two records rather than for the CPU ones. A failure found before the freeze can still be traced to the runner's code and fixed; one found after it could not be fixed without a new amendment. The CPU records still run. One that finishes after the freeze is listed after a dated note before the first CPU-scored panel cell, as the draft already provided for GPU records.
  - The draft's prose outside the design block, and the runbook's phase headings and step 6, say so. The block's hash is unchanged (f7bd7bca).
- **Unchanged.** A1 to A9, every locked result, A10's design block, every A10 estimand, threshold, family and decision rule, the order of option (a), and the deadline rule of 19 January.
- **Disclosure.** Decisions table row 116; `research/PREREG_A10_DRAFT.md` (status line, equivalence section, routes, freeze checklist item 4, "Equivalence records"); `research/A10_RUNBOOK.md`.

## 2026-12-22: The author's instruction on NEEDS_INPUT items 20, 22, 23 and 24: ICML preparation goes ahead, submission is the author's, and the open draft items follow the recommendations (before any A10 output)

- **The instruction.** "Proceed with all jobs, ignore ICML fee and submission for now. I will do that manually, just sort the preparation, but also, we haven't finished the study yet, so is this not a bit early? Regarding other inputs. Please proceed with your recommendations."
- **Read as follows.**
  - Item 20: option (a). The implementer prepares the ICML 2027 submission. The author handles the fee, the OpenReview profiles, the reciprocal reviewer and the submission itself. The implementer's answer to the timing question: the preregistered study (A1 to A9) is complete and locked, and A10 is an extension the draft stands without. The go or no-go is best taken at abstract registration on 14 January, with NeurIPS 2027 as the fallback.
  - Item 22: option (a). Three renders appear in one figure of the paper's PDF and nowhere in the repository. They are fetched from the cluster's render tars into a git-ignored folder, and the build draws an empty frame where they are absent. The renders were chosen by a rule fixed here, before any was viewed: the neutral render of A4's first identity in manifest order (`set` neutral, female_a); the first `set` main row of `basic_WC` in manifest order; and the first `set` main row of `basic_EA` in manifest order.
  - Item 23: option (a), no closed model.
  - Item 24: the working title is kept. The AI Disclosure Statement is kept as drafted, for the author's sign-off at submission. The citations stay as rechecked on 2026-12-22. The pdflatex check is the author's, at submission. For item 5 no option had been marked as recommended. The implementer recommends and takes option (a): redacted copies of PREREGISTRATION.md, the amendments and this log go into the anonymous supplement, after a full read for anything identifying. The paper's three places that say the amendments are withheld change to match. A zip cannot prove the freeze dates; the public repository's history does, at camera-ready.
- **Unchanged.** A1 to A10's design, every locked result and every preregistered reading.
- **Disclosure.** Decisions table row 117; NEEDS_INPUT items 20, 22, 23 and 24, resolved.

## 2026-12-22: Pixtral-12B's tokenizer warning checked before the freeze: it changes no token A10 encodes, so the runner is not changed (before any A10 output)

- **What was seen.** The CPU pixel check for Pixtral-12B (job 42719573) logged a transformers warning: the pinned tokenizer carries an incorrect pre-tokenizer pattern, which "will lead to incorrect tokenization", and the fix is to load it with `fix_mistral_regex=True`. The generic runner (`cuealign/hf_runner.py`, pinned in the design block) loads the processor without that flag.
- **The check, made before any A10 output.** `research/scripts/a10_tokenizer_check.py` ran on the cluster under design f7bd7bca and wrote `research/reproduction/a10_equivalence/tokenizer_pixtral_12b.json`. It loads the tokenizer with and without the flag and compares the token ids of every string the runner tokenizes in A10. That is 356 strings: the chat-template text of 325 prompts (every A3 option set under the frozen instruction and both A10.5 wordings, and every rotation of A4's and A9's option sets), the answer prefill, and 30 option labels as " <label>". The flag does change the pre-tokenizer pattern. No string's ids differ, and the processor's tokenizer gives the same ids as the tokenizer loaded alone.
- **Decision.** The runner is not changed. A change would have moved the block's pin and voided the GPU equivalence records, for no difference in any input. The record is committed with the freeze records and listed in the freeze entry.
- **Unchanged.** A10's design block, every estimand, threshold and rule.
- **Disclosure.** Decisions table row 118; the record named above.

## 2026-12-22: A10 frozen (tag `a10-freeze`, design hash 2e0f2c7c), before any A10 output

- **The block, filled from the cluster records** by `research/scripts/a10_fill_block.py`, which checks each record against the block and against the others before writing. The checks: revisions, design hash, no Python files, pixel records describing the downloaded weights, one environment, the renders' A4 twins equal on one thread.
  - Panel weights: Qwen3-VL-2B 9ab1478b, Qwen3-VL-4B 6efa4249, Gemma 4 E2B 966ac4ec, Pixtral-12B 34b9aa4a, InternVL3.5-8B f42d2f7f (first eight hex digits; full values in the block).
  - Environment: transformers 5.10.1, torch 2.10.0+cu128, python 3.10.4, the study's conda environment, for the CPU and GPU jobs alike.
  - V2's image-free input: `strip_pixels` for all five. It runs on every architecture and moves the option scores by 4.5 to 18.6 nats (grey: 1.6 to 7.1).
  - Classifier weights: bcf48160. Prototype renders: 92bbbfde, 56 faces; the six shared with A4 are pixel-identical to A4's.
  - Pixtral-12B's pixel record was made on one A100 (job 42722091). Its CPU job ran past 54 minutes on the 2-hour limit set for it, and was cancelled, so that no second Pixtral pixel record exists. The check, whether an image-free input runs and moves the scores, does not depend on the device. The fill script uses the CPU record where one exists and the GPU record otherwise.
  - The design hash moved from f7bd7bca to 2e0f2c7c by these fields only; the fill script refuses to change a field already set.
- **Code pinned** under "Code hashes": the seven files of `a10_design.A10_FILES`. `scripts/a10_run.py` is 4bb915d7, the file both GPU equivalence records were made with.
- **Equivalence.** Both GPU records pass exactly: 120 of 120 cells, largest gap 0.0 nats (row 116). They are listed before the freeze, and with the filled block `check_scoring` admits all five panel models on GPU. The two CPU equivalence jobs (42719567 and 42719568) are still running. Each record will be listed after a dated note if it passes; until then no panel model is scored on CPU.
- **Pixtral's tokenizer:** row 118. No token A10 encodes changes.
- **Checks at the freeze.**
  - `check_frozen` passes on the Mac and on the cluster with the cluster pins (2026-12-22, about 18:38 UTC).
  - No file `results/a4/cells_molmo2_*` or `results/a9/cells_molmo2_*` exists on the cluster, and no A10 cell exists. So A10.1 starts after the freeze.
  - The full test suite passed on the freeze commit. Two tests needed changes, and neither changed what they test. `tests/test_a10_tables.py` now sets the pre-freeze state explicitly where it relied on it. `scripts/reproduce.py` pins the 15 freeze records.
- **Audit at the freeze.** The code audit and the auditor's second read were done and answered on 2026-12-13 (rows 111 and 112). After those, the code is unchanged apart from `scripts/a10_design.py`'s restated hash. The filled block was checked against its records by the fill script's cross-checks (11 tests), and again by `check_frozen` and `check_scoring` on both machines.
- **What follows.** Phase 3 of `research/A10_RUNBOOK.md`, in the order of option (a), on `intr` and the ordinary GPU queue (rows 115 and 116): A10.1 (Molmo2 through A4 and A9), A10.6 scoring, A10.5, A10.2 Stage A, then Stage B. A10.7 (the classifier) runs on CPU.
- **Disclosure.** Decisions table row 119; `research/PREREG_A10_DRAFT.md` (status line, block, "Code hashes"); the tag.

## 2026-12-22 (about 19:30 UTC): A10's `intr` order, Stage A ahead of A10.5; Stage B released when Stage A is complete (row 120)

- **What changed.** Only the order of the queue. On `intr`, A10.2 Stage A (5 panel models, 4 shards each) now runs right after the A10.6 scoring, and A10.5 (wording, six jobs) after Stage A. Before, A10.5 came first. The Stage B arrays (42722822 to 42722832) were held until 2026-12-23 20:00 UTC so that they would follow Stage A. They will be released (`scontrol update ... StartTime=now`) as soon as every Stage A shard has completed, whether that is before or after 20:00.
- **Why.** Stage B, about 15 to 30 A100-hours for each of five models on the ordinary queue, is the longest part, and it waits for Stage A. Stage A's 20 one-hour jobs ahead of A10.5's 6 to 12 hours of jobs brings Stage B's start forward by about half a day. That matters while the ordinary queue is short (A10.1's first array was due to start about 20:24 UTC). Nothing else depends on A10.5 starting first. Every part still runs, and nothing in any part's design, code or analysis changes.
- **The draft's order still holds.** Its checklist item 7 says: A10.1, then Stage A for every panel model, then Stage B in the GPU order. A10.1 was submitted first (42722820 and 42722821). Stage A runs next. Stage B starts only after Stage A, and its arrays were submitted in the GPU order (Pixtral-12B, InternVL3.5-8B, Gemma 4 E2B, Qwen3-VL-4B, Qwen3-VL-2B). The runbook listed A10.5 before Stage A as an order of priority for a short January window (NEEDS_INPUT 25), and that window no longer applies (row 116).
- **What had been seen.**
  - The A10.7 summary (analysed 2026-12-22, `results/a10/summary/classifier.json`).
  - The completion states of the A10.6 jobs, but not their cells.
  - No Stage A, Stage B or A10.5 output.
  The order does not depend on any result.
- **Disclosure.** Decisions table row 120.

## 2026-12-22 (about 20:30 UTC): Gemma 4's CPU equivalence record did not pass; no Gemma-family panel model is scored on CPU (row 121)

- **The record.** `research/reproduction/a10_equivalence/equivalence_gemma4_cpu.json`, from job 42719568 (COMPLETED in 2 h 04 min, 32 CPUs). It checked 120 cells, and 119 had the same `correct` value as the locked A3 cells. The median gap was 0.270 nats and the largest 0.747 (item `Worried/HF22`, mismatch cell 3), against the tolerance of 0.25. So it does not pass.
- **Why.** Every field of the record except the device and the outcome equals the GPU record's: weights, runner, A10's code, pinned files, environment, dtype, the 12 items and the input head (a single BOS). The GPU record, made with the same runner on one A100, reproduced all 120 locked cells exactly (row 116). The difference is therefore the device's arithmetic, not the runner's logic. Ice Lake has no native bfloat16, so its kernels round and accumulate differently from the A100's, and the locked cells were made on A100s.
- **What follows, by the rule fixed in advance** (draft, "Equivalence"; runbook step 6: "Fail: no panel model of that family is scored on CPU with the runner. The record says why"):
  - Gemma 4 E2B, the panel's Gemma-family model, is not scored on CPU.
  - The record is listed under "Equivalence records" after a dated note. `check_scoring` now refuses Gemma 4 E2B on CPU ("it did not pass") and still admits all five panel models on GPU (checked on the Mac).
  - In practice nothing changes. All of A10's panel scoring (Stage A and Stage B) is on GPU, and the CPU route was a fallback that was never used. Qwen3-VL's CPU record (job 42719567) is still running. It would matter only for scoring Qwen3-VL-2B or -4B on CPU, which is not planned.
- **What had been seen:** the A10.6 and A10.7 summaries; no Stage A, Stage B or A10.5 output.
- **Disclosure.** Decisions table row 121; the draft's "Equivalence records".

## 2026-12-22 (about 23:35 UTC): Qwen3-VL's CPU equivalence record did not pass either; A10 has no CPU route (row 122)

- **The record.** `research/reproduction/a10_equivalence/equivalence_qwen3vl_cpu.json`, from job 42719567 (COMPLETED in 5 h 07 min, 32 CPUs). All 120 cells had the same `correct` value as the locked A3 cells. But the median gap was 0.750 nats and the largest 1.875 (item `Worried/PF22`, real cell 3), against the tolerance of 0.25. So it does not pass.
- **Why.** As for Gemma 4 (row 121), every field except the device and the outcome equals the GPU record's, and the GPU record is exact. The gap is the CPU's bfloat16 arithmetic.
- **What follows, by the rule fixed in advance.** Qwen3-VL-2B and Qwen3-VL-4B, the panel's Qwen-family models, are not scored on CPU. With row 121, no panel model has a CPU route. The record is listed after a dated note. `check_scoring` refuses every panel model on CPU and admits all five on GPU. Nothing changes in practice: every panel cell is scored on GPU, as planned since the freeze.
- **What had been seen:** the A10.6 and A10.7 summaries, and the completion states of Stage A jobs (not their cells). No Stage A cell had been read, and no Stage B or A10.5 output existed.
- **Disclosure.** Decisions table row 122; the draft's "Equivalence records".

## 2026-12-23 (about 01:40 UTC): A10.1's A4 check run again with the locked run's interpreter, after a first attempt under another numpy (row 123)

- **What happened.** The first A10.1 A4 run (01:30 to 01:39 UTC) used the interpreter the agent started it with: the study environment's Python 3.10.20, numpy 1.26.4, scipy 1.15.2, OpenBLAS 0.3.23.dev. `scripts/a10_analyse.py` reran the frozen `scripts.a4_analyse` with `sys.executable`, so the rerun used that interpreter too. The locked A4 run used `/opt/anaconda3/bin/python3` (`research/reproduction/a4_run_note.json`, and the same for A9): Python 3.13.5, numpy 2.1.3, scipy 1.15.3, OpenBLAS 0.3.21. That installation is unchanged since June 2025.
- **The result of the first attempt.** The consistency check found 180 differences between the rerun's locked entries and the locked summary, and stopped as designed ("Nothing else is read").
  - Every difference is a floating-point value. The largest absolute gap is 8.6e-13, and most are 1e-16 to 1e-15. The first is the human reference, 0.8768709011510011 against 0.8768709011510012.
  - The human reference uses no model cells, so the differences do not come from Molmo2's cells.
  - No p value, gate, decision or outcome differs, and no difference involves Molmo2.
  - The agent read only the differences and their sizes, on the locked entries. Molmo2's entries in the rerun were not read.
  - The record of the attempt is kept as `research/reproduction/a10_molmo2_a4_first_attempt.json`. It holds inputs, hashes and the consistency outcome, with no Molmo2 result.
- **Why this is not a failure of A10.1's question.** The check asks whether adding Molmo2 beside the locked models leaves the locked entries unchanged. Exact equality, as the draft requires, assumes the locked run's floating-point environment. Under another numpy and BLAS the same frozen code rounds differently in the last bits. The runbook's "the locked run's command" includes its interpreter, which the first attempt did not use.
- **What is done.** `scripts/a10_analyse.py molmo2 --amendment a4` runs once more, unchanged and with the same cells, under `/opt/anaconda3/bin/python3`, the locked run's interpreter. The draft's rule (exact equality) is kept.
  - If the locked entries then match exactly, the check passes and Molmo2's rule reading is read as the draft says.
  - If they do not, A10.1 for A4 stops, as the draft says, and is reported as not reproduced.
  - A9's run uses the same interpreter. The runbook's Phase 4 now names the interpreter.
- **A10.6 and A10.7.** Both ran under the study environment's interpreter. Neither is compared with a locked summary, and both are A10's own analyses, so neither is rerun. Their registry entries now name the interpreter.
- **Disclosure.** Decisions table row 123.

## 2026-12-23 (about 14:30 UTC): Stage B tasks from the end of the GPU order also run on `intr`, in one-hour pieces (row 124; withdrawn the same minute, see the last bullet)

- **What changed.** Only where some Stage B tasks run. A feeder submits Stage B tasks to `intr` one at a time, starting from the end of the GPU order (Qwen3-VL-2B, A9, indices 11 down to 0). Just before a task's first piece, its index is cancelled from its pending ordinary-queue array (`scancel <array>_<index>`), and only if it is still pending. So no shard ever has two writers. A task the ordinary queue has already started is left there.
- **Why.** After a day of heavy use the account's fair-share priority is 0. Since 14:03 UTC no Stage B task has been running on the ordinary queue, and the scheduler's estimates put the next starts at 18:25 today and the later arrays from tomorrow morning. `intr` (one job, one hour) is idle and starts jobs within minutes. Taking tasks from the far end avoids any race with the tasks the ordinary queue will start next.
- **What stays the same.** The script, step, device class (one A100, bfloat16), cells, shards and analysis. `intr` gives each piece one hour (`--time=01:00:00`) in place of six. A piece that times out is resubmitted, and the runner resumes from its cells file, skipping scored cells, as for Stage A and A10.5 on `intr`. The analysis checks every shard's cells against the planner, whatever queue scored them.
- **The draft's order.** Its checklist item 7 orders Stage B by GPU order, which decides what is done first if the deadline cuts the work. The ordinary queue keeps that order. `intr` only adds capacity from the other end. With the deadline on 19 January, nearly four weeks away, the risk that this leaves a middle model incomplete instead of the last one is small, and it is disclosed here.
- **What had been seen.**
  - The summaries of A10.1, A10.2 Stage A, A10.5, A10.6 and A10.7.
  - Stage B completion states, and the line counts and hashes of Pixtral-12B's A4 shards and of two InternVL3.5-8B A4 shards (complete, no errored cell). No Stage B result was computed or read.
  The change does not depend on any result.
- **Disclosure.** Decisions table row 124.
- **Withdrawn, 2026-12-23 about 14:35 UTC, before any piece ran.** The feeder took one index out of its array (42722832_11, Qwen3-VL-2B, A9) and then could not submit: `intr` takes one job per user, and the author's own job from another project held it (started about 14:00). Using `intr` would compete with the author's own work, which the runbook rules out. So the feeder was stopped with no `intr` job submitted. 42722832_11 was resubmitted alone on the ordinary queue with its array's settings (job 42740387; same script, step, shard and six-hour limit). Stage B runs on the ordinary queue only, in the GPU order, as before. Nothing else changed.

## 2026-12-25: Exploratory E19, whether the rendered prototypes are readable to larger models and under other wordings, defined before it runs (post hoc; after every confirmatory result and every A10 summary was read; labelled exploratory wherever it appears)

- **Why.** A third round of independent ICML-style reviews of the draft (three reviewers, 2026-12-25, each 3 of 6, weak reject; `research/paper/icml2027/IMPROVEMENT_PROMPT.md` Part 1) put Stage 3's stimuli first among their concerns. A10.6's positive control failed for every vision-language model, and the frozen prompt says "Analyze video frames only" for still renders. Two questions need GPU time, but only minutes per model:
  - (a) Do the two larger models in the families already tested read the rendered prototypes?
  - (b) Does the frozen instruction suppress reading?
- **What was known when this entry was written.**
  - Every A1 to A9 result, E1 to E15, and every A10 summary (A10.1, A10.2 Stage A and Stage B, A10.3, A10.5, A10.6, A10.7).
  - In particular, A10.6's readings under the frozen wording:
    - accuracy .000 to .542;
    - emotions read: Gemma 4 E4B 3; Qwen3-VL-8B, Qwen3-VL-2B, Qwen3-VL-4B, Gemma 4 E2B and Pixtral-12B 2; InternVL3.5-8B 1; Molmo2 0;
    - no model reads anger or fear;
    - the neutral abstain share .875 to 1.0;
    - the classifier reads 4.
  - A10.5's result on the face crop: all six model-wording pairs face dependent.
  - A8's crop result for the two larger models (delta .329 and .316).
  - Not known: any response of Gemma 4 31B or Qwen3-VL-32B to any render, and any model's response to any render under W1 or W2.
- **Models and wordings.**
  - (a) Gemma 4 31B (instruction-tuned) and Qwen3-VL-32B (Instruct), the weights A8 used, under the frozen wording, W1 and W2. They run through the generic runner (`cuealign/hf_runner.py`), as A10's panel models do. The runner passed A10's GPU equivalence check exactly on the locked model of each family. Each run records the weights' folder hashes and library versions, and refuses an input that starts with two BOS tokens.
  - (b) The eight vision-language models of A10.6, under W1 and W2, each scored as A10.6 scored it:
    - the three locked models through the study's adapter and A4's scoring (Molmo2 in its own environment);
    - the five panel models through the generic runner with A10's scoring check.
  - The frozen wording for the eight is A10.6 itself and is not rerun.
  - W1 and W2 are A10.5's two instructions (`scripts/a10_design.py`, `WORDINGS`), applied by `scripts/a10_run.py`'s `wording_prompt`: only the two instruction lines change; the option block, prefill and scoring stay as frozen.
- **Stimuli and cells.**
  - A10.6's 56 pinned renders (48 prototypes, six emotions on eight identities, and eight neutral faces), refused unless the tar is the pinned one (`a10_run.pinned_renders`).
  - Every rotation of the basic task, readout mcq: 336 cells per model and wording, from `a10_run.prototype_cells`.
  - On GPU, bfloat16, on the ordinary queue (never `intr` while the author's job holds it).
  - Cells go to `results/icml_e19/cells_<model>_<wording>.jsonl`, which is git-ignored. A pull manifest records their sha256.
- **Analysis.**
  - For each model and wording with all 336 cells, the frozen `scripts/a10_analyse.py` function `prototype_reading` gives:
    - accuracy over the 48 prototypes, with ties counted as wrong;
    - the one-sided binomial P against 1/6;
    - the identities correct for each emotion;
    - emotions read (at least five of eight identities);
    - the neutral abstain share.
  - Also reported: the mean probability on the abstain option over the 48 prototypes.
  - Holm runs across the models scored within each wording: ten for W1 and for W2, two for the frozen wording.
  - "Meets A10.6's rule" means Holm P < .05 and at least four emotions read.
  - Nothing enters A10.6's family or changes its summary.
- **Readings, fixed now (descriptive).**
  1. **Larger models.** For each larger model, the paper reports, under the frozen wording:
     - whether it meets A10.6's rule;
     - its emotions read beside its smaller sibling's (Gemma 4 E4B 3, Qwen3-VL-8B 2).
  2. **Wording.**
     - For each of W1 and W2, compute over the eight models of (b) the median change in accuracy from A10.6 and the number of models whose emotions read rose and fell.
     - "The frozen wording suppressed reading" is said only if both medians are at least +.10.
     - "Wording made little difference" is said only if both lie within plus or minus .05.
     - Otherwise the result is "mixed".
  3. **Anger and fear.** Whether any model, under any wording, reads anger or fear on at least five of eight identities.
  4. **Stretch work.** If Gemma 4 31B reads at least three emotions under the frozen wording, running it through Stage 3's basic-emotion datasets is proposed to the author (`IMPROVEMENT_PROMPT.md`, 2.9). It is not run without the author's agreement.
- **Code and outputs.**
  - `research/scripts/icml_exploratory_e19_probe.py`:
    - `score`, on the cluster, imports A10's runner, never editing it;
    - `analyse`, on the Mac, imports the frozen reading function.
  - Its tests, and the job script `slurm_jobs/icml_e19_probe.sh`, in which no account appears.
  - Summary `research/reproduction/icml_e19_prototype_probe.json`, with the sha256 of the script and of every input, pinned in `scripts/reproduce.py`.
- **Cost.** About 336 cells per model and wording: minutes for the small models, under an hour for each larger one. Three to six A100-hours in all.
- **Class.** Exploratory, added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 125; the ICML appendix, "Exploratory analyses".

## 2026-12-25: Exploratory E16 (what each alignment rests on) and E17 (how firm each Stage 3 decision is), defined before either runs (post hoc; after every confirmatory result and every A10 summary was read; labelled exploratory wherever they appear)

- **Why.** The third round of independent reviews (2026-12-25, `research/paper/icml2027/IMPROVEMENT_PROMPT.md` Part 1) asked:
  - which emotions and which facial actions carry each Aligned outcome, and whether "aligned for basic emotions" is broader than the evidence;
  - why the classifier, which reads more prototypes than any model, has lower residual CEA;
  - whether some printed residual CEAs come from effect matrices with no response variation;
  - how many Aligned outcomes survive a symmetric reading of the rule, intervals that resample observers, and leaving out one synthetic identity;
  - why two panel models (Qwen3-VL-2B, Pixtral-12B) are Not aligned on basic WC but Aligned on the second sample.

  Each question can be answered from locked outputs, locked or A10 cells and the public human data. None enters a Holm family, changes a class or replaces a locked number.
- **What was known when this entry was written.**
  - Every A1 to A9 result, E1 to E15 and every A10 summary, including every Stage 3 residual CEA, interval, split-half reliability, outcome and effect matrix stored in them.
  - The effect matrices' Frobenius norms. The implementer read them for the locked models (Qwen3-VL-8B's conversational matrices 0.0002 and 0.0015, Gemma 4 E4B's 1.50 to 2.21) and for the panel (Qwen3-VL-4B's conversational matrices 0.0000, the others 0.195 to 2.12).
  - The mean option probabilities stored for the locked models (Gemma 4 E4B: fear 0.001, disgust 0.002 on basic WC).
  - **Disclosure.** One of the three reviewers computed, before this entry, Gemma 4 E4B's emotion-row contributions to residual CEA on basic WC, basic EA and the second sample, and named the AU families that contribute most (AU27, AU43, AU12, AU26). By that calculation, happiness, sadness and surprise supply all of basic WC's 0.386, and anger, disgust and fear net about -0.01. Those values were reported to the implementer. E16 extends the calculation to every system and dataset, and its reading rule below was written knowing them.
  - Not computed for anything: any other system's row or column contributions; any face-region split; residual CEA on read against unread emotions; the classifier's effect matrices; any joint interval for Molmo2 or a panel model; any leave-one-identity-out value; any human target's residual CEA with the prototype matrix on the second sample.
- **Systems and matrices.**
  - Gemma 4 E4B and Qwen3-VL-8B on A4's four datasets and the second sample.
  - Molmo2 on A4's four datasets and the second sample (A10.1).
  - The five panel models on the same five (A10.2).
  - The classifier, LibreFace's expression model with its soft readout (A10.7), on basic WC, basic EA and the second sample.
  - The prototype matrix of E11, on the basic datasets and the second sample.

  For models, the matrices are the effect matrices stored in the locked and A10 summaries. The script stops unless each gives its stored residual CEA with the dataset's human matrix to within 1e-9.

  The classifier's matrices are rebuilt from its pulled scores by the path `scripts/a10_analyse.py` uses for A10.7: `a10.classifier_options` onto the task's options, then A4's or A9's frozen design and `fit_tau` at the human ridge strength. The script stops unless each gives A10.7's locked residual CEA to within 1e-9.

  The human matrices are `a4_analyse.human_matrix` on `human_au_effects.json` and on `a9_human_target.json`.
- **E16, what each alignment rests on.**
  - **The decomposition.** Residual CEA is the cosine of R(M) and R(H). With n = ||R(M)||_F ||R(H)||_F it splits exactly:
    - over option rows k: the sum over k of <R(M)_k, R(H)_k>/n;
    - over AU families j: the sum over j of <R(M)_.j, R(H)_.j>/n.
  - **Outputs:**
    - **(a)** For every system and dataset: each option row's contribution and its own cosine, and each family's contribution. The script stops unless each set of contributions sums to the residual CEA within 1e-12.
    - **(b)** The contribution of the upper face and of the lower face, fixed now in FACS's usual split:
      - upper face: AU01, AU02, AU04, AU05, AU06, AU07, AU43 (7 families);
      - lower face: AU09, AU10, AU11, AU12, AU13, AU14, AU15, AU16, AU17, AU20, AU22, AU23, AU24, AU25, AU26, AU27, AU38, AU39 (18 families).

      The same split is reported for the human reference on each task: WC against EA for A4's tasks, the second sample against basic WC for the second sample.
    - **(c)** Each model's mean probability per option over the main stimuli, from the stored values.
    - **(d)** For each system with an A10.6 reading, residual CEA restricted to the rows of the emotions it read (at least five of eight identities) against the rows of the emotions it did not. This is the cosine of R(M) and R(H) over those rows only, with R computed on the full matrix, as A4's preregistered subsets take the common profile from the full matrix. A set with no row is "none".
    - **(e)** The degenerate-matrix rule: a model matrix whose Frobenius norm is below 0.01 has an undefined residual CEA. The limit is one percentage point of total effect over all cells; the largest norm below it is 0.0015 and the smallest above it is 0.195. The paper marks such values as undefined. The locked outcome stands.
  - **Readings, fixed now (descriptive).**
    1. **Which rows carry an outcome.** For each Aligned outcome (locked or A10), order the emotion rows by contribution. The paper names the smallest leading set whose contributions reach at least 80% of the residual CEA.
    2. **Anger, disgust and fear.** If the anger, disgust and fear rows together contribute at most 0.05 in absolute value to an Aligned outcome, the paper says those emotions "add almost nothing" to it. Otherwise it gives their joint contribution.
    3. **Rarely chosen options.** An option with mean probability below 0.01 over the main stimuli is "rarely chosen" by that model.
    4. **The classifier.** The paper names the row where the classifier's contribution falls furthest below Gemma 4 E4B's on each basic dataset and the second sample.
    5. **Upper and lower face.** Descriptive: the paper reports the shares beside the human reference's, without a label.
- **E17, how firm each Stage 3 decision is.**
  - **(a) A strict reading.** For every model and dataset with an outcome: Aligned only if the stored stimulus-bootstrap interval's lower end is at least 0.30. This is arithmetic on locked and A10 intervals.
  - **(b) Joint intervals for Molmo2 and the five panel models on A4's four datasets,** by E14's method and seed. Draws resample stimuli and subjects (subjects within their stimulus set) for 2,000 draws, and the percentile interval is taken. The model matrices are rebuilt from the cells by the frozen path; the script stops unless each gives the stored residual CEA to within 1e-9. A matrix that is undefined under E16(e) is skipped. E14 already covers the two locked models. The second sample stays excluded, as in E14.
  - **(c) Leave one identity out,** on A4's four datasets, for every model and dataset with a defined matrix. Refit the model's matrix by the frozen path without the main stimuli of each of the dataset's synthetic identities in turn, and report the four residual CEAs. The human matrix is unchanged.
  - **(d) The two Western targets.** For each model: residual CEA on the second sample minus residual CEA on basic WC, from locked values. For each human target (basic WC, the second sample): its residual CEA with the prototype matrix. Basic WC's is E11's 0.500; the second sample's is computed with E11's construction, for the second sample's labels and families.
  - **Readings, fixed now (descriptive).**
    1. The paper reports how many Aligned outcomes have a lower end of at least 0.30 under (a), and under (b) together with E14.
    2. It reports whether any Aligned outcome falls below 0.30 when one identity is left out (c).
    3. **The second sample.** If the second-sample human target's prototype value exceeds basic WC's by at least 0.05, the paper says "the second-sample target is closer to the prototype pattern". It then reports the median shift across models beside it. Otherwise it reports the shift alone.
- **Code and outputs.**
  - `research/scripts/icml_exploratory_e16_e17.py` (seed 42, single-threaded), with tests.
  - Outputs `research/reproduction/icml_e16_decomposition.json` and `icml_e17_firmness.json`, each with the sha256 of the script and of every input, pinned in `scripts/reproduce.py`.
  - Frozen code is imported, never edited.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 126; the ICML appendix, "Exploratory analyses", which states that each was defined here, what prompted it, what was known, and the reviewer's prior calculation for Gemma 4 E4B.
- **Correction before E16 ran (2026-12-25, same day).**
  - The effect matrices stored in the summaries are rounded to four decimals: `scripts/a4_analyse.py` `analyse_dataset` stores `np.round(tau, 4)`. They cannot reproduce residual CEA to 1e-9, and they wipe out the near-zero matrices whose values E16(e) is about.
  - So every model matrix is rebuilt from its cells by the frozen path, as E12 to E15 and A10's analysis build them:
    - `stimulus_responses`, the main set, `design` and `fit_tau` at the human ridge strength;
    - on the second sample, `a9_analyse.configuration_responses` under the locked design.
  - The stop check compares each rebuilt matrix's residual CEA with the stored value.
  - The Frobenius norms quoted above were read from the rounded matrices. E16(e) uses the rebuilt matrices' norms. Rounding moves a norm by at most about 0.0007, so neither side of the 0.01 limit changes.
  - Molmo2's outcomes are A10.1's descriptive rule readings (Inconclusive on all five datasets). Nothing else in the entry changes.
- **Correction after E17 ran (2026-12-25, same day): E17(c) left out a gender, not an identity, on the EA datasets (decisions table row 127).**
  - **What happened.** E17(c) grouped renders by the manifest's `identity` column. For WC sets that column names four faces (`female_a`, `female_b`, `male_a`, `male_b`). For EA sets it names two labels, `ea_female` and `ea_male`, and the two faces under each label differ by the `seed` column (PREREG_A4, "Identity": four East Asian faces, each label at seeds 0 and 1). So on basic EA and conversational EA, E17(c) left out two faces of one gender at a time, and reported two values instead of four.
  - **Found** when the output was read, from the two keys under each EA model. The as-run values stay in `icml_e17_firmness.json` and are reported as what they are: leave one gender out, on EA.
  - **The correction, defined now, before it runs.** A new step, E17(c'), refits each model's matrix without the main stimuli of one face at a time, a face being the pair (`identity`, `seed`), on all four A4 datasets, by the same frozen path, and reports every value. On WC sets the faces are the same four as before, so those values must reproduce E17(c)'s to 1e-12; the script stops if they do not. Reading (c) is applied to E17(c') in place of E17(c): the paper reports whether any Aligned outcome falls below 0.30 when one face is left out, and gives the as-run leave-one-gender-out values for EA beside them, labelled.
  - **Code and output.** `research/scripts/icml_exploratory_e16_e17.py e17c` writes `research/reproduction/icml_e17c_leave_one_face_out.json`, with the sha256 of the script and of every input, pinned in `scripts/reproduce.py`. Nothing else in E17 is rerun.
- **Note after E16 ran (2026-12-25): the gap around the 0.01 limit is narrower than stated.** E16(e) said the largest norm below 0.01 is 0.0015 and the smallest above it 0.195. Those figures were read from the rounded matrices of the two locked models and the panel, without Molmo2. With every rebuilt matrix, Molmo2's included, the largest norm below the limit is 0.0054 (Molmo2, second sample) and the smallest above it 0.017 (Molmo2, basic EA); Molmo2's matrices are all small, because it puts most of its mass on "None of the above". The rule and the limit are unchanged, and the paper reports these figures.

## 2026-12-25: Exploratory E20, the cue analysis on the renders when cues co-occur and some go unmeasured, defined before it runs (post hoc; after every confirmatory result, every A10 summary, E16, E17 and E17(c') were read; labelled exploratory wherever it appears)

- **Why.** An independent re-review of the ICML draft (2026-12-25, after E16 and E17) noted that Section 5.2's comparison confounds the analysis with the stimuli: the natural-item cue analysis and residual CEA differ in stimuli, human targets and input as well as in whether cues are randomised. It suggested reproducing the natural-data analysis inside one stimulus set. E20 does this on the Stage 3 renders and the same human observers: it keeps the configurations whose AUs co-occur as in textbook expressions, measures only the AUs Stage 2 measured, and asks whether the analysis still ranks the eight models as residual CEA on the full randomised design does.
- **What was known when this entry was written.**
  - Every A1 to A9 result, E1 to E17 and E17(c'), and every A10 summary, including the locked and A10 residual CEAs of all eight models, the cross-model correlations (the crop's residual pattern score against basic WC residual CEA, Spearman -0.10) and E9's spectra (Stage 2's design 0.55 to 0.66; 15 single cues 0.054).
  - The implementer timed the frozen per-subject human fit on five subjects of the full basic WC data (0.1 s) and counted the main renders (basic WC 4,659, basic EA 2,323). No subsample, no restricted fit and no prototype score has been computed for any stimulus.
- **Datasets.** Basic WC and basic EA (A4). The conversational datasets are excluded, because three of eight models' matrices there are undefined under E16(e); the second sample is excluded, as in E11 and E14, because its subject-level fits are not part of the locked pipeline used here.
- **Systems.** The eight models: Gemma 4 E4B and Qwen3-VL-8B (locked), Molmo2 (A10.1) and the five panel models (A10.2). Each model's responses come from its cells by the frozen path, as in E16; the script stops unless each full-design matrix reproduces the stored residual CEA to 1e-9.
- **Human target.** One ridge logistic per subject and option by `research/scripts/human_au_effects.py` `fit_subject_effects`, at the locked ridge strength, and the mean of the subjects' effect matrices. On the full data the script stops unless the mean reproduces the locked human matrix within E11's tolerance.
- **Prototype score of a stimulus** (a human trial or a rendered configuration). Each of the 25 families takes the largest amplitude among its columns (left and right merged by the maximum). The score is the largest cosine between that 25-vector and the indicator vector of one of the six prototypes in `human_au_effects.CLASSIC` (written before any estimate). A stimulus with no active AU scores 0.
- **Samples.**
  - **Full:** every stimulus, as locked.
  - **Co-occurring:** in each stimulus set separately (the dataset's human trials pooled over subjects; the dataset's main renders, by stimulus id, shared by every model), the quarter with the highest prototype scores: stimuli ranked by score, ties broken by one permutation drawn with seed 42, and the first ceil(n/4) kept.
  - **Random (the control):** a uniformly random ceil(n/4) of each set, 500 draws, seed 42; human trials and renders drawn independently in each draw, and the same renders for every model within a draw.
  - Each model uses the selected renders that its frozen path keeps.
- **Measured cues.**
  - **(A) All:** the 33 AU columns and 25 families, as locked (`fit_tau` for models; `fit_subject_effects` with every AU column for people).
  - **(B) Stage 2's AUs only:** the columns of AU01, AU02, AU04, AU09, AU06, AU12, AU25 and AU26 (the AUs of Stage 2's four families: brow raise, brow lower, smile, mouth open), as eight families. The other 17 families are left out of both fits, as unmeasured cues are in natural data. The model fit takes the frozen `fit_tau`'s steps (`fit_ridge_logit` per option at the human ridge strength, then `do_effects`) on those columns, with the family members from `human_au_effects.effect_index` of those columns; the human fit is `fit_subject_effects` with the same columns. Stage 2 merged these AUs into four regressors against collinearity; E20 keeps the eight separate, because its question is unmeasured cues, and residual CEA over four columns would leave little once the common profile is removed.
- **Statistics.**
  - For every dataset, measurement (A, B) and sample: residual CEA between each model's and the human matrix over the measured families (the frozen `remove_common` and `cosine`), and Spearman's rho between the eight values and the eight locked full-design residual CEAs.
  - For the random control: the 2.5th, 50th and 97.5th percentiles of rho and of each model's value over the 500 draws.
  - How strongly cues co-occur in each sample: the smallest eigenvalue of the correlation matrix of the 25 family amplitudes (families constant in the sample left out and named), and the largest absolute correlation between a measured family under (B) and a left-out one, for the human trials and the renders.
  - A matrix with Frobenius norm below 0.01 (E16(e)) is flagged, and the number of random draws with such a matrix is reported; a draw whose rho is undefined is counted and left out of the percentiles.
- **Readings, fixed now (descriptive).**
  1. **Co-occurring cues with unmeasured ones (B).** On each dataset: if rho in the co-occurring sample lies below the random control's 2.5th percentile, the paper says that on the same renders and observers, co-occurring cues with some unmeasured changed the models' ranking beyond what subsampling does. If it lies within the central 95%, it says that they did not change the ranking beyond subsampling's own variation. If above, it reports the value as it is.
  2. **Co-occurring cues, all measured (A):** the same reading.
  3. **Measuring only Stage 2's AUs on randomised cues:** rho on the full sample under (B), reported as it is.
  4. **Molmo2:** its value and rank in each condition, reported.
  5. **Use in the paper.** If reading 1 says "changed the ranking" on both datasets, Section 5.2 reports it beside the caveat that the two stages differ in stimuli and targets. If on neither, the paper says that on these renders co-occurrence with unmeasured cues of this degree does not reproduce Stage 2's dissociation, so Stage 2's failure must involve the stimuli, the targets or the input as well. A split result is reported as split.
- **Not done.** No decision, Holm family or locked number changes or is recomputed; E20 says nothing about natural clips directly; no other selection rule, fraction or cue set is run.
- **Code and output.** `research/scripts/icml_exploratory_e20.py` (seed 42, single-threaded), with tests; output `research/reproduction/icml_e20_cooccurrence.json`, with the sha256 of the script and of every input, pinned in `scripts/reproduce.py`. Frozen code is imported, never edited.
- **Class.** An exploratory analysis added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 128; the ICML appendix, "Exploratory analyses".
- **Note after E20 ran (2026-12-25, same day): reading 5's inference is not drawn.**
  - Reading 1 gave "within subsampling's own variation" on basic WC and "above subsampling's range" on basic EA, so co-occurrence with unmeasured cues changed the ranking on neither dataset, and reading 5's second case applies.
  - That case said the paper would conclude that Stage 2's failure "must involve the stimuli, the targets or the input as well". The inference left out a fourth explanation that reading 3 then showed: on basic EA, measuring only Stage 2's AUs broke the ranking with every cue randomised (rho -0.05), so the measured cue set alone can produce a dissociation. On basic EA, moreover, the co-occurring quarter was no more co-occurring than random quarters (lambda_min .376 against a median .372), so it did not test co-occurrence there.
  - An independent final review of the PDF pointed this out. The paper reports reading 5's first clause (co-occurrence of this degree did not change the ranking), reading 3 beside it, and the degree of co-occurrence reached; it does not draw the "must involve" conclusion. This claims less than the fixed reading, never more. No number, rule or sample changes.

## 2026-12-25: Exploratory E21 to E24, the four analyses the final independent review left, defined before any of them runs (post hoc; after every confirmatory result, every A10 summary, E16, E17, E17(c') and E20 were read; labelled exploratory wherever they appear)

- **Why.** The final independent review of the ICML PDF (2026-12-25; `research/paper/icml2027/IMPROVEMENT_PROMPT.md` 3.3b) named four analyses as the most useful next steps. The author asked for all four on 2026-12-25:
  - residual CEA on probabilities renormalised over the named options, so that abstention cannot drive it (E21);
  - the cross-model correlations without Molmo2 and with abstention partialled out, plus a paired test of the difference between the accuracy and pattern-score correlations (E22);
  - the second sample with one face per configuration, to test whether averaging four faces explains its uplift (E23);
  - the crop pattern score computed from AUs measured at the crop's own frame (E24).

  None of them enters a Holm family, changes a class or replaces a locked number.
- **What was known when this entry was written.**
  - Every A1 to A9 result, E1 to E17, E17(c') and E20, and every A10 summary. This includes:
    - A10.3's table: each model's own-face crop accuracy, crop residual pattern score and basic WC and EA residual CEA, with their correlations;
    - E16's mean option probabilities on the renders;
    - E17(d)'s second-sample shifts: 0.10 to 0.28 for the seven models with both matrices defined, median 0.19.
  - The implementer checked, before writing this entry, that every A3 and A10 Stage A own-face cell of a clip records the same crop frame (`sent_frame_indices`, one frame; 243 clips, no disagreement across the eight models and five rotations).
  - The implementer also read, on CSD3, the column names and line counts of the per-frame detector files (`results/au/frames/frames_shard*.csv`), and printed the first three rows of one clip (frames 0 to 2 of NF25, not its crop frame).
  - Not computed for anything: a renormalised matrix; a partial correlation; a correlation without Molmo2; a paired difference; a single-face second-sample value; any crop-frame AU value or table.
- **Systems.** The eight models: Gemma 4 E4B and Qwen3-VL-8B (locked), Molmo2 (A10.1) and the five panel models (A10.2). Each model's matrices are rebuilt from its cells by the frozen path, as in E16. The script stops unless each rebuilt matrix gives the stored residual CEA to within 1e-9.
- **E21, residual CEA without the abstain option.**
  - **Datasets.** A4's four and the second sample.
  - **Model matrices (primary).** On each dataset:
    - each stimulus's response is the frozen `stimulus_responses` (mean over the rotation set);
    - it is then renormalised over the named options, dropping "None of the above";
    - the matrix is then the frozen `design` and `fit_tau` at the human ridge strength;
    - on the second sample, the renormalised per-render responses go through `a9_analyse.configuration_responses` under the locked design, as in A9.
  - **Human matrices (primary).** On each dataset, the frozen per-subject fit is run on the trials where the observer chose a named label, over the named labels only ("other" dropped), at the locked ridge strength, and the subjects' matrices are averaged. The fits are:
    - for Snoek's datasets, `human_au_effects.fit_subject_effects`;
    - for the second sample, `a9_human_target`'s fit without gender, applied to each subject's own trials.

    Stop checks:
    - on all trials and labels, each fit must reproduce the locked human matrix within E11's tolerance (1e-4);
    - the second-sample wrapper with every trial kept must equal `a9_human_target.fit_subject_effects` to 1e-12.
  - **Check variant.** Probabilities are renormalised inside the G-computation rather than per stimulus:
    - the model fit takes the named options' columns unrenormalised, and `do_effects` renormalises over them;
    - the human fit uses every trial, with "other" left out of the label set, and the same renormalisation.

    Reported beside the primary.
  - **Statistics.** For every model and dataset:
    - the renormalised residual CEA, its difference from the locked value, and its matrix's Frobenius norm. E16(e) applies: a norm below 0.01 is undefined;
    - the human reference, residual CEA between the WC and EA renormalised matrices, for each task;
    - Spearman's rho across the eight models between renormalised and locked values, per dataset;
    - Spearman's rho of own-face crop accuracy (A10.3's table) against the renormalised basic WC and basic EA values, with A10.3's bootstrap over models (10,000 draws, seed 20261213).
  - **Readings, fixed now (descriptive).**
    1. **Aligned outcomes.** If every Aligned outcome (locked or A10) has a renormalised value of at least 0.30, the paper says abstention does not carry any Aligned outcome. Otherwise it names those below 0.30.
    2. **Other outcomes.** The paper names each outcome that was not Aligned, with a defined matrix, whose renormalised value reaches 0.30, as descriptive only.
    3. **Undefined matrices.** For each matrix undefined under E16(e), the paper reports whether the renormalised matrix is defined, and its value.
    4. **Accuracy.** Rho and interval, reported as they are.
- **E22, the cross-model correlations without Molmo2 and without abstention.**
  - **Inputs.**
    - A10.3's table, for each model's measures and basic WC and EA residual CEA.
    - Render abstention (primary): the model's mean probability of "None of the above" over the dataset's main renders, from E16(c).
    - Crop abstention (secondary): the mean, over items and rotations, of the probability of "None of the above" on the model's own-face crop cells. These are A3 cells for the three preregistered models and A10 Stage A cells for the panel, softmax over the six options.
    - The script stops unless its rho and interval for the full eight models reproduce A10.3's exactly.
  - **Statistics.** For basic WC and basic EA, and for each of A10.3's answer measures; accuracy and the crop residual pattern score are the pair the readings use:
    - **(a)** Spearman's rho without Molmo2 (seven models).
    - **(b)** Partial Spearman's rho with abstention partialled out: the Pearson correlation of the measure's ranks and residual CEA's ranks, after each is regressed on abstention's ranks (least squares, with intercept). Computed for eight and seven models, with render abstention (primary) and crop abstention (secondary).
    - **(c)** The paired difference d = rho(accuracy, residual CEA) - rho(crop pattern score, residual CEA):
      - computed on the same bootstrap draws of models;
      - reported with a 95% percentile interval and a one-sided bootstrap P, the share of defined draws with d <= 0;
      - for eight models, seven, and the partial rho with render abstention.

      Williams's t for two dependent correlations that share a variable (Steiger 1980), on the same values with n - 3 degrees of freedom, is reported beside it as a check.
    - Every interval uses A10.3's bootstrap over models (10,000 draws, seed 20261213), with the ranks recomputed in each draw. Undefined draws are counted and left out.
  - **Readings, fixed now (descriptive), for basic WC; basic EA is reported as it is.**
    1. **Without Molmo2.** If accuracy's interval excludes zero, the paper says the link with accuracy does not rest on Molmo2. Otherwise it says that without Molmo2 the link cannot be told from zero.
    2. **Abstention.** If accuracy's partial rho with render abstention has an interval excluding zero, the paper says the link with accuracy survives partialling out abstention. Otherwise it says it does not, so abstention may account for it.
    3. **Paired.** If d's interval excludes zero on the positive side, the paper says accuracy tracked residual CEA more closely than the crop pattern score did. Otherwise it says the two correlations cannot be told apart with eight models. If Williams's t (one-sided, 0.05) disagrees, the paper says so.
- **E23, the second sample with one face per configuration.**
  - **Primary: A9's design A.** Each configuration takes only its main face, with that face's rendered gender as covariate. This is `a9_analyse.configuration_responses(responses, manifest, "A")`, the preregistered alternative that A9's recovery rule did not select. It is run for every model, through the frozen `design` and `fit_tau`, against the locked second-sample human matrix.
  - **Secondary.** Each of the four identities alone, for every configuration that has a complete response on it, with gender set to 0 as in design B.
  - **Stop check.** Design B, rebuilt in the same run, must reproduce each stored value to 1e-9.
  - **Statistics.**
    - For each model: design A's residual CEA and norm (E16(e)), and the four single-identity values.
    - The one-face shift: design A's value minus the model's locked basic WC value.
    - Over the models with both matrices defined: the median one-face shift beside the median four-face shift of E17(d) for the same models, and their ratio.
  - **Readings, fixed now (descriptive).**
    1. **The uplift.** If the ratio is at most 0.5, the paper says averaging over four faces accounts for at least half of the second sample's uplift. If it is at least 0.8, it says averaging explains little of it. Otherwise it says averaging explains part of it.
    2. The number of models whose design A value exceeds their basic WC value, reported.
    3. Each second-sample Aligned outcome's design A value against 0.30, reported. The locked design B outcome stands.
- **E24, the crop pattern score with the crop frame's own AUs.**
  - **The crop frame.** Each clip's frame is the one its A3 own-face cells record. The cell checks above showed that A10 Stage A's cells record the same frames.
  - **The AU values.** The per-frame LibreFace and OpenFace 3.0 output already on CSD3 (`research/scripts/extract_au_measures.py extract`) is read at that frame. These detectors were run on the full frame, each with its own face detection and alignment. Only the 243 rows at those frames are pulled, into `results/icml_e24/` (git-ignored), with their sha256 in a pull manifest. The other per-frame numbers stay on the cluster.
  - **The table.** The frozen `extract_au_measures.long_measures` turns the rows into the format of `eu_au_measures.csv`, with frame set `crop_frame`, written to `research/reproduction/eu_au_crop_frame.csv`. The frozen `same_clip_family_analysis.pair_tables` then builds the four-family composite from it, as Stage 2 built it from the composite's frames. A clip whose crop frame lacks a face for either detector drops out, and the count is reported.
  - **The score.** E10(b)'s residual pattern score on each model's crop cells, by the path of `scripts/a10_analyse.py` `crop_pattern_scores`, with the crop-frame table in place of the composite's.
    - The ridge strength is rechosen by Stage 2's own rule (`same_clip_cue_analysis.choose_lambda` on the human design), and the locked one is reported beside it.
    - The script stops unless the same path, given the composite's table, reproduces A10.3's crop residual pattern score for every model to 1e-9.
  - **Statistics.**
    - For each model: the raw and residual scores, with their permutation P (Stage 2's 4,999 permutations, seed 42).
    - Spearman's rho of the eight residual scores against basic WC and EA residual CEA, with A10.3's bootstrap.
    - The paired difference with accuracy, as in E22(c).
    - Per family, the correlation across clips between the crop-frame and composite tables.
  - **Readings, fixed now (descriptive).**
    1. If rho with basic WC residual CEA has an interval excluding zero on the positive side, the paper says that with the crop frame's own AUs the cue analysis tracked Stage 3. Otherwise it says that, even so, it did not, and gives the value and interval.
    2. **Molmo2.** Its crop-frame residual score and P, reported.
    3. The paired difference, read as E22 reading 3.
  - **Not done.** The detectors are not run on the crop image itself. They find and align the face themselves, so the crop's fixed box changes mainly the resolution. The paper says the AUs were measured on the crop's frame, not on the crop.
- **Not done, for all four.** No decision, Holm family or locked number changes or is recomputed. No other renormalisation, abstention measure, subset of models, design or cue set is run.
- **Code and outputs.**
  - `research/scripts/icml_exploratory_e21_e24.py` (seed 42 where a seed is not fixed above, single-threaded), with tests, committed before it runs.
  - Outputs, each with the sha256 of the script and of every input, pinned in `scripts/reproduce.py`:
    - `research/reproduction/icml_e21_renormalised.json`;
    - `icml_e22_cross_model.json`;
    - `icml_e23_one_face.json`;
    - `icml_e24_crop_frame.json`;
    - with `eu_au_crop_frame.csv`.
  - Frozen code is imported, never edited.
- **Class.** Exploratory analyses added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 129; the ICML appendix, "Exploratory analyses".
- **Note after E21 to E24 ran (2026-12-25, same day): what the fixed readings gave.** Every stop check passed: rebuilt matrices within 1e-9 of the stored values; refitted human matrices within 5.0e-05; the second-sample wrapper exact; A10.3's correlations and E10's crop scores reproduced exactly. A second run of each part, to a scratch folder, was byte-identical.
  - **E21.**
    - Reading 1: three of the eleven Aligned outcomes fall below 0.30 without the abstain option: Gemma 4 E4B on basic WC (0.386 to 0.281), Gemma 4 E2B on basic WC (0.322 to 0.299) and Qwen3-VL-2B on the second sample (0.400 to 0.275).
    - Reading 2: eleven outcomes that were not Aligned reach 0.30, among them Molmo2 on basic WC (-0.086 to 0.307) and basic EA, and every panel model but Gemma 4 E2B on basic WC.
    - Reading 3: all five undefined matrices are defined once the abstain option is dropped (values -0.12 to 0.23).
    - Reading 4: accuracy against the renormalised values is rho -0.10 (-0.78 to 0.84) on basic WC and 0.79 (0.28 to 1.00) on basic EA. On basic WC the renormalised values rank the eight models unlike the locked ones (rho -0.19); on the other datasets they keep it more (0.67 to 0.86, conversational WC -0.02).
    - The check variant keeps every Aligned outcome but Qwen3-VL-2B's on the second sample (0.216). It agrees with the primary for the models that abstain least and not for the heaviest abstainers (Molmo2 on basic WC: -0.081 against 0.307). The two weight renders differently:
      - renormalising each render gives a render on which a model almost always abstains as much weight as any other;
      - renormalising inside the estimator lets renders with little probability on the named options count for little.

      The paper reports the primary, as fixed, with the check beside it.
  - **E22.**
    - Reading 1: without Molmo2 the link with accuracy cannot be told from zero (0.79, -0.07 to 1.00).
    - Reading 2: with render abstention partialled out it does not survive (0.78, -0.05 to 1.00); with crop abstention it is 0.42 (-0.14 to 0.96). The partial correlation was undefined in 1,746 of 10,000 draws, because resamples of eight models repeat models.
    - Reading 3: d = 0.95 (-0.11 to 1.77), bootstrap P = 0.042, so the two correlations cannot be told apart by the interval. Williams's t (2.33, 5 df, one-sided P = 0.034) disagrees, and the paper says so.
    - Render and crop abstention rank the models alike (rho 0.83 on basic WC).
  - **E23.**
    - Reading 1: with one face per configuration, the median shift is 0.194 against 0.185 with four faces (seven models; ratio 1.05), so averaging over four faces explains little of the uplift.
    - Reading 2: seven of seven models still score higher than on basic WC.
    - Reading 3: the four second-sample Aligned outcomes stay at 0.41 to 0.50 under design A.
    - Molmo2's design A matrix is undefined (norm 0.005), as its design B matrix is.
    - The ICML draft's "perhaps because each configuration's response there averages four faces" is withdrawn.
  - **E24.**
    - Both detectors found a face at every crop frame (243 clips). The ridge strength rechosen by Stage 2's rule is 30, against the locked 10. Per family, the crop-frame and composite tables correlate 0.62 to 0.87.
    - Reading 1: even with the crop frame's own AUs, the cue analysis did not track Stage 3 (rho 0.02, -0.85 to 0.84; basic EA 0.29, -0.64 to 0.92).
    - Reading 2: Molmo2's residual score is 0.25, permutation P = 0.024, so the cue analysis still passes the model at chance.
    - Reading 3: d = 0.83 (-0.13 to 1.67), bootstrap P = 0.055. Williams's t (one-sided P = 0.041) disagrees, and the paper says so.

## 2026-12-25 (about 20:00 UTC): Exploratory E25, Stage 3 on photographs edited by action unit instead of avatars, defined before any model scores a render (post hoc; after every confirmatory result, every A10 summary and E16 to E24 were read; labelled exploratory wherever it appears)

- **Why.** Every review of the ICML draft ranked the same problem first: Stage 3's stimuli are not shown to carry the categories for the systems tested.
  - The FACSHuman avatars are bald, static and rasterised by our own renderer. A detector confirms 4 of 25 families (V1). No vision-language model read anger or fear from the rendered prototypes (A10.6; at most three emotions read).
  - So negative Stage 3 outcomes stay hedged, and reviewers ask whether alignment is limited by the models or by the renders.
  - On 2026-12-25 the author asked for whatever would most raise the paper's chance of acceptance, including new studies. E25 asks whether Stage 3's results hold, change or become interpretable on a carrier that models can read.
- **What was known when this entry was written.**
  - Every A1 to A10 result and E1 to E24.
  - MagicFace's paper, code and model card; the London set's licence (CC BY 4.0, DataCite) and its consent statement ("used in lab-based and web-based studies in their original or altered forms and to illustrate research").
  - The implementer viewed the London set's neutral front photographs of 21 candidates (all nine East Asian faces and the first six White women and men by id), to apply the identity rule below. No edited image existed.
  - The E25 manifest was built (below) and the validation renders (neutral, prototype, ladder) were submitted to the queue. No model has scored any E25 render, and none will before this entry is committed.
- **Carrier.**
  - **Photographs.** Face Research Lab London Set (DeBruine and Jones 2017, figshare 10.6084/m9.figshare.5047666, CC BY 4.0), neutral front photographs. Rule: in each group (White women, White men, East Asian women, East Asian men), the two lowest face ids aged 18 to 40 with both eyebrows uncovered and no glasses, judged on the neutral photograph alone. This gives 001, 002 (White women), 004, 012 (White men), 030, 034 (East Asian women) and 005, 045 (East Asian men).
  - **Editor.** MagicFace (Wei et al., IEEE Transactions on Multimedia 2026; code `weimengting/MagicFace` at commit 5031f707, Apache-2.0; weights `mengtingwei/magicface`), run as shipped:
    - its own preprocessing (`utils/preprocess.py`, `utils/retrieve_bg.py`) for each photograph's 512 by 512 crop and its background-and-contour image;
    - Stable Diffusion 1.5's VAE and text encoder; 50 UniPC steps; its default guidance; its prompt;
    - fp16; one fixed seed per render, derived from the render's id.
  - **AUs.** MagicFace moves twelve AUs, DISFA's: 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25 and 26. Each configuration keeps the families among these twelve and drops the rest. A lateral family is rendered on both sides at its larger side's amplitude. MagicFace's intensity is 5 times the generator's amplitude, so amplitude 1, the generator's maximum, is intensity 5, the top of the FACS A-to-E scale on which DISFA codes. The factor was fixed before any render and is not tuned.
  - **Identities by dataset.** As A4: White photographs for the WC datasets and East Asian ones for the EA datasets. A4's avatar identity maps one to one to a photograph of the same gender (female_a to 001, female_b to 002, male_a to 004, male_b to 012, ea_female seeds 0 and 1 to 030 and 034, ea_male seeds 0 and 1 to 005 and 045).
- **Manifest** (`research/reproduction/icml_e25_manifest.csv`, sha256 0f4a26b6b6e47ae16576080ad607aa0aa6d30c6895fdc0ae1e0e2d3deec0ab20, made by `research/scripts/icml_e25_photoreal.py manifest` from A4's pinned manifest):
  - **main:** A4's 11,625 main-set configurations on the four datasets, each on its photograph. Because dropped families no longer distinguish configurations, they collapse to 4,595 distinct renders. 13.5% of configurations keep no family and are rendered as the unedited photograph passed through the editor.
  - **replicate:** a second render, with another seed, of the first 50 main configurations per dataset by id (102 distinct renders).
  - **prototype:** A10.6's six prototypes at amplitude 1 on all eight photographs, less the families MagicFace cannot move (anger loses AU07 and AU23, disgust loses AU10 and AU16).
  - **neutral:** each photograph through the editor with every intensity 0.
  - **ladder:** each of the twelve families alone at amplitudes 0.25, 0.5 and 1 on all eight photographs.

  4,876 distinct renders in all.
- **Systems.**
  - The eight models of A10 (Gemma 4 E4B, Qwen3-VL-8B, Molmo2, and the five panel models).
  - Gemma 4 31B and Qwen3-VL-32B, through E19's loader.
  - Scoring is A4's: the frozen prompt, A4's options, A4's complete rotation sets, exact option probabilities. The loaders are E19's `load_scorer`: study adapters and A4's scoring for the three locked models; the generic runner with A10's scoring check for the panel; the generic runner for the larger models.
  - Main and replicate renders take their dataset's task. Prototypes and neutral faces take the basic task, as in A10.6. The ladder takes both tasks.
  - A scoring job refuses unless it is given the commit that defines E25.
- **Checks without a model (V1').**
  - LibreFace (as A4's V1 and E24) on every validation render. Its twelve intensity outputs are DISFA's AUs, the same twelve MagicFace moves.
  - Statistics:
    - per family, the share of photographs whose detected intensity rises across amplitudes 0.25, 0.5 and 1 (A4's `detector_gate` criterion);
    - the number of families with a share of at least 0.70;
    - the mean change of every detector output from the neutral render to amplitude 1 (a 12 by 12 matrix), reported for specificity.
  - **Caveat, stated with the result.** MagicFace and LibreFace both learned DISFA's AUs, so agreement between them is weaker evidence than for an independent detector. The models' own reading of the prototypes is the test that matters.
- **E25(a), readability.**
  - A10.6's frozen reading (`a10_analyse.prototype_reading`) on the 48 prototype renders and 8 neutral renders, for each model: accuracy, binomial P against 1/7, per-emotion identities correct, and emotions read (correct on at least 5 of 8 photographs).
  - **Reading 1, fixed now.**
    - If any vision-language model reads at least four emotions, or reads anger, disgust or fear, the paper says the photographs are readable where the avatars were not, and names the emotions.
    - If none reads more than on the avatars, the paper says the carrier was not what limited reading.
- **E25(b), cue effect alignment on twelve families.**
  - **Model matrices.** For each model and each of A4's four datasets:
    - each render's response is the frozen `stimulus_responses` (mean over the rotation set), assigned to every main configuration it renders;
    - the matrix is the frozen `design` and `fit_tau` on the rendered configuration (A4's 33 columns; dropped families are 0 throughout), at the human ridge strength;
    - it is then restricted to the twelve families.
  - **Human matrices.** The locked human matrix (`human_matrix`), restricted to the twelve families.
  - **Statistic.** Residual CEA on the twelve families: `remove_common` is applied after the restriction, then `cosine`.
    - A matrix with Frobenius norm below 0.01 is undefined (E16(e)).
    - Percentile interval from 2,000 bootstrap draws over distinct renders, all configurations of a drawn render kept together, seed 20261225.
    - Cue-shuffle P (`cue_null_p`, 9,999 shuffles) on the twelve families.
    - Split-half reliability over distinct renders (20 splits).
  - **Outcome (descriptive, no Holm).** A4's three-way rule at the 0.30 bound:
    - Aligned: value at least 0.30, interval's lower end above 0, and cue-shuffle P below 0.05;
    - Not aligned: the interval's upper end, divided by the square root of the split-half reliability, below 0.30;
    - otherwise Inconclusive.

    A4's V4 gate applies (mean abstain mass at most 0.90, no option above 0.95); a model that fails it is Inconclusive.
  - **Avatar comparison.** The same twelve-family statistic is computed for every model and dataset from its locked or A10 avatar cells. The fit is the frozen one on all 33 columns, restricted to the twelve families afterwards, against the same human twelve-family matrix. The script stops unless the avatar fit, unrestricted, reproduces each stored residual CEA to within 1e-9.
  - **Human reference.** The residual CEA between the WC and EA twelve-family human matrices, for each task.
  - **Reading 2 (carrier), fixed now.** Over the model and dataset pairs defined on both carriers, take the median of the photograph value minus the avatar value.
    - If the median is at least +0.10, the paper says alignment was limited by the avatars.
    - If its absolute value is at most 0.05, the paper says the carrier changes little.
    - Otherwise the paper reports the shift as it is.

    The counts of Aligned, Not aligned and Inconclusive outcomes on each carrier are reported beside it.
  - **Reading 3 (ranking).** Spearman's rho across models between photograph and avatar values, on basic WC and basic EA, reported as it is.
- **E25(c), which emotions the alignment rests on.**
  - E16's row decomposition of each photograph value: each option row's share of the residual cosine.
  - **Reading 4, fixed now.** If the anger, disgust and fear rows together carry at least 25% of an Aligned photograph value in any model, the paper says that on photographs alignment reaches those emotions, and names the models. Otherwise it says alignment still rests on happiness, surprise and sadness.
- **E25(d), the link with accuracy.** Spearman's rho of own-face crop accuracy (A10.3's table) against the photograph values on basic WC and basic EA, with A10.3's bootstrap over models (10,000 draws, seed 20261213), for the eight A10 models. Reported as it is. The larger models have no crop accuracy and are left out.
- **E25(e), render noise.** For each model, A4's replicate check (`replicate_check`) on the replicate pairs, reported as it is.
- **Not in E25.**
  - The second sample (A9). Its configurations are not rendered here.
  - Any change to a locked number, class or Holm family.
- **Missing cells.** If a model lacks complete cells for a dataset when the analysis runs, that model and dataset are reported as missing. Nothing is imputed, and the readings use the pairs that are complete.
- **Outputs.**
  - Renders, cells and detector rows stay on the cluster or in git-ignored `results/icml_e25/`.
  - Committed records: the manifest; `research/reproduction/icml_e25_identities.json` (the photographs' and preprocessed images' hashes); a pull manifest; and `research/reproduction/icml_e25_photoreal.json`.
  - The edited photographs are not released. They are altered images of real people, and the London set's consent covers research use and illustration, so the paper may show a few as figures with attribution.
- **Class.** Exploratory analysis added after the confirmatory results were read. Nothing in the frozen claims changes.
- **Disclosure.** Decisions table row 130; the ICML paper and appendix.
- **Addition before any E25 cell existed (2026-12-25, about 21:00 UTC): E25(f), face regions.** E16's family decomposition on the twelve families, for every photograph and avatar value. It reports the upper face's share of each value (AU01, AU02, AU04, AU05, AU06, E16's upper families among the twelve) beside people's own share, which is the same decomposition of the residual cosine between the WC and EA human matrices for each task. Reported as it is, with no reading fixed. When this was added, the scoring jobs were queued behind the renders and no model had scored an E25 render.
- **Addition before any E25 cell existed (2026-12-25, about 21:15 UTC): E25(g), the classifier anchor.** A10.7's expression classifier (LibreFace's expression model, its classes summed into the basic options as in A10.7) runs on every distinct E25 render in the detector job. It gives A10.6's prototype reading and the twelve-family residual CEA on basic WC and basic EA, as A10.7 did on the avatars. Renders without a detected face are left out and counted. Reported as it is, as an anchor: like the detector, it is not a vision-language model and not a person. No model had scored an E25 render when this was added.
- **Additions before any E25 cell existed (2026-12-25, about 20:20 UTC), after an independent design review (a fresh agent given the E25 entry, the code and the paper, before any data).** The review ranked two flaws as critical and several as high. Each change below is defined now, while the scoring jobs are still queued behind the renders and no model has scored an E25 render.
  - **(h) A matched human target, co-primary with the locked one (review F2).**
    - **Why.** The locked human matrix averages each observer's effects over that observer's own trials, where the 13 dropped families vary. On the photographs those families are always absent.
    - **Method.** Each observer's model is refitted by `human_au_effects`' own steps (as `fit_subject_effects`, at the locked ridge strength). It is then G-computed (`do_effects`) over the E25 rendered design of that dataset, which has the main rows' kept families on both sides and the photograph's gender. The result is averaged over observers and restricted to the twelve families.
    - **Stop check.** G-computed over each observer's own trials, the refit must reproduce the locked matrix within 1e-4.
    - **Use.** Every twelve-family statistic of E25(b), for every carrier, is reported against both targets. The readings are taken on both. Where the two targets disagree on a reading, the paper says so.
  - **(i) Reading 2 on reliability-corrected values, with an interval (review F1b).**
    - Beside the raw shift, Reading 2 is computed on each value divided by the square root of its split-half reliability. This is applied to both carriers alike, and only where the reliability is positive.
    - The median shift gets a percentile interval: in each of 2,000 draws, the median over pairs is taken of the two carriers' bootstrap draws, which are independent because the carriers' stimuli are.
    - The reading's thresholds apply to the point value. The paper reports the interval beside it.
  - **(j) A second avatar arm, "avatar-12" (review F1a).**
    - **Renders.** The same collapsed twelve-family configurations as the photograph arm's basic datasets (main set; both sides; A4's renderer and settings), each on the A4 avatar of the photograph that carries it (W_F1 to female_a, and so on, as in the carrier mapping). Also A10.6's prototypes restricted to the twelve families, and the neutral face, on A10.6's eight avatar identities.
    - **Scoring.** The eight A10 models, A4's scoring.
    - **Use.** Avatar-12 against the photographs is the carrier effect, with configurations, laterality, design and target held fixed. Avatar-12 against the locked avatars restricted to twelve families is the effect of dropping the other families. Reading 2 is computed for both comparisons, with photograph against avatar-12 as the primary. Reading 1's within-model version compares each model's photograph prototypes with its avatar-12 prototypes.
    - **Limits.** Basic datasets only, to limit GPU time. The conversational datasets keep the locked-avatar comparison alone.
  - **(k) Readability without the abstain option, and per emotion (review F4).**
    - **Neutral-relative criterion, beside A10.6's.** Each prototype counts as read when its target is the named label whose probability (renormalised over the named options) rises most from the same face's neutral render.
    - **Per emotion.** The hit rate (prototypes of that emotion read as it) minus the false-alarm rate (other prototypes read as it), on both carriers.
    - **Stated with Reading 1.** On both carriers, anger has only AU04 and AU05 and disgust lacks AU10 and AU16, so both are handicapped.
  - **(l) Anchors for the bound on twelve families (review F5).**
    - Each observer's twelve-family residual CEA against the mean of the other observers' matrices (leave one out). Each model value is reported as a percentile of that distribution.
    - E11's prototype matrix restricted to the twelve families.
    - The cue-shuffle null's 95th percentile (`null_q95`), beside 0.30.
    - Reported as they are.
  - **(m) A recovery check on the E25 design (review F5).** Synthetic observers are passed through the E25 estimator on the photograph arm's design, 100 replicates each, as in A4's recovery but on twelve families:
    - human-like (effects equal to the human twelve-family matrix);
    - half-shared (half the families' effects permuted);
    - different cues (all permuted);
    - prior-only (no cue effect).

    Each replicate has stimulus-level logit noise of standard deviation 1 and a lognormal gain of SD 0.5, as in A4's recovery settings, with 200 bootstrap draws and 999 shuffles. Reported: the share of each outcome per observer type. Descriptive: it qualifies the rule's operating characteristics on this design and does not gate any reading.
  - **(n) Sensitivities (review F7, F9).**
    - **Laterality.** Residual CEA on the eight families that are not lateral (AU01, AU04, AU05, AU09, AU15, AU17, AU25, AU26), for every carrier and target.
    - **Leave one photograph out.** Each photograph's configurations dropped in turn: the range of values and whether the outcome changes.
  - **(o) Measuring the edits independently (review F3).**
    - **Blendshapes.** MediaPipe's face blendshapes (FaceLandmarker 0.10.14; trained on other data than DISFA) on every photograph render. A fixed mapping gives each family a score:
      - AU01 browInnerUp;
      - AU02 browOuterUp (mean of the two sides);
      - AU04 browDown;
      - AU05 eyeWide;
      - AU06 cheekSquint;
      - AU09 noseSneer;
      - AU12 mouthSmile;
      - AU15 mouthFrown;
      - AU17 mouthShrugLower;
      - AU20 mouthStretch;
      - AU25 mouthClose, sign reversed;
      - AU26 jawOpen.
    - **Transfer matrix.** Over all main renders, the matrix T comes from least-squares regression of each family's blendshape score on the twelve instructed amplitudes, with an intercept. Each row of T is scaled so that its own family's coefficient is 1 where that coefficient is positive.
    - **Statistics.**
      - T's off-diagonal share: the summed absolute off-diagonal coefficients over the summed absolute coefficients.
      - Each model's photograph residual CEA against the human matrix passed through T (H12 times T transposed, then `remove_common`). If this exceeds the value against H12 by 0.10 or more for a model, the paper says leakage between edited families may account for part of that model's alignment.
    - **Identity preservation.** ArcFace similarity (insightface's antelopev2 recogniser, as MagicFace's preprocessing ships it) between each render and its photograph's neutral render, summarised per photograph.
  - **(p) Photograph additions, manifest B (review F5, F6, F9, F10).** These are rendered and scored for every E25 model:
    - **V3 set.** 100 basic configurations per basic dataset with at least one family kept, the first by id, each on the other photograph of the same gender. Analysed with A4's `replicate_check`.
    - **Extra seeds.**
      - 100 distinct basic renders per basic dataset with at least one family, the first by id, at two more seeds. Reported: the share of response variance due to seed.
      - The eight renders that keep no family, at seven more seeds. They carry 13.5% of configurations, so a seed-averaged sensitivity replaces each one's response by its mean over seeds.
    - **Eight more photographs**, for the prototypes and neutral faces only. In each group, the next two face ids by the identity rule: 003 is excluded (covered eyebrows), so these are 007 and 009 (White women), 017 and 018 (White men), 087 and 127 (East Asian women), and 067 and 119 (East Asian men). 067 is admitted although hair touches the eyebrows, because the only other East Asian man in the set is 47 (024); this is stated with the result.
    - **Wordings.** A10.5's W1 and W2 on the photograph prototypes and neutral faces (E19's wording swap).
  - **(q) The link with accuracy, ten models (review F11).** E25(d) is corrected: the two larger models have crop accuracy (A8's A3 table: 0.472 for Qwen3-VL-32B, 0.408 for Gemma 4 31B). So rho is computed over all ten models, and over the eight A10 models as before, with E22's checks: without Molmo2, and with render abstention on the photographs partialled out.
- **Implementation notes before any E25 cell existed (2026-12-25, about 20:50 UTC), written with the analysis code for (h) to (q).** None changes what a reading means; each fixes a detail the additions left open, or corrects a slip.
  - **(o), orientation.** T's rows are the blendshape families' regressions and its columns the instructed families, as (o) defines it. A model that used the human cues on the movements the edits actually make has the matrix H12·T (labels by instructed families). The words "H12 times T transposed" in (o) hold only if T is stored the other way round. The code uses H12·T.
  - **(p), the no-family seeds.** The eight renders that keep no family also occur in the conversational datasets, so their extra seeds are scored in both tasks, as the seed-averaged sensitivity needs. Every other manifest B render is scored in the basic task.
  - **Reduced resampling for the sensitivities.** Leave one photograph out (n) and the seed-averaged sensitivity (p) use 200 bootstrap draws, 999 cue shuffles and 6 splits for each refit, as the recovery check (m) does. The main estimates keep 2,000, 9,999 and 20.
  - **(m), details.** "Half the families' effects permuted" picks 6 of the 12 families at random in each replicate and permutes their weights among themselves, as `permute_families` moves them (each family's summed weight, spread over its own sides). "Different cues" permutes all 12 that way. Weights are A4 recovery's human log-odds weights with the 13 dropped families set to zero. The estimator, outcome rule and target are E25(b)'s, on the locked target.
  - **(k), more than eight faces.** Where a reading uses more than eight faces (manifest B's sixteen photographs), an emotion counts as read when at least 5/8 of the faces are correct, rounded up (10 of 16).
- **Addition before any E25 cell existed (2026-12-25, written from 23:03 UTC; committed with its code): (r) the two larger models on avatar-12.**
  - **What was known.** E19's output, pulled and analysed at about 23:00 UTC (row 125):
    - Gemma 4 31B reads four of six rendered prototype emotions on A10.6's avatars (accuracy 0.71) and meets A10.6's rule;
    - Qwen3-VL-32B reads three. Both read more than their smaller siblings.

    No E25 cell existed: every E25 scoring job was still queued.
  - **Why.** Addition (j) scored avatar-12 with the eight A10 models only, all of which fail A10.6's rule on the avatars. The question reviewers ask is whether a model that can read the avatars aligns on them, and how its avatar values compare with its photograph values. The stretch WP8 (the full A4 design for Gemma 4 31B, about 60 to 100 GPU-hours) is the author's decision. This addition asks the same question on avatar-12, already rendered, at about a quarter of the cost.
  - **What runs.** Gemma 4 31B and Qwen3-VL-32B score avatar-12's manifest (22,356 cells each), with E19's loader and A4's scoring, as they score the photographs.
  - **Readings.**
    - Reading 2 (photograph minus avatar-12) and Reading 3 (ranking) stay defined on the eight A10 models, as before. Each is reported again with the two larger models added, labelled.
    - **Reading 5, new (descriptive).** For each larger model and basic dataset: its avatar-12 value and outcome, its photograph value, and its avatar-12 value minus the best avatar-12 value among the eight A10 models.
      - If a larger model is Aligned on avatar-12 where none of the eight is, the paper says that a model that reads the avatars aligns on them.
      - If it is not Aligned on avatar-12, the paper says that reading the avatars did not bring alignment.
  - **Not done.** No other model, set or dataset. The 25-family A4 design for the larger models stays WP8, the author's decision.

## 2026-12-25 (about 21:00 UTC): Exploratory E26, defined before any E26 model is trained or scored: does CEA detect cue use that fine-tuning puts into a VLM, and does it carry from avatars to photographs?

- **Why.** E25 asks whether alignment changes with the carrier. It cannot show that CEA would register cue use that a model really has. The synthetic recovery checks (A4's and E25(m)) do that for simulated observers, not for a VLM. E26 trains known cue use into one open VLM and asks whether CEA finds it, on held-out configurations, against observers whose answers were not trained on, on the avatars it was trained on and on photographs it never saw. Requested by the author: work that raises the paper's chance of acceptance, including new studies. Exploratory throughout; no confirmatory claim changes.
- **What was known when this entry was written.** Every confirmatory result, every A10 summary, E16 to E24, E25's definition and additions (h) to (q), the E25 human targets and anchors (the matched target's residual cosine with the locked one is 0.985 to 0.998; individual observers' twelve-family leave-one-out medians 0.73 to 0.76). No E25 cell existed and no E25 render had been made.
- **Model.** Qwen3-VL-4B (`qwen3vl_4b`, A10's panel weights), through the generic runner, as A10 scores it. Chosen because the generic runner takes a LoRA adapter without touching the frozen study adapters, and the model is fast enough for three fine-tunes.
- **Splits (fixed by hashes before any training).**
  - Configurations: in each basic dataset (basic_WC, basic_EA), each configuration (Snoek's `cfg`, one A4 main render each) goes to half A (training) or half B (testing) by `sha256("e26-cfg|dataset|cfg") mod 2`.
  - Observers: each subject goes to S1 (whose answers are trained on) or S2 (the target) by `sha256("e26-sub|dataset|sub") mod 2`.
- **Training data.** For each half-A configuration, its A4 render (the identity and seed A4 chose) and S1's answers to that configuration (their label counts). Each epoch draws one label per configuration from S1's answers and one option rotation at random. Four epochs. Configurations with no S1 answer are left out.
- **Three fine-tunes, one each:**
  - **human**: labels drawn from the configuration's own S1 answers;
  - **shuffled**: labels drawn from the S1 answers of another configuration of the same dataset, by a fixed random permutation (keeps the label mix and the per-image spread; breaks the link between cues and labels);
  - **permuted cues**: the image is the configuration with the twelve MagicFace families moved by a fixed derangement sigma (each family's amplitudes moved to sigma(family), both sides; the other thirteen families unchanged), rendered by A4's renderer on A4's identity and seed for that configuration; labels drawn from the configuration's own S1 answers. A model that learns this uses family sigma(j) as people use family j.
  - sigma is fixed now: AU01 to AU12, AU02 to AU15, AU04 to AU26, AU05 to AU17, AU06 to AU09, AU09 to AU01, AU12 to AU20, AU15 to AU04, AU17 to AU25, AU20 to AU02, AU25 to AU05, AU26 to AU06 (no family stays). A moved family's amplitude is its larger side, set on every column of the family it moves to (both sides of a lateral family), as E25 renders lateral families.
- **Training settings (fixed now).** LoRA rank 16, alpha 32, dropout 0.05, on the language model's q, k, v and o projections only (the vision encoder is frozen); AdamW, learning rate 1e-4, cosine schedule with 3% warm-up, effective batch 16, bf16, seed 20261226. Loss: the negative log probability of the drawn label's option text after A4's prompt and prefill (the tokens A4's scoring reads), nothing else. One run per fine-tune; no tuning, no early stopping, no checkpoint selection (the final adapter is used).
- **Scoring.** Each fine-tuned model (adapter merged) scores, with A4's prompt, options, rotations and readout (as A10 scores the panel):
  - **photo-B**: the E25 photograph renders of half-B basic configurations (the main set);
  - **avatar-B**: the A4 renders of half-B basic configurations.
  - The untuned model's values on the same renders come from E25's cells (photographs) and A10.2 Stage B's cells (A4 renders); nothing is rescored for it.
- **Targets.** S2's human matrix: every S2 observer refitted by `human_au_effects`' steps at the locked ridge strength, G-computed over their own trials, averaged, restricted to the twelve families. For the permuted-cues fine-tune, also S2's matrix with its columns moved by sigma (column sigma(j) holds family j's effects). The full locked matrix is reported beside S2's.
- **Statistic.** E25(b)'s twelve-family residual CEA on half-B configurations only (photo-B: E25's collapsed design; avatar-B: A4's design), with intervals that resample distinct renders. Differences between two models on the same renders use paired draws (the same render indices for both).
- **Readings (exploratory, descriptive; thresholds fixed now).**
  - **Reading 1, sensitivity.** On photo-B against S2: human minus shuffled. If the difference is at least 0.10 and its paired interval excludes 0: "CEA registers cue use trained into a VLM, on photographs it never saw". If the difference is at least 0.10 on avatar-B only: "CEA registers trained cue use on the training carrier; it does not carry to photographs". If neither: "fine-tuning on human answers did not move CEA" (reported with the training loss and the fine-tuned model's mean option probabilities).
  - **Reading 2, specificity.** For permuted cues, on each carrier: residual CEA against sigma-moved S2 minus against S2. If at least 0.10 with the paired interval above 0: "CEA tells which cues were trained, not only how much".
  - **Reading 3, transfer.** Human minus shuffled on photo-B divided by the same on avatar-B (descriptive).
  - **Reading 4, scale.** Each value as a percentile of S2's individual observers (each against the mean of the other S2 observers, twelve families), and beside the untuned model's value.
- **Not done.** No other model, no other hyperparameters, no conversational datasets (their observers saw configurations on far fewer subjects), no change to any locked or E25 number. The adapters and the training renders stay on the cluster; records (hashes, losses, summaries) are committed.
- **Times corrected (2026-12-25, about 21:05 UTC).** Three times in this file's E25 and E26 entries were first written as estimates and were later than the commits that carry them. They now give the commit times: additions (h) to (q) about 20:20 UTC (commit ac51377b at 20:26), the implementation notes about 20:50 UTC (1e515c10 at 20:55), and E26 about 21:00 UTC on 2026-12-25 (b21b5d6d at 21:03), not 2026-12-26. Git's commit times are the record of order.

## 2026-12-25 (written from 21:35 UTC; committed with its script): Exploratory E27, defined before any E27 model is trained or scored: a planted shortcut that prototypical expressions cannot reveal (Proposition 1 in a fine-tuned VLM)

- **Why.** Proposition 1 says that agreement on natural items places no constraint on cue use where natural items do not vary the cue. The paper shows this with a theorem and with Molmo2, which passes the natural-item cue analysis at chance. The reviews of 2026-12-25 called the theory disconnected from the results. E27 builds the proposition's construction in a real VLM. Two fine-tuned copies of one model should answer prototypical expressions alike, but one of them carries a planted rule that people do not have, on a facial action that no prototype contains. E27 asks whether answers on prototypes tell the copies apart, and whether CEA does. Requested by the author: work that raises the paper's chance of acceptance, including new studies. Exploratory throughout; no confirmatory claim changes.
- **What was known when this entry was written.** Everything in E26's entry and E26's definition. Two facts were also computed to choose the planted family; neither involves any model:
  - the human twelve-family effects in the locked residual matrices: AU17's effect on Happy is -0.096 (basic WC) and -0.085 (basic EA);
  - family presence in E26's training manifest: AU17 is present in 7.7% of half-A configurations, AU25 in 13.2%.

  No E26 or E27 model had been trained or scored, no E25 render had been scored, and E25(m)'s recovery output had been read (synthetic observers only).
- **Model, splits, settings, prompt, loss.** Exactly E26's: Qwen3-VL-4B, half A of the configurations, S1's answers, E26's LoRA and optimiser settings, A4's prompt and prefill, loss on the option tokens only. The training and held-out scoring are E26's own functions (`icml_e26_finetune.run_train` and `run_score`), run with E27's labels, seed and output folder (`results/icml_e27`, never committed). The images are always A4's renders.
- **Two new fine-tunes:**
  - **shortcut.** E26's human labels, except that every half-A configuration with AU17 (chin raiser) present (any AU17 column above 0) is labelled Happy at every draw.
    - AU17 and AU25 are the two MagicFace families that appear in no classic prototype (`human_au_effects.CLASSIC`, and E25's twelve-family prototypes).
    - AU25 was not chosen: its parted lips resemble AU26's jaw drop, which the surprise and fear prototypes contain.
    - Happy was chosen because people's AU17 effect on Happy is negative on both basic datasets. The rule is one people do not have.
    - LoRA initialisation: as E26's human fine-tune (the same torch seed). Label-draw stream: E26's seed with E27's own condition index.
  - **seed2.** E26's human fine-tune with seed 20261227, used for the label draws, the rotations, the order and the LoRA initialisation. It is a replicate that shows how far two copies trained alike differ.
- **Scoring.**
  - shortcut and seed2 score photo-B and avatar-B as E26's fine-tunes do (E26's planned cells, A4's prompt, rotations and readout).
  - **Prototypes.** Six models score the prototype and neutral renders of both carriers, with the same prompt, rotations and readout: the untuned model, E26's three fine-tunes and E27's two (manifest `research/reproduction/icml_e27_prototypes.csv`, made from E25's manifests):
    - avatars: E25's avatar-12 prototypes and neutral faces (48 and 8, on A10.6's identities);
    - photographs: E25's main and manifest-B prototypes and neutral faces (96 and 16).

    No prototype or neutral render contains AU17 (checked by a test). An adapter is used only if its files match its training record's hashes.
- **Readings (exploratory; thresholds fixed now).**
  - **Definitions.**
    - A model's answer to a render is its mean option probabilities over the six rotations (`stimulus_responses`). Its modal answer is the option with the largest mean.
    - Prototype accuracy is the share of the emotion prototypes (neutral faces excluded) whose modal answer is the prototype's emotion.
    - Agreement is the share of emotion prototypes on which two models give the same modal answer.
    - Intervals on prototype measures resample prototypes (2,000 draws).
  - **Reading 1, prototypes do not tell the copies apart (per carrier).** Both conditions must hold:
    - agreement(shortcut, human) is at least agreement(seed2, human) minus 0.05;
    - |accuracy(shortcut) - accuracy(human)| is at most |accuracy(seed2) - accuracy(human)| plus 0.05.

    The mean total-variation distance from the human fine-tune on prototypes is reported beside, for every model, as is every model's prototype accuracy.
  - **Reading 2, CEA tells them apart (per carrier and basic dataset).** Twelve-family residual CEA against S2, human minus shortcut, on half-B renders, with E26's paired draws. Passes if the difference is at least 0.10 and its paired interval is above 0. Each copy's three-way outcome is reported against S2 and the locked target (`estimate_multi`).
  - **Reading 3, replicate.** Human minus seed2 on the same measure, with its interval. Descriptive: it sets the scale for Reading 2 and for E26's Reading 1.
  - **Reading 4, the planted rule.** AU17's effect on Happy in each copy's fitted twelve-family matrix, before the common component is removed, with an interval from draws that resample distinct renders. It shows whether the copy learned the rule.
  - **Reading 5, what prototypes can show.** The prototype set never varies AU17, so no analysis of prototype answers can estimate AU17's effect. This is a fact about the design, checked from the manifest and reported.
  - **Statements.**
    - If Readings 1 and 2 pass on a carrier: "two fine-tuned copies of one VLM answer prototypical expressions alike, yet one uses a facial action as people do not; CEA tells them apart".
    - If Reading 1 fails: "the planted rule also changed answers on prototypes; E27 does not demonstrate Proposition 1 on this carrier". Reading 2 is still reported.
    - If Reading 1 passes and Reading 2 fails: "CEA did not detect a planted shortcut on this carrier", reported as a limit of CEA.
- **Smoke test.** On a CPU node, E27's code runs in a separate folder before any real E27 result is read: a few training examples, a few held-out cells, and a few prototype cells (untuned and smoke adapter). Its outputs are never analysed.
- **Not done.** No other planted family, label, model or hyperparameter. Nothing is tuned on E27's outputs. No E25 or E26 output changes. Adapters stay on the cluster; records (hashes, losses, summaries) are committed.

## 2026-12-25 (written from 22:20 UTC; committed with its script): Exploratory E28, and additions to E26 and E27, defined before any E26, E27 or E28 model is trained or scored: co-occurring cues, planted doses, natural faces and diagnostics

- **Why.** An independent review of the restructured draft (2026-12-25, about 22:10 UTC; a fresh agent given the draft, the E25 to E27 definitions and the earlier reviews) made four points:
  - E27's planted rule (AU17 labelled Happy) demonstrates positivity, not the co-occurrence the introduction motivates.
  - E27 is tested on rendered prototypes, not natural faces, where AU17 is common.
  - A tolerance of 0.05 on 48 prototypes is weak without an equivalence test or an accuracy floor.
  - If E26's Reading 1 fails, nothing would say whether the fine-tune or CEA failed.

  This entry answers all four. Requested by the author: work that raises the paper's chance of acceptance. Exploratory throughout.
- **What was known when this entry was written.** Everything in the E26 and E27 entries, the review, and two facts read from E24's crop-frame detector rows (LibreFace occurrence above 0 at each clip's crop frame, on the 110 EU-Emotion clips with a basic-emotion or neutral label):
  - AU17 is present on 44.5% of those crops, and on 50 to 75% of the afraid, angry, disgusted and sad crops;
  - AU06 and AU12 are both present on all 15 happy crops; across all 110 crops, AU06 is present on 30.9% and AU12 on 24.5%.

  No E26, E27 or E28 model had been trained or scored.
- **Model, splits, settings, prompt, loss and scoring.** E26's, through E26's own functions, as in E27. Output folder `results/icml_e28`, never committed. Images are always A4's renders.
- **E28: five more fine-tunes.**
  - **smile12.** E26's human labels, except that every half-A configuration with AU12 (lip corner puller) present is labelled Happy. In every configuration without AU12, S1's Happy answers are removed and the label is drawn from the rest; a configuration left with no answer is labelled "other". The copy therefore says Happy exactly when AU12 is present.
  - **smile6.** The same with AU06 (cheek raiser).
    - AU06 and AU12 together make up the happy prototype, and they co-occur on every happy natural crop above.
    - Both appear in no other classic prototype.
    - People's Happy effect is large for AU12 and small for AU06. In the locked residual matrices, AU12's column norm is 0.51 (WC) and 0.54 (EA), and AU06's is 0.15 and 0.14.
  - **shortcut25 and shortcut50.** E27's planted rule (AU17 labelled Happy) on a quarter or a half of the half-A AU17 configurations, chosen by `sha256("e28-dose|stim_id") mod 10000` below 2,500 or 5,000, so the quarter lies inside the half. Together with E27's shortcut (all AU17 configurations), this gives a dose series.
  - **shuffled2.** E26's shuffled fine-tune with seed 20261227.
  - Seeds: E26's seed for smile12, smile6 and the doses (the same LoRA initialisation as E26's human fine-tune), each with its own label-draw stream; 20261227 for shuffled2.
  - Each scores photo-B and avatar-B as E26's fine-tunes do, and E27's prototype set.
- **Addition to E26 and E27: natural faces.** Eleven models score the 93 EU-Emotion clips with a basic-emotion label, plus 17 neutral clips, with A4's prompt, options, rotations and readout: the untuned model, E26's three fine-tunes, E27's two and E28's five.
  - Each clip is shown as A3's face crop (A3's face loader, cv2 4.11 as A3).
  - Labels: Afraid as fear, Angry as anger, Disgusted as disgust, Happy as happy, Sad as sadness, Surprised as surprise, each including its low-intensity version.
  - Manifest: `research/reproduction/icml_e28_natural.csv`, with LibreFace's AU06, AU12 and AU17 occurrence at the crop frame.
  - Reported for each model: accuracy (modal answer equals the label).
  - Reported for each pair (shortcut, shortcut50 and shortcut25 against human; seed2 against human; smile12 against smile6):
    - agreement, with an interval resampling crops;
    - the accuracy difference, with its 90% interval;
    - agreement on the crops where the pair's rules differ (AU17 present; exactly one of AU06 and AU12 present) and elsewhere.

  This is the test that matters for Proposition 1 on natural faces. Since AU17 is common on natural faces, these answers may reveal the planted rule; since AU06 and AU12 co-occur on happy crops, they may not reveal the smile pair.
- **Addition to E27 and E28: equivalence and a floor.**
  - Beside Reading 1, each pair's prototype accuracy difference gets two one-sided tests at 5% by the bootstrap. The pair is equivalent if the 90% interval lies within ±0.10.
  - Reading 1 is read as evidence only where the human fine-tune's prototype accuracy on that carrier is at least 0.50. Below that floor, the result is reported as "prototypes too poorly read for agreement to mean anything".
- **Additions to E26: diagnostics for a failed Reading 1.**
  - **(u)** The human fine-tune against S1, the observers whose answers it was trained on, on half B, minus the same against S2.
  - **(v)** In-sample. E26's human and shuffled fine-tunes score their own training renders (half-A avatars, 3 parts each). Each is reported with residual CEA against S1 and S2.
  - **(w)** Abstention: mean probability on "None of the above" on held-out renders, for every model and the untuned one.
  - **(x)** Reading 1 recomputed with shuffled2 in place of shuffled, and shuffled minus shuffled2, as the replicate scale for the shuffled condition.
- **E28 readings (thresholds fixed now).**
  - **Reading 1.** E27's Reading 1 rule, with the floor, for smile12 against smile6, against the seed2 and human pair.
  - **Reading 2.** smile12 minus smile6, residual CEA against S2, with paired draws. It passes if at least 0.10 with the paired interval above 0, the direction expected because people use AU12 more than AU06. If the difference is at least 0.10 in the other direction, the statement says so.
  - **Reading 3, swap.** Each copy's AU06 and AU12 effects on Happy, with intervals.
  - **Reading 4, dose.** Human minus shortcut25, shortcut50 and E27's shortcut on residual CEA (paired), each copy's AU17 effect on Happy, and E27's Reading 1 rule for each dose.
  - **Statements**, per carrier and dataset:
    - if Readings 1 and 2 pass: "two copies that answer prototypes alike, one using AU12 and one AU06 for Happy, are told apart by CEA, which ranks the AU12 copy, as people use AU12, higher";
    - if Reading 1 fails: "the swapped smile cue also changed answers on prototypes";
    - if Reading 2 fails: "CEA did not tell the AU12 and AU06 copies apart on this carrier".
- **Smoke test.** A CPU smoke run of E28's training, held-out scoring and prototype steps, in separate folders, before any real result is read. Its outputs are never analysed.
- **Not done.** No other trigger, label, dose, model or hyperparameter. Nothing is tuned on any output. No E25, E26 or E27 output changes, and E26's and E27's readings stay as defined; this entry only adds to them.
- **Addition before any E28 cell existed (2026-12-25, written from 22:47 UTC; committed with its code): readings on raw CEA and on the Happy row, after a synthetic check.**
  - **What was known.** A synthetic check, run after E28 was committed and submitted, before any E28 job had started, with no model output. It used a human-like responder built from S2's twelve-family matrix on the half-B avatar designs, and two copies whose Happy follows AU12 alone or AU06 alone, with Happy removed elsewhere (scratch script, not committed).
    - With the rule near deterministic (probability 0.97 on Happy when the trigger is present):
      - residual CEA against S2 was 0.68 (AU12 copy) and 0.57 (AU06 copy) on basic WC, and 0.59 and 0.59 on basic EA;
      - raw CEA was 0.90 and 0.52 (WC), and 0.86 and 0.49 (EA);
      - the cosine between the copies' and S2's Happy rows was 0.90 and -0.07 (WC), and 0.84 and 0.09 (EA).
    - With a weaker rule (probability 0.6), the residual differences were 0.23 (WC) and 0.18 (EA).
  - **Why.** Residual CEA removes each matrix's own mean profile.
    - A strong single-cue rule makes that profile the rule's own: Happy up, every other option down.
    - So the projection removes most of the rule. Adding to a cue a multiple of the system's own mean profile leaves R unchanged (appendix, algebra of R, part c).
    - Residual CEA was built to give no credit to a matrix that is one profile scaled by cue, and a strong single-cue rule is nearly such a matrix.
    - Reading 2, on residual CEA, stays as defined and is reported. The readings below say whether the effect matrix itself, and the paper's secondary statistic, tell the copies apart.
  - **Reading 2b, raw CEA.** Reading 2 with raw CEA (the cosine of the twelve-family matrices, no profile removed) in place of residual CEA.
    - The pair: smile12 minus smile6, against S2, with paired draws. It passes at 0.10 or more with the paired interval above 0.
    - The same for human minus shortcut, minus shortcut50 and minus shortcut25.
  - **Reading 2c, the Happy row.** The cosine between each copy's Happy row and S2's Happy row over the twelve families, with an interval. Also smile12 minus smile6 on it, paired, with the same threshold.
  - **A table for a figure.** Descriptive; no reading.
    - Models: the untuned model and the human, smile12, smile6, shortcut, shortcut50 and shortcut25 copies.
    - For each carrier and basic dataset: the mean probability of Happy on half-B renders in four groups (neither AU06 nor AU12, AU06 only, AU12 only, both).
    - The same with AU17 present or absent.
  - **Statements.** Reading 2's statements stay. One is added: if Reading 1 passes, Reading 2 fails and Reading 2b passes, the statement is "residual CEA, which discounts an effect carried by one response profile, did not tell the copies apart; raw CEA and the Happy row did".
  - No E28 job had started, and no E26, E27 or E28 cell existed.

## 2026-12-25 (written from 22:52 UTC; committed with its script): Exploratory E29, which cue moves each response in the Aligned outcomes, defined before it runs (post hoc; after every confirmatory result, every A10 summary and E16 to E24 were read; labelled exploratory wherever it appears)

- **Why.** The synthetic check in E28's addition of 22:47 UTC showed a property of residual CEA that the paper states but had not tested on its own outcomes.
  - Residual CEA discounts each cue's weight along the system's own mean profile. So a system can score high although the cue that drives its main response differs from people's.
  - In that check, a copy whose Happy followed AU06 alone had residual CEA 0.57 to 0.59 against S2, above the 0.30 bound, although people's Happy follows AU12.
  - E29 asks whether any Aligned outcome in the main study is of that kind.
- **What was known when this entry was written.**
  - Every confirmatory result, every A10 summary, E16 to E24 (E16 decomposes residual CEA by rows and families, but within the residual space), and E28's synthetic check.
  - The per-row raw cosines below had not been computed for any model.
- **Inputs.** Every model matrix as E16 rebuilds it (`icml_exploratory_e16_e17.a4_fits`, `a9_fits`, `classifier_fits`): the eight models on A4's four datasets and the second sample, and the classifier on basic WC, basic EA and the second sample. Each must reproduce its stored residual CEA within 1e-9 (E16's check). A matrix with Frobenius norm below 0.01 is undefined, as in E16(e).
- **Statistics (point values; descriptive).** For each defined matrix:
  - raw CEA, the cosine of the full 25-family matrices with no profile removed;
  - for each option row, the raw row cosine with people's row over the 25 families (which cues move that option);
  - for each emotion row, the family with the largest positive effect in the model's matrix, beside people's.
- **Readings, fixed now, on every Aligned basic-emotion outcome** (basic WC, basic EA and the second sample).
  - **Reading 1.** If the Happy row's cosine is at least 0.50 and the model's largest positive Happy effect is AU12, as people's is, the paper says that the model's happiness follows people's main cue.
  - **Reading 2.** If any Aligned outcome has a Happy row cosine below 0.30, or a largest Happy effect other than AU12, the paper names it. It says that residual CEA called the outcome Aligned although the cue for happiness differs from people's.
  - **Reading 3.** The same two checks for the surprise and sadness rows, against people's largest effect on each row. These rows carry most of the Aligned values (E16). Reported as found.
- **Not done.** No interval, no new threshold on any confirmatory number, no change to any outcome.
- **Class and disclosure.** Exploratory; decisions table row 134; the ICML paper and appendix.

## 2026-12-25 (written from 23:20 UTC; committed with the E32 and E33 script, and E30's and E31's scripts committed before either runs): Exploratory E30 to E33, after an independent review of main_v3: a metric table on the copies with known cue use, a Stage 2 placebo, Stage 3 under a neutral wording, and Gemma 4 31B through Stage 3 (post hoc; after every confirmatory result, every A10 summary, E16 to E24, E19 and E29 were read; labelled exploratory wherever it appears)

- **Why.** An independent read of main_v3 (2026-12-25, finished about 23:15 UTC; a fresh agent acting as area chair and three reviewers) put acceptance near 10% as drafted. It ranked these changes high:
  - reframe the question as "can behavioural alignment metrics tell which cues a model uses?", and score every metric on every pair of copies in one table (E30);
  - a placebo for the natural-item cue analysis (E31);
  - Stage 3 under a neutral wording, since most models abstain under the frozen one and E19 found that neutral wordings help (E32);
  - Gemma 4 31B, the only model that meets the prototype rule, through Stage 3 on the 25-family avatars (E33).

  The author asked, at about 23:00 UTC, for whatever raises the chance of acceptance, "if this required running different studies or pivoting or asking different research questions this is fine". E33 is the reduced form of WP8, which the plan had left to the author; that request is taken as the author's agreement, and the morning report says so.
- **What was known when this entry was written.**
  - Every confirmatory result, every A10 summary, E16 to E24, E19 (Gemma 4 31B reads four of six prototypes; W1 raises five of eight models; prototype accuracy under W1 rises by 0.19 for both Qwen3-VL-4B and InternVL3.5-8B, the most of the panel), E25(m) and E29.
  - No E25, E26, E27 or E28 cell existed; no E30 to E33 statistic had been computed.

### E30: the metric table on the copies with known cue use

- **Question.** Can behavioural alignment metrics tell which cues a model uses? The copies of E26 to E28 differ in known ways. E30 scores every metric on every pair, on each stimulus kind.
- **Pairs, and what is known about each.**
  - smile12 against smile6: Happy on different cues (AU12, AU06). They differ.
  - shortcut, shortcut50 and shortcut25, each against human: a rule people do not have (AU17 for Happy), at three doses. They differ.
  - human against shuffled: people's cue mapping against none. They differ in alignment with people.
  - seed2 against human, and shuffled2 against shuffled: copies trained alike, the reference pairs.
- **Metrics on prototypes** (E27's prototype sets: 48 avatar and 96 photograph prototypes) and **on natural crops** (E28's 93 EU-Emotion clips with a basic-emotion label):
  - accuracy against the acted label, each copy, and the difference;
  - agreement of modal answers;
  - error consistency (Cohen's kappa on correct and wrong, as Geirhos et al. 2020 define it);
  - on natural crops only, the **natural-item cue analysis**: for each option, the least-squares slopes of the copy's probability on LibreFace's AU06, AU12 and AU17 occurrence at the crop frame (E28's manifest), with one intercept per acted label, so the slopes are within category as Stage 2's are. The pair's similarity is the Pearson correlation of the two copies' slope matrices (7 options by 3 AUs).
- **Metrics on held-out randomised configurations** (E26's half B, avatars and photographs, basic WC and basic EA):
  - against held-out observers (S2), each copy: residual CEA, raw CEA and the Happy-row cosine (E28's Readings 2, 2b and 2c), and the paired differences;
  - between the two copies directly: the cosine of their effect matrices over the twelve families, raw and residual.
- **When a metric tells a pair apart, fixed now.**
  - **Similarity between copies** (agreement, error consistency, the natural slope correlation, the direct effect-matrix cosines): the reference pair's similarity minus the pair's must be at least 0.05 for agreement (E27's margin) and at least 0.10 for the others, with its 95% bootstrap interval above 0. The reference pair is seed2 against human for every pair except shuffled against human, whose reference is shuffled2 against shuffled. Draws resample items (prototypes, crops) or renders (E26's grouped draws) and are shared by the two pairs; 2,000 draws, seed 20261229.
  - **Accuracy**: the absolute difference is at least 0.10, with its 95% interval excluding 0.
  - **Comparisons with people** (residual CEA, raw CEA, Happy row): E26's `passes` on the paired difference (at least 0.10, interval above 0), in the direction known in advance: smile12 above smile6, human above each shortcut copy, human above shuffled.
- **Readings, fixed now.**
  - **Reading 1 (Proposition 1 in a trained network).** If, on prototypes, no metric tells smile12 from smile6 or shortcut from human, and at least one metric on randomised configurations tells each of the two pairs apart, the paper says that answers on prototypical expressions cannot tell apart copies that randomised facial actions can. Otherwise it says which metric on prototypes told which pair apart.
  - **Reading 2 (natural faces).** For each pair, the natural-crop metrics that tell it apart, as found. The paper says, beside it, that AU06 and AU12 co-occur on every happy crop and AU17 is present on 44.5% of crops, so the smile pair is expected to be hard and the shortcut easier.
  - **Reading 3 (which form of CEA).** For each pair and carrier, which of residual CEA, raw CEA and the Happy row tell it apart. The synthetic check (E28's addition) predicted that residual CEA would be weakest for the single-cue rules; the paper reports whether that held.
  - **The table.** Every pair, metric, stimulus kind and carrier, with the value, the interval and whether it tells the pair apart. It is meant as the paper's main table.
- **Missing cells.** A pair or metric without complete cells is reported missing; nothing is imputed.

### E31: a placebo for the natural-item cue analysis

- **Question.** Does the Stage 2 pattern score need the face whose cues it regresses on? Its slopes are within category (category intercepts, cues residualised on category and actor), so the score is separate from accuracy by construction.
- **Method.** For each of the eight models with crop cells (A3's three, A10 Stage A's five), E10's crop route (the frozen Stage 2 code, cue tables, lambda and null draws; raw and residual scores) is run twice:
  - on the crop's real condition, as E10 and A10.3 did (each must reproduce its stored value within 1e-9, or the script stops);
  - on the mismatch condition: each item's prompt and options with the face of A3's partner clip, which has a different label, scored against the item's own clip cues.
- **Reading, fixed now.** If a model's placebo score has P below 0.05 (raw or residual), the paper says that, for that model, the natural-item score does not need the face whose cues it regresses on. If no placebo score does, the paper says that the score depends on the face shown, and drops "Proposition 1 in practice" for Molmo2, since within-category slopes are separate from accuracy by construction. Either way it names the input (composite or crop) wherever it reports the score.

### E32: Stage 3 under a neutral wording

- **Models.** Gemma 4 E4B and Qwen3-VL-8B, the two models that passed the white-box gates, and Qwen3-VL-4B and InternVL3.5-8B, which failed the domain gate (V4) on every dataset under the frozen wording and whose prototype accuracy rose most under W1 (both by 0.19; E19).
- **Design.** A10 Stage B's sets of A4's manifest (main and replicate, mcq and image-free readouts), on basic WC and basic EA only: 44,342 cells per model. Wording W1 ("Which of the options below best describes what the person in this image is feeling? Choose exactly one option."), through A10.5's wording swap (`a10_run.wording_prompt`), which replaces the two instruction lines and nothing else. Scoring as E19 scores each model (the study adapter for the two locked models, the generic runner for the panel). Output folder `results/icml_e32`, never committed.
- **Analysis.** A10 Stage B's: `a4_analyse.analyse_dataset`, the behavioural gates (Stage A, V1 to V4, clips kept) and the rule, with Holm across the four models within a dataset. The two locked models' white-box gates are not rerun, so all four outcomes are descriptive.
- **Readings, fixed now.**
  - **Reading 1.** For each model and dataset, the W1 outcome, residual CEA and interval beside the frozen ones (A4's locked outputs; A10 Stage B's).
  - **Reading 2.** If Qwen3-VL-4B or InternVL3.5-8B passes V4 under W1 on a dataset, the paper says that its domain-gate failure under the frozen wording came from the wording.
  - **Reading 3.** Each model's mean probability of the abstain option, frozen against W1.
  - **Reading 4.** If every frozen Aligned outcome among the four models stays Aligned under W1 and no frozen Not aligned outcome becomes Aligned, the paper says that the outcomes held under a neutral wording. Otherwise it names each change.

### E33: Gemma 4 31B through Stage 3

- **Design.** As E32, under the frozen wording, for Gemma 4 31B (E19's weights, through the generic runner, a double BOS refused, the image-free input made by `strip_pixels` as for Gemma 4 E2B). Stage A is A8's face-swap result for this model (it passed).
- **Readings, fixed now.**
  - **Reading 1.** Its outcome, residual CEA and interval on basic WC and basic EA (25 families), placed against the eight models and the individual observers (E11).
  - **Reading 2.** E29's rows for it: raw CEA, the Happy, surprise and sadness row cosines and the top family of each.
  - **Reading 3.** E16's split of its residual CEA by emotion rows, if defined.
- **Not done.** No conversational dataset and no second sample for the larger model; no other model; no change to any confirmatory number.

- **Class and disclosure.** Exploratory; decisions table rows 135 (E30, E31) and 136 (E32, E33); the ICML paper and appendix. Jobs for E32 and E33 go on the ordinary queue with nice 20, after the core E25 to E28 jobs.

## 2026-12-25 (written from 23:50 UTC; committed with its script, before it runs and before any E26 to E28 cell exists): Exploratory E34, ideal-observer copies: E30's metric table predicted before any copy is trained (post hoc; after every confirmatory result, every A10 summary, E16 to E24, E19, E29 and E31 were read; labelled exploratory wherever it appears)

- **Why.**
  - E30's readings rest on fine-tuned VLM copies whose cells do not exist yet.
  - An ideal observer sees each configuration's action units instead of the image. Trained on each copy's own labels, it gives two things:
    - the pattern that Propositions 1 and 3 predict on the paper's own stimuli, recorded before any copy is trained;
    - an end-to-end run of E30's committed code, which would otherwise first run on the real cells.
- **What was known when this entry was written.**
  - Everything listed in E30's entry, E31's result and E28's synthetic check (22:47 UTC).
  - No E26, E27 or E28 cell existed; no copy had started training.
- **Copies.** The nine that E30 needs: human, seed2, shuffled, shuffled2, shortcut, shortcut50, shortcut25, smile12 and smile6.
- **Learner.**
  - One multinomial logistic regression per copy. It predicts the label from the configuration's 33 AU amplitude columns (`human_au_effects.AU_COLS`), their 33 presence indicators (amplitude above 0) and centred gender.
  - An L2 penalty of 1.0 applies to the AU weights; the intercepts and gender are not penalised. It is fitted to convergence by L-BFGS.
  - Training data: the copy's own examples, from E26's, E27's or E28's `examples(condition)` on half A.
    - Four labels are drawn per configuration from its label counts, as the VLM copies draw one per epoch over four epochs.
    - The draws use a fixed seed per copy: 3401 to 3409, in the order above.
    - So copies trained alike (human and seed2; shuffled and shuffled2) differ only through the label draws.
- **Stimuli.**
  - Inputs come from each manifest's `au_json`: E26's half-B rows for both carriers, and E27's prototype rows.
  - For E28's natural crops, AU06, AU12 and AU17 are set by the manifest's presence flags (both sides at amplitude 1). Every other column is 0, and gender is 0.
- **Cells.**
  - The predicted probabilities are written as cells in E26's to E28's formats, the same for every rotation, into the git-ignored `results/icml_e34/`.
  - E30's committed `run` then reads them through its own loaders, with E26's, E27's and E28's output folders pointed there.
- **Output.** `research/reproduction/icml_e34_ideal_observers.json`. It holds:
  - E30's whole summary on the ideal observers;
  - each copy's training log-likelihood;
  - each copy's probability of Happy for a face with only AU06, only AU12, only AU17, or none (both sides at amplitude 1, gender 0).
- **Readings (fixed now).**
  - **Reading 1, the prediction.** E30's tells-apart flags and Readings 1 to 3 on the ideal observers are the prediction for E30.
  - **Reading 2, the comparison (when E30 runs).**
    - For every metric, stimulus set, setting and pair in E30's table, it records whether the VLM copies' flag matches the ideal observers'.
    - The paper reports the number of matching cells and names each mismatch. It is descriptive, with no threshold.
  - **If E30's code fails on these cells,** the failure and its fix go in a dated correction to E30, made before any E26 to E28 cell exists. The correction changes no rule, margin or reading.
- **Not done.** Nothing is tuned on any output: the penalty, the features, the four draws and the seeds are fixed here. No VLM output is used. No E25 to E33 definition changes.

## 2026-12-25 (written from 23:58 UTC; committed with its script, before any E35 job is submitted and before any E26 to E28 cell exists): Exploratory E35, the AU12 and AU06 copies on a second base model (Gemma 4 E2B) (post hoc; after every confirmatory result, every A10 summary, E16 to E24, E19, E29 and E31 were read; labelled exploratory wherever it appears)

- **Why.**
  - E30's main pair, the AU12 copy against the AU06 copy, uses one base model, Qwen3-VL-4B. Whether the metrics' behaviour depends on that model cannot be judged from one.
  - E35 repeats the pair, with its reference pair, on a model from another family.
- **What was known when this entry was written.**
  - Everything listed in E34's entry. No E26, E27, E28 or E34 output had been read. E34 was running.
  - No E26 to E28 copy had started training.
- **Model.** Gemma 4 E2B (`gemma4_e2b`), the A10 panel model, through the same generic runner (`a10_run.load_panel`, not scoring-checked, as E26's copies).
- **Copies.** Four, with E26's to E28's own label schemes, training settings and seeds:
  - human (E26's scheme and seed);
  - seed2 (E27's scheme and seed);
  - smile12 and smile6 (E28's schemes and seed).
- **How.** E26's, E27's and E28's own `main` functions run unchanged, with `e26.MODEL` set to `gemma4_e2b` and their output folders pointed at `results/icml_e35/` (git-ignored on the Mac; on CSD3, `E35_OUT`). Each copy is:
  - trained (four epochs, LoRA on the language model's attention projections);
  - scored on E26's half-B renders on both carriers, on E27's prototypes and on E28's natural crops.
  - If no language-model attention module matches E26's target pattern, training stops (E26's own check), and the entry records it.
- **Smoke test.** One short GPU job trains on 16 examples and scores 20 cells into a separate folder before the real jobs start; its outputs are never analysed.
- **Analysis.** E30's committed `run`, with the same folders pointed, writes `research/reproduction/icml_e35_second_base.json`. Pairs whose copies were not trained are absent.
- **Readings (fixed now).**
  - **Reading 1.** E30's Readings 1 to 3 for smile12 against smile6 on Gemma 4 E2B, with seed2 against human as the reference.
  - **Reading 2, replication.** For each metric, stimulus set and setting, whether the Gemma 4 E2B flag for smile12 against smile6 matches Qwen3-VL-4B's in E30. The paper reports the number of matches and names each mismatch. It is descriptive.
- **Not done.** No other base model, condition, hyperparameter or seed. Nothing is tuned on any output. No E25 to E34 definition changes.

## 2026-12-26 (written from 01:59 UTC; committed with the code change, before any E26 to E28 cell exists): Correction to E30, the natural crops every copy answered

- **What was known.**
  - E34's output (ideal observers through E30's code) had been read.
  - On CSD3 at 01:59 UTC, E26 to E28's trainings were running, and no E26, E27 or E28 cell existed.
- **The problem.** In E30's natural block, a copy was kept only if it had answered every crop. E28's natural scoring writes a failed cell for a clip that A3's loader cannot read. So one unreadable clip would drop every copy from the block.
- **The change.**
  - The block keeps the crops that every copy answered, as E28's own `natural_table` does, and records how many were dropped (`n_crops_dropped`).
  - No rule, margin, metric, pair or reading changes.
- **E34.**
  - Its output is unchanged in meaning: the ideal observers answered every crop.
  - Its recorded E30 hash names the code before this correction.

## 2026-12-26 (written from 02:30 UTC; committed with E36's training and scoring script before any E36 job is submitted, and before any E26 to E28 or E35 cell exists): Exploratory E36, tied copies (which cue does a VLM learn when its training data do not decide?), and E37, the dissociation sweep on natural crops (post hoc; after every confirmatory result, every A10 summary, E16 to E24, E19, E29, E31 and E34 were read, and after an independent review of main_v3 at 02:05 UTC; labelled exploratory wherever it appears)

- **Why.**
  - In E26 to E28 the experimenter sets each copy's rule by training on configurations where the cues vary independently. So the copies' cue use is known by construction, and E34 already predicts most of E30's table.
  - The review asked for the case the paper's question is about: training data in which the cues always occur together, as on natural faces, so the labels do not say which cue carries the response. Which cue the network then uses is not known in advance. The question is whether behavioural metrics can tell which one it picked.
  - E37 makes Proposition 2 do work: it asks how detection on natural crops depends on how many crops pull the cues apart, measured by $\lambda_{\min}$.
- **What was known when this entry was written.**
  - Everything listed in E34's and E35's entries, E34's output, and the correction to E30 (row 139).
  - On CSD3 at 02:30 UTC: E26's human and shuffled copies had finished training (their training records only, no cell); E26's permuted, E27's and E28's copies were training. No E26 to E28 or E35 cell existed. E25's photograph renders had failed (a package conflict, fixed at 02:20 UTC) and had been resubmitted with every dependent job.

### E36: tied copies

- **Training data.** E26's half-A configurations in which AU06 and AU12 are both present or both absent (any intensity, either side): 2,318 of 3,531 (373 with both, 1,945 with neither).
  - **Labels:** Happy (one-hot) when both are present; otherwise E26's human label counts with Happy set to 0 (Other if nothing is left). This is E28's own `labels_for` under smile12, which on these configurations gives the same labels as smile6.
  - E26's settings otherwise: four epochs, LoRA rank 16 on the language model's attention projections, learning rate 1e-4, effective batch 16. With fewer configurations, each copy takes fewer steps (580 against 882).
- **Copies.**
  - Qwen3-VL-4B (E26's base model): tied1, tied2 and tied3, with seeds 20261226 (E26's), 20261231 and 20270101. Also smile12b and smile6b: E28's smile12 and smile6 schemes on all of half A with seed 20261231, as each rule copy's own seed reference.
  - Gemma 4 E2B (E35's base model): tied1, tied2 and tied3 with the same three seeds. E35's smile12 and smile6 copies are the rule copies on this base.
- **How.** `research/scripts/icml_e36_tied.py` runs E28's own `main` (training and scoring through E26's functions), with E36's base model, copies, labels, seeds and folder (`results/icml_e36/<base>/`, git-ignored; on CSD3, `E36_OUT`).
  - Each copy scores E26's half-B avatar renders (three parts), E27's avatar prototypes and neutral faces, and E28's natural crops.
  - Photograph renders are not scored in this entry. E36 does not need them, and E25's renders do not exist yet.
  - A short GPU smoke test (Gemma 4 E2B, 16 examples, a few cells of each kind, into a separate folder, never analysed) runs before the trainings.
- **Cue use (the measured outcome).**
  - Every half-B avatar configuration gets each copy's probability of Happy, averaged over the rotations.
  - Configurations are grouped by AU06 and AU12 presence: neither (N), AU12 without AU06 (S12), AU06 without AU12 (S6).
  - The AU12 effect is $e_{12}$ = mean over S12 minus mean over N; the AU06 effect is $e_{6}$ = mean over S6 minus mean over N. The cue difference is $e_{12}-e_{6}$.
  - Intervals come from 2,000 draws that resample configurations within each group; the seed is 20261236.
- **Readings (fixed now).**
  - **Reading 1, which cue each copy learned.** Each copy is classified by its cue difference:
    - AU12-led: the difference exceeds 0.10 and its interval excludes 0;
    - AU06-led: the difference is below -0.10 and its interval excludes 0;
    - both: neither of those, and each effect exceeds 0.10 with an interval excluding 0;
    - neither: otherwise.
    - The same is reported for smile12, smile6, smile12b, smile6b, E26's human copy, E35's Gemma copies, and people: the target half of observers on the same configurations (E26's target), with the same draws.
    - An ideal observer (E34's learner, penalty and features) trained on the tied labels is reported as the no-prior baseline. With an L2 penalty and tied cues it splits the weight between AU06 and AU12, so any lean in the VLM copies comes from the base model and training, not from the labels.
  - **Reading 2, what decides.**
    - The seed decides if two copies on one base are classified differently, one AU12-led and one AU06-led, or if their cue differences differ by more than 0.20 with the interval of the difference excluding 0.
    - The base model decides if each base's three copies share one classification and the two bases' classifications differ.
    - Otherwise neither is shown. This is descriptive.
  - **Reading 3, can the metrics recover it.** For each tied copy T, each similarity metric and each stimulus set:
    - $\Delta = \mathrm{sim}(T,\text{smile12}) - \mathrm{sim}(T,\text{smile6})$, against the rule copies on T's own base.
    - Metrics: answer agreement and error consistency on avatar prototypes; the same plus the natural cue-slope correlation on natural crops (E30's definitions and the crops every copy answered); and, on half-B avatar renders, the direct raw and residual effect cosines and the Happy-row cosine (E30's definitions).
    - Intervals use E30's draws over items or configurations, 2,000 draws, seed 20261237.
    - The metric attributes T to smile12 if $\Delta$ exceeds E30's margin for that metric (agreement 0.05; the others 0.10) with an interval excluding 0. It attributes T to smile6 if $\Delta$ is below minus the margin with an interval excluding 0. Otherwise it is undecided.
    - The attribution is correct if it names the rule whose cue led in Reading 1. For a copy classified "both" or "neither", it is not scored.
    - The paper reports correct, wrong and undecided counts for each metric and set over the six tied copies.
  - **Reading 4, people.**
    - Each tied copy's cue difference is compared with people's (difference of differences, with intervals).
    - So are its agreement and error consistency with E26's human copy on prototypes and natural crops, against the human copy's own seed reference (E27's seed2).
    - So: would a prototype or natural-face comparison have passed a tied copy as answering like the copy trained on people, whatever cue it uses?
- **Not done.** No other base model, rule, cue pair, seed, hyperparameter or carrier. Nothing is tuned on any output. No E25 to E35 definition changes. The analysis code is committed before any E36 cell is pulled, and it implements only the readings above.

### E37: the dissociation sweep on natural crops

- **Crops.** The 93 basic-labelled natural crops in E30's natural block. Of these, 17 are dissociating (detector AU06 without AU12, or AU12 without AU06), and 76 are not.
- **Sweep.**
  - For k = 0, 2, 5, 10 and 17 dissociating crops: 200 subsets, each with all 76 non-dissociating crops plus k dissociating crops drawn without replacement (the single full set for k = 17). The seed is 20261238.
  - For each subset:
    - $\lambda_{\min}$ of the correlation matrix of the AU06, AU12 and AU17 presence codes over its crops;
    - E30's natural item block for smile12 against smile6 and for shortcut against human, with their E30 reference pairs. It uses E30's `item_block`, rule and margins, with 500 draws per subset instead of 2,000 (for time), seeded from the subset index.
- **Output.**
  - For each k: the mean $\lambda_{\min}$ (range over subsets);
  - and, for each pair and metric (accuracy difference, agreement, error consistency, natural cue-slope correlation), the share of subsets in which the metric tells the pair apart.
- **Copies.**
  - **Reading 1, now:** on E34's ideal observers, whose cells exist.
  - **Reading 2, when they exist:** on the VLM copies' natural cells (E28, and E35 on Gemma 4 E2B).
  - The code is the same; only the folders change.
- **Readings (fixed now).** Descriptive, with no threshold:
  - how the share told apart rises with k and with $\lambda_{\min}$, for each metric;
  - the smallest k at which each metric tells each pair apart in at least half the subsets.
- **Not done.** No other subset scheme or pair. The 76 non-dissociating crops stay in every subset, so k alone varies. Nothing is tuned on any output.

## 2026-12-26 (written from 03:55 UTC, before any E35 or E36 cell existed): E36's analysis code, two descriptive additions, and a loader correction for E35

- **E36's analysis code** is `research/scripts/icml_e36_analyse.py`, with tests in `tests/test_icml_e36_analyse.py`. One test writes synthetic cells where the cluster jobs write them and runs the analysis end to end. It implements Readings 1 to 4 as fixed above. Two choices the entry left open:
  - Reading 1 pools both basic datasets' half-B avatar configurations: 1,915 neither, 598 AU12 only, 579 AU06 only.
  - People's probability of Happy for a configuration is the share of the target observers' (E26's S2) answers to it that are Happy.
  - Reading 3's and Reading 4's natural block keeps the crops every copy on that base answered.
  - Reading 4's item draws continue Reading 3's generator.
- **The ideal-observer baseline is not neutral.** The baseline (`research/reproduction/icml_e36_ideal_observer.json`, run before any E36 cell existed) is E34's learner, trained on the tied labels with label seed 3610.
  - Its weights are close to symmetric: P(Happy | AU06 on both sides) is 0.993 and P(Happy | AU12 on both sides) is 0.994.
  - Yet Reading 1's measure gives it mean P(Happy) 0.57 on AU12-only configurations and 0.35 on AU06-only ones. Its cue difference is 0.23 (0.18 to 0.27), so Reading 1's rule classes it AU12-led.
  - The cause is the configurations, not the learner. AU12 is on both sides in 61% of the AU12-only configurations; AU06 is on both sides in 34% of the AU06-only ones.
  - The entry's sentence that an L2 learner on tied cues gives no lean holds for its weights, not for Reading 1's measure.
- **Additions (descriptive; Readings 1 to 4 are unchanged).**
  - **(a)** Each copy's cue difference minus the ideal observer's, on Reading 1's draws.
  - **(b)** CEA's own effect of AU12 minus that of AU06 on Happy: G-computation with both sides set, as in E28's `effect_on_happy`.
    - It is computed for every copy, the ideal observer and people (the S2 mean matrix, with draws over observers), per basic dataset, on E26's grouped draws over renders (2,000; seed 20261239).
    - On the ideal observer it is 0.12 on WC and 0.07 on EA. People's is 0.54 and 0.51.
  - **How the paper uses them.** The paper says a tied copy's lean comes from the base model and training only where (a) is above 0 with its interval excluding 0. Otherwise it says the lean matches what the configurations alone produce.
- **E35 loader correction** (`research/scripts/icml_e35_second_base.py`, `analyse` only).
  - E35's `prototypes` step runs E28's, which writes all four copies' prototype cells into E35's E28 folder. E30 reads the human and seed2 copies' prototypes through E27's path, so it would have found none.
  - For E35's analysis, E27's prototype path is pointed at E28's. E36's analysis does the same on Gemma 4 E2B.
  - Nothing that runs on the cluster changes.

## 2026-12-26 (written from 03:30 UTC, before any model below was run on any image): Exploratory E38, a second test bed: shape and texture in ImageNet classifiers

- **Why.** The panel review's main objection to the paper is that its headline is built into the design: the copies were trained to use one cue, then shown not to differ where the cues agree. E38 asks the same question where nothing is built in. The models are public ImageNet classifiers whose cue use other people measured (Geirhos et al. 2019, shape bias on cue-conflict images). The human data are model-vs-human's (Geirhos et al. 2021). It also shows that the claim is not specific to faces.
- **Question.** On images where shape and texture name the same object, do behavioural metrics against people rank classifiers by how human-like their cue use is? How many cue-conflict images does that take?
- **Data.**
  - model-vs-human's release v0.1 archives and its human trials, from its repository (MIT code; image licences as its overview lists them):
    - colour: 1,280 natural images in colour or greyscale, 4 observers; shape and texture agree;
    - cue-conflict: 1,280 images with the shape of one object and the texture of another, 10 observers. In 80 of them the two name the same category; these are left out of shape bias, as the benchmark does;
    - edge and silhouette: 160 images each, 10 observers; texture removed.
  - Every observer of a set saw the same images. A human trial is paired with its image by the image's identifier in the file name.
  - Images and trials are kept in `results/icml_e38/` (git-ignored). Their sha256s are committed in `research/reproduction/icml_e38_inputs.json`.
- **Models.** Inference only, public weights:
  - `resnet50_IN` (torchvision IMAGENET1K_V1);
  - `resnet50_SIN`, `resnet50_SIN_IN` and `resnet50_SIN_IN_IN` (Geirhos et al. 2019: trained on Stylized-ImageNet; on Stylized and plain ImageNet; the latter fine-tuned on ImageNet);
  - `alexnet_IN` (torchvision) and `alexnet_SIN` (Geirhos et al. 2019);
  - `resnet101_IN` and `vit_b_16` (torchvision IMAGENET1K_V1).
  - Preprocessing: RGB, ImageNet normalisation, at the images' own 224 by 224 pixels.
  - 16-class decision: the benchmark's mapping, the mean softmax probability over each category's ImageNet classes, then argmax. Its index lists are copied into `research/reproduction/icml_e38_categories.json` with attribution.
  - Checkpoint sha256s are recorded with the answers.
- **Cue use (the independent measure).** Shape bias on cue-conflict, for each model and for the pooled observers: shape answers / (shape + texture answers), over images where the two differ.
- **Metrics against people.** For each image, the share of its observers who:
  - give the model's answer (**answer agreement**);
  - are right or wrong as the model is (**observed consistency**);
  - from these, **error consistency**: (observed − expected) / (1 − expected), with expected = p_m p_h + (1 − p_m)(1 − p_h), from the model's and the observers' mean accuracy on the images;
  - and the **accuracy difference**, |p_m − p_h|.
  - Correct means the category the benchmark scores: the shape's on cue-conflict.
  - Each metric is a mean over images, so a set can be split or mixed. (The benchmark averages error consistency per observer; that version is reported beside the main one for Reading 1.)
- **Readings (fixed now).**
  - **Reading 1, pairs.**
    - Pairs: resnet50_SIN against resnet50_IN, and alexnet_SIN against alexnet_IN.
    - Sets: colour; edge and silhouette pooled; cue-conflict.
    - The difference is Δ = metric(SIN) − metric(IN), with the accuracy difference's sign flipped, so a positive Δ means the SIN copy is closer to people.
    - The intervals come from 2,000 draws that resample images, the same draws for both models (seed 20261240).
    - The metric ranks the pair as shape bias does if Δ exceeds the margin (0.05 for answer agreement and observed consistency, 0.10 for error consistency and the accuracy difference, as in E30) with its interval above 0. It ranks the pair the other way if Δ is below minus the margin with its interval below 0. Otherwise it does not rank the pair.
    - The same difference for resnet50_SIN_IN_IN against resnet50_IN, two copies with similar shape bias in Geirhos et al., is reported as the size of a difference between copies with the same cue use.
    - **Prediction, recorded before any model is run:**
      - on colour, where the cues agree and $\lambda_{\min} = 0$, no metric ranks either pair as shape bias does;
      - on cue-conflict, answer agreement, observed consistency and error consistency rank both pairs as shape bias does;
      - on edge and silhouette, where texture is removed (a one-cue ablation, which Proposition 1's positivity allows), they do too.
  - **Reading 2, the sweep.**
    - Subsets: the colour images plus k cue-conflict images on which shape and texture differ, for k = 0, 10, 20, 40, 80, 160, 320, 640 and all 1,200. There are 200 subsets per k (one for k = 0 and for all), drawn without replacement with seed 20261241.
    - For each subset:
      - $\lambda_{\min}$ of the 2 by 2 correlation between "the shape names category c" and "the texture names category c", pooled over images and the 16 categories (texture names the image's category on colour images);
      - for each pair, whether each metric ranks it as shape bias does, or the other way, by Reading 1's rule, with 500 draws per subset seeded from the subset's index.
    - Readings, descriptive:
      - the share of subsets ranking each way, by k and by $\lambda_{\min}$;
      - the smallest k at which at least half rank each pair as shape bias does.
  - **Reading 3, across models (descriptive).** On each set, Spearman's correlation across the eight models between shape bias and each metric against people.
- **Not done.** No other model, dataset, metric, margin or mapping. No training or tuning. Nothing is chosen after seeing an output. The script is committed before any model is run, and it implements only the readings above.

## 2026-12-26 (written from 04:30 UTC, before any of the 13 further datasets below was downloaded or any model was run on them): Exploratory E39, model-vs-human's own benchmark aggregate

- **Why.** The paper's Discussion says that benchmarks which average over many natural items and few cue-conflict items inherit E38's result, citing model-vs-human (Geirhos et al. 2021). Reading its code (`modelvshuman/constants.py`, `modelvshuman/plotting/plot.py`, read and not run) shows the claim is not checked. The benchmark averages over 17 datasets with equal weight:
  - 12 "noise generalisation" sets of natural images that were distorted;
  - edge, silhouette, cue-conflict, sketch and stylized.
  The last five change or remove texture, so they are 5 of 17 by weight. E38's sweep needed cue-conflict images to be a third to a half of a set. Whether the benchmark's own aggregate ranks the Stylized-ImageNet networks by shape bias is therefore an open question. E39 answers it, so that the Discussion either rests on a result or is corrected.
- **Data.**
  - The 13 model-vs-human release v0.1 archives that E38 did not use: contrast, high-pass, low-pass, phase-scrambling, power-equalisation, false-colour, rotation, eidolonI, eidolonII, eidolonIII, uniform-noise, sketch and stylized.
  - Their human trials, from the same checkout (commit 79ed7cd1).
  - E38's four sets, as E38 prepared them.
  - Kept in `results/icml_e38/` (git-ignored). Their sha256s are committed in `research/reproduction/icml_e39_inputs.json`.
  - A human trial is paired with the image the networks score by its file name without the trial number, set code and observer, as E38 did for colour (for sketch and stylized, the last part of the name, as E38 did for cue-conflict). `prepare` checks that every trial finds exactly one image, and stops otherwise.
- **Models.** E38's eight networks, with E38's weights, inference and 16-class mapping, run on the 13 further sets.
- **Metrics: the benchmark's own.**
  - For each network, human observer, dataset and condition, on that observer's trials of that condition:
    - observed consistency;
    - error consistency (Cohen's kappa, 1 when observed consistency is 1);
    - the accuracy difference. The benchmark squares it; the absolute value is used for the rule, as in E38, and the squared value is reported beside it.
  - Also our answer agreement: the share of the observer's trials on which the network gives the observer's answer.
  - Each is averaged over conditions, then observers, then datasets. The benchmark's exclusions apply: the conditions in `EXCLUDE_CONDITIONS`, such as colour's "cr", 100% contrast and 0-degree rotation.
  - Shape bias is E38's (`icml_e38_shape_texture.json`).
- **Readings (fixed now).**
  - **Reading 1, the benchmark aggregate over its 17 datasets.**
    - For each pair (resnet50_SIN against resnet50_IN; alexnet_SIN against alexnet_IN), Δ = SIN minus IN on each metric, signed so that a positive value means the SIN network is closer to people.
    - The intervals come from 2,000 draws (seed 20261242) that resample images within each dataset, the same draws for both networks. An image is the file the network scored; all its trials go with it.
    - The rule and margins are E38's: 0.05 for answer agreement and observed consistency, 0.10 for error consistency and the absolute accuracy difference.
    - The reference pair (resnet50_SIN_IN_IN against resnet50_IN) is reported as the size of a difference between networks with similar shape bias.
    - **Prediction, recorded before any model is run on the 13 sets:**
      - error consistency does not rank either pair as shape bias does on the 17-set aggregate (in E38 it reached its margin in one of four cases, even on sets that separate the cues);
      - on the five sets that change or remove texture, answer agreement and observed consistency rank both pairs as shape bias does.
      - No prediction is made for the other metrics on the aggregate, or for any metric on the 12 distortion sets alone. Distortions degrade texture information, so they may act as partial dissociations, and we do not know by how much.
  - **Reading 2, by group and by dataset (descriptive).**
    - The same differences, by the same rule, on the 12 distortion sets alone and on the five texture-changing sets alone.
    - Δ for every dataset, with its interval.
  - **Reading 3, across the eight networks (descriptive).** Spearman's correlation between shape bias and each aggregate metric, on all 17, the 12 and the 5.
- **Not done.**
  - No other model, metric, margin, weighting or exclusion.
  - The benchmark's code is not run; its rules are re-implemented from the reading above.
  - Nothing is chosen after seeing an output.
  - The script and its tests are committed before any network is run on the 13 further sets.

## 2026-12-26 (written from 04:45 UTC, before any of the data below was downloaded): Exploratory E40, a third test bed in which cue use differs without design: 100 BERT fine-tuning seeds, the lexical-overlap heuristic, and people's labels on natural NLI items

- **Why.** An independent panel re-review (04:25 PDF) judged that E38 does not show the claim "where nothing is built into the design".
  - E38's natural-image null holds by its coding.
  - E38's "other way" ranking follows accuracy.
  - Its cue-conflict correlation holds by construction.
  - The panel ranked first a test in which cue use differs between models without anyone designing it: the 100 BERT-base runs of McCoy, Min and Linzen (2020), fine-tuned on MNLI from one pretrained model with different seeds. They reach nearly the same MNLI accuracy, but their reliance on the lexical-overlap heuristic, measured on HANS (McCoy, Pavlick and Linzen 2019), varies widely.
  - People's labels on the natural items are public: MNLI's five annotators per item, and ChaosNLI's 100 per item on 1,599 of them.
  - Nothing here is trained by us, and no seed was chosen by anyone for its cue use.
- **Data (public; kept in `results/icml_e40/`, git-ignored; sha256s committed in `research/reproduction/icml_e40_inputs.json`):**
  - from github.com/tommccoy1/hans (MIT licence), at a commit recorded at download:
    - `berts_of_a_feather/all_mnli_development_set_predictions.txt` (each run's label on each of the 9,815 MNLI matched development items);
    - `all_hans_predictions.txt` (each run's label on each of the 30,000 HANS items);
    - `mnli_development_set_number_of_correct_responses.txt` (the items' text and gold labels, to check the pairing);
    - `berts_of_a_feather_accuracies_by_run.csv` (to check our HANS accuracies against theirs);
    - `heuristics_evaluation_set.txt` (HANS labels, heuristic and subcase);
  - MultiNLI 1.0 (`multinli_1.0.zip` from NYU): the development-matched file, for each item's five annotator labels and pair ID;
  - ChaosNLI's MNLI-matched file (`raw/chaosNLI_mnli_m.jsonl`, CC BY-NC 4.0), from the community mirror the ChaosNLI repository now points to (huggingface.co/datasets/earino/chaosnli). Checked against MultiNLI: each item's five old labels must equal MultiNLI's annotator labels for its pair ID. If not, ChaosNLI is not used.
  - Pairing: McCoy et al.'s line i is development item i. `prepare` checks that their text and gold label equal MultiNLI's item i, and stops otherwise.
- **Cue.**
  - Lexical overlap o = the share of the hypothesis's word tokens that occur among the premise's. Tokens are lower-cased runs of letters, digits and apostrophes.
  - The heuristic's cue is full overlap, o = 1, as HANS defines it.
  - On natural items the cue and people's label come apart where o = 1 and the gold (majority) label is not entailment. These are the **dissociating** items; the rest are co-occurring.
  - λmin is reported for the 2 by 2 correlation of (o = 1, gold = entailment) on each item set used, as E37 and E38 do.
- **Cue use (independent).**
  - Each run's HANS accuracy on the 15,000 non-entailed items, h. A higher h means less reliance on the heuristic.
  - Also the lexical-overlap subset alone, described.
  - Checked against McCoy et al.'s table to within 0.001.
- **Metrics against people** (E38's definitions, per item, from shares of annotators; correct means the gold label):
  - answer agreement;
  - observed consistency;
  - error consistency (from mean accuracies);
  - the accuracy difference |acc(run) − acc(people)|.
  - Computed on the 9,815 items with five annotators, and on ChaosNLI's 1,599 with 100 annotators and its majority label as gold.
- **Readings (fixed now).**
  - **Reading 1, all natural items.** Across the 100 runs, Spearman's ρ between h and each metric, signed so that positive means runs relying less on the heuristic are closer to people. The 95% intervals come from 2,000 draws (seed 20261244) that resample runs and items together. This is done on the 9,815 items and on ChaosNLI's 1,599.
  - **Reading 2, split by dissociation.** The same, separately, on the dissociating items alone and on the co-occurring items alone.
    - **Prediction, recorded before any data are downloaded:**
      - (a) on the co-occurring items alone, no metric's ρ has an interval excluding zero;
      - (b) on the dissociating items alone, answer agreement and observed consistency have ρ > 0 with the interval above zero;
      - (c) on all items, each metric's ρ is closer to zero than on the dissociating items alone.
    - The prediction is for the 9,815 items. ChaosNLI is reported beside them as a replication with 100 annotators per item, without a separate prediction, because it may hold few dissociating items.
  - **Reading 3, the sweep (descriptive).**
    - Subsets: the co-occurring items plus k dissociating items, for k = 0, 5, 10, 20, 40, 80 and all; 200 subsets per k, without replacement (seed 20261245).
    - For each subset: its λmin; each metric's ρ with h; and whether the interval is above zero (500 draws per subset, seeded from the subset's index).
    - Reported: the share of subsets with the interval above zero, by k, beside the k at which a formula from the co-occurring and dissociating items' mean per-run spread predicts detection. The formula is derived in the paper before this reading is computed, and stated in the decision log when it is.
  - **Described.** The range of h and of MNLI accuracy across runs, and the number of dissociating items in each set.
- **Not done.**
  - No model is run or trained; only the released predictions are used.
  - No other heuristic, cue definition, metric or item set is used.
  - Nothing is chosen after seeing an output.
  - The script and its tests are committed before any data are downloaded.

## 2026-12-26 (written from 04:56 UTC, while E40's analysis runs and before its output exists): the detection formula for E40 Reading 3, and for E37 and E38

- **Margin rule (pairs; E37, E38 and E30-style comparisons).**
  - Take a metric that is a mean over items. Let a set have n co-occurring items, with mean per-item difference d_co between two systems, and k dissociating items, with mean per-item difference d_dis.
  - The set's difference is Δ(k) = (n d_co + k d_dis) / (n + k).
  - Ignoring the interval, it reaches a margin m when k ≥ k* = n (m − d_co) / (d_dis − m), if d_dis > m > d_co.
  - Equivalently, the dissociating share must reach π* = (m − d_co) / (d_dis − d_co).
  - In E37, for the ideal observers, d_co = 0, d_dis = 1, n = 76 and m = 0.05, so k* = 4.
- **Correlation across runs (E40 Reading 3).**
  - Let:
    - s_co be the across-run SD of each run's metric on the n co-occurring items;
    - s_dis be the across-run SD of each run's mean metric on all K dissociating items;
    - c be the across-run Pearson correlation between that dissociating mean and h.
  - Assume co-occurring deviations are uncorrelated with h. A subset with k dissociating items then has an across-run correlation with h of about ρ(k) = k c s_dis / sqrt(n² s_co² + k² s_dis²).
  - Detection is predicted when ρ(k) ≥ 1.96 / sqrt(99) = 0.197 (100 runs).
  - The predicted k* solves ρ(k*) = 0.197. This uses s_dis from all K items and so understates noise at small k: the prediction is first-order.
  - s_co, s_dis and c are computed from the pinned summary's inputs. The comparison is reported beside Reading 3's shares, whatever it shows.

## 2026-12-26 (written from 04:59 UTC, after E40's output was read): E40 post hoc follow-ups, labelled post hoc wherever they are reported (decisions table row 145)

E40's summary (`research/reproduction/icml_e40_nli_seeds.json`, sha256 7dc9cd3b...) has been read, and all three of its recorded predictions failed.
- On the 9,788 co-occurring MNLI items, three metrics track h (each run's HANS non-entailed accuracy) at Spearman's rho of about 0.33, with intervals excluding zero:
  - answer agreement;
  - observed consistency;
  - closeness in accuracy.
- Error consistency does not track h: rho 0.06, with an interval including zero.
- On the 27 dissociating items, no metric's interval excludes zero.
- On ChaosNLI's 1,599 items, nothing does.

These follow-ups were chosen after the output was seen. None of them will be called a test of a prediction.

1. **The accuracy channel.** On the co-occurring items, compute:
   - Spearman's rho across runs between h and each run's accuracy against the gold label;
   - the partial Spearman correlation of h with answer agreement, observed consistency and error consistency, controlling for that accuracy. This is the rank-based partial correlation, (r_xy − r_xz r_yz) / sqrt((1 − r_xz²)(1 − r_yz²)) on ranks.

   Resampling is as in E40: items and runs, 2000 draws, seed 20261246. If the partial interval includes zero for answer agreement and observed consistency, the co-occurring correlation is reported as running through accuracy. Otherwise it is reported as not explained by accuracy.
2. **The threshold.** Reading 2 is repeated with the dissociating definition relaxed to overlap ≥ 0.9 and to overlap ≥ 0.8, with the gold label not entailment; the remaining items count as co-occurring. This is reported beside the registered full-overlap result, as a sensitivity analysis.
3. **Whether natural items carry the signal.**
   - Read-out: each run's rate of answering entailment on gold-non-entailed MNLI items with overlap ≥ 0.8. This reads cue use off natural items, using the cue's definition.
   - Test: correlate that rate with h, using the same resampling.
   - Purpose: it shows whether natural items hold information about cue use that the agreement metrics do not extract.
4. **The detection formula of the 04:56 UTC entry, as stated there.**
   - For each metric: s_co, s_dis and c, then the predicted rho(k) at k = 5, 10, 20 and 27, and k*.
   - It is reported beside Reading 3's shares.
   - The formula assumes co-occurring deviations are uncorrelated with h, and Reading 2 shows they are not. That failure is reported with the numbers.

Script: `research/scripts/icml_e40_posthoc.py`, committed before it runs. Output: `research/reproduction/icml_e40_posthoc.json`, pinned in `scripts/reproduce.py`.

## 2026-12-26 (written from 05:04 UTC, after E40 and its post hoc follow-ups were read, before any E41 model is downloaded or run): Exploratory E41, E38 at scale (decisions table row 146)

**Why.**
- E38 compared eight networks, and its across-model reading (Reading 3) was descriptive.
- E40 then found that across 100 BERT seeds, metrics against people on natural items tracked cue use only as far as accuracy did. That result was post hoc.
- E41 asks the same question in object recognition with many networks. It is shaped by E40's result, and it says so.

**Models.**
- E38's eight networks, whose answers already exist (their four image sets only).
- 42 further public torchvision ImageNet classifiers, all scored at 224 x 224 on the same images with ImageNet normalisation, as in E38. They span:
  - classic CNNs;
  - torchvision's newer training recipe (V2 weights) for five architectures;
  - ConvNeXt, Swin, MaxViT and ViT-B/32;
  - three networks pre-trained on Instagram hashtags with a linear ImageNet head (SWAG linear).
- The list is fixed in the script before any model is downloaded. A network that fails to load or run is reported and left out; none is replaced.

**Images and cue use.**
- E38's four model-vs-human sets: colour (natural, 1,280 images, 4 observers), cue-conflict, edge and silhouette.
- Cue use is shape bias on cue-conflict images, as in E38.

**Readings** (across all networks; 2,000 draws resampling networks and, within each set, images; seed 20261247; shape bias is recomputed in each draw from the resampled cue-conflict images):
1. Spearman's rho between shape bias and each metric's closeness to people on colour images: answer agreement, observed consistency, error consistency and closeness in accuracy. The rho between shape bias and colour accuracy is also reported.
2. The partial Spearman correlation of shape bias with answer agreement, observed consistency and error consistency on colour images, controlling for colour accuracy.
3. Edge and silhouette images (texture removed): rho between shape bias and each metric.
4. Cue-conflict images: rho with each metric, reported descriptively and labelled "by construction". The label is the shape category, so accuracy and agreement there count shape answers.

The benchmark's per-observer error consistency is also reported for each set.

**Predictions** (recorded now; reported whatever happens):
- (a) Reading 2: no metric's partial rho on colour images excludes zero.
- (b) Reading 1: error consistency's rho on colour images does not exclude zero.
- (c) Reading 3: answer agreement's rho on edge and silhouette images is above zero.

No prediction is made for answer agreement's raw rho on colour images, or for colour accuracy.

**Code and storage.**
- Script: `research/scripts/icml_e41_many_classifiers.py`, with tests, committed before any model is downloaded.
- Weights go to a git-ignored folder, and each checkpoint is deleted after its run, with its sha256 recorded.
- Output: `research/reproduction/icml_e41_many_classifiers.json`, pinned in `scripts/reproduce.py`.

## 2026-12-26 (written from 05:08 UTC): where the detection formula of the 04:56 UTC entry is computed (decisions table row 147)

The formula's comparisons are computed by a new script, `research/scripts/icml_detection_count.py`, committed before it runs. Its output is `research/reproduction/icml_detection_count.json`, pinned in `scripts/reproduce.py`. The script covers three analyses:
- **E37.** The E37 ideal observers: n = 76 co-occurring crops, d_co = 0 and d_dis = 1 for the agreement gap, margin 0.05.
- **E38.** Both stylised pairs:
  - d_co and d_dis are mean per-image differences in answer agreement and in observed consistency, on the 1,280 colour images and on the 1,200 cue-conflict images whose shape and texture differ;
  - both margins are 0.05;
  - k* and the dissociating share pi* are compared with the grid points of E38's Reading 2 between which the share of subsets first reaches 0.5.
- **E40.** The correlation form, read from the post hoc output.

E38's sweep and E37's output were seen before the formula was written. For means over items, the formula is an identity in expectation, so agreement with the sweeps is expected. It is reported as a way to plan a test set's number of dissociating items from two pilot differences, not as a test. Error consistency and closeness in accuracy are not means over items, so the formula is not applied to them.

## 2026-12-26 (written from 05:20 UTC, before any E36 cell exists; CSD3 at 05:18 UTC showed e36_smoke and every E36 job still pending): E36 addition (c), disjoint halves for the randomised arm (decisions table row 148)

**Why.**
- The 04:25 re-review found E36's randomised arm circular. Reading 1 classes each tied copy by its AU12 and AU06 effects on the half-B avatar renders. Reading 3's randomised metrics then attribute the copy using effect matrices fitted to those same responses.
- A copy classed AU12-led is therefore likely to be attributed to the AU12 copy by construction.

**Addition (c)** (descriptive; Readings 1 to 4 are unchanged and still reported).
- **The split.** Half B's configurations are split by a fixed hash of (dataset, configuration): B1 when sha256("e36-split|dataset|cfg") is even, B2 otherwise.
- **Reading 1 on B1.** Each copy's class comes from B1's configurations only, with draws seeded 20261248.
- **Reading 3's randomised arm on B2.** It uses B2's renders only, with draws seeded 20261249.
- **Prototypes and natural crops.** Their deltas are unchanged; they are rescored against the B1 classes.
- **Counts.** Correct, wrong and undecided counts are reported for (c) beside the registered ones.

**How the paper uses it.** The paper's statement about whether randomised actions attribute the tied copies correctly uses (c). The registered version is reported beside it, labelled as scored on the same renders that set the class.

**Code.** The code is in `research/scripts/icml_e36_analyse.py`, committed with a test before any E36 cell exists. The registered readings' random streams are untouched, because (c) runs after them with its own generators.

## 2026-12-26 (written from 05:49 UTC, before E41's analysis has run and before E39's analysis has run; E39 has answers for four of its eight networks and E41 for three of its 42): robustness additions to E41 and a third E39 prediction (decisions table row 149)

**Why.** The 05:35 independent review (scratchpad `review_0535.md`, not committed) asked for these before either output is read: E41's null predictions need equivalence bounds and must not hinge on the four Stylized-ImageNet networks or on training data, and E39 needs a direction that follows from the theory for the 12 distortion sets.

**E41 additions** (descriptive; the three registered predictions and their test are unchanged):
- **Subsets.** Readings 1 and 2 (colour images, raw and given accuracy) and Reading 3 (edge and silhouette) recomputed (i) without the four networks trained on Stylized-ImageNet (alexnet_SIN, resnet50_SIN, resnet50_SIN_IN, resnet50_SIN_IN_IN) and (ii) also without the three SWAG networks pretrained on Instagram images (vit_b_16_swag_linear, regnet_y_16gf_swag_linear, regnet_y_32gf_swag_linear), so only ImageNet-1k training remains. Same bootstrap scheme, its own generator seeded 20261250.
- **Equivalence.** Smallest correlation of interest |rho| = 0.3. A correlation is reported as equivalent to zero when its 90% bootstrap interval lies inside (-0.3, 0.3), two one-sided tests at 5%. Reported for every colour correlation on the full set and both subsets.
- **Leave one family out.** Families by architecture (alexnet, vgg, resnet, wide_resnet, resnext, densenet, googlenet, squeezenet, shufflenet, mobilenet, mnasnet, efficientnet, regnet, convnext, swin, maxvit, vit). For each family left out, the point raw and partial rho of answer agreement with shape bias on colour images; the minimum and maximum are reported.

**E39 prediction (c)**, from the accuracy channel (Sec. 3 of the paper: answer agreement is within people's error rate of accuracy): on the 12 distortion sets, where shape and texture are both degraded together, answer agreement ranks a stylised pair the way accuracy does. Test: the sign of the stylised-minus-ImageNet difference in answer agreement equals the sign of the difference in the network's accuracy in at least 20 of the 24 cells (12 sets by two pairs) and in both pairs' distortion_12 aggregates. Reported beside the two registered predictions in `prediction_held`.

**Code.** `research/scripts/icml_e41_many_classifiers.py` and `research/scripts/icml_e39_benchmark.py`, committed with tests before either analysis runs.

## 2026-12-26 (written from 05:51 UTC, after E40's output and its first post hoc output were read): second E40 post hoc set (decisions table row 150)

**Why.** The 05:35 independent review found the language arm's "only through accuracy" reading weak in three ways:
- answer agreement against five annotators, whose majority is the gold label, may be nearly accuracy, so partialling accuracy out may test little;
- the "co-occurring" set still holds the 295 non-entailed items with overlap at least 0.8 that are not fully overlapping;
- the null on the 27 dissociating items may be uninformative rather than evidence.

All of the following are post hoc and are labelled so wherever reported. New script `research/scripts/icml_e40_posthoc2.py`, seed 20261253, same bootstrap as E40 (runs and items resampled, 2,000 draws).

1. **Coupling.** On the co-occurring items, Spearman's rho across runs between each run's accuracy against gold and its answer agreement, observed consistency and error consistency.
2. **Strict co-occurring set.** Every item with overlap at least 0.8 and a gold label other than entailment removed (the 322). E40's Reading 1 correlations with h, and the partial correlations given accuracy, on what remains.
3. **By overlap bin.** Items split by overlap quintile (over all items) and by gold entailed or not: in each of the 10 bins, the number of items and rho of h with answer agreement and with accuracy.
4. **Equivalence.** Smallest correlation of interest |rho| = 0.3 (as for E41, row 149). For the partial correlations and error consistency on the co-occurring and strict sets, whether the 90% bootstrap interval lies inside (-0.3, 0.3).
5. **Reliability of the dissociating items.** For the 27 items and for the 322: split-half reliability, across runs, of each run's mean answer agreement (200 random splits of the items, Spearman-Brown corrected, median reported). Its square root bounds the correlation with h that those items could show.

## 2026-12-26 (written from 05:51 UTC, before E41's answers are complete and before any of this has run): exploratory E42, the count on held-out items and with texture-free images (decisions table row 151)

**Why.** The review found the count untested: it was written after the sweeps were seen, and on the same items it is an identity in expectation. It also found E38's mixing sweep near circular, because on cue-conflict images the correct answer is the shape.

**Pairs.** (i) E38's two stylised pairs. (ii) Every pair of E41's networks whose shape bias differs by at least 0.2, the more shape-biased network first. Metrics: answer agreement and observed consistency, margin 0.05 (E38's). Co-occurring items: the 1,280 colour images. Dissociating items: (A) the 1,200 cue-conflict images whose shape and texture differ; (B) the 320 edge and silhouette images, on which correctness does not encode the shape-texture choice.

**(a) Texture-free sweep (E38's pairs).** E38's subset rule and ranking rule (margin, bootstrap interval excluding zero) with colour images plus k of the 320 edge and silhouette images, k in 0, 10, 20, 40, 80, 160, 320; 200 subsets per k, 500 draws; seed 20261251. k* from the full sets' mean differences is reported beside it, labelled as an identity in expectation.

**(b) Pilot and held-out.** 100 random splits (seed 20261252) of each image pool into a 20% pilot and an 80% held-out part. In each split, for each pair, metric and dissociating type: the share pi* from the pilot's mean differences and from the held-out part's. pi* is 0 when d_co >= m and does not exist when d_dis <= m. Reported: how often pilot and held-out agree on whether pi* exists; where both exist, the median |log(pi*_pilot / pi*_held-out)| and the share within a factor of 2.

**Prediction (recorded now).** For E38's two pairs with cue-conflict images, pi* from the pilot is within a factor of 2 of the held-out pi* in at least 80% of splits, for both metrics. For E41's pairs, no prediction; the distribution is reported.

**Code.** `research/scripts/icml_e42_count_heldout.py`, committed with a test before it runs. Output `research/reproduction/icml_e42_count_heldout.json`, pinned in `scripts/reproduce.py`.

## 2026-12-26 (written from 05:57 UTC, before any cell of the AU12 or AU6 copies exists; CSD3 at 05:32 UTC showed every e28 smile12 and smile6 job pending): exploratory E43, the dissociation sweep in distribution on the copies' held-out renders (decisions table row 152)

**Why.** The 05:35 review noted that the copies are trained on avatar renders but their natural-face metrics are scored on video crops, so a natural-face failure could be a transfer failure rather than co-occurrence. Held-out avatar configurations come from the training distribution and contain both kinds of item.

**Items.** The half-B (held-out) configurations of the basic-emotion avatar datasets that E30 scores, classed by the presence coding E36 uses: tied (AU6 and AU12 both present or both absent) or dissociating (exactly one present).

**Pairs and reference.** AU12 copy against AU6 copy (E28 smile12 and smile6 on Qwen3-VL-4B; E35's on Gemma 4 E2B if they exist), judged against the two copies trained on people's answers (E26 human seeds 0 and 1), as in E30.

**Metric.** Answer agreement with the held-out observers: on each configuration, each copy's probability (averaged over identities and option rotations) of the response that configuration's observer gave. A subset tells the pair apart when the pair's difference exceeds the reference pair's by E30's agreement margin with a 95% bootstrap interval (configurations resampled) above zero.

**Readings.**
1. Sweep: every tied configuration plus k dissociating ones, k on a grid from 0 to all, 200 subsets per k; the share of subsets that tell the pair apart.
2. Count: k* and pi* from a random 20% pilot of configurations (100 splits), against the sweep's first k with share at least 0.5 on the other 80%.
3. Rule transfer on natural crops (E28's natural cells): each copy's mean probability of Happy on the AU12-only and AU6-only crops among the 17 dissociating crops, and on the 43 AU17 crops.

**Predictions** (recorded now; the same code runs first on E34's ideal observers, whose output is reported as the prediction): (a) with k = 0 the share is below 0.5; (b) the share reaches 0.5 at a k no more than twice the pilot k*, in at least 80% of splits.

**Code.** `research/scripts/icml_e43_sweep_renders.py`, committed with a test before any AU12 or AU6 cell exists. Output `research/reproduction/icml_e43_sweep_renders.json`.

## 2026-12-26 (written from 06:28 UTC, before E41's output exists): E41 coupling of agreement with accuracy, descriptive (decisions table row 153)

**Why.** E40's second post hoc set found answer agreement and accuracy correlated at 0.94 across BERT seeds. The same coupling across 50 ImageNet classifiers says how far agreement-based rankings on model-vs-human re-rank networks by accuracy.

**What.** From E41's per-network values (no new inference): Spearman's rho across networks between each network's accuracy and its answer agreement, observed consistency and error consistency with people, on colour images and on edge and silhouette images; 95% intervals from 2,000 draws resampling networks (seed 20261256). Descriptive; no prediction. Script `research/scripts/icml_e41_coupling.py`, committed before it runs; output `research/reproduction/icml_e41_coupling.json`.

## 2026-12-26 (written from 06:35 UTC, before any E44 inference): exploratory E44, classifiers whose cue use is fixed by their input (decisions table row 154)

**Why.** The 05:35 review's main objection: in objects and language, cue use is measured by the same dissociating-item tests (shape bias, HANS) that the paper then shows to be better, so "only dissociating items reveal cue use" is partly true by definition. E44 fixes cue use by construction instead. Each system is a pretrained classifier that sees only a restricted version of every image, so what it cannot use is known without any measurement.

**Systems.** For each network f, three systems on 224 x 224 model-vs-human images, restricted in [0, 1] pixel space before ImageNet normalisation:
- *Blur system* B: f applied to the image after a Gaussian blur with standard deviation sigma pixels (torchvision `gaussian_blur`, kernel 2 ceil(3 sigma) + 1, reflect padding). It cannot use detail finer than about sigma.
- *Tile system* T: f applied to the image cut into a 4 x 4 grid of 56 x 56 tiles and permuted, one random permutation per image (seed 20261258 and the image key). It cannot use any arrangement coarser than a tile, so it cannot use the object's global shape.
- *Second tile system* T2: the same, with seed 20261259. T and T2 have the same cue use; they are the reference pair.

**Accuracy matching.** sigma is chosen per network on a pilot of 20% of the 1,280 colour images (seed 20261257): sigma runs up through {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20} and stops at the first value whose 16-way pilot accuracy is below T's; of that value and the one before it, the one closer to T's pilot accuracy is used (the smaller on a tie; 20 if none falls below). Every test below uses the other 80% (1,024 images), so accuracy cannot separate B from T there except by chance.

**Networks.** E38's eight, then 16 of E41's, in this order, fixed now: resnet18, resnet34, densenet121, googlenet, squeezenet1_1, shufflenet_v2_x1_0, mobilenet_v2, mobilenet_v3_large, mnasnet1_0, efficientnet_b0, regnet_x_1_6gf, regnet_y_1_6gf, resnet50_v2, convnext_tiny, swin_t, vit_b_32. A network that fails to load is reported and left out, never replaced.

**Image sets.** Held-out colour images (natural: shape and texture name the same category); cue-conflict images whose shape and texture differ (dissociating); edge and silhouette images (texture removed; secondary, B and T only, so the reference is checked on the first two sets). People: model-vs-human's trials, as in E38.

**Analysis.** For every network and set, E38's metrics against people (answer agreement, observed consistency, error consistency, accuracy difference) for B, T and T2, and E38's Reading 1 rule (difference beyond E38's margins, 95% interval from 2,000 image draws excluding zero; seed 20261260) for the pair (B, T), with B as the system expected closer to people (people's shape bias is 0.96), and for the reference (T, T2). Across networks: the share of networks in which each metric ranks the pair as expected, ranks it the other way, or does not separate it, with 95% intervals resampling networks (2,000 draws, seed 20261261); the median difference. Shape bias of B and T on cue-conflict images is the manipulation check.

**Predictions, written before any output.**
- (a) Manipulation check: B's shape bias exceeds T's in at least 90% of networks, and held-out colour accuracies of B and T differ by at most 0.05 in at least 90% of networks.
- (b) On held-out colour images, answer agreement, observed consistency and error consistency each rank the pair as expected in fewer than half of the networks.
- (c) On cue-conflict images, answer agreement and observed consistency each rank the pair as expected in at least 90% of the networks.
- (d) The reference (T, T2) is ranked either way, by any metric on held-out colour or cue-conflict images, in at most 10% of the networks.

**Code.** `research/scripts/icml_e44_restricted_input.py`, committed with a test before it runs. Per-network answers in the git-ignored `results/icml_e44`; output `research/reproduction/icml_e44_restricted_input.json`.

## 2026-12-26 (written from 08:24 UTC, before E44's output exists): E44 addition, the detection count planned on a pilot (decisions table row 155)

**Why.** The count (paper eq. 2) holds by construction on the items it is estimated from; E42 checks it on held-out images for pairs whose cue use is measured. E44's pairs have cue use fixed by their input, so the same check there tests the count as a planning tool where nothing about cue use is estimated.

**What.** For each E44 network, the per-image differences (blur system minus tile system) in answer agreement and observed consistency with people, on the 1,024 held-out colour images (co-occurring) and on the 1,200 cue-conflict images (dissociating), and, secondary, on the 320 edge and silhouette images (dissociating). E42's `heldout` function unchanged: 100 random splits of each pool into a 20% pilot and the other 80%; the planned share pi* from each part; agreement means both absent, both zero, or both positive and within a factor of 2 (seed 20261262). No new inference.

**Prediction, written before any E44 output.** For answer agreement with cue-conflict images, among networks whose full-set pi* is positive, the pilot's pi* is within a factor of 2 of the held-out pi* in at least 80% of splits in at least 80% of those networks.

**Code.** A `count_check` function added to `research/scripts/icml_e44_restricted_input.py` with a test, committed before E44's analysis runs; output in E44's summary under `count_row_155`.

## 2026-12-26 (written from 08:29 UTC, before E44's output exists): E44 inference on the Mac's GPU (implementation; decisions table row 156)

On the CPU, under other load, one ResNet-50 took over 18 minutes, so the 24 networks would take about five hours. E44's script gains an `E44_DEVICE` setting; the remaining networks run on the Mac's GPU (PyTorch MPS, float32), with the blur and the tile shuffle still computed on the CPU, and the device is recorded in each answer file. Check before switching: AlexNet (ImageNet weights) run on the GPU gave the same sigma, the same pilot accuracies and the same 7,312 answers as its CPU run (0 differences); its CPU answer file is kept. Nothing else changes.

## 2026-12-26 (written from 08:32 UTC, with 7 of E41's 42 networks scored and before its analysis): E41's remaining inference on the Mac's GPU (implementation; decisions table row 157)

As for E44 (row 156): E41's script gains an `E41_DEVICE` setting and its remaining 35 networks run on the Mac's GPU (PyTorch MPS, float32), the device recorded in each answer file. Check before switching: resnet18, already scored on the CPU, run again on the GPU gave the same answer on all 2,880 images and probabilities within 6e-6 of the CPU run's; the CPU answer files are kept. E41's analysis uses each network's answers only. Nothing else changes.

## 2026-12-26 (written from 08:43 UTC, before E44's output exists): E44 at a second operating point, an 8 x 8 tile grid (robustness; decisions table row 158)

**Why.** E44's main run fixes one restriction strength (4 x 4 tiles of 56 pixels, and the blur matched to it). A reviewer can ask whether its result depends on that choice. Smaller tiles destroy more of the object's shape while keeping local texture, and lower the tile system's accuracy, so the matched blur is stronger.

**What.** The same script with `E44_GRID=8` (64 tiles of 28 pixels; permutations of 64 from the same seeds), the same 24 networks, sigma grid, pilot, image sets, metrics, rules, predictions (a) to (d) and the row 155 count check; GPU inference as in row 156; answers in `results/icml_e44_grid8`; output `research/reproduction/icml_e44_restricted_input_grid8.json`. It runs after E41's inference, and is reported beside the main run whatever it shows; the main run (4 x 4) stays the one the paper's claims rest on.

## 2026-12-26 (written from 09:12 UTC, with E44 at 5 of 24 networks and E41 at 7 of 42, before either analysis): remaining E44 and E41 inference moved to CSD3 (implementation; decisions table row 159)

At the author's request, nothing more runs on the Mac's GPU. The remaining E44 networks (19), E41 networks (35) and the row 158 robustness run are scored on CSD3 by `slurm_jobs/icml_e44_e41.sh`, on icelake CPU nodes (float32, the device recorded in each answer file), because the GPU queue's earliest estimated start for this study's pending jobs was 05:25 UTC on 27 December, with weights fetched beforehand on the login node, and the answer files are pulled back once with their sha256. Answers already scored on the Mac (CPU or MPS) are kept. Rows 156 and 157 found the device does not change any answer on two networks; the first network scored on CSD3 that was also scored on the Mac is compared in the same way and the result recorded in the registry. Nothing else changes.

## 2026-12-26 (written from 09:40 UTC, with E44 at 5 of 24 networks, before its analysis): E44's remaining networks also scored on the Mac's CPU while the CSD3 queue waits (implementation; decisions table row 160)

The 21 icelake jobs of row 159 were still waiting on priority at 09:40 UTC with no estimated start (icelake had about 1,800 jobs pending and 85 nodes in maintenance; a request across several CPU partitions is refused for this account). So E44's remaining 19 networks are also scored on the Mac's CPU (float32; no GPU, as the author asked), one job at a time, after the E39 network now running and before E39's last two. For each network, the copy that exists first is the one the analysis uses; a network that ends up with both copies is compared answer by answer and every difference is reported in the registry, and the comparison never chooses between them. E41 and the row 158 run stay on CSD3. Nothing else changes.

## 2026-12-26 (written from 09:43 UTC, with E44 at 5 of 24 networks and no E44 metric seen): E44's rankings at other margins (exploratory, descriptive; decisions table row 161)

**Why.** E44's rule (row 154, E38's) calls a pair ranked when its difference passes a margin (0.05 for answer agreement and observed consistency, 0.10 for error consistency and accuracy) with the 95% interval on the right side of zero. The last independent review (05:35 UTC) noted that E38's error-consistency conclusions turn on that margin. The margins were set in advance and stay the ones the paper's claims and predictions (a) to (d) rest on; this addition only shows how far E44's shares depend on them.

**What.** From E44's pinned output and nothing else (each pair's stored difference and interval, which do not depend on the margin), the share of networks ranking each pair as expected and the other way, for each metric and image set, at margins 0, 0.025, 0.05, 0.075, 0.10 and 0.15, and the same for the reference pair (the two tilings) on natural and cue-conflict images, written as an appendix table by `make_e44_table.py` (`latex/tab_e44_margins.tex`). At the registered margins it must reproduce the pinned shares; a test checks the recomputation against the stored rankings. No prediction; reported whatever it shows, for the 4 x 4 run and, beside it, the row 158 run.

## 2026-12-26 (written from 09:45 UTC, with E44 at 5 of 24 networks and no E44 metric seen; no VLM copy's cells yet): Figure 1 and section order (presentation; decisions table row 162)

**Why.** E44 is the one design whose cue use is fixed by construction rather than trained or measured, and its inference finishes on CPUs before the deadline for certain; the faces copies (E26 to E30) wait on a GPU queue whose earliest estimated start is 05:25 UTC on 27 December. Deciding the paper's lead now, before any E44 metric or copy cell exists, keeps the choice independent of what either shows.

**What.** (1) Figure 1 becomes E44's figure (`make_e44_teaser.py`: what each system sees, and the share of networks in which each metric ranks the pair as expected on natural and cue-conflict images), whatever those shares are, unless E44's manipulation check, prediction (a), fails, in which case E44 is reported only in Section 4 and the appendix and the faces teaser stays Figure 1. (2) Sections reorder to: theory; objects and language (cue use fixed and measured); faces copies; Cue Effect Alignment; so the faces copies sit next to the faces method they use. (3) The faces teaser (`fig_teaser`, E28 cells) becomes a figure in the faces section if its cells exist in time, otherwise an appendix figure. No analysis, rule or prediction changes.

## 2026-12-26 (written from 10:16 UTC, with E44 at 6 of 24 networks and no E44 metric seen): E44 diagnostics, an accuracy adjustment, and an amendment to row 162 (exploratory; decisions table row 163)

**Why.** A third independent review (10:12 UTC, of the draft before E44's results) argued that most of E44 is fixed by its design: (a) is the manipulation check, (c) follows from people answering the shape on cue-conflict images, and with accuracy matched and people right on about 90% of natural images, (b) for answer agreement and observed consistency nearly follows from the accuracy bound of Section 3. Error consistency on natural images is then the one open cell. A null there has three explanations E44 as registered cannot tell apart: co-occurrence (the paper's thesis), too few human errors from too few observers, or human errors that are not organised by shape and texture at all. The review also judged the accuracy half of prediction (a) close to a coin flip, which under row 162 would demote E44 from Figure 1. All of the following is fixed now, before any E44 metric exists, and computed by a new script, `research/scripts/icml_e44_diagnostics.py`, from E44's answer files and model-vs-human's trials only (no new inference). The output is `research/reproduction/icml_e44_diagnostics.json` (suffix `_grid8` for the row 158 run). Bootstrap seed 20261263; 2,000 draws throughout.

**1. Amendment to row 162.** E44 stays Figure 1 if the shape-bias half of prediction (a) holds (the blur system's shape bias above the tile system's in at least 90% of networks), whatever the accuracy half shows. The accuracy half is reported as it comes out, and items 2 and 3 show what it changes. Only a failure of the shape-bias half returns the faces figure to Figure 1.

**2. Accuracy adjustment.** For each metric and image set, the blur-minus-tile difference is regressed across networks on the held-out natural accuracy difference (blur minus tile), by least squares. The intercept (the difference at equal accuracy) is reported with a 95% interval that resamples networks. Predictions (b) and (c) are also evaluated on the networks whose held-out accuracies differ by at most 0.05.

**3. Weak or uninformative restrictions.** Networks with sigma at most 2 pixels (weak blur) and networks where both systems' held-out natural accuracy is below 0.25 (four times chance) are flagged in the table. Predictions (b) and (c) are also evaluated without them.

**4. The reference as the yardstick for the margins (row 161).** For each metric and image set, the share of networks in which the pair's difference, in the expected direction, exceeds the absolute difference between that network's two tilings; and the median, across networks, of the pair's difference minus the reference's absolute difference, with a network-resampling interval. The registered margins and the margins table stay as they are. Where the two readings disagree, this one is stated beside the registered one, and the paper says which rule produced each number.

**5. Another network's restricted system in place of people (the main diagnostic).** For every ordered pair of different networks i and j, observer B_i (network i's blur system, whose cue use is known and which errs far more often than people) and candidates B_j and T_j (network j's two systems, matched on accuracy): the difference metric(B_j against B_i) minus metric(T_j against B_i), by E38's metrics and ranking rule with the margins of row 154 and 2,000 image draws. Likewise observer T_i, with T_j expected closer than B_j. This is done on held-out natural images and on cue-conflict images, for answer agreement, observed consistency and error consistency. Reported: the share of the 552 ordered pairs ranked as expected and the other way, for each observer kind, metric and set, and the median difference with a 95% interval that resamples networks (both i and j drawn from the resampled set). Reading, fixed now:
  - (i) If, on natural images, error consistency against another network's system ranks the pair as expected in at least half of the ordered pairs (for observer B_i, for observer T_i, or for both), while against people it does so in fewer than half of the networks, then natural images do carry the difference in cue use in the systems' errors, and people's natural-image errors do not reveal it. The paper then says so: agreement with people on natural items failed to show cue use because of the human reference (few errors, few observers, or errors not organised by cue), not because natural items cannot carry it. Item 6 says which of the two.
  - (ii) If it does so in fewer than half of the ordered pairs for both observer kinds, then even an observer with known cue use and many errors does not separate the pair on natural images. The co-occurrence reading stands for these systems.
  - (iii) If people do separate the pair in at least half of the networks, items 5 and 6 are reported as context.

**6. Whether people's natural-image errors follow either restriction.** For each held-out natural image: people's error rate (share of human trials wrong), blur hardness (share of the 24 networks whose blur system is wrong) and tile hardness (likewise for the tile systems). Reported: Spearman's correlation of people's error rate with each hardness, the difference between the two correlations, and each partial correlation given the other hardness, with 95% intervals resampling images; the number of images on which any person erred; and the share of people's errors that fall on images where the blur systems fail more often than the tile systems (hardness difference above zero), against the share of all images with that property. No prediction.

**7. Where agreement differences come from.** For each network and system on held-out natural images, answer agreement written as a - r + w, with a the system's accuracy averaged over item-observer pairs, r the share of item-observer pairs on which the system is right and the person wrong, and w the share on which both are wrong with the same answer; and the blur-minus-tile differences in a, r and w, summarised by medians across networks. No prediction.

The paper reports items 2 to 7 for E44's main run, and items 5 and 6 also for the row 158 run. Nothing registered earlier changes except the Figure 1 condition (item 1).

## 2026-12-26 (written from 10:17 UTC, with E44 at 6 of 24 networks and no E44 metric seen): E44's blur computed as two one-dimensional passes (implementation; decisions table row 164)

**Why.** torchvision's `gaussian_blur` convolves with the full two-dimensional kernel. On the CPU this unfolds every image for the whole kernel: on four images at sigma 5 the process grew by about 0.5 GB, so a batch of 64 needs several GB, swap grew to 19 GB, and each network took about 25 minutes. At the larger sigmas of the 8 x 8 run (row 158) the CSD3 jobs would run out of memory or time.

**What.** The same Gaussian (torchvision's one-dimensional kernel for sigma, size 2*ceil(3*sigma)+1, reflect padding by half the kernel) applied as a horizontal then a vertical pass, which is the same linear operation; on test images the two differ by at most 2e-6 in pixel value (pixels are in [0, 1], one 8-bit step is 0.004). Each answer file records which form was used ("blur": "separable"; files without the field used the two-dimensional form). Networks already scored keep their answers (alexnet_IN and alexnet_SIN on the CPU, the four ResNet-50s on the GPU). Check before switching: alexnet_IN is scored again with the new form into a separate folder and compared with its kept answers on sigma, the pilot accuracies and every answer; the result is recorded in the registry whatever it shows. The run in progress (resnet101_IN) is stopped and restarted with the new form. CSD3 receives the same script before its jobs start. Nothing else changes.

## 2026-12-26 (written from 10:22 UTC, before any cell of the AU12, AU6, planted or people's copies exists): the faces copies against people on natural crops (exploratory addition to E30; decisions table row 165)

**Why.** The 10:12 UTC review noted that E30's prototype and natural-crop rows compare the two copies with each other (agreement between copies, error consistency between copies, correlation of their cue slopes), judged against a pair of copies trained alike, while the paper's question is what metrics against people can see. Identical answers imply identical metrics against people, so the copy-to-copy rows bound what such metrics can see, but differing answers do not imply that metrics against people differ.

**What.** On the 93 natural crops, each copy is also compared with EU-Emotion's face-only norms (O'Reilly et al., 2016; per clip, the share of respondents choosing each of its six options, `data/eu_emotions_human_entropy.json`): answer agreement, the share of respondents choosing the copy's modal answer (zero when that answer is not among the clip's options; the number of such crops reported); observed consistency and error consistency, with each clip's share of respondents choosing its target label as people's accuracy and the copy's answer against the acted label as the copy's correctness. For each E30 pair, the paired difference in the direction known in advance (the AU12 copy above the AU6 copy; the people's copy above each planted copy and above the shuffled copy), told apart by E30's rule for comparisons with similarity metrics (agreement margin 0.05, error and observed consistency 0.10, 95% interval resampling crops above zero, beyond the reference pair's absolute difference), 2,000 draws, seed 20261264. The same code runs first on E34's ideal observers, which gives the prediction before any copy cell exists; it is committed before it runs. The copy-to-copy rows stay as registered, and the paper labels which rows are against people.

## 2026-12-26 (written from 10:26 UTC, after the raw and residual CEA values of every Stage 3 and A10 outcome had been read): recommendation (iii) applied to the paper's own outcomes (post hoc; decisions table row 166)

The paper's recommendation (iii) asks that a model be called aligned only when residual and raw CEA both reach the 0.30 bound. The 10:12 UTC review noted that the paper does not apply it to its own models. Applied to the eleven Aligned outcomes (Gemma 4 E4B: three basic-emotion datasets and conversational EA; A10: Gemma 4 E2B three, Qwen3-VL-2B two, Pixtral-12B two), with each outcome's raw CEA point estimate as the frozen analyses wrote it (`tables_generated.tex`, `results/a10/summary/stage_b_a4.json` and `stage_b_a9.json`): eight remain; three do not (Gemma 4 E4B conversational EA, raw 0.241; Qwen3-VL-2B basic EA, raw 0.260, and second sample, raw 0.203). Post hoc in every sense: the rule was formed after E34, and this application after the values were read. It changes no registered outcome; the paper reports it beside them, labelled post hoc.

## 2026-12-26 (written from 10:40 UTC, before any cell of the AU12, AU6, planted or people's copies exists): fallback if the faces copies do not arrive (presentation; decisions table row 167)

If no E26 to E28 copy cell needed by E30 exists by 15 January 2027 (one week before the paper deadline), Section 5 becomes about half a page: the ideal observers (what each metric could detect, with the arithmetic stated as such), E43's held-out-render sweep and row 165's comparison with EU-Emotion's norms for the ideal observers, and one sentence saying the VLM copies were trained but not scored in time; Table 1 shows the ideal observers only; every pending copy sentence is removed from the abstract, introduction and discussion. If the copies arrive after that date but before the deadline, they are added only where the text already has room, and the decision is recorded. No analysis changes.

## 2026-12-26 (written from 10:52 UTC, before any E44 metric was seen): the accuracy identities as a proposition (theory; decisions table row 168)

Section 3's verbal statement that answer agreement and observed consistency contain accuracy becomes a proposition with a proof in the appendix: answer agreement is a - r + w, observed consistency a + eps - 2r, and error consistency (a + eps - 2r - c)/(1 - c), with the paper's own item-mean definitions (E38's code). It follows that at equal accuracy observed and error consistency always rank a pair the same way, differing only in scale (1/(1 - c)) and margin. No data are used and no analysis changes; it is recorded here because it was written before E44's numbers, which it bears on: at matched accuracy, error consistency and observed consistency must agree in sign for every network, and E44 diagnostics item 7 reports r and w directly.

Correction to row 168 (written 10:52 UTC, still before any E44 metric): the same-sign statement holds only at exactly equal accuracy. E44's held-out accuracies are matched only to within a few points, so where the accuracy difference is comparable to 2 times the difference in r, observed and error consistency can rank a network's pair differently. Nothing is predicted from this.

## 2026-12-26 (written from 10:55 UTC, with no E41 analysis run): E41's remaining networks also scored on the Mac's CPU (implementation; decisions table row 169)

CSD3's ten E41 jobs (icelake) are still pending with no start estimate (reason: priority). The author asked that nothing run on the Mac's GPU, so E41's remaining 35 networks are also scored on the Mac's CPU, in float32, one job at a time, after the current CPU chain (E44, E39's last two networks, E43's byte check) ends. As in row 160 for E44: whichever copy of a network's answers exists first is the one used; any network scored in both places is compared answer by answer and the comparison is reported. The device is recorded in each answer file. Nothing else about E41 (rows 149, 153, 157) changes.

## 2026-12-26 (written from 11:25 UTC, with E44 at 9 of 24 networks and no E44 metric seen): people against each other, the ceiling for E44's metrics against people (exploratory; decisions table row 170)

**Why.** E44's informative cell is error consistency with people on natural images (rows 163, 168). Model-vs-human's natural (colour) images were each judged by 4 observers, who err on about 10% of trials. If people's errors on these images are barely consistent with each other, no system's error consistency with people can be high, and a null there says little about cue use. This uses human data only and no E44 output.

**What.** A new script, `research/scripts/icml_e44_people_ceiling.py`, on the image sets E44 tests (the 1,024 held-out colour images, the 1,200 cue-conflict images whose cues differ, the 320 edge and silhouette images):
1. Each observer against the others: the observer's answers in place of a system, the remaining observers as people, E38's metrics (answer agreement, observed consistency, error consistency), with 95% intervals resampling images; the median and range over observers.
2. Each pair of observers: error consistency (one observer as the system, the other as the only person).
3. Split-half reliability of each image's human error rate: on colour images all three 2-versus-2 splits, otherwise 100 random even splits; Pearson's correlation of the halves' per-image error rates, with the Spearman-Brown value for the full group.

Seed 20261265; 2,000 draws. Output `research/reproduction/icml_e44_people_ceiling.json`, run twice for a byte check. No prediction. The paper reports these values beside E44's error consistency with people as the ceiling that a system matching a typical observer would reach.
