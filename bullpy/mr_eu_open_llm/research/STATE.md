# STATE

Single source of truth for the paper-v2 agent. Update after every meaningful step.

**Updated:** 2026-12-26, 08:39 UTC (the Mac's and the cluster's clock)

## Hand-off, 2026-12-26 (10:48 UTC): E44 on the Mac CPU (GPU not used, at the author's request); rows 159 to 167; review v4 answered except where E44's numbers are needed

- **E44**: running on the Mac's CPU through `results/icml_logs/chain_cpu4.sh`, which then runs E39's last two networks and the E43 ideal byte check. Six of 24 networks are scored. Blur is now separable (row 164; identical answers on AlexNet). The CSD3 copies (icelake, pending) are a cross-check only (row 160).
- **Registered before any E44 metric:** row 161 (margins 0 to 0.15), row 162 (Figure 1 is E44's; sections reordered), row 163 (diagnostics, `icml_e44_diagnostics.py`, with the readings fixed), row 164 (separable blur).
- **Row 165**: ideal faces observers against EU-Emotion's norms (pinned). **Row 166** (post hoc): CEA conjunction, eight of eleven Aligned outcomes remain. **Row 167**: faces fallback if the copies are not scored by 15 January.
- **Paper**: theory, objects and language (Section 4), faces copies (5), CEA (6, condensed), Discussion. Review v4's wording points done. The main text ends half-way down page 8's right column.
- **Next:** when all 24 E44 networks are scored, run `analyse` twice and `icml_e44_diagnostics.py` twice, pin both, run the registry, `make_e44_table.py`, `make_dissociation_figure.py` and `make_e44_teaser.py`, and fill the E44 sentences using row 163's readings. Then E39 analyse; then E43's byte check. Pull E41 and grid8 answers from CSD3 when they finish.

## Hand-off, 2026-12-26 (08:39 UTC): E44 (cue use fixed by the input) registered and running; the Mac restarted at about 06:51 UTC

- **E44** (rows 154 to 156; script `icml_e44_restricted_input.py`): each classifier as a blur system (no fine texture) and a 4 x 4 tile-shuffled system (no global shape), matched on accuracy on a 20% pilot of the colour images; tests on the held-out 80%, cue-conflict and texture-free images; a second tile shuffle as the reference; 24 networks; four predictions; row 155 adds the count planned on a pilot. Inference on the GPU (MPS; identical answers to the CPU on AlexNet).
- **E41** (row 157): the remaining 35 networks run on the GPU after E44 (identical answers to the CPU on resnet18). **E39**: the last three networks run on the CPU in parallel.
- **The restart** (memory and disk pressure with three PyTorch jobs) stopped every job; committed work and finished answer files survived; the scratchpad was cleared. Chains: `results/icml_logs/chain_gpu.sh` (E44, then E41) and `chain_cpu.sh` (E39); logs in `results/icml_logs/` (git-ignored).
- **Paper:** Section 7 folded into Section 6 as a paragraph; language paragraph rewritten; E44 panel ready in `make_dissociation_figure.py` (replaces the circular cue-conflict sweep when E44's output exists); `make_e44_table.py` for the appendix; three references.
- **CSD3:** the shared connection closed with the restart; the author reopens it with `ssh -fNM csd3`.
- **Next:** E44 analyse (twice), pin, register, paper (abstract, introduction, Section 5, figure, appendix); E39 analyse; E41, E41 coupling, E42 when E41 is complete; a fresh review.

## Hand-off, 2026-12-26 (06:30 UTC): second independent review (0.16), refocus, E40 second post hoc set, E41/E39/E42/E43 registered, E43 ideal run, PR #152 merged

- **Second fresh review** of the three-domain PDF (05:35 UTC; scratchpad `review_0535.md`, not committed): 0.16 as it stands, about 0.30 with its five changes, 0.32 or 0.05 under the best or worst pending outcomes.
- **Registered before outputs:** row 149 (E41 robustness; E39 prediction (c)), row 151 (E42: count from a pilot on held-out images, texture-free sweep), row 152 (E43: sweep on held-out renders), row 153 (E41 coupling). Scripts and tests committed: `icml_e42_count_heldout.py`, `icml_e43_sweep_renders.py`, `icml_e41_coupling.py`; E41 and E39 scripts extended.
- **Run:** row 150, second E40 post hoc set (`icml_e40_posthoc2.json`, pinned): coupling 0.94; strict set unchanged; partials and error consistency equivalent to zero at 0.3; 27 items' split-half reliability 0.06. E43 `--copies ideal` (`icml_e43_sweep_renders_ideal.json`, pinned, one run so far): both predictions hold for the ideal observers.
- **Paper refocused** (`26e8f122`): abstract 200 words; introduction aimed at error consistency's stated purpose; six references added; accuracy inside agreement stated and proved; overclaims fixed; Section 7 condensed, details in `app:models`; E42 and E43 appendix subsections. Main text ends mid page 8.
- **Fixed:** the E40, E40 post hoc and detection-count outputs had been pinned but never committed; committed in `55de41b0` (hashes match).
- **Running on the Mac:** E39 inference (task `boe3yb8ga`, network 5 of 8), E41 inference (nohup, `results/icml_e41`, 6 of 42; prefetcher `$S/e41_prefetch.py`).
- **Next:** E39 analyse, pin, paper; E41 analyse (with row 149 additions), E41 coupling, E42, figure (`make_e41_figure.py`), paper; second byte check of E43 ideal; a fresh review; E43 `--copies qwen` when E26 human/seed2 and E28 smile12/smile6 avatar cells exist.

## Hand-off, 2026-12-26 (05:27 UTC): the three-domain pivot, E40 done, the detection count, E36 addition (c), E39 and E41 running

- **The re-review** of the 04:25 PDF put acceptance at about 14% if the copies behave as predicted, and 28 to 32% with five changes. Its review is in the scratchpad, `review2/review_0425.md`; the morning report, section 2, lists the changes and their state.
- **The pivot** (`a3b48ffe`, `e1e7e192`, `e8d41b94`). The paper is restructured around models with known cue use in faces, objects and language; the pre-pivot draft is at `4f7192d3`.
  - New Section 3 paragraph: the detection count (`eq:count`) and the accuracy channel.
  - New Section 5, "Beyond Faces": E38, corrected, with its failed error-consistency prediction; k* inside both sweep brackets; E40; E41 and E39 pending.
  - CEA and the eight VLMs are condensed; `fig:carriers` moved to the appendix.
  - Figure 2 is a 2 x 2 grid with an E40 panel.
  - New appendix sections: `app:count`, `app:e40` (`tab:e40` from `make_v3_tables.py`), `app:e41`, `app:e39`.
- **E40** (row 144; script at `875a1d16`, output pinned): McCoy et al.'s 100 BERT seeds. All three predictions failed.
  - On co-occurring MNLI items, agreement tracks HANS accuracy at rho 0.33 and error consistency at 0.06.
  - Post hoc follow-ups (row 145; `057809e5`, pinned): accuracy tracks it at 0.32; agreement given accuracy is 0.10 (-0.23 to 0.31). Neither a lower overlap threshold nor a direct read-out on natural items excludes zero.
- **Detection count** (row 147; pinned): k* = 4 (E37); 373 and 693 (E38 agreement), inside the sweep brackets; no k* for E40.
- **E36 addition (c)** (row 148; `07e7ab51`, before any E36 cell): class on hash half B1, randomised attribution on B2. Tests pass.
  - Note: rerunning `icml_e36_analyse.py ideal` on a loaded Mac with default threads changed the 4th to 5th decimals (BLAS threads); a single-thread rerun is being checked.
- **E39** (row 143): inference in background; network 4 of 8 at 05:26 UTC (log: scratchpad `e39_infer.log`). Then `icml_e39_benchmark.py analyse`, pin, registry, paper.
- **E41** (row 146; `dd8e9e17`, before any download): 42 torchvision classifiers plus E38's eight. Background `infer --all` with E41_THREADS=4 (log: scratchpad `e41_infer.log`); weights go to `results/icml_e41/torch` and are deleted after each run. Then `analyse`, pin, registry, paper.
- **Cluster at 05:18 UTC:** E26 scoring running (four jobs; 9,644 cells); the rest pending; no E36 cell.
- **Next:** E39 and E41 results into the paper; a fresh independent review; push and merge; more seeds only if the author agrees (morning report, section 6).

## Hand-off, 2026-12-26 (04:25 UTC): E36 analysis code committed, E36 baseline pinned, E38 run and in the paper, main text back to eight pages

- **E36 analysis code** (`research/scripts/icml_e36_analyse.py`, tests in `tests/test_icml_e36_analyse.py`; committed at `7c94f07a` before any E36 cell exists):
  - Readings 1 to 4, plus two descriptive additions recorded in DECISIONS first: (a) each copy's AU12-minus-AU6 difference minus the ideal observer's; (b) CEA's do-contrast against people's.
  - E35's `analyse` now points E27's prototype loader at E28's folder, where E35 writes all four copies' prototype cells (a latent path bug, fixed before any E35 cell).
- **E36 ideal-observer baseline** (`icml_e36_ideal_observer.json`, pinned at `ec23c3b3`):
  - the weights are almost symmetric (P(Happy) 0.993 with AU6 alone, 0.994 with AU12 alone);
  - yet Reading 1 calls it AU12-led (0.23, 0.18 to 0.27), because AU12-only configurations are bilateral in 61% of cases and AU6-only in 34%;
  - so a copy's lean counts as its own only beyond this baseline (addition a).
- **E38, shape and texture** (DECISIONS row 142; `research/scripts/icml_e38_shape_texture.py`, committed at `e73dd41e` before any model ran; results pinned at `6b1be5f3`):
  - eight public ImageNet classifiers against model-vs-human's human trials;
  - on natural images no metric ranks a Stylized-ImageNet network above its ImageNet twin, and answer agreement ranks the AlexNet pair the other way;
  - texture-free and cue-conflict images rank both pairs by shape bias;
  - a natural set needs 640 (ResNet-50) to 1,200 (AlexNet) cue-conflict images before agreement follows cue use;
  - error consistency's lean to the stylised ResNet-50 on natural images (0.09) is below its margin and the size of the gap between two texture-biased ResNet-50s.
  - The images and trials stay in the git-ignored `results/icml_e38/`; the model-vs-human checkout was read, not run.
- **Paper** (`419bd1c4`):
  - title "When Cues Co-occur, Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Models with Known Cue Use";
  - `fig_dissociation.pdf` (`make_dissociation_figure.py`) replaces `fig_e37` in the main text, with (a) E37 faces, (b) E38 Reading 1 and (c) E38 Reading 2;
  - appendix E38 with `tab:e38` (`make_v3_tables.py`);
  - the main text was cut back to end on page 8, with about four lines spare.
- **Cluster at 04:20 UTC:**
  - E26 to E28 avatar scoring has started (`e26_human_avatar_0` running; its first cell file exists);
  - everything else is pending on priority: E26 to E28 scoring, E35 trains, E36 smoke and trains, the E25 render chain, E32 and E33.
- **Next:**
  - push and merge;
  - an independent re-review of the current PDF;
  - pull cells as they land, run E26 to E28, E30, E37 `--copies`, E35 and E36, and fill the pending text.

## Hand-off, 2026-12-26 (03:05 UTC): panel review, rescoped draft, E37 done, E36 queued, E25 render chain resubmitted

- **Panel review** (an area chair and three reviewers, run as a separate agent on the 02:00 PDF):
  - 2 to 3% as drafted, because the main table was empty;
  - if the copies behave as E34 predicts: 18%, or about 30% if rescoped;
  - if they are noisy: 4%; if they surprise: 10 to 20%.
  - Its weaknesses W1 to W7 and how each was handled are in `research/paper/icml2027/MORNING_REPORT_2026-12-26.md`, section 2. Its 15 factual errors are fixed, except item 11, which is only partly addressed.
- **Rescoped draft** (main_v3):
  - new title, "When Cues Co-occur, Agreement Is Not Cue Use: ...";
  - the claim is conditional on items where the cues come apart;
  - Proposition 1 is introduced as elementary (positivity, the extrapolation problem of permutation importance);
  - ten citations were added, each checked against arXiv;
  - Section 6 is now "Eight Open VLMs";
  - a glossary opens the appendix.
- **E37** (DECISIONS row 141; `research/scripts/icml_e37_dissociation_sweep.py`, committed at `24b8ec47` before it ran):
  - ideal observers are done and pinned (`icml_e37_dissociation_sweep.json`, sha d58ccff4);
  - with 0 or 2 dissociating crops no metric tells the AU12 and AU6 copies apart;
  - with 5, agreement and slopes always do; error consistency does in 6% of subsets (85% with 10);
  - accuracy never does; the shortcut is always told apart.
  - Figure `fig_e37.pdf` comes from `make_e37_figure.py`.
  - Still to run: `--copies qwen` and `--copies gemma`, when the cells exist.
- **E36** (DECISIONS row 140; `research/scripts/icml_e36_tied.py`, `slurm_jobs/icml_e36_gpu.sh`, committed at `ad3fde09` before any job):
  - tied copies, trained on the 2,318 configurations where AU6 and AU12 are both present or both absent;
  - three seeds on each base, plus smile12b and smile6b on Qwen;
  - 35 jobs logged in `ext/e36_jobs.txt` on CSD3; the smoke job is 42823816.
  - **The analysis code (Readings 1 to 4) must be committed before any E36 cell is pulled.**
- **E25 render failure:**
  - 42813027 failed at 01:09 (the MagicFace venv saw peft 0.18.1, which its transformers 4.42.4 cannot import);
  - 138 dependents were cancelled;
  - fixed with `pip install --no-deps peft==0.11.1` into `venvs/magicface`;
  - everything was resubmitted by `ext/resubmit_20261226.sh` (log `ext/resubmit_20261226.txt`); validation is 42823528.
  - At 02:55 the E25 photograph scoring was set to nice 10 (15 for 31B and 32B) so that the copies' cells come first.
- **Cluster at 03:00:**
  - all eight E26 to E28 trains are complete;
  - shuffled2 and permuted are at step 700 of 882;
  - every scoring job is pending on priority.
- **Commits:** ad3fde09, 24b8ec47, 1b07efce, and the report commit.

## Hand-off, 2026-12-26 (00:30 UTC): E34 running, E35 queued, GPU smoke chains queued

- **Merged:** PR #147 (the reframe, E30 to E33 setup, E31). The thread was unsettled after the merge.
- **E34** (DECISIONS row 137; `research/scripts/icml_e34_ideal_observers.py`, committed at `ae42aaa2` before it ran):
  - ideal-observer copies, logistic regressions on each configuration's AUs trained on each copy's labels, run through E30's committed code;
  - running on the Mac since 25 Dec 23:50;
  - the observers learned their rules (P(Happy | AU12 only) = 1.00 for smile12, 0.002 for smile6; AU17 0.9998 for the planted copy, 0.61 at a half dose and 0.34 at a quarter);
  - output `research/reproduction/icml_e34_ideal_observers.json` when done; then pin, register, and fill the grey counts in Table 1 (`make_v3_tables.py` reads it).
- **E35** (DECISIONS row 138; `research/scripts/icml_e35_second_base.py`, `slurm_jobs/icml_e35_gpu.sh`, committed at `c687c221` before any job):
  - the human, seed2, smile12 and smile6 copies on Gemma 4 E2B, through E26 to E28's code;
  - 23 jobs, 42820393 (GPU smoke, 40 min) to 42820415, logged in `ext/e35_jobs.txt` on CSD3; trains wait on the smoke (afterok); nice 15.
- **Qwen GPU smoke** (an engineering check, outputs never analysed; `results/icml_gpu_smoke_qwen` on CSD3): 42820462 (train smile12 on 16 examples), then 42820463 to 42820465 (score, natural, prototypes; a few cells each). Logged in `ext/gpu_smoke_qwen_jobs.txt`. It tests the shared training and scoring code on a GPU, because the CPU smoke jobs on icelake show starts of 28 Dec.
- **Planned correction to E30, before any cell exists:** the natural block should keep the crops every copy answered (E28's rule), not drop a copy that misses one. Apply after E34 finishes, so that E34's recorded E30 hash matches the code it ran.
- **Paper:** the example renders are now in the main text (Figure 2). Related work adds Ding et al. 2021 and Klein et al. 2025, each checked against arXiv. The appendix has E34 and E35 methods. Table 1's caption describes the grey E34 counts.
- **Morning report draft:** `research/paper/icml2027/MORNING_REPORT_2026-12-26.md`.

## Hand-off, 2026-12-25 (23:50 UTC): the paper reframed around the metric test; E30 to E33 defined; E31 run; E32 and E33 queued

- **Independent review of main_v3 (23:15).** About 10% as drafted; 30 to 40% if the fine-tuning results come out cleanly and the paper is reframed around them. Its text errors are fixed in main_v3 and appendix_v3.
- **Reframe.** New title, "Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Vision-Language Models with Known Facial Cue Use". The question is whether behavioural alignment metrics can tell which cues a model uses; copies of Qwen3-VL-4B fine-tuned on known cue rules (E26 to E28) are the ground truth, E30 scores every metric on every pair of copies (main Table 1, pending), and the ten-VLM study is the application. Proposition 3 states residual CEA's single-cue blind spot and the raw-CEA decomposition. `appendix_v3.tex` forks `appendix.tex`; `main.tex` and `appendix.tex` are untouched.
- **New exploratory analyses** (DECISIONS entry of 25 Dec from 23:20 UTC; decisions rows 135 and 136; each script committed before it ran):
  - E30, the metric table (`research/scripts/icml_e30_metric_table.py`), waits for the E26 to E28 cells;
  - E31, Stage 2 placebo (`icml_e31_stage2_placebo.json`, pinned): with another clip's face, no model's natural-item pattern score passes (-.04 to .15, every P >= .12), against .26 to .55 (every P <= .015) with the real face. The score depends on the face shown; "Proposition 1 in practice" is dropped for Molmo2;
  - E32, Stage 3 under the neutral W1 wording for Gemma 4 E4B, Qwen3-VL-8B, Qwen3-VL-4B and InternVL3.5-8B (basic WC and EA);
  - E33, Gemma 4 31B on avatars under the frozen wording (the reduced WP8). Started on the author's broad mandate of 25 Dec ("different studies are fine"); the morning report flags it.
- **Cluster at 23:42 UTC.** 270 of the author's jobs queued in all. Estimated starts: E25 photo render 26 Dec 13:55; E26 trains 14:05 (permuted 22:20); E27 trains 18:17; E28 trains 20:00 to 21:05; E32 and E33 (42819489 to 42819518, nice 20, logged in `ext/e32_jobs.txt`) 27 Dec 00:20 to 04:00; e25av at nice 50 from 27 Dec 05:25. Manifest-B render and scoring jobs (42813830 to 42813844) were set to nice 10 and the larger models' photo scoring (42813334 to 42813395) to nice 5, logged in `ext/e25_arm_jobs.txt`. The author's swm jobs were not touched.
- **Tables.** `research/paper/icml2027/make_v3_tables.py` writes `latex/tables_v3.tex` (E29, E31, the E30 table shell, E32 and E33 sentences).
- **Next:** smoke results; pull and analyse E25 to E28, E30 and E32 when their cells exist; run `make_v3_tables.py`; fill main_v3; draw `fig_teaser` and `fig_carriers`.

## Hand-off, 2026-12-25 (23:15 UTC): E19 and E29 analysed; E25 addition (r) queued; residual CEA's single-cue blind spot

- **Blind spot.** A near-deterministic single-cue rule becomes the system's own mean profile, which R removes (appendix, "Algebra of R", part c). Synthetic AU12 and AU6 copies against the S2 target: residual CEA .68 and .57 (WC), .59 and .59 (EA); raw CEA .90 and .52, .86 and .49; Happy-row cosine .90 and -.07, .84 and .09. E28's addition (22:47 UTC, DECISIONS) adds Reading 2b (raw CEA) and 2c (Happy-row cosine) and a figure table before any E28 cell exists. The paper says so in Section 5 and in the methods appendix.
- **E29** (row 134; `research/reproduction/icml_e29_cue_rows.json`, pinned): in every Aligned basic-emotion outcome the Happy row follows people's (cosine .62 to .72). Four have AU13, not AU12, as the largest Happy effect (Gemma 4 E4B and E2B on basic WC, Gemma 4 E4B and Pixtral on the second sample). Surprise rows .64 to .81 (AU27 the top family in nine of ten); sadness rows -.15 to .64.
- **E19** (row 125; cells in git-ignored `results/icml_e19/`, 32 sha256 checked; `icml_e19_prototype_probe.json` and `icml_e19_pull_manifest.json`, pinned): Gemma 4 31B reads four of six rendered prototypes (accuracy .71) and meets the rule; Qwen3-VL-32B reads three (four under W1). W1 and W2 each raise five of eight models, none fall. No model reads anger. `stretch_proposed` is true: **WP8 (Gemma 4 31B through Stage 3, 60 to 100 GPU-hours) is the author's decision and has not started.** `\EnineteenSentence` is generated.
- **E25 addition (r)** (DECISIONS, 23:03 UTC, before any E25 cell existed): the two larger models also score avatar-12 (descriptive Reading 5; Readings 2 and 3 stay on the eight A10 models). Jobs `e25av_gemma4_31b_0` to `_4` (42818676 to 42818680) and `e25av_qwen3vl_32b_0` to `_7` (42818681, 42818715, 42818716, 42818777 to 42818781), nice 50, recorded in `ext/e25_arm_jobs.txt`.
- **E25(m) recovery**: the rerun matched run 1 byte for byte; `icml_e25_recovery.json` is pinned.
- **Cluster at 23:11 UTC.** E25 and E26 renders complete. Estimated starts: E26 trains 26 Dec 15:15 (human) and 16:00 (shuffled); E27 trains 26 Dec 20:50; E28 trains 26 Dec 22:55 to 27 Dec 00:50; E25 photo render 26 Dec 14:20. The CPU smoke jobs (icelake, 1 to 1.5 h) show 27 Dec 23:15, but the renders on the same partition waited only 15 to 60 minutes. 242 of the study's jobs are queued; the author's swm jobs were not touched.
- **Commits:** bccf767c to d00d6af3 on `icml2027-review`, pushed, not yet in a PR.
- **Next:** an independent AC-and-three-reviewers read of main_v3 is running; verify and fix its findings; PR and merge; the smoke results; pull and analyse E25 to E28 when their cells exist.

## Hand-off, 2026-12-25 (22:42 UTC): E25 to E28 defined and queued; restructured draft (main_v3.tex)

- **Why.** The author asked for whatever would most raise the chance of acceptance, including new studies. Reviews put it at about 20%; the plan is `research/paper/icml2027/REWRITE_PLAN.md`.
- **New exploratory studies** (DECISIONS rows 130 to 133; each defined, scripted and tested before any model scored or trained):
  - E25: Stage 3 on MagicFace-edited London Set photographs (12 AU families), with avatar-12 and recovery (m);
  - E26: Qwen3-VL-4B fine-tuned on human, shuffled and permuted-cue labels, scored on held-out configurations and observers;
  - E27: a planted shortcut (AU17 labelled Happy) and a reseeded copy;
  - E28: copies that call Happy on AU12 alone or AU06 alone, shortcut doses, a reseeded shuffled copy, natural EU-Emotion crops, equivalence tests, and E26 diagnostics.
- **E25(m) recovery** (synthetic observers on the photograph design): human-like Aligned 100%; half-shared Aligned 68 to 77%; different cues Not aligned 82 to 94% (falsely Aligned 4 to 7%); prior-only Inconclusive 88 to 93%. A rerun with the committed code was in progress at 22:42; its output is committed only if it matches the first run.
- **Cluster** (job IDs in `ext/e26_jobs.txt`, `ext/e27_jobs.txt`, `ext/e28_jobs.txt` on CSD3):
  - E25 avatar renders: all 16 tasks completed. E25 photo renders (42813027, 42813230 to 42813241): pending, first estimated start 2026-12-26 14:20 UTC.
  - Every GPU job waits on priority (fair share 0). At 22:40 the 28 E25 avatar-12 scoring jobs (`e25av_*`) were given nice 50, so the fine-tune trainings, which head longer chains, start first. Nothing else was changed.
  - The CPU smoke jobs for E26 to E28 are pending too. If a smoke job fails, hold the dependent real jobs, fix, then release.
  - E19: 9 of 10 jobs done at 22:39 (Pixtral running).
- **Paper.** `research/paper/icml2027/latex/main_v3.tex` is the restructured draft. Pending results are shown in orange. The appendix adds `appendix_v3_moved.tex` and `appendix_v3_methods.tex`. The review's text errors are fixed and the disclosures restored. The main text ends on page 7.
- **Merged:** PR #146. T3 settles this thread when a linked PR merges, so unsettle it after each merge.
- **Next:** smoke results; E19 analysis; pull and analyse E25 to E28 when their cells exist; fill main_v3; a fresh review.

## Hand-off, 2026-12-25 (18:30 UTC): the four analyses the final review named, E21 to E24, run and in the paper

- **Merged before this:** PR #143 (the review rewrite, E16, E17, E17(c'), E20 and the final-review fixes).
- **E21 to E24** (DECISIONS row 129, defined, scripted and tested before any ran; outputs pinned; registry section "ICML exploratory analyses E21 to E24"; appendix Tables 23 to 26):
  - **E21**, residual CEA without the abstain option: 8 of 11 Aligned outcomes stay at or above 0.30. Gemma 4 E4B's on basic WC falls to .281, Gemma 4 E2B's on basic WC to .299, and Qwen3-VL-2B's on the second sample to .275. The check variant keeps 10 of 11. On basic WC the models' ranking reverses (rho -.19), the heavy abstainers rise to about .30, and accuracy no longer tracks residual CEA (-.10); on basic EA it does (.79).
  - **E22**, cross-model: without Molmo2 (.79, -.07 to 1.00) or with abstention partialled out (.78, -.05 to 1.00), the link with accuracy cannot be told from zero. The paired difference with the crop score is .95 (-.11 to 1.77), but Williams's t gives P .034, so the two tests disagree.
  - **E23**, one face per configuration: the second-sample uplift is unchanged (median .19 against .19), so averaging does not explain it; the draft's "perhaps because" is withdrawn.
  - **E24**, crop-frame AUs: the crop pattern score still does not track Stage 3 (rho .02), and Molmo2 still passes (P .024). Its per-frame rows were pulled once from CSD3, with the sha256 checked.
- **Paper:** the abstract, Sections 5.2, 5.3 and 6 and the appendix are updated, and the main text still ends on page 8; some detail moved to the appendix to make room. New citation: Steiger 1980 (Crossref).
- **E19:** the ten jobs (42807111 to 42807120) were still pending (Priority) at 18:26 UTC.
- **Next:** push, PR and merge; E19 when it lands; the author's items (IMPROVEMENT_PROMPT 3.6).

## Hand-off, 2026-12-25 (about 20:00 UTC): the re-review answered, E20 run, branch ready for a PR

- **Re-review.** A fresh independent read of the rewritten PDF scored it 3 of 6 again (about 20%). Its eight factual findings were verified and fixed (firm outcomes, the E1 clause, basic EA intervals, the residual pattern score, the second-sample shift without undefined matrices, upper-face shares without a label, no E19 claim before it lands, Figure 1's range with the two larger models), and its substantive points are in Section 5.2 (the domain gate and accuracy, lambda_min not the cause, the classifier's surprise row). Details: `research/paper/icml2027/IMPROVEMENT_PROMPT.md` Part 3.
- **E20** (DECISIONS row 128, defined, scripted and tested before it ran; output `research/reproduction/icml_e20_cooccurrence.json`, pinned; registry section "ICML exploratory analysis E20"). On the renders, co-occurring cues with only Stage 2's AUs measured still ranked the models as residual CEA does (rho .74 and .60), Molmo2 last, at lambda_min .33 and .38 (natural single cues .054). Reading 5: the dissociation on natural clips also involves the stimuli, targets or input; Section 5.2 says so, replacing "it is what unmeasured, correlated cues would produce".
- **E19:** the ten jobs (42807111 to 42807120) were still pending (Priority) at 18:30 UTC. The rest as in the hand-off below.
- **Next:** push `icml2027-review` and open a PR; E19 when it lands; the author's items (IMPROVEMENT_PROMPT 3.6).

## Hand-off, 2026-12-25 (about 14:30 UTC): the ICML review, its plan, E16 and E17, and the rewrite (branch `icml2027-review`)

- **Evaluation.** Three independent reviewer-style reads of the merged draft (ML evaluation, face perception, statistics and theory) each scored it 3 of 6, weak reject (soundness 3, presentation 2, significance 2, originality 3), about 20% to be accepted. The plan that answers them is `research/paper/icml2027/IMPROVEMENT_PROMPT.md` (WP1 to WP8); Part 3 records what was done.
- **E16 and E17** (DECISIONS row 126, defined before either ran) and **E17(c')** (row 127, a correction defined after E17 was read and before it ran): outputs pinned in `scripts/reproduce.py`, registry section "ICML exploratory analyses E16, E17 and E17(c')". Aligned basic-emotion outcomes rest on happiness, surprise and sadness (nine of ten); anger, disgust and fear add almost nothing (eight of ten); five model matrices are undefined (no response variation). Ten of eleven Aligned outcomes pass the strict reading, five of seven the joint intervals, and leaving one face out drops only Gemma 4 E2B on basic WC; five outcomes survive the strict, joint and leave-one-face-out checks (Qwen3-VL-2B's on basic EA falls below .30 when a gender is left out). On the second sample the seven models with both matrices defined score .10 to .28 higher than on basic WC.
- **E19** (row 125): ten jobs submitted on ampere (42807111 to 42807120), pending at 14:00 UTC. When all 22 sets are complete: pull into `results/icml_e19/` with sha256 checked, run `research/scripts/icml_exploratory_e19_probe.py analyse` once, pin, register, and write `macros_e19` in `make_icml_tables.py` (it stops the build once the output exists, on purpose). If Gemma 4 31B reads at least three emotions, WP8 goes to the author; it does not start without them.
- **Paper.** New main figure (`fig_all`, every model on every dataset, `make_icml_figures.py`, tested); abstract of about 200 words without codes; claim reframed (answers track CEA across models, the natural-item cue analysis does not; alignment is specific to happiness, surprise and sadness); theory framed as positivity, collinearity and omitted-variable bias, with Proposition 2's scope; Algorithm 1 and the natural-clip table moved to the appendix; every preregistered sensitivity analysis in a generated table; E16 and E17 tables; an appendix map from descriptions to codes; four new references checked on Crossref and arXiv (CITATIONS.md). Main text ends on page 8 with room to spare.
- **Next:** E19; a fresh independent re-review of the PDF (score into IMPROVEMENT_PROMPT Part 3); push the branch and open a PR.

## Hand-off, 2026-12-25 (about 10:30 UTC): A10 complete; every part analysed once; PR #138 to be merged

- **A10 is complete.** Every part ran and was analysed once, in the runbook's order, under `/opt/anaconda3/bin/python3`: A10.1 (`ba173dc1`, `02d9ab19`), Stage A (`ec00f515`), A10.5 (`591ae65a`), A10.6 and A10.7 (22 Dec), Stage B A4 (`34f6b34b`), Stage B A9 and A10.3 (`260e0cbc`). Eleven A10 summaries are pinned in `scripts/reproduce.py`; the cells stay git-ignored.
- **Stage B** (120 of 120 tasks, no failure; 42722832_11 ran as 42740387 after row 124): 25 entries, 7 Aligned, 8 Not aligned, 10 Inconclusive. Qwen3-VL-2B, Gemma 4 E2B and Pixtral-12B are Aligned on basic EA and on the second sample (Gemma 4 E2B also on basic WC); none on conversational signals; Qwen3-VL-4B and InternVL3.5-8B fail the domain gate everywhere.
- **A10.3** (descriptive, eight models, basic WC): own-face accuracy and modal agreement rho .86, error consistency .79, divergence -.79; the residual pattern score -.10, the item correlations -.05 and .17, the face-swap delta .43 (intervals include zero). Every interval includes zero on basic EA.
- **Paper** (`70beed2e`): abstract sentence on the panel; Section 5.3 Stage B sentence and title "Some Models' Cue Effects Align"; Limitations carries A10.3. E5's cue-level paragraph moved to the appendix and E3's paragraph left the main text (in full in Appendix H.1). Main text ends on page 8.
- **Still the author's:** OpenReview profiles (31 December), abstract registration and reciprocal reviewer (14 January), fee, submission (22 January), the pdflatex font check and the AI Disclosure sign-off. At submission: A10's outputs (not its code) into the code supplement (runbook Phase 4), and rebuild it.

## Hand-off, 2026-12-23 (about 14:45 UTC): Stage B on the ordinary queue; supplement scan fixed

- **Stage B:** Pixtral-12B complete (24 of 24; A4 cells pulled to `results/a10/stage_b_a4/`, 64,552, hashes equal the cluster's); InternVL3.5-8B A4 tasks 0 and 1 complete. Fair share is 0, so tasks start by age; the scheduler's estimates: InternVL A4 from 18:25 today, the later arrays from 24 December.
- **Row 124:** a plan to add `intr` pieces was withdrawn before any ran, because the author's own job held `intr`. Task 42722832_11 was cancelled from its array and resubmitted alone as job 42740387. The watcher (scratchpad `stageb_watch.sh`) counts it in place of the array task through `stageb_replacements.txt`. A task that times out is resubmitted with `stageb_resubmit.sh <model> <a4|a9> <index>` and listed there.
- **`intr` belongs to the author's other work:** no A10 job goes there while it is in use.
- **Code supplement** (`b0ae037c`): the identifier scan now names the project folder, the account and the repository (an ssh host alias had hidden the last two). At submission A10 ships its outputs only (runbook Phase 4).

## Hand-off, 2026-12-23 (about 07:20 UTC): A10.5 analysed; only Stage B and A10.3 remain

- **A10.5 wording** (`591ae65a`): robust to wording by the draft's rule; all six model-wording pairs face dependent (Holm P .00009 each), delta .09 to .29, each at or above the locked A3 delta. One clause in Section 5.1, joined to the Stage A sentence; paid for by E7's spread clause, Molmo2's None-of-the-above clause (now in the appendix's E1 paragraph) and a shorter A5 sentence. Main text ends on page 8.
- **Macros committed before their results:** wording (`c6b4cdba`) and A10.3 cross-model (`6a4a425c`: models entered, range of the eight basic WC correlations, intervals including zero). Stage B's (`878ee6a4`) were already in.
- **`intr` is idle:** the feeder's queue is empty. Stage B runs on the ordinary queue only (row 120); no `intr` piece writes to a Stage B shard.
- **Stage B:** Pixtral's A4 tasks started 04:11 (7 running by 05:22), about 19 cells a minute, so about 4.7 h a task. A watcher (scratchpad `stageb_watch.sh`) stops on any FAILED, TIMEOUT or CANCELLED task; a TIMEOUT task is resubmitted for its index alone (`sbatch --array=<i>` with the array's exports) and resumes from its cells.
- **Next:** Stage B a4 and a9 analyses when all five models' shards are complete, then `cross_model`; each needs a main-text cut (Limitations' "Only two models reached Stage 3" changes with Stage B).

## Hand-off, 2026-12-23 (about 02:30 UTC): A10.1 and Stage A analysed; Stage B and wording running

- **A10.1, Molmo2 through A4 and A9** (`ba173dc1`, `02d9ab19`): both reruns reproduce every locked entry exactly, under `/opt/anaconda3/bin/python3` (the locked run's interpreter; the first A4 attempt under the study env differed at 1e-12, DECISIONS row 123). Molmo2 is Inconclusive on all five datasets, failing the domain gate (V4) on each; residual CEA -.09 to .23 (second sample .203, .130 to .266). One sentence in Section 5.3.
- **A10.2 Stage A** (`ec00f515`): all five panel models pass (Holm P .00015 each; delta .21 to .28; all above chance with their own face). One sentence in Section 5.1, paid for by E2's modal-answer clause.
- **CPU equivalence, Qwen3-VL** (row 122): did not pass either; no CPU route for any panel model. All panel scoring is on GPU, where both records are exact.
- **Stage B released 02:14** (`scontrol update ... StartTime=now`): arrays 42722822 to 42722827 and 42722829 to 42722832 (no 42722828), 12 tasks each, 6 h limit, resumable (`resume()` skips scored cells). Pixtral first, then InternVL, Gemma 4 E2B, Qwen3-VL-4B, Qwen3-VL-2B; a4 and a9 for each.
- **Feeder** (scratchpad `intr_feeder.py`, `intr_queue.txt`, `intr_state.json`): Stage A done at the pause point; restarted at 02:14 for A10.5 wording (6 jobs, `wording_gemma4_W1` 42729123 first). Restart with the same command if killed at the 2-hour background limit.
- **Next:** analyse wording when its six sets are complete; Stage B a4 and a9 once all five models' shards are complete (or on 19 January with `--not_complete`); then `cross_model` (A10.3). Each needs a main-text cut. Analyses run under `/opt/anaconda3/bin/python3` with single-threaded BLAS.

## Hand-off, 2026-12-22 (about 20:40 UTC): A10.7 and A10.6 analysed; Stage A running

- **A10.7, classifier anchor** (`a3d3805f`): residual CEA 0.146 (basic WC), 0.244 (basic EA), 0.357 (second sample), below Gemma 4 on all three, below 0.30 on two. Summary `results/a10/summary/classifier.json`, Table 20, one clause in Section 5.3's anchor paragraph.
- **A10.6, prototype control** (`dd72e8ab`): no model reads the rendered prototypes by the rule fixed in advance (accuracy .00 to .54; the same six of eight read happiness and surprise, none anger or fear; Gemma 4 three emotions; the classifier four, 36 of 48). By the draft's use rule, Qwen3-VL's Inconclusive and Not aligned outcomes are flagged as possibly reflecting unreadable renders. Table 19; Section 5.3 and Limitations updated.
- **Room:** all four of PLAN 9.2's cuts are now used (E1, E5, A2/A5 details, delivery numbers) plus small trims; the main text ends at the foot of page 8 with no line to spare. Stage A, Stage B, Molmo2, wording and cross-model sentences will need new cuts, to be chosen then.
- **Main-text macros** for every remaining part were written and committed before their results (`make_a10_tables.py`, `macros()`); each is defined only once its summary exists.
- **CPU equivalence:** Gemma 4's record did not pass (median 0.27 nats against 0.25; the same runner on GPU is exact), so no Gemma-family panel model on CPU (row 121). Qwen3-VL's (42719567) still running; it does not matter in practice, all panel scoring is on GPU.
- **Queue (row 120):** `intr` now runs Stage A (20 pieces, about 6 to 7 hours; Pixtral's pieces take about 40 minutes) before A10.5 wording. The feeder stops at the pause point `exit_after_stage_a`; then release Stage B (`scontrol update JobId=<id> StartTime=now` for 42722822 to 42722827 and 42722829 to 42722832) and restart the feeder for wording.
- **A10.1:** Molmo2's A4 array started about 20:00 (five shards running at 20:20); A9's waits on Priority.
- **Feeder:** scratchpad `intr_feeder.py`, `intr_queue.txt` (reordered), `intr_state.json`; restart with the same command if it is killed at the 2-hour background limit.

## Hand-off, 2026-12-22 (evening): A10 frozen and running on the cluster

- **Freeze:** tag `a10-freeze` on `021a5b1f`, design hash 2e0f2c7c (DECISIONS row 119). Block filled from the cluster records by `research/scripts/a10_fill_block.py` (11 tests). Full suite on the freeze commit: 1,332 passed, 41 skipped.
- **Phase 1 records** (all committed, pinned in `scripts/reproduce.py`): six downloads; GPU runner equivalence for Qwen3-VL and Gemma 4, both exact (120 of 120, 0.0 nats); pixel checks, all five `strip_pixels` (Pixtral's on GPU); Pixtral's tokenizer warning checked and immaterial (row 118); 56 prototype renders, six A4 twins pixel-identical.
- **GPU reservation:** it had ended by 22 December, so A10's GPU parts start at the freeze rather than on 10 January (row 116). Group GPU balance about 2,194 hours.
- **Running or queued (cluster jobs):**
  - A10.1 Molmo2 through A4 (42722820, array 0-11) and A9 (42722821), ordinary queue.
  - Stage B: 10 arrays of 12 (42722822 to 42722832), held until 2026-12-23 20:00 UTC so that Stage A comes first, in the block's GPU order.
  - A10.7 classifier on CPU (42722834, array 0-7).
  - CPU equivalence for Qwen3-VL and Gemma 4 (42719567, 42719568): list each record after a dated note if it passes. Until then no panel model is scored on CPU.
  - `intr`, one job at a time, fed from the Mac: prototypes for 8 models, then wording (6), then Stage A (20 pieces). If the Mac's connection to the cluster drops, the feeder stops; the ordinary-queue jobs continue.
- **Weights:** in the group RDS folder `a10_models`; the Hugging Face cache is beside them. hpc-work has about 30 GB and 57k files left.
- **Author's decisions (row 117):** ICML preparation goes ahead and the submission and fee are the author's; three renders in Figure 2, held only in the git-ignored `latex/renders_local/`; no closed model; redacted copies of the preregistration, amendments and decision log in the anonymous supplement (rules in `make_code_supplement.py`, extended after an independent full read; 74 files; clean-folder tests 64 passed, 11 skipped).
- **Next:** pull each part when its shards are complete and analyse it once (`scripts/a10_analyse.py`, runbook Phase 4); appendix tables by `make_a10_tables.py`; main-text sentences per PLAN 9.2 with equal cuts. Main text now ends about five lines from the foot of page 8.

## Hand-off, 2026-12-22: the second internal review of the ICML draft, answered; E12 to E15 run

- **Review:** a second reviewer-style read of the draft scored it 3 (weak reject, near the boundary). Its ranked fixes and the response are in `research/paper/icml2027/PLAN.md` section 9.3. Everything that text, existing data or new exploratory analysis can answer is done; what remains needs the cluster (A10.6 prototype control first, then A10.7, the panel, A10.1).
- **E12 to E15:** defined in DECISIONS row 113 (`ac861db6`) before any ran; run with `research/scripts/icml_exploratory_e12_e15.py` (seed 42; E14 took 18 min single-threaded; a second run was byte-identical); outputs `research/reproduction/icml_e1{2,3,4,5}_*.json`, pinned in `scripts/reproduce.py`; registry section dated 2026-12-22; plain reading at the end of `research/paper/icml2027/EXPLORATORY_RESULTS.md`. Three points the definitions left open, and how they were settled, are DECISIONS row 114 (the main one: E15's second-sample R_H comes from A9's ceiling record; read strictly it would be "not available").
  - E12: Gemma 4 is not the prototype pattern (.15 to .16 against it; .36 to .51 with people after removing it).
  - E13: Gemma 4's two avatar-set matrices nearly coincide (.96, .88); the conversational split is formally "not resolved" (.119 against a .10 cut).
  - E14: every Aligned joint interval stays above 0; conversational EA's lower end falls to .269, below .30.
  - E15: both Not aligned outcomes hold with human reliability (.054, .283).
- **Draft:** `main.tex`, `appendix.tex`, `references.bib`, `make_icml_tables.py` (E12 to E15 tables and macros), `make_icml_figures.py` (Figure 2 split: `fig_cea.pdf` at column width in the main text, `fig_gap.pdf` in Appendix H.1), the official `icml2027.sty`. The main text now ends about 20 lines into page 8's right column; 26 pages in all.
- **Citations:** all rechecked; only Zhao et al. 2027 (full text) is still marked check. Six references added.
- **Records:** DECISIONS rows 113 and 114; the supplementary decisions table gained rows 110 to 114 (110 to 112 had been missing); CITATIONS.md, PLAN.md (2.1 recheck, 9.3), NEEDS_INPUT 20 (fee, reciprocal reviewer at abstract registration, profiles by 31 December) and 24.
- **Code supplement:** E12 to E15 added; 62 files; clean-folder tests 64 passed, 11 skipped. Build it with `/opt/anaconda3/bin/python` (the study env has no pytest).
- **Side task (not this repo):** the Mac's Node.js was upgraded from 24.2.0 to 24.24.0 (official tarball in `~/.local/opt`, linked from `~/.local/bin`) for a CSCS security ticket; no project here pins Node.
- **Next:** unchanged: from 23 December, with the author's login, Phase 1 of `research/A10_RUNBOOK.md`. NEEDS_INPUT 20, 22, 24 and 25 wait on the author.

## Hand-off, 2026-12-13 (small hours): the auditor's second read, answered

- **Second read:** the auditor of row 111 read the fixes (`5038e452`, `54528c79`) against the same frozen code. It confirmed most of them and reported three risks and five smaller points. Each held when checked against the code; all are dealt with before any A10 output: DECISIONS row 112, and the draft's section "Settled after the second audit".
- **The risks:**
  - A10.1 did not tie the rerun summary to the Molmo2 cells it had checked. `a10_analyse molmo2` now runs the frozen A4 or A9 analysis itself, with the locked run's command, on the cells it has just checked. It reads only the locked shards and those Molmo2 shards, none may change meanwhile, A9's other inputs must equal the locked run's, and any earlier rerun summary is deleted first.
  - The renders went into place before the twin check. They now go into place only when A4's six twins are equal, a rerun checks again, and every step that reads them needs the passing record.
  - The runbook said that skipping a model at Stage B changes no other result. It can (p = 1 raises the others' Holm p). The runbook now asks for all five panel models at Stage B.
- **Smaller points:** a `--not_complete` deadline rule (a complete set cannot be named); equivalence records also tied to dtype, tolerance, number of items and the cluster pins; record lists in either order with # notes; the analysis checks A10's own code pins; two BOS tokens stop the equivalence and pixel steps; summaries name inputs by repository path.
- **Left as is:** the generic runner's own command line still scores any folder. No A10 job calls it, and the analysis reads only rows carrying A10's design hash, which its rows lack.
- **Design block:** three analysis pins added (A4's pre-run check and the A4 and A9 pre-run records), with the `not_complete` and `molmo2.rerun` rules and the wider device rule. Hash `f7bd7bca`.
- **Tests:** `tests/test_a10.py` 66 passed; full suite 1315 passed, 28 skipped (single-threaded, 15 min beside another job). The tests that describe the draft before the freeze now check what holds at each stage, so the freeze needs no test rewrites.
- **Next:** from 23 December, with the author's login, Phase 1 of the runbook. NEEDS_INPUT 25 is still open.

## Hand-off, 2026-12-13 (late night): A10's tables for the ICML draft

- **`research/paper/icml2027/make_a10_tables.py`** (`65b8c83a`, `af3f631f`) writes `latex/tables_a10.tex`, which `main.tex` inputs; `appendix.tex` places `\AtenAppendix` before "The Eight Coded Studies"; `build.sh` runs it.
  - Until A10's summaries exist, `\AtenAppendix` is empty. The PDF built from the old and the new sources is byte-identical with a fixed `SOURCE_DATE_EPOCH`.
  - With summaries, it adds one table per summary, following PLAN 9.2: Stage A, Stage B, Molmo2's rule reading, prototypes with per-emotion counts and the classifier row, the classifier on the renders, wording, and the cross-model correlations.
  - It refuses a summary not made on A10's frozen design, and any summary while the draft pins no A10 code.
- **Checked:** every key it reads against what `scripts/a10_analyse.py` writes; caption facts against the design block (counts, LibreFace's version, the wordings) and A4's preregistration ("Molmo2 fails G2 to G4").
  - The full appendix, built from test numbers, compiled in a scratch copy with no errors and no overfull boxes; the pages were checked by eye.
  - One bug found: the draft's p format prints p below 0.000005 as "0.". A10.6's binomial p can be near 1e-41, so A10's tables use their own format (<10^-5). No locked table has such a value.
- **Tests:** `tests/test_a10_tables.py`, 6 passed.
- **January:** once A10's code supplement files are known, add them to `make_code_supplement.py`'s allowlist (runbook Phase 4).

## Hand-off, 2026-12-13 (night): the A10 code audit, answered

- **Audit:** an independent, read-only audit of the A10 code found three bugs, five risks and four tests that passed for the wrong reason. Every finding held when checked against the code. All were fixed before any A10 output: commit `5038e452`, DECISIONS row 111, and the draft's section "Settled after the code audit".
- **The bugs:**
  - A3-clip steps without A3's cv2 4.11 overlay and decoder preflight;
  - a pin on the Snoek archive that the cluster sync leaves out;
  - an A10.7 analysis that did not require complete output.
- **The main changes:**
  - Equivalence records are kept per device, outside the block, and `check_scoring` enforces weights, transformers, torch, the CPU route and the device's records.
  - Holm families are fixed in advance (p = 1 for a member that does not finish).
  - A4's Stage B covers only the sets A10 analyses (64,552 cells a model, not 78,096).
  - A10.1 can no longer pass vacuously.
  - The generic runner gives no second BOS token (Gemma, Pixtral).
  - The A10.6 manifest is pinned and its renders are checked against A4's twins.
- **Tests:** `tests/test_a10.py` 52 passed; `tests/test_cuealign_runner.py` 6 passed, 1 skipped; `tests/test_reproduce.py` passed. Design block hash `ba427da7`. The sync list now has 59 files.
- **Runbook** revised to match (`54528c79`). Cluster records now go under `research/reproduction/` and into `scripts/reproduce.py`.
- **The Mac's free disk fell to 2.2 GiB** while other sessions' jobs pushed swap to 7 GB. Nothing large was written here, and only small test files were run.
- **Next:** a second read of the fixes by the same auditor (under way); then, from 23 December with the author's login, Phase 1 of the runbook. NEEDS_INPUT 25 is still open.

## Hand-off, 2026-12-13 (evening): A10 goes ahead, freeze work on the Mac

- **The author's go-ahead:** "please proceed with all jobs required to make this a paper likely to be accepted by icml", in reply to the question on option (a) of NEEDS_INPUT 21. Recorded in DECISIONS row 110; item 21 resolved.
- **Still the author's (NEEDS_INPUT 25):** which project's GPU jobs go first from 10 to 19 January, and whether this project may use `intr`.
- **Done on the Mac, nothing on the cluster:**
  - Design block in `research/PREREG_A10_DRAFT.md`, read by `scripts/a10_design.py`. It pins every frozen file A10 reuses; its open fields (weight hashes, environments, V2 inputs, the classifier's hash, the equivalence record) can only be filled from cluster records.
  - `scripts/a10_run.py` (equivalence, pixel check, prototype manifest and renders, Stage A, Stage B, wording, prototypes, classifier), `scripts/a10_analyse.py` (A10.1 consistency and rule reading, Stage A, Stage B, wording, prototypes, classifier, A10.3), `scripts/a10_fetch.py`, `slurm_jobs/a10_{cpu,gpu,download}.sh` (no account written in any).
  - `tests/test_a10.py`: 30 tests. Each scoring step refuses before the freeze. Stage A cells equal A3's for the same scores. The panel's Stage A analysis rebuilds the locked A3 summary from the locked cells (a binomial p differs in its 14th digit between scipy builds; all else exact).
  - Settled before any output: LibreFace 0.2.0's expression model (eight AffectNet classes; neutral and contempt into "other") is A10.7's classifier, read as the softmax of the scores before its final sigmoid; no prototype AU is dropped; Stage B leaves out A4's blind readouts; A10.4 is outside this freeze.
  - `research/A10_RUNBOOK.md`: the cluster steps from 23 December, with their checks and stop rules.
- **Under way:** an independent audit of the A10 code (freeze checklist step 6, first round). Answered the same night (section above).
- **Next:** answer the audit; then, from 23 December with the author's login, Phase 1 of the runbook.

## Hand-off, 2026-12-13 (later): the review response

- **The author asked** whether the improvements had been carried out, not only prepared. The answer, item by item, is PLAN.md Section 9; the internal review and the response are Section 9.1.
- **Internal review of the draft:** 3, weak reject (soundness 2, presentation 2, significance 2, originality 3). Its main ask, Stage 3 with a prototype positive control on eight or more models plus non-VLM anchors, needs the cluster. Everything else it raised was answered in text or from existing data.
- **New exploratory analyses, each defined in DECISIONS before it ran:** E6 and E7 (row 108); E8 to E11 (row 109), with outputs pinned in `scripts/reproduce.py` and a registry section. Plain reading of all eleven in the appendix.
- **Paper revision** (`15c27f71` to `42741820`): 25 references verified on primary sources and added; new generated tables (natural clips on both inputs with the residualised Stage 2 score, E8, E11, the subset sensitivities, the eight coded studies); Fig. 2b without the "equal" line; Fig. 1 corrected; abstract, introduction, related work, Sections 3 to 6 and the appendix revised. Main text now ends at the foot of page 8.
- **Errors found and fixed in the text:** Fig. 1's delta range and lambda_min values; an appendix sentence that said the crop ordering changes metric by metric (four of five metrics favour Gemma 4 on the crop); a Stage 2 readout sentence that did not match the loader (a clip enters if any answer named an option).
- **Code supplement:** carries E1 to E11 and the compute account; 56 files; clean-folder tests 47 passed, 7 skipped.
- **A10 draft:** adds A10.5 (wording), A10.6 (prototype positive control), A10.7 (a facial-expression classifier anchor) and the natural-item measures for A10.3. Not frozen; waits on NEEDS_INPUT 21.
- **NEEDS_INPUT:** 21 (options now include A10.6 and A10.7), 24 (page count, AI statement, two references to check by eye: the Tsangko byline, and MIME and Used Is Not READ read at abstract level).
- **The Mac's free disk is 6.8 GiB, under the 8 GB floor.** Nothing large was downloaded this session.
- **Next:** the author's answers to items 20 to 24; the cluster (CPU from 23 December, GPUs from 10 January).

## Hand-off, 2026-12-13: an ICML 2027 track

- **The author's instruction (2026-12-13):** make the study ready for submission, with ICML or NeurIPS in mind. Review the advice from another chat, improve on it, plan, and carry the plan out. Keep git up to date as `eddiebullock` with frequent commits.
- **Branch `icml2027`**, cut from `p1-pipeline` at `96cec9e`. PR #136 (`p1-pipeline` into `main`) is still open and unchanged.
- **The plan:** `research/paper/icml2027/PLAN.md`.
  - Section 1 checks the pasted advice against the repository.
  - Three changes from that advice: there is no frame-order null, there is no closed frontier model, and Molmo2 goes through the randomised-cue test.
  - Recommended venue: ICML 2027 (abstract 14 January, paper 22 January, AoE), contribution type "Datasets, Evaluations and Benchmarks". Nature Human Behaviour can only follow the ICML answer, since parallel submission is barred.
- **Records:**
  - DECISIONS 2026-12-13, two entries: the track (row 106), and five exploratory analyses, E1 to E5 (row 107). The analyses were defined before any of them ran.
  - NEEDS_INPUT items 20 to 23: venue and logistics; A10 (Molmo2 through A4 and A9, and a model panel); example renders in figures; a closed model.
- **Nothing frozen changes.** No new model output exists. A10 is a draft and stays one until the author answers item 21.
- **Next steps, in order:**
  1. Run E1 to E5 on the Mac, with tests. Done (9f162b3, de9de88); plain reading in `research/paper/icml2027/EXPLORATORY_RESULTS.md`.
  2. Build the ICML LaTeX draft. Done as a draft (6279f44): `research/paper/icml2027/latex/`, built by `build.sh`, main text ends on page 6 of 8. Every number checked against the registry; the figure and appendix tables are generated from locked outputs; citations recorded in `CITATIONS.md`. Author items in NEEDS_INPUT 24.
  3. Draft A10's preregistration and its generic runner. Done: `research/PREREG_A10_DRAFT.md` (not frozen; waits on NEEDS_INPUT 21) and `cuealign/hf_runner.py`, tested on known logits and on a tiny checkpoint.
  4. Package the toolkit. Done: `cuealign/`, with tests against the locked results (A3 exact; A4 point estimates; all ten decisions; spectra; opt-in, A4's inference to the bit).
  5. Build the anonymised code supplement (plan item T7). Done: `research/paper/icml2027/make_code_supplement.py`; rebuild it on the submission commit.
  6. Fixed on the way: the reproduction inventory now lists E1 to E5 as hash records (its test had failed since they were committed).
  7. Still to do: recheck ICML's submission-process page on or after 15 December; then everything else waits on the author (NEEDS_INPUT 20 to 24) or on the cluster.
- **PR #138** (`icml2027` into `main`) is open and carries this work.
- **Cluster:** off until 23 December 00:00 UTC, with GPU nodes reserved until 10 January. Nothing of this project is queued.

## Hand-off, 2026-11-24

- **PR #135 is merged into `main`.** On your instruction I ran the merge, as `eddiebullock`, on 2026-11-23 at 13:16 (`773ddf0`, a true merge commit). The entry of 2026-11-23 below, which says it is open, is superseded.
- **The cluster connection ended at 07:02 on 2026-11-24.** The watcher on job 41575304 (the 8B check) stopped on the lost connection, as designed. At its last check the job was still pending; its state since then is unknown. Nothing else of this project is queued or running. When you log in again, I check the job and restart the watcher. Under item 19's option (a), nothing follows from the check in this paper.
- **Two Word documents for collaborators**, in `reports/`, built by `reports/build_collaborator_docs.js`:
  - `VLM_face_cues_results_summary.docx`: the headline, a results table, one section per finding with Figures 1 to 6, what it means, the limits, where the paper stands and four questions to discuss.
  - `VLM_face_cues_how_the_study_worked.docx`: the design, each test with its rule, the gates, the safeguards, a timeline and a glossary, in plain language.
  - Every number is copied from the locked text, and the paper's wording rules are kept. Both files pass the Word schema check. Only their first pages could be previewed here, because LibreOffice is not installed.
- **A reading copy of the paper** (title to references, with the figures) was built from `main` at `773ddf0` on 2026-11-23 and published as a private page for the author. It is not part of the repository.
- **Submission check (2026-11-24).** The study is finished for this paper. The paper is not yet ready to submit:
  - Author items: NEEDS_INPUT 9 (code DOI, preregistration record, authors, ethics confirmation, RMET) and 17 (review, title, noise ceiling). The end matter (author contributions, competing interests, acknowledgements, funding) is not written yet.
  - Agent items, waiting on your go-ahead: build the reference list (four venues to confirm; nine cited sources were read below partial level, two of them, [65] and [66], behind an Introduction sentence); check Methods (6,884 words) and the Figure 1 legend against the journal's limits; relabel Figure 1, which still prints route identifiers; rerun the clean-checkout test on the submission commit.
  - The presubmission enquiry needs only the title, the author's details, a sentence on fit and the co-authors' agreement.

## Hand-off, 2026-11-23

- **New at about 11:00: A8 has ended for this paper after Phase A, on your choice of option (a)** ("great proceed with all jobs"; DECISIONS 2026-11-23, row 105; NEEDS_INPUT item 19 resolved).
  - **The deferral was recorded and pushed first** (`88ed58b`), before any delivery or ladder output was read. Qwen3-VL-32B's gates, and its A1, A2 and A4, are deferred past the shutdown by dated note. Gemma 4 31B stays not tested.
  - **Final checks, in the runbook's order:**
    1. Full weights hash: both copies equal their pins (14 of 14, 2 of 2), in jobs 41726553 and 41727362 (`intr`, icelake). The Gemma part of 41726553 never started, because of a shell error in my job command, so it ran alone in 41727362.
    2. Single pull: 22 files copied with sha256 checks. The four gates jobs that ended without a verdict are waived, with the reason, in `a8_pull_manifest.json`.
    3. Delivery and ladder, read by their frozen rules.
  - **What A8 found:**
    - Both models pass A3 (.329 and .316).
    - Qwen3-VL-32B passes delivery on all four routes. Gemma 4 31B passes on `single_face` and `video_face` and fails the token gate on the full frame and the composite grid, as E4B does. Both delivery records equal their siblings' on every field.
    - The frozen readout passes ladder rung 1 on both models (descriptive).
  - **The paper.** Results, Section 8 and the Discussion are filled from the branches drafted before data (main text 4,995 of 5,000 words). Methods and S9 give the detail, and Table 1 has two A8 rows. The enquiry, cover letter, reporting summary and deviation list are updated. `reproduce.py` pins the 23 pulled files.
  - **Still queued:** the 8B check, job 41575304, at no cost. If it runs, I read it once on the cluster by its rule and record it, and nothing else follows in this paper.
- **PR #134 is merged into `main`.** The author merged it on 2026-11-21 at 09:10 UTC (`3678113`, a true merge commit). Its three commits (`f6df4a6`, `88353f9`, `9e6776f`) are authored by `eddiebullock`. The entry of 2026-11-21 below, which says it is open, is superseded.
- **New at 09:35: the 8B check has waited 49 hours, and A8's scored steps cannot run before the shutdown on the free tier. Decision needed** (NEEDS_INPUT item 19; recommended: defer them by dated note and finish the paper with what A8 has).
  - You logged in again at 09:33. Job 41575304 is pending on priority: 173 (age 74, QOS 100, fair-share 0), behind 391 A100 jobs, with no planned start.
  - About 30 of the 74 A100 nodes have been in the `rebuilds` maintenance reservation since 2026-11-18. Paid jobs carry QOS priority 500 against our 100, and age adds about 36 points a day, so the earliest realistic start is early December. The gates and A1, A2 and A4 would each restart at age 0.
  - Correction to the hand-off of 2026-11-21: `intr` allows one job per user at a time, of at most 60 minutes and 3 nodes. So it cannot carry A8's sharded runs at the scale needed (500 to 600 GPU-hours) before the shutdown, besides being too short for the 8B check.
  - Nothing was cancelled or changed; the job stays queued. A watcher reports when it starts or ends, and it stops at once if the connection drops.
- **Checks of 2026-11-23, at `9ead0bc`.** Full suite: 1,177 passed, 26 skipped, 0 failed. Clean-checkout reproduction: 47 rebuilt and matched (Figures 2, 4, 5 and 6, `SOURCES.md` and Table 1 byte-identical), 136 verified by hash, 0 failed, 1 pending (A8). Recorded in `REPRODUCE.md`.
- **PR #135** (the figure relabel and these records) is open: https://github.com/eddiebullock/playground/pull/135. Its commits are authored by `eddiebullock` and dated 2026-11-23.
- **The cluster connection ended at about 22:05 on 2026-11-21** (NEEDS_INPUT item 18, resolved at 09:33 on 2026-11-23).
  - The watcher on job 41575304 (the 8B check) stalled at a fresh login prompt, and on 2026-11-23 it was stopped.
  - At its last good check, about 22:00 on 2026-11-21, the job was still in the queue. Its state now is unknown.
  - A new watcher waits for the login. It reports the job's state as soon as you log in. Nothing else of this project was queued or running.
- **Next on the cluster.** Only the 8B check is queued. When it ends, read it by its rule (DECISIONS 2026-11-17) and record it. Under item 19's option (a), nothing else is submitted for A8 before the shutdown of 2026-12-07 07:00.
- **The figures are relabelled** (IMPACT_PLAN.md, step 9; Section 5, item 9).
  - Figures 2, 4, 5 and 6 print plain names in place of A1, A3, RQ0, RQ1, SESOI, do-effects and route identifiers. Figure 6 names each contrast by its edit and items, beside its ID.
  - They were rebuilt with `--real` from the same locked inputs, and every input sha256 in `SOURCES.md` is unchanged. The legends follow.
  - Two new tests: one checks Figure 6's names against the frozen design, the other fails if a code is printed.
  - The main text is unchanged at 4,863 words.

## Hand-off, 2026-11-21

- **The cluster login is back** (NEEDS_INPUT item 16, resolved about 08:00).
  - `study3` was synced to the 21 pins, and `sha256sum -c` gave 21 OK. The old copies are in `logs/a8_pre_sync_2026-11-21.tar`.
  - The 8B check was submitted at 08:02 as job 41575304 (one whole node, budget 240 minutes). At 08:39 it was pending on priority, and this session's watcher reports its end.
  - Next, in order: read the check by its rule (DECISIONS 2026-11-17); if it passes, run Qwen3-VL-32B's gates; then A8's A3 summary on CPU. See PREREG_A8's dated note of 2026-11-21.
- **A8's A3 summary ran and was read (09:03): both larger models pass A3** (RESULTS_REGISTRY, "A8 A3 face input validity").
  - It ran on CPU under `intr` as job 41578333 in 1 min 31 s, after a plain `icelake` copy waited on priority and was cancelled unstarted.
  - Qwen3-VL-32B: delta .329 (.273 to .388), Holm *P* = .00006. Gemma 4 31B: delta .316 (.243 to .393), Holm *P* = .00006. The Holm family has two models.
  - The output stays on the cluster until the single end-of-A8 pull.
  - Gemma 4 31B stops here (gates not tested). Qwen3-VL-32B waits on the 8B check, then its gates.
- **`intr` cannot run the 8B check or the 32B gates.** The frozen 8B gate run at bfloat16 took 6,258 s on one GPU (G4 alone 5,266 s), beyond `intr`'s 1-hour limit. A timeout would count as "the check fails to run", which ends the deviation under row 102's stop rule, and splitting the gates would be the "second change" that rule forbids. So 41575304 stays in `ampere`. `intr` slices suit A8's later sharded A1, A2 and A4 runs, which resume.
- **Deadline.** Every GPU node is reserved from 2026-12-07 07:00 to 2027-01-10 (`Dec2026-shutdown`).
- **PR #134** (the reframe and today's records) is open. Its merge was blocked by this session's permission settings, so the author merges it. (Merged by the author at 09:10 UTC; see the hand-off of 2026-11-23.)
- **The paper is reframed, on the author's instruction** (`research/paper/v2/IMPACT_PLAN.md`; DECISIONS 2026-11-21; decisions table rows 103 and 104).
  - Headline: matching answers cannot show that a vision-language model reads faces as people do. Randomised cues can, and Gemma 4 shares people's cue effects for basic emotions, replicated on a second sample from the same lab, below human agreement. Qwen3-VL was not shown to.
  - Length: main text 4,863 words (limit 5,000), abstract 150.
  - Seven statements were corrected, each narrower. Nothing else left the paper: every trimmed passage moved word for word to Supplementary Methods.
  - Committed locally on `p1-pipeline` and not pushed. The author reviews it first (NEEDS_INPUT item 17).
- **Next for the paper** (IMPACT_PLAN.md, Section 6):
  - the author's review and choice of title, and whether to compute an exploratory noise ceiling for Results, Section 5 (item 17);
  - relabel the figures;
  - fill A8 within 120 words in Results and 50 in the Discussion.

## Hand-off, 2026-11-20 (new session)

- **Option (b) of NEEDS_INPUT item 14 was adopted on 2026-11-17** (DECISIONS row 102). The device hooks, the launcher setting `DEVICE_HOOKS`, the 8B check's rule and job are merged into `p1-pipeline` (`d93228d`, `3b814ab`) and pinned (21 pins; design hash unchanged). PR #133 carries them to `main`.
- **Gap closed today.** The 2026-11-17 commits cited DECISIONS row 102, but the session ended before the entry, the supplementary decisions table row and the PREREG_A8 dated note were written. They are written now, with nothing decided after 2026-11-17.
- **Blocked on the cluster login** (NEEDS_INPUT item 16). Nothing of this project is queued or running. Next, in order: sync `study3` to the pins and `sha256sum -c`; submit the 8B check (`BUDGET=240m sbatch slurm_jobs/a8_gates_device_check.sh`); read it by its rule; if it passes, Qwen3-VL-32B's gates; A8's A3 summary on CPU.
- **Budget clock.** NEEDS_INPUT item 14 plans A8 to finish before the GPU reservation of 2026-12-07, 17 days from today. A1, A2 and A4 for Qwen3-VL-32B need about 500 to 600 GPU-hours after the gates.

## Hand-off, 2026-11-14 (written 01:38, last refreshed 2026-11-16 21:29)

**New at 21:28 (2026-11-16): PR #132 merged into `main`** (`2a145cc`, a true merge commit): the night's records and item 15. The full suite passed at `2b3725b`, the head merged: 1,154 passed, 26 skipped, 0 failed. Three PRs reached `main` on 2026-11-16 (#130 to #132). My hourly checks have stopped, since everything left needs you: the answer to item 14 and the login in item 15. When you answer, I resume from item 14's plan.

**New at 21:12 (2026-11-16): the cluster connection has ended, so please log in again when you answer item 14** (NEEDS_INPUT item 15).
- The master connection ended this morning, apparently while the Mac slept. The last good check was at 06:03.
- Nothing of this project was running, so nothing is at risk. Cluster checks have stopped until you log in.
- Nothing else has changed, and item 14 is still open.

**New at 02:43 (2026-11-16): PR #131 merged into `main`** (`06aa9d9`, a true merge commit): the overnight check of option (b) in item 14, below. The full suite passed at `267e146`, the head merged: 1,154 passed, 26 skipped, 0 failed.

**New at 02:30 (2026-11-16): if you choose (b) in item 14, its code is ready** (NEEDS_INPUT item 14, "Checked overnight"). Nothing is committed or submitted, and no A8 output was read.
- **The wrapper is written and tested on the Mac, in my scratch folder.** It runs the frozen gate hooks unchanged, each with the positions moved to the device of the tensor it indexes. Revised at 02:59: what they capture now stays where the frozen hooks put it, not all on the first GPU, which could have run out of memory on Qwen3-VL-32B's longest G3 clip.
  - On the gate tests' tiny fake Qwen model, split over two devices, the frozen hooks fail with the cluster's error.
  - The wrapper gives the frozen hooks' values to the bit: all 188 values of G2, G3 and G4.
  - 8 new tests pass, and so do the gate script's 44.
- **Two things item 14 now says that it did not before:**
  - (b) also needs a launcher setting for Qwen3-VL-32B's gates. The design block and its hash stay unchanged.
  - The 8B check would run bfloat16 only. Correction (02:46): it stays at about 7 GPU-hours, not the 3.5 I wrote at 02:30, because the frozen 8B run's float32 stage had stopped at once, so dropping it saves almost nothing.
- **A stop rule, set before anything runs:** if the 8B check fails or differs, or the 32B run stops on another device error, the deviation ends, with no second change.
- **The whole change is on a local branch, `prep/a8-gates-device`** (02:59; not pushed, not merged). It holds the wrapper, the launcher setting, the 8B check's job and its rule, 16 tests, and the re-pinned code hashes, with the design hash unchanged. A8's tests pass there.
- **Cluster at 02:19:** nothing of this project is queued. Your other project's seven `hel-t25` jobs are pending, untouched. Storage is 1,068.3 GB and 991,641 files, 11.7 GB under this project's stop line of 1,080 GB.

**New at 00:41 (2026-11-16): PR #130 merged into `main`** (`012bd25`, a true merge commit): Phase A complete, and the A3 summary held for your decision. The full suite passed at `90c9b4c`, the head merged: 1,154 passed, 26 skipped, 0 failed.

**New at 23:57: A8's Phase A is complete** (launcher status only; no A8 output read).
- **Qwen3-VL-32B's A3 ended ok** after 1 h 58 min on two GPUs (job 41048788).
- **Both models:** delivery, ladder and A3 ended ok. Gates are not tested (rows 99 to 101).
- **The A3 summary (`a8_face_input_validity_summary.py`) waits on your decision in item 14.** It is A8's first scored result, so it stays unrun and unread until the gates deviation is decided, keeping that decision blind to any A8 result.
- No A8 job is queued or running.

**Needs you now (22:30): a decision on A8** (NEEDS_INPUT item 14). Neither large model can run the frozen gate script on CSD3's A100s.
- **Gemma 4 31B:** its adapter assumes per-layer inputs the model lacks. This case was preregistered (lead decision 5).
- **Qwen3-VL-32B:** on two GPUs the script's hooks fail across devices, and on one GPU it ran out of memory (rows 99 to 101).
- **Under the rules as they stand,** A8 ends after Phase A.
- **The alternative** is a device-only deviation for Qwen3-VL-32B, checked first on the 8B sibling. I recommend it, but it is your call.
- **Meanwhile,** nothing beyond Phase A is submitted. A3 for both models and Qwen's ladder are running.

**New at 23:17: PR #129 merged into `main`** (`ec09533`, a true merge commit): Qwen3-VL-32B's gates not tested (row 101) and NEEDS_INPUT item 14. The full suite passed at `ec53ba9`, the head merged: 1,154 passed, 26 skipped, 0 failed. Four PRs reached `main` on 2026-11-15 (#126 to #129).

**Phase A at 23:09 (launcher status only; no output read).**
- **Gemma 4 31B: done.** Gates not tested (lead decision 5). Delivery, ladder and A3 ended ok; A3 took 1 h 16 min on two GPUs.
- **Qwen3-VL-32B:** delivery and ladder ended ok, the ladder in 38 min. A3 is running (job 41048788, started 21:58). Its gates are not tested unless you choose the deviation in NEEDS_INPUT item 14.
- **Next, whatever you decide:** once Qwen's A3 ends, the A3 summary step can run on CPU (`a8_face_input_validity_summary.py`) under A8's reading rules.

**New at 22:44: PR #128 merged into `main`** (`944f2ce`, a true merge commit): Phase A's first outcomes and rulings (rows 99 and 100). The full suite passed at `5aadea6`, the head merged: 1,154 passed, 26 skipped, 0 failed.

**New at 22:12: Phase A, first outcomes (mechanics only; DECISIONS 2026-11-15, row 100).**
- **Delivery ran for both models** (job 41048789): both launcher records say ok. The outputs are not read yet.
- **Gemma 4 31B's gates are closed as not tested.** The retry stopped exactly as the first attempt did. Two attempts, none ok: no gate result. By lead decision 5, Gemma 4 31B does not run A1, A2 or A4. Its A3 and ladder are running.
- **Qwen3-VL-32B's gates stopped too, but because of my two-GPU setting** (row 97), not the model. The frozen gate script's layer hooks index each layer's output with positions held on the first GPU, and with the model split over two GPUs the second GPU's layers fail.
  - The frozen siblings ran this script on one GPU, so the retry runs on one GPU with 240 GB of host memory (job 41051063, submitted 22:12).
  - If it fails too, the frozen gate script has no setting on this hardware that runs Qwen3-VL-32B, and its gates count as not tested. A8 would then have no model for A1, A2 and A4.
- **Two GPUs stay for the other steps.** A3, delivery, ladder, A1, A2 and A4 run frozen scripts with no layer hooks.
- **Running:**
  - 41048787: Gemma's A3;
  - 41048788: Qwen's A3 and ladder;
  - 41048790: Gemma's ladder;
  - 41051063: Qwen's gates retry, queued.

  A watcher reports each job's end.

**New at 22:05: PR #127 merged into `main`** (`3d7fdd2`, a true merge commit): A8's equivalence result and the end of its Freeze checklist (row 98). The full suite passed at `4cb7d7a`, the head merged: 1,154 passed, 26 skipped, 0 failed. The ruling below (row 99) goes into the next PR.

**New at 21:50: Gemma 4 31B's gates stopped in the frozen gate script; one retry and the rest of Phase A are queued** (DECISIONS 2026-11-15, row 99; PREREG_A8, dated note).
- **What happened.** The first job (41047243) passed all the launcher's checks and loaded Gemma 4 31B on two GPUs, then stopped on its first forward pass, after 443 seconds. The frozen gate adapter for `gemma4` assumes per-layer inputs. Gemma 4 E4B has them; Gemma 4 31B does not (`hidden_size_per_layer_input` is 0).
- **What the design says.** Lead decision 5: if the frozen `gemma4` gate adapter cannot run on 31B, there is no gate result, and the model is ineligible for A2 and A4 (and, by the stop rule, for A1). No code changes.
- **One retry, as the rules require.** A step counts as not tested only after two attempts. The retry runs at the same settings in job 41048790 and is expected to stop the same way. The first attempt's gate file, which has no verdict, was moved aside unread.
- **The rest of Phase A was submitted at 21:47**, as four whole-node `gpu2` jobs with two steps each:
  - 41048787: Qwen's gates and Gemma's A3;
  - 41048788: Qwen's A3 and ladder;
  - 41048789: both models' delivery;
  - 41048790: Gemma's ladder and its gates retry.

  A watcher reports when any of them ends.
- **What it means for the paper.** If the retry stops the same way, A8 tests one new model end to end, Qwen3-VL-32B. Gemma 4 31B then contributes A3, delivery and ladder only. A8's report states this under lead decision 5.

**New at 21:30 (2026-11-15): A8's equivalence test passed, its code-pin step is complete, and its first job is running** (DECISIONS 2026-11-15, row 98; PREREG_A8, dated note).
- **The CSD3 connection was back at 21:25**, after your login (NEEDS_INPUT item 13, resolved). It had been down since the Mac slept at 21:51 on 2026-11-14.
- **The equivalence test passed in both conditions.** Job 40990285 had ended COMPLETED at 22:02 on 2026-11-14. In real and in mismatch, the two frozen runs were identical (6 of 6 records), and the merged shards were identical to them (6 of 6). Rule `a1_gpu_rule` is met, so A1 on A8's models runs in shards, as planned. The held copy 40399722 is cancelled.
- **The code in `study3` now matches the pins.** 13 files were copied (old copies archived in `logs/a8_pre_sync_2026-11-15.tar`), and `sha256sum -c` gave 17 of 17 OK.
- **The two model symlinks that the design names were created** (`a8_models/qwen3vl`, `a8_models_gemma/gemma4`). The preflight passed for both models.
- **First A8 job: 41047243**, Gemma 4 31B's gates alone, two GPUs, 240 GB, budget 700 minutes. It was submitted at 21:28, given gpu-q-16 at 21:29:36, and began running at 21:35:04, once the node was configured. So whole-node `gpu2` jobs start as fast as the `intr` ones did. It stopped at 21:42 (block above).
- **Not copied to the cluster:** today's dated note in `PREREG_A8_DRAFT.md`, since the launcher reads that file while A8 jobs run. The design block and code hashes are the same in both copies.
- **Storage at 21:26:** 1,067.6 GB and 991,453 files, under the stop lines (1,080 GB; 1,040,000 files).

**New at 02:07: PR #126 merged into `main`** (`a15b77a`, a true merge commit): A8's code pins, the whole-node wrapper and Phase A's run settings (rows 96 and 97). The full suite passed at `86c6c30`, the head merged: 1,154 passed, 26 skipped, 0 failed.

**New at 01:25: A8's run settings for Phase A** (DECISIONS 2026-11-15, row 97). The launcher has no smoke mode, so A8's timing smokes are its first launcher runs, read for mechanics only. First job: Gemma 4 31B's gates alone. Then every Phase A step of both models with two GPUs, in whole-node `gpu2` jobs through `a8_node.sh` (gates with 240 GB of host memory): on one GPU the 32B model's weights leave about 13 GB, and a step that runs out of memory loses one of its two attempts. About 55 GPU-hours against 28. A1's, A2's and A4's settings follow Phase A by dated note.

**New at 01:20: A8's code is pinned, locally** (DECISIONS 2026-11-15, row 96; PREREG_A8 dated note). "Code hashes" holds the 17 files of A8's Code table, with the whole-node wrapper and its tests added. Three tests in `tests/test_a8.py` that asserted the section was pending now check the pins instead. 105 passed, 1 skipped. Still to come on the cluster: sync and `sha256sum -c` in `study3`, the equivalence result, then the timing smokes and run settings.

**Prepared at 00:24, not used yet: whole-node A8 jobs** (`slurm_jobs/a8_node.sh`, tests in `tests/test_a8_node.py`, 29 passed after per-slot memory was added).
- **What.** One Slurm job on a whole node runs up to four A8 launcher steps at once, each on its own GPU, through the unchanged `a8_job.sh`. The launcher's checks, commands, outputs and records do not change.
- **Why.** `a8_job.sh` asks for one GPU, and one-GPU jobs have waited for days. Each Phase A step must also finish inside one job: a step stopped part-way counts as a failed attempt, and two make it "not tested" (rule `not_tested_after_retry`). The 32B model's gates take about 6.6 h, so they need a 12-hour `gpu2` job, not a one-hour `intr` one.
- **Gap found.** The launcher has no smoke mode, so A8's timing smokes are not set up. The plan is to read the first launcher runs for mechanics only, and to set A1's, A2's and A4's shard and GPU counts by dated note after Phase A. That needs its own dated note at the code-pin step.
- **Next, once the cluster is back:**
  1. Read the equivalence test.
  2. The code-pin step. It must also change the three tests in `tests/test_a8.py` that expect the pins to be empty, and it adds the new wrapper and its tests to A8's pinned code.
  3. A one-off probe of whether a whole-node `gpu2` job starts as fast as the `intr` ones did (a job that runs `nvidia-smi` and ends; under 0.5 GPU-hours).
  4. The first launcher run, Gemma 4 31B's gates alone, read for mechanics.

**New at 00:15 (2026-11-15): PR #125 merged into `main`** (`76bf636`, a true merge commit). It carries the two scheduling changes to A8's equivalence test (rows 94 and 95) and the records to 22:36. The full suite passed at `6bd4cd7`, the head merged: 1,123 passed, 26 skipped, 0 failed.

**New at 21:45: A8's equivalence test finishes in a second job** (DECISIONS 2026-11-14, "A8's GPU equivalence test finishes in a second job after the first hit its time limit"; decisions table row 95).
- The whole-node job 40986052 started at 20:42 on gpu-q-41. In both conditions both frozen runs ended with exit 0 (by 21:36). It then reached its one-hour limit at 21:42:59, during the shard runs. No merge or comparison ran, so there is no verdict yet.
- My time estimate was wrong: a frozen run took 19 to 27 minutes, not about 10, so a condition needs about an hour of steps.
- Job 40990285 (submitted 21:45, whole node) runs what had not finished in each condition: both shard runs, the merge, the comparisons and the report. The driver issues the first driver's last three commands unchanged (checked with stubs; commit `5909d15`). The frozen runs are kept. All of the first job's shard folders, including one finished shard, were moved unread to `results/a8/equivalence_timeout_40986052/` on the cluster. Expected: about 25 minutes of steps.
- 40399722 stays held. A watcher reports when the job ends; then the reports are read, `a1_gpu_rule` is applied, and the code-pin step follows.

**At 20:35: A8's equivalence test was resubmitted as a whole-node job** (DECISIONS 2026-11-14, "A8's GPU equivalence test asks for a whole node's four GPUs"; decisions table row 94).
- **Why.** The two-GPU job 40969184 had waited 6 h 33 min and was 12th of 15 in `intr` at 20:27. Every job running on `ampere` held all four GPUs of its nodes. Jobs asking for one or two GPUs have waited for days; the oldest has waited since 2026-11-11. All 24 of this project's `intr` jobs on 2026-11-13 and 14 asked for four GPUs per node and started 0.3 to 8.5 minutes after submission.
- **What changed.** Only the request: four GPUs, four tasks and 500 GB, the A4 slices' shape. The two one-GPU steps, driver, items and reading rule are unchanged, and two GPUs stay idle. It costs at most 4 GPU-hours against 2.
- **Now.** 40969184 was cancelled while pending; the new job is 40986052, submitted 20:35. The wrapper on the cluster matches the commit (`58a98fd`, sha256 `b180e6b1...`). 40399722 stays held. A watcher reports when the job ends.
- Row 93, also new, gives your 18:45 go-ahead its row in the decisions table, which it lacked.

**Your go-ahead at about 18:45** ("proceed with all"; DECISIONS 2026-11-14, "The author's go-ahead for all of A8 and for the next length cut").
- **A8** now runs through all its phases under its own budget and stop rules, with no further go-ahead after Phase A. I took the go-ahead to cover the A8 reading decision of 2026-11-13 that was left for your review; you can still overrule it before A8's freeze.
- **Length cut 6 is applied.** Results 6b, 7 and 9 keep their headlines, decisive values and exceptions, and their per-model detail moved word for word to Supplementary Methods S7, S8 and S10. The Discussion's opening and RQ1 sections lost their restatements of the Results. No claim, number or disclosure left the paper.
  - Prose only, the main text is now about 7,080 words, against about 7,430 before the cut (the 13:56 script, which also counts rule notes, gives 7,875 against 8,229).
  - That leaves about 2,100 words over 5,000. Further cuts are yours to choose; the candidates and their sizes are in `paper/v2/outline.md` ("Recount 2026-11-14, after cut 6").
- **The queue, as you asked (18:44).** Our only jobs are A8's equivalence test (40969184, `intr`, waiting; replaced at 20:35 by the whole-node job 40986052, above) and its held `gpu2` copy (40399722). Ahead of the test: 11 GPU jobs of other users in `intr`, some waiting since 2026-11-12.
  - The scheduler ranks `intr` jobs by age and by the user's past usage. This cluster never decays usage (`PriorityDecayHalfLife` 0, no reset), our fair-share factor is 0 after the A4, A2 and A9 runs, and our test is the newest job, so it ranks last.
  - Of the 74 `ampere` nodes, 23 were running jobs, 32 were powered down and 17 in maintenance; 788 jobs were waiting for them.
  - So each A8 job may wait a day or more, and A8 may not finish before the shutdown. The group's GPU account has 2,478 GPU-hours left (`mybalance`), and A8 would use roughly 700 to 1,200.


**A4 is done and analysed, once, by its frozen code** (RESULTS_REGISTRY, "A4 confirmatory analysis (2026-11-14)"; Results, Sections 5 and 6; Figure 5).
- **Gemma 4: Aligned on basic labels, Mixed on conversational states.**
  - Residual CEA on basic labels: WC .386 (95% CI .372 to .397) and EA .516 (.497 to .535).
  - Conversational states: EA Aligned at .369 (.348 to .385); WC not aligned on these renders, at .025 (upper bound .053 after correction for reliability).
  - All gates passed. No interval reaches the human WC to EA reference (.780 basic, .732 conversational), so Gemma 4 is not human-level.
  - Weak point: conversational EA falls below .30 on the detector-confirmed families (.158) and on the amplitude sets (.170 at 0.75 times, .297 at 1 times). This is reported beside the primary, which it does not replace.
- **Qwen3-VL: Inconclusive on both tasks.** It failed the domain gate V4 on basic WC, conversational WC and conversational EA, and also the configuration gate V3 on conversational WC. Basic EA passed every gate but spans both floors (.264; corrected upper bound .306).
- **Behaviour against cue effects:** they come apart in size, not in sign. Where Gemma 4 is aligned, its output correlation with people (.14 to .23) is less than half its residual CEA.
- **Written into the paper:** Results 5, 6 and 8; Discussion "RQ1 under randomisation" (step 4.3); Methods "Runs"; Figure 5 (checked by eye); Table 1; registry rows; and `reproduce.py`, where the four A4 records are hash-pinned and Figure 5 is a rebuild step. The clean-checkout check of those steps passed: 12 rebuilt and matched, 4 verified by hash.
- **How it ran.** Nine one-hour `intr` slices from 18:22 to 01:02, which you allowed at 17:50.
  - From 22:46 the slices took up to three nodes, `intr`'s per-user limit, which cut about three hours.
  - All 24 shard files hold exactly their planned cells (157,892), all ok.
  - All 24 `gpu2` tasks were held, then cancelled without running, and are waived in the pull with the DECISIONS entry as the reason.
  - Pulled at 01:07; pre-run check and analysis 01:07 to 01:26 (`research/reproduction/a4_run_note.json`).

**A9 is done and analysed too, once, by its frozen code** (RESULTS_REGISTRY, "A9 confirmatory analysis (2026-11-14)"; Results, Section 6b).
- **Gemma 4: Aligned** on Liu et al.'s second human sample: residual CEA .483 (.469 to .496). In the wording fixed before data, it "replicated on a second human sample (same lab and generator)". It is not human-level by the Liu against Snoek reference (.690).
- **Qwen3-VL: Not aligned on these renders.** Residual CEA was .230 (.189 to .269) and the corrected upper bound .273. It is above chance (Holm *P* = .037) but below the smallest value of interest. Every gate passed here, including the domain gate it failed in A4. Replication is "not testable", because its A4 basic WC decision was Inconclusive.
- How it ran: two timing smokes and 24 scored shards, in five combined slices beside A2's (02:01 to 06:30). It was pulled at 06:33; the pre-run check and analysis ran 06:33 to 06:34.
  - The local pre-freeze copy of A9's manifest was byte-identical to the pin. It was moved to `results/a9_local_premanifest/` so that the pull could write the cluster's copy.
- Written into the paper: Results 6b and 8, the Discussion (A9 branches), Table 1 (A9 column) and `reproduce.py` (A9 records hash-pinned).

**A2 is done and analysed (12:26 to 12:28), and A5 after it (12:32)** (RESULTS_REGISTRY, "A2 confirmatory analysis (2026-11-14)" and "A5 confirmatory analysis (2026-11-14)"; Results, Sections 7 and 10; Figure 6).
- **A2:** every gate passed on both routes for both models.
  - On a single face, masks and frequency filters matched the human-derived predictions on 5 of 10 contrasts for Gemma 4 and 4 of 10 for Qwen3-VL, three per model at *P* < .01.
  - Frame-order changes matched nothing, and Gemma 4 had one Opposes (P12, not at .01). No Null.
  - Sensitivity: only P1 (the mouth mask on Happy) holds on both models in every sensitivity.
- **A5:** the evidence class (the only confirmatory claim) is Shown on all four model-and-route cells. Balance, descriptive, is Even for Gemma 4 and Face for Qwen3-VL.
- **Written into the paper:**
  - Results 7, 8 and 10;
  - Figure 6 (checked by eye) and Table 1 (complete);
  - the Discussion: opening paragraph assembled, RQ2 and RQ4 branches picked;
  - the Abstract, complete at 149 words;
  - Supplementary Methods S8, "A2 results in full";
  - `reproduce.py`, where A2's and A5's records are hash-pinned and Figure 6 is a rebuild step.
- The frozen A2 run printed a numerical warning from its fill check. Traced with the frozen functions, it changes no verdict (registry note).

**A7 Stage 1 is done and analysed, once, by its frozen code (13:13)** (RESULTS_REGISTRY, "A7 Stage 1 route arm (2026-11-14)"; Results, Section 9; Supplementary Methods, Section S10).
- **How it ran.** Your option (a), one whole `intr` job.
  - The first run (40966325, 12:28 to 12:33) wrote 400 rows, all "failed: video_unreadable". A7's runner defaults its data root to the project root, its pinned job script passes none, and the clips are under `data/eu_emotions`. No clip was loaded, so no model output existed.
  - This was documented before the rerun as a deviation (DECISIONS 2026-11-14; PREREG_A7 dated note; decisions table row 90): a copy of the pinned job script that adds only `--data_root data/eu_emotions`. The failed rows are kept unchanged in `results/a7_path_fault/` on the cluster.
  - The rerun (40966694, 12:41 to 13:12) wrote 1,640 rows, all ok. The four `gpu2` tasks were cancelled without running and waived in the pull. Pulled at 13:13; pre-run check and analysis 13:13.
  - A7's cells agree with A2's on the same 200 items to within .00005 in every word log-probability, so the rerun read the clips A2 read.
- **Result.** Every precondition passed on both models, and the joint eyes-and-mouth edit had an effect (TE -3.36 and -3.07 nats).
  - Route-arm verdicts (confirmatory, a secondary split of the complete exit cut): Gemma 4 **Carried by B** (the per-layer input at image positions); Qwen3-VL **Both blocks** (main visual tokens and DeepStack injections).
  - The interaction riders, Additive and Synergic, are descriptive.
  - The same verdicts held in six of seven sensitivities. The seventh, the whole-judgement RMS readout, is Inconclusive on both, because the RMS cannot be negative and the frozen effect rule needs the (negative) mask fills to share its sign.
  - The token arm and RQ3 are not testable, as Stage 0 had already shown.
- **Written into the paper:** Results 9, the Discussion's RQ3 branch, the Methods clause "A7 Stage 1 runs", Supplementary Methods S10 (the route arm in full), registry rows, and `reproduce.py` (A7's five records hash-pinned; A8 is now the only pending output).

**Merged into main:** PR #122 (`c281bec`, 13:45) with A2, A5 and A7 Stage 1; then PR #123 (`62fc542`, 15:12) with the corrections after the independent check and the refreshed submission pack. Then PR #124 (`1b3829c`, 19:16) with your go-ahead's record and length cut 6; full suite at `d98266d`, its head: 1,123 passed, 26 skipped, 0 failed. Full suite at `ee4dd83`, the head of #123: 1,123 passed, 26 skipped, 0 failed. Clean-checkout reproduction at `ee4dd83`: 5 rebuilt and matched, 26 verified by hash, 0 failed.

**Independent check of today's text, done (14:52).** A separate reader checked Results 7 to 10, the new Discussion branches, the Abstract, S8, S10, Table 1 and the Figure 6 legend against the registry, the locked outputs and the preregistrations. Every number matched. It found wrong claims, rule breaches and omissions; each was checked against its source and corrected (commit `dcf6dc9`; DECISIONS 2026-11-14, "Independent check"). The main ones:
- Qwen3-VL's P5 also survives every sensitivity.
- The sentence on shuffling overstated a human result; it now gives the licensed reason.
- "Not robust to this null" is now attached to every A2 verdict that holds only at .05.
- The Abstract's A2 sentence now carries its scope (basic labels, single faces); the Abstract is 147 words.
- A2's option-bridge and human-modal readouts, and A5's intervals, E*/D, H1 and H2, are now reported, as the preregistrations require.
- A7's route-arm verdict moved to the supplement, where A7's reporting table puts it.
- One gap in A7's frozen code is disclosed: a descriptive rider (hybrid distance) the design names was never written by the runner (decisions table row 92). No verdict depends on it.

**What is left.**
- **A8** only. Its Freeze checklist is complete (2026-11-15, rows 96 to 98). Phase A is complete (2026-11-15, 23:57): delivery, ladder and A3 ended ok for both models. Neither model's gates were tested: Gemma 4 31B's because of its frozen adapter (row 99), Qwen3-VL-32B's because the frozen hooks failed on two GPUs and memory ran out on one (rows 100 and 101). So under the rules as they stand, A8 ends after Phase A. A device-only deviation for Qwen3-VL-32B is your choice (NEEDS_INPUT item 14), and its code is ready (02:30). Whatever you decide, A3's summary runs next; it is held until then. Under (b), the 8B check follows, then Qwen3-VL-32B's gates, then A1, A2 and A4, with settings set by dated note. Every GPU node is reserved from 2026-12-07 07:00.
- **Storage, watch item (2026-11-16, 02:19):** `/rds-d7/user/eb2007` holds 1,068.3 GB (soft quota 1,099.5, hard 1,209.5) and 991,641 files (limit 1,048,576). This project's stop line is 1,080 GB or 1,040,000 files. The file count is close to where another project's job filled it on 2026-11-09 (DECISIONS 2026-11-09). Nothing of this project is writing now. Unchanged at 06:03, the last check before the connection ended (NEEDS_INPUT item 15). Your other project's seven `hel-t25` jobs were cancelled at 04:49 by your own account (uid 45710, which all your agents share); this project did not cancel them. Nothing of yours was queued at 06:03.
- **The Mac's disk, watch item (05:03):** 8.1 GiB free of 460 GiB (99% used; 7.2 GiB at 03:03). My scratch folder holds 168 MB, so the space is used elsewhere. The full suite and the clean-checkout check need some room. I have not deleted anything outside my scratch folder.

**Only you can do these:**
- Unchanged from yesterday (items below): the ethics confirmation; at submission, the Zenodo DOI and authors; optionally, the GitHub Support purge.
- New: any length cut beyond cut 6 (outline, "Recount 2026-11-14, after cut 6").

## Earlier hand-off, 2026-11-13 (written 05:35, last refreshed 23:13; kept for reference)

**New at 17:50: you allowed the `intr` QoS for this project** (DECISIONS 2026-11-13).
- Its limits, read with each field named: jobs of at most 1 h, and one job per user at a time, pending or running, of up to 3 nodes. It adds 10,000 priority points, against 100 for `gpu2`.
- As submitted, only the two A9 timing smokes (30 min) and the four A7 Stage 1 tasks (59 min) fit. A2 (12 h), A4 (6 h), the A9 scored runs (6 h) and the A8 check (4 h) do not.
- It is not an empty lane. At 17:58, 11 other users' `intr` jobs were waiting on the A100s, the oldest since 2026-11-11, but this user's own `intr` jobs (`hel-*` yesterday, `cas_*` today) started within 1 to 8 minutes.
- A9 smoke 40843619 moved to `intr` at 17:55, with the same job, script and 30-minute limit. The rest follow one at a time.
- A4's runner resumes a shard where it stopped (`scripts/a4_run.py`), and the pre-run check needs only the planned cells in each shard file. So A4 can run in one-hour slices on `intr` with no change to frozen code (DECISIONS 2026-11-13, second entry).
- Since 2026-11-12 13:26, no 1-GPU `intr` job on the A100s has started, ours included, while single-node 4-GPU `intr` jobs started within minutes. So at 18:17 the A9 smoke went back to `gpu2`, with its age unchanged, and the first A4 slice went in: job 40920485, Gemma shards 0 to 3 on one node, 52 minutes each, through the unchanged `study3_a4.sh`. Those four shards' `gpu2` tasks (40589226_0 to _3) are held, so no two runs write one file.
- **How the slices continue:** a loop on the Mac (scratchpad `a4_chain.sh`, under `caffeinate -i`, started 18:40) waits for each slice to end, then runs `research/scripts/a4_intr_next_slice.sh` for real. That script reads mechanics only (line counts, non-ok status counts, partial lines, mean seconds; no score field). It holds the `gpu2` task of each shard it slots, cancels the held task of each complete shard, and submits the next slice.
  - The loop stops and tells me on: a slice not ending COMPLETED, a planner STOP, fewer than 1,000 new lines in a slice, SSH failures, or no new job ID.
  - By hand, from the Mac: `ssh <host> 'DRY_RUN=0 bash -l -s' < research/scripts/a4_intr_next_slice.sh`. Only one `intr` job may exist at a time.
  - **Rate (measured over the first full slice):** about 1.6 cells per second per shard, after about 6 minutes of model loading. Shards hold 6,281 to 6,899 cells, so each takes two slices, the second about half-length.
  - **New at 22:19: a slice may take up to three nodes** (DECISIONS 2026-11-13, "A4's and A2's slices may take up to three nodes"). That is `intr`'s per-user limit, and the planner takes only nodes that are idle when it plans. Only the planners changed; each shard still runs as its own one-GPU step, exactly as before. All twelve Gemma shards were complete by 22:44. At 22:46, slice 40938356 started all twelve Qwen shards on three nodes (gpu-q-3, gpu-q-4, gpu-q-47), four one-GPU steps per node, about a minute after submission. Qwen runs at about 1.0 cell per second per shard, against Gemma's 1.6, so its shards need three slices: A4 should be done around 01:00, against 03:30 to 04:00 on one node. `MAX_NODES=1` in front of a planner run restores one-node slices.
  - **Risk:** the loop needs this Mac awake and the SSH connection up. `caffeinate` stops idle sleep, not a closed lid.
- **A2 and A9 follow A4 on `intr`, in the same slices** (DECISIONS 2026-11-13: "A2's full-run shards may run in one-hour slices" and "A9's smoke and scored shards may run in one-hour slices beside A2's"):
  - `slurm_jobs/study3_intr_slices_mixed.sh` runs one slice. Its A2 slots go, unchanged, to A2's own wrapper (`study3_intr_slices_a2.sh`), which applies A2's torn-line rule (A2-2), with a log, and runs the pinned `study3_stimulus_interventions.sh` (sha256 `1c8d22ea...`) with the full run's settings. Its A9 slots run the pinned `study3_a9.sh` with the queued arrays' settings.
  - `research/scripts/mixed_intr_next_slice.sh` plans each slice: A2's six shards first, then A9's two timing smokes, then A9's scored shards.
  - A9's scored shards run only for models listed in `results/a9/scored_slices_models.txt` on the cluster, and only after that model's smoke is complete and ok. Since 23:49 the list holds Gemma 4 and Qwen3-VL. Both are eligible under RQ0 and A4's gates, which were locked on 2026-11-12 in `research/reproduction/a4_gates.json` and need nothing from A4's own analysis (DECISIONS, A9 slices, update 23:49). So the first slice after A4 carries A2 and the smokes, and later slices carry A2 and A9's scored shards.
  - A2 has six shards of 2,349 cells, 4 to 6 GPU-hours each, so about 6 to 8 slices. A9 has 24 shards of about 3,000 cells; at A4's rates each should take one or two slices, beside A2's.
  - A sequencer on the Mac waits for the A4 chain to end. If A4 ends with every shard complete, it starts the mixed chain (scratchpad `intr_chain.sh` with the mixed planner). If A4 stops for any other reason, nothing starts.

**Done this morning on your instructions (about 09:15):**
- **Item 10: your notes file is off the public branch.**
  - `p1-pipeline` was rebuilt without it and force-pushed; the new tip is `f37beae`.
  - Every other change is kept, including all of today's commits, with the same messages and dates. Only the commit IDs changed, and the documents now cite the new ones.
  - Your local `notes/notes.txt` is unchanged.
  - The old history is kept on your Mac only, in the local branch `backup/p1-pipeline-before-notes-removal`.
- **Item 11:** [1] recoded to "no" on option sets. Figure 1 rebuilt (DECISIONS 2026-11-13).
- **Merged into `main`:** PR #114, true merge commit `ee3913a`, then PR #115 (`da95a75`, 11:48) with the later records, then PR #116 (`d1d1246`, 16:58) with the two length cuts and the afternoon records, then PR #117 (`40f38e9`, 17:58) with cut 3, then PR #118 (`4419db4`, 20:21) with the `intr` slice tooling and the evening's records (full suite at `555ff91`: 1,096 passed, 26 skipped, 0 failed). Today's commits now count on your GitHub contribution graph.
- **Ethics:** you said the ethics position is fine, so Methods ("Human data") and the reporting summary now carry the recommended statement. It says no separate ethical approval was required, because the study recruited no participants and used only existing materials under their permission or licence terms. It is marked provisional, for you to confirm before submission.

**Only you can do these** (details in `research/NEEDS_INPUT.md`):
1. Later, before submission: confirm the provisional ethics statement with your institution (Methods, "Human data"; reporting summary; NEEDS_INPUT 9).
2. At submission (item 9): the Zenodo DOI for the code; an OSF deposit of the tagged preregistrations, if wanted; authors and affiliations. The Snoek group's reply is still awaited (item 8). Nothing waits on it.
3. Optional (item 10): GitHub keeps the old commits reachable by their IDs until it purges them. To remove them sooner, ask GitHub Support.
4. To review, not urgent: a reading decision I made overnight for A8 (dated note at the end of `research/PREREG_A8_DRAFT.md`; DECISIONS 2026-11-13).
   - A2's and A4's rulings of 2026-11-12 now apply to A8's runs of the same analyses, so A8 rows are read like the frozen rows above them.
   - One A8-specific choice: A8's hashed command fixes the A4 cells folder, so non-finite rows are filtered in place, with the originals kept unchanged in a subfolder the analysis does not read.
   - It is pre-data with no hash change.
   - An independent review of the night's A8 code then found real problems, all now fixed. One was a regression I had introduced. The addendum at the end of the A8 prereg lists them.
   - A8's next step is its code pins (Freeze checklist item 2). That step also needs the GPU equivalence test (40399722), which is still queued.
   - You said to proceed, so I will take the step when that job has run, unless you object to the note first. If you object after the pins, the change is still possible as a dated pre-data deviation.
5. To review, not urgent: the paper is too long. Recount at 13:56 on 2026-11-14, with every result but A8 filled and cut 1 applied: about 7,975 words, against the journal's limit of 5,000 (outline, "Length check").
   - The cut plan is in `research/paper/v2/outline.md` ("Length check"). No cut changes a claim, a number or a disclosure.
   - Its biggest choice: the numbered Limitations list (963 words) moves to the Supplementary Information, and the Discussion keeps a paragraph of about 250 words.
   - I will apply the plan when the text is assembled after the results, unless you would rather keep the list in the main text. The cuts would then have to come from elsewhere.

**Cluster: nothing of ours started overnight, and nothing failed.**
- Every job is pending on priority, and Slurm gives no start estimate:
  - A2: 40468625, 40468626
  - A4: 40589226, 40593824
  - A8 equivalence: 40399722
  - A7 Stage 1: 40795186, 40795187
  - A9 smokes: 40843619, 40843620
  - A9 scored runs: 40863756, 40863757
- Why they wait (corrected at 11:20; I had misread the free-tier limit overnight, DECISIONS 2026-11-13):
  - The A100 partition is full, and every tier shares it. At 11:16, 46 of its 74 nodes were busy, 17 were in maintenance, 1 was down, 1 was powering up and 9 were powered down with no recent use. Even interactive jobs at priority 10,000 were waiting.
  - The free tier's 32-GPU limit is per user, not shared by all SL3 users as I wrote overnight. It is not what holds us back.
  - 381 pending jobs ranked above our oldest (2,405 tasks counting each array task). 233 are paid-tier: their tier adds 500 points to priority, against our 100, so a newly submitted paid job ranks above ours until ours has aged about 11 days.
  - Our priority grows only with age, about 1.5 a hour; our oldest jobs were at 208 at 11:16, about 73 h of counted age.
  - Fair share adds little to anyone here: at most 48 points among the jobs above ours. Ours is 0 because your user has used 891 GPU hours on this account since 2026-10-16 (CASCADE `cas_*` 709, this project 168, `hel-*` 14). I have not touched the other projects' jobs.
  - Our past starts all came from backfill; a 12 h task submitted on 2026-11-04 waited about 4.4 days.
- Nothing more could be done for free until 17:50, when you allowed the `intr` QoS (top of this hand-off). The A2 and A4 time limits stay as they are on `gpu2`, because a TIMEOUT would cost days in the queue.
  - The free CPU allocation (199,744 h) is no way round it either (checked 14:29). A8's preregistration pins the A100, and A2's and A7's costs were measured on A100 in bfloat16. By my estimate, CPU inference would be 10 to 100 times slower, and its numbers would not match the GPU runs.
- **Risk:** every GPU node is reserved from 2026-12-07 07:00 to 2027-01-10 (`Dec2026-shutdown`), and A8 can start only after A2 and A4 finish.
  - A8's own dated-note rule defers whatever cannot finish, A4 first.
  - A8 can add only a statement of scope, so no frozen verdict depends on it.

**Done overnight** (dated entries below; reasons in DECISIONS):
- **A9:**
  - Timing smokes and scored runs submitted. The scored runs went in before their smokes ran, to gain queue age; nothing was read (DECISIONS 2026-11-13).
  - A9's pre-run check now enforces replication rule (ii).
- **A7 Stage 1:** added to the Phase 3 runbook, with its own pre-run check.
- **A8:**
  - An audit of its path from launch to paper found three faults in A8's own code. The worst: the natural-clip step could never have finished. All three are fixed with tests, before A8's code is pinned.
  - I also wrote the dated note in item 5, an A8 pre-run check, an A8 runbook (ROADMAP Part 3) and a `pull a8` command.
  - An independent review of that code found more problems, now fixed (DECISIONS 2026-11-13).
  - The pending equivalence job (40399722) runs from its own copy of the A8 sharding code. That copy is byte-identical to the code to be pinned, so its result will count.
- **Phase 3 rehearsal:** run end to end on synthetic cells for A4, A9 and A7. A4's real analysis should take minutes.
- **Found and fixed before any data:**
  - A8's `a4_analyse` step could not have run. The Snoek archive is now on the cluster at its pinned hash.
  - A test-order fault in the suite.
- **Paper:**
  - Independent draft review (41 findings) applied, except citation renumbering (left for the pre-submission pass) and item 11.
  - Results sections 5, 6, 7, 9 and 10 and the Discussion drafted for every outcome, before any of their data.
  - Table 1 and the A7 Stage 0 table built.
  - Deviations table, 80 rows.
  - Submission pack: software versions, ethics draft, code availability.
- **Checks:**
  - Full test suite at `d6dcb93`: 1,096 passed, 26 skipped, 0 failed (09:28). Clean-checkout rerun of the steps changed by the recode at `d6dcb93`: 6 rebuilt and matched, 1 verified by hash, 0 failed.
  - Clean-checkout reproduction at `f4306cb`: 43 rebuilt and matched, 112 verified by hash, 0 failed.

**FYI:** CSD3 `/home` is at 49.8 of 52.4 GB. This project writes nothing there; its jobs write to RDS. The space is in other folders, such as `LEAP3mri`. RDS: 1,067.4 GB of 1,099.5; 991,094 of 1,048,576 files.

**When jobs finish**, the heartbeat follows ROADMAP Part 3: pull unread, pre-run check, one frozen analysis with its run note, then registry rows and figures.

## Current phase

**Phase 2 runs queued; Phase 3 analyses wait on them.** A1, A3 and natural-clip RQ1 are locked (2026-11-09). Every amendment is frozen or closed: A2, A4, A5, A7, A8 and A9 frozen, A6 closed as a limit. The A2, A4, A7 Stage 1, A8 and A9 GPU jobs are pending on priority. History: the prompt confound found 2026-11-04 withdrew the earlier accuracy and probe results (DECISIONS); Branch B stays as a record only.

**2026-11-13 12:30:** Queue unchanged at 12:25 and again at 13:29: nothing started or failed. Oldest jobs at priority 209, then 211; 361, then 358 jobs ranked above ours; RDS 1,067.5 GB, 991,119 files. Length check of the draft (`paper/v2/outline.md`, "Length check"): the main text is set to come to about 6,700 to 7,700 words once one branch is kept, against the limit of 5,000 (Introduction 1,606; Results 2,700 to 3,200; Discussion 2,400 to 2,900). A cut plan is recorded there and in ROADMAP Phase 4, with hand-off item 5 for the one structural choice.

**2026-11-13 14:29:** Nothing of ours started or failed; the oldest jobs are at priority 212. More jobs now rank above ours: 379 (2,677 tasks), against 358 (2,423) at 13:29. RDS 1,067.5 GB, 991,119 files. I checked whether the free CPU allocation could take any of the queued work; it cannot (hand-off, "Nothing more can be done for free").

**2026-11-13 15:30:** Queue unchanged for us: nothing started or failed; oldest jobs at priority 214, with 383 jobs (2,442 tasks) ranked above them. RDS 1,067.5 GB, 991,119 files. Applied the one length cut that depends on no pending result (cut 4, in part; `paper/v2/outline.md`): the Introduction's paper-by-paper list gave way to a pointer to Figure 1e, which codes the same eight papers, and its search-coverage sentences moved to Supplementary Methods, Section S2. Introduction 1,606 to 1,470 words; no claim, number or citation left the paper. The citation check carries a dated note.

**2026-11-13 16:36:** Queue unchanged for us: nothing started or failed. Our oldest jobs are at priority 215, and the count above them keeps growing: 402 jobs (2,919 tasks), against 358 at 13:29. RDS 1,067.5 GB, 991,119 files. Applied length cut 5, which also depends on no pending result: the Discussion's benchmark-audit recommendation went from 341 to 189 words. Its detail moved word for word to Supplementary Methods, Section S2; the recommendation, its exploratory status and the no-field-level-claim scope stay in the Discussion (DECISIONS 2026-11-09). Decisions table row 60 now names both places. Full suite at `f95e012`: 1,096 passed, 26 skipped, 0 failed. Merged into `main` as PR #116, true merge commit `d1d1246` (16:58).

**2026-11-13 17:38:** Queue unchanged for us: nothing started or failed. Our oldest jobs are at priority 217, with 400 jobs (2,668 tasks) ranked above them. RDS 1,067.5 GB, 991,119 files. Applied length cut 3, the last cut that depends on no pending result: about 200 words came out of the Results' locked prose (`paper/v2/outline.md`).
- Section 1: the literature check is now a short summary pointing to Figure 1e; the full coding moved word for word to Supplementary Methods, Section S2.
- Section 4: the natural-clip recovery values gave way to one sentence; all were already in Methods and Section S5.
- Section 5: the run 3 rates and exempt-cell values came out; both were already in Methods and Section S6.

With cuts 4 and 5, the main text is about 490 words shorter. What remains waits on cut 1 (hand-off item 5, your view), cut 2 (after the results) and writing each branch to its budget.

**2026-11-13 18:05:** Full suite at `9181a4d`: 1,096 passed, 26 skipped, 0 failed. Merged into `main` as PR #117, true merge commit `40f38e9` (17:58). You allowed the `intr` QoS at about 17:50: A9 smoke 40843619 moved there at 17:55 and is pending, seventh in the `intr` line at 18:03 (DECISIONS 2026-11-13; hand-off, top). Decisions table row 84 added.

**2026-11-13 18:20:** A4 slices started (DECISIONS 2026-11-13, "A4's scored shards may run in one-hour slices"). The wrapper `slurm_jobs/study3_intr_slices.sh` passed 17 stub checks on the login node and was committed (`eefa487`) before being copied to the cluster; it matches the commit (sha256 `18d1e8ed...`). Held 40589226_0 to _3; A9 smoke 40843619 back to `gpu2`; slice 40920485 (Gemma shards 0 to 3) pending at 18:17. Decisions table row 85. ROADMAP's A4 trigger now names the slice jobs and the waivers.

**2026-11-13 18:40:** Slice 40920485 started at 18:22 on gpu-q-13, about 5 minutes after submission. Model load took about 6 minutes (four processes at once). At 18:35 every shard file held only "ok" cells at about 0.65 s of model time per cell, and lines grew at about 0.9 per second per shard. A planner (`research/scripts/a4_intr_next_slice.sh`, commits `0f2d993` and `a471bfe`) and a local chain loop now carry the slices on; DECISIONS has a dated update (18:30).

**2026-11-13 19:27:** The first automatic handover worked.
- Slice 40920485 ended COMPLETED at 19:14 (52 min). All four Gemma shards stopped cleanly on the budget.
- Each shard got 4,433 to 4,499 cells, all "ok", none partial, at about 0.61 s of model time per cell: 17,892 lines in all.
- The chain loop submitted slice 40925702 (the same shards) at 19:18, and it started at 19:19 on gpu-q-9.
- So each shard takes two slices, the second about half-length. A4 in all is about 12 slices, done around 03:30 to 04:00 if starts stay this quick.
- Queue otherwise unchanged; no failures; RDS 1,067.5 GB, 991,136 files.

**2026-11-13 19:36:** A2 prepared to follow A4 on `intr`, before any A2 cell exists (DECISIONS 2026-11-13, A2 slices; decisions table row 86; commit `e601019`).
- The wrapper passed 23 stub checks, including the A2-2 repair. It is on the cluster and matches the commit (sha256 `f3503d8d...`).
- The planner's dry run shows no A2 cells yet, and would first slot Gemma shards 0 to 2 and Qwen shard 0.
- The sequencer is armed.

**2026-11-13 20:02:** Gemma A4 shards 0 to 3 are complete: 6,281, 6,407, 6,603 and 6,847 lines, each exactly its planned count, none partial, all cells "ok".
- Slice 40925702 ran 19:19 to 19:50, and all four runs ended by themselves.
- The planner then cancelled the held `gpu2` tasks 40589226_0 to _3, held _4 to _7, and submitted slice 40927225 for Gemma shards 4 to 7. It started at 19:52 on gpu-q-9.
- Four shards take about 1.5 hours over two slices, so A4's other 20 shards should finish around 03:30 to 04:00.
- No failures; RDS 1,067.5 GB, 991,147 files.

**2026-11-13 22:25:** Gemma A4 shards 4 to 7 are complete, each at its planned count with no partial line. Slice 40930784 finished them at 21:22, and all four runs ended by themselves.
- The planner then cancelled 40589226_4 to _7, held _8 to _11, and submitted slice 40933281 for Gemma 8 to 11. It ran 21:25 to 22:17, and all four runs stopped at the budget, at 4,426 to 4,556 lines each, none partial.
- Slice 40937285 started at 22:18 on gpu-q-3 to finish them.
- The planners now let a slice take up to three nodes (DECISIONS 2026-11-13; decisions table row 87).
  - They were tested with stand-ins for Slurm (`tests/test_intr_planners.py`, 17 tests), dry-run on the login node, and installed at 22:19.
  - The unchanged A4 wrapper ran 12 stub slots on the login node.
- No failures; RDS 1,067.5 GB, 991,163 files.

**2026-11-13 23:05:** All twelve Gemma A4 shards are complete, each at exactly its planned count, with none partial and every cell "ok".
- Slice 40937285 finished shards 8 to 11 by 22:44; all four runs ended by themselves.
- The planner cancelled 40589226_8 to _11. All twelve Gemma `gpu2` tasks are now cancelled, as the slice plan intends (they are waived at the pull).
- The new planner saw 13 idle nodes and submitted slice 40938356 for Qwen shards 0 to 11 on three nodes, after holding all twelve Qwen `gpu2` tasks.
  - It started at 22:46:22 on gpu-q-[3-4,47], with steps 0 to 11 placed four per node, each with 1 GPU, 16 CPUs and 120 GB.
  - Model loading took about 3.5 minutes. At 23:03 every Qwen shard file held 788 to 856 lines, growing at about 1.0 a second each.
- Full suite at `8bc1e52`: 1,113 passed, 26 skipped, 0 failed. Merged into `main` as PR #119, true merge commit `dd67a11` (22:41).

**2026-11-13 23:13:** A9 prepared to run beside A2 after A4, before any A9 cell exists (DECISIONS 2026-11-13, "A9's smoke and scored shards may run in one-hour slices beside A2's"; decisions table row 88).
- `slurm_jobs/study3_intr_slices_mixed.sh` passed 28 stub checks on the login node, with the real A2 wrapper as its child.
- `research/scripts/mixed_intr_next_slice.sh` has 9 new tests in `tests/test_intr_planners.py`, which now has 26.
- A dry run gave, for the first slice after A4: A2's six shards and both A9 smokes, on two nodes.
- The ROADMAP triggers for A2 and A9 now name the slice jobs and the waivers, plus the step that allows A9's scored shards after A4's analysis.
- The Mac sequencer that starts the next chain after A4 was replaced (scratchpad `seq_mixed.sh`, started 23:14). The old one would never have started A2: its process check (`pgrep -f "bash a4_chain.sh"`) also matched its own command line. The new one waits on the A4 chain's process ID. If the A4 chain ends with every shard complete, it starts the mixed chain.

**2026-11-13 23:50:** Qwen A4 slice 40938356 ran 22:46 to 23:38. All twelve shards stopped at the budget at 2,968 to 3,079 lines each, none partial, at about 0.95 s of model time per cell.
- Slice 40941357 continues them on three nodes. It was submitted at 23:39 and started at 23:48, after gpu-q-9 powered up.
- A9's eligible models were written to `results/a9/scored_slices_models.txt`: Gemma 4 and Qwen3-VL, from the locked A4 gates at 23:49 (DECISIONS, A9 slices, update 23:49).
- No failures; RDS 1,067.5 GB, 991,196 files.

**2026-11-14 01:38:** A4 complete, pulled and analysed once (see the hand-off at the top).
- Slices 40941357 (23:48 to 00:40) and 40944406 (00:44 to 01:02) finished the Qwen shards. The chain ended DONE at 01:03 after cancelling the last twelve held `gpu2` tasks.
- `pull a4` at 01:07 copied 25 files with their sha256 (`a4_pull_manifest.json`). The first attempt was refused before copying anything, for two reasons: zsh passed the waiver list as one argument, and `sacct` names each array's last task `_[11]`. Waivers are named exactly as `sacct` reports them.
- `analyse a4`: pre-run check 01:07, frozen analysis 01:07 to 01:26 (run note; summary sha256 `08148303...`).
- Commits `3ced4a5` (records and registry), `be63deb` (Results 5 and 6, Figure 5, Table 1, `reproduce.py`) and `3d4c232` (Discussion step 4.3, Results 8, Methods "Runs").
- The combined A2 and A9 chain started on its own at 01:03, and its first slice 40945403 at 01:06.
- Full suite at `64f79da`: 1,122 passed, 26 skipped, 0 failed. Merged into `main` as PR #120, true merge commit `182a2eb` (01:50).

**2026-11-14 02:00:** First combined slice 40945403 (01:06 to 01:58) ended COMPLETED.
- **A9 timing smokes:** both ended by themselves at 01:07, each with 40 of 40 cells "ok". Read as fixed (status, elapsed time, memory, `seconds` only):
  - step elapsed 1:02 and 1:01;
  - MaxRSS 11.0 and 1.6 GB;
  - mean `seconds` .668 for Gemma 4 and .985 for Qwen3-VL. At those rates an A9 scored shard of about 3,000 cells takes about 35 and 50 minutes, so one slice each, or two for Qwen.
  - The planner cancelled the held smoke jobs 40843619 and 40843620.
- **A2:** all six shards stopped at the budget, none partial.
  - Gemma 4: 503 to 515 of 2,349 cells, at about 5.8 s per cell, so about five slices.
  - Qwen3-VL: 202 to 223, at about 13 s per cell, so about eleven slices, ending around midday.
  - 2 to 6 cells per shard are "failed" with a reason, as A2's design writes them.
- Slice 40947922 was submitted at 01:59 for A2's six shards and A9 Gemma shards 0 to 5, on three nodes. A9 Gemma tasks 40863756_0 to _5 are held.

**2026-11-14 03:08:** Slice 40947922 (02:01 to 02:53) completed A9 Gemma shards 0 to 5, each at its planned count. The planner cancelled their held `gpu2` tasks.
- A2 after two slices: Gemma 4 979 to 1,008 cells per shard, with 8 to 14 failed; Qwen3-VL 405 to 411.
- Slice 40950433 started at 02:55 on gpu-q-[3-4,13], carrying A2's six shards and A9 Gemma shards 6 to 11.
- Local work:
  - Length plan cut 2 applied to A4: the per-dataset account is in Supplementary Methods S6 (`66d8c05`).
  - Figure legends 2, 4 and 5 checked against the built figures (`e3a2868`, `20f42f7`).
  - `registry_tables.py a9`, written on A9's frozen schema before any A9 output (`aa5200c`).
- No failures; RDS 1,067.6 GB, 991,289 files.

**2026-11-14 05:43:** Slices 40950433 (02:55 to 03:47), 40952562 (03:48 to 04:41) and 40954249 (04:41 to 05:35) all ended COMPLETED.
- **A2 Gemma 4:** all three shards complete at 2,349 cells each. 28, 20 and 42 cells are "failed", with reasons, as A2's design writes them. The held `gpu2` tasks 40468625_0 to _2 are cancelled.
- **A9:** all twelve Gemma shards and Qwen shards 0 to 8 are complete, each at its planned count, all ok. Their held tasks are cancelled.
- **A2 Qwen3-VL:** 980 to 1,008 of 2,349 per shard, about 190 a slice, so complete around 12:30.
- Slice 40955884 (from 05:36, two nodes) carries A2's three Qwen shards and A9 Qwen shards 9 to 11. A9 should be complete when it ends, around 06:30. I then pull and analyse A9 (its pre-run check needs A4's run note, which exists).
- No A2 line has needed the A2-2 repair so far.
- Local work:
  - The Abstract's RQ1 sentence is filled from the A4 headlines; it is at 127 words with A2's two slots open (`bddf0aa`).
  - Methods has "Runs" paragraphs for A9 and A2 (`94116b2`).
- No failures; RDS 1,067.6 GB, 991,326 files.

**2026-11-14 06:37:** A9 complete, pulled and analysed (see the hand-off).
- Slice 40955884 (05:38 to 06:30) finished A9 Qwen shards 9 to 11. The planner cancelled the last held A9 tasks and submitted 40957298 for A2's three Qwen shards on one node.
- `pull a9` at 06:33 copied 25 files with their sha256. The first try was refused before copying, because a byte-identical local manifest existed; it was moved aside unchanged.
- `analyse a9`: pre-run check and frozen analysis 06:33 to 06:34 (run note; summary sha256 `1d1a9995...`).
- Commits `453d69e` (records and registry) and `39ef296` (Results 6b and 8, Discussion, Table 1, `reproduce.py`).

**2026-11-14 08:44:** You chose option (a) for A7 Stage 1 (NEEDS_INPUT 12, now resolved).
- Wrapper written and stub-tested on the login node (11 of 11 checks), then copied to the cluster (sha256 `241bfa74...`).
- The four A7 `gpu2` tasks are held. No A7 Stage 1 cell existed.
- `seq_a7.sh` waits for A2's chain to end DONE, then submits the job.
- Records: DECISIONS 2026-11-14 entry, decisions table row 89, and the ROADMAP A7 step with its pull and waivers.

**2026-11-14 11:37:** You approved length plan cut 1 (item 5) and said to proceed with all other jobs.
- The Discussion's 26-item Limitations list moved word for word to Supplementary Methods, Section S12, and the decisions table's 40 citations now point there.
- The Discussion keeps a 207-word paragraph on the five limits that bear on the claims.
- A2's last Qwen cells are finishing, and A7 follows on its own.

**2026-11-14 12:41:** A2 complete at 12:25.
- 13 combined slices; six shards of 2,349 cells, with no A2-2 repair.
- Pulled at 12:26 and analysed once, 12:26 to 12:28. A5 analysed once at 12:32.
- A7's whole job ran 12:28 to 12:33 and every row failed on a path fault. The deviation was documented, then rerun job 40966694 was submitted at 12:38.
- Paper: Results 7, 8 and 10; Figure 6; Table 1; Discussion opening, RQ2 and RQ4; Abstract complete; S8 full account; `reproduce.py`.
- Commits `e36fd7a`, `6d01d23`, `1666513`, `3f718bb` and later.
- Full suite at `d21f2f0`: 1,123 passed, 26 skipped, 0 failed. Clean-checkout reproduction of the changed steps: Table 1 and Figure 5 byte-identical, A4's and A9's eight records verified by hash, 0 failed. Merged into `main` as PR #121, true merge commit `96a1ce4` (06:50).

**2026-11-13 11:47:** Supplementary decisions table brought up to date: rows 81 to 83 for today's three new decision-log entries, and a superseded-entries row (75 to 83). It again has one row per entry, 83, checked in order against DECISIONS. ROADMAP Phase 4 status refreshed: every step that needs no new GPU output is done. The node counts in the 11:20 correction now include the node that was powering up. Full suite at `62a8b79` with these record edits: 1,096 passed, 26 skipped, 0 failed. Merged into `main` as PR #115, true merge commit `da95a75` (11:48).

**2026-11-13 11:20:** Queue unchanged at 11:16: nothing started or failed. Oldest jobs at priority 208. Correction: the 32-GPU limit of `gpu2` is per user (`MaxTRESPU`), not shared by all SL3 users as written from 03:15 on; at 11:12 `gpu2` had 36 GPUs in use, 32 of them one user's. Our jobs wait because the A100 partition is full (46 of 74 nodes busy, 17 in maintenance, 1 down, 1 powering up, 9 powered down) and 381 jobs rank above ours, 233 of them paid-tier. No decision changes. Corrected in the hand-off and the ROADMAP risk row; a new DECISIONS entry, with a pointer from the A9 entry; a dated note in the A9 prereg, outside its hashed block. Entries below keep their "of 32" counts: the GPUs in use were counted right, only the limit was misread. RDS 1,067.5 GB, 991,118 files.

**2026-11-13 09:50:** Queue unchanged at 09:47: nothing started or failed. Oldest jobs at priority 205; `gpu2` had 28 of 32 GPUs in use; 1,270 `gpu2` tasks rank above ours. RDS 1,067.4 GB, 991,094 files.

**2026-11-13 09:35:** Ethics statement written as recommended, marked provisional, on your instruction (Methods, reporting summary, NEEDS_INPUT 9). Checks at `d6dcb93`: full suite 1,096 passed, 26 skipped, 0 failed. Clean-checkout rerun of the recode's steps: Figures 1 and 3, `SOURCES.md`, the derived counts and the table's hash all matched. `p1-pipeline` merged into `main` as PR #114, true merge commit `ee3913a` (09:33), so today's commits count on your GitHub contribution graph, which counts only the default branch. From now on I merge into `main` after each coherent step, so each day's work shows the same day.

**2026-11-13 09:25:** You returned at about 09:05 and approved NEEDS_INPUT items 10 and 11.
- Item 10: `p1-pipeline` was rebuilt from `d8c2e01` with `notes/notes.txt` restored in all 40 later commits, checked, and force-pushed with a lease. The new tip is `f37beae`.
  - Each rebuilt commit matches its original in message, author, committer and dates, and differs only in the notes file.
  - No tag or PR held the old commits.
  - Cited commit IDs in the documents were moved to the rebuilt ones.
- Item 11: [1] recoded to "no", and Figure 1 rebuilt. Figure 3 rebuilt byte-identically, which confirms the environment.
- Today's work is all committed and pushed. The only untracked project files are legacy `results/stats` outputs from June, left out on purpose.
- Queue unchanged at 09:08: nothing started or failed; `gpu2` had 28 of 32 GPUs in use.

**2026-11-13 08:50:** Queue unchanged at 08:46: nothing started or failed. Oldest jobs at priority 204 (age 104 of 1,000; age grows 1,000 over 28 days, about 1.5 a hour; fair share 0). `gpu2` had all 32 GPUs in use; the first of those jobs is due to end by about 10:44, and 1,261 `gpu2` tasks rank above ours. RDS 1,067.4 GB, 991,082 files.

**2026-11-13 07:50:** Queue unchanged at 07:46: nothing started or failed. Oldest jobs at priority 202; `gpu2` had 28 of 32 GPUs in use; RDS 1,067.4 GB, 991,082 files. The equivalence job's copy of the A8 sharding code (`~/rds/hpc-work/a8_check`) is byte-identical to the local files to be pinned (`a8_rotation_shard.py`, `a8_design.py`, `a8_preflight.py`, `scripts/evaluate.py`), so its result will count for the pinned code.

**2026-11-13 06:55:** Queue unchanged at 06:54: nothing started or failed. Oldest jobs at priority 201; `gpu2` had 24 of 32 GPUs in use; RDS 1,067.4 GB, 991,082 files. Full suite at `86c0441`: 1,096 passed, 26 skipped, 0 failed.

**2026-11-13 06:45:** An independent review of the night's A8 code (commits `b5c4896`, `d4f11d4`, `d0e945e`) found real problems. Two were in the new A4 pre-run check, and one was a regression from `d0e945e`: a crashed gates job could block both models. I checked each against the code and fixed all of them before A8's code pins:
- A8's A4 run now accounts for every eligible or launched model.
- Files move only on a passing check, never onto an existing file.
- The single analyses refuse without a passing check record.
- An interrupted filter can no longer lose a shard.
- A retry still in Slurm's queue is no longer counted as ended.

The A8 note has a same-day addendum, and the block hash is unchanged. `tests/test_a8.py`: 74 passed, 1 skipped, with a regression test per finding (DECISIONS 2026-11-13).

**2026-11-13 06:25:** Queue unchanged at 05:54 (oldest jobs at priority 200; `gpu2` 20 of 32 GPUs in use; RDS unchanged).
- **Reproduction.** Clean-checkout reproduction at `f4306cb`: 43 rebuilt and matched, 112 verified by hash, 0 failed, 6 pending.
- **A8 path audit (ROADMAP local item 4).** An independent agent audited the path; I checked each finding against the code before acting.
  - **Three faults in A8's own code,** which is not pinned yet. All are fixed with tests (`b5c4896`; DECISIONS 2026-11-13):
    - The natural-clip step could never have finished: the frozen script's `sys.exit(main())` ended the launcher before the output was moved.
    - The dated note of 2026-11-09 on out-of-memory retries was not in the code.
    - Provenance could not be checked after a pull.
  - Also: A8's A4 analysis now runs single-threaded, as A4's does.
  - **A2's and A4's rulings of 2026-11-12 carried over to A8** by a dated note, pre-data, with the block hash unchanged (`95dd41b5`). A new `research/scripts/a8_prerun_check.py` applies them to A8's own inputs.
  - **A8 runbook** written (ROADMAP Part 3).
  - The two minor items are done too, with the block hash unchanged:
    - gate and delivery files are read only from jobs that ended ok;
    - the gates file and the A2 output carry provenance.
  - `post_phase3.py pull a8` is written as well. It checks provenance on the cluster, copies the outputs, and records the sha256 of the cells that stay there. Nothing from the audit is open.
  - Full test suite at `d0e945e`: 1,088 passed, 26 skipped, 0 failed (13 min).
  - Tests: `tests/test_a8.py` 66 passed, 1 skipped; `tests/test_a2_declared.py` passes.
- **Paper.** The Figure 5 and 6 markers now say their functions exist and wait only on data, and the Figure 6 legend names the fill-rule input.

**2026-11-13 05:35:** Queue unchanged at 05:22: nothing started or failed. Priority is 199 for the oldest jobs (age 99, fair share 0), and `gpu2` had 24 of its 32 GPUs in use. RDS 1,067.4 GB, 991,082 files. Morning hand-off written at the top of this file. ROADMAP local item 4 is under way: a read-only audit of A8's pull and analysis path against its launcher.

**2026-11-13 04:25:** Queue unchanged at 04:20 (nothing started or failed; RDS 1,067.4 GB, 991,082 files). Submission pack (ROADMAP 4.7): the reporting summary's software row now lists the verified versions (analysis env; torch and transformers as the vision-gate outputs record them; LibreFace 0.2.0, OpenFace 3.0 as `openface-test` 0.1.26, MediaPipe 0.10.14 and ME-GraphAU commit `dda53cba`, read from the cluster environment). Methods now carries a draft ethics statement (with a [USER] marker for the institutional part), the reproduction-script sentence and the journal's standard reporting-summary line. A9's prereg has a dated note for the early submission and the rule (ii) check, and the preregistration links table has the A9 row; the A9 design hash is unchanged (`21341eb4`, 53 A9 tests pass).

**2026-11-13 03:25:** A9 scored arrays submitted before their smokes ran, to gain queue age: Gemma 40863756 and Qwen 40863757, 12 shards each, 6 h cap, `gpu2`. The 03:15 check found `gpu2` capped at 32 GPUs for all SL3 users together (28 in use), with about 870 higher-priority `gpu2` tasks ahead of our oldest job. With fair share 0, our priority grows only by age, about 1.5 a hour. The smokes are older and shorter, so they still run first, and their timing now only lowers the scored limits (DECISIONS 2026-11-13). Before submitting I checked on the cluster: the 33 run-path files, the manifest pin and the 40 render tars. The A9 pre-run check now also requires A4's run note and compares A4's summary with the sha256 recorded there (A9 rule (ii)), so A9's single analysis cannot read another A4 summary. Other jobs unchanged; RDS 1,067.4 GB, 991,082 files. Full test suite at `c88ca73`: 1,076 passed, 26 skipped, 0 failed (22 min).

**2026-11-13 02:15:** Queue unchanged (checks at 01:22 and 02:14; SSH master up; RDS 1,067.3 GB, 991,070 files). Results sections 5, 6, 7, 9 and 10 now carry drafted text for every outcome, written before any of their data, with values as slots for `registry_tables.py`. The A7 pre-run check is now tested against the A2 run note as `post_phase3.analyse` writes it from the real command list.

**2026-11-13 00:55:** Queue unchanged (priority 192, rising about 1.5 a hour). Phase 3 rehearsed end to end on SYNTHETIC cells in the runners' exact format (`research/scripts/rehearse_cells.py`; all in the scratch folder, nothing under `results/`): A4 and A9 manifests rebuilt with their pinned sha256; A4 pre-run check passed; the frozen `a4_analyse` ran in 383 s single-threaded and wrote all eight decisions and both headlines; A9 pre-run check passed and the frozen `a9_analyse` ran in 45 s with the fixed replication wording; `registry_tables.py a4`, Figure 5 (`fig5_from`) and Table 1 all read the real-schema summaries correctly. The A7 chain was rehearsed earlier (`tests/test_a7_main_integration.py`); A2 and A5 were rehearsed by their code audits (2026-11-12). One gap found, in the synthetic rows only (blind rows need `lexicon_mass`, which the real runner writes). A4's real analysis should take minutes, not hours.

**2026-11-13 00:10:** Queue unchanged. Full test suite 1,064 passed, 26 skipped, 0 failed; clean-checkout reproduction at `feefec8`: 40 rebuilt and matched, 112 verified by hash, 1 failure fixed and rechecked (REPRODUCE.md, 2026-11-13). Built from locked outputs and rebuilt by `reproduce.py`: Table 1 (`paper/v2/table1.md`, `research/scripts/make_table1.py`; A2, A4 and A9 cells read pending until their run notes are complete) and the Supplementary A7 Stage 0 table (`make_stage0_table.py`). Results-day aids: `research/scripts/registry_tables.py a2|a4` prints registry tables from the outputs (frozen verdict, fill-rule verdict and .01 reading side by side); `tests/test_a7_main_integration.py` runs the frozen A7 entry point on the inputs file the A7 pre-run check writes. Methods Disclosures 2 and 3 now say which A1 files were opened, and when.

**2026-11-12 23:50:** Queue unchanged at every hourly check (all jobs pending on priority, no start estimate). Found: a cluster-wide GPU shutdown, reservation `Dec2026-shutdown`, 2026-12-07 07:00 to 2027-01-10 (ROADMAP risk register); and A8's `a4_analyse` step could not have run anywhere, so the Snoek archive was placed on the cluster at its pinned sha256 (DECISIONS). A4 smokes ran about 1 s per cell, so A4 shards should take about 2 h of their 6 h; time limits left as submitted. Independent draft review done (`research/reviews/draft_review_2026-11-13.md`, 41 findings, numbers nearly all correct, references all real) and applied, except citation renumbering (pre-submission pass) and the [1] option-set code (NEEDS_INPUT 11). Deviations table built (`paper/v2/supplementary_table_decisions.md`, 74 rows); its four disclosure gaps closed, including A3's declared token-floor sensitivity, now computed with the frozen functions (Gemma 4 still passes on 218 of 243 clips). Figure 6 now plots A2's verdicts after the fill-rule ruling. A test-order fault found and fixed (`tests/conftest.py`): A7's recovery tests swapped A2's sign-flip function in-process; the real analyses run as fresh processes and never see it. Discussion drafted for every open branch before its data. Commits `d3ac428` to `d4cce83` on `p1-pipeline`; no PR to `main` while NEEDS_INPUT 10 (notes file pushed by mistake) is open.

**2026-11-12 22:45 (new agent session; the user is away until the morning of 2026-11-13):** Took over after the previous session closed. The user re-authenticated CSD3 on a new ControlMaster with `ControlPersist=yes` and keepalives (the 12 h persist is what dropped it on 2026-11-11), and `caffeinate` holds the Mac awake. The user has given the `intr` QoS to another project's agent, so this project does not use it; none of its jobs did (all `gpu2`). Queue unchanged: A2, A4, A8 and A7 Stage 1 pending on priority (about 189, fair share 0, no start estimate). RDS 1,067.3 GB, 991,062 files. Submitted the A9 timing smokes (Gemma 40843619, Qwen 40843620; 40 cells, 30 min) after checking run-path hashes, the manifest pin and the 40 render tars on the cluster (DECISIONS 2026-11-12). Added A7 Stage 1 to the Phase 3 runbook with its own pre-run check, `research/scripts/a7_prerun_check.py`, which also builds the inputs file `a7_analyse.py` needs; tests pass (`tests/test_a7_prerun.py`). A self-paced heartbeat checks the cluster about hourly overnight.

**2026-11-12 16:55:** A7 Stage 1 route arm submitted (Gemma 4 40795186, Qwen3-VL 40795187; 2 tasks each, 59 min cap, DECISION_DATE 2026-11-10), before A2's output exists, to gain queue age; its A2 preconditions are applied by A7's analysis code (DECISIONS 2026-11-12). Pending on priority with the A2, A4 and A8 jobs.

**2026-11-12 16:45:** Reconnected after the user's break; SSH master still up, queue unchanged, RDS 1,067.3 GB. A9 pre-run check written (`research/scripts/a9_prerun_check.py`). Phase 3 runbook written and tested: `research/scripts/post_phase3.py` (pull unread with hash checks, then pre-run check and frozen analysis once, with a run note). The Snoek archive is not on the cluster, so analyses run locally after the pull; local and cluster copies of the four analysis scripts have equal sha256.

**2026-11-12 15:50:** Independent code audits of A4, A2 and A5 finished before any of their data exist (`research/reviews/a{4,2,5}_code_audit.md`). None found wrong code; every pin matches its tag. Pre-data rulings appended to each amendment as dated deviations, with no hash change (A2 `0ae22118`, A4 `12c454da`, A5 `fd20495b`), and logged in DECISIONS: A4's Holm family fixed at the two models and non-finite rows unusable; A2's fill rule also governs Opposes; for A4 and A9, a result meeting both Aligned and Not aligned is reported Inconclusive; input errors void a run rather than count as results. Pre-run checks written and tested: `research/scripts/a{2,4,5}_prerun_check.py`, plus `a2_declared_extras.py` and the scripted gates file `research/reproduction/a4_gates.json` (`02b026ea`). A9 got the same readings and a status note (frozen 2026-11-09, tag governs). Cluster copies of A2's gate files checked equal to the committed ones. Supplementary Note 1 now carries the full proofs (Appendix A), and its noise-ceiling simulation is worded as a check on the point estimate, with recovery's boundary rate as the evidence for the rule as applied. Literature recheck: nothing new. The clean-checkout reproduction rerun against the current commit is running (the first run used a stale local main; its 6 mismatches were that, not real). Jobs still pending.

**2026-11-12 15:10:** User confirmed that EU-Emotion's creators are collaborators and our copy is the working set, so outline item 16 is closed; the seven item IDs are now in `eu_missing_items_check.json` (DECISIONS 2026-11-12). Independent code-against-text audits of A4, A2 and A5 started (reports to `research/reviews/a{4,2,5}_code_audit.md`), before any of their data exist. Paper: Methods and Results slots that locked files answer are filled (A7 Stage 0, A6 closed, A9 freeze date, weak labels, literature table, half-shared power, Figure 3b values), with four registry rows added; Figures 2 and 4 drawn from the locked A1, A3 and natural-clip outputs and checked by eye. Methods Disclosure 11 records that A9 was tagged 37 minutes after the A1 analysis ran, with its last design changes from an audit finished before A1. Jobs still pending; fair share 0.000008, no start estimate. RDS 1,067.3 GB, 991,062 files.

**2026-11-12 13:40:** Disk cleanup done with the user's approval. Byte-identical model copies replaced by hard links: `study2/models/qwen3vl` now links to `cascade/weights/Qwen3-VL-8B-Instruct` (17 weight and config files; the 17 small download-metadata files differ and were left), and `mnml/weights/qwen3-vl-2b` links to `es_vlm/models/qwen3vl_2b` (12 files). Removed caches `sim/cache/hf` (4.9G), `cascade/cache/pip` (1.2G) and `social_ai/conda/pkgs` (531M), plus this project's scan and survey temp files. RDS 1,095.6 to 1,067.4 GB, files 998,719 to 991,061. GPU jobs still pending; Slurm estimate 2026-11-14 about 11:30 to 13:25.

**2026-11-12 10:00:** SSH was down from 2026-11-11 about 15:00 until the user re-authenticated this morning. No GPU job has started; A2, A4 and A8 still pending on priority (last Slurm estimate 2026-11-13 about 20:15). RDS 1,093.2 GB of 1,099.5 soft, 998,566 files. Outline item 16(a) settled for our copy: the seven workbook items without a clip are present as unedited originals only (`research/reproduction/eu_missing_items_check.json`). Disk cleanup asked for by the user is under way (caches and byte-identical duplicate weights).

**2026-11-11 10:40:** No GPU job has started. Slurm's estimated starts: A8 equivalence and A2 (both models) 2026-11-13 about 23:30; A4 Gemma 2026-11-14 00:00, Qwen 01:25. GPU fair share 0.000 (account usage 4,513 of 7,121 h). Shorter limits would not help: A4 and A2 shards need hours, and intr allows one job under 1 h. Nothing here is bought; SL2 would cost money. RDS 1,092.2 GB of 1,099.5 soft, growing about 0.8 GB per `hel-c3-intr` run (helsinki_cosmos, not this project), 998,445 files.

**2026-11-10 13:45:** A7 Stage 0 done on both models (exit complete; route arm admitted, token arm not); Stage 1 scope recorded before any A2 output. A6 closed as a limit: its first-frame AU check failed on GraphAU AU10 (.80 > .50), so RQ5 is future work. A4 scored runs submitted for both models. All GPU jobs waiting on priority (fair share 0). PRs 101 to 103 merged today.

**2026-11-10 10:40:** Phase 2 under way. Sync done 2026-11-09 (113 pins OK on the cluster). Submitted: A2 full run Gemma 40468625 and Qwen 40468626 (3 shards each); A4 timing smoke Gemma done (40 cells, about 5 min with load), Qwen smoke 40468637 pending; A4 scored Gemma 40589226 (12 shards); A7 Stage 0 Gemma 40468955, Qwen 40468956 (records via unpinned adapter, sha256 5b10a4d5); A9 render complete (40 tars); A8 equivalence 40399722 pending. A8 checklist items 3 and 6 done. Jobs were held from 2026-11-09 18:22 to 2026-11-10 10:34 while another project's container builds filled the file quota (DECISIONS 2026-11-09). RDS 1,085.2 GB at 10:34, above this project's 1,080 GB stop line, from `helsinki_cosmos` (38 GB, not this project); this project's runs write only small cell files.

**2026-11-09:** A8 (larger models) FROZEN on its design text, tag `a8-freeze`, hash 95dd41b5, before A1 was read; Gemma 4 31B downloaded to the lab project store with user approval; both weight copies verified. Liu et al. 2022 located as a second randomised human dataset; A9 replication being drafted. Benchmark leak audit done (methods note). CFA renamed Cue Effect Alignment. Array throttle raised to 5, all 10 Qwen tasks running, last expected about 17:00. Qwen A1: 24 of 30 rotation files at 14:58, six tasks running, none failed, last expected about 16:30 to 17:00. Nothing read. A9 narrowed by check (DECISIONS-style lead decision 8 in the draft, disclosed as post run 2), recovery run 3 identical to run 2, design hash 41c95dae; independent audit running. A9 FROZEN 17:40, tag `a9-freeze`, design 21341eb4, after audit and re-check. A1 result locked at 17:44 (item 1).

**2026-11-08 evening:** ROADMAP Phase 0 is closed except 0.13. A6 local items closed (PR 87): recovery run 5 matches run 4, freeze prepared, cluster items only. A7 audited (PR 86): numeric complete-cut rule, blocks are not cuts, RQ3 "not testable" where no complete cut is shown; A7 FROZEN 2026-11-08 (tag `a7-freeze`, design 9e40cfcf), before any A2 cell is read; riders descriptive, Stage 0 on the cluster is next. Literature (PR 85): Gold et al. wording fixed; CFA name clash with a WACV 2024 method was NEEDS_INPUT 9; renamed to Cue Effect Alignment (CEA) on 2026-11-09. Qwen A1 arrays still PENDING, estimate 2026-11-09 06:56 to 08:40; 20 of 30 rotation files.

## Next actions

**A4 frozen 2026-11-07:** tag `a4-freeze`, design hash `12c454da`, PR 73 merged as `fc4a327`, before any A1 result was read and before any model saw a render. Residual CFA is confirmatory, recovery 66 of 66 (66 of 68 counting the two withdrawn cells). Render finished 2026-11-07: arrays 40268765 and 40270481 (tasks 0 and 1 failed in 7 s on cpu-q-168 and were rerun on another node), 40 tars, 11,761 images as planned, 2.2 GB, in `results/a4/renders` on the cluster, no model. Scoring waits for RQ0, then a timing smoke per eligible model.

**A5 (RQ4) frozen 2026-11-08:** tag `a5-freeze`, design hash `fd20495b`, PR 80, before any A2 cell existed. After recovery run 6, balance verdicts (Face, Default, Even) are descriptive only, because `shared_family_gain0.5` fails at .094; the evidence classes are confirmatory, and none of their checks fail. A2 test checked under skewed gain nulls (PR 79): per-route FWER up to .14 in one skew direction; verdicts stay as frozen, with a fixed step-down p < .01 sensitivity. Both are in DECISIONS 2026-11-08.

Goals and what done means: `research/GOALS.md`. The user gave full autonomy on 2026-11-07 and accepted all recommendations, including the four A2 choices.

1. **A1 DONE 2026-11-09 (RESULTS_REGISTRY, "A1 rotated 6AFC").** All 30 files pulled unread with hashes checked; frozen analysis run once via `post_a1.sh`. Pass on all three models (delta Qwen .402, Gemma .228, Molmo .071; Holm p .00009 each). One Qwen trial errored (cluster I/O), handled by the pre-set rule. A1 Pass and A3 Pass on all three: face use on both inputs, RQ0 branch R0-a. Natural-clip RQ1 confirmatory for all three, pattern score positive (Qwen .549, Gemma .418, Molmo .543; p .0002 to .0006): aligned with the human pattern, not shown to use the same cues. Molmo's A1 accuracy is at chance (.163); its Pass shows face dependence, not competence. Next: Phase 2 sync, Gate B and A2 on Gemma 4 and Qwen3-VL.
2. A3 done 2026-11-05: all three models pass on `single_face`, Molmo at accuracy .072 (RESULTS_REGISTRY). Pass tests vision dependence, not competence. Full reading needs A1.
3. A2 FROZEN 2026-11-07, tag `a2-freeze`, `design_sha256` 0ae22118, after two independent audits and a third check of the fixes. Gemma and Qwen are eligible subject to RQ0; Molmo is out. The next step needs A1. Then sync A2 code to the cluster, confirm hashes, and run Gate B and the full suite.
4. Same-clip analysis: RQ1 pattern score on model frames is confirmatory, subject to the 5 percent clip rule (DECISIONS). The claim is "aligned with the human pattern". Cells are exploratory.
5. Vision gates: Gemma and Qwen pass G2 to G4, Qwen at bfloat16 only because float32 ran out of memory (DECISIONS 2026-11-05). Molmo fails G2 at bfloat16 and G4, so it is not eligible for A2 as drafted.
6. Scoring path: full forwards for all models unless DECISIONS says otherwise. Never patch Gemma image positions at L24 or later.

Merge with true merge commits, not squash: a squash on PR 50 caused a conflict on the next PR. Cluster quota: 1036.2 GB at 2026-11-07 10:02, under the 1099.5 GB soft limit, hard limit 1209.5. Deleted `es_vlm/models/qwen3vl_32b` that day after a reference scan: CASCADE loads its own copy from the project store, and es-vlm can fetch 32B again from Hugging Face at revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb.

Do not cancel A1/A2/CAS jobs. `cas_*` jobs belong to the separate CASCADE project (`~/rds/hpc-work/cascade/code`), and appear to be resubmitted by a local loop there (`build/chain_loop.sh`), inferred from timing. Ablation 39709579, 39709583, 39709584 were cancelled 2026-11-02 and are not requeued.

SSH: `ssh -o ControlPath=/Users/eb2007/.ssh/cm-%r@%h:%p -o ControlMaster=no -o BatchMode=yes eb2007@login.hpc.cam.ac.uk`

Master (the user runs it, TOTP): `ssh -fN -o ControlMaster=yes -o ControlPath=/Users/eb2007/.ssh/cm-%r@%h:%p -o ControlPersist=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=10 eb2007@login.hpc.cam.ac.uk`. The `intr` QoS: the user gave it to another project's agent on 2026-11-12, then allowed it again for this project at 17:50 on 2026-11-13, one job at a time.

## Decoder

All video jobs must pin cv2 4.11 and pass `research/scripts/decoder_preflight.py`. See amendment A1.1.

## Access confirmed

EU-Emotion: full access and licence, per user 2026-11-04. Full RMET access. CREMA-D form done. Nothing from these goes in the public repo.

## Branch / git

- Default branch: `main`.
- Integration branch: `paper-v2`.
- Task branch: `p1-pipeline`.
- Tags: `v2-phase0`, `prereg-v1`, `a2-freeze`, `a4-freeze`, `a5-freeze`, `a7-freeze`, `a8-freeze`, `a9-freeze`.
- Repo visibility: **public**.

## Blockers (non-idle)

- Official H1 gate failed Holm (perm-resolution floor). Branch B locked; do not retune.
- MRMET option-count verification waits for Phase 6.
- Phase 4 cancelled under Branch B.
