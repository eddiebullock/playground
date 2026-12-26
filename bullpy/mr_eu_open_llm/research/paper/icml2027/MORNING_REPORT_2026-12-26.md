# Morning report, 26 December 2026

Written overnight, from 23:15 UTC on 25 December onwards, and rewritten as work landed. The last update time is at the bottom. Section 8 summarises the earlier (04:25 UTC) material.

## 00. Since 06:30 UTC (newest first)

- **11:28 UTC: a new proposition, Table 1 against people, and the human ceiling for E44.**
  - Proposition 3 (row 168, before any E44 metric): with the paper's own metric code, answer agreement = a - r + w, observed consistency = a + eps - 2r, and error consistency follows from the same means. At equal accuracy, every difference comes from the few items people get wrong, and observed and error consistency rank a pair the same way. This answers the review's call to make the accuracy bound a proposition (change 4a).
  - Table 1 now has rows against EU-Emotion's norms beside the copy-to-copy rows (review change 5). For the ideal observers, agreement with people separates AU12 from AU6 only by way of accuracy, and error consistency with people separates neither pair, while copy-to-copy error consistency does.
  - Row 170 (human data only, before any E44 metric): model-vs-human's 4 natural-image observers err on 10% of trials, but their errors are shared. One observer's error consistency with the other three is 0.455; the per-image error rate has split-half reliability 0.77. So a system that erred where a typical person errs would reach about 0.45 with people. This rules out "people's natural-image errors are pure noise" as the reason for any E44 null.
  - E44: 10 of 24 networks scored on the Mac CPU (ResNet-101 took 41 minutes, ViT-B/16 15, ResNet-18 3). Expected done about 13:00 UTC. Row 169: E41 follows on the Mac CPU, because CSD3's CPU jobs have no start estimate.

- **10:48 UTC: review v4's changes made, except those that need E44's numbers.**
  - The third independent review (10:12 UTC) scored the draft 4/10 and put acceptance at 0.18 (range 0.07 to 0.32), about 0.30 with its five changes. Done since:
    - Row 163, registered before any E44 metric was seen: diagnostics for E44's open cell. They test accuracy-adjusted differences, flag networks where the blur is tiny or both systems are near chance, use the tiling pair as a yardstick, use other networks as observers in place of people, relate people's errors to blur and tile hardness, and split agreement into accuracy, right-versus-wrong and shared-error parts. The script and tests are committed. Each possible reading is fixed in advance.
    - Row 165: the ideal faces observers compared with EU-Emotion's real face-only norms, not only with each other. Agreement with people told AU12 from AU6 apart (excess +0.064, 95% CI 0.023 to 0.114); error consistency did not. The faces rows are now labelled copy-to-copy where they are.
    - Row 166 (post hoc): the CEA conjunction rule applied to the eleven Aligned outcomes. Eight remain; three drop (raw CEA 0.20 to 0.26).
    - Related work: five checked references added. The novelty claim is narrowed to "no study tests behavioural alignment metrics against human data on systems whose cue use is known by construction".
    - Wording: the blur and tile systems are described by what they remove ("detail finer than the blur"; "arrangement coarser than a 56-pixel tile"), not as "unable to use fine texture". The direction "the blurred system is closer to people" is stated as an assumption on natural images. Figure 1's caption names the per-network image bootstrap. The language result says "post hoc" in the abstract. The abstract's CEA sentence now ties CEA to the thesis.
    - Section 6 (CEA) condensed and the renders figure moved to the appendix. The main text ends about half-way down page 8's right column, which leaves room for Figure 1's real height.
    - Row 167: if the faces copies are not scored by 15 January, the faces section shrinks to the ideal observers.
  - Still running:
    - E44 on the Mac's CPU: 6 of 24 networks; ResNet-101 since 10:19. ViT-B/16 is the slowest still to come. Estimated finish about 15:00 UTC.
    - On CSD3, two of the faces training jobs (E28, second seeds of the people's and shuffled copies) have run on ampere since 09:38 UTC. The icelake jobs (E41, E44 cross-check, 8 x 8 grid) are still pending.

- **10:02 UTC: E44 is being scored on the Mac's CPU, and the paper now leads with objects.**
  - The 21 icelake jobs could not start. Icelake had about 1,800 jobs pending and 85 nodes in maintenance, and Slurm's estimates put the first E44 job at 19:10 UTC. This account cannot submit to several CPU partitions at once.
  - So E44's remaining 19 networks also run on the Mac's CPU, one job at a time, from 09:44 UTC. The GPU is not used. E39's last two networks follow (row 160).
  - The CSD3 jobs stay queued. A network scored in both places is compared answer by answer; whichever copy exists first is the one used.
  - E41 and the 8 x 8 run stay on CSD3.
  - Registered before any E44 metric was seen:
    - row 161: E44's shares at margins from 0 to 0.15, which answers the review's point that conclusions depend on our margins;
    - row 162: Figure 1 becomes E44's figure, unless its manipulation check fails.
  - Sections are reordered: theory, then objects and language, then the faces copies, then CEA. The faces copies wait on a GPU queue (earliest start 05:25 UTC tomorrow) and sit better next to CEA, which they use.
  - Figure 2's panels follow the new order. The E38 cue-conflict sweep moves to an appendix figure once E44 fills panel (a).
  - Recommendation (iii) now gives a decision rule for CEA: call a model aligned only if both residual and raw CEA reach the bound. This answers the review's W9.
  - A fresh independent review of the reordered draft is running in the background.

- **09:32 UTC: E44, E41 and the E44 8 x 8 robustness run now run on CSD3, at your request.**
  - 21 jobs on the icelake CPU partition (DECISIONS row 159). The GPU queue's earliest estimated start for this study was 05:25 UTC tomorrow.
  - Weights and images are staged on the cluster. Job IDs are in `ext/e44_e41_jobs.txt` on the cluster.
  - Nothing runs on the Mac's GPU. E39's last three networks still run on the Mac's CPU.
- **Rows 155 to 158, all registered before any E44 output:**
  - 155: the count fitted on a pilot and checked on held-out images, per pair;
  - 156 and 157: GPU inference, which gave answers identical to the CPU on AlexNet and ResNet-18;
  - 158: an 8 x 8 grid as a robustness run.
- **Paper:**
  - the abstract is rewritten around systems with known cue use;
  - Section 5 is retitled "Objects and Language: Cue Use Fixed and Measured" and opens with E44;
  - the E44 appendix design is written;
  - a Figure 1 candidate for E44 is ready (`make_e44_teaser.py`).
- **Your question about the original VLM results:** they are kept, condensed. Section 6's last paragraph covers the face swap, the natural-item placebo and CEA for eight VLMs; the full results are in the appendix.

- **New analysis E44: cue use fixed by construction in objects.** This answers the review's main objection, that in objects and language cue use is measured by the same dissociating tests the paper then favours.
  - What it is: each pretrained classifier is made into two systems. One sees only a blurred image, so it cannot use fine texture. The other sees a 4 x 4 tile-shuffled image, so it cannot use global shape.
  - They are matched on natural-image accuracy using a 20% pilot. Tests use the other 80%, plus cue-conflict and texture-free images. A second tile shuffle is the same-cue-use reference.
  - Scale and predictions: 24 networks. Four predictions were registered before any inference (DECISIONS row 154, commit `09927231`).
  - First network (AlexNet): shape bias was 0.69 for the blur system and 0.12 for the tile system, and held-out accuracy differed by only 0.02, so the manipulation works. No metric results have been read yet.
- **The Mac restarted at about 06:51 UTC** under memory and disk pressure. Three PyTorch jobs were running at once, swap reached 11 GB and the disk was full. Nothing committed was lost.
  - Since 08:09 UTC one chain runs one job at a time: E44, then the last three E39 networks, then E41 (7 of 42 done).
  - Logs are in `results/icml_logs/`.
  - The CSD3 shared connection closed with the restart. Run `ssh -fNM csd3` when you want the cluster checked.
- **Paper:**
  - the eight-VLM section is now a paragraph in Section 6, which frees space for E44;
  - the language paragraph is rewritten with fewer numbers per sentence;
  - the figure's internal codes are removed;
  - the figure has an E44 panel ready to replace the circular cue-conflict sweep;
  - three references were added and checked (Brendel and Bethge 2019; Geirhos et al. 2018; Baker et al. 2018).

## 0. Since 05:26 UTC (read this first)

- **A second fresh independent review** read the three-domain PDF at 05:35 UTC. It put acceptance at **0.16** as drafted, with the pending results coming out as it expected (0.32 if they go well, 0.05 if badly). It estimated **about 0.30** with its five changes. Review file: `/private/tmp/claude-502/-Users-eb2007-playground/0697923a-72cf-46b0-9387-791190c6bf42/scratchpad/review_0535.md`. It is not committed.
- **Its changes, and where each stands:**
  1. **Repair the language arm: done.** A second post hoc set (DECISIONS row 150) found:
     - across seeds, answer agreement and accuracy correlate at **0.94**, so agreement tracks heuristic reliance as accuracy does;
     - removing the 322 high-overlap non-entailed items changes nothing;
     - given accuracy, the partial correlations are **equivalent to zero at |rho| < 0.3**, and so is error consistency;
     - the 27 dissociating items are too unreliable to test anything (**split-half 0.06**).
     The paper now also states that all three registered E40 predictions failed.
  2. **Co-occurrence tested in distribution on the copies: registered and coded.** E43 (row 152) was registered before any AU12 or AU6 cell existed. The ideal observers run first and give the prediction. The copies' run waits for the cluster.
  3. **The count made prospective, and the E41/E39 checks registered before their outputs: done.**
     - E42 (row 151) fits the count on a 20% pilot and checks it on held-out images, and adds a texture-free sweep. It runs when E41's answers are complete.
     - E41 robustness checks (row 149): without the Stylized-ImageNet networks, ImageNet-1k only, equivalence, leave one family out.
     - E39 prediction (c) (row 149): on the 12 distortion sets, agreement ranks each pair as accuracy does.
  4. **Refocus and remove the overclaims: done.**
     - abstract at 200 words;
     - the introduction now targets error consistency's stated purpose ("accuracy alone cannot distinguish between strategies");
     - six references added (Meding 2022, Juneja 2023, Hermann 2024, Muttenthaler 2023, Peterson 2019, Avitan and Golan 2025);
     - Section 7 cut to one paragraph, with the rest moved to the appendix;
     - the listed overclaims fixed, such as "the count predicted", "only through accuracy", "prototypes tell no pair apart", the 7% false-Aligned rate and the AU17 denominator;
     - Section 3 now states and proves the accuracy inside answer agreement and observed consistency.
  5. **More seeds: needs you** (section 6). E36 already trains second seeds of the AU12 and AU6 copies.

## 1. Summary

- **Your last message asked for a study with a high chance of acceptance, pivoting if needed.**
- **An independent panel re-review of the 04:25 UTC PDF put acceptance at:**
  - 1 to 2% as drafted;
  - **about 14%** if the copies behave as predicted;
  - 28 to 32% with all five changes it recommended.
- **Its main criticisms:**
  - E38 (shape and texture) was expected by construction;
  - E37 is arithmetic;
  - E36's randomised arm was circular;
  - E38's failed prediction was unreported, and one sentence was wrong;
  - the paper was two papers in one.
- **I pivoted the paper to the question the review proposed: can human-alignment metrics tell which cues a model uses?**
  - It is now tested on models with known cue use in three domains: faces, objects and language.
  - It is committed, builds cleanly, and the main text ends early on page 8.
  - The pre-pivot draft is `main_v3.tex` at commit `4f7192d3`. Nothing was deleted.
- **New study E40: language, with nothing built into the design.**
  - The models are McCoy et al.'s 100 BERT fine-tuning seeds. They reach nearly equal MNLI accuracy (83.7 to 84.8%), but rely on lexical overlap to very different degrees (HANS non-entailed accuracy 6.5 to 28.7%).
  - **All three recorded predictions failed, and the paper says so.**
  - On natural MNLI items, three metrics tracked heuristic reliance, each at rho about 0.33: agreement with people, observed consistency and closeness in accuracy. **Error consistency did not (0.06).**
  - A follow-up, labelled post hoc and logged before it ran, explains why. Accuracy itself tracks reliance (rho 0.32). Holding accuracy fixed, agreement drops to 0.10 (95% CI -0.23 to 0.31).
  - The 27 natural items that pull the cue apart from the label showed nothing.
  - So agreement followed cue use only as far as accuracy did.
- **The detection count, the review's change 5.**
  - The formula is k\* = n(m - d_co)/(d_dis - m).
  - It is pinned. It reproduces E37 (k\* = 4) and both E38 sweeps (373 and 693, inside the observed brackets of 320 to 640 and 640 to 1,200).
  - It replaces a sweep with two pilot numbers. The paper presents it as a planning tool, not as a test.
- **E36's circular arm is fixed, before any E36 cell exists (addition (c)).** A copy's cue is set on one half of the held-out configurations, and the randomised metrics are scored on the other half.
- **Running at 05:26 UTC:**
  - **E39**, model-vs-human's own 17-dataset aggregate for the eight networks: inference is on network 4 of 8.
  - **E41**, E38 at scale with 50 ImageNet classifiers: downloading and scoring network 2 of 42. Its predictions were recorded before any download.

## 2. The re-review's five changes, and where each stands

| # | Change asked for | State |
|---|---|---|
| 1 | A test bed where cue use differs without design (BERT seeds, HANS, ChaosNLI), or E38 at scale | **E40 done**: all predictions failed; the accuracy channel. **E41 running** (50 classifiers) |
| 2 | More seeds and equivalence (TOST) tests | **Not done.** Seeds need GPU time on an already long queue; see section 6 |
| 3 | E36 with an independent ground truth and 5 to 10 seeds | **Disjoint halves done** (addition (c)). Seeds unchanged (three per base) |
| 4 | Restructure: Section 6 shorter, no E-codes in the main text, recommendation (i) dropped | **Done.** A new Section 5, "Beyond Faces"; CEA and the eight VLMs condensed to about 1.5 pages; recommendations rewritten |
| 5 | A predictive formula for the sweeps | **Done** (the detection count) |

**Smaller fixes from the review, all done:**
- E38's error-consistency prediction is reported as failed in three of six cells.
- The wrong sentence ("0.09 below ... 0.07") is corrected.
- The cue-conflict correlation across networks is labelled "by construction".
- AlexNet's shape bias is reconciled with Geirhos et al. (2019): they used a Caffe AlexNet, we use torchvision's.
- Proposition 2's wording: it bounds a mean squared output difference, not "agreement".
- The proof's last step is matched to the statement.
- E37 is given as the arithmetic k/(76+k).
- Table 1 has the quarter-dose column.
- The eight-model correlations have interval macros.
- Three references were added, each checked against its ACL Anthology record.

## 3. The paper now

- **Title (unchanged):** "When Cues Co-occur, Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Models with Known Cue Use".
- **Sections:**
  1. Introduction.
  2. Related work.
  3. When can agreement show cue use? (Propositions 1 and 2, the detection count, the accuracy channel.)
  4. Faces: VLM copies with known cue use (Table 1, ideal observers, the dissociation sweep, tied copies).
  5. Beyond faces: shape and texture (E38, with E41 and E39 pending) and lexical overlap (E40).
  6. Cue Effect Alignment.
  7. Eight open VLMs.
  8. Discussion.
- **Figure 2** is a 2 x 2 grid: the faces sweep, the object pairs, the object sweep with k\* marked, and a language panel (E40).
- **Still pending (orange in the PDF):**
  - the copies' results, E30 and E36, which wait for cluster cells;
  - E41 and E39, running on the Mac;
  - E25 photographs, E32 and E33, on the cluster.

## 4. New analyses since the 04:25 report

Each was defined in `research/DECISIONS.md` and committed before it ran. Post hoc analyses are labelled as such.

| Code | Decisions row | State |
|---|---|---|
| E39: model-vs-human's own aggregate (17 datasets) for E38's eight networks | 143 | Inference running (network 4 of 8); analysis follows |
| E40: 100 BERT seeds, lexical overlap, against people's labels on MNLI and ChaosNLI | 144 | **Done.** Pinned; a second run was byte-identical. All three predictions failed |
| E40 follow-ups: accuracy channel, overlap threshold, natural read-out (post hoc) | 145 | **Done.** Pinned |
| E41: E38 at scale (50 ImageNet classifiers). Does agreement on natural images track shape bias beyond accuracy? | 146 | Running (network 2 of 42); downloads at about 2.5 MB/s |
| Detection count (k\*) for E37, E38 and E40 | 147 | **Done.** Pinned |
| E36 addition (c): disjoint halves | 148 | Committed before any E36 cell existed |

**E40 in numbers.** Spearman's rho across the 100 seeds, against HANS non-entailed accuracy. The 95% CIs resample items and runs.

| Metric against people | Co-occurring (9,788 items) | Given accuracy (post hoc) | Dissociating (27) |
|---|---|---|---|
| Answer agreement | 0.33 (0.01, 0.51) | 0.10 (-0.23, 0.31) | 0.12 (-0.31, 0.40) |
| Observed consistency | 0.35 (0.01, 0.51) | 0.16 (-0.22, 0.34) | 0.10 (-0.31, 0.40) |
| Error consistency | 0.06 (-0.26, 0.34) | 0.02 (-0.25, 0.30) | 0.03 (-0.29, 0.32) |
| Closeness in accuracy | 0.32 (0.02, 0.51) | (not defined) | 0.10 (-0.30, 0.40) |

## 5. Honest estimate

- **The panel's figure for the 04:25 draft** was about 14%, if the copies behave as predicted.
- **What has changed since:** three and a half of its five changes are done, and a third domain is in.
- **My own guess, not yet checked: 20 to 25%,** if the copies' cells arrive in time.
- **What lifts it:**
  - a general claim tested in three domains;
  - an honest record of failed predictions;
  - a usable planning formula;
  - the accuracy-channel finding, which applies to any benchmark that ranks models by agreement with people.
- **What holds it down:**
  - the faces results are still pending;
  - E40's key analysis is post hoc;
  - the copies have three seeds at most.
- **E41 is the swing factor.** It asks E40's question in vision with 50 networks, and its predictions were recorded before any download. If agreement there also follows shape bias only through accuracy, the cross-domain claim holds both post hoc (language) and with recorded predictions (vision).
- **Next:** a fresh independent review of the PDF once E41 and E39 are in, to check my number.

## 6. What needs you

- **More seeds (change 2).**
  - Five more tied seeds per base for E36, and two more seeds each for the AU12, AU6 and planted copies.
  - This would answer the "three seeds" criticism and allow equivalence tests.
  - Cost: about 20 trainings plus scoring, roughly 150 to 250 GPU hours, behind an already long queue. About 1,880 hours are left.
  - I have not submitted these. Say if you want them.
- **E33 (Gemma 4 31B) and E35/E36.** I started these on your broad mandate. Confirm them, or cancel.
- **Render-set release:** DECISIONS row 117.
- **Deadlines:**
  - OpenReview profiles by 31 December;
  - abstract, author list and reciprocal reviewer by 14 January;
  - the fee;
  - submission by 22 January;
  - the pdflatex font check;
  - the AI Disclosure sign-off.

## 7. Cluster (CSD3, 05:18 UTC)

- **Running:** E26 scoring (human avatar 0 to 2, shuffled avatar 0), and the E26, E27 and E28 smoke trains. There are 9,644 E26 cells so far.
- **Pending on priority:**
  - the rest of E26 to E28 scoring;
  - the E35 trains;
  - the E36 smoke test and chain;
  - the E25 render chain;
  - E32 and E33.
- **No E36 cell exists yet,** which is why addition (c) could still be made.
- **Not touched:** your swm jobs and the intr partition.

## 8. Earlier tonight, in brief

- **First panel review, 02:00 UTC:** 2 to 3% as drafted. Rescoped; E36 and E37 added; E38 run. In E38, no metric on natural images ranks a shape-biased network above its texture-biased twin.
- **The E25 render failure at 01:09 UTC** was fixed with `peft` 0.11.1 in the MagicFace environment, and 138 jobs were resubmitted by 02:41 UTC.

## 9. Why the thread keeps settling

T3 settles a thread automatically when a pull request linked to it merges, so each merge of the ICML branch settles this thread. I unsettle it after every merge; nothing is wrong with the thread.

Last updated: 26 Dec 2026, 11:28 UTC.
