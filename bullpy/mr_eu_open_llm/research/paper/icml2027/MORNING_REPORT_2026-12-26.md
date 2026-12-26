# Morning report, 26 December 2026

Written overnight, from 25 Dec 23:15 UTC onwards, and rewritten as work landed. The last update time is at the bottom.

## 1. Summary

- An independent panel review (an area chair and three reviewers, run as a separate agent on the built PDF) put acceptance at **2 to 3% as the draft stood** at 02:00 UTC, because its main table was still empty.
- Its estimates by outcome:
  - **(a)** the fine-tuned copies behave as the ideal observers predict: **18%**, or **about 30% if the paper is rescoped** around what the copies can and cannot show;
  - **(b)** the copies are noisy: 4%;
  - **(c)** a surprise: 10 to 20%.
- **I rescoped the paper as it advised.**
  - New title: **"When Cues Co-occur, Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Vision-Language Models with Known Facial Cue Use"**.
  - The claim is now conditional: agreement can show which cue a model uses only on items where the cues come apart.
- I added the two studies the review asked for:
  - **E37**, done: a dissociation sweep;
  - **E36**, queued: copies trained where the two smile cues never come apart.
- **The E25 photograph render failed at 01:09 UTC**, and Slurm cancelled 138 jobs that depended on it. The cause was fixed, and everything was resubmitted by 02:41 UTC (section 4).
- **Nothing needs you before the cluster results arrive.** Section 6 lists your decisions.

## 2. What the review found, and what changed

The review's main weaknesses, and what was done about each:

| | Weakness | Done |
|---|---|---|
| W1 | The headline (agreement cannot tell an AU12 copy from an AU6 copy) is built into the design, and E34 already shows the natural faces can tell them apart | Rescoped: the paper now says detection depends on items where the cues come apart, and E37 measures how many are needed |
| W2 | Copies told which cue to use are a weak test; the real question is which cue a model picks when the data do not say | E36: copies trained only where AU6 and AU12 occur together (queued) |
| W3 | The positive case for the eight VLMs rests on weak stimuli | Partly: the claims are narrowed, and observer percentiles are reported. Photographs (E25) are queued |
| W4 | Two papers in one; too much shorthand | A glossary at the start of the appendix; Section 6 compressed |
| W5 | One seed per copy | E36 adds reseeded AU12 and AU6 copies, and three seeds per tied copy |
| W6 | The theory is oversold; prior work on feature attribution is missing | Proposition 1 is introduced as elementary (a failure of positivity). Ten citations were added, each checked against arXiv: underspecification, shortcut learning, texture bias, unrestricted permutation importance, Shapley extrapolation and others |
| W7 | The decision rule is lenient | Not yet changed. The plan is to lead with joint intervals and observer percentiles |

All 15 of the review's factual errors are fixed, except one that is only partly addressed (item 11, how strongly CEA sees a cue substitution). Examples of the fixes:

- the 32B and 31B models ran the face swap only;
- accuracy's difference is 0.09 (0.03 to 0.15), below the 0.10 margin;
- every Aligned value on the four datasets is below the median observer.

The built PDF has no errors, undefined references or overfull boxes. The main text ends partway down page 8.

## 3. New studies tonight

Each was defined in `research/DECISIONS.md` and committed before it ran.

| Code | What | State |
|---|---|---|
| E30 | Every metric on every pair of fine-tuned copies (the main table) | Waits for the E26 to E28 cells |
| E31 | Stage 2 placebo | Done earlier: the natural-item score depends on the face shown |
| E32, E33 | Stage 3 under the neutral wording; Gemma 4 31B on avatars | Queued |
| E34 | Ideal-observer predictions for E30 | Done (pinned). Prototypes tell no pair apart. Natural faces tell the AU12 and AU6 copies apart only through the crops where AU6 and AU12 come apart. Randomised configurations tell every pair apart on raw CEA and the Happy row |
| E35 | The headline pair on a second base model (Gemma 4 E2B) | Smoke test passed (01:19 UTC); the four trains are queued |
| **E36** | **Tied copies** (DECISIONS row 140): trained only on the 2,318 of 3,531 configurations where AU6 and AU12 are both present or both absent. There are three seeds on Qwen3-VL-4B and three on Gemma 4 E2B, plus a reseeded AU12 copy and a reseeded AU6 copy on Qwen. Four readings: (1) which cue each copy uses; (2) whether the seed or the base model decides; (3) whether each metric names the right cue; (4) comparison with people | 35 jobs queued (smoke 42823816 first). Analysis code to be committed before any cell is pulled |
| **E37** | **Dissociation sweep** (row 141): E30's natural-face block on subsets of the 93 crops with 0, 2, 5, 10 or 17 crops where AU6 and AU12 come apart (200 subsets each) | **Done for the ideal observers** (pinned; two runs gave identical bytes). See below. The run on the real copies waits for their cells |

E37, ideal observers:

| Dissociating crops | 0 | 2 | 5 | 10 | 17 |
|---|---|---|---|---|---|
| Mean lambda_min | 0 | 0.06 | 0.14 | 0.24 | 0.35 |
| AU12 vs AU6 told apart by agreement | 0% | 0% | 100% | 100% | 100% |
| ... by error consistency | 0% | 0% | 6% | 85% | 100% |
| ... by slopes | 0% | 0% | 100% | 100% | 100% |
| ... by accuracy | 0% | 0% | 0% | 0% | 0% |
| Shortcut vs human, by agreement, error consistency, slopes | 100% | 100% | 100% | 100% | 100% |

On natural faces, whether a metric can tell an AU12 rule from an AU6 rule depends on a handful of items where the two cues come apart; accuracy never can. Telling a planted shortcut from the human rule needs no such items. This is now Figure 5 and a paragraph in Section 5.

## 4. Cluster

- **Failure and fix.**
  - The E25 photograph render (42813027) failed at 01:09 UTC with an import error. The MagicFace environment saw a newer `peft` from the study environment, which its `transformers` cannot load.
  - Slurm then cancelled the 138 jobs that depended on it, through afterok dependencies:
    - every E25 render shard and its scoring;
    - photograph scoring for E26 to E28 and E35;
    - the E27, E28 and E35 prototype runs.
  - The fix: `peft` 0.11.1 was installed into that environment only. MagicFace then built on the login node.
  - Everything was resubmitted by 02:41 UTC (the record is `ext/resubmit_20261226.txt` on CSD3; the old job lists are kept as `ext/e25_*_jobs_failed_20261226.txt`). The new render chain starts with validation job 42823528.
- **Done:**
  - all eight E26 to E28 trains (human, shuffled, shortcut, seed2, smile12, smile6, shortcut25, shortcut50), about 58 minutes each;
  - the Qwen and Gemma GPU smoke tests.
- **Running at 03:00 UTC:** the shuffled2 and permuted trains, both at step 700 of 882.
- **Queued:**
  - the avatar, natural and prototype scoring for E26 to E28;
  - E35, E36, E25, E32 and E33.
  - At 02:55 UTC the E25 photograph scoring was set to nice 10 (15 for the two larger models), so the copies' cells, which E30 and E36 need, come first. This is logged in `ext/e25_arm_jobs.txt`.
- **GPU balance:** 1,884 hours.
- **Not touched:** your swm jobs and the intr partition.

## 5. Honest estimate

- **About 25 to 30%,** if the copies' cells arrive by about 10 January and behave as E34 predicts. The panel's figure for that case was 30% after rescoping.
- Two things would raise it:
  - E36 gives a clear answer: the tied copies pick a cue that the seed or base model decides, and agreement on natural faces cannot say which;
  - E25's photographs repeat the avatar results.
- If the copies are noisy, the estimate falls below 10%. The paper would then have to be reframed around E34, E37 and the theory.
- I am working on further ways to raise the estimate while the queue runs (see STATE.md).

## 6. What needs you

- **E33** (Gemma 4 31B, the reduced WP8) and **E35/E36**: I started these on your broad mandate ("different studies are fine"). Confirm, or say if you want any cancelled.
- **Render-set release** (DECISIONS row 117).
- **Deadlines:**
  - OpenReview profiles by 31 December;
  - abstract, author list and reciprocal reviewer by 14 January;
  - the fee;
  - submission by 22 January;
  - the pdflatex font check;
  - the AI Disclosure sign-off.

## 7. Why the thread keeps settling

T3 settles a thread automatically when a pull request linked to it merges. Each merge of the ICML branch therefore settles this thread. I unsettle it after every merge; nothing is wrong with the thread.

Last updated: 26 Dec 2026, 03:05 UTC.
