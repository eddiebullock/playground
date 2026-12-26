# Morning report, 26 December 2026

Written overnight, from 25 Dec 23:15 UTC onwards, and rewritten as work landed. The last update time is at the bottom.

## 1. Summary

- An independent panel review (an area chair and three reviewers, run as a separate agent on the built PDF) put acceptance at **2 to 3% as the draft stood** at 02:00 UTC, because its main table was still empty.
- Its estimates by outcome:
  - **(a)** the fine-tuned copies behave as the ideal observers predict: **18%**, or **about 30% if the paper is rescoped** around what the copies can and cannot show;
  - **(b)** the copies are noisy: 4%;
  - **(c)** a surprise: 10 to 20%.
- **I rescoped the paper as it advised.**
  - The claim is now conditional: agreement can show which cue a model uses only on items where the cues come apart.
- **New since 03:05 UTC: E38, a second domain with nothing built into the design** (section 3).
  - The test: public ImageNet classifiers whose shape or texture bias others measured, scored against model-vs-human's human trials.
  - On natural images, no metric ranked a shape-biased network above its texture-biased twin. Answer agreement ranked the AlexNet pair the wrong way round.
  - Cue-conflict and texture-free images ranked both pairs by shape bias.
  - A natural set needed 640 to 1,200 cue-conflict images before agreement followed cue use.
  - This answers the review's main objection (W1) with networks nobody trained for our purpose.
  - New title: **"When Cues Co-occur, Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Models with Known Cue Use"**.
- I added the two studies the review asked for:
  - **E37**, done: a dissociation sweep;
  - **E36**, queued: copies trained where the two smile cues never come apart.
- **The E25 photograph render failed at 01:09 UTC**, and Slurm cancelled 138 jobs that depended on it. The cause was fixed, and everything was resubmitted by 02:41 UTC (section 4).
- **Nothing needs you before the cluster results arrive.** Section 6 lists your decisions.

## 2. What the review found, and what changed

The review's main weaknesses, and what was done about each:

| | Weakness | Done |
|---|---|---|
| W1 | The headline (agreement cannot tell an AU12 copy from an AU6 copy) is built into the design, and E34 already shows the natural faces can tell them apart | Rescoped: detection depends on items where the cues come apart, and E37 measures how many are needed. **E38** repeats the test on public ImageNet classifiers with independently measured shape bias |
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

The built PDF has no errors, undefined references or overfull boxes. With E38 added, the main text ran a column past page 8. It was cut back by shortening the abstract, related work, captions and repeated sentences, and it now ends on page 8 with about four lines spare.

## 3. New studies tonight

Each was defined in `research/DECISIONS.md` and committed before it ran.

| Code | What | State |
|---|---|---|
| E30 | Every metric on every pair of fine-tuned copies (the main table) | Waits for the E26 to E28 cells |
| E31 | Stage 2 placebo | Done earlier: the natural-item score depends on the face shown |
| E32, E33 | Stage 3 under the neutral wording; Gemma 4 31B on avatars | Queued |
| E34 | Ideal-observer predictions for E30 | Done (pinned). Prototypes tell no pair apart. Natural faces tell the AU12 and AU6 copies apart only through the crops where AU6 and AU12 come apart. Randomised configurations tell every pair apart on raw CEA and the Happy row |
| E35 | The headline pair on a second base model (Gemma 4 E2B) | Smoke test passed (01:19 UTC); the four trains are queued |
| **E36** | **Tied copies** (DECISIONS row 140): trained only on the 2,318 of 3,531 configurations where AU6 and AU12 are both present or both absent. There are three seeds on Qwen3-VL-4B and three on Gemma 4 E2B, plus a reseeded AU12 copy and a reseeded AU6 copy on Qwen. Four readings: (1) which cue each copy uses; (2) whether the seed or the base model decides; (3) whether each metric names the right cue; (4) comparison with people | 35 jobs queued (smoke 42823816 first). **The analysis code was committed (7c94f07a) before any cell exists.** The ideal-observer baseline is pinned, and it is not neutral: weights are almost equal (0.993 against 0.994), yet the measure reads 0.23 AU12-led, because AU12-only faces are more often bilateral. So a copy's lean counts as its own only beyond that baseline (recorded in DECISIONS before any cell) |
| **E37** | **Dissociation sweep** (row 141): E30's natural-face block on subsets of the 93 crops with 0, 2, 5, 10 or 17 crops where AU6 and AU12 come apart (200 subsets each) | **Done for the ideal observers** (pinned; two runs gave identical bytes). See below. The run on the real copies waits for their cells |
| **E38** | **Shape and texture** (row 142): eight public ImageNet classifiers (torchvision, and Geirhos et al.'s Stylized-ImageNet weights) scored against model-vs-human's human trials, on natural, texture-free and cue-conflict images, using E30's rule and margins. The prediction was recorded before any model ran | **Done** (pinned; two runs gave identical bytes). See below. Runs on the Mac CPU; images and trials stay in a git-ignored folder |

E37, ideal observers:

| Dissociating crops | 0 | 2 | 5 | 10 | 17 |
|---|---|---|---|---|---|
| Mean lambda_min | 0 | 0.06 | 0.14 | 0.24 | 0.35 |
| AU12 vs AU6 told apart by agreement | 0% | 0% | 100% | 100% | 100% |
| ... by error consistency | 0% | 0% | 6% | 85% | 100% |
| ... by slopes | 0% | 0% | 100% | 100% | 100% |
| ... by accuracy | 0% | 0% | 0% | 0% | 0% |
| Shortcut vs human, by agreement, error consistency, slopes | 100% | 100% | 100% | 100% | 100% |

On natural faces, whether a metric can tell an AU12 rule from an AU6 rule depends on a handful of items where the two cues come apart; accuracy never can. Telling a planted shortcut from the human rule needs no such items. This is now panel (a) of Figure 3 and a paragraph in Section 5.

E38, public classifiers (shape bias: people 0.96; ResNet-50 and AlexNet trained on ImageNet 0.21 and 0.24; the same trained on Stylized-ImageNet 0.81 and 0.77):

| | Natural images | Texture-free | Cue-conflict |
|---|---|---|---|
| Answer agreement, ResNet-50 pair (SIN minus IN) | -0.03 | ranked by shape bias | ranked by shape bias |
| Answer agreement, AlexNet pair | **-0.06** (wrong way) | ranked by shape bias | ranked by shape bias |
| Error consistency | +0.09 and below its margin (ResNet-50), the size of the gap between two texture-biased ResNet-50s | same direction, short of its margin | reached its margin once in four |
| Spearman with shape bias across the eight networks (agreement) | -0.19 | 0.83 to 0.97 | 1.00 |

Sweep: cue-conflict images were added to the natural set. Agreement ranked the ResNet-50 pair by shape bias only at 640 images (lambda_min 0.36), and the AlexNet pair only at all 1,200. With up to 40 images it ranked the AlexNet pair the other way in most subsets.

One caveat, stated in the paper: error consistency on natural images correlates 0.45 with shape bias across the eight networks.

## 4. Cluster

- **At 04:20 UTC:**
  - Scoring for E26 to E28 has started: `e26_human_avatar_0` is running, and its first cell file exists.
  - All eight E26 to E28 trains finished earlier, including permuted (42814884) and shuffled2 (42817479).
  - Pending on priority:
    - the rest of the E26 to E28 scoring;
    - the E35 trains (42822103, 42822109, 42822115, 42822121);
    - the E36 smoke test (42823816) and its trains;
    - the E25 render validation (42823528) and its chain;
    - E32 and E33.
- **Earlier failure, now fixed.**
  - The E25 photograph render (42813027) failed at 01:09 UTC. The MagicFace environment saw a newer `peft` that its `transformers` cannot load.
  - Slurm then cancelled the 138 jobs that depended on it.
  - The fix: `peft` 0.11.1 was installed into that environment only.
  - Everything was resubmitted by 02:41 UTC. The record is `ext/resubmit_20261226.txt` on CSD3.
  - At 02:55 UTC the E25 photograph scoring was set to nice 10, so the copies' cells, which E30 and E36 need, come first.
- **GPU balance:** about 1,880 hours.
- **Not touched:** your swm jobs and the intr partition.

## 5. Honest estimate

- **About 30%,** if the copies' cells arrive by about 10 January and behave as E34 predicts. This is up from 25 to 30%.
  - E38 removes the objection that the main result is built into the design.
  - It also takes the claim beyond faces, which suits ICML's general audience.
  - It rests on two stylised and ImageNet pairs, which a reviewer can call thin.
- **Two things would raise it further:**
  - E36 gives a clear answer;
  - E25's photographs repeat the avatar results.
- **If the copies are noisy,** the paper still has the theory, E34, E37 and E38. That is a smaller but coherent paper, at about 10 to 15%.
- **Next:**
  - a fresh independent review of the new PDF, to check this estimate rather than trust my own;
  - further studies if that review points to them.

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

Last updated: 26 Dec 2026, 04:25 UTC.
