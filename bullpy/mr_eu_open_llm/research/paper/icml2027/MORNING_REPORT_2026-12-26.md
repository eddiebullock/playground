# Morning report, 26 December 2026

Written overnight, from 25 Dec 23:15 UTC onwards, and updated as work landed. The last update time is at the bottom.

## 1. Where the paper stands

- **The reframe.**
  - An independent AC-and-reviewers read of the restructured draft (25 Dec, 23:15) put acceptance at about 10% as drafted.
  - It estimated 30 to 40% if the paper were rebuilt around the fine-tuned copies with known cue use.
  - It has been rebuilt:
    - new title: "Agreement Is Not Cue Use: Testing Human-Alignment Metrics on Vision-Language Models with Known Facial Cue Use";
    - research question: can behavioural alignment metrics tell which cues a model uses?;
    - the copies are the ground truth, E30's metric table is the main result, and the ten-VLM study is the application.
  - The draft is `research/paper/icml2027/latex/main_v3.tex` with `appendix_v3*.tex`. `main.tex` and `appendix.tex` are not changed.
- **Built PDF.** No undefined references and no overfull boxes. The main text ends on page 7; the Impact Statement is on page 7. Results still to come are in orange.
- **Merged:** PR #147. The thread was unsettled after the merge (see section 6).

## 2. New studies tonight (each defined in DECISIONS and committed before it ran)

| Code | What | State |
|---|---|---|
| E30 | Every metric on every pair of fine-tuned copies (the main table) | Script committed; waits for the E26 to E28 cells |
| E31 | Stage 2 placebo: the natural-item pattern score with another clip's face | **Done.** With the real face every model passes (0.26 to 0.55, P <= .015); with another clip's face none does (-0.04 to 0.15, P >= .12). The score depends on the face shown. |
| E32 | Stage 3 under the neutral wording W1, four models | Queued (42819489 to 42819509) |
| E33 | Gemma 4 31B on avatars, frozen wording (the reduced WP8) | Queued (42819510 to 42819518). **Started on your broad mandate ("different studies are fine"); please confirm.** |
| E34 | Ideal-observer copies run through E30's code: the prediction for the main table, recorded before any copy trains, and an end-to-end test of E30's code | Running on the Mac |
| E35 | The headline pair (AU12 copy vs AU6 copy, with human and reseeded copies as reference) on a second base model, Gemma 4 E2B | Queued (42820393 to 42820415, about 40 GPU-hours) |

## 3. Cluster

- GPU balance: 1,888 hours available.
- Estimated starts at 23:42 UTC on 25 Dec:
  - E25 photo render: 26 Dec 13:55;
  - E26 trains: 14:05;
  - E27 trains: 18:17;
  - E28 trains: 20:00 to 21:05;
  - E32 and E33: 27 Dec 00:20 to 04:00.
- The CPU smoke jobs for E26 to E28 sit behind other users on icelake. Two short GPU smoke chains were added, so that the shared training and scoring code is tested before the real trains start:
  - Qwen (42820462 to 42820465);
  - E35 Gemma smoke (42820393).
- Your swm jobs were not touched.

## 4. Honest estimate

Pending.

## 5. What needs you

- **E33** (Gemma 4 31B, the reduced WP8): confirm, or say if you want it cancelled.
- **Render-set release** (DECISIONS row 117).
- **Deadlines:** OpenReview profiles by 31 December; abstract, author list and reciprocal reviewer by 14 January; the fee; submission by 22 January; the pdflatex font check; the AI Disclosure sign-off.

## 6. Why the thread keeps settling

T3 settles a thread automatically when a pull request linked to it merges. Each merge of the ICML branch therefore settled this thread. I unsettle it after every merge; nothing is wrong with the thread.
