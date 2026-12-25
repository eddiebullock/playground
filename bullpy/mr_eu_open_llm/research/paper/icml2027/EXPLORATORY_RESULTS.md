# Exploratory analyses E1 to E7: what they found

**Run:** 2026-12-13. **Defined:** DECISIONS 2026-12-13 (decisions table row 107 for E1 to E5; row 108 for E6 and E7, which also records what was already known when they were defined), with every detail fixed before the analysis it governs ran. **Script:** `research/scripts/icml_exploratory.py`, 15 tests in `tests/test_icml_exploratory.py`. **Outputs:** `research/reproduction/icml_e{1..5}_*.json`. **Registry:** the two sections dated 2026-12-13 at the end of `RESULTS_REGISTRY.md`.

All five are post hoc and descriptive. They read only locked outputs and public human data. None changes a frozen verdict, and the paper labels each one exploratory. Each analysis first reproduces its locked inputs: A1 and A3 accuracies and deltas to 1e-12, the output correlation to 1e-12, residual CEA to 1e-9.

## E1. What a fixed-first design would have reported

The acted label was listed first in A1's rotation 0 on all 243 items, which is the withdrawn v1 layout run with the fixed decoder.

| Input | Model | Accuracy, target first | Rotation mean | Face-swap delta, target first | Rotation mean |
|---|---|---|---|---|---|
| Composite (A1) | Qwen3-VL | .457 | .469 | .403 | .402 |
| | Gemma 4 | .379 | .402 | .222 | .228 |
| | Molmo2 | .198 | .163 | .095 | .071 |
| Single face (A3) | Qwen3-VL | .325 | .282 | .280 | .244 |
| | Gemma 4 | .374 | .371 | .239 | .216 |
| | Molmo2 | .140 | .072 | .115 | .063 |

**Reading.**
- For the two stronger models, a target-first layout changes accuracy and the face-swap delta by at most .043 (Qwen3-VL's single-face accuracy, .0428). That is less than the pasted advice expected, so the "naive-evaluation gap" is not a headline.
- Position matters most for the weakest model. Molmo2's single-face accuracy is .140 with the target first and .025 with it in the second slot (rotation 4). Its face-swap delta nearly doubles with the target first.
- Accuracy by rotation varies even for the stronger models: Gemma 4's composite accuracy ranges from .354 to .444 across the five orders. So any single order carries a position error of this size, in a direction that differs between models.

## E2. People's accuracy on the same items

- **Respondents:** mean accuracy .689 (actor bootstrap .658 to .718), from 57 to 299 respondents per item.
- **Crowd mode:** the acted label is people's single most common answer on .881 of items (.848 to .910).
- **Hardest labels:** Kind .229, Unfriendly .241 and Jealous .257. For these three, the crowd mode is the acted label on only .20 to .29 of items.
- **Models,** for comparison (locked): composite accuracy .469, .402 and .163, and single-face accuracy .282, .371 and .072, for Qwen3-VL, Gemma 4 and Molmo2.
- **The comparison is not like for like.** People saw the full silent clip under a different procedure. The analogue of a model's arg max is the crowd mode. The analogue of a sampled answer is mean respondent accuracy.

## E3. A noise ceiling for answer agreement on the renders (IMPACT_PLAN step 11)

| Data | Model | Output r | Ceiling | Corrected output r | Corrected residual CEA (locked) | Locked decision |
|---|---|---|---|---|---|---|
| basic WC | Gemma 4 | .140 | .928 | .151 (.136 to .165) | .399 | Aligned |
| basic EA | Gemma 4 | .229 | .964 | .238 (.216 to .258) | .527 | Aligned |
| conversational EA | Gemma 4 | .138 | .833 | .165 (.146 to .186) | .387 | Aligned |
| Liu (second sample) | Gemma 4 | .290 | .916 | .316 (.289 to .345) | .504 | Aligned |
| conversational WC | Gemma 4 | -.030 | .844 | -.035 | .026 | Not aligned |

**Reading, by the rule fixed before running.**
- On every cell where Gemma 4 is Aligned, the upper end of the corrected output correlation lies below the corrected residual CEA. The gap survives the ceiling.
- The ceilings are high: human split-half reliability is .74 to .94 after Spearman-Brown, and model reliability .93 to .99. So the low answer agreement is not measurement noise.
- So it is a second finding: on the same randomised faces, a model whose cue effects line up with people's still agrees only weakly with their answers.
- The two statistics differ in kind (a correlation over stimuli against a cosine over cues), so this is an observation, not a test.
- **Qwen3-VL:** its model reliability on the conversational task is low (.45 and .18). Its answers there depend heavily on option order, which E5 shows from the other side.

## E4. Answer-level metrics on the natural clips

| Model | Accuracy | r, P(acted label) | JS divergence (bits) | Modal agreement | Error consistency | Pattern score (locked) | Randomised cues (locked) |
|---|---|---|---|---|---|---|---|
| Qwen3-VL | .469 | .360 | .363 | .475 | .100 | .549 | Inconclusive (A4), Not aligned (A9) |
| Gemma 4 | .402 | .444 | .349 | .450 | .161 | .418 | Aligned (A4 basic, A9) |
| Molmo2 | .163 | .306 | .362 | .149 | .039 | .543 | not run |

These are composite-input values with actor bootstrap intervals in the output file.

- **Single face:** Gemma 4 leads on every answer-level metric except the item correlation, where Qwen3-VL leads (.327 against .318). Molmo2 is last on all of them, including JS divergence (.664 bits).
- **Uniform reference:** a uniform guess has a JS divergence of .369 bits. On the composite input, all three models sit near it (.349 to .363), so no model's full response distribution is much closer to people's than a uniform guess.

**Reading.**
- Molmo2 is last by a wide margin on accuracy, item correlation, modal agreement and error consistency. Only on composite JS divergence is it level with Qwen3-VL. Yet the natural-clip pattern score puts it level with Qwen3-VL (.543 against .549).
- **Correction.** The commit message of `9f162b3` says "Molmo2 last on every one". That is wrong for composite JS divergence, as this note says.
- Between Qwen3-VL and Gemma 4, the answer-level metrics disagree. Accuracy and modal agreement favour Qwen3-VL; item correlation and error consistency favour Gemma 4, the model whose cue effects aligned. Most intervals overlap.
- No answer-level or natural-clip metric settles which model uses people's cues. That is the paper's claim, now shown on the same models with the metrics the literature uses. With two models tested under randomisation, no metric's agreement with CEA can be told apart from chance; the model panel (A10) is what would allow that.

## E5. Cue alignment under a single option order

| Data | Model | Residual CEA by single option order | Range | Full set (locked) |
|---|---|---|---|---|
| basic WC | Gemma 4 | .406, .387, .395, .373, .360, .384 | .046 | .386, Aligned |
| basic EA | Gemma 4 | .548, .501, .514, .480, .484, .516 | .068 | .516, Aligned |
| Liu | Gemma 4 | .489, .474, .481, .482, .471, .480 | .018 | .483, Aligned |
| basic EA | Qwen3-VL | .306, .355, .241, .254, .219, .163 | .192 | .264, Inconclusive |
| Liu | Qwen3-VL | .309, .331, .211, .229, .184, .080 | .250 | .230, Not aligned |
| conversational WC | Gemma 4 | -.019, -.036, -.069, .163 | .232 | .025, Not aligned |

**Reading.**
- **Gemma 4, basic emotions:** its alignment holds under every single option order, staying between .360 and .548 on all three basic-emotion samples.
- **Qwen3-VL:** its value moves by up to .25 with option order alone. On two of six orders it passes .30, the smallest effect of interest, on both basic EA and the Liu sample. So a cue-level comparison run under one option order could have reported a human-sized value for a model that the rotation-balanced analysis finds Not aligned on the Liu sample. Rotation matters for the cue test too, not only for accuracy.
- **Conversational task:** values are less stable for both models (ranges .159 to .287).

## E6. Does reordering a clip's frames change the answer? (A2's video route)

Script `research/scripts/icml_exploratory_e6_e7.py e6`; output `icml_e6_frame_order.json`. 243 clips, 17 actors, both models A2 ran. Its option-free change rates and between-shuffle rate equal A2's locked summary to 1e-12. Every condition sends the same eight frame slots: the shuffles and the reverse reorder the original eight frames; the apex condition repeats the apex frame eight times, so it removes the motion but not the input size; each truncation resamples eight frames inside the first or the last third of the clip.

| Model | Readout | Two shuffles disagree | Shuffle a | Shuffle b | Reverse | Apex frame repeated | Shuffles' excess over the reference | Apex repeated minus shuffles |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL | option-free | .193 | .189 | .226 | .169 | .366 | .014 (-.020 to .050) | .158 (.081 to .238) |
| | six-option | .095 | .123 | .103 | .132 | .198 | .019 (-.008 to .046) | .084 (.033 to .131) |
| Gemma 4 | option-free | .198 | .226 | .251 | .206 | .391 | .041 (-.013 to .093) | .152 (.105 to .202) |
| | six-option | .173 | .243 | .173 | .169 | .321 | .035 (-.017 to .093) | .113 (.064 to .158) |

**Reading, by the rule fixed before running.**
- **The models are not blind to order.** Scoring is exact and deterministic, so a model that ignored order would give the same answer under every reordering. Instead, any reordering changes the answer on about a tenth to a quarter of clips.
- **But the clip's own order is not special.** A random order departs from the clip's own order about as often as two random orders depart from each other. For Qwen3-VL the excess lies within .05 of that reference on both readouts (the option-free interval's upper end is .0498, at the margin). For Gemma 4 it is unclear: the point excess is .035 to .041, and the interval runs from below zero to .093.
- **What the frames show matters more than their order.** Replacing the clip by its apex frame, repeated so that the input size stays the same, changes the answer on .084 to .158 more clips than reordering does, with every interval above zero. Showing only one third of the clip also exceeds the reference in places: only the last third for Gemma 4 (.107 option-free, .070 six-option), only the first third for Qwen3-VL (.148 and .099).
- **What it licenses.** "Reordering changed the answers, but a random order departed from the clip's own order no more detectably than two random orders departed from each other; removing the motion changed them more." It does not license "the models ignore time" or "treat a clip as a bag of frames":
  - Gemma 4's interval reaches .09.
  - A2's confirmatory frame-order contrasts were Inconclusive, apart from one Opposes, and none was null.
  - Qwen3-VL's video input merges pairs of frames, so order within a pair is partly lost before the language model sees it.
- **Where it goes.** One sentence in the main text's supporting tests, with the table in the appendix. It answers the pasted advice's question ("do the models even change their answer when frames are shuffled?") without the "frame-order null" that does not exist.

## E7. What face-swap delta could the test detect with 243 items from 17 actors?

Script `research/scripts/icml_exploratory_e6_e7.py e7`; output `icml_e7_face_swap_sensitivity.json`. The item differences reproduce the locked deltas to 1e-12. Shift model: each model's own item differences, centred and then moved by the true delta; 1,000 simulated studies per delta, resampling whole actors; the frozen rule (sign-flip *P* below the Holm threshold and an actor-bootstrap interval above zero).

| Input | Model | Observed delta (locked) | Smallest delta detected with power .80, strictest Holm step (.05/3) | At .05 | Normal approximation, strict |
|---|---|---|---|---|---|
| Composite (A1) | Qwen3-VL | .402 | .085 | .075 | .083 |
| | Gemma 4 | .228 | .095 | .080 | .085 |
| | Molmo2 | .071 | .040 | .035 | .034 |
| Single face (A3) | Qwen3-VL | .244 | .060 | .050 | .049 |
| | Gemma 4 | .216 | .125 | .110 | .115 |
| | Molmo2 | .063 | .035 | .030 | .036 |

**Reading.**
- Every observed delta is above its model's detectable delta, by a factor of 1.7 to 4.7. So the face-swap stage had the power it needed for the effects it found. Even Molmo2's small drop is nearly twice what the test could detect, because Molmo2's answers vary little between items.
- The detectable delta depends on the model's own spread across items, from .035 (Molmo2) to .125 (Gemma 4 on single faces). A new model with Gemma 4's spread would need a drop of about .12 to pass with 80% power.
- At a true delta of 0, the simulated pass rate at the strict step was .001 to .028 (target .0167). The highest is Gemma 4 on single faces, which suggests that resampling 17 actors makes the rule slightly liberal. The observed *P* values (Holm .00009 to .00014) are far below the threshold, so this does not touch any verdict.
- **Where it goes.** One sentence in Stage 1 ("with 243 items from 17 actors, the test detects deltas of .035 to .125 with 80% power; every observed delta exceeds its model's"), with the table in the appendix. Stages 2 and 3 already report their power from recovery runs on synthetic observers, made before any model ran.

## What this changes in the ICML plan

1. **Headlines.** The "naive-evaluation gap" from fixed option order is not a headline. The face-swap stage carries the validity argument, and E1 goes in the appendix with one sentence in the text. E5 is the stronger order result, because it shows option order moving the cue-level statistic across the threshold.
2. **E3 is a result.** It goes in the main text, Section 5.4: low answer agreement with aligned cue effects, not explained by noise.
3. **E4 is the dissociation table** of Section 5.2. It is stated with its limit: two models were tested under randomisation, so A10 is what would turn it into a cross-model result.
4. **E2 gives the human reference** next to each accuracy in Section 5.1.

---

# Exploratory analyses E12 to E15: what they found

**Run:** 2026-12-22. **Defined:** DECISIONS 2026-12-22 (decisions table row 113), after a second internal reviewer-style read of the draft, with every detail fixed before the analysis it governs ran. Three points the definitions left open, and how they were settled, are row 114. **Script:** `research/scripts/icml_exploratory_e12_e15.py`, 19 tests in `tests/test_icml_exploratory_e12_e15.py`. **Outputs:** `research/reproduction/icml_e12_prototype.json`, `icml_e13_cross_group.json`, `icml_e14_observer_intervals.json`, `icml_e15_full_correction.json`. **Registry:** the section dated 2026-12-22 at the end of `RESULTS_REGISTRY.md`. **Paper:** Section 5.3 ("How strong is Aligned?" and "The human side of the uncertainty"), Appendix H, Tables 17 and 18 of the current build.

All four are post hoc and descriptive. Each first rebuilds the model matrices from the locked cells and stops unless they reproduce the locked residual CEA to within 1e-9 (largest gap 2.6e-15).

## E12. Is Gemma 4's alignment the textbook prototype pattern?

| Dataset | Model | Locked residual CEA (outcome) | With the prototype matrix | With people, prototype removed |
|---|---|---|---|---|
| Basic WC | Gemma 4 | .386 (Aligned) | .158 | .358 |
| Basic WC | Qwen3-VL | .036 (Inconclusive) | .040 | .019 |
| Basic EA | Gemma 4 | .516 (Aligned) | .154 | .505 |
| Basic EA | Qwen3-VL | .264 (Inconclusive) | .069 | .261 |
| Second sample | Gemma 4 | .483 (Aligned) | .150 | .475 |
| Second sample | Qwen3-VL | .230 (Not aligned) | .060 | .230 |

People, for scale: basic WC against EA .780, .720 with the prototype removed; second sample against basic WC .690, .590 removed.

**Reading.** No Aligned outcome is "largely the prototype pattern" (the rule's cut is .10; the lowest is .358). Gemma 4 is about as close to people as the prototypes are (E11), but its matrix is not the prototype matrix: it agrees with it at only .15 to .16, and almost all of its alignment with people survives removing the prototype direction.

## E13. Residual CEA across observer groups

| Task | Model | WC renders: WC people | WC renders: EA people | EA renders: WC people | EA renders: EA people | WC against EA renders |
|---|---|---|---|---|---|---|
| Basic | Gemma 4 | .386 | .552 | .387 | .516 | .959 |
| Basic | Qwen3-VL | .036 | .195 | .098 | .264 | .870 |
| Conversational | Gemma 4 | .025 | .307 | .119 | .369 | .882 |
| Conversational | Qwen3-VL | -.216 | -.096 | .031 | .063 | .408 |

People, WC against EA: .780 (basic), .732 (conversational).

**Reading.** Gemma 4's two matrices, from Western and East Asian avatars, nearly coincide (.96 and .88). On conversational signals both lean towards the East Asian human matrix, so the WC Not aligned outcome looks like a property of the WC human target rather than of the avatars. The rule fixed in advance needed the EA renders against WC people below .10; the value is .119, so the formal reading is "not resolved".

## E14. Intervals that also resample observers (2,000 draws)

| Dataset | Model (locked outcome) | Locked | Joint | Observers only | Stimuli only |
|---|---|---|---|---|---|
| Basic WC | Gemma 4 (Aligned) | .372 to .397 | .327 to .449 | .333 to .448 | .372 to .397 |
| Basic EA | Gemma 4 (Aligned) | .497 to .535 | .473 to .547 | .480 to .541 | .496 to .535 |
| Conv. WC | Gemma 4 (Not aligned) | -.007 to .052 | -.046 to .092 | -.039 to .092 | -.006 to .052 |
| Conv. EA | Gemma 4 (Aligned) | .348 to .385 | .269 to .446 | .271 to .447 | .349 to .385 |

Qwen3-VL's rows are in the output file and in the appendix table; none of its outcomes is Aligned.

**Reading.** Every Aligned joint interval stays above 0; basic WC and basic EA also stay above .30, but conversational EA's lower end falls to .269. Observer sampling, not stimulus sampling, carries most of the uncertainty: for Gemma 4, observer-only intervals are 1.6 to 4.9 times as wide as stimulus-only ones. The preregistered intervals are therefore narrow because they hold the human matrix fixed, and the paper now says so.

## E15. The Not aligned bound with human reliability

| Locked Not aligned outcome | Frozen (upper over sqrt R_S) | With R_H (upper over sqrt R_S R_H) | Reading |
|---|---|---|---|
| Gemma 4, conversational WC | .053 | .054 | holds with human reliability |
| Qwen3-VL, second sample | .273 | .283 | holds with human reliability |

R_H: basic WC .941, basic EA .966, conversational WC .948, conversational EA .922, second sample .926 (from A9's ceiling record; row 114, point 1).

**Reading.** Both Not aligned outcomes survive the full correction. Qwen3-VL's second-sample value comes closer to the bound (.283 against .30).

## What this changes in the ICML text

1. "How strong is Aligned?" gains one sentence (E12): about as close to people as the prototypes, but not the prototype pattern.
2. A new short paragraph, "The human side of the uncertainty" (E13 to E15), and a limitation: one Aligned interval's lower end falls below the bound once observers are resampled.
3. The limitation "Gemma 4's split between groups on conversational signals is unexplained" is replaced by E13's description, with its formal reading "not resolved".
