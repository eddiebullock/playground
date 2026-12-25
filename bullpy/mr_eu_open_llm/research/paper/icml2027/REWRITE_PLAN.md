# Rewrite plan for the ICML 2027 submission, once E25 and E26 are in

**Written:** 2026-12-25, about 21:20 UTC, while E25's renders and E26's fine-tunes waited in the CSD3 queue. No E25 or E26 result existed when this was written.

**Why.** The independent design review (2026-12-25) put the current draft's acceptance chance at about 10 to 15%. It named the presentation as the largest lever that costs no compute: the draft reads as a preregistration report. Eight pages carry dozens of hedged numbers, more than ten exploratory analyses and every caveat. An ICML reviewer reads the abstract, Figure 1 and the first two pages, and decides there. The new studies answer the two objections most likely to sink the paper:
- "Avatars are not faces" (E25: photographs of real people).
- "How do we know CEA measures cue use in a real network?" (E26: a VLM fine-tuned to known cue use).

The rewrite puts both at the centre and moves robustness to the appendix.

## Three claims, and only three, in the abstract and introduction

1. **Answers do not identify cues** (theorem, plus one demonstration). Agreement on natural items places no constraint on cue use (Proposition 1). On real clips, the usual natural-item cue analysis passes a model that is at chance accuracy (Molmo2).
2. **CEA measures cue use, and we validate it.** CEA compares effects of randomised facial actions with effects estimated from human reverse-correlation data.
   - On synthetic observers, the three-way rule recovers known alignment (A4's recovery; E25(m) on the photograph design).
   - On a real VLM fine-tuned to known cue use, CEA rises when the model is trained on people's answers and not when the same answers are shuffled. It also tells which cues were trained (E26 Readings 1 and 2).
   - If E26 Reading 1 fails, this claim becomes "validated on synthetic observers", and E26 is reported as a limit.
3. **What ten open VLMs do.** Every model's answers depend on the face. Cue effects align with people's partially at best:
   - mainly through happiness, surprise and sadness;
   - below most individual observers;
   - [E25 scenario sentence, below].

## E25 scenario sentences (choose by E25's Readings 1 to 3, primary comparison photograph against avatar-12)

- **A: photographs raise alignment** (Reading 2: "alignment was limited by the avatars"; median shift at least 0.10). The paper's message becomes: avatar renders understate how far VLMs share people's cue use; on photographs of real people, alignment reaches [range], [k] of ten models Aligned. A positive finding that strengthens the method's relevance; lead with it in Figure 1.
- **B: the carrier changes little** (median shift within 0.05). The partial alignment is a property of the models, not of the renders. Robustness across carriers becomes a headline: the same models, the same configurations, on synthetic avatars and on photographs of real people, give the same ranking (Reading 3's rho) and the same conclusion.
- **C: photographs lower alignment, or the result is mixed.** Report as it is. Alignment measured on avatars does not carry to photographs for [models]; CEA's outcome depends on the carrier; recommend that cue-alignment claims be tested on more than one carrier.

Readability (Reading 1) goes into the scenario sentence only if it changes the interpretation. Example: "on photographs, models read anger, disgust and fear prototypes they could not read on avatars". Otherwise it goes to the appendix.

## Main text, eight pages

1. **Introduction (1 page).** The problem, the three claims, Figure 1. No numbers beyond the three headline ones.
2. **Related work (0.5 page).** Compressed to three paragraphs; the full version goes to the appendix.
3. **Answers do not identify cues (1 page).** Proposition 1 stated, Proposition 2 in one paragraph, and the omitted-variable result referenced.
4. **The protocol (1.25 pages).** Stage 1 and Stage 2 in one paragraph each. Stage 3 with the human target, residual CEA, gates and rule, and the two carriers (avatars and photographs).
5. **Validating CEA (0.75 page).** Synthetic recovery in two sentences. E26: design, then the main result figure (the three fine-tunes and the untuned model, CEA against S2 on photo-B and avatar-B, and the permuted fine-tune against sigma-moved S2).
6. **Ten models (2 pages).**
   - Stage 1: one table.
   - Stage 2: Molmo2 at chance passes the natural-item analysis (one paragraph).
   - Stage 3: one figure, avatars against photographs per model, with outcome colours and the observer band.
   - What alignment rests on: emotion rows (E16) and readability (A10.6, E19, E25(a)).
7. **Discussion and limitations (1 page).** What each stage licenses. Recommendations (five, as now). Limits:
   - one laboratory's human data;
   - 12 of 25 families on photographs;
   - the bound is ours, anchored by observers;
   - open models only.

## Moves to the appendix

- E1 to E15, E17, E20 to E24, A10.4 and A10.5, and the full prereg deviations list. The main text keeps one sentence pointing to the appendix's exploratory section and its decision log.
- The firmness and joint-interval paragraphs: replaced by one sentence giving how many Aligned outcomes survive the strict reading.
- The accuracy link: out of the abstract. One sentence in Section 6 with its fragility (E22) and the ten-model check (E25(q)).

## Abstract (target 150 words; draft skeleton)

> Claims that vision-language models read faces as people do rest on agreement with human answers. We prove that answer agreement cannot identify which facial cues a model uses, and show that the standard natural-item cue analysis passes a model at chance accuracy. We propose Cue Effect Alignment (CEA), which compares a model's responses to randomised facial action units with effects estimated from public human reverse-correlation data, under validity gates and a three-way decision rule. CEA recovers known alignment in synthetic observers and [E26: rises only when a VLM is fine-tuned on people's answers, and identifies which cues were trained]. Across ten open VLMs, every model's answers depend on the face, but cue effects align with people's only partially, below most individual observers and mainly for happiness, surprise and sadness, [E25 scenario clause]. We release code that runs the protocol on any open model.

## Figures

- **Figure 1** (redrawn): the three stages, with one result each, and the two carriers drawn as a pair of example images. The photographs are drawn as an outline unless the author decides to show edited London-set faces (CC BY 4.0, consent covers altered forms; author decision).
- **Figure 2:** E26 (new).
- **Figure 3:** avatars against photographs, per model (replaces `fig_all` in the main text; `fig_all` moves to the appendix).

## Order of work once results land

1. Pull E25 cells with a pull manifest. Run `icml_e25_photoreal.py analyse`. Pin the output in `scripts/reproduce.py` with a registry row.
2. Do the same for E26 (`icml_e26_finetune.py analyse`).
3. Add tables and macros to `make_icml_tables.py` and figures to `make_icml_figures.py`.
4. Rewrite in the order: abstract, Figure 1, introduction, Section 6, Section 5, the rest. Build, check pages, check fonts.
5. Run a fresh independent review on the rebuilt PDF, with the review prompt in IMPROVEMENT_PROMPT.md, and fix what it finds.
