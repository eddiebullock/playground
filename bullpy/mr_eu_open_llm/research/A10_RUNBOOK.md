# A10 runbook: from the cluster's return to the ICML deadline

Written 2026-12-13, after the author chose option (a) of NEEDS_INPUT 21 (DECISIONS row 110); revised the same day after the code audit (DECISIONS row 111) and after the auditor's second read of the fixes (DECISIONS row 112). It lists, in order, every cluster step A10 needs, what each one checks, and when the steps stop. The amendment is `research/PREREG_A10_DRAFT.md`. The code is `scripts/a10_*.py`, `slurm_jobs/a10_*.sh` and `cuealign/hf_runner.py`; the tests are in `tests/test_a10.py`.

Rules that hold throughout:

- Nothing is submitted without the author's cluster login. The account is given at submission (`sbatch -A ...`) and never written into a file. Output from the cluster is redacted on the cluster side, as CSD3's guidance on AI tools asks.
- No A10 model output exists before the tag `a10-freeze`. Downloads, renders, the equivalence job and the pixel check score no A10 cell, so they may run before it.
- The study's other jobs, and the author's own jobs, are never touched.
- Weights, renders and cells stay on the cluster or in git-ignored folders. Only records (hashes, summaries) are committed.
- Deadline rule: on 19 January 2027 each part is analysed with its sets that are not complete named (`--not_complete`, Phase 4). Anything not analysed by then goes to the rebuttal and to the NeurIPS or TMLR version.
- Records made on the cluster (downloads, equivalence, pixels, renders) are written under `research/reproduction/`. They are pulled to the Mac, committed, and added to `scripts/reproduce.py` as hash records, so that `tests/test_reproduce.py` keeps passing.

## Phase 1: from 22 December, CPU, with the two GPU equivalence checks (the GPU reservation had ended; DECISIONS row 116)

1. **Login.** The author runs `ssh csd3` and completes the two-factor prompt. Every later command reuses that connection.
2. **Space.** Check free space and file counts on the study's storage before any download. The panel's weights come to about 70 GB in a few dozen files. If `study3`'s storage lacks 100 GB free, the weights go to a new folder `a10_models` in the group's RDS project instead. `A10_MODELS_DIR` names that folder in every job.
3. **Sync.** First check the cluster's copy against the list from `python research/scripts/a10_sync_list.py` (59 files) with `sha256sum -c`, and keep a tar of any file that differs before replacing it, as for A8 (`logs/a8_pre_sync_2026-11-21.tar`). Then copy the branch's files and run `sha256sum -c` again: every line must say OK.
4. **Downloads** (`slurm_jobs/a10_download.sh`, one job per model, CPU):
   - the five panel models at their pinned revisions, weights and configuration files only (no repository code);
   - LibreFace's expression checkpoint, into the `au_tools` weights folder.
   Each job writes `research/reproduction/a10_downloads/<model>.json` with every file's sha256. Pull the records and commit them.
5. **Prototype manifest and renders** (`slurm_jobs/a10_cpu.sh`, `STEP=manifest`, then `STEP=render`).
   - The manifest was made on the Mac, is tracked and pinned. `STEP=manifest` only checks that it equals the code's rows.
   - `STEP=render` makes the 56 renders in one tar file on the cluster, on one thread as A4's render jobs did.
   - The tar is built as `renders.partial`. The six renders that share a stim_id with A4's neutral faces are compared with A4's own renders, pixel for pixel, and `research/reproduction/a10_renders.json` records the result with the tar's sha256. Only if every twin is equal does the tar become `renders.tar`.
   - If any twin differs, the job stops, `renders.partial` is kept to inspect, and the renders are not used. Running the step again on an existing `renders.tar` checks its twins again. Every step that reads the renders requires the record to show those bytes passing. Commit the record, not the images.
6. **Equivalence on CPU** (`STEP=equivalence`, `MODEL=qwen3vl`, then `MODEL=gemma4`). Each job scores the first 12 A3 items (120 cells) with the generic runner, on the study's own copy of the locked model, and compares them with the locked A3 cells. The draft's rule is the same `correct` value in every cell, and every joint log probability within 0.25 nats.
   - The job reads A3's clips as A3's job does: cv2 4.11 first on the path and the decoder preflight. It refuses under another cv2.
   - Run it only once A10's code is final. A record is tied to `scripts/a10_run.py`'s hash, to the pinned files (the cluster pins included), to its dtype, and to the block's tolerance and number of items, so any later change to any of them means running it again.
   - The record goes to `research/reproduction/a10_equivalence/equivalence_<model>_cpu.json`. Its `input_head` shows the first input ids: one BOS token, not two.
   - Pull and commit it, then add a line `<sha256>  <path>` under "Equivalence records" in the draft. Either order of the two is read; a line starting with # is a note, and any other line is refused.
   - Resources: an 8B model on CPU takes roughly 10 to 20 s a forward pass and a cell needs about 8, so give each job more cores and time than the script's default, for example `--cpus-per-task=32 --time=10:00:00`. Scoring stays in bfloat16, the study's dtype; Ice Lake has no native bfloat16 arithmetic, so this is slower than float32, but it keeps the cells comparable.
   - On GPU as well, before the freeze: `slurm_jobs/a10_gpu.sh`, `STEP=equivalence`, `MODEL=qwen3vl`, then `MODEL=gemma4`, each with `--qos=intr --time=01:00:00`. `intr` takes one submitted job per user, so the second is submitted when the first has left the queue. The freeze waits for these two records; a CPU record that finishes after the freeze is listed after a dated note.
   - Pass: the generic runner is qualified on that device for that model's family.
   - Fail: no panel model of that family is scored on CPU with the runner. The record says why. The GPU check in Phase 3 decides the GPU route.
7. **Pixel check** (`STEP=pixels`, one job per panel model, CPU; Pixtral-12B needs about 30 GB of memory, within the script's 60 GB). One noise image: does `strip_pixels` run on this architecture, and does it move the option scores? The record, `research/reproduction/a10_equivalence/pixels_<model>_cpu.json`, fixes each model's image-free input for V2. It is `strip_pixels` where that runs and moves the scores, otherwise a mid-grey image. If neither moves them, stop: that model cannot pass V2, and the author decides whether it stays in the panel.
8. **Fill the block.**
   - From the download records: each panel model's `weights_sha256`, and the classifier's `weights_sha256`.
   - From the pixel records: `transformers`, `torch` and `environment` (the conda environment the panel is scored in; the CPU and GPU jobs use the same one), and `v2_input`.
   - From the render record: `prototypes.renders_sha256`.
   - Then restate the block's hash in the draft and in `scripts/a10_design.py`, and list every file of `a10_design.A10_FILES` under "Code hashes". `check_frozen` refuses until every field is filled and every A10 file is pinned.
9. **Audit and freeze.**
   - The code audit and the auditor's second read were done and answered on 2026-12-13 (DECISIONS rows 111 and 112). At the freeze, check the filled block against the records it was filled from.
   - List `results/a4/cells_molmo2_*` and `results/a9/cells_molmo2_*` on the cluster and record that none exists. The frozen A4 and A9 runners take only their own flags, so this record is what shows that A10.1 started after the freeze.
   - Run the full test suite, then tag `a10-freeze`. The tests that describe the draft before the freeze check what holds at each stage, so none needs rewriting. As for A9, the draft file stays the amendment's one place: `scripts/a10_design.py` reads its block.

## Phase 2: after the freeze, still CPU

10. **A10.7, the classifier** (`STEP=classifier`, array 0 to 7). LibreFace's expression model on every A4 basic main render, every A9 render and the 56 prototypes. Hours on CPU.
11. **CPU route for small models** (Qwen3-VL-2B, Qwen3-VL-4B, Gemma 4 E2B), only where step 6 passed for the family: Stage A (`STEP=stage_a`, 12 shards each). `check_scoring` refuses a model whose family has no passing CPU record, and any model without a CPU route. Stage B is not run on CPU. It has about 40 times Stage A's cells (64,552 plus 36,002 a model, against 2,430), more than the CPU route can finish before the deadline.

## Phase 3: GPU, once A10 is frozen (order fixed by option (a), and by NEEDS_INPUT 25 for the queue; the start moved from 10 January by DECISIONS row 116)

12. **Equivalence on GPU** (`slurm_jobs/a10_gpu.sh`, `STEP=equivalence`, both locked models): qualifies the GPU route. Run in Phase 1, before the freeze (step 6); repeat here only if a record does not qualify. This is a check against locked cells, not an A10 output. Pull and commit the records, add them under "Equivalence records" after a dated note (a line starting with #), and sync, all before the first GPU-scored panel cell. Pixtral-12B and InternVL3.5-8B have no family, so both locked models' GPU records must pass for them.
13. **A10.1, Molmo2 through A4 and A9.** The frozen scripts, unchanged: `A4_FROZEN=1 MODEL=molmo2 N_SHARDS=12 sbatch --array=0-11 slurm_jobs/study3_a4.sh`, then the same with `study3_a9.sh`. About 32 A100-hours.
14. **A10.6 scoring** (`STEP=prototypes`, one job per model: Gemma 4, Qwen3-VL, Molmo2, then each panel model). Minutes each.
15. **A10.5, wording** (`STEP=wording`, three models by two wordings). About 6 to 12 A100-hours.
16. **A10.2: Stage A for every panel model first** (a few A100-hours together, less where the CPU route did it), **then Stage B** in the block's GPU order: Pixtral-12B, InternVL3.5-8B, Gemma 4 E2B, Qwen3-VL-4B, Qwen3-VL-2B.
    - A4 is 64,552 cells a model; A9 is 36,002.
    - Score all five panel models at Stage B when the queue allows, whatever their Stage A outcome; Stage A enters the analysis as a gate. Holm's families are fixed at the five panel models and a model without complete cells enters at p = 1, so skipping one can raise the other models' adjusted p values (never lower them), and so turn a pass into a fail.
    - A model whose Stage B cells are not complete by 19 January is named with `--not_complete` (Phase 4).

## Phase 4: analysis, on the Mac, each part once when its shards are complete

Pull the cells (git-ignored), check their hashes, and run `scripts/a10_analyse.py` with single-threaded BLAS, under `/opt/anaconda3/bin/python3`, the interpreter of the locked A4 and A9 runs (`research/reproduction/a4_run_note.json`). A10.1 reruns the frozen analysis with that interpreter, and its exact check holds only under the locked run's numpy and BLAS (DECISIONS row 123). Molmo2's A4 and A9 cells go into `results/a4` and `results/a9`, beside the locked models' cells.

- A10.1: `a10_analyse molmo2 --amendment a4`, then `--amendment a9`. One command does the whole check; there is no separate rerun step.
  - It checks the locked summaries and the frozen analysis code against their pins.
  - It requires Molmo2's cells to cover the frozen planner's cells, each with a finite log probability.
  - It runs the frozen `scripts.a4_analyse` or `scripts.a9_analyse` itself, with the locked run's command (`research/scripts/post_phase3.py`, single-threaded BLAS). It writes `results/a10/molmo2/a4_summary.json` or `a9_summary.json`, never a locked summary, and deletes any earlier copy first, so only a summary it has just made is read.
  - The rerun must read only the locked run's shards (hashed in its pre-run record) and the Molmo2 shards just checked, none may change while it runs, and A9's other recorded inputs must equal the locked run's.
  - The locked models' entries must equal the locked summaries value for value, or nothing else is read.
- Every analysis first checks every pin, including the Snoek archive, which only the Mac has.
- `stage_a`, then `stage_b --amendment a4` and `--amendment a9`, `wording`, `prototypes`, `classifier`, and last `cross_model` (A10.3).
- Each set of cells (a model's, or for `wording` a model's under one wording, such as `gemma4_W2`) is analysed once, when complete. Until every set present is complete, the part does not run. On 19 January a set that is not complete is named instead, for example `stage_b --amendment a4 --not_complete qwen3vl_2b`: it enters Holm at p = 1 and the summary records it with its missing cells. A complete set cannot be named, and A10.7 (`classifier`) needs complete output.
- Each summary goes to RESULTS_REGISTRY with a dated entry. The ICML draft's appendix gets the tables: `research/paper/icml2027/build.sh` runs `make_a10_tables.py`, which adds a table for each summary in `results/a10/summary/`. It refuses a summary not made on A10's frozen design, and any summary while the draft pins no A10 code. The main text changes only by an equal cut (PLAN 9.2).
- On the submission commit, add the A10 files the appendix relies on to the code supplement's allowlist (`FILES` in `research/paper/icml2027/make_code_supplement.py`) and rebuild it. Its identifying-string check must still pass.
  - (2026-12-23, after a trial build) Add A10's outputs only: `results/a10/summary/*.json`, `results/a10/molmo2/*.json`, `research/reproduction/a10_equivalence/*.json` and `results/a10/prototypes/manifest.csv`. All scan clean, and the clean-folder tests still pass with them. Not A10's code or tests: `scripts/a10_design.py` loads the unredacted draft, whose hashed design block names the project folder (and the text outside it names another project, another venue and the cluster's storage), so the draft cannot travel and the code cannot run without it. The scan now names the project folder and the repository, and refuses the draft (`tests/test_code_supplement_scan.py`). The supplement's README then says the A10 code, pinned by sha256 in each summary, is released with the paper.

## What stops the work

- A pinned file that fails its hash: stop and find out why before anything runs.
- An equivalence failure: no runner scoring on that device for that family until the reason is found and recorded.
- A consistency failure in A10.1: report the difference before reading anything else.
- 19 January 2027: each part is analysed with its sets that are not complete named (`--not_complete`); a part not analysed by then waits for the rebuttal.
