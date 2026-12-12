# A10 runbook: from the cluster's return to the ICML deadline

Written 2026-12-13, after the author chose option (a) of NEEDS_INPUT 21 (DECISIONS row 110). It lists, in order, every cluster step A10 needs, what each one checks, and when the steps stop. The amendment is `research/PREREG_A10_DRAFT.md`. The code is `scripts/a10_*.py`, `slurm_jobs/a10_*.sh` and `cuealign/hf_runner.py`; the tests are in `tests/test_a10.py`.

Rules that hold throughout:

- Nothing is submitted without the author's cluster login. The account is given at submission (`sbatch -A ...`) and never written into a file. Output from the cluster is redacted on the cluster side, as CSD3's guidance on AI tools asks.
- No A10 model output exists before the tag `a10-freeze`. Downloads, renders, the equivalence job and the pixel check score no A10 cell, so they may run before it.
- The study's other jobs, and the author's own jobs, are never touched.
- Weights, renders and cells stay on the cluster or in git-ignored folders. Only records (hashes, summaries) are committed.
- Deadline rule: anything not analysed by 19 January 2027 goes to the rebuttal and to the NeurIPS or TMLR version.

## Phase 1: from 23 December, CPU only (GPU nodes are reserved until 10 January)

1. **Login.** The author runs `ssh csd3` and completes the two-factor prompt. Every later command reuses that connection.
2. **Space.** Check free space and file counts on the study's storage before any download. The panel's weights come to about 70 GB in a few dozen files. If `study3`'s storage lacks 100 GB free, the weights go to a new folder `a10_models` in the group's RDS project instead. `A10_MODELS_DIR` names that folder in every job.
3. **Sync.** First check the cluster's copy against the list from `python research/scripts/a10_sync_list.py` (58 files) with `sha256sum -c`, and keep a tar of any file that differs before replacing it, as for A8 (`logs/a8_pre_sync_2026-11-21.tar`). Then copy the branch's files and run `sha256sum -c` again: every line must say OK.
4. **Downloads** (`slurm_jobs/a10_download.sh`, one job per model, CPU):
   - the five panel models at their pinned revisions, weights and configuration files only (no repository code);
   - LibreFace's expression checkpoint, into the `au_tools` weights folder.
   Each job writes `results/a10/downloads/<model>.json` with every file's sha256. Pull the records; commit them under `research/reproduction/a10/`.
5. **Prototype manifest and renders** (`slurm_jobs/a10_cpu.sh`, `STEP=manifest`, then `STEP=render`). 56 renders in one tar file on the cluster. Commit the manifest's sha256, not the images.
6. **Equivalence on CPU** (`STEP=equivalence`, `MODEL=qwen3vl`, then `MODEL=gemma4`). Each job scores the first 12 A3 items (120 cells) with the generic runner and compares them with the locked A3 cells. The draft's rule is the same `correct` value in every cell, and every joint log probability within 0.25 nats.
   - Resources: an 8B model on CPU takes roughly 10 to 20 s a forward pass and a cell needs about 8, so give each job more cores and time than the script's default, for example `--cpus-per-task=32 --time=10:00:00`. Scoring stays in bfloat16, the study's dtype; Ice Lake has no native bfloat16 arithmetic, so this is slower than float32, but it keeps the cells comparable.
   - Pass: the generic runner is qualified on CPU for that model's family.
   - Fail: no panel model of that family is scored on CPU with the runner. The record says why. The GPU check in Phase 3 decides the GPU route.
7. **Pixel check** (`STEP=pixels`, one job per panel model, CPU). One noise image: does `strip_pixels` run on this architecture? The record fixes each model's image-free input for V2 (`strip_pixels`, or a mid-grey image where it fails).
8. **Fill the block.** Copy the weight hashes, environments and V2 inputs into the design block, and add the records' hashes. Restate the block's hash in the draft and in `scripts/a10_design.py`. Then pin A10's code in a `## Code hashes` section.
9. **Audit and freeze.** An independent audit of the amendment against A3, A4 and A9; the answers recorded; the full test suite run; then the tag `a10-freeze`. As for A9, the draft file stays the amendment's one place: `scripts/a10_design.py` reads its block.

## Phase 2: after the freeze, still CPU

10. **A10.7, the classifier** (`STEP=classifier`, array 0 to 7). LibreFace's expression model on every A4 basic main render, every A9 render and the 56 prototypes. Hours on CPU.
11. **CPU route for small models** (Qwen3-VL-2B, Qwen3-VL-4B, Gemma 4 E2B), only where step 6 passed for the family: Stage A (`STEP=stage_a`, 12 shards each). Stage B on CPU only if the queue for GPUs looks hopeless; it is about 30 times Stage A's cells.

## Phase 3: from 10 January, GPU (order fixed by option (a), and by NEEDS_INPUT 25 for the queue)

12. **Equivalence on GPU** (`slurm_jobs/a10_gpu.sh`, `STEP=equivalence`, both locked models): qualifies the GPU route. This is a check against locked cells, not an A10 output.
13. **A10.1, Molmo2 through A4 and A9.** The frozen scripts, unchanged: `A4_FROZEN=1 MODEL=molmo2 N_SHARDS=12 sbatch --array=0-11 slurm_jobs/study3_a4.sh`, then the same with `study3_a9.sh`. About 32 A100-hours.
14. **A10.6 scoring** (`STEP=prototypes`, one job per model: Gemma 4, Qwen3-VL, Molmo2, then each panel model). Minutes each.
15. **A10.5, wording** (`STEP=wording`, three models by two wordings). About 6 to 12 A100-hours.
16. **A10.2 Stage A, then Stage B,** in the block's GPU order: Pixtral-12B, InternVL3.5-8B, Gemma 4 E2B, Qwen3-VL-4B, Qwen3-VL-2B. Stage B only for models that pass Stage A.

## Phase 4: analysis, on the Mac, each part once when its shards are complete

Pull the cells (git-ignored), check their hashes, and run `scripts/a10_analyse.py` with single-threaded BLAS:

- A10.1: the frozen `scripts.a4_analyse` and `scripts.a9_analyse` with `--output results/a10/molmo2/...` (never over the locked summaries), then `a10_analyse molmo2`. The locked models' entries must equal the locked summaries value for value, or nothing else is read.
- `stage_a`, then `stage_b --amendment a4` and `--amendment a9`, `wording`, `prototypes`, `classifier`, and last `cross_model` (A10.3).
- Each summary goes to RESULTS_REGISTRY with a dated entry. The ICML draft's appendix gets the tables. The main text changes only by an equal cut.

## What stops the work

- A pinned file that fails its hash: stop and find out why before anything runs.
- An equivalence failure: no runner scoring on that device for that family until the reason is found and recorded.
- A consistency failure in A10.1: report the difference before reading anything else.
- 19 January 2027: whatever is not analysed by then waits for the rebuttal.
