#!/usr/bin/env bash
#SBATCH -J a10_gpu
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH -o logs/a10_%x_%A_%a.out
#SBATCH -e logs/a10_%x_%A_%a.err
#
# Amendment A10 on one A100. See research/PREREG_A10_DRAFT.md. The account is given at submission,
# never written here: sbatch -A "$SLURM_GPU_ACCOUNT" ... (the variable holding the group's GPU account).
# A10.1 (Molmo2 through A4 and A9) needs no script of its own: it is the frozen study3_a4.sh and
# study3_a9.sh with MODEL=molmo2, after the freeze.
#
# Before the freeze:
#   STEP=equivalence MODEL=qwen3vl       the generic runner against 120 locked A3 cells (also gemma4)
#   STEP=pixels MODEL=pixtral_12b        does strip_pixels run, and move the scores? (one noise image)
# The GPU equivalence records may also be made after the freeze, before the first GPU-scored panel cell.
# After the freeze (each passes --a10_frozen; a panel model's step refuses unless its device is qualified):
#   STEP=stage_a MODEL=pixtral_12b N_SHARDS=4                     A3's design, as an array 0-3
#   STEP=stage_b MODEL=pixtral_12b AMENDMENT=a4 N_SHARDS=12       A4's renders, as an array 0-11 (a9: A9's)
#   STEP=wording MODEL=gemma4 WORDING=W1                           A10.5 (molmo2 runs in its own venv)
#   STEP=prototypes MODEL=gemma4                                    A10.6, minutes per model
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --array=0-3 --export=ALL,STEP=stage_a,MODEL=pixtral_12b,N_SHARDS=4 slurm_jobs/a10_gpu.sh

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STEP="${STEP:?set STEP}"
MODEL="${MODEL:?set MODEL}"
N_SHARDS="${N_SHARDS:-1}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
DTYPE="${DTYPE:-bfloat16}"
MAX_CELLS="${MAX_CELLS:-}"
export A10_MODELS_DIR="${A10_MODELS_DIR:-}"  # the folder of the panel weights on RDS; needed by panel steps

if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH="$(printf '%s' "${PATH}" | tr ':' '\n' | grep -vxF "${VIRTUAL_ENV}/bin" | paste -sd: -)"
  export PATH
  unset VIRTUAL_ENV
fi
module load miniconda || module load miniconda3 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-mr_eu_open_llm}"
if [ "${MODEL}" = "molmo2" ]; then
  source "${PROJECT_ROOT}/venvs/molmo2/bin/activate"
fi
set -u

cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${PROJECT_ROOT}/hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MR_EU_HPC_MODELS_DIR="${ENV_ROOT}/models"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# A3's clips are read as A3's job reads them (slurm_jobs/study3_face_input_validity.sh, Amendment A1.1):
# the cv2 4.11 overlay first on the path, and the decoder preflight before any cell.
a3_decoder() {
  export PYTHONPATH="${PROJECT_ROOT}/venvs/molmo2_cv411:${PYTHONPATH}"
  python research/scripts/decoder_preflight.py
}

SHARDS=(--shard "${SHARD}" --n_shards "${N_SHARDS}")
if [ -n "${MAX_CELLS}" ]; then
  SHARDS+=(--max_cells "${MAX_CELLS}")
fi
case "${STEP}" in
  equivalence)
    a3_decoder
    python -m scripts.a10_run equivalence --model "${MODEL}" --dtype "${DTYPE}"
    ;;
  pixels)
    python -m scripts.a10_run pixels --model "${MODEL}" --dtype "${DTYPE}"
    ;;
  stage_a)
    a3_decoder
    python -m scripts.a10_run stage_a --model "${MODEL}" --dtype "${DTYPE}" "${SHARDS[@]}" --a10_frozen
    ;;
  stage_b)
    python -m scripts.a10_run stage_b --model "${MODEL}" --amendment "${AMENDMENT:?set AMENDMENT}" \
      --dtype "${DTYPE}" "${SHARDS[@]}" --a10_frozen
    ;;
  wording)
    a3_decoder
    python -m scripts.a10_run wording --model "${MODEL}" --wording "${WORDING:?set WORDING}" --dtype "${DTYPE}" --a10_frozen
    ;;
  prototypes)
    python -m scripts.a10_run prototypes --model "${MODEL}" --dtype "${DTYPE}" --a10_frozen
    ;;
  *)
    echo "Unknown STEP ${STEP}" >&2
    exit 2
    ;;
esac
