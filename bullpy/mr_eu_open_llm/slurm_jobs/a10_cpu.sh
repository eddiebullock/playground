#!/usr/bin/env bash
#SBATCH -J a10_cpu
#SBATCH -p icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH -o logs/a10_%x_%A_%a.out
#SBATCH -e logs/a10_%x_%A_%a.err
#
# Amendment A10 on CPU. See research/PREREG_A10_DRAFT.md. The account is given at submission,
# never written here: sbatch -A "$SLURM_CPU_ACCOUNT" ... (the variable holding the group's CPU account).
#
# Before the freeze (no A10 cell is scored by these):
#   STEP=manifest                        checks the pinned A10.6 manifest (made on the Mac) against the code
#   STEP=render                          the 56 prototype renders, into one tar (A4's renderer, one thread),
#                                        with the six renders shared with A4 compared pixel for pixel
#   STEP=equivalence MODEL=qwen3vl       the generic runner against 120 locked A3 cells, on CPU (also gemma4)
#   STEP=pixels MODEL=qwen3vl_2b         does strip_pixels run, and move the scores? (one noise image)
# After the freeze (each passes --a10_frozen; a panel model's step refuses unless its device is qualified):
#   STEP=classifier N_SHARDS=8           A10.7, LibreFace's expression model, as an array 0-7
#   STEP=stage_a MODEL=qwen3vl_2b N_SHARDS=12   Stage A on the CPU route, for models with cpu_route true
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --export=ALL,STEP=manifest slurm_jobs/a10_cpu.sh
#   sbatch -A "$SLURM_CPU_ACCOUNT" --array=0-7 --export=ALL,STEP=classifier,N_SHARDS=8 slurm_jobs/a10_cpu.sh

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STEP="${STEP:?set STEP}"
MODEL="${MODEL:-}"
N_SHARDS="${N_SHARDS:-1}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
DTYPE="${DTYPE:-bfloat16}"
TOOLS="${PROJECT_ROOT}/venvs/au_tools"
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
if [ "${STEP}" = "classifier" ]; then
  source "${TOOLS}/env/bin/activate"
  export PYTHONPATH="${TOOLS}/src/lf:${PYTHONPATH:-}"
fi
set -u

cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${PROJECT_ROOT}/hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MR_EU_HPC_MODELS_DIR="${ENV_ROOT}/models"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# A3's clips are read as A3's job reads them (slurm_jobs/study3_face_input_validity.sh, Amendment A1.1):
# the cv2 4.11 overlay first on the path, and the decoder preflight before any cell.
a3_decoder() {
  export PYTHONPATH="${PROJECT_ROOT}/venvs/molmo2_cv411:${PYTHONPATH}"
  python research/scripts/decoder_preflight.py
}

case "${STEP}" in
  manifest)
    python -m scripts.a10_run manifest
    ;;
  render)
    # one thread, as A4's render jobs (one CPU each), so that A4's twins can match pixel for pixel
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    LOCAL_ASSETS="$(mktemp -d -p "${TMPDIR:-/tmp}" au_assets.XXXXXX)"
    trap 'rm -rf "${LOCAL_ASSETS}"' EXIT
    tar -xzf "${PROJECT_ROOT}/data/au_render_assets.tgz" -C "${LOCAL_ASSETS}" 2>/dev/null
    export AU_RENDER_ASSETS="${LOCAL_ASSETS}/src"  # the archive has a src/ prefix, as for A4
    python -m scripts.a10_run render
    ;;
  equivalence)
    a3_decoder
    python -m scripts.a10_run equivalence --model "${MODEL:?set MODEL}" --dtype "${DTYPE}" --device cpu
    ;;
  pixels)
    python -m scripts.a10_run pixels --model "${MODEL:?set MODEL}" --dtype "${DTYPE}" --device cpu
    ;;
  classifier)
    export HF_HOME="${TOOLS}/hf" TORCH_HOME="${TOOLS}/torch"
    python -m scripts.a10_run classifier --weights "${TOOLS}/weights/libreface" --device cpu \
      --shard "${SHARD}" --n_shards "${N_SHARDS}" --a10_frozen
    ;;
  stage_a)
    a3_decoder
    python -m scripts.a10_run stage_a --model "${MODEL:?set MODEL}" --dtype "${DTYPE}" --device cpu \
      --shard "${SHARD}" --n_shards "${N_SHARDS}" --a10_frozen
    ;;
  *)
    echo "Unknown STEP ${STEP}" >&2
    exit 2
    ;;
esac
