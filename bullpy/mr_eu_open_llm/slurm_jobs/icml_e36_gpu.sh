#!/usr/bin/env bash
#SBATCH -J e36_gpu
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o logs/icml_e36_%x_%j.out
#SBATCH -e logs/icml_e36_%x_%j.err
#
# Exploratory E36 (research/DECISIONS.md, 2026-12-26 from 02:30 UTC, row 140): the tied copies (AU06 and AU12 always
# together in training, Happy exactly when both are present), three seeds on each BASE (qwen3vl_4b, gemma4_e2b), and
# second seeds of smile12 and smile6 on qwen3vl_4b, through E26 to E28's own code with E36's labels, seeds and folders.
# STEP=train | score (one CONDITION; avatar), prototypes (CARRIERS, avatar by default), natural (A3's decoder), smoke.
# The account is given at submission; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --time=06:00:00 --export=ALL,STEP=train,BASE=qwen3vl_4b,CONDITION=tied1,A10_MODELS_DIR=... slurm_jobs/icml_e36_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=score,BASE=qwen3vl_4b,CONDITION=tied1,CARRIER=avatar,SHARD=0,N_SHARDS=3,A10_MODELS_DIR=... slurm_jobs/icml_e36_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --time=00:40:00 --export=ALL,STEP=smoke,A10_MODELS_DIR=... slurm_jobs/icml_e36_gpu.sh
#
# STEP=smoke trains tied1 on Gemma 4 E2B on 16 examples and scores a few avatar, prototype and natural cells into
# results/icml_e36_smoke (never analysed).

set -euo pipefail
PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STEP="${STEP:?set STEP}"
DTYPE="${DTYPE:-bfloat16}"
export A10_MODELS_DIR="${A10_MODELS_DIR:?set A10_MODELS_DIR}"
module load miniconda || module load miniconda3 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-mr_eu_open_llm}"
set -u
cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${PROJECT_ROOT}/hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
DEV=()
if [ -n "${DEVICE:-}" ]; then DEV=(--device "${DEVICE}"); fi
S=research/scripts/icml_e36_tied.py
B=(--base "${BASE:-qwen3vl_4b}")
natural_path() {
  # A3's clips are read as A3's job reads them: the cv2 4.11 overlay first on the path, then the preflight
  export PYTHONPATH="${PROJECT_ROOT}/venvs/molmo2_cv411:${PYTHONPATH}"
  python research/scripts/decoder_preflight.py
}
case "${STEP}" in
  train)
    python "$S" train "${B[@]}" --condition "${CONDITION:?}" --dtype "${DTYPE}" "${DEV[@]}" --max_examples "${MAX:-0}" ;;
  score)
    python "$S" score "${B[@]}" --condition "${CONDITION:?}" --carrier "${CARRIER:-avatar}" --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}" \
      --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  prototypes)
    python "$S" prototypes "${B[@]}" --carriers "${CARRIERS:-avatar}" --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  natural)
    natural_path
    python "$S" natural "${B[@]}" --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  smoke)
    export E36_OUT="${PROJECT_ROOT}/results/icml_e36_smoke"
    G=(--base gemma4_e2b)
    python "$S" train "${G[@]}" --condition tied1 --dtype "${DTYPE}" "${DEV[@]}" --max_examples 16
    python "$S" score "${G[@]}" --condition tied1 --carrier avatar --shard 0 --n_shards 1 --dtype "${DTYPE}" "${DEV[@]}" --max_cells 20
    python "$S" prototypes "${G[@]}" --models tied1 --carriers avatar --dtype "${DTYPE}" "${DEV[@]}" --max_cells 12
    natural_path
    python "$S" natural "${G[@]}" --models tied1 --dtype "${DTYPE}" "${DEV[@]}" --max_cells 12
    echo "E36 smoke complete" ;;
  *) echo "unknown STEP ${STEP}"; exit 2 ;;
esac
