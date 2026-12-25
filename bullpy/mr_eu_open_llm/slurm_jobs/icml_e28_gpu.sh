#!/usr/bin/env bash
#SBATCH -J e28_gpu
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o logs/icml_e28_%x_%j.out
#SBATCH -e logs/icml_e28_%x_%j.err
#
# Exploratory E28 and the additions to E26 and E27 (research/DECISIONS.md, 2026-12-25, row 133).
# STEP=train | score (one CONDITION of E28's five), insample (CONDITION human or shuffled, E26's adapters),
# prototypes (E28's five on E27's prototype set), natural (every model on the EU-Emotion crops; A3's decoder).
# The account is given at submission; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --time=06:00:00 --export=ALL,STEP=train,CONDITION=smile12,A10_MODELS_DIR=... slurm_jobs/icml_e28_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=score,CONDITION=smile12,CARRIER=photo,SHARD=0,N_SHARDS=2,A10_MODELS_DIR=... slurm_jobs/icml_e28_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=insample,CONDITION=human,SHARD=0,N_SHARDS=3,A10_MODELS_DIR=... slurm_jobs/icml_e28_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=natural,A10_MODELS_DIR=... slurm_jobs/icml_e28_gpu.sh
#
# DEVICE=cpu DTYPE=float32 E26_OUT=... E27_OUT=... E28_OUT=... MAX=... MODELS=... runs a smoke test on a CPU node.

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
S=research/scripts/icml_e28_cooccur.py
case "${STEP}" in
  train)
    python "$S" train --condition "${CONDITION:?}" --dtype "${DTYPE}" "${DEV[@]}" --max_examples "${MAX:-0}" ;;
  score)
    python "$S" score --condition "${CONDITION:?}" --carrier "${CARRIER:?}" --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}" \
      --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  insample)
    python "$S" insample --condition "${CONDITION:?}" --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}" \
      --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  prototypes)
    python "$S" prototypes --models "${MODELS:-smile12,smile6,shortcut25,shortcut50,shuffled2}" --dtype "${DTYPE}" "${DEV[@]}" \
      --max_cells "${MAX:-0}" ;;
  natural)
    # A3's clips are read as A3's job reads them: the cv2 4.11 overlay first on the path, then the preflight
    export PYTHONPATH="${PROJECT_ROOT}/venvs/molmo2_cv411:${PYTHONPATH}"
    python research/scripts/decoder_preflight.py
    python "$S" natural --models "${MODELS:-base,human,shuffled,permuted,shortcut,seed2,smile12,smile6,shortcut25,shortcut50,shuffled2}" \
      --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}" ;;
  *) echo "unknown STEP ${STEP}"; exit 2 ;;
esac
