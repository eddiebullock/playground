#!/usr/bin/env bash
#SBATCH -J e26_gpu
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o logs/icml_e26_%x_%j.out
#SBATCH -e logs/icml_e26_%x_%j.err
#
# Exploratory E26 (research/DECISIONS.md, 2026-12-26, row 131): STEP=train fine-tunes Qwen3-VL-4B with LoRA
# under one CONDITION; STEP=score scores one part of one CARRIER with that adapter merged. The account is given
# at submission; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --time=06:00:00 --export=ALL,STEP=train,CONDITION=human,A10_MODELS_DIR=... slurm_jobs/icml_e26_gpu.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=score,CONDITION=human,CARRIER=photo,SHARD=0,N_SHARDS=2,A10_MODELS_DIR=... slurm_jobs/icml_e26_gpu.sh
#
# DEVICE=cpu DTYPE=float32 E26_OUT=... MAX=... runs a smoke test on a CPU node.

set -euo pipefail
PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STEP="${STEP:?set STEP}"
CONDITION="${CONDITION:?set CONDITION}"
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
if [ "${STEP}" = "train" ]; then
  python research/scripts/icml_e26_finetune.py train --condition "${CONDITION}" --dtype "${DTYPE}" "${DEV[@]}" \
    --max_examples "${MAX:-0}"
else
  python research/scripts/icml_e26_finetune.py score --condition "${CONDITION}" --carrier "${CARRIER:?}" \
    --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}" --dtype "${DTYPE}" "${DEV[@]}" --max_cells "${MAX:-0}"
fi
