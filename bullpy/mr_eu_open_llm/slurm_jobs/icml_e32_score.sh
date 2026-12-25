#!/usr/bin/env bash
#SBATCH -J icml_e32
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH -o logs/icml_e32_%x_%j.out
#SBATCH -e logs/icml_e32_%x_%j.err
#
# Exploratory E32 and E33 (research/DECISIONS.md, 2026-12-25, written from 23:20 UTC; decisions table row 136):
# Stage 3 on basic WC and basic EA under the neutral wording W1 (Gemma 4 E4B, Qwen3-VL-8B, Qwen3-VL-4B,
# InternVL3.5-8B) and under the frozen wording for Gemma 4 31B. One model and shard per job; the runner resumes
# from its cells file, so a shard that times out is resubmitted alone.
# The account is given at submission, never written here; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --nice=20 --export=ALL,MODEL=gemma4,SHARD=0,N_SHARDS=4,A10_MODELS_DIR=... slurm_jobs/icml_e32_score.sh
#
# E19_LARGE_MODELS_DIR holds the larger models' folders; A10_MODELS_DIR the panel's weights. The 150G of memory
# is for the larger model, which is read into host memory before it moves to the GPU.

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
MODEL="${MODEL:?set MODEL}"
DTYPE="${DTYPE:-bfloat16}"
export A10_MODELS_DIR="${A10_MODELS_DIR:-}"
export E19_LARGE_MODELS_DIR="${E19_LARGE_MODELS_DIR:-}"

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

SHARD="${SHARD:?set SHARD}"
N_SHARDS="${N_SHARDS:?set N_SHARDS}"
python research/scripts/icml_e32_stage3_more.py score --model "${MODEL}" --shard "${SHARD}" --n_shards "${N_SHARDS}" --dtype "${DTYPE}"
