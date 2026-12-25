#!/usr/bin/env bash
#SBATCH -J icml_e25_score
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=03:00:00
#SBATCH -o logs/icml_e25_%x_%j.out
#SBATCH -e logs/icml_e25_%x_%j.err
#
# Exploratory E25 (research/DECISIONS.md, 2026-12-25, decisions table row 130): one model scores one part of
# the E25 renders, with A4's prompt, options, rotations and scoring (E19's loader). Refuses unless
# E25_DEFINITION_COMMIT names the commit that defines E25. The account is given at submission:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,MODEL=gemma4,SHARD=0,N_SHARDS=4,E25_DEFINITION_COMMIT=...,\
#     E19_LARGE_MODELS_DIR=...,A10_MODELS_DIR=... slurm_jobs/icml_e25_score.sh
#
# ARM=b scores manifest B and the W1 and W2 wordings on the photograph prototypes; ARM=avatar scores
# avatar-12 (row 130 additions (j) and (p)); E25_MANIFEST_SHA256 is then that arm's manifest's hash.

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
MODEL="${MODEL:?set MODEL}"
DTYPE="${DTYPE:-bfloat16}"
export A10_MODELS_DIR="${A10_MODELS_DIR:-}"
export E19_LARGE_MODELS_DIR="${E19_LARGE_MODELS_DIR:-}"
export E25_DEFINITION_COMMIT="${E25_DEFINITION_COMMIT:?set E25_DEFINITION_COMMIT}"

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

python research/scripts/icml_e25_photoreal.py score --model "${MODEL}" --dtype "${DTYPE}" \
  --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}" --manifest_sha256 "${E25_MANIFEST_SHA256:-}" --arm "${ARM:-photo}"
