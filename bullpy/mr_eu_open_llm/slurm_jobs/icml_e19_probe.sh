#!/usr/bin/env bash
#SBATCH -J icml_e19
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=03:00:00
#SBATCH -o logs/icml_e19_%x_%j.out
#SBATCH -e logs/icml_e19_%x_%j.err
#
# Exploratory E19 (research/DECISIONS.md, 2026-12-25, decisions table row 125): A10.6's prototype renders
# under the frozen wording for the two larger models, and under A10.5's wordings W1 and W2 for every model.
# One model per job, every planned wording in turn; the runner resumes from its cells files.
# The account is given at submission, never written here; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,MODEL=gemma4_31b,E19_LARGE_MODELS_DIR=...,A10_MODELS_DIR=... slurm_jobs/icml_e19_probe.sh
#
# E19_LARGE_MODELS_DIR holds the larger models' folders (gemma-4-31B-it, Qwen3-VL-32B-Instruct);
# A10_MODELS_DIR holds the panel's weights. The 150G of memory is for the larger models, which are read
# into host memory before they move to the GPU.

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

python research/scripts/icml_exploratory_e19_probe.py score --model "${MODEL}" --dtype "${DTYPE}"
