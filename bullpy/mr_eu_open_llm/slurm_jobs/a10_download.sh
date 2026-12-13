#!/usr/bin/env bash
#SBATCH -J a10_download
#SBATCH -p icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH -o logs/a10_%x_%A_%a.out
#SBATCH -e logs/a10_%x_%A_%a.err
#
# Amendment A10, freeze checklist step 2: fetch one panel model at its pinned revision, or
# LibreFace's expression checkpoint, and record their sha256. Weights go to A10_MODELS_DIR on
# RDS, never to git. Batch jobs only: the login node's watchdog stops long downloads. The account
# is given at submission: sbatch -A "$SLURM_CPU_ACCOUNT" ...
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --export=ALL,MODEL=qwen3vl_2b slurm_jobs/a10_download.sh
#   sbatch -A "$SLURM_CPU_ACCOUNT" --export=ALL,MODEL=classifier slurm_jobs/a10_download.sh

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
MODEL="${MODEL:?set MODEL}"
TOOLS="${PROJECT_ROOT}/venvs/au_tools"
export A10_MODELS_DIR="${A10_MODELS_DIR:-}"  # the folder of the panel weights on RDS; needed by panel steps

module load miniconda || module load miniconda3 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-mr_eu_open_llm}"
if [ "${MODEL}" = "classifier" ]; then
  source "${TOOLS}/env/bin/activate"  # has gdown, as LibreFace uses for its weights
fi
set -u

cd "${PROJECT_ROOT}"
mkdir -p logs results/a10/downloads
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1
python -m scripts.a10_fetch "${MODEL}" --libreface_weights "${TOOLS}/weights/libreface" \
  --record "research/reproduction/a10_downloads/${MODEL}.json"
