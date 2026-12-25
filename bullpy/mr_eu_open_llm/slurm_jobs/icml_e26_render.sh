#!/usr/bin/env bash
#SBATCH -J e26_render
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH -o logs/icml_e26_render_%A_%a.out
#SBATCH -e logs/icml_e26_render_%A_%a.err
#
# Exploratory E26 (research/DECISIONS.md, 2026-12-25, row 131): the permuted-cue training renders, with A4's
# renderer and settings. CPU only; no model. The account is given at submission:
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --array=0-15 --export=ALL,N_SHARDS=16 slurm_jobs/icml_e26_render.sh

set -euo pipefail
PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
SHARD="${SLURM_ARRAY_TASK_ID:?submit as an array}"
module load miniconda || module load miniconda3 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-mr_eu_open_llm}"
set -u
cd "${PROJECT_ROOT}"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
LOCAL_ASSETS="$(mktemp -d -p "${TMPDIR:-/tmp}" au_assets.XXXXXX)"
trap 'rm -rf "${LOCAL_ASSETS}"' EXIT
tar -xzf "${PROJECT_ROOT}/data/au_render_assets.tgz" -C "${LOCAL_ASSETS}" 2>/dev/null
export AU_RENDER_ASSETS="${LOCAL_ASSETS}/src"
python research/scripts/icml_e26_finetune.py render --shard "${SHARD}" --n_shards "${N_SHARDS:?}"
