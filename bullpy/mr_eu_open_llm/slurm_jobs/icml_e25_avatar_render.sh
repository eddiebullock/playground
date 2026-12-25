#!/usr/bin/env bash
#SBATCH -J e25_avatar_render
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH -o logs/icml_e25_avatar_render_%A_%a.out
#SBATCH -e logs/icml_e25_avatar_render_%A_%a.err
#
# Exploratory E25, avatar-12 (research/DECISIONS.md, row 130 addition (j)): the photograph arm's basic
# configurations and the twelve-family prototypes on A4's avatars, with A4's renderer and settings. CPU only;
# no model. Renders A4 or A10.6 also made must equal theirs pixel for pixel. The account is given at submission:
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --array=0-15 --export=ALL,N_SHARDS=16 slurm_jobs/icml_e25_avatar_render.sh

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
export AU_RENDER_ASSETS="${LOCAL_ASSETS}/src"  # the archive has a src/ prefix
python research/scripts/icml_e25_photoreal.py render_avatar --shard "${SHARD}" --n_shards "${N_SHARDS:?}"
