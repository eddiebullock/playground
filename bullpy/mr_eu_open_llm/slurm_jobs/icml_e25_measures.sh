#!/usr/bin/env bash
#SBATCH -J e25_measures
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -o logs/icml_e25_%x_%j.out
#SBATCH -e logs/icml_e25_%x_%j.err
#
# Exploratory E25, row 130 addition (o): measures of the edits that do not come from MagicFace's training
# data. MediaPipe's face blendshapes (the AU tools' environment) and ArcFace identity similarity (MagicFace's
# environment) on every photograph render. CPU only; no vision-language model. The account is given at submission:
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --dependency=afterok:<every render job> slurm_jobs/icml_e25_measures.sh

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
export E25_EXT="${PROJECT_ROOT}/ext"
cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8

(
  source "${PROJECT_ROOT}/venvs/au_tools/env/bin/activate"
  python research/scripts/icml_e25_photoreal.py blendshapes --task "${E25_EXT}/mediapipe/face_landmarker.task"
)

module load miniconda >/dev/null 2>&1 || module load miniconda3 >/dev/null 2>&1 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mr_eu_open_llm
source "${PROJECT_ROOT}/venvs/magicface/bin/activate"
set -u
python research/scripts/icml_e25_photoreal.py identity
