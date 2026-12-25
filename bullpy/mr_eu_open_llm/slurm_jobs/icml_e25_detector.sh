#!/usr/bin/env bash
#SBATCH -J icml_e25_detector
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH -o logs/icml_e25_%x_%j.out
#SBATCH -e logs/icml_e25_%x_%j.err
#
# Exploratory E25 (row 130): LibreFace on the validation renders (and, with WITH_MAIN=1, the main renders).
# CPU only, no vision-language model; the AU tools' environment, as A4's gate V1. Account at submission:
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" slurm_jobs/icml_e25_detector.sh

set -euo pipefail
PROJECT_ROOT=~/rds/hpc-work/study3
TOOLS="${PROJECT_ROOT}/venvs/au_tools"
source "${TOOLS}/env/bin/activate"
cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${TOOLS}/src/lf:${TOOLS}/src/of:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${TOOLS}/hf" TORCH_HOME="${TOOLS}/torch" HF_HUB_OFFLINE=1
export PYTHONWARNINGS="ignore::UserWarning"
EXTRA=""
if [ "${WITH_MAIN:-0}" = "1" ]; then EXTRA="--with_main"; fi
python research/scripts/icml_e25_photoreal.py detector --weights "${TOOLS}/weights/libreface" ${EXTRA}
