#!/usr/bin/env bash
#SBATCH -J icml_e25_render
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/icml_e25_%x_%j.out
#SBATCH -e logs/icml_e25_%x_%j.err
#
# Exploratory E25 (research/DECISIONS.md, 2026-12-25, decisions table row 130): MagicFace renders of the
# E25 manifest. No vision-language model runs here. The account is given at submission, never written here;
# the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=validation slurm_jobs/icml_e25_render.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --export=ALL,STEP=main,SHARD=3,N_SHARDS=12 slurm_jobs/icml_e25_render.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" --time=03:00:00 --export=ALL,STEP=b slurm_jobs/icml_e25_render.sh  # after validation
#
# STEP=validation first makes the identity images (MagicFace's own preprocessing), then renders the
# neutral, prototype and ladder sets. MagicFace, its weights, Stable Diffusion 1.5's VAE and text encoder,
# and the London photographs live in ext/, outside the study's code.

set -euo pipefail

PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STEP="${STEP:?set STEP}"
export E25_EXT="${PROJECT_ROOT}/ext"

module load miniconda >/dev/null 2>&1 || module load miniconda3 >/dev/null 2>&1 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mr_eu_open_llm
source "${PROJECT_ROOT}/venvs/magicface/bin/activate"
set -u

cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${E25_EXT}/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="${E25_EXT}/torch_home"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ "${STEP}" = "b" ]; then
  # manifest B (row 130 addition (p)): the eight further photographs' identity images, then B's renders
  if [ ! -f results/icml_e25/identities/EA_M4_bg.png ]; then
    python research/scripts/icml_e25_photoreal.py identities --photos extra
  fi
  python research/scripts/icml_e25_photoreal.py render --sets b --shard 0 --n_shards 1
elif [ "${STEP}" = "validation" ]; then
  if [ ! -f results/icml_e25/identities/EA_M2_bg.png ]; then
    python research/scripts/icml_e25_photoreal.py identities
  fi
  python research/scripts/icml_e25_photoreal.py render --sets validation
else
  python research/scripts/icml_e25_photoreal.py render --sets "${STEP}" --shard "${SHARD:?}" --n_shards "${N_SHARDS:?}"
fi
