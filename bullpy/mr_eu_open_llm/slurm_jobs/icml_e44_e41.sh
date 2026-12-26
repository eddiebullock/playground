#!/usr/bin/env bash
#SBATCH -J e44_e41
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH -o logs/icml_e44_e41_%x_%j.out
#SBATCH -e logs/icml_e44_e41_%x_%j.err
#
# Inference for exploratory E44 (research/DECISIONS.md rows 154 to 156 and 158) and E41 (rows 146 and 157), moved from
# the author's Mac to CSD3 at the author's request (row 159). One job scores the networks in MODELS, one after another,
# with STUDY = e44 | e44_grid8 | e41, on the CPU (icelake, the default) or a GPU (DEVICE=cuda with -p ampere
# --gres=gpu:1). Weights are fetched beforehand on the login node (compute nodes are offline) and kept. The account is
# given at submission; the ordinary queue only, never intr:
#
#   sbatch -A "$SLURM_CPU_ACCOUNT" --export=ALL,STUDY=e44,MODELS="alexnet_SIN resnet101_IN" slurm_jobs/icml_e44_e41.sh
#   sbatch -A "$SLURM_GPU_ACCOUNT" -p ampere --gres=gpu:1 --export=ALL,STUDY=e41,MODELS=...,DEVICE=cuda slurm_jobs/icml_e44_e41.sh

set -euo pipefail
PROJECT_ROOT=~/rds/hpc-work/study3
ENV_ROOT=~/rds/hpc-work/study2
STUDY="${STUDY:?set STUDY}"
MODELS="${MODELS:?set MODELS}"
module load miniconda || module load miniconda3 || true
export CONDA_ENVS_PATH="${ENV_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-mr_eu_open_llm}"
set -u
cd "${PROJECT_ROOT}"
mkdir -p logs
export PYTHONPATH="${PROJECT_ROOT}/research/scripts:${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="${PROJECT_ROOT}/ext/torch_home"           # E38's networks: the default hub folder under it
export E44_THREADS="${SLURM_CPUS_PER_TASK:-8}" E41_THREADS="${SLURM_CPUS_PER_TASK:-8}"
DEVICE="${DEVICE:-cpu}"
[ "${DEVICE}" = cuda ] && { nvidia-smi --query-gpu=name --format=csv,noheader || true; }
for m in ${MODELS}; do
  case "${STUDY}" in
    e44)       E44_DEVICE="${DEVICE}" python research/scripts/icml_e44_restricted_input.py infer --model "$m" --keep ;;
    e44_grid8) E44_GRID=8 E44_DEVICE="${DEVICE}" python research/scripts/icml_e44_restricted_input.py infer --model "$m" --keep ;;
    e41)       E41_DEVICE="${DEVICE}" python research/scripts/icml_e41_many_classifiers.py infer --model "$m" --keep ;;
    *) echo "unknown STUDY ${STUDY}"; exit 2 ;;
  esac
done
date -u
