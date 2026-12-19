#!/usr/bin/env bash
#SBATCH --job-name=cuas-video-clips
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

mkdir -p "${BASE_DIR}/logs" "${REPO_DIR}/docs/video/clips"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Generating 1080p C2 HUD video clips on $(hostname) (job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${VENV_DIR}/bin/python" scripts/generate_in_the_wild_demo.py \
  --base-dir "${BASE_DIR}" \
  --repo-dir "${REPO_DIR}" \
  --device "cuda:0"

ls -lh "${REPO_DIR}/docs/video/clips/"
cat "${REPO_DIR}/docs/video/clips/clips_summary.json"
echo "[$(date -Is)] Finished generating 1080p C2 HUD video clips."
