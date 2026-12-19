#!/usr/bin/env bash
#SBATCH --job-name=cuas-w3-demos
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

mkdir -p "${BASE_DIR}/logs" "${REPO_DIR}/docs/assets" "${REPO_DIR}/experiments/figures" "${REPO_DIR}/experiments/results"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Week 3 C2 Demos & Pipeline Benchmark on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${VENV_DIR}/bin/python" -m counter_uas.visualization.run_week3_demos \
  --base-dir "${BASE_DIR}" \
  --repo-dir "${REPO_DIR}" \
  --device "cuda:0"

ls -lh "${REPO_DIR}/docs/assets/" "${REPO_DIR}/experiments/figures/week3_hud_showcase.png" "${REPO_DIR}/experiments/results/week3_pipeline_benchmark."*
echo "[$(date -Is)] Finished Week 3 C2 Demos & Pipeline Benchmark."
