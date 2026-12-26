#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp6-lift
#SBATCH --partition=ia_int
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/models/lift_track.yaml}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/runs/exp6_lift_track" "${REPO_DIR}/experiments/results" "${REPO_DIR}/experiments/figures"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp 6 LiFT-Track on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

EXTRA_ARGS=()
if [ -n "${EPOCHS:-}" ]; then
  EXTRA_ARGS+=(--epochs "${EPOCHS}")
fi
if [ "${SKIP_TRAIN:-0}" = "1" ]; then
  EXTRA_ARGS+=(--skip-train)
fi

"${VENV_DIR}/bin/python" -m counter_uas.temporal.train_exp6 \
  --config "${CONFIG_PATH}" \
  "${EXTRA_ARGS[@]}"

echo "[$(date -Is)] Running pytest tests/test_temporal.py on cluster .venv..."
"${VENV_DIR}/bin/pytest" tests/test_temporal.py -v

echo "[$(date -Is)] Finished Exp 6 LiFT-Track."
