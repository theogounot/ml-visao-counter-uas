#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp1
#SBATCH --partition=ext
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
RAW_DIR="${RAW_DIR:-${BASE_DIR}/data/raw}"
PROCESSED_DIR="${PROCESSED_DIR:-${BASE_DIR}/data/processed}"
MANIFESTS_DIR="${MANIFESTS_DIR:-${BASE_DIR}/data/manifests}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/experiments/results}"
FIGURES_DIR="${FIGURES_DIR:-${REPO_DIR}/experiments/figures}"

SIM_THRESHOLD="${SIM_THRESHOLD:-0.92}"
BATCH_SIZE="${BATCH_SIZE:-128}"
ANTI_UAV_STRIDE="${ANTI_UAV_STRIDE:-12}"
COPY_PASTE_RATIO="${COPY_PASTE_RATIO:-0.25}"
HARD_NEG_RATIO="${HARD_NEG_RATIO:-0.08}"
SEED="${SEED:-42}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${BASE_DIR}/logs" "${PROCESSED_DIR}" "${MANIFESTS_DIR}" "${CACHE_DIR}" "${RESULTS_DIR}" "${FIGURES_DIR}"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# Use local proxy only if listening on loopback; otherwise allow cached offline HF assets
if ss -ltn 2>/dev/null | grep -q "127.0.0.1:18082"; then
  export HTTPS_PROXY="http://127.0.0.1:18082"
  export HTTP_PROXY="http://127.0.0.1:18082"
  export NO_PROXY="localhost,127.0.0.1,::1"
elif [ -d "${HF_HOME}/hub/models--facebook--dinov2-small" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp 1 Leakage Audit on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# shellcheck disable=SC2086
"${VENV_DIR}/bin/python" -m counter_uas.data.run_exp1 \
  --raw-dir "${RAW_DIR}" \
  --processed-dir "${PROCESSED_DIR}" \
  --manifests-dir "${MANIFESTS_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --figures-dir "${FIGURES_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --similarity-threshold "${SIM_THRESHOLD}" \
  --batch-size "${BATCH_SIZE}" \
  --anti-uav-stride "${ANTI_UAV_STRIDE}" \
  --copy-paste-ratio "${COPY_PASTE_RATIO}" \
  --hard-negative-ratio "${HARD_NEG_RATIO}" \
  --seed "${SEED}" \
  ${EXTRA_ARGS}

echo "[$(date -Is)] Finished Exp 1 Leakage Audit."
