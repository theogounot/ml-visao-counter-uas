#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp2-train
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/models/exp2_yolo26s_640.yaml}"
DATA_YAML="${DATA_YAML:-${BASE_DIR}/data/processed/rgb_unified/data.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/runs/exp2_yolo26s_640}"
MODEL_WEIGHTS="${MODEL_WEIGHTS:-}"
RUN_NAME="${RUN_NAME:-}"
WORKERS="${WORKERS:-}"
RESUME="${RESUME:-}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
EVAL_SPLITS="${EVAL_SPLITS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${BASE_DIR}/logs" "${OUTPUT_DIR}" "${CACHE_DIR}"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
# LCAA 2-GPU DDP requires disabling RoCE (bnxt_re0) while keeping NVLink/P2P active
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

if ss -ltn 2>/dev/null | grep -q "127.0.0.1:18082"; then
  export HTTPS_PROXY="http://127.0.0.1:18082"
  export HTTP_PROXY="http://127.0.0.1:18082"
  export NO_PROXY="localhost,127.0.0.1,::1"
fi

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp2 training (${CONFIG_PATH}) on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

CMD=(
  "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer
  --config "${CONFIG_PATH}"
  --data "${DATA_YAML}"
  --output "${OUTPUT_DIR}"
  --seed "${SEED}"
  --device "${DEVICE}"
)

if [ -n "${MODEL_WEIGHTS}" ]; then CMD+=(--model "${MODEL_WEIGHTS}"); fi
if [ -n "${RUN_NAME}" ]; then CMD+=(--name "${RUN_NAME}"); fi
if [ -n "${WORKERS}" ]; then CMD+=(--workers "${WORKERS}"); fi
if [ "${RESUME}" = "1" ] || [ "${RESUME}" = "true" ]; then CMD+=(--resume); fi
if [ -n "${EVAL_SPLITS}" ]; then
  # shellcheck disable=SC2206
  SPLITS_ARR=(${EVAL_SPLITS})
  CMD+=(--eval-splits "${SPLITS_ARR[@]}")
fi
if [ -n "${EXTRA_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

"${CMD[@]}"
echo "[$(date -Is)] Finished Exp2 training (${CONFIG_PATH})."
