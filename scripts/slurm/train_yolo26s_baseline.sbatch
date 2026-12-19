#!/usr/bin/env bash
#SBATCH --job-name=cuas-yolo26s
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/models/yolo26s_baseline.yaml}"
DATA_YAML="${DATA_YAML:-${BASE_DIR}/data/processed/rgb_unified/data.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/runs/week1_yolo26s_baseline}"
MODEL_WEIGHTS="${MODEL_WEIGHTS:-${CACHE_DIR}/ultralytics/yolo26s.pt}"
RUN_NAME="${RUN_NAME:-yolo26s_baseline}"
EPOCHS="${EPOCHS:-}"
IMGSZ="${IMGSZ:-}"
BATCH="${BATCH:-}"
WORKERS="${WORKERS:-}"
PATIENCE="${PATIENCE:-}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
EVAL_SPLITS="${EVAL_SPLITS:-val test}"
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

if [ ! -f "${MODEL_WEIGHTS}" ]; then
  MODEL_WEIGHTS="yolo26s.pt"
fi

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting detector training (${RUN_NAME}) on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

CMD=(
  "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer
  --config "${CONFIG_PATH}"
  --data "${DATA_YAML}"
  --output "${OUTPUT_DIR}"
  --model "${MODEL_WEIGHTS}"
  --name "${RUN_NAME}"
  --seed "${SEED}"
  --device "${DEVICE}"
)

if [ -n "${EPOCHS}" ]; then CMD+=(--epochs "${EPOCHS}"); fi
if [ -n "${IMGSZ}" ]; then CMD+=(--imgsz "${IMGSZ}"); fi
if [ -n "${BATCH}" ]; then CMD+=(--batch "${BATCH}"); fi
if [ -n "${WORKERS}" ]; then CMD+=(--workers "${WORKERS}"); fi
if [ -n "${PATIENCE}" ]; then CMD+=(--patience "${PATIENCE}"); fi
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
echo "[$(date -Is)] Finished detector training (${RUN_NAME})."
