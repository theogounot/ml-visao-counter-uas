#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp2-rfdetr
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

DATA_DIR="${DATA_DIR:-${BASE_DIR}/data/processed/rgb_unified}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/runs/exp2_rfdetr_small_640}"
PRETRAIN_WEIGHTS="${PRETRAIN_WEIGHTS:-${CACHE_DIR}/rfdetr/rf-detr-small.pth}"
VARIANT="${VARIANT:-small}"
RESOLUTION="${RESOLUTION:-640}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
SEED="${SEED:-42}"
DEVICES="${DEVICES:-auto}"

mkdir -p "${BASE_DIR}/logs" "${OUTPUT_DIR}" "${CACHE_DIR}"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

# Allow PyTorch Lightning to spawn standard local DDP across allocated GPUs without srun ntasks mismatch
unset SLURM_NTASKS SLURM_NTASKS_PER_NODE SLURM_JOB_NAME

if ss -ltn 2>/dev/null | grep -q "127.0.0.1:18082"; then
  export HTTPS_PROXY="http://127.0.0.1:18082"
  export HTTP_PROXY="http://127.0.0.1:18082"
  export NO_PROXY="localhost,127.0.0.1,::1"
fi

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp2 RF-DETR (${VARIANT}@${RESOLUTION}) on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

CMD=(
  "${VENV_DIR}/bin/python" -m counter_uas.detection.exp2_exp3 train-rfdetr
  --data-dir "${DATA_DIR}"
  --output "${OUTPUT_DIR}"
  --variant "${VARIANT}"
  --resolution "${RESOLUTION}"
  --epochs "${EPOCHS}"
  --patience "${PATIENCE}"
  --batch-size "${BATCH_SIZE}"
  --grad-accum-steps "${GRAD_ACCUM}"
  --workers 6
  --seed "${SEED}"
  --devices "${DEVICES}"
)
if [ -f "${PRETRAIN_WEIGHTS}" ]; then
  CMD+=(--pretrain-weights "${PRETRAIN_WEIGHTS}")
fi
"${CMD[@]}"

echo "[$(date -Is)] Finished Exp2 RF-DETR (${VARIANT}@${RESOLUTION})."
