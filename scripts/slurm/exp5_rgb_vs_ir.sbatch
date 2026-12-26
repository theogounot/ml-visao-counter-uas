#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp5
#SBATCH --partition=ia_int
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/models/yolo26s_baseline.yaml}"
IR_DATA_YAML="${IR_DATA_YAML:-${BASE_DIR}/data/processed/ir_specialist/data.yaml}"
RGB_IR_DATA_YAML="${RGB_IR_DATA_YAML:-${BASE_DIR}/data/processed/rgb_ir_unified/data.yaml}"
MANIFEST_PATH="${MANIFEST_PATH:-${BASE_DIR}/data/manifests/all_clean.parquet}"
LABEL_NEW_JSON="${LABEL_NEW_JSON:-${BASE_DIR}/data/raw/anti_uav/label_new/test.json}"

RGB_BASELINE_WEIGHTS="${RGB_BASELINE_WEIGHTS:-${BASE_DIR}/runs/week1_yolo26s_baseline/train/weights/best.pt}"
COCO_WEIGHTS="${COCO_WEIGHTS:-${CACHE_DIR}/ultralytics/yolo26s.pt}"

IR_SCRATCH_DIR="${BASE_DIR}/runs/exp5_ir_scratch"
IR_TRANSFER_DIR="${BASE_DIR}/runs/exp5_ir_transfer"
RGB_IR_UNIFIED_DIR="${BASE_DIR}/runs/exp5_rgb_ir_unified"

RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/experiments/results}"
FIGURES_DIR="${FIGURES_DIR:-${REPO_DIR}/experiments/figures}"

STAGE="${STAGE:-all}" # phase1 | phase2 | all
SEED="${SEED:-42}"
BATCH="${BATCH:-64}"
EVAL_BATCH="${EVAL_BATCH:-64}"
WORKERS="${WORKERS:-6}"

mkdir -p "${BASE_DIR}/logs" "${CACHE_DIR}" "${RESULTS_DIR}" "${FIGURES_DIR}"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
# 2-GPU DDP disables RoCE (bnxt_re0) while keeping NVLink/P2P active
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

if [ ! -f "${COCO_WEIGHTS}" ]; then
  COCO_WEIGHTS="yolo26s.pt"
fi

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp 5 (STAGE=${STAGE}) on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

run_phase1() {
  if [ ! -f "${IR_SCRATCH_DIR}/train/weights/best.pt" ]; then
    echo "[$(date -Is)] Training IR Specialist from scratch (YOLO26s @ 640, 40 epochs)..."
    "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
      --config "${CONFIG_PATH}" \
      --data "${IR_DATA_YAML}" \
      --output "${IR_SCRATCH_DIR}" \
      --model "${COCO_WEIGHTS}" \
      --name "yolo26s_ir_scratch_640" \
      --imgsz 640 \
      --epochs 40 \
      --patience 12 \
      --batch "${BATCH}" \
      --workers "${WORKERS}" \
      --seed "${SEED}" \
      --device auto
  fi

  if [ ! -f "${IR_TRANSFER_DIR}/train/weights/best.pt" ]; then
    echo "[$(date -Is)] Training IR Specialist transfer-learned from RGB baseline (YOLO26s @ 640, 40 epochs)..."
    "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
      --config "${CONFIG_PATH}" \
      --data "${IR_DATA_YAML}" \
      --output "${IR_TRANSFER_DIR}" \
      --model "${RGB_BASELINE_WEIGHTS}" \
      --name "yolo26s_ir_transfer_640" \
      --imgsz 640 \
      --epochs 40 \
      --patience 12 \
      --batch "${BATCH}" \
      --workers "${WORKERS}" \
      --seed "${SEED}" \
      --device auto
  fi

  echo "[$(date -Is)] Evaluating Phase 1 IR models (Zero-Shot, IR Scratch, IR Transfer) on Anti-UAV IR test..."
  "${VENV_DIR}/bin/python" -m counter_uas.detection.multimodal_eval eval-exp5 \
    --model-spec "yolo26s_rgb_zeroshot_640|RGB Zero-Shot @640|640|${RGB_BASELINE_WEIGHTS}|ir" \
    --model-spec "yolo26s_rgb_zeroshot_1280|RGB Zero-Shot @1280|1280|${RGB_BASELINE_WEIGHTS}|ir" \
    --model-spec "yolo26s_ir_scratch_640|IR Scratch @640|640|${IR_SCRATCH_DIR}/train/weights/best.pt|ir" \
    --model-spec "yolo26s_ir_transfer_640|IR Transfer @640|640|${IR_TRANSFER_DIR}/train/weights/best.pt|ir" \
    --manifest "${MANIFEST_PATH}" \
    --label-new-json "${LABEL_NEW_JSON}" \
    --output-csv "${RESULTS_DIR}/exp5_phase1_ir.csv" \
    --output-json "${RESULTS_DIR}/exp5_phase1_ir.json" \
    --attr-csv "${RESULTS_DIR}/exp5_phase1_ir_by_attribute.csv" \
    --figure-png "${FIGURES_DIR}/exp5_phase1_ir.png" \
    --batch "${EVAL_BATCH}" \
    --device 0
}

run_phase2() {
  if [ ! -f "${RGB_IR_UNIFIED_DIR}/train/weights/best.pt" ]; then
    echo "[$(date -Is)] Training Unified RGB+IR detector (YOLO26s @ 640, 30 epochs)..."
    "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
      --config "${CONFIG_PATH}" \
      --data "${RGB_IR_DATA_YAML}" \
      --output "${RGB_IR_UNIFIED_DIR}" \
      --model "${COCO_WEIGHTS}" \
      --name "yolo26s_rgb_ir_unified_640" \
      --imgsz 640 \
      --epochs 30 \
      --patience 10 \
      --batch "${BATCH}" \
      --workers "${WORKERS}" \
      --seed "${SEED}" \
      --device auto
  fi

  echo "[$(date -Is)] Running full Exp 5 RGB vs. IR + Per-Attribute evaluation..."
  "${VENV_DIR}/bin/python" -m counter_uas.detection.multimodal_eval eval-exp5 \
    --model-spec "yolo26s_rgb_zeroshot_640|RGB Zero-Shot @640|640|${RGB_BASELINE_WEIGHTS}|rgb,ir" \
    --model-spec "yolo26s_rgb_zeroshot_1280|RGB Zero-Shot @1280|1280|${RGB_BASELINE_WEIGHTS}|rgb,ir" \
    --model-spec "yolo26s_ir_scratch_640|IR Scratch @640|640|${IR_SCRATCH_DIR}/train/weights/best.pt|ir" \
    --model-spec "yolo26s_ir_transfer_640|IR Transfer @640|640|${IR_TRANSFER_DIR}/train/weights/best.pt|ir" \
    --model-spec "yolo26s_rgb_ir_unified_640|Unified RGB+IR @640|640|${RGB_IR_UNIFIED_DIR}/train/weights/best.pt|rgb,ir" \
    --manifest "${MANIFEST_PATH}" \
    --label-new-json "${LABEL_NEW_JSON}" \
    --output-csv "${RESULTS_DIR}/exp5_rgb_vs_ir.csv" \
    --output-json "${RESULTS_DIR}/exp5_rgb_vs_ir.json" \
    --attr-csv "${RESULTS_DIR}/exp5_ir_by_attribute.csv" \
    --figure-png "${FIGURES_DIR}/exp5_rgb_vs_ir.png" \
    --batch "${EVAL_BATCH}" \
    --device 0
}

case "${STAGE}" in
  phase1)
    run_phase1
    ;;
  phase2)
    run_phase2
    ;;
  all)
    run_phase1
    run_phase2
    ;;
  *)
    echo "Unknown STAGE=${STAGE} (expected phase1, phase2, or all)" >&2
    exit 1
    ;;
esac

echo "[$(date -Is)] Finished Exp 5 (STAGE=${STAGE})."
