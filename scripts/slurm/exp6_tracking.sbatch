#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp6-mot
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

RGB_WEIGHTS="${RGB_WEIGHTS:-${BASE_DIR}/runs/week1_yolo26s_baseline/train/weights/best.pt}"
IR_WEIGHTS="${IR_WEIGHTS:-${BASE_DIR}/runs/exp5_ir_transfer/train/weights/best.pt}"

DUT_MANIFEST="${DUT_MANIFEST:-${BASE_DIR}/data/manifests/dut_tracking.parquet}"
DUT_RAW_DIR="${DUT_RAW_DIR:-${BASE_DIR}/data/raw/dut_anti_uav/tracking}"
ANTI_UAV_TEST_DIR="${ANTI_UAV_TEST_DIR:-${BASE_DIR}/data/raw/anti_uav/test}"
ANTI_UAV_LABEL_JSON="${ANTI_UAV_LABEL_JSON:-${BASE_DIR}/data/raw/anti_uav/label_new/test.json}"

DET_CACHE_DIR="${DET_CACHE_DIR:-${BASE_DIR}/runs/exp6_tracking_cache}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/experiments/results}"
FIGURES_DIR="${FIGURES_DIR:-${REPO_DIR}/experiments/figures}"

SEED="${SEED:-42}"
BATCH="${BATCH:-32}"

mkdir -p "${BASE_DIR}/logs" "${CACHE_DIR}" "${DET_CACHE_DIR}" "${RESULTS_DIR}" "${FIGURES_DIR}"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp 6 MOT & Temporal Confirmation on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${VENV_DIR}/bin/python" -m counter_uas.tracking.exp6_tracking \
  --rgb-weights "${RGB_WEIGHTS}" \
  --ir-weights "${IR_WEIGHTS}" \
  --dut-tracking-manifest "${DUT_MANIFEST}" \
  --dut-tracking-dir "${DUT_RAW_DIR}" \
  --anti-uav-test-dir "${ANTI_UAV_TEST_DIR}" \
  --anti-uav-label-json "${ANTI_UAV_LABEL_JSON}" \
  --cache-dir "${DET_CACHE_DIR}" \
  --output-csv "${RESULTS_DIR}/exp6_tracking_mot.csv" \
  --output-json "${RESULTS_DIR}/exp6_tracking_mot.json" \
  --figure-png "${FIGURES_DIR}/exp6_tracking_far.png" \
  --rgb-imgsz 1280 \
  --ir-imgsz 640 \
  --conf-min 0.08 \
  --iou 0.50 \
  --batch "${BATCH}" \
  --device 0 \
  --n-anti-uav-videos 20 \
  --seed "${SEED}"

echo "[$(date -Is)] Finished Exp 6 MOT & Temporal Confirmation."
