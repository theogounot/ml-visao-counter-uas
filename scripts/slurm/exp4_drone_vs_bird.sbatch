#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp4
#SBATCH --partition=ia_int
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
MANIFESTS_DIR="${MANIFESTS_DIR:-${BASE_DIR}/data/manifests}"
PROCESSED_DIR="${PROCESSED_DIR:-${BASE_DIR}/data/processed}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/models/yolo26s_baseline.yaml}"
COCO_WEIGHTS="${COCO_WEIGHTS:-${CACHE_DIR}/ultralytics/yolo26s.pt}"
RGB_1280_WEIGHTS="${RGB_1280_WEIGHTS:-${BASE_DIR}/runs/week1_yolo26s_baseline/train/weights/best.pt}"
RGB_UNIFIED_640_WEIGHTS="${RGB_UNIFIED_640_WEIGHTS:-}"

DRONE_ONLY_RUN="${BASE_DIR}/runs/exp4_rgb_drone_only_640"
MENDELEY_RAW_RUN="${BASE_DIR}/runs/exp4_rgb_mendeley_raw_640"
UNIFIED_640_RUN="${BASE_DIR}/runs/exp4_rgb_unified_640"

RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/experiments/results}"
FIGURES_DIR="${FIGURES_DIR:-${REPO_DIR}/experiments/figures}"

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
echo "[$(date -Is)] Starting Exp 4 Drone vs. Bird Ablation on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 1. Materialize symlinked datasets (zero image duplication)
"${VENV_DIR}/bin/python" -m counter_uas.detection.multimodal_eval build-exp4-data \
  --manifests-dir "${MANIFESTS_DIR}" \
  --processed-dir "${PROCESSED_DIR}"

# 2. Train rgb_drone_only @ 640 (30 epochs, patience=10)
if [ ! -f "${DRONE_ONLY_RUN}/train/weights/best.pt" ]; then
  echo "[$(date -Is)] Training YOLO26s @ 640 on rgb_drone_only..."
  "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
    --config "${CONFIG_PATH}" \
    --data "${PROCESSED_DIR}/rgb_drone_only/data.yaml" \
    --output "${DRONE_ONLY_RUN}" \
    --model "${COCO_WEIGHTS}" \
    --name "yolo26s_rgb_drone_only_640" \
    --imgsz 640 \
    --epochs 30 \
    --patience 10 \
    --batch "${BATCH}" \
    --workers "${WORKERS}" \
    --seed "${SEED}" \
    --device auto
fi

# 3. Train rgb_mendeley_raw @ 640 (30 epochs, patience=10)
if [ ! -f "${MENDELEY_RAW_RUN}/train/weights/best.pt" ]; then
  echo "[$(date -Is)] Training YOLO26s @ 640 on rgb_mendeley_raw..."
  "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
    --config "${CONFIG_PATH}" \
    --data "${PROCESSED_DIR}/rgb_mendeley_raw/data.yaml" \
    --output "${MENDELEY_RAW_RUN}" \
    --model "${COCO_WEIGHTS}" \
    --name "yolo26s_rgb_mendeley_raw_640" \
    --imgsz 640 \
    --epochs 30 \
    --patience 10 \
    --batch "${BATCH}" \
    --workers "${WORKERS}" \
    --seed "${SEED}" \
    --device auto
fi

# 4. Reuse @s2-detect-sahi's completed YOLO26s @ 640 on rgb_unified if available; otherwise train locally
if [ -z "${RGB_UNIFIED_640_WEIGHTS}" ] || [ ! -f "${RGB_UNIFIED_640_WEIGHTS}" ]; then
  for run_dir in \
    "${BASE_DIR}/runs/exp2_yolo26s_640" \
    "${BASE_DIR}/runs/yolo26s_640" \
    "${UNIFIED_640_RUN}"; do
    cand="${run_dir}/train/weights/best.pt"
    if [ -f "${cand}" ] && [ -f "${run_dir}/train_metrics.json" ]; then
      RGB_UNIFIED_640_WEIGHTS="${cand}"
      break
    fi
  done
fi

if [ -z "${RGB_UNIFIED_640_WEIGHTS}" ] || [ ! -f "${RGB_UNIFIED_640_WEIGHTS}" ]; then
  echo "[$(date -Is)] Training YOLO26s @ 640 on rgb_unified..."
  "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
    --config "${CONFIG_PATH}" \
    --data "${PROCESSED_DIR}/rgb_unified/data.yaml" \
    --output "${UNIFIED_640_RUN}" \
    --model "${COCO_WEIGHTS}" \
    --name "yolo26s_rgb_unified_640" \
    --imgsz 640 \
    --epochs 30 \
    --patience 10 \
    --batch "${BATCH}" \
    --workers "${WORKERS}" \
    --seed "${SEED}" \
    --device auto
  RGB_UNIFIED_640_WEIGHTS="${UNIFIED_640_RUN}/train/weights/best.pt"
fi

echo "[$(date -Is)] Using RGB Unified @640 weights: ${RGB_UNIFIED_640_WEIGHTS}"

# 5. Evaluate all 4 models on Mendeley clean test, DUT test, and 20 DUT tracking videos (FAR/min)
"${VENV_DIR}/bin/python" -m counter_uas.detection.multimodal_eval eval-exp4 \
  --model-spec "yolo26s_drone_only_640|Drone-Only (No Bird)|640|${DRONE_ONLY_RUN}/train/weights/best.pt" \
  --model-spec "yolo26s_mendeley_raw_640|Mendeley Raw (No Copy-Paste)|640|${MENDELEY_RAW_RUN}/train/weights/best.pt" \
  --model-spec "yolo26s_rgb_unified_640|RGB Unified (Anti-Shortcut)|640|${RGB_UNIFIED_640_WEIGHTS}" \
  --model-spec "yolo26s_rgb_unified_1280|RGB Unified (Baseline 1280)|1280|${RGB_1280_WEIGHTS}" \
  --mendeley-yaml "${PROCESSED_DIR}/mendeley_clean/data.yaml" \
  --rgb-manifest "${MANIFESTS_DIR}/rgb_unified.parquet" \
  --rgb-dataset-dir "${PROCESSED_DIR}/rgb_unified" \
  --work-dir "${BASE_DIR}/runs/exp4_eval_subsets" \
  --dut-tracking-manifest "${MANIFESTS_DIR}/dut_tracking.parquet" \
  --output-csv "${RESULTS_DIR}/exp4_drone_vs_bird.csv" \
  --output-json "${RESULTS_DIR}/exp4_drone_vs_bird.json" \
  --figure-png "${FIGURES_DIR}/exp4_drone_vs_bird_cm.png" \
  --batch "${EVAL_BATCH}" \
  --device 0

echo "[$(date -Is)] Finished Exp 4 Drone vs. Bird Ablation."
