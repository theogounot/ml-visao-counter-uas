#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp2-eval
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

MANIFEST="${MANIFEST:-${BASE_DIR}/data/manifests/rgb_unified.parquet}"
DATASET_DIR="${DATASET_DIR:-${BASE_DIR}/data/processed/rgb_unified}"
OUTPUT_CSV="${OUTPUT_CSV:-${REPO_DIR}/experiments/results/exp2_detector_benchmark.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-${REPO_DIR}/experiments/results/exp2_detector_benchmark.json}"
FIGURE_PNG="${FIGURE_PNG:-${REPO_DIR}/experiments/figures/exp2_detector_comparison.png}"

mkdir -p "${BASE_DIR}/logs" "${REPO_DIR}/experiments/results" "${REPO_DIR}/experiments/figures"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp2 unified + WBF evaluation on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

CMD=(
  "${VENV_DIR}/bin/python" -m counter_uas.detection.exp2_exp3 exp2-eval
  --manifest "${MANIFEST}"
  --dataset-dir "${DATASET_DIR}"
  --output-csv "${OUTPUT_CSV}"
  --output-json "${OUTPUT_JSON}"
  --figure-png "${FIGURE_PNG}"
  --cache-dir "${BASE_DIR}/runs/exp2_eval_cache"
  --device 0
)

# Add all available trained Exp 2 models dynamically
add_model() {
  local name="$1" family="$2" wpath="$3" imgsz="$4" batch="$5"
  if [ -f "$wpath" ]; then
    CMD+=(--model-spec "${name}:${family}:${wpath}:${imgsz}:${batch}")
  else
    echo "WARNING: missing weights for ${name}: ${wpath}" >&2
  fi
}

add_model "yolo26s_640" "ultralytics" "${BASE_DIR}/runs/exp2_yolo26s_640/train/weights/best.pt" 640 32
add_model "yolo26s_1280" "ultralytics" "${BASE_DIR}/runs/week1_yolo26s_baseline/train/weights/best.pt" 1280 16
add_model "yolo11s_640" "ultralytics" "${BASE_DIR}/runs/exp2_yolo11s_640/train/weights/best.pt" 640 32
add_model "yolo11s_1280" "ultralytics" "${BASE_DIR}/runs/exp2_yolo11s_1280/train/weights/best.pt" 1280 16
add_model "yolo26m_1280" "ultralytics" "${BASE_DIR}/runs/exp2_yolo26m_1280/train/weights/best.pt" 1280 16
add_model "yolo11m_1280" "ultralytics" "${BASE_DIR}/runs/exp2_yolo11m_1280/train/weights/best.pt" 1280 16

RFDETR_CKPT=""
for cand in \
  "${BASE_DIR}/runs/exp2_rfdetr_small_640/checkpoint_best_total.pth" \
  "${BASE_DIR}/runs/exp2_rfdetr_small_640/checkpoint_best_ema.pth" \
  "${BASE_DIR}/runs/exp2_rfdetr_small_640/checkpoint_best_regular.pth"; do
  if [ -f "$cand" ]; then
    RFDETR_CKPT="$cand"
    break
  fi
done

if [ -n "${RFDETR_CKPT}" ]; then
  CMD+=(--model-spec "rfdetr_small_640:rfdetr:${RFDETR_CKPT}:640:16")
  CMD+=(--ensemble "wbf_yolo26m_rfdetr:yolo26m_1280:rfdetr_small_640:1.5:1.0")
  CMD+=(--ensemble "wbf_yolo26s_rfdetr:yolo26s_1280:rfdetr_small_640:1.5:1.0")
elif [ -f "${BASE_DIR}/runs/exp2_rtdetr_l_640/train/weights/best.pt" ]; then
  CMD+=(--model-spec "rtdetr_l_640:ultralytics:${BASE_DIR}/runs/exp2_rtdetr_l_640/train/weights/best.pt:640:16")
  CMD+=(--ensemble "wbf_yolo26m_rtdetr:yolo26m_1280:rtdetr_l_640:1.5:1.0")
  CMD+=(--ensemble "wbf_yolo26s_rtdetr:yolo26s_1280:rtdetr_l_640:1.5:1.0")
fi

"${CMD[@]}"
echo "[$(date -Is)] Finished Exp2 evaluation."
