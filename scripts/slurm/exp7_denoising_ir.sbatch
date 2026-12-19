#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp7-ir
#SBATCH --partition=ia_int
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

MODE="${MODE:-train}" # train | eval
MODEL_TYPE="${MODEL_TYPE:-both}" # unet | rectified_flow | both
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
CROP_SIZE="${CROP_SIZE:-256}"
MAX_IMAGES="${MAX_IMAGES:-2000}"
SEED="${SEED:-42}"

OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/runs/exp7_denoising}"
UNET_WEIGHTS="${UNET_WEIGHTS:-${OUTPUT_DIR}/unet/best.pt}"
RF_WEIGHTS="${RF_WEIGHTS:-${OUTPUT_DIR}/rectified_flow/best.pt}"
DETECTOR_WEIGHTS="${DETECTOR_WEIGHTS:-}"

mkdir -p "${BASE_DIR}/logs" "${OUTPUT_DIR}" "${REPO_DIR}/experiments/results" "${REPO_DIR}/experiments/figures"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp 7 IR denoising (${MODE}) on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ "${MODE}" = "train" ]; then
  "${VENV_DIR}/bin/python" -m counter_uas.denoising.exp7_ir_denoising train \
    --model "${MODEL_TYPE}" \
    --train-dir "${BASE_DIR}/data/processed/ir_specialist/images/train" \
    --val-dir "${BASE_DIR}/data/processed/ir_specialist/images/val" \
    --output-dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --crop-size "${CROP_SIZE}" \
    --workers 6 \
    --seed "${SEED}"
elif [ "${MODE}" = "eval" ]; then
  if [ -z "${DETECTOR_WEIGHTS}" ]; then
    echo "ERROR: DETECTOR_WEIGHTS must be set for MODE=eval" >&2
    exit 1
  fi
  "${VENV_DIR}/bin/python" -m counter_uas.denoising.exp7_ir_denoising eval \
    --test-dir "${BASE_DIR}/data/processed/ir_specialist/images/test" \
    --unet-weights "${UNET_WEIGHTS}" \
    --rf-weights "${RF_WEIGHTS}" \
    --detector-weights "${DETECTOR_WEIGHTS}" \
    --max-images "${MAX_IMAGES}" \
    --seed "${SEED}" \
    --output-csv "${REPO_DIR}/experiments/results/exp7_denoising_ir.csv" \
    --output-json "${REPO_DIR}/experiments/results/exp7_denoising_ir.json" \
    --psnr-map-png "${REPO_DIR}/experiments/figures/exp7_psnr_vs_map.png" \
    --visual-png "${REPO_DIR}/experiments/figures/exp7_visual_comparison.png"
else
  echo "ERROR: Unknown MODE=${MODE} (expected train or eval)" >&2
  exit 1
fi

echo "[$(date -Is)] Finished Exp 7 IR denoising (${MODE})."
