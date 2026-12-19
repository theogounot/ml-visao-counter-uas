#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp3-sahi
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

WEIGHTS_1280="${WEIGHTS_1280:-${BASE_DIR}/runs/week1_yolo26s_baseline/train/weights/best.pt}"
WEIGHTS_640="${WEIGHTS_640:-${BASE_DIR}/runs/exp2_yolo26s_640/train/weights/best.pt}"
MANIFEST="${MANIFEST:-${BASE_DIR}/data/manifests/rgb_unified.parquet}"
DATASET_DIR="${DATASET_DIR:-${BASE_DIR}/data/processed/rgb_unified}"
OUTPUT_CSV="${OUTPUT_CSV:-${REPO_DIR}/experiments/results/exp3_sahi_benchmark.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-${REPO_DIR}/experiments/results/exp3_sahi_benchmark.json}"
FIGURE_PNG="${FIGURE_PNG:-${REPO_DIR}/experiments/figures/exp3_sahi_pareto.png}"

mkdir -p "${BASE_DIR}/logs" "${REPO_DIR}/experiments/results" "${REPO_DIR}/experiments/figures"

export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
echo "[$(date -Is)] Starting Exp3 SAHI & Adaptive SAHI benchmark on $(hostname) (Slurm job ${SLURM_JOB_ID:-local})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${VENV_DIR}/bin/python" -m counter_uas.detection.exp2_exp3 exp3-sahi \
  --weights-1280 "${WEIGHTS_1280}" \
  --weights-640 "${WEIGHTS_640}" \
  --manifest "${MANIFEST}" \
  --dataset-dir "${DATASET_DIR}" \
  --output-csv "${OUTPUT_CSV}" \
  --output-json "${OUTPUT_JSON}" \
  --figure-png "${FIGURE_PNG}" \
  --datasets det_fly dut_anti_uav \
  --slice-size 640 \
  --overlap 0.20 \
  --keyframe-ks 3 5 8 \
  --batch-size 8 \
  --device 0

echo "[$(date -Is)] Finished Exp3 SAHI benchmark."
