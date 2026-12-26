#!/usr/bin/env bash
#SBATCH --job-name=cuas-exp1-delta
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Exp 1: train YOLO26s@640 for 20 epochs on the original and on the group-based Mendeley split,
# then evaluate both (exp1_leakage_delta_map.csv). Run exp1_leakage_audit.sbatch first.
set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
PROCESSED_DIR="${PROCESSED_DIR:-${BASE_DIR}/data/processed}"
MANIFESTS_DIR="${MANIFESTS_DIR:-${BASE_DIR}/data/manifests}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/experiments/results}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-64}"
WORKERS="${WORKERS:-6}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-0}"

export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
cd "${REPO_DIR}"

for split in naive clean; do
  run_dir="${BASE_DIR}/runs/exp1_mendeley_${split}"
  if [ ! -f "${run_dir}/train/weights/best.pt" ]; then
    "${VENV_DIR}/bin/python" -m counter_uas.detection.trainer \
      --config "${REPO_DIR}/configs/models/yolo26s_baseline.yaml" \
      --data "${PROCESSED_DIR}/mendeley_${split}/data.yaml" \
      --output "${run_dir}" \
      --name "yolo26s_mendeley_${split}" \
      --imgsz 640 --epochs "${EPOCHS}" --batch "${BATCH}" --workers "${WORKERS}" \
      --seed "${SEED}" --device "${DEVICE}"
  fi
done

# External test set: DUT test images only
DUT_ARGS=()
if [ -f "${MANIFESTS_DIR}/rgb_unified.parquet" ]; then
  DUT_YAML="$("${VENV_DIR}/bin/python" - "${MANIFESTS_DIR}/rgb_unified.parquet" "${PROCESSED_DIR}/rgb_unified" "${BASE_DIR}/runs/exp1_eval_subsets" <<'PY'
import sys
from pathlib import Path

import pandas as pd

from counter_uas.detection.experiments import write_subset_yaml, yolo_image_path

manifest, dataset_dir, work_dir = map(Path, sys.argv[1:])
df = pd.read_parquet(manifest)
df = df[(df["split"] == "test") & (df["source_dataset"] == "dut_anti_uav")]
paths = [yolo_image_path(dataset_dir, "test", str(r.image_id), str(r.path)) for r in df.itertuples()]
print(write_subset_yaml(paths, work_dir, "dut_test_external"))
PY
)"
  DUT_ARGS=(--dut-data "${DUT_YAML}")
fi

"${VENV_DIR}/bin/python" -m counter_uas.detection.experiments leakage-delta \
  --naive-weights "${BASE_DIR}/runs/exp1_mendeley_naive/train/weights/best.pt" \
  --clean-weights "${BASE_DIR}/runs/exp1_mendeley_clean/train/weights/best.pt" \
  --naive-manifest "${MANIFESTS_DIR}/mendeley_naive.parquet" \
  --clean-manifest "${MANIFESTS_DIR}/mendeley_clean.parquet" \
  --naive-dataset-dir "${PROCESSED_DIR}/mendeley_naive" \
  --clean-dataset-dir "${PROCESSED_DIR}/mendeley_clean" \
  "${DUT_ARGS[@]}" \
  --work-dir "${BASE_DIR}/runs/exp1_eval_subsets" \
  --output-csv "${RESULTS_DIR}/exp1_leakage_delta_map.csv" \
  --output-json "${RESULTS_DIR}/exp1_leakage_delta_map.json" \
  --batch 32 --device "${DEVICE}"
