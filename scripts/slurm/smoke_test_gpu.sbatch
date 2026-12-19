#!/usr/bin/env bash
#SBATCH --job-name=cuas-smoke
#SBATCH --partition=ext
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/cache}"

mkdir -p "${BASE_DIR}/logs"
export PATH="/usr/local/cuda/bin:${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_DIR}/huggingface"
export TORCH_HOME="${CACHE_DIR}/torch"
export YOLO_CONFIG_DIR="${CACHE_DIR}/ultralytics"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

if [ -d "${HF_HOME}/hub/models--facebook--dinov2-small" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

echo "=== Host & Slurm GPU Check ==="
hostname -f
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

"${VENV_DIR}/bin/python" - <<'PYEOF'
import os
import time
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel

assert torch.cuda.is_available(), "CUDA is not available!"
device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
print(f"GPU[0]: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB | CUDA: {torch.version.cuda}")
assert "H100" in props.name, f"Expected H100, got {props.name}"

# BF16 matmul check
a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
print("BF16 matmul ok:", c.shape, c.dtype, float(c.abs().mean()))

# Ultralytics YOLO26s instantiation + GPU inference check
print("Ultralytics version:", ultralytics.__version__)
yolo = YOLO(os.path.join(os.environ["YOLO_CONFIG_DIR"], "yolo26s.pt"))
dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
res = yolo.predict(dummy_img, imgsz=640, device=0, verbose=False)
print("YOLO26s GPU predict ok, boxes:", len(res[0].boxes))

# DINOv2-small GPU forward pass check
t0 = time.perf_counter()
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
inputs = proc(images=[dummy_img], return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    out = dino(**inputs)
    cls_emb = torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)
torch.cuda.synchronize()
print(f"DINOv2-small GPU forward ok: shape={tuple(cls_emb.shape)}, norm={float(cls_emb.norm()):.4f}, dt={time.perf_counter()-t0:.2f}s")
PYEOF
