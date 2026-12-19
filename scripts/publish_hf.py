#!/usr/bin/env python
"""Publish Counter-UAS checkpoints + Model Card to the Hugging Face Hub.

Usage::

    export HF_TOKEN=...            # write-enabled token (or run `huggingface-cli login` once)
    python scripts/publish_hf.py                      # repo: <your-username>/counter-uas-2026
    python scripts/publish_hf.py --repo-id user/name --dry-run

No credential is hardcoded, printed or logged: authentication is delegated to
``huggingface_hub`` (``HF_TOKEN`` env var or cached login).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from counter_uas.weights import WEIGHT_FILES

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_CARD = """\
---
license: agpl-3.0
library_name: ultralytics
tags:
  - object-detection
  - drone-detection
  - counter-uas
  - yolo26
  - infrared
  - tracking
  - flow-matching
pipeline_tag: object-detection
---

# Counter-UAS 2026 — Passive optical anti-drone checkpoints

Checkpoints of the Counter-UAS passive optical surveillance system
(course project *Aplicações de Aprendizado de Máquina em Engenharia*).
Code, configs, reports: the project GitHub repository (see `README.md` there).

## Files

| File | Model | Notes |
|---|---|---|
| `yolo26s_rgb_1280.pt` | YOLO26s, RGB unified (`drone`/`bird`), imgsz 1280 | DUT + Mendeley (dedup) + Det-Fly + Anti-UAV RGB |
| `yolo26s_ir_transfer_640.pt` | YOLO26s, IR specialist (transfer from RGB), imgsz 640 | Anti-UAV IR |
| `yolo26s_rgb_ir_unified_640.pt` | YOLO26s, unified RGB+IR, imgsz 640 | Anti-UAV RGB+IR + RGB unified |
| `lift_track_best.pt` | LiFT-Track (Looped Flow Transformer + CFM head) | track-level classification and trajectory sampling |
| `rectified_flow_ir_denoiser.pt` | Rectified Flow IR denoiser (4-step Euler) | `sigma in [0.03, 0.22]`, 256x256 crops |
| `default.yaml` | Default pipeline config | `configs/pipeline/default.yaml` |

## Metrics (see GitHub README / report for full tables)

- `yolo26s_rgb_1280`: mAP@0.5 = 0.9454 on 23,779 clean RGB test images (DUT test 0.9659).
- `yolo26s_ir_transfer_640`: mAP@0.5 = 0.9219, mAP@0.5:0.95 = 0.4771 on Anti-UAV IR test.
- `yolo26s_rgb_ir_unified_640`: mAP@0.5 = 0.9683 (RGB) / 0.9175 (IR) on Anti-UAV test.
- Rectified Flow denoiser: val PSNR 35.51 dB / SSIM 0.9711 at sigma = 0.15.

## Usage

```python
from counter_uas.weights import resolve_weight
from ultralytics import YOLO

model = YOLO(str(resolve_weight("yolo26s_rgb_1280")))   # downloads from this repo if missing
results = model.predict("frame.jpg", imgsz=1280, conf=0.25)
```

## Intended use, limitations, license

Research / educational dual-use demonstration of passive optical drone detection; not
validated for operational safety-critical deployment. Trained on DUT Anti-UAV, Mendeley
Drone vs. Bird, Det-Fly and Anti-UAV (each under its own license/terms; cite the original
authors). Ultralytics-derived YOLO weights are distributed under AGPL-3.0.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=None, help="<user>/<name>; default <whoami>/counter-uas-2026")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/pipeline/default.yaml")
    parser.add_argument("--private", action="store_true", help="create the repo as private")
    parser.add_argument("--dry-run", action="store_true", help="list what would be uploaded")
    args = parser.parse_args()

    files = [args.weights_dir / fn for fn in WEIGHT_FILES.values() if (args.weights_dir / fn).is_file()]
    if not files:
        print(f"No checkpoints found in {args.weights_dir}", file=sys.stderr)
        return 1

    if args.dry_run:
        for f in files:
            print(f"would upload {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
        print("would upload README.md (model card) and default.yaml")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        print("Not authenticated: export HF_TOKEN (write scope) or run `huggingface-cli login`.", file=sys.stderr)
        return 2
    repo_id = args.repo_id or f"{user}/counter-uas-2026"
    api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md", repo_id=repo_id)
    if args.config.is_file():
        api.upload_file(path_or_fileobj=str(args.config), path_in_repo="default.yaml", repo_id=repo_id)
    for f in files:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=repo_id)
        print(f"uploaded {f.name}")
    print(f"https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
