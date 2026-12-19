"""Reproducible detection training entrypoint wrapping Ultralytics YOLO11/YOLO26/RT-DETR."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from counter_uas.detection.evaluator import (
    evaluate_ultralytics_model,
    flatten_metrics_row,
    load_ultralytics_model,
    save_evaluation_results,
)


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except ImportError:
        pass


def collect_git_metadata(repo_dir: Path | None = None) -> dict[str, Any]:
    """Collect git commit hash and clean/dirty status without touching secrets."""
    cwd = str(repo_dir or Path.cwd())
    info: dict[str, Any] = {"commit": "unknown", "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["commit"] = commit
        info["dirty"] = bool(status)
    except (OSError, subprocess.SubprocessError):
        # Repo synced without .git (e.g. LCAA tar sync): fall back to env var or stamp file
        env_commit = os.environ.get("COUNTER_UAS_GIT_COMMIT", "").strip()
        stamp = Path(cwd) / ".git_commit"
        if env_commit:
            info["commit"] = env_commit
        elif stamp.exists():
            info["commit"] = stamp.read_text(encoding="utf-8").strip() or "unknown"
        info["source"] = "env" if env_commit else ("stamp_file" if stamp.exists() else "none")
    return info


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect Python, PyTorch, Ultralytics, and GPU metadata."""
    hw: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": None,
        "ultralytics_version": None,
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
    }
    try:
        import torch

        hw["torch_version"] = torch.__version__
        hw["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            hw["gpu_count"] = count
            gpus = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
            hw["gpus"] = gpus
    except ImportError:
        pass

    try:
        import ultralytics

        hw["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        pass
    return hw


def resolve_device(device_arg: str | None) -> str | list[int]:
    """Resolve training device cleanly while respecting Slurm GPU allocations."""
    if device_arg is not None and device_arg.lower() != "auto":
        if "," in device_arg:
            return [int(x.strip()) for x in device_arg.split(",") if x.strip()]
        if device_arg.isdigit():
            return int(device_arg)
        return device_arg

    try:
        import torch

        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            if count > 1:
                return list(range(count))
            if count == 1:
                return [0]
    except ImportError:
        pass
    return "cpu"


def load_training_config(config_path: Path) -> dict[str, Any]:
    """Load YAML training configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in training config: {config_path}")
    return cfg


def _extract_final_metrics(train_dir: Path, train_result: Any) -> dict[str, Any]:
    """Extract final training/validation metrics from Ultralytics result or results.csv."""
    metrics: dict[str, Any] = {}
    if train_result is not None and hasattr(train_result, "results_dict"):
        for k, v in dict(train_result.results_dict).items():
            metrics[str(k)] = float(v) if isinstance(v, (int, float, np.floating)) else v

    results_csv = train_dir / "results.csv"
    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            last_row = {k.strip(): v.strip() for k, v in rows[-1].items() if k}
            for k, v in last_row.items():
                try:
                    metrics[k] = float(v)
                except ValueError:
                    metrics[k] = v
            metrics["epochs_completed"] = len(rows)
    return metrics


def train_detector(
    config_path: Path,
    data_yaml: Path,
    output_dir: Path,
    overrides: dict[str, Any] | None = None,
    eval_splits: list[str] | None = None,
) -> dict[str, Any]:
    """Run reproducible Ultralytics detection training and save metadata/metrics."""
    cfg = load_training_config(config_path)
    overrides = overrides or {}

    seed = int(overrides.get("seed") if overrides.get("seed") is not None else cfg.get("seed", 42))
    deterministic = bool(cfg.get("deterministic", True))
    model_cfg = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("train", {}))
    eval_cfg = dict(cfg.get("eval", {}))

    if overrides.get("model"):
        model_cfg["weights"] = overrides["model"]
    if overrides.get("name"):
        model_cfg["name"] = overrides["name"]
    for key in ("imgsz", "epochs", "batch", "workers", "patience", "resume"):
        if overrides.get(key) is not None:
            train_cfg[key] = overrides[key]

    weights = str(model_cfg.get("weights", "yolo26s.pt"))
    run_name = str(model_cfg.get("name", Path(weights).stem))
    device = resolve_device(overrides.get("device"))

    set_global_seed(seed)

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_subdir_name = "train"
    train_dir = output_dir / train_subdir_name

    effective_config = {
        "seed": seed,
        "deterministic": deterministic,
        "model": {"weights": weights, "name": run_name},
        "data": str(data_yaml.resolve()),
        "device": device,
        "train": train_cfg,
        "eval": eval_cfg,
    }
    with (output_dir / "effective_config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(effective_config, fh, sort_keys=False)

    metadata: dict[str, Any] = {
        "run_name": run_name,
        "weights": weights,
        "data_yaml": str(data_yaml.resolve()),
        "config_path": str(config_path.resolve()),
        "output_dir": str(output_dir),
        "seed": seed,
        "device": device,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git": collect_git_metadata(),
        "hardware": collect_hardware_metadata(),
        "status": "running",
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Configure Ultralytics arguments cleanly
    ultra_kwargs: dict[str, Any] = dict(train_cfg)
    ultra_kwargs["data"] = str(data_yaml.resolve())
    ultra_kwargs["project"] = str(output_dir)
    ultra_kwargs["name"] = train_subdir_name
    ultra_kwargs["exist_ok"] = True
    ultra_kwargs["seed"] = seed
    ultra_kwargs["deterministic"] = deterministic
    ultra_kwargs["device"] = device

    model = load_ultralytics_model(weights)
    start_time = time.perf_counter()
    train_result = model.train(**ultra_kwargs)
    elapsed_sec = round(time.perf_counter() - start_time, 3)

    best_weights = train_dir / "weights" / "best.pt"
    last_weights = train_dir / "weights" / "last.pt"
    resolved_weights = best_weights if best_weights.exists() else last_weights

    final_metrics = _extract_final_metrics(train_dir, train_result)
    final_metrics["run_name"] = run_name
    final_metrics["weights"] = weights
    final_metrics["best_weights"] = str(resolved_weights) if resolved_weights.exists() else ""
    final_metrics["train_time_sec"] = elapsed_sec
    final_metrics["seed"] = seed
    final_metrics["git_commit"] = metadata["git"]["commit"]

    (output_dir / "train_metrics.json").write_text(
        json.dumps(final_metrics, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "train_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(final_metrics.keys()))
        writer.writeheader()
        writer.writerow(final_metrics)

    metadata["status"] = "completed"
    metadata["train_time_sec"] = elapsed_sec
    metadata["best_weights"] = final_metrics["best_weights"]
    metadata["completed_utc"] = datetime.now(UTC).isoformat()
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_rows: list[dict[str, Any]] = []
    eval_raw: list[dict[str, Any]] = []
    if eval_splits and resolved_weights.exists():
        eval_device = device[0] if isinstance(device, list) else device
        eval_imgsz = int(eval_cfg.get("imgsz", train_cfg.get("imgsz", 1280)))
        eval_batch = int(eval_cfg.get("batch", 16))
        eval_conf = float(eval_cfg.get("conf_threshold", 0.25))
        eval_iou = float(eval_cfg.get("iou_threshold", 0.50))
        eval_max_det = int(eval_cfg.get("max_det", 300))

        for split in eval_splits:
            split_metrics = evaluate_ultralytics_model(
                weights_path=resolved_weights,
                data_yaml=data_yaml,
                split=split,
                imgsz=eval_imgsz,
                conf_threshold=eval_conf,
                iou_threshold=eval_iou,
                max_det=eval_max_det,
                batch=eval_batch,
                device=eval_device,
            )
            eval_raw.append(split_metrics)
            eval_rows.append(
                flatten_metrics_row(
                    split_metrics,
                    model_name=run_name,
                    dataset_name=data_yaml.stem,
                )
            )
        save_evaluation_results(
            rows=eval_rows,
            output_csv=output_dir / "eval_results.csv",
            raw_metrics=eval_raw,
            output_json=output_dir / "eval_results.json",
        )

    return {
        "metadata": metadata,
        "train_metrics": final_metrics,
        "eval_rows": eval_rows,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Counter-UAS detector reproducibly.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models/yolo26s_baseline.yaml"),
        help="Path to model training YAML config",
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to Ultralytics data.yaml")
    parser.add_argument("--output", type=Path, required=True, help="Output run directory")
    parser.add_argument("--model", type=str, default=None, help="Override weights (e.g. yolo26s.pt)")
    parser.add_argument("--name", type=str, default=None, help="Override run name")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', '0', '0,1', 'cpu')")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=None,
        help="Optional splits to evaluate best.pt after training (e.g. val test)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    overrides = {
        "model": args.model,
        "name": args.name,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "device": args.device,
        "resume": True if args.resume else None,
    }
    train_detector(
        config_path=args.config,
        data_yaml=args.data,
        output_dir=args.output,
        overrides=overrides,
        eval_splits=args.eval_splits,
    )


if __name__ == "__main__":
    main()
