"""Exp 2 (SOTA Detector & WBF Benchmark) and Exp 3 (SAHI vs Adaptive SAHI) orchestration & plots."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counter_uas.detection.evaluator import (
    DEFAULT_CLASS_NAMES,
    DetectionSample,
    compute_detection_metrics,
    flatten_metrics_row,
    load_ultralytics_model,
    load_yolo_labels,
    save_evaluation_results,
)
from counter_uas.detection.experiments import yolo_image_path
from counter_uas.detection.sahi_adaptive import (
    AdaptiveSAHIDetector,
    DetectorPrediction,
    SAHIDetector,
    UltralyticsDetectorAdapter,
)
from counter_uas.detection.trainer import (
    collect_git_metadata,
    collect_hardware_metadata,
    set_global_seed,
)
from counter_uas.detection.wbf_ensemble import evaluate_wbf_ensemble

_NUM_SUFFIX_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class ModelSpec:
    """Specification of a trained detector checkpoint to evaluate in Exp 2."""

    name: str
    family: str  # "ultralytics" | "rfdetr"
    weights: Path
    imgsz: int
    device: str | None = None
    batch: int = 16


def parse_model_spec(raw: str) -> ModelSpec:
    """Parse ``name:family:weights:imgsz[:batch]`` model specification string."""
    parts = raw.split(":")
    if len(parts) < 4:
        raise ValueError(
            f"Invalid model spec {raw!r}; expected 'name:family:weights:imgsz[:batch]'"
        )
    name, family, weights_str, imgsz_str = parts[:4]
    batch = int(parts[4]) if len(parts) > 4 else (32 if int(imgsz_str) <= 640 else 16)
    return ModelSpec(
        name=name.strip(),
        family=family.strip().lower(),
        weights=Path(weights_str.strip()),
        imgsz=int(imgsz_str),
        batch=batch,
    )


def _natural_sort_key(image_id: str, path_str: str) -> tuple[str, int, str]:
    stem = Path(path_str).stem
    m = _NUM_SUFFIX_RE.search(stem)
    num = int(m.group(1)) if m else -1
    return (stem, num, image_id)


def order_manifest_sequentially(df: pd.DataFrame) -> pd.DataFrame:
    """Sort test manifest rows sequentially by ``group_id`` then numeric frame index."""
    if df.empty:
        return df.copy()
    records = list(df.itertuples(index=False))
    order = sorted(
        range(len(records)),
        key=lambda i: (
            str(getattr(records[i], "group_id", "")),
            _natural_sort_key(str(records[i].image_id), str(records[i].path)),
        ),
    )
    return df.iloc[order].reset_index(drop=True)


def _resolve_manifest_samples(
    df: pd.DataFrame,
    dataset_dir: Path,
    split: str = "test",
) -> list[tuple[Path, Path, str, int, int, str]]:
    """Return ``(img_path, lbl_path, image_id, width, height, group_id)`` tuples."""
    resolved: list[tuple[Path, Path, str, int, int, str]] = []
    for row in df.itertuples(index=False):
        img_path = yolo_image_path(dataset_dir, split, str(row.image_id), str(row.path))
        lbl_path = (
            dataset_dir / "labels" / split / f"{img_path.stem}.txt"
        )
        resolved.append(
            (
                img_path,
                lbl_path,
                str(row.image_id),
                int(row.width),
                int(row.height),
                str(getattr(row, "group_id", "")),
            )
        )
    return resolved


def normalize_torch_device(device: str | int | None) -> str | None:
    """Normalize Ultralytics-style device specs (e.g. '0', 0) for PyTorch/RF-DETR."""
    if device is None:
        return None
    if isinstance(device, int):
        return f"cuda:{device}"
    text = str(device).strip()
    if not text or text.lower() == "auto":
        return None
    if text.isdigit():
        return f"cuda:{text}"
    return text


class RFDETRDetectorAdapter:
    """Adapter wrapping a trained ``rfdetr`` checkpoint for evaluation and SAHI/WBF."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        variant: str = "small",
        resolution: int = 512,
        conf_threshold: float = 0.001,
        device: str | int | None = None,
    ) -> None:
        import torch
        from rfdetr import RFDETR, RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

        norm_device = normalize_torch_device(device)
        weights_str = str(weights_path)
        try:
            base_model = RFDETR.from_checkpoint(
                weights_str,
                trust_checkpoint=True,
                **({"device": norm_device} if norm_device is not None else {}),
            )
        except Exception:
            cls_map = {
                "nano": RFDETRNano,
                "small": RFDETRSmall,
                "medium": RFDETRMedium,
                "base": RFDETRBase,
                "large": RFDETRLarge,
            }
            model_cls = cls_map.get(variant.lower(), RFDETRSmall)
            kwargs: dict[str, Any] = {
                "pretrain_weights": weights_str,
                "resolution": int(resolution),
            }
            if norm_device is not None:
                kwargs["device"] = norm_device
            base_model = model_cls(**kwargs)

        if hasattr(base_model, "inference"):
            infer_dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float32
            )
            self.model = base_model.inference(compile=False, dtype=infer_dtype)
        else:
            self.model = base_model
        self.conf_threshold = float(conf_threshold)

    def _to_prediction(self, det: Any) -> DetectorPrediction:
        if det is None or len(det.xyxy) == 0:
            return DetectorPrediction.empty()
        scores = (
            np.asarray(det.confidence, dtype=np.float64)
            if det.confidence is not None
            else np.ones(len(det.xyxy), dtype=np.float64)
        )
        labels = (
            np.asarray(det.class_id, dtype=np.int64)
            if det.class_id is not None
            else np.zeros(len(det.xyxy), dtype=np.int64)
        )
        return DetectorPrediction(
            boxes=np.asarray(det.xyxy, dtype=np.float64),
            scores=scores,
            labels=labels,
        )

    def predict_batch_paths(self, image_paths: list[Path]) -> list[DetectorPrediction]:
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        try:
            res = self.model.predict(imgs, threshold=self.conf_threshold)
        finally:
            for im in imgs:
                im.close()
        if not isinstance(res, list):
            res = [res]
        return [self._to_prediction(r) for r in res]


def _predict_subset_ultralytics(
    model: Any,
    items: list[tuple[Path, Path, str, int, int, str]],
    *,
    imgsz: int,
    batch: int,
    conf_min: float = 0.001,
    iou_nms: float = 0.70,
    max_det: int = 300,
    device: str | int | None = None,
) -> tuple[list[DetectionSample], float]:
    """Run batched Ultralytics inference and return aligned samples + pure inference time."""
    samples: list[DetectionSample] = []
    infer_time = 0.0

    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        sources = [str(it[0]) for it in chunk]
        t0 = time.perf_counter()
        results = model.predict(
            source=sources,
            imgsz=imgsz,
            conf=conf_min,
            iou=iou_nms,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        infer_time += time.perf_counter() - t0

        for (_img_path, lbl_path, image_id, width, height, _gid), res in zip(
            chunk, results, strict=True
        ):
            gt_boxes, gt_labels = load_yolo_labels(lbl_path, width, height)
            if res.boxes is not None and len(res.boxes) > 0:
                pred_boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float64)
                pred_scores = res.boxes.conf.detach().cpu().numpy().astype(np.float64)
                pred_labels = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
            else:
                pred_boxes = np.zeros((0, 4), dtype=np.float64)
                pred_scores = np.zeros((0,), dtype=np.float64)
                pred_labels = np.zeros((0,), dtype=np.int64)

            samples.append(
                DetectionSample(
                    image_id=image_id,
                    width=width,
                    height=height,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    pred_boxes=pred_boxes,
                    pred_scores=pred_scores,
                    pred_labels=pred_labels,
                )
            )
    return samples, infer_time


def _predict_subset_rfdetr(
    adapter: RFDETRDetectorAdapter,
    items: list[tuple[Path, Path, str, int, int, str]],
    *,
    batch: int,
) -> tuple[list[DetectionSample], float]:
    """Run batched RF-DETR inference and return aligned samples + pure inference time."""
    samples: list[DetectionSample] = []
    infer_time = 0.0

    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        paths = [it[0] for it in chunk]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        try:
            t0 = time.perf_counter()
            res = adapter.model.predict(imgs, threshold=adapter.conf_threshold)
            infer_time += time.perf_counter() - t0
        finally:
            for im in imgs:
                im.close()
        if not isinstance(res, list):
            res = [res]

        for (_img_path, lbl_path, image_id, width, height, _gid), det in zip(
            chunk, res, strict=True
        ):
            gt_boxes, gt_labels = load_yolo_labels(lbl_path, width, height)
            pred = adapter._to_prediction(det)
            samples.append(
                DetectionSample(
                    image_id=image_id,
                    width=width,
                    height=height,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    pred_boxes=pred.boxes,
                    pred_scores=pred.scores,
                    pred_labels=pred.labels,
                )
            )
    return samples, infer_time


def train_rfdetr_detector(
    *,
    data_dir: Path,
    output_dir: Path,
    variant: str = "small",
    resolution: int = 512,
    pretrain_weights: Path | None = None,
    epochs: int = 30,
    patience: int = 10,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    lr_encoder: float = 1.5e-4,
    num_workers: int = 6,
    seed: int = 42,
    devices: int | str = "auto",
) -> dict[str, Any]:
    """Train an RF-DETR model on a YOLO-formatted Counter-UAS directory."""
    import torch
    from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

    set_global_seed(seed)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cls_map = {
        "nano": RFDETRNano,
        "small": RFDETRSmall,
        "medium": RFDETRMedium,
        "base": RFDETRBase,
        "large": RFDETRLarge,
    }
    if variant.lower() not in cls_map:
        raise ValueError(f"Unsupported RF-DETR variant {variant!r}")

    init_kwargs: dict[str, Any] = {"resolution": int(resolution)}
    if pretrain_weights is not None and pretrain_weights.exists():
        init_kwargs["pretrain_weights"] = str(pretrain_weights)
    model = cls_map[variant.lower()](**init_kwargs)
    metadata: dict[str, Any] = {
        "run_name": f"rfdetr_{variant}_{resolution}",
        "variant": variant,
        "resolution": resolution,
        "data_dir": str(data_dir.resolve()),
        "output_dir": str(output_dir),
        "seed": seed,
        "git": collect_git_metadata(),
        "hardware": collect_hardware_metadata(),
        "status": "running",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    resolved_devices: int | str = devices
    if devices == "auto":
        resolved_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1

    train_kwargs: dict[str, Any] = {
        "dataset_file": "yolo",
        "dataset_dir": str(data_dir.resolve()),
        "output_dir": str(output_dir),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "lr": float(lr),
        "lr_encoder": float(lr_encoder),
        "num_workers": int(num_workers),
        "seed": int(seed),
        "early_stopping": True,
        "early_stopping_patience": int(patience),
        "early_stopping_use_ema": True,
        "tensorboard": False,
        "run_test": False,
        "progress_bar": True,
        "class_names": ["drone", "bird"],
        "devices": resolved_devices,
        "strategy": "ddp" if isinstance(resolved_devices, int) and resolved_devices > 1 else "auto",
    }

    t0 = time.perf_counter()
    model.train(**train_kwargs)
    elapsed = round(time.perf_counter() - t0, 3)

    best_candidates = [
        output_dir / "checkpoint_best_total.pth",
        output_dir / "checkpoint_best_ema.pth",
        output_dir / "checkpoint_best_regular.pth",
    ]
    best_weights = next((p for p in best_candidates if p.exists()), Path(""))

    summary = {
        "run_name": metadata["run_name"],
        "best_weights": str(best_weights) if best_weights else "",
        "train_time_sec": elapsed,
        "seed": seed,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metadata["status"] = "completed"
    metadata["train_time_sec"] = elapsed
    metadata["best_weights"] = summary["best_weights"]
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def _save_cached_subset(
    cache_file: Path,
    samples: list[DetectionSample],
    elapsed: float,
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed": float(elapsed),
        "samples": [
            {
                "image_id": s.image_id,
                "width": s.width,
                "height": s.height,
                "pred_boxes": s.pred_boxes.tolist(),
                "pred_scores": s.pred_scores.tolist(),
                "pred_labels": s.pred_labels.tolist(),
            }
            for s in samples
        ],
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")


def _load_cached_subset(
    cache_file: Path,
    items: list[tuple[Path, Path, str, int, int, str]],
) -> tuple[list[DetectionSample], float] | None:
    if not cache_file.exists():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        cached = payload["samples"]
        if len(cached) != len(items):
            return None
        samples: list[DetectionSample] = []
        for (_img_path, lbl_path, image_id, width, height, _gid), entry in zip(
            items, cached, strict=True
        ):
            if entry["image_id"] != image_id:
                return None
            gt_boxes, gt_labels = load_yolo_labels(lbl_path, width, height)
            samples.append(
                DetectionSample(
                    image_id=image_id,
                    width=width,
                    height=height,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    pred_boxes=np.asarray(entry["pred_boxes"], dtype=np.float64).reshape(-1, 4),
                    pred_scores=np.asarray(entry["pred_scores"], dtype=np.float64).reshape(-1),
                    pred_labels=np.asarray(entry["pred_labels"], dtype=np.int64).reshape(-1),
                )
            )
        return samples, float(payload["elapsed"])
    except Exception:
        return None


def run_exp2_benchmark(
    *,
    models: list[ModelSpec],
    manifest: Path,
    dataset_dir: Path,
    output_csv: Path,
    output_json: Path,
    figure_png: Path | None = None,
    ensembles: list[tuple[str, str, str, float, float]] | None = None,
    sources: tuple[str, ...] = ("dut_anti_uav", "det_fly", "mendeley", "anti_uav"),
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    wbf_iou_thr: float = 0.55,
    device: str | None = None,
    cache_dir: Path | None = None,
    max_images_per_source: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all Exp 2 detectors + WBF ensembles across clean test splits in a single pass."""
    df = pd.read_parquet(manifest)
    test_df = df[df["split"] == "test"].copy()

    source_items: dict[str, list[tuple[Path, Path, str, int, int, str]]] = {}
    for src in sources:
        sub = test_df[test_df["source_dataset"] == src]
        if sub.empty:
            continue
        if max_images_per_source is not None and max_images_per_source > 0:
            sub = sub.iloc[:max_images_per_source]
        source_items[src] = _resolve_manifest_samples(sub, dataset_dir, split="test")

    rows: list[dict[str, Any]] = []
    raw_metrics: list[dict[str, Any]] = []
    # Cache per-model per-source aligned DetectionSamples & inference time for WBF
    cached_samples: dict[str, dict[str, tuple[list[DetectionSample], float]]] = {}

    for spec in models:
        if not spec.weights.exists():
            raise FileNotFoundError(f"Checkpoint not found for {spec.name}: {spec.weights}")

        cached_samples[spec.name] = {}
        all_samples: list[DetectionSample] = []
        total_infer_sec = 0.0

        # Check prediction cache first so partial runs never repeat inference
        uncached_sources: dict[str, list[tuple[Path, Path, str, int, int, str]]] = {}
        for src, items in source_items.items():
            if cache_dir is not None:
                cfile = cache_dir / f"{spec.name}__{src}.json"
                loaded = _load_cached_subset(cfile, items)
                if loaded is not None:
                    samples, elapsed = loaded
                    cached_samples[spec.name][src] = (samples, elapsed)
                    all_samples.extend(samples)
                    total_infer_sec += elapsed
                    continue
            uncached_sources[src] = items

        if uncached_sources:
            if spec.family == "ultralytics":
                model = load_ultralytics_model(spec.weights)
                for src, items in uncached_sources.items():
                    samples, elapsed = _predict_subset_ultralytics(
                        model,
                        items,
                        imgsz=spec.imgsz,
                        batch=spec.batch,
                        device=spec.device or device,
                    )
                    cached_samples[spec.name][src] = (samples, elapsed)
                    if cache_dir is not None:
                        _save_cached_subset(cache_dir / f"{spec.name}__{src}.json", samples, elapsed)
                    all_samples.extend(samples)
                    total_infer_sec += elapsed
            elif spec.family == "rfdetr":
                adapter = RFDETRDetectorAdapter(
                    spec.weights,
                    variant="small",
                    resolution=spec.imgsz,
                    device=spec.device or device,
                )
                for src, items in uncached_sources.items():
                    samples, elapsed = _predict_subset_rfdetr(
                        adapter,
                        items,
                        batch=spec.batch,
                    )
                    cached_samples[spec.name][src] = (samples, elapsed)
                    if cache_dir is not None:
                        _save_cached_subset(cache_dir / f"{spec.name}__{src}.json", samples, elapsed)
                    all_samples.extend(samples)
                    total_infer_sec += elapsed
            else:
                raise ValueError(f"Unknown model family {spec.family!r}")

        # Compute per-source metrics
        for src, (samples, elapsed) in cached_samples[spec.name].items():
            split_label = f"{src}_test"
            m = compute_detection_metrics(
                samples,
                class_names=DEFAULT_CLASS_NAMES,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
            m["split"] = split_label
            m["imgsz"] = spec.imgsz
            m["weights"] = str(spec.weights)
            m["eval_time_sec"] = round(elapsed, 4)
            m["ms_per_image"] = round((elapsed / len(samples)) * 1000.0, 3)
            m["fps"] = round(len(samples) / elapsed, 2) if elapsed > 0 else 0.0
            rows.append(flatten_metrics_row(m, model_name=spec.name, dataset_name=split_label))
            raw_metrics.append({"model_name": spec.name, "eval_set": split_label, **m})

        # Compute aggregated rgb_unified_test_all metrics
        m_all = compute_detection_metrics(
            all_samples,
            class_names=DEFAULT_CLASS_NAMES,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        m_all["split"] = "rgb_unified_test_all"
        m_all["imgsz"] = spec.imgsz
        m_all["weights"] = str(spec.weights)
        m_all["eval_time_sec"] = round(total_infer_sec, 4)
        m_all["ms_per_image"] = round((total_infer_sec / len(all_samples)) * 1000.0, 3)
        m_all["fps"] = round(len(all_samples) / total_infer_sec, 2) if total_infer_sec > 0 else 0.0
        rows.append(
            flatten_metrics_row(m_all, model_name=spec.name, dataset_name="rgb_unified_test_all")
        )
        raw_metrics.append({"model_name": spec.name, "eval_set": "rgb_unified_test_all", **m_all})

    # Compute WBF ensembles using cached aligned predictions
    for ens_name, model_a, model_b, w_a, w_b in ensembles or []:
        if model_a not in cached_samples or model_b not in cached_samples:
            continue
        all_a: list[DetectionSample] = []
        all_b: list[DetectionSample] = []
        total_ens_sec = 0.0

        for src in source_items:
            samp_a, t_a = cached_samples[model_a][src]
            samp_b, t_b = cached_samples[model_b][src]
            all_a.extend(samp_a)
            all_b.extend(samp_b)
            comb_t = t_a + t_b
            total_ens_sec += comb_t

            split_label = f"{src}_test"
            m = evaluate_wbf_ensemble(
                [samp_a, samp_b],
                weights=[w_a, w_b],
                wbf_iou_thr=wbf_iou_thr,
                conf_threshold=conf_threshold,
                eval_iou_threshold=iou_threshold,
                combined_time_sec=comb_t,
            )
            m["split"] = split_label
            m["imgsz"] = "ensemble"
            m["weights"] = f"{model_a}+{model_b}"
            rows.append(flatten_metrics_row(m, model_name=ens_name, dataset_name=split_label))
            raw_metrics.append({"model_name": ens_name, "eval_set": split_label, **m})

        m_all = evaluate_wbf_ensemble(
            [all_a, all_b],
            weights=[w_a, w_b],
            wbf_iou_thr=wbf_iou_thr,
            conf_threshold=conf_threshold,
            eval_iou_threshold=iou_threshold,
            combined_time_sec=total_ens_sec,
        )
        m_all["split"] = "rgb_unified_test_all"
        m_all["imgsz"] = "ensemble"
        m_all["weights"] = f"{model_a}+{model_b}"
        rows.append(
            flatten_metrics_row(m_all, model_name=ens_name, dataset_name="rgb_unified_test_all")
        )
        raw_metrics.append({"model_name": ens_name, "eval_set": "rgb_unified_test_all", **m_all})

    save_evaluation_results(
        rows=rows,
        output_csv=output_csv,
        raw_metrics=raw_metrics,
        output_json=output_json,
    )
    if figure_png is not None:
        edge_rows: list[dict[str, Any]] | None = None
        edge_csv = output_csv.parent / "exp2_edge_rtx5050_benchmark.csv"
        if edge_csv.exists():
            with edge_csv.open("r", encoding="utf-8") as fh:
                edge_rows = list(csv.DictReader(fh))
        plot_exp2_comparison(rows=rows, output_path=figure_png, edge_rows=edge_rows)
    return rows


def _eval_sahi_mode(
    *,
    mode_name: str,
    dataset_label: str,
    items: list[tuple[Path, Path, str, int, int, str]],
    mode: str,
    adapter: UltralyticsDetectorAdapter,
    imgsz: int = 1280,
    slice_size: int = 640,
    overlap_ratio: float = 0.20,
    keyframe_interval: int = 5,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    batch_size: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one inference strategy (full_frame | sahi_full | sahi_adaptive) sequentially."""
    samples: list[DetectionSample] = []
    infer_time = 0.0
    total_passes = 0

    sahi = (
        SAHIDetector(
            adapter,
            slice_size=slice_size,
            overlap_ratio=overlap_ratio,
            include_full_frame=True,
            full_frame_imgsz=imgsz,
            merge_method="nmm",
            merge_iou=0.50,
            conf_threshold=0.001,
            batch_size=batch_size,
        )
        if mode == "sahi_full"
        else None
    )
    adaptive = (
        AdaptiveSAHIDetector(
            adapter,
            keyframe_interval=keyframe_interval,
            slice_size=slice_size,
            overlap_ratio=overlap_ratio,
            roi_min_size=384,
            roi_max_size=640,
            roi_margin_scale=3.0,
            intermediate_full_frame=True,
            full_frame_imgsz=imgsz,
            merge_method="nmm",
            merge_iou=0.50,
            conf_threshold=0.001,
            batch_size=batch_size,
        )
        if mode == "sahi_adaptive"
        else None
    )

    prev_group: str | None = None
    for img_path, lbl_path, image_id, width, height, gid in items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_boxes, gt_labels = load_yolo_labels(lbl_path, width, height)

        if (
            adaptive is not None
            and prev_group is not None
            and gid != prev_group
            and (dataset_label.startswith("det_fly") or not gid.startswith("dut_"))
        ):
            # Reset sequential tracker at scene boundary
            adaptive.reset()
        prev_group = gid

        t0 = time.perf_counter()
        if mode == "full_frame":
            pred: DetectorPrediction = adapter.predict_image(rgb, imgsz=imgsz)
            passes = 1
        elif mode == "sahi_full":
            assert sahi is not None
            pred, passes = sahi.predict_image(rgb)
        elif mode == "sahi_adaptive":
            assert adaptive is not None
            pred = adaptive.predict_frame(rgb)
            passes = adaptive.stats.per_frame_passes[-1]
        else:
            raise ValueError(f"Unsupported Exp 3 mode: {mode!r}")
        infer_time += time.perf_counter() - t0
        total_passes += passes

        samples.append(
            DetectionSample(
                image_id=image_id,
                width=width,
                height=height,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred.boxes,
                pred_scores=pred.scores,
                pred_labels=pred.labels,
            )
        )

    metrics = compute_detection_metrics(
        samples=samples,
        class_names=DEFAULT_CLASS_NAMES,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    metrics["split"] = dataset_label
    metrics["imgsz"] = imgsz
    metrics["weights"] = adapter.weights_path
    metrics["eval_time_sec"] = round(infer_time, 4)
    metrics["ms_per_image"] = round((infer_time / len(samples)) * 1000.0, 3)
    metrics["fps"] = round(len(samples) / infer_time, 2) if infer_time > 0 else 0.0
    metrics["avg_passes_per_frame"] = round(total_passes / len(samples), 3)

    row = flatten_metrics_row(metrics, model_name=mode_name, dataset_name=dataset_label)
    row["mode"] = mode
    row["slice_size"] = slice_size if mode != "full_frame" else ""
    row["keyframe_k"] = keyframe_interval if mode == "sahi_adaptive" else ""
    row["avg_passes_per_frame"] = metrics["avg_passes_per_frame"]
    return row, {"mode_name": mode_name, "dataset": dataset_label, **metrics}


def run_exp3_sahi_benchmark(
    *,
    weights_1280: Path,
    weights_640: Path | None,
    manifest: Path,
    dataset_dir: Path,
    output_csv: Path,
    output_json: Path,
    figure_png: Path | None = None,
    datasets: tuple[str, ...] = ("det_fly", "dut_anti_uav"),
    slice_size: int = 640,
    overlap_ratio: float = 0.20,
    keyframe_ks: tuple[int, ...] = (3, 5, 8),
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    device: str | None = None,
    batch_size: int = 8,
    max_images: int | None = None,
) -> list[dict[str, Any]]:
    """Run Exp 3 Small Objects & Adaptive SAHI benchmark on Det-Fly 4K and DUT test."""
    df = pd.read_parquet(manifest)
    test_df = df[df["split"] == "test"].copy()

    adapter_1280 = UltralyticsDetectorAdapter(
        weights_1280, imgsz=1280, conf_threshold=0.001, device=device
    )
    adapter_640 = (
        UltralyticsDetectorAdapter(weights_640, imgsz=640, conf_threshold=0.001, device=device)
        if weights_640 is not None and weights_640.exists()
        else None
    )

    rows: list[dict[str, Any]] = []
    raw_metrics: list[dict[str, Any]] = []

    for src in datasets:
        sub = order_manifest_sequentially(test_df[test_df["source_dataset"] == src])
        if max_images is not None and max_images > 0:
            sub = sub.iloc[:max_images]
        if sub.empty:
            continue
        items = _resolve_manifest_samples(sub, dataset_dir, split="test")
        ds_label = f"{src}_test"

        configs: list[tuple[str, str, UltralyticsDetectorAdapter, int, int, int]] = []
        if adapter_640 is not None:
            configs.append(("yolo26s_640_fullframe_640", "full_frame", adapter_640, 640, slice_size, 1))
        configs.append(("yolo26s_1280_fullframe_640", "full_frame", adapter_1280, 640, slice_size, 1))
        configs.append(("yolo26s_1280_fullframe_1280", "full_frame", adapter_1280, 1280, slice_size, 1))

        sahi_adapter = adapter_640 if adapter_640 is not None else adapter_1280
        sahi_base_tag = "yolo26s_640" if adapter_640 is not None else "yolo26s_1280"
        configs.append(
            (f"{sahi_base_tag}_sahi_full_{slice_size}", "sahi_full", sahi_adapter, 640, slice_size, 1)
        )
        for k_val in keyframe_ks:
            configs.append(
                (
                    f"{sahi_base_tag}_sahi_adaptive_k{k_val}",
                    "sahi_adaptive",
                    sahi_adapter,
                    640,
                    slice_size,
                    k_val,
                )
            )

        # Also evaluate 1280-trained detector with Adaptive K=5 / Full SAHI on 4K if 640 was used
        if adapter_640 is not None and src == "det_fly":
            configs.append(
                ("yolo26s_1280_sahi_full_1024", "sahi_full", adapter_1280, 1280, 1024, 1)
            )
            configs.append(
                ("yolo26s_1280_sahi_adaptive_1024_k5", "sahi_adaptive", adapter_1280, 1280, 1024, 5)
            )

        for mode_name, mode, adp, imgsz, sl_sz, k_val in configs:
            row, raw = _eval_sahi_mode(
                mode_name=mode_name,
                dataset_label=ds_label,
                items=items,
                mode=mode,
                adapter=adp,
                imgsz=imgsz,
                slice_size=sl_sz,
                overlap_ratio=overlap_ratio,
                keyframe_interval=k_val,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                batch_size=batch_size,
            )
            rows.append(row)
            raw_metrics.append(raw)

    save_evaluation_results(
        rows=rows,
        output_csv=output_csv,
        raw_metrics=raw_metrics,
        output_json=output_json,
    )
    if figure_png is not None:
        plot_exp3_pareto(rows=rows, output_path=figure_png)
    return rows


def plot_exp2_comparison(
    rows: list[dict[str, Any]],
    output_path: Path,
    edge_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Generate publication-quality Exp 2 detector comparison & dual-hardware figure."""
    df = pd.DataFrame(rows)
    if df.empty:
        return
    sub = df[df["dataset"] == "rgb_unified_test_all"].copy()
    if sub.empty:
        sub = df.copy()

    for col in ("mAP50", "mAP50_95", "AP_small", "AP_tiny", "fps"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_edge = bool(edge_rows)
    ncols = 3 if has_edge else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5.8), dpi=220)

    # Panel A: Grouped bar chart of mAP@0.5, mAP@0.5:0.95, AP_small
    ax = axes[0]
    models = sub["model"].tolist()
    x = np.arange(len(models))
    w = 0.26
    ax.bar(x - w, sub["mAP50"].fillna(0.0), width=w, label="mAP@0.5", color="#1f77b4")
    ax.bar(x, sub["mAP50_95"].fillna(0.0), width=w, label="mAP@0.5:0.95", color="#2ca02c")
    ax.bar(x + w, sub["AP_small"].fillna(0.0), width=w, label="AP_small", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=32, ha="right", fontsize=8.2)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("Score", fontsize=10.5)
    ax.set_title("Detection Quality (rgb_unified_test_all)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel B: mAP@0.5:0.95 vs H100 FPS scatter with staggered non-overlapping annotations
    ax2 = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(models)))
    xs_b = sub["fps"].fillna(0.0).to_numpy(dtype=np.float64)
    ys_b = sub["mAP50_95"].fillna(0.0).to_numpy(dtype=np.float64)
    y_rank = {int(i): r for r, i in enumerate(np.argsort(ys_b))}

    for idx, r in enumerate(sub.itertuples(index=False)):
        fps_val = float(xs_b[idx])
        map_val = float(ys_b[idx])
        marker = "*" if "wbf" in str(r.model).lower() else "o"
        size = 180 if marker == "*" else 95
        ax2.scatter(fps_val, map_val, s=size, color=colors[idx], marker=marker, zorder=4)
        x_off = -7 if fps_val > float(np.max(xs_b)) * 0.80 else 6
        ha = "right" if x_off < 0 else "left"
        y_off = 5 if (y_rank[idx] % 2 == 0) else -11
        ax2.annotate(
            str(r.model),
            (fps_val, map_val),
            textcoords="offset points",
            xytext=(x_off, y_off),
            ha=ha,
            fontsize=7.8,
        )

    x_span = max(10.0, float(np.max(xs_b)) - float(np.min(xs_b)))
    y_span = max(0.01, float(np.max(ys_b)) - float(np.min(ys_b)))
    ax2.set_xlim(max(0.0, float(np.min(xs_b)) - x_span * 0.12), float(np.max(xs_b)) + x_span * 0.16)
    ax2.set_ylim(float(np.min(ys_b)) - y_span * 0.15, float(np.max(ys_b)) + y_span * 0.15)
    ax2.set_xlabel("Throughput on H100 (FPS)", fontsize=10.5)
    ax2.set_ylabel("mAP@0.5:0.95", fontsize=10.5)
    ax2.set_title("Accuracy vs. H100 Throughput", fontsize=11.0, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Dual-Hardware Throughput (H100 vs Edge RTX 5050 FP16)
    if has_edge:
        ax3 = axes[2]
        edge_df = pd.DataFrame(edge_rows)
        edge_df["fps_edge"] = pd.to_numeric(edge_df["fps"], errors="coerce")
        edge_map = dict(zip(edge_df["model"], edge_df["fps_edge"], strict=True))
        shared = [m for m in models if m in edge_map and pd.notna(edge_map[m])]
        h100_map = dict(zip(sub["model"], sub["fps"], strict=True))

        y_pos = np.arange(len(shared))
        h = 0.36
        ax3.barh(
            y_pos + h / 2,
            [float(h100_map[m]) for m in shared],
            height=h,
            label="H100 (Cluster C2)",
            color="#1f77b4",
        )
        ax3.barh(
            y_pos - h / 2,
            [float(edge_map[m]) for m in shared],
            height=h,
            label="RTX 5050 FP16 (Edge)",
            color="#2ca02c",
        )
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(shared, fontsize=8.5)
        ax3.invert_yaxis()
        ax3.set_xlabel("Throughput (FPS)", fontsize=10.5)
        ax3.set_title("Dual-Hardware FPS (C2 vs. Edge)", fontsize=11.0, fontweight="bold")
        ax3.grid(axis="x", linestyle="--", alpha=0.35)
        ax3.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Exp 2: SOTA Detectors, WBF Ensemble & Dual-Hardware Benchmark",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _pareto_frontier_indices(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    """Return indices of Pareto-optimal points maximizing both x (FPS) and y (AP)."""
    order = np.argsort(-xs, kind="mergesort")
    frontier: list[int] = []
    best_y = -float("inf")
    for idx in order:
        if ys[idx] >= best_y:
            frontier.append(int(idx))
            best_y = float(ys[idx])
    return sorted(frontier, key=lambda i: xs[i])


def plot_exp3_pareto(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Plot Exp 3 Pareto frontier (AP_tiny, AP_small & Recall vs FPS) on Det-Fly 4K."""
    df = pd.DataFrame(rows)
    if df.empty:
        return

    for col in ("AP_tiny", "AP_small", "drone_recall", "fps"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sub = df[df["dataset"] == "det_fly_test"].copy()
    if sub.empty:
        sub = df.copy()
    sub = sub.dropna(subset=["fps"]).reset_index(drop=True)
    if sub.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6), dpi=220)

    metrics_spec = [
        ("AP_tiny", "AP_tiny (Area < 1%)", "AP_tiny vs. FPS (Det-Fly 4K)"),
        ("AP_small", "AP_small (Area 1%–5%)", "AP_small vs. FPS (Det-Fly 4K)"),
        ("drone_recall", "Recall@Drone", "Recall@Drone vs. FPS (Det-Fly 4K)"),
    ]
    mode_styles = {
        "full_frame": ("#1f77b4", "o", 95, "Full-Frame"),
        "sahi_full": ("#d62728", "s", 105, "SAHI Full"),
        "sahi_adaptive": ("#2ca02c", "^", 120, "SAHI Adaptive (K=3,5,8)"),
    }

    for ax_idx, (ax, (metric_col, ylabel, title)) in enumerate(zip(axes, metrics_spec, strict=True)):
        valid = sub.dropna(subset=[metric_col]).reset_index(drop=True)
        if valid.empty:
            continue
        xs = valid["fps"].to_numpy(dtype=np.float64)
        ys = valid[metric_col].to_numpy(dtype=np.float64)

        seen_modes: set[str] = set()
        # Sort by y so we can alternate horizontal/vertical label offsets cleanly
        label_order = np.argsort(ys)
        y_rank = {int(idx): rank for rank, idx in enumerate(label_order)}

        for idx, r in enumerate(valid.itertuples(index=False)):
            mode = str(getattr(r, "mode", "full_frame"))
            color, marker, size, mode_label = mode_styles.get(
                mode, ("#7f7f7f", "o", 90, mode)
            )
            lbl = mode_label if (ax_idx == 0 and mode not in seen_modes) else None
            seen_modes.add(mode)
            ax.scatter(xs[idx], ys[idx], color=color, marker=marker, s=size, label=lbl, zorder=4)

            short_name = (
                str(r.model)
                .replace("yolo26s_", "")
                .replace("sahi_adaptive_", "adapt_")
                .replace("sahi_full_", "sahi_")
                .replace("fullframe_", "ff_")
            )
            x_off = -6 if xs[idx] > float(np.max(xs)) * 0.85 else 6
            ha = "right" if x_off < 0 else "left"
            y_off = 6 if (y_rank[idx] % 2 == 0) else -11
            ax.annotate(
                short_name,
                (xs[idx], ys[idx]),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha,
                fontsize=7.6,
            )

        p_idxs = _pareto_frontier_indices(xs, ys)
        if len(p_idxs) >= 2:
            ax.plot(
                xs[p_idxs],
                ys[p_idxs],
                linestyle="--",
                linewidth=1.8,
                color="#111111",
                label="Pareto Frontier" if ax_idx == 0 else None,
                zorder=3,
            )

        x_pad = (float(np.max(xs)) - float(np.min(xs))) * 0.14 + 1.0
        y_pad = (float(np.max(ys)) - float(np.min(ys))) * 0.14 + 0.01
        ax.set_xlim(max(0.0, float(np.min(xs)) - x_pad * 0.5), float(np.max(xs)) + x_pad)
        ax.set_ylim(float(np.min(ys)) - y_pad, min(1.02, float(np.max(ys)) + y_pad))
        ax.set_xlabel("Throughput on H100 (FPS)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(handles),
            frameon=True,
            fontsize=9.0,
            bbox_to_anchor=(0.5, 0.96),
        )

    fig.suptitle(
        "Exp 3: Small-Object Detection & Adaptive SAHI Pareto Trade-off",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_edge_latency_benchmark(
    *,
    specs: list[tuple[str, str, int]],
    output_csv: Path,
    warmup: int = 10,
    iters: int = 50,
    half: bool = True,
    device: str | int = 0,
) -> list[dict[str, Any]]:
    """Measure local Edge GPU (RTX 5050) FP16 batch=1 latency/FPS on synthetic frames."""
    import torch

    rows: list[dict[str, Any]] = []
    hw = collect_hardware_metadata()
    gpu_name = hw["gpus"][0]["name"] if hw.get("gpus") else "CPU"

    for name, weights_str, imgsz in specs:
        model = load_ultralytics_model(weights_str)
        img = np.random.randint(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)
        pil_img = Image.fromarray(img)

        for _ in range(warmup):
            model.predict(
                source=pil_img,
                imgsz=imgsz,
                half=half,
                device=device,
                verbose=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            model.predict(
                source=pil_img,
                imgsz=imgsz,
                half=half,
                device=device,
                verbose=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        ms_per_img = (elapsed / iters) * 1000.0
        fps = iters / elapsed if elapsed > 0 else 0.0

        rows.append(
            {
                "model": name,
                "weights": weights_str,
                "imgsz": imgsz,
                "precision": "FP16" if half else "FP32",
                "hardware": gpu_name,
                "iters": iters,
                "ms_per_image": round(ms_per_img, 3),
                "fps": round(fps, 2),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 2 & Exp 3 Counter-UAS runners.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rf = sub.add_parser("train-rfdetr", help="Train RF-DETR transformer detector")
    p_rf.add_argument("--data-dir", type=Path, required=True)
    p_rf.add_argument("--output", type=Path, required=True)
    p_rf.add_argument("--variant", type=str, default="small")
    p_rf.add_argument("--resolution", type=int, default=512)
    p_rf.add_argument("--pretrain-weights", type=Path, default=None)
    p_rf.add_argument("--epochs", type=int, default=30)
    p_rf.add_argument("--patience", type=int, default=10)
    p_rf.add_argument("--batch-size", type=int, default=16)
    p_rf.add_argument("--grad-accum-steps", type=int, default=2)
    p_rf.add_argument("--lr", type=float, default=1e-4)
    p_rf.add_argument("--lr-encoder", type=float, default=1.5e-4)
    p_rf.add_argument("--workers", type=int, default=6)
    p_rf.add_argument("--seed", type=int, default=42)
    p_rf.add_argument("--devices", type=str, default="auto")

    p_e2 = sub.add_parser("exp2-eval", help="Evaluate all Exp 2 detectors and WBF ensembles")
    p_e2.add_argument("--model-spec", action="append", required=True, help="name:family:weights:imgsz[:batch]")
    p_e2.add_argument("--ensemble", action="append", default=[], help="ens_name:model_a:model_b:w_a:w_b")
    p_e2.add_argument("--manifest", type=Path, required=True)
    p_e2.add_argument("--dataset-dir", type=Path, required=True)
    p_e2.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp2_detector_benchmark.csv"))
    p_e2.add_argument("--output-json", type=Path, default=Path("experiments/results/exp2_detector_benchmark.json"))
    p_e2.add_argument("--figure-png", type=Path, default=Path("experiments/figures/exp2_detector_comparison.png"))
    p_e2.add_argument("--conf", type=float, default=0.25)
    p_e2.add_argument("--iou", type=float, default=0.50)
    p_e2.add_argument("--wbf-iou", type=float, default=0.55)
    p_e2.add_argument("--device", type=str, default=None)
    p_e2.add_argument("--cache-dir", type=Path, default=None)
    p_e2.add_argument("--max-images-per-source", type=int, default=None)

    p_e3 = sub.add_parser("exp3-sahi", help="Run Exp 3 Small Objects & Adaptive SAHI benchmark")
    p_e3.add_argument("--weights-1280", type=Path, required=True)
    p_e3.add_argument("--weights-640", type=Path, default=None)
    p_e3.add_argument("--manifest", type=Path, required=True)
    p_e3.add_argument("--dataset-dir", type=Path, required=True)
    p_e3.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp3_sahi_benchmark.csv"))
    p_e3.add_argument("--output-json", type=Path, default=Path("experiments/results/exp3_sahi_benchmark.json"))
    p_e3.add_argument("--figure-png", type=Path, default=Path("experiments/figures/exp3_sahi_pareto.png"))
    p_e3.add_argument("--datasets", nargs="+", default=["det_fly", "dut_anti_uav"])
    p_e3.add_argument("--slice-size", type=int, default=640)
    p_e3.add_argument("--overlap", type=float, default=0.20)
    p_e3.add_argument("--keyframe-ks", nargs="+", type=int, default=[3, 5, 8])
    p_e3.add_argument("--batch-size", type=int, default=8)
    p_e3.add_argument("--conf", type=float, default=0.25)
    p_e3.add_argument("--iou", type=float, default=0.50)
    p_e3.add_argument("--device", type=str, default=None)
    p_e3.add_argument("--max-images", type=int, default=None)

    p_edge = sub.add_parser("bench-edge", help="Benchmark local Edge GPU FP16 latency/FPS")
    p_edge.add_argument("--spec", action="append", required=True, help="name:weights:imgsz")
    p_edge.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp2_edge_rtx5050_benchmark.csv"))
    p_edge.add_argument("--warmup", type=int, default=10)
    p_edge.add_argument("--iters", type=int, default=50)
    p_edge.add_argument("--device", type=str, default="0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "train-rfdetr":
        devices: int | str = int(args.devices) if args.devices.isdigit() else args.devices
        res = train_rfdetr_detector(
            data_dir=args.data_dir,
            output_dir=args.output,
            variant=args.variant,
            resolution=args.resolution,
            pretrain_weights=args.pretrain_weights,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            lr_encoder=args.lr_encoder,
            num_workers=args.workers,
            seed=args.seed,
            devices=devices,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "exp2-eval":
        specs = [parse_model_spec(s) for s in args.model_spec]
        ensembles: list[tuple[str, str, str, float, float]] = []
        for raw_ens in args.ensemble:
            p = raw_ens.split(":")
            if len(p) != 5:
                raise ValueError(f"Invalid ensemble spec {raw_ens!r}; expected name:a:b:wa:wb")
            ensembles.append((p[0], p[1], p[2], float(p[3]), float(p[4])))
        rows = run_exp2_benchmark(
            models=specs,
            manifest=args.manifest,
            dataset_dir=args.dataset_dir,
            output_csv=args.output_csv,
            output_json=args.output_json,
            figure_png=args.figure_png,
            ensembles=ensembles,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            wbf_iou_thr=args.wbf_iou,
            device=args.device,
            cache_dir=args.cache_dir,
            max_images_per_source=args.max_images_per_source,
        )
        print(json.dumps(rows, indent=2))
    elif args.command == "exp3-sahi":
        rows = run_exp3_sahi_benchmark(
            weights_1280=args.weights_1280,
            weights_640=args.weights_640,
            manifest=args.manifest,
            dataset_dir=args.dataset_dir,
            output_csv=args.output_csv,
            output_json=args.output_json,
            figure_png=args.figure_png,
            datasets=tuple(args.datasets),
            slice_size=args.slice_size,
            overlap_ratio=args.overlap,
            keyframe_ks=tuple(args.keyframe_ks),
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            device=args.device,
            batch_size=args.batch_size,
            max_images=args.max_images,
        )
        print(json.dumps(rows, indent=2))
    elif args.command == "bench-edge":
        edge_specs: list[tuple[str, str, int]] = []
        for raw in args.spec:
            name, w_str, sz_str = raw.split(":")
            edge_specs.append((name, w_str, int(sz_str)))
        dev: str | int = int(args.device) if args.device.isdigit() else args.device
        rows = run_edge_latency_benchmark(
            specs=edge_specs,
            output_csv=args.output_csv,
            warmup=args.warmup,
            iters=args.iters,
            device=dev,
        )
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
