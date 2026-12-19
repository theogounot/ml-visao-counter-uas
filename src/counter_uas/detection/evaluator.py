"""Stratified object detection evaluation and confusion matrix reporting for Counter-UAS."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_CLASS_NAMES: dict[int, str] = {0: "drone", 1: "bird"}
DEFAULT_AREA_BUCKETS: dict[str, tuple[float, float]] = {
    "all": (0.0, float("inf")),
    "tiny": (0.0, 0.01),
    "small": (0.01, 0.05),
    "medium": (0.05, float("inf")),
}
COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class DetectionSample:
    """Ground-truth and predicted detections for a single image in pixel xyxy format."""

    image_id: str
    width: int
    height: int
    gt_boxes: np.ndarray  # (N, 4) float32/float64 xyxy
    gt_labels: np.ndarray  # (N,) int64
    pred_boxes: np.ndarray  # (M, 4) float32/float64 xyxy
    pred_scores: np.ndarray  # (M,) float64
    pred_labels: np.ndarray  # (M,) int64

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid image dimensions ({self.width}, {self.height}) for {self.image_id}")


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0.0, inter / union, 0.0)


def compute_area_ratios(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Compute normalized bbox area ratios relative to image area."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float64)
    img_area = float(width * height)
    b = np.asarray(boxes, dtype=np.float64)
    box_areas = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return box_areas / img_area


def _compute_ap_101(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float | None:
    """Compute COCO-style 101-point interpolated Average Precision."""
    if num_gt <= 0:
        return None
    if len(tp) == 0:
        return 0.0

    tp_cum = np.cumsum(tp, dtype=np.float64)
    fp_cum = np.cumsum(fp, dtype=np.float64)
    recalls = tp_cum / float(num_gt)
    denom = tp_cum + fp_cum
    precisions = np.where(denom > 0.0, tp_cum / denom, 0.0)

    # Monotonic precision envelope (right-to-left cumulative max)
    for i in range(len(precisions) - 2, -1, -1):
        if precisions[i] < precisions[i + 1]:
            precisions[i] = precisions[i + 1]

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    interpolated = np.zeros_like(recall_thresholds)
    for idx, r_thr in enumerate(recall_thresholds):
        mask = recalls >= r_thr
        if np.any(mask):
            interpolated[idx] = np.max(precisions[mask])
    return float(np.mean(interpolated))


def _evaluate_class_bucket_ap(
    samples: list[DetectionSample],
    class_id: int,
    area_range: tuple[float, float],
    iou_thresholds: tuple[float, ...],
) -> tuple[float | None, dict[float, float | None], int]:
    """Compute COCO AP across IoU thresholds for a single class and area-ratio bucket."""
    min_ratio, max_ratio = area_range

    # Precompute per-image GT data, area ratios, and IoU matrices for this class
    per_image_data: list[dict[str, Any]] = []
    pred_records: list[tuple[float, int, int]] = []  # (score, img_idx, pred_local_idx)
    num_valid_gt = 0

    for img_idx, sample in enumerate(samples):
        gt_mask = sample.gt_labels == class_id
        gt_boxes = np.asarray(sample.gt_boxes[gt_mask], dtype=np.float64)
        gt_ratios = compute_area_ratios(gt_boxes, sample.width, sample.height)
        gt_in_bucket = (gt_ratios >= min_ratio) & (gt_ratios < max_ratio)
        num_valid_gt += int(np.sum(gt_in_bucket))

        pred_mask = sample.pred_labels == class_id
        pred_boxes = np.asarray(sample.pred_boxes[pred_mask], dtype=np.float64)
        pred_scores = np.asarray(sample.pred_scores[pred_mask], dtype=np.float64)
        pred_ratios = compute_area_ratios(pred_boxes, sample.width, sample.height)
        pred_in_bucket = (pred_ratios >= min_ratio) & (pred_ratios < max_ratio)

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        per_image_data.append(
            {
                "gt_in_bucket": gt_in_bucket,
                "pred_in_bucket": pred_in_bucket,
                "iou_mat": iou_mat,
                "num_gt": len(gt_boxes),
            }
        )
        for local_idx, score in enumerate(pred_scores):
            pred_records.append((float(score), img_idx, local_idx))

    if num_valid_gt == 0:
        return None, {thr: None for thr in iou_thresholds}, 0

    # Sort all predictions globally by descending confidence
    pred_records.sort(key=lambda x: x[0], reverse=True)

    ap_by_iou: dict[float, float | None] = {}
    for iou_thr in iou_thresholds:
        gt_matched = [np.zeros(d["num_gt"], dtype=bool) for d in per_image_data]
        tp_list: list[float] = []
        fp_list: list[float] = []

        for _, img_idx, pred_idx in pred_records:
            d = per_image_data[img_idx]
            num_gt = d["num_gt"]
            gt_in_bucket = d["gt_in_bucket"]
            matched = gt_matched[img_idx]

            best_valid_gt = -1
            best_valid_iou = iou_thr
            best_ignore_gt = -1
            best_ignore_iou = iou_thr

            if num_gt > 0:
                ious = d["iou_mat"][pred_idx]
                for gt_idx in range(num_gt):
                    if matched[gt_idx]:
                        continue
                    iou_val = float(ious[gt_idx])
                    if gt_in_bucket[gt_idx]:
                        if iou_val >= best_valid_iou:
                            best_valid_iou = iou_val
                            best_valid_gt = gt_idx
                    else:
                        if iou_val >= best_ignore_iou:
                            best_ignore_iou = iou_val
                            best_ignore_gt = gt_idx

            if best_valid_gt >= 0:
                matched[best_valid_gt] = True
                tp_list.append(1.0)
                fp_list.append(0.0)
            elif best_ignore_gt >= 0:
                # Matched an out-of-bucket GT -> ignored in this stratified bucket
                matched[best_ignore_gt] = True
            elif d["pred_in_bucket"][pred_idx]:
                tp_list.append(0.0)
                fp_list.append(1.0)

        ap_val = _compute_ap_101(
            np.asarray(tp_list, dtype=np.float64),
            np.asarray(fp_list, dtype=np.float64),
            num_valid_gt,
        )
        ap_by_iou[iou_thr] = ap_val

    valid_aps = [v for v in ap_by_iou.values() if v is not None]
    mean_ap = float(np.mean(valid_aps)) if valid_aps else None
    return mean_ap, ap_by_iou, num_valid_gt


def compute_confusion_matrix(
    samples: list[DetectionSample],
    class_ids: list[int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Compute detection confusion matrix of shape (K+1, K+1).

    Rows correspond to true labels (class_ids..., background).
    Columns correspond to predicted labels (class_ids..., background).
    """
    num_classes = len(class_ids)
    bg_idx = num_classes
    id_to_idx = {cid: idx for idx, cid in enumerate(class_ids)}
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    for sample in samples:
        gt_boxes = np.asarray(sample.gt_boxes, dtype=np.float64)
        gt_labels = np.asarray(sample.gt_labels, dtype=np.int64)

        pred_mask = np.asarray(sample.pred_scores, dtype=np.float64) >= conf_threshold
        pred_boxes = np.asarray(sample.pred_boxes[pred_mask], dtype=np.float64)
        pred_scores = np.asarray(sample.pred_scores[pred_mask], dtype=np.float64)
        pred_labels = np.asarray(sample.pred_labels[pred_mask], dtype=np.int64)

        order = np.argsort(-pred_scores, kind="mergesort")
        pred_boxes = pred_boxes[order]
        pred_labels = pred_labels[order]

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)

        for p_idx in range(len(pred_boxes)):
            p_cls = int(pred_labels[p_idx])
            if p_cls not in id_to_idx:
                continue
            p_col = id_to_idx[p_cls]

            best_gt = -1
            best_iou = iou_threshold
            for g_idx in range(len(gt_boxes)):
                if gt_matched[g_idx]:
                    continue
                iou_val = float(iou_mat[p_idx, g_idx])
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_gt = g_idx

            if best_gt >= 0:
                g_cls = int(gt_labels[best_gt])
                if g_cls in id_to_idx:
                    gt_matched[best_gt] = True
                    cm[id_to_idx[g_cls], p_col] += 1
                else:
                    cm[bg_idx, p_col] += 1
            else:
                cm[bg_idx, p_col] += 1

        for g_idx in range(len(gt_boxes)):
            if not gt_matched[g_idx]:
                g_cls = int(gt_labels[g_idx])
                if g_cls in id_to_idx:
                    cm[id_to_idx[g_cls], bg_idx] += 1

    return cm


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_detection_metrics(
    samples: list[DetectionSample],
    class_names: dict[int, str] | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    area_buckets: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute overall, per-class, and size-stratified detection metrics."""
    cls_map = dict(class_names or DEFAULT_CLASS_NAMES)
    buckets = dict(area_buckets or DEFAULT_AREA_BUCKETS)
    class_ids = sorted(cls_map.keys())

    stratified: dict[str, dict[str, Any]] = {}
    for bucket_name, area_range in buckets.items():
        per_class_ap50: dict[str, float | None] = {}
        per_class_ap50_95: dict[str, float | None] = {}
        gt_counts: dict[str, int] = {}

        for cid in class_ids:
            cname = cls_map[cid]
            mean_ap, ap_by_iou, num_gt = _evaluate_class_bucket_ap(
                samples=samples,
                class_id=cid,
                area_range=area_range,
                iou_thresholds=COCO_IOU_THRESHOLDS,
            )
            per_class_ap50_95[cname] = mean_ap
            per_class_ap50[cname] = ap_by_iou[0.50]
            gt_counts[cname] = num_gt

        valid_50 = [v for v in per_class_ap50.values() if v is not None]
        valid_50_95 = [v for v in per_class_ap50_95.values() if v is not None]
        stratified[bucket_name] = {
            "mAP50": float(np.mean(valid_50)) if valid_50 else None,
            "mAP50_95": float(np.mean(valid_50_95)) if valid_50_95 else None,
            "per_class_AP50": per_class_ap50,
            "per_class_AP50_95": per_class_ap50_95,
            "gt_counts": gt_counts,
            "total_gt": int(sum(gt_counts.values())),
        }

    # Operating-point confusion matrix and P/R/F1
    cm = compute_confusion_matrix(
        samples=samples,
        class_ids=class_ids,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    labels_with_bg = [cls_map[cid] for cid in class_ids] + ["background"]

    per_class_op: dict[str, dict[str, Any]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for idx, cid in enumerate(class_ids):
        cname = cls_map[cid]
        tp = int(cm[idx, idx])
        fp = int(np.sum(cm[:, idx]) - tp)
        fn = int(np.sum(cm[idx, :]) - tp)
        support = int(np.sum(cm[idx, :]))

        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * prec * rec, prec + rec)

        per_class_op[cname] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "AP50": stratified["all"]["per_class_AP50"][cname],
            "AP50_95": stratified["all"]["per_class_AP50_95"][cname],
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    overall_prec = _safe_div(total_tp, total_tp + total_fp)
    overall_rec = _safe_div(total_tp, total_tp + total_fn)
    overall_f1 = _safe_div(2.0 * overall_prec * overall_rec, overall_prec + overall_rec)

    # Background false alarms (predicting a foreground object when GT is background or unmatched)
    bg_row = len(class_ids)
    bg_fp_total = int(np.sum(cm[bg_row, :bg_row]))
    num_images = len(samples)

    summary = {
        "num_images": num_images,
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "mAP50": stratified["all"]["mAP50"],
        "mAP50_95": stratified["all"]["mAP50_95"],
        "AP_tiny": stratified.get("tiny", {}).get("mAP50_95"),
        "AP50_tiny": stratified.get("tiny", {}).get("mAP50"),
        "AP_small": stratified.get("small", {}).get("mAP50_95"),
        "AP50_small": stratified.get("small", {}).get("mAP50"),
        "AP_medium": stratified.get("medium", {}).get("mAP50_95"),
        "AP50_medium": stratified.get("medium", {}).get("mAP50"),
        "precision": overall_prec,
        "recall": overall_rec,
        "f1": overall_f1,
        "far_per_image": _safe_div(bg_fp_total, num_images),
        "per_class": per_class_op,
        "stratified": stratified,
        "confusion_matrix": {
            "labels": labels_with_bg,
            "matrix": cm.tolist(),
        },
    }
    return summary


def load_yolo_labels(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Load YOLO normalized labels (cls xc yc w h) into pixel xyxy boxes and class IDs."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    boxes: list[list[float]] = []
    labels: list[int] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = (float(v) for v in parts[1:5])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(cls_id)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _image_to_label_path(image_path: Path) -> Path:
    """Resolve YOLO label .txt path from an image path."""
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def resolve_yolo_split(data_yaml: Path, split: str = "test") -> tuple[list[Path], dict[int, str]]:
    """Resolve image paths and class names for a split defined in an Ultralytics data.yaml."""
    with data_yaml.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    raw_names = cfg.get("names", DEFAULT_CLASS_NAMES)
    if isinstance(raw_names, list):
        class_names = {i: str(name) for i, name in enumerate(raw_names)}
    else:
        class_names = {int(k): str(v) for k, v in raw_names.items()}

    if split not in cfg or cfg[split] is None:
        raise ValueError(f"Split '{split}' not defined in {data_yaml}")

    root = Path(cfg["path"]) if cfg.get("path") else data_yaml.parent
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()

    entries = cfg[split]
    if isinstance(entries, (str, Path)):
        entries = [entries]

    images: list[Path] = []
    for entry in entries:
        p = Path(entry)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            images.extend(
                sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
            )
        elif p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                img_p = Path(line)
                if not img_p.is_absolute():
                    img_p = p.parent / img_p
                images.append(img_p)
        elif p.is_file():
            images.append(p)
        else:
            raise FileNotFoundError(f"Split path not found: {p}")

    return images, class_names


def load_ultralytics_model(weights_path: str | Path) -> Any:
    """Instantiate an Ultralytics YOLO or RT-DETR model from checkpoint path/name."""
    weights_str = str(weights_path)
    lower_name = Path(weights_str).name.lower()
    if "rtdetr" in lower_name:
        from ultralytics import RTDETR

        return RTDETR(weights_str)
    from ultralytics import YOLO

    return YOLO(weights_str)


def evaluate_ultralytics_model(
    weights_path: str | Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 1280,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    eval_conf_min: float = 0.001,
    max_det: int = 300,
    batch: int = 16,
    device: str | int | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Run Ultralytics model inference on a dataset split and compute stratified metrics."""
    image_paths, class_names = resolve_yolo_split(data_yaml, split=split)
    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise ValueError(f"No images found for split '{split}' in {data_yaml}")

    model = load_ultralytics_model(weights_path)

    samples: list[DetectionSample] = []
    infer_start = time.perf_counter()

    # Batch inference to keep memory bounded and measure end-to-end throughput
    for start in range(0, len(image_paths), batch):
        chunk = image_paths[start : start + batch]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=eval_conf_min,
            iou=0.70,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for img_path, res in zip(chunk, results, strict=True):
            with Image.open(img_path) as im:
                width, height = im.size
            gt_boxes, gt_labels = load_yolo_labels(_image_to_label_path(img_path), width, height)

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
                    image_id=str(img_path),
                    width=width,
                    height=height,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    pred_boxes=pred_boxes,
                    pred_scores=pred_scores,
                    pred_labels=pred_labels,
                )
            )

    elapsed_sec = time.perf_counter() - infer_start
    metrics = compute_detection_metrics(
        samples=samples,
        class_names=class_names,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    metrics["split"] = split
    metrics["imgsz"] = imgsz
    metrics["weights"] = str(weights_path)
    metrics["data_yaml"] = str(data_yaml)
    metrics["eval_time_sec"] = round(elapsed_sec, 4)
    metrics["ms_per_image"] = round((elapsed_sec / len(samples)) * 1000.0, 3)
    metrics["fps"] = round(len(samples) / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
    return metrics


def flatten_metrics_row(
    metrics: dict[str, Any],
    model_name: str | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Flatten evaluation summary into a single CSV-ready row."""
    per_class = metrics.get("per_class", {})
    drone = per_class.get("drone", {})
    bird = per_class.get("bird", {})
    stratified = metrics.get("stratified", {})

    def _fmt(val: float | None) -> float | str:
        return "" if val is None else round(float(val), 6)

    return {
        "model": model_name or metrics.get("weights", ""),
        "dataset": dataset_name or metrics.get("data_yaml", ""),
        "split": metrics.get("split", ""),
        "imgsz": metrics.get("imgsz", ""),
        "num_images": metrics.get("num_images", 0),
        "mAP50": _fmt(metrics.get("mAP50")),
        "mAP50_95": _fmt(metrics.get("mAP50_95")),
        "AP_tiny": _fmt(metrics.get("AP_tiny")),
        "AP50_tiny": _fmt(metrics.get("AP50_tiny")),
        "AP_small": _fmt(metrics.get("AP_small")),
        "AP50_small": _fmt(metrics.get("AP50_small")),
        "AP_medium": _fmt(metrics.get("AP_medium")),
        "AP50_medium": _fmt(metrics.get("AP50_medium")),
        "precision": _fmt(metrics.get("precision")),
        "recall": _fmt(metrics.get("recall")),
        "f1": _fmt(metrics.get("f1")),
        "far_per_image": _fmt(metrics.get("far_per_image")),
        "drone_AP50": _fmt(drone.get("AP50")),
        "drone_AP50_95": _fmt(drone.get("AP50_95")),
        "drone_precision": _fmt(drone.get("precision")),
        "drone_recall": _fmt(drone.get("recall")),
        "drone_f1": _fmt(drone.get("f1")),
        "bird_AP50": _fmt(bird.get("AP50")),
        "bird_AP50_95": _fmt(bird.get("AP50_95")),
        "bird_precision": _fmt(bird.get("precision")),
        "bird_recall": _fmt(bird.get("recall")),
        "bird_f1": _fmt(bird.get("f1")),
        "gt_tiny": stratified.get("tiny", {}).get("total_gt", 0),
        "gt_small": stratified.get("small", {}).get("total_gt", 0),
        "gt_medium": stratified.get("medium", {}).get("total_gt", 0),
        "ms_per_image": metrics.get("ms_per_image", ""),
        "fps": metrics.get("fps", ""),
    }


def save_evaluation_results(
    rows: list[dict[str, Any]],
    output_csv: Path,
    raw_metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
    output_json: Path | None = None,
    append: bool = False,
) -> None:
    """Save flattened CSV rows and optional full JSON evaluation metrics."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        existing_rows: list[dict[str, Any]] = []
        if append and output_csv.exists():
            with output_csv.open("r", encoding="utf-8", newline="") as fh:
                existing_rows = list(csv.DictReader(fh))
        all_rows = existing_rows + rows
        fieldnames = list(all_rows[0].keys())
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    if output_json is not None and raw_metrics is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload: Any = raw_metrics
        if append and output_json.exists():
            prev = json.loads(output_json.read_text(encoding="utf-8"))
            prev_list = prev if isinstance(prev, list) else [prev]
            new_list = raw_metrics if isinstance(raw_metrics, list) else [raw_metrics]
            payload = prev_list + new_list
        with output_json.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


def plot_confusion_matrix(
    confusion_matrix: np.ndarray | list[list[int]],
    labels: list[str],
    output_path: Path,
    title: str = "Counter-UAS Confusion Matrix",
) -> None:
    """Plot and save a normalized + count-annotated confusion matrix figure."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Rate")

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            rate = cm_norm[i, j]
            color = "white" if rate > 0.55 else "black"
            ax.text(j, i, f"{val}\n({rate:.1%})", ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stratified Counter-UAS detector evaluation.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--data", type=Path, required=True, help="Path to Ultralytics data.yaml")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for inference")
    parser.add_argument("--conf", type=float, default=0.25, help="Operating confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="Operating IoU threshold")
    parser.add_argument("--device", type=str, default=None, help="Torch/Ultralytics device")
    parser.add_argument("--model-name", type=str, default=None, help="Display name for CSV output")
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset label for CSV output")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument("--confusion-png", type=Path, default=None, help="Optional confusion matrix PNG")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on evaluated images")
    parser.add_argument("--append", action="store_true", help="Append row to existing CSV/JSON")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    metrics = evaluate_ultralytics_model(
        weights_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        batch=args.batch,
        device=args.device,
        max_images=args.max_images,
    )
    row = flatten_metrics_row(metrics, model_name=args.model_name, dataset_name=args.dataset_name)
    save_evaluation_results(
        rows=[row],
        output_csv=args.output_csv,
        raw_metrics=metrics,
        output_json=args.output_json,
        append=args.append,
    )
    if args.confusion_png is not None:
        cm_data = metrics["confusion_matrix"]
        plot_confusion_matrix(
            confusion_matrix=cm_data["matrix"],
            labels=cm_data["labels"],
            output_path=args.confusion_png,
            title=f"Confusion Matrix ({args.model_name or args.weights.stem} - {args.dataset_name or args.split})",
        )


if __name__ == "__main__":
    main()
