"""Weighted Boxes Fusion (WBF) ensemble combining heterogeneous object detectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ensemble_boxes import weighted_boxes_fusion

from counter_uas.detection.evaluator import DetectionSample, compute_detection_metrics
from counter_uas.detection.sahi_adaptive import DetectorPrediction


def fuse_predictions_wbf(
    model_predictions: Sequence[DetectorPrediction],
    *,
    image_width: int,
    image_height: int,
    weights: Sequence[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
) -> DetectorPrediction:
    """Fuse predictions from multiple detectors on the same image using WBF.

    Coordinates are normalized to [0, 1] relative to (image_width, image_height),
    passed to ``ensemble_boxes.weighted_boxes_fusion``, and converted back to pixel xyxy.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size ({image_width}, {image_height})")
    if not model_predictions:
        return DetectorPrediction.empty()

    n_models = len(model_predictions)
    if weights is None:
        model_weights = [1.0] * n_models
    else:
        if len(weights) != n_models:
            raise ValueError(f"Expected {n_models} weights, got {len(weights)}")
        model_weights = [float(w) for w in weights]

    boxes_list: list[list[list[float]]] = []
    scores_list: list[list[float]] = []
    labels_list: list[list[int]] = []

    w_f = float(image_width)
    h_f = float(image_height)

    for pred in model_predictions:
        if len(pred) == 0:
            boxes_list.append([])
            scores_list.append([])
            labels_list.append([])
            continue

        norm_boxes = pred.boxes.copy()
        norm_boxes[:, [0, 2]] = np.clip(norm_boxes[:, [0, 2]] / w_f, 0.0, 1.0)
        norm_boxes[:, [1, 3]] = np.clip(norm_boxes[:, [1, 3]] / h_f, 0.0, 1.0)

        valid = (
            (norm_boxes[:, 2] > norm_boxes[:, 0])
            & (norm_boxes[:, 3] > norm_boxes[:, 1])
            & (pred.scores >= skip_box_thr)
        )
        boxes_list.append(norm_boxes[valid].tolist())
        scores_list.append(pred.scores[valid].tolist())
        labels_list.append(pred.labels[valid].astype(int).tolist())

    if all(len(b) == 0 for b in boxes_list):
        return DetectorPrediction.empty()

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=model_weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
    )

    if len(fused_boxes) == 0:
        return DetectorPrediction.empty()

    out_boxes = np.asarray(fused_boxes, dtype=np.float64).reshape(-1, 4)
    out_boxes[:, [0, 2]] *= w_f
    out_boxes[:, [1, 3]] *= h_f

    return DetectorPrediction(
        boxes=out_boxes,
        scores=np.asarray(fused_scores, dtype=np.float64),
        labels=np.asarray(np.rint(fused_labels), dtype=np.int64),
    )


def build_wbf_samples(
    samples_by_model: Sequence[Sequence[DetectionSample]],
    *,
    weights: Sequence[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
) -> list[DetectionSample]:
    """Combine aligned per-model ``DetectionSample`` lists into fused WBF samples."""
    if not samples_by_model:
        return []
    n_images = len(samples_by_model[0])
    for idx, model_samples in enumerate(samples_by_model[1:], start=1):
        if len(model_samples) != n_images:
            raise ValueError(
                f"Model {idx} has {len(model_samples)} samples, expected {n_images}"
            )

    fused_samples: list[DetectionSample] = []
    for img_idx in range(n_images):
        ref = samples_by_model[0][img_idx]
        preds: list[DetectorPrediction] = []
        for model_samples in samples_by_model:
            cur = model_samples[img_idx]
            if cur.image_id != ref.image_id:
                raise ValueError(
                    f"Image ID mismatch at index {img_idx}: {cur.image_id} != {ref.image_id}"
                )
            preds.append(
                DetectorPrediction(
                    boxes=cur.pred_boxes,
                    scores=cur.pred_scores,
                    labels=cur.pred_labels,
                )
            )
        fused = fuse_predictions_wbf(
            preds,
            image_width=ref.width,
            image_height=ref.height,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type=conf_type,
        )
        fused_samples.append(
            DetectionSample(
                image_id=ref.image_id,
                width=ref.width,
                height=ref.height,
                gt_boxes=ref.gt_boxes,
                gt_labels=ref.gt_labels,
                pred_boxes=fused.boxes,
                pred_scores=fused.scores,
                pred_labels=fused.labels,
            )
        )
    return fused_samples


def evaluate_wbf_ensemble(
    samples_by_model: Sequence[Sequence[DetectionSample]],
    *,
    weights: Sequence[float] | None = None,
    wbf_iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
    class_names: dict[int, str] | None = None,
    conf_threshold: float = 0.25,
    eval_iou_threshold: float = 0.50,
    combined_time_sec: float | None = None,
) -> dict[str, Any]:
    """Fuse aligned model predictions via WBF and compute full ``evaluator.py`` metrics."""
    fused_samples = build_wbf_samples(
        samples_by_model,
        weights=weights,
        iou_thr=wbf_iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
    )
    metrics = compute_detection_metrics(
        samples=fused_samples,
        class_names=class_names,
        conf_threshold=conf_threshold,
        iou_threshold=eval_iou_threshold,
    )
    if combined_time_sec is not None and len(fused_samples) > 0:
        metrics["eval_time_sec"] = round(float(combined_time_sec), 4)
        metrics["ms_per_image"] = round((float(combined_time_sec) / len(fused_samples)) * 1000.0, 3)
        metrics["fps"] = (
            round(len(fused_samples) / float(combined_time_sec), 2)
            if combined_time_sec > 0
            else 0.0
        )
    return metrics
