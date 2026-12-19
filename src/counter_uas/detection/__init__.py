"""Detection training and stratified evaluation utilities for Counter-UAS."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_AREA_BUCKETS": ("counter_uas.detection.evaluator", "DEFAULT_AREA_BUCKETS"),
    "DEFAULT_CLASS_NAMES": ("counter_uas.detection.evaluator", "DEFAULT_CLASS_NAMES"),
    "DetectionSample": ("counter_uas.detection.evaluator", "DetectionSample"),
    "compute_area_ratios": ("counter_uas.detection.evaluator", "compute_area_ratios"),
    "compute_confusion_matrix": ("counter_uas.detection.evaluator", "compute_confusion_matrix"),
    "compute_detection_metrics": ("counter_uas.detection.evaluator", "compute_detection_metrics"),
    "compute_iou_matrix": ("counter_uas.detection.evaluator", "compute_iou_matrix"),
    "evaluate_ultralytics_model": ("counter_uas.detection.evaluator", "evaluate_ultralytics_model"),
    "flatten_metrics_row": ("counter_uas.detection.evaluator", "flatten_metrics_row"),
    "load_ultralytics_model": ("counter_uas.detection.evaluator", "load_ultralytics_model"),
    "load_yolo_labels": ("counter_uas.detection.evaluator", "load_yolo_labels"),
    "plot_confusion_matrix": ("counter_uas.detection.evaluator", "plot_confusion_matrix"),
    "resolve_yolo_split": ("counter_uas.detection.evaluator", "resolve_yolo_split"),
    "save_evaluation_results": ("counter_uas.detection.evaluator", "save_evaluation_results"),
    "collect_git_metadata": ("counter_uas.detection.trainer", "collect_git_metadata"),
    "collect_hardware_metadata": ("counter_uas.detection.trainer", "collect_hardware_metadata"),
    "load_training_config": ("counter_uas.detection.trainer", "load_training_config"),
    "resolve_device": ("counter_uas.detection.trainer", "resolve_device"),
    "set_global_seed": ("counter_uas.detection.trainer", "set_global_seed"),
    "train_detector": ("counter_uas.detection.trainer", "train_detector"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
