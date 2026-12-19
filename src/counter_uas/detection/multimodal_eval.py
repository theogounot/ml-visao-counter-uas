"""Exp 4 (Drone vs. Bird & FAR) and Exp 5 (RGB vs. IR & Anti-UAV attributes) evaluation tools."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counter_uas.data.dataset_builder import build_yolo_dataset
from counter_uas.data.schema import (
    CLASS_NAMES,
    ImageRecord,
    dataframe_to_records,
    load_manifest,
)
from counter_uas.detection.evaluator import (
    DEFAULT_CLASS_NAMES,
    DetectionSample,
    compute_detection_metrics,
    compute_iou_matrix,
    evaluate_ultralytics_model,
    flatten_metrics_row,
    load_ultralytics_model,
    save_evaluation_results,
)
from counter_uas.detection.experiments import write_subset_yaml, yolo_image_path

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
PRIMARY_ANTI_UAV_ATTRS: tuple[str, ...] = ("OC", "TC", "FM", "SV", "OV", "LR", "LI")
SUB_ANTI_UAV_ATTRS: tuple[str, ...] = ("TC-EASY", "TC-MID", "TC-HARD")


# ---------------------------------------------------------------------------
# Exp 4: Symlinked ablation dataset builders
# ---------------------------------------------------------------------------


def prepare_rgb_drone_only_records(records: Sequence[ImageRecord]) -> list[ImageRecord]:
    """Keep RGB records from drone-only sources (DUT, Det-Fly, Anti-UAV), stripping bird labels."""
    allowed_sources = {"dut_anti_uav", "det_fly", "anti_uav"}
    out: list[ImageRecord] = []
    for rec in records:
        if rec.modality != "rgb" or rec.source_dataset not in allowed_sources:
            continue
        drone_boxes = [b for b in rec.boxes if b.class_id == 0]
        if len(drone_boxes) != len(rec.boxes):
            out.append(
                ImageRecord(
                    **rec.model_dump(
                        exclude={"boxes", "num_drones", "num_birds", "min_bbox_area_ratio", "size_bucket"}
                    ),
                    boxes=drone_boxes,
                )
            )
        else:
            out.append(rec)
    return out


def prepare_rgb_mendeley_raw_records(records: Sequence[ImageRecord]) -> list[ImageRecord]:
    """Keep RGB records from DUT + Det-Fly + Anti-UAV + Mendeley clean (no copy-paste)."""
    allowed_sources = {"dut_anti_uav", "det_fly", "anti_uav", "mendeley"}
    return [
        rec
        for rec in records
        if rec.modality == "rgb" and rec.source_dataset in allowed_sources
    ]


def build_exp4_ablation_datasets(
    manifests_dir: Path,
    processed_dir: Path,
    *,
    use_symlinks: bool = True,
    clean_existing: bool = False,
) -> dict[str, Path]:
    """Materialize symlinked YOLO datasets for Exp 4 without duplicating image files."""
    all_clean_path = manifests_dir / "all_clean.parquet"
    df = load_manifest(all_clean_path)
    records = dataframe_to_records(df)

    built: dict[str, Path] = {}

    drone_only_yaml = processed_dir / "rgb_drone_only" / "data.yaml"
    if clean_existing or not drone_only_yaml.exists():
        drone_only_records = prepare_rgb_drone_only_records(records)
        drone_only_yaml = build_yolo_dataset(
            drone_only_records,
            processed_dir,
            dataset_name="rgb_drone_only",
            names={0: "drone"},
            use_symlinks=use_symlinks,
            clean_existing=True,
        )
    built["rgb_drone_only"] = drone_only_yaml

    mendeley_raw_yaml = processed_dir / "rgb_mendeley_raw" / "data.yaml"
    if clean_existing or not mendeley_raw_yaml.exists():
        mendeley_raw_records = prepare_rgb_mendeley_raw_records(records)
        mendeley_raw_yaml = build_yolo_dataset(
            mendeley_raw_records,
            processed_dir,
            dataset_name="rgb_mendeley_raw",
            names=dict(CLASS_NAMES),
            use_symlinks=use_symlinks,
            clean_existing=True,
        )
    built["rgb_mendeley_raw"] = mendeley_raw_yaml

    unified_yaml = processed_dir / "rgb_unified" / "data.yaml"
    if unified_yaml.exists():
        built["rgb_unified"] = unified_yaml

    return built


# ---------------------------------------------------------------------------
# Exp 4: Video-level FAR (False Alarms per Minute) on DUT tracking videos
# ---------------------------------------------------------------------------


def parse_dut_tracking_gt(gt_path: Path, width: int, height: int) -> list[np.ndarray]:
    """Parse DUT tracking GT file (x y w h per frame) into per-frame pixel xyxy arrays."""
    lines = gt_path.read_text(encoding="utf-8").splitlines()
    per_frame: list[np.ndarray] = []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) < 4:
            per_frame.append(np.zeros((0, 4), dtype=np.float64))
            continue
        x, y, bw, bh = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
        if bw <= 0.0 or bh <= 0.0:
            per_frame.append(np.zeros((0, 4), dtype=np.float64))
            continue
        x1 = max(0.0, min(float(width), x))
        y1 = max(0.0, min(float(height), y))
        x2 = max(0.0, min(float(width), x + bw))
        y2 = max(0.0, min(float(height), y + bh))
        if x2 > x1 and y2 > y1:
            per_frame.append(np.asarray([[x1, y1, x2, y2]], dtype=np.float64))
        else:
            per_frame.append(np.zeros((0, 4), dtype=np.float64))
    return per_frame


def load_dut_tracking_sequences(
    tracking_manifest: Path,
    *,
    default_fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Load isolated DUT tracking sequences, frame paths, FPS, and GT boxes."""
    df = pd.read_parquet(tracking_manifest)
    sequences: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        root_dir = Path(str(row["root_dir"]))
        if not root_dir.exists():
            raise FileNotFoundError(f"DUT tracking sequence dir missing: {root_dir}")
        frames = sorted(
            (p for p in root_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.stem)],
        )
        gt_path_val = row.get("gt_path")
        if not gt_path_val or not Path(str(gt_path_val)).exists():
            raise FileNotFoundError(f"DUT tracking GT missing for {row['sequence_id']}: {gt_path_val}")

        width = int(row["width"])
        height = int(row["height"])
        gt_boxes_list = parse_dut_tracking_gt(Path(str(gt_path_val)), width=width, height=height)
        n_frames = min(len(frames), len(gt_boxes_list))
        frames = frames[:n_frames]
        gt_boxes_list = gt_boxes_list[:n_frames]

        attrs_raw = row.get("attributes_json")
        attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) and attrs_raw else {}
        fps = float(attrs.get("fps", default_fps)) if isinstance(attrs, dict) else float(default_fps)
        if fps <= 0.0:
            fps = float(default_fps)

        sequences.append(
            {
                "sequence_id": str(row["sequence_id"]),
                "frames": frames,
                "gt_boxes_list": gt_boxes_list,
                "width": width,
                "height": height,
                "fps": fps,
            }
        )
    return sequences


def evaluate_samples_video_far(
    video_samples: Sequence[tuple[str, float, Sequence[DetectionSample]]],
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute video-level FAR/min and detection F1 over isolated tracking sequences."""
    per_video: list[dict[str, Any]] = []
    total_frames = 0
    total_duration_sec = 0.0
    total_gt = 0
    total_tp_drone = 0
    total_fp_drone = 0
    total_fn_drone = 0
    total_drone_as_bird = 0
    total_fp_bird = 0

    for seq_id, fps, samples in video_samples:
        eff_fps = float(fps) if fps > 0 else 30.0
        n_frames = len(samples)
        dur_sec = n_frames / eff_fps
        dur_min = dur_sec / 60.0

        v_gt = 0
        v_tp = 0
        v_fp_drone = 0
        v_fn = 0
        v_drone_as_bird = 0
        v_fp_bird = 0

        for sample in samples:
            gt_boxes = np.asarray(sample.gt_boxes, dtype=np.float64)
            v_gt += len(gt_boxes)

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
                    gt_matched[best_gt] = True
                    if p_cls == 0:
                        v_tp += 1
                    elif p_cls == 1:
                        v_drone_as_bird += 1
                else:
                    if p_cls == 0:
                        v_fp_drone += 1
                    elif p_cls == 1:
                        v_fp_bird += 1

            v_fn += int(np.sum(~gt_matched))

        prec = float(v_tp / (v_tp + v_fp_drone)) if (v_tp + v_fp_drone) > 0 else 0.0
        rec = float(v_tp / v_gt) if v_gt > 0 else 0.0
        f1 = float((2.0 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        far_drone = float(v_fp_drone / dur_min) if dur_min > 0 else 0.0
        far_all = float((v_fp_drone + v_fp_bird) / dur_min) if dur_min > 0 else 0.0

        per_video.append(
            {
                "sequence_id": seq_id,
                "frames": n_frames,
                "fps": eff_fps,
                "duration_min": round(dur_min, 4),
                "gt_drones": v_gt,
                "tp_drone": v_tp,
                "fp_drone": v_fp_drone,
                "fn_drone": v_fn,
                "drone_as_bird": v_drone_as_bird,
                "fp_bird": v_fp_bird,
                "precision_drone": round(prec, 6),
                "recall_drone": round(rec, 6),
                "f1_drone": round(f1, 6),
                "far_drone_per_min": round(far_drone, 4),
                "far_all_per_min": round(far_all, 4),
            }
        )

        total_frames += n_frames
        total_duration_sec += dur_sec
        total_gt += v_gt
        total_tp_drone += v_tp
        total_fp_drone += v_fp_drone
        total_fn_drone += v_fn
        total_drone_as_bird += v_drone_as_bird
        total_fp_bird += v_fp_bird

    total_dur_min = total_duration_sec / 60.0
    o_prec = (
        float(total_tp_drone / (total_tp_drone + total_fp_drone))
        if (total_tp_drone + total_fp_drone) > 0
        else 0.0
    )
    o_rec = float(total_tp_drone / total_gt) if total_gt > 0 else 0.0
    o_f1 = float((2.0 * o_prec * o_rec) / (o_prec + o_rec)) if (o_prec + o_rec) > 0 else 0.0

    return {
        "total_videos": len(video_samples),
        "total_frames": total_frames,
        "duration_min": round(total_dur_min, 4),
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "gt_drones": total_gt,
        "tp_drone": total_tp_drone,
        "fp_drone": total_fp_drone,
        "fn_drone": total_fn_drone,
        "drone_as_bird": total_drone_as_bird,
        "fp_bird": total_fp_bird,
        "precision_drone": round(o_prec, 6),
        "recall_drone": round(o_rec, 6),
        "f1_drone": round(o_f1, 6),
        "far_drone_per_min": round(total_fp_drone / total_dur_min, 4) if total_dur_min > 0 else 0.0,
        "far_all_per_min": round((total_fp_drone + total_fp_bird) / total_dur_min, 4)
        if total_dur_min > 0
        else 0.0,
        "per_video": per_video,
    }


def evaluate_dut_tracking_far(
    weights_path: str | Path,
    tracking_manifest: Path,
    *,
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    batch: int = 64,
    device: str | int | None = None,
    default_fps: float = 30.0,
    max_videos: int | None = None,
) -> dict[str, Any]:
    """Run Ultralytics detector across the 20 isolated DUT tracking videos and compute FAR/min."""
    sequences = load_dut_tracking_sequences(tracking_manifest, default_fps=default_fps)
    if max_videos is not None and max_videos > 0:
        sequences = sequences[:max_videos]

    model = load_ultralytics_model(weights_path)
    video_samples: list[tuple[str, float, list[DetectionSample]]] = []
    infer_start = time.perf_counter()

    for seq in sequences:
        frames: list[Path] = seq["frames"]
        gt_boxes_list: list[np.ndarray] = seq["gt_boxes_list"]
        width = int(seq["width"])
        height = int(seq["height"])
        samples: list[DetectionSample] = []

        for start in range(0, len(frames), batch):
            chunk_frames = frames[start : start + batch]
            chunk_gts = gt_boxes_list[start : start + batch]
            results = model.predict(
                source=[str(p) for p in chunk_frames],
                imgsz=imgsz,
                conf=conf_threshold,
                iou=0.70,
                max_det=300,
                device=device,
                verbose=False,
            )
            for fpath, gt_boxes, res in zip(chunk_frames, chunk_gts, results, strict=True):
                gt_labels = np.zeros((len(gt_boxes),), dtype=np.int64)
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
                        image_id=f"{seq['sequence_id']}/{fpath.name}",
                        width=width,
                        height=height,
                        gt_boxes=gt_boxes,
                        gt_labels=gt_labels,
                        pred_boxes=pred_boxes,
                        pred_scores=pred_scores,
                        pred_labels=pred_labels,
                    )
                )

        video_samples.append((str(seq["sequence_id"]), float(seq["fps"]), samples))

    elapsed = time.perf_counter() - infer_start
    summary = evaluate_samples_video_far(
        video_samples,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    total_frames = int(summary["total_frames"])
    summary["weights"] = str(weights_path)
    summary["imgsz"] = imgsz
    summary["eval_time_sec"] = round(elapsed, 3)
    summary["fps_infer"] = round(total_frames / elapsed, 2) if elapsed > 0 else 0.0
    summary["ms_per_frame"] = round((elapsed / total_frames) * 1000.0, 3) if total_frames > 0 else 0.0
    return summary


# ---------------------------------------------------------------------------
# Exp 5: Anti-UAV per-attribute evaluator & RGB vs. IR benchmark
# ---------------------------------------------------------------------------


def load_anti_uav_attributes(
    label_new_json: Path | None = None,
    manifest_df: pd.DataFrame | None = None,
) -> dict[str, list[str]]:
    """Load sequence_id -> attribute list from Anti-UAV label_new/test.json or manifest."""
    seq_attrs: dict[str, list[str]] = {}
    if label_new_json is not None and label_new_json.exists():
        payload = json.loads(label_new_json.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for seq_id, vals in payload.items():
                if isinstance(vals, list):
                    seq_attrs[str(seq_id)] = [str(v) for v in vals]
            return seq_attrs

    if manifest_df is not None and "attributes_json" in manifest_df.columns:
        for row in manifest_df[["sequence_id", "attributes_json"]].drop_duplicates("sequence_id").to_dict(orient="records"):
            seq_id = row.get("sequence_id")
            raw = row.get("attributes_json")
            if not seq_id or not isinstance(raw, str) or not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            attrs = parsed.get("challenge_attrs") if isinstance(parsed, dict) else None
            if isinstance(attrs, list):
                seq_attrs[str(seq_id)] = [str(v) for v in attrs]
    return seq_attrs


def compute_anti_uav_attribute_metrics(
    samples: Sequence[DetectionSample],
    sample_sequence_ids: Sequence[str],
    seq_attributes: dict[str, list[str]],
    *,
    class_names: dict[int, str] | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    attributes_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute stratified detection metrics overall and grouped by Anti-UAV challenge attribute."""
    if len(samples) != len(sample_sequence_ids):
        raise ValueError("samples and sample_sequence_ids must have identical length")

    cls_map = dict(class_names or DEFAULT_CLASS_NAMES)
    present_attrs: set[str] = set()
    for seq_id in sample_sequence_ids:
        present_attrs.update(seq_attributes.get(seq_id, []))

    if attributes_order is not None:
        ordered_attrs = [a for a in attributes_order if a in present_attrs]
        extra = sorted(a for a in present_attrs if a not in ordered_attrs)
        attr_list = ["ALL", *ordered_attrs, *extra]
    else:
        primary = [a for a in PRIMARY_ANTI_UAV_ATTRS if a in present_attrs]
        sub = [a for a in SUB_ANTI_UAV_ATTRS if a in present_attrs]
        rest = sorted(a for a in present_attrs if a not in set(primary) and a not in set(sub))
        attr_list = ["ALL", *primary, *sub, *rest]

    rows: list[dict[str, Any]] = []
    for attr in attr_list:
        if attr == "ALL":
            sub_samples = list(samples)
            sub_seqs = set(sample_sequence_ids)
        else:
            indices = [
                idx
                for idx, seq_id in enumerate(sample_sequence_ids)
                if attr in seq_attributes.get(seq_id, [])
            ]
            if not indices:
                continue
            sub_samples = [samples[i] for i in indices]
            sub_seqs = {sample_sequence_ids[i] for i in indices}

        metrics = compute_detection_metrics(
            samples=sub_samples,
            class_names=cls_map,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        drone_op = metrics.get("per_class", {}).get("drone", {})
        cm = np.asarray(metrics["confusion_matrix"]["matrix"], dtype=np.int64)
        labels = metrics["confusion_matrix"]["labels"]
        bird_fp = 0
        if "bird" in labels:
            b_idx = labels.index("bird")
            bird_fp = int(np.sum(cm[:, b_idx]))

        strat = metrics.get("stratified", {})
        rows.append(
            {
                "attribute": attr,
                "num_sequences": len(sub_seqs),
                "num_images": int(metrics["num_images"]),
                "gt_drones": int(drone_op.get("support", 0)),
                "gt_tiny": int(strat.get("tiny", {}).get("total_gt", 0)),
                "gt_small": int(strat.get("small", {}).get("total_gt", 0)),
                "mAP50": metrics.get("mAP50"),
                "mAP50_95": metrics.get("mAP50_95"),
                "AP_tiny": metrics.get("AP_tiny"),
                "AP50_tiny": metrics.get("AP50_tiny"),
                "AP_small": metrics.get("AP_small"),
                "AP50_small": metrics.get("AP50_small"),
                "precision": metrics.get("precision"),
                "recall": drone_op.get("recall", metrics.get("recall")),
                "f1": drone_op.get("f1", metrics.get("f1")),
                "far_per_image": metrics.get("far_per_image"),
                "bird_fp_count": bird_fp,
            }
        )
    return rows


def _resolve_anti_uav_test_records(
    manifest_path: Path,
    modality: str,
    split: str = "test",
) -> pd.DataFrame:
    df = load_manifest(manifest_path)
    sub = df[(df["source_dataset"] == "anti_uav") & (df["modality"] == modality) & (df["split"] == split)]
    return sub.reset_index(drop=True)


def evaluate_anti_uav_with_attributes(
    *,
    weights_path: str | Path,
    model_name: str,
    regime: str,
    manifest_path: Path,
    modality: str,
    label_new_json: Path | None = None,
    split: str = "test",
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    eval_conf_min: float = 0.001,
    max_det: int = 300,
    batch: int = 32,
    device: str | int | None = None,
    max_images: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a detector once on Anti-UAV RGB or IR test and compute overall + per-attribute metrics."""
    sub_df = _resolve_anti_uav_test_records(manifest_path, modality=modality, split=split)
    if max_images is not None and max_images > 0:
        sub_df = sub_df.iloc[:max_images].reset_index(drop=True)
    if sub_df.empty:
        raise ValueError(f"No anti_uav records found for modality={modality}, split={split} in {manifest_path}")

    seq_attrs = load_anti_uav_attributes(label_new_json=label_new_json, manifest_df=sub_df)
    model = load_ultralytics_model(weights_path)

    # Use 2-class dictionary if model predicts class 1 (bird), else 1-class
    raw_nc = getattr(getattr(model, "model", None), "nc", None)
    if raw_nc is None:
        raw_names = getattr(model, "names", None)
        raw_nc = len(raw_names) if isinstance(raw_names, (dict, list)) and len(raw_names) > 0 else 1
    model_nc = int(raw_nc)
    class_names = dict(CLASS_NAMES) if model_nc >= 2 else {0: "drone"}

    samples: list[DetectionSample] = []
    seq_ids: list[str] = []
    rows_list = sub_df.to_dict(orient="records")
    infer_start = time.perf_counter()

    for start in range(0, len(rows_list), batch):
        chunk = rows_list[start : start + batch]
        img_paths = [str(r["path"]) for r in chunk]
        results = model.predict(
            source=img_paths,
            imgsz=imgsz,
            conf=eval_conf_min,
            iou=0.70,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for rec, res in zip(chunk, results, strict=True):
            w = int(rec["width"])
            h = int(rec["height"])
            raw_boxes = json.loads(rec["boxes_json"]) if rec.get("boxes_json") else []
            gt_xyxy: list[list[float]] = []
            gt_cls: list[int] = []
            for b in raw_boxes:
                xc, yc, bw, bh = float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
                x1 = max(0.0, (xc - bw / 2.0) * w)
                y1 = max(0.0, (yc - bh / 2.0) * h)
                x2 = min(float(w), (xc + bw / 2.0) * w)
                y2 = min(float(h), (yc + bh / 2.0) * h)
                if x2 > x1 and y2 > y1:
                    gt_xyxy.append([x1, y1, x2, y2])
                    gt_cls.append(int(b["class_id"]))

            gt_boxes = np.asarray(gt_xyxy, dtype=np.float64).reshape(-1, 4)
            gt_labels = np.asarray(gt_cls, dtype=np.int64).reshape(-1)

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
                    image_id=str(rec["image_id"]),
                    width=w,
                    height=h,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    pred_boxes=pred_boxes,
                    pred_scores=pred_scores,
                    pred_labels=pred_labels,
                )
            )
            seq_ids.append(str(rec.get("sequence_id") or ""))

    elapsed = time.perf_counter() - infer_start
    fps = round(len(samples) / elapsed, 2) if elapsed > 0 else 0.0
    ms_per_img = round((elapsed / len(samples)) * 1000.0, 3) if samples else 0.0

    overall_metrics = compute_detection_metrics(
        samples=samples,
        class_names=class_names,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    overall_metrics["split"] = split
    overall_metrics["imgsz"] = imgsz
    overall_metrics["weights"] = str(weights_path)
    overall_metrics["data_yaml"] = f"anti_uav_{modality}_{split}"
    overall_metrics["eval_time_sec"] = round(elapsed, 3)
    overall_metrics["ms_per_image"] = ms_per_img
    overall_metrics["fps"] = fps
    overall_metrics["model_name"] = model_name
    overall_metrics["regime"] = regime
    overall_metrics["modality"] = modality

    attr_rows = compute_anti_uav_attribute_metrics(
        samples=samples,
        sample_sequence_ids=seq_ids,
        seq_attributes=seq_attrs,
        class_names=class_names,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    for row in attr_rows:
        row["model"] = model_name
        row["regime"] = regime
        row["modality"] = modality
        row["imgsz"] = imgsz
        row["fps"] = fps

    summary_row = flatten_metrics_row(
        overall_metrics,
        model_name=model_name,
        dataset_name=f"anti_uav_{modality}_{split}",
    )
    summary_row = {
        "regime": regime,
        "modality": modality,
        **summary_row,
    }
    return summary_row, attr_rows, overall_metrics


# ---------------------------------------------------------------------------
# Publication plot generators (Exp 4 & Exp 5)
# ---------------------------------------------------------------------------


def plot_exp4_drone_vs_bird(
    eval_entries: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    title: str = "Exp 4: Drone vs. Bird Discrimination & Anti-Shortcut Ablation",
) -> Path:
    """Plot side-by-side Mendeley confusion matrices and DUT Video FAR/min + F1 comparison."""
    n_models = len(eval_entries)
    if n_models == 0:
        raise ValueError("eval_entries cannot be empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4.4 * n_models, 8.8), dpi=220)
    gs = fig.add_gridspec(2, n_models, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    # Top row: confusion matrices on Mendeley clean test
    for idx, entry in enumerate(eval_entries):
        ax = fig.add_subplot(gs[0, idx])
        cm = np.asarray(entry["mendeley_cm"], dtype=np.int64)
        labels = entry.get("cm_labels", ["drone", "bird", "bg"])
        short_labels = ["bg" if lbl == "background" else lbl for lbl in labels]
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)

        ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ticks = np.arange(len(short_labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_yticklabels(short_labels, fontsize=9)
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=10)
        ax.set_xlabel("Predicted Class", fontsize=10)
        ax.set_title(entry["label"], fontsize=10.5, fontweight="bold", pad=8)

        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                rate = float(cm_norm[r, c])
                color = "white" if rate > 0.55 else "black"
                ax.text(c, r, f"{val}\n({rate:.1%})", ha="center", va="center", color=color, fontsize=8)

    # Bottom-left: FAR/min on 20 DUT tracking videos
    split_col = max(1, n_models // 2)
    ax_far = fig.add_subplot(gs[1, :split_col])
    model_labels = [e["label"].replace("\n", " ") for e in eval_entries]
    fars = [float(e.get("dut_trk_far_per_min", 0.0)) for e in eval_entries]
    x = np.arange(n_models)
    colors = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"][:n_models]
    bars = ax_far.bar(x, fars, color=colors, edgecolor="black", linewidth=0.6, width=0.55)
    ax_far.set_xticks(x)
    ax_far.set_xticklabels(model_labels, fontsize=8.5, rotation=12, ha="right")
    ax_far.set_ylim(0.0, max(fars, default=1.0) * 1.16)
    ax_far.set_ylabel("False Alarms / min (↓ better)", fontsize=10)
    ax_far.set_title("20 DUT Tracking Videos: Drone FAR/min", fontsize=10.5, fontweight="bold")
    ax_far.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, fars, strict=True):
        ax_far.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.05, max(fars, default=1.0) * 0.02),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Bottom-right: F1@drone & F1@bird on Mendeley clean test
    ax_f1 = fig.add_subplot(gs[1, split_col:])
    f1_drone = [float(e.get("mendeley_drone_f1", 0.0)) for e in eval_entries]
    f1_bird = [float(e.get("mendeley_bird_f1", 0.0)) for e in eval_entries]
    w = 0.34
    b1 = ax_f1.bar(x - w / 2, f1_drone, width=w, label="F1@drone", color="#2c3e50", edgecolor="black", linewidth=0.5)
    b2 = ax_f1.bar(x + w / 2, f1_bird, width=w, label="F1@bird", color="#16a085", edgecolor="black", linewidth=0.5)
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(model_labels, fontsize=8.5, rotation=12, ha="right")
    ax_f1.set_ylim(0.0, 1.08)
    ax_f1.set_ylabel("F1 Score (↑ better)", fontsize=10)
    ax_f1.set_title("Mendeley Clean Test: F1@drone vs. F1@bird", fontsize=10.5, fontweight="bold")
    ax_f1.legend(loc="lower right", fontsize=9)
    ax_f1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in (*b1, *b2):
        h_val = bar.get_height()
        ax_f1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h_val + 0.015,
            f"{h_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_exp5_rgb_vs_ir(
    summary_rows: Sequence[dict[str, Any]],
    attr_rows: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    title: str = "Exp 5: Multimodal RGB vs. IR & Anti-UAV Challenge Attributes",
) -> Path:
    """Plot RGB vs. IR comparison bar chart and per-attribute IR mAP@0.5 heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_bar, ax_heat) = plt.subplots(
        1, 2, figsize=(16.0, 6.4), dpi=220, gridspec_kw={"width_ratios": [1.1, 1.2]}
    )

    # Panel A: Model comparison on IR & RGB test (mAP50, mAP50-95, AP_tiny)
    sum_df = pd.DataFrame(list(summary_rows))
    if not sum_df.empty:
        labels = [
            f"{r.get('regime') or r['model']}\n({str(r['modality']).upper()})"
            for _, r in sum_df.iterrows()
        ]
        x = np.arange(len(labels))
        map50 = [float(v) if v != "" and pd.notna(v) else 0.0 for v in sum_df["mAP50"]]
        map50_95 = [float(v) if v != "" and pd.notna(v) else 0.0 for v in sum_df["mAP50_95"]]
        ap_tiny = [float(v) if v != "" and pd.notna(v) else 0.0 for v in sum_df["AP_tiny"]]

        w = 0.26
        b1 = ax_bar.bar(x - w, map50, width=w, label="mAP@0.5", color="#2980b9")
        b2 = ax_bar.bar(x, map50_95, width=w, label="mAP@0.5:0.95", color="#8e44ad")
        b3 = ax_bar.bar(x + w, ap_tiny, width=w, label="AP_tiny", color="#e67e22")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, fontsize=8.5, rotation=24, ha="right")
        ax_bar.set_ylim(0.0, 1.18)
        ax_bar.set_ylabel("Score", fontsize=10.5)
        ax_bar.set_title("(a) Overall Anti-UAV RGB vs. IR Performance", fontsize=11, fontweight="bold", pad=10)
        ax_bar.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in (*b1, *b2, *b3):
            h_val = bar.get_height()
            if h_val > 0:
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h_val + 0.014,
                    f"{h_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                )

    # Panel B: Per-attribute mAP@0.5 heatmap on IR test
    attr_df = pd.DataFrame(list(attr_rows))
    if not attr_df.empty:
        ir_attr = attr_df[attr_df["modality"] == "ir"].copy()
        if ir_attr.empty:
            ir_attr = attr_df.copy()
        ir_attr["display_name"] = [
            str(r.get("regime") or r["model"]) for _, r in ir_attr.iterrows()
        ]
        target_attrs = ["ALL", *[a for a in PRIMARY_ANTI_UAV_ATTRS if a in set(ir_attr["attribute"])]]
        models_order = list(dict.fromkeys(ir_attr["display_name"].tolist()))
        mat = np.zeros((len(models_order), len(target_attrs)), dtype=np.float64)
        for i, mname in enumerate(models_order):
            sub_m = ir_attr[ir_attr["display_name"] == mname]
            for j, attr in enumerate(target_attrs):
                row_a = sub_m[sub_m["attribute"] == attr]
                if not row_a.empty and pd.notna(row_a.iloc[0]["mAP50"]):
                    mat[i, j] = float(row_a.iloc[0]["mAP50"])

        im = ax_heat.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.03, label="mAP@0.5")
        ax_heat.set_xticks(np.arange(len(target_attrs)))
        ax_heat.set_xticklabels(target_attrs, fontsize=9.5)
        ax_heat.set_yticks(np.arange(len(models_order)))
        ax_heat.set_yticklabels(models_order, fontsize=9.5)
        ax_heat.set_title("(b) Anti-UAV IR mAP@0.5 by Challenge Attribute", fontsize=11, fontweight="bold", pad=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                color = "white" if v > 0.6 else "black"
                ax_heat.text(j, i, f"{v:.3f}", ha="center", va="center", color=color, fontsize=8.5)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# End-to-end CLI runners for LCAA Slurm jobs
# ---------------------------------------------------------------------------


def run_exp5_evaluation(
    *,
    models_spec: Sequence[dict[str, Any]],
    manifest_path: Path,
    label_new_json: Path | None,
    output_csv: Path,
    output_json: Path,
    attr_csv: Path,
    figure_png: Path,
    conf: float = 0.25,
    iou: float = 0.50,
    batch: int = 32,
    device: str | None = None,
    max_images: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Exp 5 evaluation across all (model, modality) pairs and export CSV/JSON/PNG."""
    summary_rows: list[dict[str, Any]] = []
    attr_rows: list[dict[str, Any]] = []
    raw_metrics: list[dict[str, Any]] = []

    for spec in models_spec:
        weights = Path(spec["weights"])
        if not weights.exists():
            raise FileNotFoundError(f"Checkpoint not found for Exp 5: {weights}")
        for modality in spec["modalities"]:
            row, attrs, raw = evaluate_anti_uav_with_attributes(
                weights_path=weights,
                model_name=str(spec["name"]),
                regime=str(spec["regime"]),
                manifest_path=manifest_path,
                modality=str(modality),
                label_new_json=label_new_json,
                split="test",
                imgsz=int(spec["imgsz"]),
                conf_threshold=conf,
                iou_threshold=iou,
                batch=batch,
                device=device,
                max_images=max_images,
            )
            summary_rows.append(row)
            attr_rows.extend(attrs)
            raw_metrics.append(raw)

    save_evaluation_results(
        rows=summary_rows,
        output_csv=output_csv,
        raw_metrics={"summary": summary_rows, "by_attribute": attr_rows, "raw": raw_metrics},
        output_json=output_json,
    )

    attr_csv.parent.mkdir(parents=True, exist_ok=True)
    if attr_rows:
        fieldnames = list(attr_rows[0].keys())
        with attr_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(attr_rows)

    plot_exp5_rgb_vs_ir(summary_rows, attr_rows, figure_png)
    return summary_rows, attr_rows


def _prepare_source_test_yaml(
    manifest_path: Path,
    dataset_dir: Path,
    source_dataset: str,
    work_dir: Path,
) -> Path:
    df = load_manifest(manifest_path)
    sub = df[(df["split"] == "test") & (df["source_dataset"] == source_dataset)]
    paths = [
        yolo_image_path(dataset_dir, "test", str(r.image_id), str(r.path))
        for r in sub.itertuples(index=False)
    ]
    return write_subset_yaml(paths, work_dir, f"{source_dataset}_test", names=dict(DEFAULT_CLASS_NAMES))


def run_exp4_evaluation(
    *,
    models_spec: Sequence[dict[str, Any]],
    mendeley_data_yaml: Path,
    dut_data_yaml: Path,
    dut_tracking_manifest: Path,
    output_csv: Path,
    output_json: Path,
    figure_png: Path,
    conf: float = 0.25,
    iou: float = 0.50,
    batch: int = 32,
    device: str | None = None,
    max_videos: int | None = None,
    max_images: int | None = None,
) -> list[dict[str, Any]]:
    """Run Exp 4 Drone vs. Bird + DUT FAR/min evaluation across ablation regimes."""
    rows: list[dict[str, Any]] = []
    raw_entries: list[dict[str, Any]] = []
    plot_entries: list[dict[str, Any]] = []

    for spec in models_spec:
        weights = Path(spec["weights"])
        if not weights.exists():
            raise FileNotFoundError(f"Checkpoint not found for Exp 4: {weights}")
        name = str(spec["name"])
        regime = str(spec["regime"])
        imgsz = int(spec["imgsz"])

        m_metrics = evaluate_ultralytics_model(
            weights_path=weights,
            data_yaml=mendeley_data_yaml,
            split="test",
            imgsz=imgsz,
            conf_threshold=conf,
            iou_threshold=iou,
            batch=batch,
            device=device,
            max_images=max_images,
        )
        m_row = flatten_metrics_row(m_metrics, model_name=name, dataset_name="mendeley_test")

        d_metrics = evaluate_ultralytics_model(
            weights_path=weights,
            data_yaml=dut_data_yaml,
            split="test",
            imgsz=imgsz,
            conf_threshold=conf,
            iou_threshold=iou,
            batch=batch,
            device=device,
            max_images=max_images,
        )
        d_row = flatten_metrics_row(d_metrics, model_name=name, dataset_name="dut_anti_uav_test")

        far_summary = evaluate_dut_tracking_far(
            weights_path=weights,
            tracking_manifest=dut_tracking_manifest,
            imgsz=imgsz,
            conf_threshold=conf,
            iou_threshold=iou,
            batch=batch,
            device=device,
            max_videos=max_videos,
        )

        # Extract confusion matrix counts on Mendeley clean test: [drone, bird, background]
        cm = np.asarray(m_metrics["confusion_matrix"]["matrix"], dtype=np.int64)
        drone_total = int(np.sum(cm[0, :])) if cm.shape[0] > 0 else 0
        bird_total = int(np.sum(cm[1, :])) if cm.shape[0] > 1 else 0
        drone_as_bird = int(cm[0, 1]) if cm.shape[0] > 0 and cm.shape[1] > 1 else 0
        bird_as_drone = int(cm[1, 0]) if cm.shape[0] > 1 and cm.shape[1] > 0 else 0

        combined_row = {
            "model": name,
            "regime": regime,
            "imgsz": imgsz,
            "mendeley_mAP50": m_row["mAP50"],
            "mendeley_mAP50_95": m_row["mAP50_95"],
            "mendeley_drone_AP50": m_row["drone_AP50"],
            "mendeley_bird_AP50": m_row["bird_AP50"],
            "mendeley_drone_f1": m_row["drone_f1"],
            "mendeley_bird_f1": m_row["bird_f1"],
            "mendeley_f1": m_row["f1"],
            "mendeley_far_per_img": m_row["far_per_image"],
            "bird_as_drone_count": bird_as_drone,
            "bird_as_drone_rate": round(bird_as_drone / bird_total, 6) if bird_total > 0 else 0.0,
            "drone_as_bird_count": drone_as_bird,
            "drone_as_bird_rate": round(drone_as_bird / drone_total, 6) if drone_total > 0 else 0.0,
            "dut_test_mAP50": d_row["mAP50"],
            "dut_test_mAP50_95": d_row["mAP50_95"],
            "dut_test_AP_tiny": d_row["AP_tiny"],
            "dut_test_drone_f1": d_row["drone_f1"],
            "dut_test_far_per_img": d_row["far_per_image"],
            "dut_trk_videos": far_summary["total_videos"],
            "dut_trk_frames": far_summary["total_frames"],
            "dut_trk_duration_min": far_summary["duration_min"],
            "dut_trk_fp_drone": far_summary["fp_drone"],
            "dut_trk_fp_bird": far_summary["fp_bird"],
            "dut_trk_drone_as_bird": far_summary["drone_as_bird"],
            "dut_trk_precision": far_summary["precision_drone"],
            "dut_trk_recall": far_summary["recall_drone"],
            "dut_trk_f1": far_summary["f1_drone"],
            "dut_trk_far_per_min": far_summary["far_drone_per_min"],
            "dut_trk_far_all_per_min": far_summary["far_all_per_min"],
            "dut_trk_fps": far_summary["fps_infer"],
        }
        rows.append(combined_row)
        raw_entries.append(
            {
                "model": name,
                "regime": regime,
                "imgsz": imgsz,
                "mendeley_metrics": m_metrics,
                "dut_test_metrics": d_metrics,
                "dut_tracking_far": far_summary,
            }
        )
        plot_entries.append(
            {
                "label": f"{regime}\n(@{imgsz})",
                "mendeley_cm": m_metrics["confusion_matrix"]["matrix"],
                "cm_labels": m_metrics["confusion_matrix"]["labels"],
                "dut_trk_far_per_min": far_summary["far_drone_per_min"],
                "mendeley_drone_f1": float(m_metrics.get("per_class", {}).get("drone", {}).get("f1") or 0.0),
                "mendeley_bird_f1": float(m_metrics.get("per_class", {}).get("bird", {}).get("f1") or 0.0),
            }
        )

    save_evaluation_results(
        rows=rows,
        output_csv=output_csv,
        raw_metrics=raw_entries,
        output_json=output_json,
    )
    plot_exp4_drone_vs_bird(plot_entries, figure_png)
    return rows


def _parse_model_spec_args(specs: Sequence[str]) -> list[dict[str, Any]]:
    """Parse CLI specs of form ``name|regime|imgsz|weights|mod1,mod2``."""
    parsed: list[dict[str, Any]] = []
    for raw in specs:
        parts = raw.split("|")
        if len(parts) < 4:
            raise ValueError(f"Expected 'name|regime|imgsz|weights[|modalities]' spec, got: {raw!r}")
        entry: dict[str, Any] = {
            "name": parts[0].strip(),
            "regime": parts[1].strip(),
            "imgsz": int(parts[2].strip()),
            "weights": parts[3].strip(),
        }
        if len(parts) >= 5 and parts[4].strip():
            entry["modalities"] = [m.strip() for m in parts[4].split(",") if m.strip()]
        else:
            entry["modalities"] = ["ir"]
        parsed.append(entry)
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 4 & Exp 5 multimodal evaluation CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-exp4-data", help="Build symlinked Exp 4 ablation datasets")
    p_build.add_argument("--manifests-dir", type=Path, required=True)
    p_build.add_argument("--processed-dir", type=Path, required=True)
    p_build.add_argument("--clean", action="store_true")

    p_exp5 = sub.add_parser("eval-exp5", help="Run Exp 5 RGB vs. IR + per-attribute evaluation")
    p_exp5.add_argument("--model-spec", action="append", required=True, help="name|regime|imgsz|weights|rgb,ir")
    p_exp5.add_argument("--manifest", type=Path, required=True)
    p_exp5.add_argument("--label-new-json", type=Path, default=None)
    p_exp5.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp5_rgb_vs_ir.csv"))
    p_exp5.add_argument("--output-json", type=Path, default=Path("experiments/results/exp5_rgb_vs_ir.json"))
    p_exp5.add_argument("--attr-csv", type=Path, default=Path("experiments/results/exp5_ir_by_attribute.csv"))
    p_exp5.add_argument("--figure-png", type=Path, default=Path("experiments/figures/exp5_rgb_vs_ir.png"))
    p_exp5.add_argument("--conf", type=float, default=0.25)
    p_exp5.add_argument("--iou", type=float, default=0.50)
    p_exp5.add_argument("--batch", type=int, default=32)
    p_exp5.add_argument("--device", type=str, default=None)
    p_exp5.add_argument("--max-images", type=int, default=None)

    p_exp4 = sub.add_parser("eval-exp4", help="Run Exp 4 Drone vs. Bird & DUT video FAR evaluation")
    p_exp4.add_argument("--model-spec", action="append", required=True, help="name|regime|imgsz|weights")
    p_exp4.add_argument("--mendeley-yaml", type=Path, required=True)
    p_exp4.add_argument("--dut-yaml", type=Path, default=None)
    p_exp4.add_argument("--rgb-manifest", type=Path, default=None)
    p_exp4.add_argument("--rgb-dataset-dir", type=Path, default=None)
    p_exp4.add_argument("--work-dir", type=Path, default=Path("runs/exp4_eval_subsets"))
    p_exp4.add_argument("--dut-tracking-manifest", type=Path, required=True)
    p_exp4.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp4_drone_vs_bird.csv"))
    p_exp4.add_argument("--output-json", type=Path, default=Path("experiments/results/exp4_drone_vs_bird.json"))
    p_exp4.add_argument("--figure-png", type=Path, default=Path("experiments/figures/exp4_drone_vs_bird_cm.png"))
    p_exp4.add_argument("--conf", type=float, default=0.25)
    p_exp4.add_argument("--iou", type=float, default=0.50)
    p_exp4.add_argument("--batch", type=int, default=32)
    p_exp4.add_argument("--device", type=str, default=None)
    p_exp4.add_argument("--max-videos", type=int, default=None)
    p_exp4.add_argument("--max-images", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "build-exp4-data":
        built = build_exp4_ablation_datasets(
            manifests_dir=args.manifests_dir,
            processed_dir=args.processed_dir,
            use_symlinks=True,
            clean_existing=args.clean,
        )
        print(json.dumps({k: str(v) for k, v in built.items()}, indent=2))
    elif args.command == "eval-exp5":
        specs = _parse_model_spec_args(args.model_spec)
        summary_rows, _ = run_exp5_evaluation(
            models_spec=specs,
            manifest_path=args.manifest,
            label_new_json=args.label_new_json,
            output_csv=args.output_csv,
            output_json=args.output_json,
            attr_csv=args.attr_csv,
            figure_png=args.figure_png,
            conf=args.conf,
            iou=args.iou,
            batch=args.batch,
            device=args.device,
            max_images=args.max_images,
        )
        print(json.dumps(summary_rows, indent=2))
    else:
        specs = _parse_model_spec_args(args.model_spec)
        dut_yaml = args.dut_yaml
        if dut_yaml is None:
            if args.rgb_manifest is None or args.rgb_dataset_dir is None:
                raise ValueError("Provide either --dut-yaml or both --rgb-manifest and --rgb-dataset-dir")
            dut_yaml = _prepare_source_test_yaml(
                args.rgb_manifest,
                args.rgb_dataset_dir,
                "dut_anti_uav",
                args.work_dir,
            )
        rows = run_exp4_evaluation(
            models_spec=specs,
            mendeley_data_yaml=args.mendeley_yaml,
            dut_data_yaml=dut_yaml,
            dut_tracking_manifest=args.dut_tracking_manifest,
            output_csv=args.output_csv,
            output_json=args.output_json,
            figure_png=args.figure_png,
            conf=args.conf,
            iou=args.iou,
            batch=args.batch,
            device=args.device,
            max_videos=args.max_videos,
            max_images=args.max_images,
        )
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
