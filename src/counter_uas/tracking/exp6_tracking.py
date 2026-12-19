"""Exp 6: Multi-Object Tracking (ByteTrack vs. BoT-SORT CMC) & Temporal Confirmation benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counter_uas.data.converters import _load_anti_uav_json
from counter_uas.detection.evaluator import load_ultralytics_model
from counter_uas.detection.multimodal_eval import (
    load_anti_uav_attributes,
    load_dut_tracking_sequences,
    parse_dut_tracking_gt,
)
from counter_uas.tracking.botsort import BoTSORT, CameraMotionCompensator
from counter_uas.tracking.bytetrack import ByteTrack
from counter_uas.tracking.mot_metrics import MOTFrameData, MOTSequenceInput, aggregate_mot_sequences

DEFAULT_EXP6_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "config_id": "raw_detector",
        "label": "Raw Detector\n(conf>=0.25)",
        "tracker_type": "raw",
        "confirm_hits": 1,
        "confirm_window": 1,
        "conf_high": 0.25,
        "conf_low": 0.25,
    },
    {
        "config_id": "bytetrack_n1",
        "label": "ByteTrack\n(N=1)",
        "tracker_type": "bytetrack",
        "confirm_hits": 1,
        "confirm_window": 1,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "bytetrack_n3",
        "label": "ByteTrack\n(N=3/5)",
        "tracker_type": "bytetrack",
        "confirm_hits": 3,
        "confirm_window": 5,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "bytetrack_n5",
        "label": "ByteTrack\n(N=5/7)",
        "tracker_type": "bytetrack",
        "confirm_hits": 5,
        "confirm_window": 7,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "bytetrack_n8",
        "label": "ByteTrack\n(N=8/10)",
        "tracker_type": "bytetrack",
        "confirm_hits": 8,
        "confirm_window": 10,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "botsort_n3",
        "label": "BoT-SORT CMC\n(N=3/5)",
        "tracker_type": "botsort",
        "confirm_hits": 3,
        "confirm_window": 5,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "botsort_n5",
        "label": "BoT-SORT CMC\n(N=5/7)",
        "tracker_type": "botsort",
        "confirm_hits": 5,
        "confirm_window": 7,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
    {
        "config_id": "botsort_n8",
        "label": "BoT-SORT CMC\n(N=8/10)",
        "tracker_type": "botsort",
        "confirm_hits": 8,
        "confirm_window": 10,
        "conf_high": 0.25,
        "conf_low": 0.10,
    },
)


@dataclass
class CachedSequenceDetections:
    """Per-video cached raw detections, GT boxes, and precomputed CMC warps."""

    sequence_id: str
    suite: str
    width: int
    height: int
    fps: float
    gt_boxes_list: list[np.ndarray]
    pred_boxes_list: list[np.ndarray]
    pred_scores_list: list[np.ndarray]
    pred_labels_list: list[np.ndarray]
    cmc_warps: np.ndarray  # (T, 2, 3) float32
    attributes: list[str]


def select_stratified_anti_uav_sequences(
    anti_uav_test_dir: Path,
    label_new_test_json: Path | None = None,
    *,
    n_sequences: int = 20,
    target_attrs: Sequence[str] = ("OC", "FM", "SV", "TC"),
    seed: int = 42,
) -> list[tuple[Path, list[str]]]:
    """Select ``n_sequences`` Anti-UAV test directories stratified across challenge attributes."""
    seq_dirs = sorted(p for p in anti_uav_test_dir.iterdir() if p.is_dir())
    if not seq_dirs:
        raise FileNotFoundError(f"No Anti-UAV sequence directories found in {anti_uav_test_dir}")

    attrs_map = load_anti_uav_attributes(label_new_json=label_new_test_json)
    valid_dirs: list[tuple[Path, list[str]]] = []
    for sdir in seq_dirs:
        vis_ok = (sdir / "visible.mp4").exists() and (sdir / "visible.json").exists()
        ir_ok = (sdir / "infrared.mp4").exists() and (sdir / "infrared.json").exists()
        if vis_ok and ir_ok:
            valid_dirs.append((sdir, attrs_map.get(sdir.name, [])))

    if len(valid_dirs) <= n_sequences:
        return valid_dirs

    rng = np.random.default_rng(seed)
    # Greedy stratified sampling prioritizing rarest target attributes first
    attr_freq = Counter(a for _, attrs in valid_dirs for a in attrs if a in target_attrs)
    selected: list[tuple[Path, list[str]]] = []
    selected_names: set[str] = set()
    covered_counts: Counter[str] = Counter()

    # Round-robin across target attributes (rarest first) until reaching n_sequences
    ordered_attrs = sorted(target_attrs, key=lambda a: attr_freq.get(a, 0))
    while len(selected) < n_sequences:
        progressed = False
        for attr in ordered_attrs:
            if len(selected) >= n_sequences:
                break
            candidates = [
                (p, attrs)
                for p, attrs in valid_dirs
                if p.name not in selected_names and attr in attrs
            ]
            if not candidates:
                continue
            # Prefer candidates covering multiple under-represented target attributes
            scored = []
            for p, attrs in candidates:
                bonus = sum(1.0 / (1.0 + covered_counts[a]) for a in attrs if a in target_attrs)
                scored.append((bonus + float(rng.uniform(0.0, 0.05)), p, attrs))
            scored.sort(key=lambda item: item[0], reverse=True)
            _, chosen_p, chosen_attrs = scored[0]
            selected.append((chosen_p, chosen_attrs))
            selected_names.add(chosen_p.name)
            for a in chosen_attrs:
                covered_counts[a] += 1
            progressed = True
        if not progressed:
            break

    # Fill any remaining slots deterministically
    if len(selected) < n_sequences:
        remaining = [(p, attrs) for p, attrs in valid_dirs if p.name not in selected_names]
        perm = rng.permutation(len(remaining))
        for idx in perm:
            if len(selected) >= n_sequences:
                break
            selected.append(remaining[int(idx)])

    return sorted(selected, key=lambda item: item[0].name)


def _save_cached_sequence(cache_path: Path, cached: CachedSequenceDetections) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = len(cached.gt_boxes_list)
    gt_counts = np.array([len(b) for b in cached.gt_boxes_list], dtype=np.int32)
    gt_flat = (
        np.vstack([b for b in cached.gt_boxes_list if len(b) > 0]).astype(np.float32)
        if np.sum(gt_counts) > 0
        else np.zeros((0, 4), dtype=np.float32)
    )
    pr_counts = np.array([len(b) for b in cached.pred_boxes_list], dtype=np.int32)
    if np.sum(pr_counts) > 0:
        pr_boxes_flat = np.vstack([b for b in cached.pred_boxes_list if len(b) > 0]).astype(np.float32)
        pr_scores_flat = np.concatenate([s for s in cached.pred_scores_list if len(s) > 0]).astype(np.float32)
        pr_labels_flat = np.concatenate([lbl for lbl in cached.pred_labels_list if len(lbl) > 0]).astype(np.int32)
    else:
        pr_boxes_flat = np.zeros((0, 4), dtype=np.float32)
        pr_scores_flat = np.zeros((0,), dtype=np.float32)
        pr_labels_flat = np.zeros((0,), dtype=np.int32)

    meta_json = json.dumps(
        {
            "sequence_id": cached.sequence_id,
            "suite": cached.suite,
            "width": cached.width,
            "height": cached.height,
            "fps": cached.fps,
            "n_frames": n_frames,
            "attributes": cached.attributes,
        }
    )
    np.savez_compressed(
        cache_path,
        meta_json=np.array(meta_json),
        gt_counts=gt_counts,
        gt_flat=gt_flat,
        pr_counts=pr_counts,
        pr_boxes_flat=pr_boxes_flat,
        pr_scores_flat=pr_scores_flat,
        pr_labels_flat=pr_labels_flat,
        cmc_warps=cached.cmc_warps.astype(np.float32),
    )


def _load_cached_sequence(cache_path: Path) -> CachedSequenceDetections:
    with np.load(cache_path, allow_pickle=False) as zf:
        meta = json.loads(str(zf["meta_json"].item()))
        gt_counts = zf["gt_counts"].astype(np.int32)
        gt_flat = zf["gt_flat"].astype(np.float64)
        pr_counts = zf["pr_counts"].astype(np.int32)
        pr_boxes_flat = zf["pr_boxes_flat"].astype(np.float64)
        pr_scores_flat = zf["pr_scores_flat"].astype(np.float64)
        pr_labels_flat = zf["pr_labels_flat"].astype(np.int64)
        cmc_warps = zf["cmc_warps"].astype(np.float64)

    gt_boxes_list: list[np.ndarray] = []
    g_off = 0
    for c in gt_counts.tolist():
        gt_boxes_list.append(gt_flat[g_off : g_off + c])
        g_off += c

    pred_boxes_list: list[np.ndarray] = []
    pred_scores_list: list[np.ndarray] = []
    pred_labels_list: list[np.ndarray] = []
    p_off = 0
    for c in pr_counts.tolist():
        pred_boxes_list.append(pr_boxes_flat[p_off : p_off + c])
        pred_scores_list.append(pr_scores_flat[p_off : p_off + c])
        pred_labels_list.append(pr_labels_flat[p_off : p_off + c])
        p_off += c

    return CachedSequenceDetections(
        sequence_id=str(meta["sequence_id"]),
        suite=str(meta["suite"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        fps=float(meta["fps"]),
        gt_boxes_list=gt_boxes_list,
        pred_boxes_list=pred_boxes_list,
        pred_scores_list=pred_scores_list,
        pred_labels_list=pred_labels_list,
        cmc_warps=cmc_warps,
        attributes=list(meta.get("attributes", [])),
    )


def _extract_predictions_from_frames(
    model: Any,
    frames_bgr: Sequence[np.ndarray],
    *,
    imgsz: int,
    conf_min: float,
    batch: int,
    device: str | int | None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run Ultralytics detection on a list of BGR frames (without re-reading files)."""
    pred_boxes_list: list[np.ndarray] = []
    pred_scores_list: list[np.ndarray] = []
    pred_labels_list: list[np.ndarray] = []

    for start in range(0, len(frames_bgr), batch):
        chunk = list(frames_bgr[start : start + batch])
        results = model.predict(
            source=chunk,
            imgsz=imgsz,
            conf=conf_min,
            iou=0.70,
            max_det=300,
            device=device,
            verbose=False,
        )
        for res in results:
            if res.boxes is not None and len(res.boxes) > 0:
                pred_boxes_list.append(res.boxes.xyxy.detach().cpu().numpy().astype(np.float64))
                pred_scores_list.append(res.boxes.conf.detach().cpu().numpy().astype(np.float64))
                pred_labels_list.append(res.boxes.cls.detach().cpu().numpy().astype(np.int64))
            else:
                pred_boxes_list.append(np.zeros((0, 4), dtype=np.float64))
                pred_scores_list.append(np.zeros((0,), dtype=np.float64))
                pred_labels_list.append(np.zeros((0,), dtype=np.int64))

    return pred_boxes_list, pred_scores_list, pred_labels_list


def _cache_dut_sequences(
    *,
    weights_path: Path,
    dut_tracking_manifest: Path | None,
    dut_tracking_dir: Path | None,
    cache_dir: Path,
    imgsz: int = 1280,
    conf_min: float = 0.08,
    batch: int = 32,
    device: str | int | None = None,
    max_videos: int | None = None,
    force_recompute: bool = False,
) -> list[CachedSequenceDetections]:
    """Load or extract+cache detections & CMC warps for all 20 DUT tracking videos."""
    if dut_tracking_manifest is not None and dut_tracking_manifest.exists():
        sequences = load_dut_tracking_sequences(dut_tracking_manifest, default_fps=30.0)
    elif dut_tracking_dir is not None and dut_tracking_dir.exists():
        v_root = dut_tracking_dir / "Anti-UAV-Tracking-V0"
        gt_root = dut_tracking_dir / "Anti-UAV-Tracking-V0GT"
        sequences = []
        for vdir in sorted(p for p in v_root.iterdir() if p.is_dir()):
            gt_path = gt_root / f"{vdir.name}_gt.txt"
            frames = sorted(p for p in vdir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".png"})
            first = cv2.imread(str(frames[0]))
            h, w = first.shape[:2]
            gt_boxes_list = parse_dut_tracking_gt(gt_path, width=w, height=h)
            n_f = min(len(frames), len(gt_boxes_list))
            sequences.append(
                {
                    "sequence_id": vdir.name,
                    "frames": frames[:n_f],
                    "gt_boxes_list": gt_boxes_list[:n_f],
                    "width": w,
                    "height": h,
                    "fps": 30.0,
                }
            )
    else:
        raise FileNotFoundError("Provide --dut-tracking-manifest or --dut-tracking-dir")

    if max_videos is not None and max_videos > 0:
        sequences = sequences[:max_videos]

    model: Any = None
    cached_list: list[CachedSequenceDetections] = []
    suite = "dut_tracking"

    for seq in sequences:
        seq_id = str(seq["sequence_id"])
        cache_path = cache_dir / suite / f"{seq_id}.npz"
        if cache_path.exists() and not force_recompute:
            cached_list.append(_load_cached_sequence(cache_path))
            continue

        if model is None:
            model = load_ultralytics_model(weights_path)

        frame_paths: list[Path] = seq["frames"]
        gt_boxes_list: list[np.ndarray] = seq["gt_boxes_list"]
        width = int(seq["width"])
        height = int(seq["height"])
        fps = float(seq["fps"])

        cmc = CameraMotionCompensator()
        cmc_warps = np.zeros((len(frame_paths), 2, 3), dtype=np.float32)
        pred_boxes_all: list[np.ndarray] = []
        pred_scores_all: list[np.ndarray] = []
        pred_labels_all: list[np.ndarray] = []

        # Stream in chunks to keep memory low while running batched GPU inference + CMC
        chunk_size = max(batch, 64)
        for start in range(0, len(frame_paths), chunk_size):
            sub_paths = frame_paths[start : start + chunk_size]
            sub_frames: list[np.ndarray] = []
            for local_i, fpath in enumerate(sub_paths):
                img = cv2.imread(str(fpath))
                if img is None:
                    img = np.zeros((height, width, 3), dtype=np.uint8)
                sub_frames.append(img)
                g_boxes = gt_boxes_list[start + local_i]
                cmc_warps[start + local_i] = cmc.estimate(img, exclude_boxes_xyxy=g_boxes).astype(np.float32)

            pb, ps, pl = _extract_predictions_from_frames(
                model,
                sub_frames,
                imgsz=imgsz,
                conf_min=conf_min,
                batch=batch,
                device=device,
            )
            pred_boxes_all.extend(pb)
            pred_scores_all.extend(ps)
            pred_labels_all.extend(pl)

        cached = CachedSequenceDetections(
            sequence_id=seq_id,
            suite=suite,
            width=width,
            height=height,
            fps=fps,
            gt_boxes_list=gt_boxes_list,
            pred_boxes_list=pred_boxes_all,
            pred_scores_list=pred_scores_all,
            pred_labels_list=pred_labels_all,
            cmc_warps=cmc_warps,
            attributes=[],
        )
        _save_cached_sequence(cache_path, cached)
        cached_list.append(cached)

    return cached_list


def _cache_anti_uav_sequences(
    *,
    selected_sequences: Sequence[tuple[Path, list[str]]],
    modality: str,
    weights_path: Path,
    cache_dir: Path,
    imgsz: int,
    conf_min: float = 0.08,
    batch: int = 32,
    device: str | int | None = None,
    force_recompute: bool = False,
) -> list[CachedSequenceDetections]:
    """Load or extract+cache detections & CMC warps for stratified Anti-UAV test videos."""
    suite = f"anti_uav_{modality}"
    video_name = "visible.mp4" if modality == "rgb" else "infrared.mp4"
    json_name = "visible.json" if modality == "rgb" else "infrared.json"

    model: Any = None
    cached_list: list[CachedSequenceDetections] = []

    for seq_dir, attrs in selected_sequences:
        seq_id = seq_dir.name
        cache_path = cache_dir / suite / f"{seq_id}.npz"
        if cache_path.exists() and not force_recompute:
            cached_list.append(_load_cached_sequence(cache_path))
            continue

        video_path = seq_dir / video_name
        json_path = seq_dir / json_name
        exist, gt_rect, _ = _load_anti_uav_json(json_path)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open Anti-UAV video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if model is None:
            model = load_ultralytics_model(weights_path)

        cmc = CameraMotionCompensator()
        cmc_warps_list: list[np.ndarray] = []
        gt_boxes_list: list[np.ndarray] = []
        pred_boxes_all: list[np.ndarray] = []
        pred_scores_all: list[np.ndarray] = []
        pred_labels_all: list[np.ndarray] = []

        buf_frames: list[np.ndarray] = []
        frame_idx = 0
        max_gt_frames = len(exist)
        chunk_size = max(batch, 64)

        try:
            while frame_idx < max_gt_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if (
                    exist[frame_idx] == 1
                    and frame_idx < len(gt_rect)
                    and isinstance(gt_rect[frame_idx], list)
                    and len(gt_rect[frame_idx]) == 4
                    and gt_rect[frame_idx][2] > 0
                    and gt_rect[frame_idx][3] > 0
                ):
                    x, y, bw, bh = (float(v) for v in gt_rect[frame_idx])
                    x1 = max(0.0, min(float(width), x))
                    y1 = max(0.0, min(float(height), y))
                    x2 = max(0.0, min(float(width), x + bw))
                    y2 = max(0.0, min(float(height), y + bh))
                    g_arr = (
                        np.array([[x1, y1, x2, y2]], dtype=np.float64)
                        if x2 > x1 and y2 > y1
                        else np.zeros((0, 4), dtype=np.float64)
                    )
                else:
                    g_arr = np.zeros((0, 4), dtype=np.float64)

                gt_boxes_list.append(g_arr)
                cmc_warps_list.append(cmc.estimate(frame, exclude_boxes_xyxy=g_arr).astype(np.float32))
                buf_frames.append(frame)
                frame_idx += 1

                if len(buf_frames) >= chunk_size:
                    pb, ps, pl = _extract_predictions_from_frames(
                        model,
                        buf_frames,
                        imgsz=imgsz,
                        conf_min=conf_min,
                        batch=batch,
                        device=device,
                    )
                    pred_boxes_all.extend(pb)
                    pred_scores_all.extend(ps)
                    pred_labels_all.extend(pl)
                    buf_frames.clear()

            if buf_frames:
                pb, ps, pl = _extract_predictions_from_frames(
                    model,
                    buf_frames,
                    imgsz=imgsz,
                    conf_min=conf_min,
                    batch=batch,
                    device=device,
                )
                pred_boxes_all.extend(pb)
                pred_scores_all.extend(ps)
                pred_labels_all.extend(pl)
                buf_frames.clear()
        finally:
            cap.release()

        cmc_warps = (
            np.stack(cmc_warps_list, axis=0)
            if cmc_warps_list
            else np.zeros((0, 2, 3), dtype=np.float32)
        )
        cached = CachedSequenceDetections(
            sequence_id=seq_id,
            suite=suite,
            width=width,
            height=height,
            fps=30.0,
            gt_boxes_list=gt_boxes_list,
            pred_boxes_list=pred_boxes_all,
            pred_scores_list=pred_scores_all,
            pred_labels_list=pred_labels_all,
            cmc_warps=cmc_warps,
            attributes=list(attrs),
        )
        _save_cached_sequence(cache_path, cached)
        cached_list.append(cached)

    return cached_list


def run_tracker_on_cached_sequence(
    cached: CachedSequenceDetections,
    config: dict[str, Any],
) -> MOTSequenceInput:
    """Replay cached raw detections & CMC warps through a tracker configuration."""
    tracker_type = str(config["tracker_type"])
    conf_high = float(config.get("conf_high", 0.25))
    conf_low = float(config.get("conf_low", 0.10))
    confirm_hits = int(config.get("confirm_hits", 5))
    confirm_window = int(config.get("confirm_window", 7))

    tracker: ByteTrack | None = None
    if tracker_type == "bytetrack":
        tracker = ByteTrack(
            conf_high=conf_high,
            conf_low=conf_low,
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            max_age=30,
            class_ema_alpha=0.35,
            return_confirmed_only=True,
        )
    elif tracker_type == "botsort":
        tracker = BoTSORT(
            conf_high=conf_high,
            conf_low=conf_low,
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            max_age=30,
            class_ema_alpha=0.35,
            return_confirmed_only=True,
            cmc_enabled=True,
        )

    frames: list[MOTFrameData] = []
    img_size = (cached.width, cached.height)

    for t_idx in range(len(cached.gt_boxes_list)):
        gt_b = cached.gt_boxes_list[t_idx]
        gt_ids = np.ones((len(gt_b),), dtype=np.int64)

        p_boxes = cached.pred_boxes_list[t_idx]
        p_scores = cached.pred_scores_list[t_idx]
        p_labels = cached.pred_labels_list[t_idx]

        if tracker is None:
            # Raw detector baseline: no cross-frame identity continuity, drone predictions >= conf_high
            mask = (p_scores >= conf_high) & (p_labels == 0)
            sel_boxes = p_boxes[mask]
            sel_ids = np.arange(len(sel_boxes), dtype=np.int64) + t_idx * 1000 + 1
        else:
            warp = cached.cmc_warps[t_idx] if tracker_type == "botsort" else None
            confirmed = tracker.update(
                p_boxes,
                p_scores,
                p_labels,
                image_size=img_size,
                warp_matrix=warp,
            )
            drone_tracks = [trk for trk in confirmed if trk.class_id == 0]
            if drone_tracks:
                sel_boxes = np.stack([trk.bbox_xyxy for trk in drone_tracks], axis=0)
                sel_ids = np.array([trk.track_id for trk in drone_tracks], dtype=np.int64)
            else:
                sel_boxes = np.zeros((0, 4), dtype=np.float64)
                sel_ids = np.zeros((0,), dtype=np.int64)

        frames.append(
            MOTFrameData(
                frame_idx=t_idx,
                gt_boxes=gt_b,
                gt_ids=gt_ids,
                pred_boxes=sel_boxes,
                pred_ids=sel_ids,
            )
        )

    return MOTSequenceInput(sequence_id=cached.sequence_id, fps=cached.fps, frames=frames)


def evaluate_suite_configs(
    cached_sequences: Sequence[CachedSequenceDetections],
    *,
    suite_name: str,
    modality: str,
    configs: Sequence[dict[str, Any]] = DEFAULT_EXP6_CONFIGS,
    iou_threshold: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sweep all tracker/confirmation configurations on one suite of cached sequences."""
    rows: list[dict[str, Any]] = []
    raw_details: dict[str, Any] = {}
    ref_far: float | None = None
    ref_bg_far: float | None = None

    for cfg in configs:
        t0 = time.perf_counter()
        mot_inputs = [run_tracker_on_cached_sequence(c, cfg) for c in cached_sequences]
        elapsed_track = time.perf_counter() - t0

        agg = aggregate_mot_sequences(
            mot_inputs,
            iou_threshold=iou_threshold,
            reference_far_per_min=ref_far,
            reference_bg_far_per_min=ref_bg_far,
        )
        if cfg["config_id"] == "raw_detector":
            ref_far = float(agg["far_per_min"])
            ref_bg_far = float(agg["bg_far_per_min"])
            agg["far_reduction_pct"] = 0.0
            agg["bg_far_reduction_pct"] = 0.0

        total_frames = int(agg["total_frames"])
        track_fps = round(total_frames / elapsed_track, 1) if elapsed_track > 0 else 0.0

        row = {
            "suite": suite_name,
            "modality": modality,
            "config_id": cfg["config_id"],
            "tracker_type": cfg["tracker_type"],
            "confirm_hits": cfg["confirm_hits"],
            "confirm_window": cfg["confirm_window"],
            "num_sequences": agg["num_sequences"],
            "total_frames": total_frames,
            "duration_min": agg["duration_min"],
            "total_gt": agg["total_gt"],
            "tp": agg["tp"],
            "fp": agg["fp"],
            "bg_fp": agg["bg_fp"],
            "fn": agg["fn"],
            "idsw": agg["idsw"],
            "mota": agg["mota"],
            "motp": agg["motp"],
            "idf1": agg["idf1"],
            "hota": agg["hota"],
            "deta": agg["deta"],
            "assa": agg["assa"],
            "precision": agg["precision"],
            "recall": agg["recall"],
            "f1": agg["f1"],
            "far_per_min": agg["far_per_min"],
            "far_reduction_pct": agg["far_reduction_pct"],
            "bg_far_per_min": agg["bg_far_per_min"],
            "bg_far_reduction_pct": agg["bg_far_reduction_pct"],
            "ttfc_frames": agg["ttfc_frames"],
            "ttfc_ms": agg["ttfc_ms"],
            "tracker_cpu_fps": track_fps,
        }
        rows.append(row)
        raw_details[str(cfg["config_id"])] = agg

    return rows, raw_details


def plot_exp6_tracking_far(
    rows: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    title: str = "Exp 6: ByteTrack vs. BoT-SORT (CMC) & Temporal Confirmation Ablation",
) -> Path:
    """Generate publication 2x2 figure showing FAR/min reduction, MOTA/IDF1/HOTA, and TTFC trade-off."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suites_present = list(dict.fromkeys(str(r["suite"]) for r in rows))
    primary_suite = "dut_tracking" if "dut_tracking" in suites_present else suites_present[0]
    prim_rows = [r for r in rows if str(r["suite"]) == primary_suite]

    cfg_labels = [
        next((c["label"] for c in DEFAULT_EXP6_CONFIGS if c["config_id"] == r["config_id"]), str(r["config_id"]))
        for r in prim_rows
    ]
    x = np.arange(len(prim_rows))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=220)
    ax_far, ax_mot, ax_multi, ax_pareto = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel (a): Total FAR/min (IoU<0.5) & True Background FAR/min (IoU<0.05) on primary suite
    fars = [float(r["far_per_min"]) for r in prim_rows]
    bg_fars = [float(r.get("bg_far_per_min", 0.0)) for r in prim_rows]
    bg_reds = [float(r.get("bg_far_reduction_pct", 0.0)) for r in prim_rows]
    colors = [
        "#c0392b" if r["tracker_type"] == "raw" else ("#2980b9" if r["tracker_type"] == "bytetrack" else "#27ae60")
        for r in prim_rows
    ]
    w_a = 0.38
    bars_tot = ax_far.bar(
        x - w_a / 2.0,
        fars,
        width=w_a,
        color=colors,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
        label="Total FAR/min (IoU<0.50)",
    )
    bars_bg = ax_far.bar(
        x + w_a / 2.0,
        bg_fars,
        width=w_a,
        color="#f39c12",
        edgecolor="black",
        linewidth=0.6,
        label="Background FAR/min (IoU<0.05)",
    )
    ax_far.set_xticks(x)
    ax_far.set_xticklabels(cfg_labels, fontsize=8, rotation=18, ha="right")
    ax_far.set_ylim(0.0, max(fars, default=1.0) * 1.25)
    ax_far.set_ylabel("False Alarms / min @ 30 FPS (↓ better)", fontsize=10)
    ax_far.set_title(f"(a) {primary_suite}: Total vs. Background FAR/min", fontsize=11, fontweight="bold")
    ax_far.legend(loc="upper right", fontsize=8.5)
    ax_far.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars_tot, fars, strict=True):
        ax_far.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.3, max(fars, default=1.0) * 0.015),
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    for idx_b, (bar, val, red) in enumerate(zip(bars_bg, bg_fars, bg_reds, strict=True)):
        if idx_b == 0:
            lbl = f"{val:.1f}"
        elif red >= 0:
            lbl = f"{val:.1f}\n(-{red:.0f}%)"
        else:
            lbl = f"{val:.1f}\n(+{-red:.0f}%)"
        ax_far.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.3, max(fars, default=1.0) * 0.015),
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#9c5700",
            fontweight="bold",
        )

    # Panel (b): MOTA, IDF1, HOTA across all 8 configs on primary suite
    mota = [float(r["mota"]) for r in prim_rows]
    idf1 = [float(r["idf1"]) for r in prim_rows]
    hota = [float(r["hota"]) for r in prim_rows]
    w = 0.25
    ax_mot.bar(x - w, mota, width=w, label="MOTA", color="#34495e")
    ax_mot.bar(x, idf1, width=w, label="IDF1", color="#2980b9")
    ax_mot.bar(x + w, hota, width=w, label="HOTA", color="#16a085")
    ax_mot.set_xticks(x)
    ax_mot.set_xticklabels(cfg_labels, fontsize=8, rotation=18, ha="right")
    min_y = min(0.0, min(mota + idf1 + hota, default=0.0) - 0.05)
    ax_mot.set_ylim(min_y, 1.05)
    ax_mot.set_ylabel("Score (↑ better)", fontsize=10)
    ax_mot.set_title(f"(b) {primary_suite}: MOTA / IDF1 / HOTA", fontsize=11, fontweight="bold")
    ax_mot.legend(loc="lower right", fontsize=9)
    ax_mot.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (c): Cross-suite HOTA comparison (DUT RGB vs Anti-UAV RGB vs Anti-UAV IR)
    suite_colors = {"dut_tracking": "#2c3e50", "anti_uav_rgb": "#e67e22", "anti_uav_ir": "#8e44ad"}
    suite_labels = {
        "dut_tracking": "DUT Tracking (RGB)",
        "anti_uav_rgb": "Anti-UAV Test (RGB)",
        "anti_uav_ir": "Anti-UAV Test (IR)",
    }
    key_configs = ["raw_detector", "bytetrack_n1", "bytetrack_n5", "botsort_n5"]
    x_k = np.arange(len(key_configs))
    width_s = 0.25
    for s_idx, s_name in enumerate(suites_present):
        s_rows = {str(r["config_id"]): r for r in rows if str(r["suite"]) == s_name}
        vals = [float(s_rows[cid]["hota"]) if cid in s_rows else 0.0 for cid in key_configs]
        offset = (s_idx - (len(suites_present) - 1) / 2.0) * width_s
        bars_s = ax_multi.bar(
            x_k + offset,
            vals,
            width=width_s,
            label=suite_labels.get(s_name, s_name),
            color=suite_colors.get(s_name, "#7f8c8d"),
        )
        for b_s in bars_s:
            hv = b_s.get_height()
            ax_multi.text(
                b_s.get_x() + b_s.get_width() / 2.0,
                hv + 0.015,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax_multi.set_xticks(x_k)
    ax_multi.set_xticklabels(
        ["Raw Detector", "ByteTrack (N=1)", "ByteTrack (N=5/7)", "BoT-SORT CMC (N=5/7)"],
        fontsize=8.5,
        rotation=12,
        ha="right",
    )
    ax_multi.set_ylim(0.0, 1.05)
    ax_multi.set_ylabel("HOTA (↑ better)", fontsize=10)
    ax_multi.set_title("(c) Cross-Suite HOTA: RGB vs. IR Tracking", fontsize=11, fontweight="bold")
    ax_multi.legend(loc="lower right", fontsize=8.5)
    ax_multi.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (d): TTFC (ms) vs Background FAR/min Pareto + IDSW annotations
    tracker_rows = [r for r in prim_rows if r["tracker_type"] != "raw"]
    for ttype, marker, col, name, offset in (
        ("bytetrack", "o", "#2980b9", "ByteTrack", (6, 8)),
        ("botsort", "s", "#27ae60", "BoT-SORT (CMC)", (-8, -24)),
    ):
        sub_r = [r for r in tracker_rows if r["tracker_type"] == ttype]
        if not sub_r:
            continue
        xs = [float(r["ttfc_ms"] or 0.0) for r in sub_r]
        ys = [float(r.get("bg_far_per_min", r["far_per_min"])) for r in sub_r]
        ax_pareto.plot(xs, ys, marker=marker, color=col, linewidth=2.0, markersize=8, label=name)
        for r, xv, yv in zip(sub_r, xs, ys, strict=True):
            ax_pareto.annotate(
                f"{name.split()[0]} N={r['confirm_hits']}/{r['confirm_window']} (IDSW={r['idsw']})",
                (xv, yv),
                textcoords="offset points",
                xytext=offset,
                fontsize=7.3,
                color=col,
                fontweight="bold",
            )
    ax_pareto.set_xlabel("Time-to-First-Confirm (ms @ 30 FPS, ↓ faster)", fontsize=10)
    ax_pareto.set_ylabel("Background FAR / min (IoU<0.05, ↓ fewer false alarms)", fontsize=10)
    ax_pareto.set_title(f"(d) {primary_suite}: Confirmation Latency vs. Background FAR", fontsize=11, fontweight="bold")
    ax_pareto.legend(loc="upper right", fontsize=9)
    ax_pareto.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_exp6_tracking_benchmark(
    *,
    rgb_weights: Path,
    ir_weights: Path,
    dut_tracking_manifest: Path | None,
    dut_tracking_dir: Path | None,
    anti_uav_test_dir: Path | None,
    anti_uav_label_json: Path | None,
    cache_dir: Path,
    output_csv: Path,
    output_json: Path,
    figure_png: Path,
    rgb_imgsz: int = 1280,
    ir_imgsz: int = 640,
    conf_min: float = 0.08,
    iou_threshold: float = 0.50,
    batch: int = 32,
    device: str | int | None = None,
    n_anti_uav_videos: int = 20,
    max_dut_videos: int | None = None,
    force_recompute: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run full Exp 6 tracking & temporal confirmation benchmark and export CSV/JSON/PNG."""
    all_rows: list[dict[str, Any]] = []
    suite_details: dict[str, Any] = {}

    # 1. DUT Anti-UAV 20 isolated tracking videos (RGB @ 1280)
    dut_cached = _cache_dut_sequences(
        weights_path=rgb_weights,
        dut_tracking_manifest=dut_tracking_manifest,
        dut_tracking_dir=dut_tracking_dir,
        cache_dir=cache_dir,
        imgsz=rgb_imgsz,
        conf_min=conf_min,
        batch=batch,
        device=device,
        max_videos=max_dut_videos,
        force_recompute=force_recompute,
    )
    dut_rows, dut_raw = evaluate_suite_configs(
        dut_cached,
        suite_name="dut_tracking",
        modality="rgb",
        iou_threshold=iou_threshold,
    )
    all_rows.extend(dut_rows)
    suite_details["dut_tracking"] = dut_raw

    # 2. Stratified Anti-UAV RGB + IR test videos
    selected_anti_uav: list[tuple[Path, list[str]]] = []
    if anti_uav_test_dir is not None and anti_uav_test_dir.exists() and n_anti_uav_videos > 0:
        selected_anti_uav = select_stratified_anti_uav_sequences(
            anti_uav_test_dir,
            anti_uav_label_json,
            n_sequences=n_anti_uav_videos,
            seed=seed,
        )
        for modality, weights, imgsz in (
            ("rgb", rgb_weights, rgb_imgsz),
            ("ir", ir_weights, ir_imgsz),
        ):
            if not weights.exists():
                raise FileNotFoundError(f"Checkpoint missing for {modality}: {weights}")
            auav_cached = _cache_anti_uav_sequences(
                selected_sequences=selected_anti_uav,
                modality=modality,
                weights_path=weights,
                cache_dir=cache_dir,
                imgsz=imgsz,
                conf_min=conf_min,
                batch=batch,
                device=device,
                force_recompute=force_recompute,
            )
            auav_rows, auav_raw = evaluate_suite_configs(
                auav_cached,
                suite_name=f"anti_uav_{modality}",
                modality=modality,
                iou_threshold=iou_threshold,
            )
            all_rows.extend(auav_rows)
            suite_details[f"anti_uav_{modality}"] = auav_raw

    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    # Save JSON
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "rgb_weights": str(rgb_weights),
        "ir_weights": str(ir_weights),
        "rgb_imgsz": rgb_imgsz,
        "ir_imgsz": ir_imgsz,
        "conf_min_cache": conf_min,
        "iou_threshold": iou_threshold,
        "anti_uav_selected": [
            {"sequence_id": p.name, "attributes": attrs} for p, attrs in selected_anti_uav
        ],
        "summary_rows": all_rows,
        "suites": suite_details,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_exp6_tracking_far(all_rows, figure_png)
    return all_rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 6 MOT & Temporal Confirmation benchmark CLI.")
    parser.add_argument(
        "--rgb-weights",
        type=Path,
        default=Path("./runs/week1_yolo26s_baseline/train/weights/best.pt"),
    )
    parser.add_argument(
        "--ir-weights",
        type=Path,
        default=Path("./runs/exp5_ir_transfer/train/weights/best.pt"),
    )
    parser.add_argument(
        "--dut-tracking-manifest",
        type=Path,
        default=Path("./data/manifests/dut_tracking.parquet"),
    )
    parser.add_argument(
        "--dut-tracking-dir",
        type=Path,
        default=Path("./data/raw/dut_anti_uav/tracking"),
    )
    parser.add_argument(
        "--anti-uav-test-dir",
        type=Path,
        default=Path("./data/raw/anti_uav/test"),
    )
    parser.add_argument(
        "--anti-uav-label-json",
        type=Path,
        default=Path("./data/raw/anti_uav/label_new/test.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./runs/exp6_tracking_cache"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("experiments/results/exp6_tracking_mot.csv"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/results/exp6_tracking_mot.json"),
    )
    parser.add_argument(
        "--figure-png",
        type=Path,
        default=Path("experiments/figures/exp6_tracking_far.png"),
    )
    parser.add_argument("--rgb-imgsz", type=int, default=1280)
    parser.add_argument("--ir-imgsz", type=int, default=640)
    parser.add_argument("--conf-min", type=float, default=0.08)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n-anti-uav-videos", type=int, default=20)
    parser.add_argument("--max-dut-videos", type=int, default=None)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    rows = run_exp6_tracking_benchmark(
        rgb_weights=args.rgb_weights,
        ir_weights=args.ir_weights,
        dut_tracking_manifest=args.dut_tracking_manifest,
        dut_tracking_dir=args.dut_tracking_dir,
        anti_uav_test_dir=args.anti_uav_test_dir,
        anti_uav_label_json=args.anti_uav_label_json,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        output_json=args.output_json,
        figure_png=args.figure_png,
        rgb_imgsz=args.rgb_imgsz,
        ir_imgsz=args.ir_imgsz,
        conf_min=args.conf_min,
        iou_threshold=args.iou,
        batch=args.batch,
        device=args.device,
        n_anti_uav_videos=args.n_anti_uav_videos,
        max_dut_videos=args.max_dut_videos,
        force_recompute=args.force_recompute,
        seed=args.seed,
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
