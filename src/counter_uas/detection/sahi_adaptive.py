"""Full SAHI slicing and Adaptive Keyframe+ROI SAHI inference for Counter-UAS."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from counter_uas.detection.evaluator import compute_iou_matrix, load_ultralytics_model

MergeMethod = Literal["nmm", "nms", "wbf"]


@dataclass(frozen=True)
class DetectorPrediction:
    """Normalized container for object detections on a single image in pixel xyxy format."""

    boxes: np.ndarray  # (N, 4) float64 xyxy
    scores: np.ndarray  # (N,) float64
    labels: np.ndarray  # (N,) int64

    def __post_init__(self) -> None:
        boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        labels = np.asarray(self.labels, dtype=np.int64).reshape(-1)
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError(
                f"Mismatched prediction lengths: boxes={len(boxes)}, scores={len(scores)}, labels={len(labels)}"
            )
        object.__setattr__(self, "boxes", boxes)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "labels", labels)

    @classmethod
    def empty(cls) -> DetectorPrediction:
        """Return an empty prediction container."""
        return cls(
            boxes=np.zeros((0, 4), dtype=np.float64),
            scores=np.zeros((0,), dtype=np.float64),
            labels=np.zeros((0,), dtype=np.int64),
        )

    def __len__(self) -> int:
        return int(len(self.scores))


class ImageDetector(Protocol):
    """Protocol for single-image / batched-image object detectors."""

    def predict_image(self, image: np.ndarray, imgsz: int | None = None) -> DetectorPrediction:
        """Run inference on an RGB HWC uint8 numpy image."""

    def predict_batch(
        self, images: Sequence[np.ndarray], imgsz: int | None = None
    ) -> list[DetectorPrediction]:
        """Run inference on a batch of RGB HWC uint8 numpy images."""


class UltralyticsDetectorAdapter:
    """Adapter wrapping an Ultralytics YOLO/RT-DETR checkpoint for SAHI & WBF."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        imgsz: int = 640,
        conf_threshold: float = 0.001,
        iou_threshold: float = 0.70,
        max_det: int = 300,
        device: str | int | None = None,
        half: bool = False,
    ) -> None:
        self.weights_path = str(weights_path)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_det = int(max_det)
        self.device = device
        self.half = bool(half)
        self.model = load_ultralytics_model(weights_path)

    def _to_prediction(self, result: Any) -> DetectorPrediction:
        if result.boxes is None or len(result.boxes) == 0:
            return DetectorPrediction.empty()
        return DetectorPrediction(
            boxes=result.boxes.xyxy.detach().cpu().numpy().astype(np.float64),
            scores=result.boxes.conf.detach().cpu().numpy().astype(np.float64),
            labels=result.boxes.cls.detach().cpu().numpy().astype(np.int64),
        )

    def predict_image(self, image: np.ndarray, imgsz: int | None = None) -> DetectorPrediction:
        return self.predict_batch([image], imgsz=imgsz)[0]

    def predict_batch(
        self, images: Sequence[np.ndarray], imgsz: int | None = None
    ) -> list[DetectorPrediction]:
        if not images:
            return []
        target_imgsz = int(imgsz if imgsz is not None else self.imgsz)
        # Ultralytics expects BGR if numpy arrays are passed directly, or PIL RGB images.
        pil_images = [Image.fromarray(np.asarray(img, dtype=np.uint8)) for img in images]
        results = self.model.predict(
            source=pil_images,
            imgsz=target_imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_det,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        return [self._to_prediction(res) for res in results]


def generate_slices(
    width: int,
    height: int,
    slice_size: int | tuple[int, int] = 640,
    overlap_ratio: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Generate deterministic overlapping (x1, y1, x2, y2) slice coordinates covering an image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: ({width}, {height})")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(f"overlap_ratio must be in [0.0, 1.0), got {overlap_ratio}")

    if isinstance(slice_size, int):
        sw, sh = slice_size, slice_size
    else:
        sw, sh = int(slice_size[0]), int(slice_size[1])
    if sw <= 0 or sh <= 0:
        raise ValueError(f"slice_size must be positive, got {slice_size}")

    sw = min(sw, width)
    sh = min(sh, height)

    step_x = max(1, int(round(sw * (1.0 - overlap_ratio))))
    step_y = max(1, int(round(sh * (1.0 - overlap_ratio))))

    def _axis_starts(total: int, win: int, step: int) -> list[int]:
        if total <= win:
            return [0]
        starts = list(range(0, total - win + 1, step))
        last_start = total - win
        if starts[-1] != last_start:
            starts.append(last_start)
        return starts

    xs = _axis_starts(width, sw, step_x)
    ys = _axis_starts(height, sh, step_y)
    return [(x, y, x + sw, y + sh) for y in ys for x in xs]


def merge_predictions(
    predictions: Sequence[DetectorPrediction],
    *,
    image_width: int,
    image_height: int,
    method: MergeMethod = "nmm",
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.001,
) -> DetectorPrediction:
    """Merge detections across overlapping tiles/ROIs using class-aware NMS or NMM/WBF."""
    non_empty = [p for p in predictions if len(p) > 0]
    if not non_empty:
        return DetectorPrediction.empty()

    all_boxes = np.concatenate([p.boxes for p in non_empty], axis=0)
    all_scores = np.concatenate([p.scores for p in non_empty], axis=0)
    all_labels = np.concatenate([p.labels for p in non_empty], axis=0)

    keep_mask = all_scores >= conf_threshold
    if not np.any(keep_mask):
        return DetectorPrediction.empty()

    all_boxes = all_boxes[keep_mask]
    all_scores = all_scores[keep_mask]
    all_labels = all_labels[keep_mask]

    # Clip to image bounds
    all_boxes[:, [0, 2]] = np.clip(all_boxes[:, [0, 2]], 0.0, float(image_width))
    all_boxes[:, [1, 3]] = np.clip(all_boxes[:, [1, 3]], 0.0, float(image_height))
    valid_dims = (all_boxes[:, 2] > all_boxes[:, 0]) & (all_boxes[:, 3] > all_boxes[:, 1])
    if not np.any(valid_dims):
        return DetectorPrediction.empty()

    all_boxes = all_boxes[valid_dims]
    all_scores = all_scores[valid_dims]
    all_labels = all_labels[valid_dims]

    merged_boxes: list[np.ndarray] = []
    merged_scores: list[float] = []
    merged_labels: list[int] = []

    for cls_id in np.unique(all_labels):
        cls_mask = all_labels == cls_id
        cls_boxes = all_boxes[cls_mask]
        cls_scores = all_scores[cls_mask]
        order = np.argsort(-cls_scores, kind="mergesort")
        cls_boxes = cls_boxes[order]
        cls_scores = cls_scores[order]

        suppressed = np.zeros(len(cls_boxes), dtype=bool)
        iou_mat = compute_iou_matrix(cls_boxes, cls_boxes)

        for idx in range(len(cls_boxes)):
            if suppressed[idx]:
                continue
            cluster = (~suppressed) & (iou_mat[idx] >= iou_threshold)
            cluster[idx] = True
            suppressed[cluster] = True

            if method == "nms":
                merged_boxes.append(cls_boxes[idx])
                merged_scores.append(float(cls_scores[idx]))
            else:
                # NMM / single-detector WBF: score-weighted coordinate fusion preserving peak score
                weights = np.maximum(cls_scores[cluster], 1e-6)
                fused_box = np.sum(cls_boxes[cluster] * weights[:, None], axis=0) / np.sum(weights)
                merged_boxes.append(fused_box)
                merged_scores.append(float(np.max(cls_scores[cluster])))
            merged_labels.append(int(cls_id))

    if not merged_boxes:
        return DetectorPrediction.empty()

    out_boxes = np.vstack(merged_boxes).astype(np.float64)
    out_scores = np.asarray(merged_scores, dtype=np.float64)
    out_labels = np.asarray(merged_labels, dtype=np.int64)

    order = np.argsort(-out_scores, kind="mergesort")
    return DetectorPrediction(
        boxes=out_boxes[order],
        scores=out_scores[order],
        labels=out_labels[order],
    )


def _shift_prediction(pred: DetectorPrediction, dx: float, dy: float) -> DetectorPrediction:
    if len(pred) == 0:
        return pred
    shifted = pred.boxes.copy()
    shifted[:, [0, 2]] += dx
    shifted[:, [1, 3]] += dy
    return DetectorPrediction(boxes=shifted, scores=pred.scores.copy(), labels=pred.labels.copy())


class SAHIDetector:
    """Full-image SAHI (Slicing Aided Hyper Inference) detector."""

    def __init__(
        self,
        detector: ImageDetector,
        *,
        slice_size: int | tuple[int, int] = 640,
        overlap_ratio: float = 0.20,
        include_full_frame: bool = True,
        full_frame_imgsz: int | None = None,
        merge_method: MergeMethod = "nmm",
        merge_iou: float = 0.50,
        conf_threshold: float = 0.001,
        batch_size: int = 8,
    ) -> None:
        self.detector = detector
        self.slice_size = slice_size
        self.overlap_ratio = float(overlap_ratio)
        self.include_full_frame = bool(include_full_frame)
        self.full_frame_imgsz = full_frame_imgsz
        self.merge_method = merge_method
        self.merge_iou = float(merge_iou)
        self.conf_threshold = float(conf_threshold)
        self.batch_size = max(1, int(batch_size))

    def predict_image(
        self, image: np.ndarray
    ) -> tuple[DetectorPrediction, int]:
        """Run full SAHI slicing + optional full-frame inference on one RGB image.

        Returns ``(merged_prediction, num_detector_passes)``.
        """
        height, width = image.shape[:2]
        slices = generate_slices(
            width=width,
            height=height,
            slice_size=self.slice_size,
            overlap_ratio=self.overlap_ratio,
        )

        # If a single slice covers the entire frame, avoid redundant full-frame pass
        if len(slices) == 1 and slices[0] == (0, 0, width, height):
            pred = self.detector.predict_image(image, imgsz=self.full_frame_imgsz)
            filtered = merge_predictions(
                [pred],
                image_width=width,
                image_height=height,
                method=self.merge_method,
                iou_threshold=self.merge_iou,
                conf_threshold=self.conf_threshold,
            )
            return filtered, 1

        tile_imgsz = (
            self.slice_size if isinstance(self.slice_size, int) else max(self.slice_size)
        )
        all_preds: list[DetectorPrediction] = []
        passes = 0

        for start in range(0, len(slices), self.batch_size):
            batch_coords = slices[start : start + self.batch_size]
            crops = [image[y1:y2, x1:x2] for (x1, y1, x2, y2) in batch_coords]
            batch_preds = self.detector.predict_batch(crops, imgsz=tile_imgsz)
            passes += len(crops)
            for (x1, y1, _x2, _y2), pred in zip(batch_coords, batch_preds, strict=True):
                if len(pred) > 0:
                    all_preds.append(_shift_prediction(pred, float(x1), float(y1)))

        if self.include_full_frame:
            full_pred = self.detector.predict_image(image, imgsz=self.full_frame_imgsz)
            passes += 1
            if len(full_pred) > 0:
                all_preds.append(full_pred)

        merged = merge_predictions(
            all_preds,
            image_width=width,
            image_height=height,
            method=self.merge_method,
            iou_threshold=self.merge_iou,
            conf_threshold=self.conf_threshold,
        )
        return merged, passes


@dataclass
class _ActiveTrack:
    track_id: int
    box: np.ndarray  # (4,) xyxy
    velocity: np.ndarray  # (2,) vx, vy
    score: float
    label: int
    age_since_update: int = 0


@dataclass
class AdaptiveSAHIStats:
    """Telemetry counters collected by ``AdaptiveSAHIDetector``."""

    total_frames: int = 0
    keyframes: int = 0
    intermediate_frames: int = 0
    total_passes: int = 0
    total_roi_crops: int = 0
    total_time_sec: float = 0.0
    per_frame_passes: list[int] = field(default_factory=list)

    @property
    def avg_passes_per_frame(self) -> float:
        return float(self.total_passes / self.total_frames) if self.total_frames > 0 else 0.0


def _box_center(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float64)


def _merge_overlapping_rois(
    rois: list[tuple[int, int, int, int]],
    iou_merge_thr: float = 0.30,
) -> list[tuple[int, int, int, int]]:
    """Coalesce heavily overlapping ROI windows so we never crop the same region twice."""
    if len(rois) <= 1:
        return rois

    boxes = np.asarray(rois, dtype=np.float64)
    used = np.zeros(len(boxes), dtype=bool)
    merged: list[tuple[int, int, int, int]] = []

    for i in range(len(boxes)):
        if used[i]:
            continue
        cur = boxes[i].copy()
        used[i] = True
        changed = True
        while changed:
            changed = False
            ious = compute_iou_matrix(cur[None, :], boxes)[0]
            for j in range(len(boxes)):
                if not used[j] and ious[j] >= iou_merge_thr:
                    cur[0] = min(cur[0], boxes[j, 0])
                    cur[1] = min(cur[1], boxes[j, 1])
                    cur[2] = max(cur[2], boxes[j, 2])
                    cur[3] = max(cur[3], boxes[j, 3])
                    used[j] = True
                    changed = True
        merged.append((int(cur[0]), int(cur[1]), int(cur[2]), int(cur[3])))
    return merged


class AdaptiveSAHIDetector:
    """Adaptive Keyframe + Velocity-Tracked ROI SAHI detector.

    - Every ``keyframe_interval`` frames (``K`` in {3, 5, 8}), runs a full SAHI scan to
      discover newly entering distant microdrones anywhere in the 4K scene.
    - On intermediate frames, predicts target locations using linear velocity tracking
      and evaluates tight zoomed ROI crops around active tracks (plus an optional fast
      full-frame pass), cutting compute by 4x-12x while preserving tiny/small object recall.
    """

    def __init__(
        self,
        detector: ImageDetector,
        *,
        keyframe_interval: int = 5,
        slice_size: int | tuple[int, int] = 640,
        overlap_ratio: float = 0.20,
        roi_min_size: int = 384,
        roi_max_size: int = 768,
        roi_margin_scale: float = 3.0,
        intermediate_full_frame: bool = True,
        full_frame_imgsz: int | None = None,
        track_conf_threshold: float = 0.20,
        track_iou_threshold: float = 0.15,
        max_track_age: int = 3,
        max_active_rois: int = 6,
        merge_method: MergeMethod = "nmm",
        merge_iou: float = 0.50,
        conf_threshold: float = 0.001,
        batch_size: int = 8,
    ) -> None:
        if keyframe_interval < 1:
            raise ValueError(f"keyframe_interval must be >= 1, got {keyframe_interval}")
        self.detector = detector
        self.keyframe_interval = int(keyframe_interval)
        self.sahi = SAHIDetector(
            detector=detector,
            slice_size=slice_size,
            overlap_ratio=overlap_ratio,
            include_full_frame=True,
            full_frame_imgsz=full_frame_imgsz,
            merge_method=merge_method,
            merge_iou=merge_iou,
            conf_threshold=conf_threshold,
            batch_size=batch_size,
        )
        self.roi_min_size = int(roi_min_size)
        self.roi_max_size = int(roi_max_size)
        self.roi_margin_scale = float(roi_margin_scale)
        self.intermediate_full_frame = bool(intermediate_full_frame)
        self.full_frame_imgsz = full_frame_imgsz
        self.track_conf_threshold = float(track_conf_threshold)
        self.track_iou_threshold = float(track_iou_threshold)
        self.max_track_age = int(max_track_age)
        self.max_active_rois = int(max_active_rois)
        self.merge_method = merge_method
        self.merge_iou = float(merge_iou)
        self.conf_threshold = float(conf_threshold)

        self._frame_idx = 0
        self._next_track_id = 1
        self._tracks: list[_ActiveTrack] = []
        self.stats = AdaptiveSAHIStats()

    def reset(self) -> None:
        """Reset sequential tracker state (call between independent video scenes)."""
        self._frame_idx = 0
        self._tracks = []

    def _build_rois(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        if not self._tracks:
            return []

        # Prioritize highest-confidence tracks within ROI budget
        ordered = sorted(self._tracks, key=lambda t: t.score, reverse=True)[: self.max_active_rois]
        rois: list[tuple[int, int, int, int]] = []

        for tr in ordered:
            pred_box = tr.box.copy()
            pred_box[[0, 2]] += tr.velocity[0]
            pred_box[[1, 3]] += tr.velocity[1]

            bw = max(16.0, float(pred_box[2] - pred_box[0]))
            bh = max(16.0, float(pred_box[3] - pred_box[1]))
            cx = float((pred_box[0] + pred_box[2]) * 0.5)
            cy = float((pred_box[1] + pred_box[3]) * 0.5)

            win_w = int(np.clip(round(max(bw, bh) * self.roi_margin_scale), self.roi_min_size, self.roi_max_size))
            win_h = win_w
            win_w = min(win_w, width)
            win_h = min(win_h, height)

            x1 = int(np.clip(round(cx - win_w * 0.5), 0, max(0, width - win_w)))
            y1 = int(np.clip(round(cy - win_h * 0.5), 0, max(0, height - win_h)))
            rois.append((x1, y1, x1 + win_w, y1 + win_h))

        return _merge_overlapping_rois(rois, iou_merge_thr=0.30)

    def _update_tracks(self, pred: DetectorPrediction) -> None:
        mask = pred.scores >= self.track_conf_threshold
        det_boxes = pred.boxes[mask]
        det_scores = pred.scores[mask]
        det_labels = pred.labels[mask]

        if len(det_boxes) == 0:
            kept: list[_ActiveTrack] = []
            for tr in self._tracks:
                tr.age_since_update += 1
                if tr.age_since_update <= self.max_track_age:
                    tr.box = tr.box.copy()
                    tr.box[[0, 2]] += tr.velocity[0]
                    tr.box[[1, 3]] += tr.velocity[1]
                    kept.append(tr)
            self._tracks = kept
            return

        if not self._tracks:
            self._tracks = [
                _ActiveTrack(
                    track_id=self._allocate_track_id(),
                    box=det_boxes[i].copy(),
                    velocity=np.zeros(2, dtype=np.float64),
                    score=float(det_scores[i]),
                    label=int(det_labels[i]),
                )
                for i in range(len(det_boxes))
            ]
            return

        prev_boxes = np.vstack([tr.box for tr in self._tracks])
        pred_boxes = prev_boxes.copy()
        for idx, tr in enumerate(self._tracks):
            pred_boxes[idx, [0, 2]] += tr.velocity[0]
            pred_boxes[idx, [1, 3]] += tr.velocity[1]

        iou_mat = compute_iou_matrix(pred_boxes, det_boxes)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy matching by IoU first, then center distance fallback for fast tiny drones
        pairs: list[tuple[float, int, int]] = []
        for t_idx in range(len(self._tracks)):
            t_center = _box_center(pred_boxes[t_idx])
            t_diag = float(
                np.hypot(pred_boxes[t_idx, 2] - pred_boxes[t_idx, 0], pred_boxes[t_idx, 3] - pred_boxes[t_idx, 1])
            )
            max_dist = max(48.0, 2.5 * t_diag)
            for d_idx in range(len(det_boxes)):
                iou_val = float(iou_mat[t_idx, d_idx])
                if iou_val >= self.track_iou_threshold:
                    pairs.append((1.0 + iou_val, t_idx, d_idx))
                else:
                    dist = float(np.linalg.norm(t_center - _box_center(det_boxes[d_idx])))
                    if dist <= max_dist:
                        pairs.append((1.0 - dist / (max_dist + 1e-6), t_idx, d_idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        updated: list[_ActiveTrack] = []
        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            tr = self._tracks[t_idx]
            new_box = det_boxes[d_idx].copy()
            disp = _box_center(new_box) - _box_center(tr.box)
            new_vel = 0.6 * disp + 0.4 * tr.velocity
            updated.append(
                _ActiveTrack(
                    track_id=tr.track_id,
                    box=new_box,
                    velocity=new_vel,
                    score=float(det_scores[d_idx]),
                    label=int(det_labels[d_idx]),
                    age_since_update=0,
                )
            )

        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                tr.age_since_update += 1
                if tr.age_since_update <= self.max_track_age:
                    tr.box = pred_boxes[t_idx]
                    updated.append(tr)

        for d_idx in range(len(det_boxes)):
            if d_idx not in matched_dets:
                updated.append(
                    _ActiveTrack(
                        track_id=self._allocate_track_id(),
                        box=det_boxes[d_idx].copy(),
                        velocity=np.zeros(2, dtype=np.float64),
                        score=float(det_scores[d_idx]),
                        label=int(det_labels[d_idx]),
                    )
                )
        self._tracks = updated

    def _allocate_track_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def predict_frame(self, image: np.ndarray) -> DetectorPrediction:
        """Process one sequential frame using Keyframe full-SAHI or intermediate ROI tracking."""
        t0 = time.perf_counter()
        height, width = image.shape[:2]
        is_keyframe = (self._frame_idx % self.keyframe_interval) == 0

        if is_keyframe:
            pred, passes = self.sahi.predict_image(image)
            self.stats.keyframes += 1
            roi_count = max(0, passes - (1 if self.sahi.include_full_frame else 0))
        else:
            self.stats.intermediate_frames += 1
            rois = self._build_rois(width=width, height=height)
            roi_count = len(rois)
            all_preds: list[DetectorPrediction] = []
            passes = 0

            if rois:
                crops = [image[y1:y2, x1:x2] for (x1, y1, x2, y2) in rois]
                roi_imgsz = self.roi_max_size
                roi_preds = self.detector.predict_batch(crops, imgsz=roi_imgsz)
                passes += len(crops)
                for (x1, y1, _x2, _y2), rpred in zip(rois, roi_preds, strict=True):
                    if len(rpred) > 0:
                        all_preds.append(_shift_prediction(rpred, float(x1), float(y1)))

            if self.intermediate_full_frame or not rois:
                full_pred = self.detector.predict_image(image, imgsz=self.full_frame_imgsz)
                passes += 1
                if len(full_pred) > 0:
                    all_preds.append(full_pred)

            pred = merge_predictions(
                all_preds,
                image_width=width,
                image_height=height,
                method=self.merge_method,
                iou_threshold=self.merge_iou,
                conf_threshold=self.conf_threshold,
            )

        self._update_tracks(pred)
        self._frame_idx += 1

        elapsed = time.perf_counter() - t0
        self.stats.total_frames += 1
        self.stats.total_passes += passes
        self.stats.total_roi_crops += roi_count
        self.stats.total_time_sec += elapsed
        self.stats.per_frame_passes.append(passes)
        return pred
