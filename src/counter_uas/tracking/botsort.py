"""BoT-SORT tracker extending ByteTrack with sparse-optical-flow CMC and optional appearance gating."""

from __future__ import annotations

import cv2
import numpy as np

from counter_uas.tracking.bytetrack import ByteTrack, hungarian_iou_match
from counter_uas.tracking.state_machine import Track


class CameraMotionCompensator:
    """Estimate global frame-to-frame 2D affine camera motion via sparse optical flow."""

    def __init__(
        self,
        *,
        downscale_max_dim: int = 640,
        max_corners: int = 200,
        quality_level: float = 0.01,
        min_distance: int = 12,
        ransac_reproj_threshold: float = 3.0,
    ) -> None:
        self.downscale_max_dim = int(downscale_max_dim)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.ransac_reproj_threshold = float(ransac_reproj_threshold)
        self._prev_gray: np.ndarray | None = None
        self._prev_scale: float = 1.0

    def reset(self) -> None:
        """Clear previous frame state."""
        self._prev_gray = None
        self._prev_scale = 1.0

    def _prepare_gray(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = np.asarray(frame, dtype=np.uint8)
        h, w = gray.shape[:2]
        max_dim = max(h, w)
        scale = 1.0
        if max_dim > self.downscale_max_dim:
            scale = self.downscale_max_dim / float(max_dim)
            new_w = max(16, int(round(w * scale)))
            new_h = max(16, int(round(h * scale)))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return gray, scale

    def estimate(
        self,
        frame: np.ndarray,
        *,
        exclude_boxes_xyxy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute ``(2, 3)`` affine warp mapping previous-frame coords into current frame."""
        curr_gray, scale = self._prepare_gray(frame)
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        if self._prev_gray is None or self._prev_gray.shape != curr_gray.shape:
            self._prev_gray = curr_gray
            self._prev_scale = scale
            return identity

        mask = np.full(curr_gray.shape, 255, dtype=np.uint8)
        if exclude_boxes_xyxy is not None and len(exclude_boxes_xyxy) > 0:
            h_s, w_s = curr_gray.shape
            for box in exclude_boxes_xyxy:
                x1 = max(0, int(np.floor(float(box[0]) * scale)) - 4)
                y1 = max(0, int(np.floor(float(box[1]) * scale)) - 4)
                x2 = min(w_s, int(np.ceil(float(box[2]) * scale)) + 4)
                y2 = min(h_s, int(np.ceil(float(box[3]) * scale)) + 4)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=5,
        )
        if pts_prev is None or len(pts_prev) < 6:
            self._prev_gray = curr_gray
            self._prev_scale = scale
            return identity

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            pts_prev,
            None,
            winSize=(21, 21),
            maxLevel=4,
        )
        self._prev_gray = curr_gray
        self._prev_scale = scale

        if pts_curr is None or status is None:
            return identity

        valid = status.reshape(-1) == 1
        src_pts = pts_prev[valid].reshape(-1, 2)
        dst_pts = pts_curr[valid].reshape(-1, 2)
        if len(src_pts) < 4:
            return identity

        warp_small, inliers = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_threshold,
            maxIters=500,
            confidence=0.99,
        )
        if warp_small is None or inliers is None or int(np.sum(inliers)) < 4:
            return identity

        warp = np.asarray(warp_small, dtype=np.float64).reshape(2, 3)
        sx = float(np.linalg.norm(warp[:, 0]))
        sy = float(np.linalg.norm(warp[:, 1]))
        if not (0.65 <= sx <= 1.50 and 0.65 <= sy <= 1.50):
            return identity

        # Rescale translation back to full-frame pixel coordinates
        if scale > 0.0 and abs(scale - 1.0) > 1e-6:
            warp[:, 2] /= scale
        return warp


def extract_patch_appearance(frame: np.ndarray, boxes_xyxy: np.ndarray) -> list[np.ndarray | None]:
    """Extract compact L2-normalized color/intensity histogram features per box."""
    if len(boxes_xyxy) == 0:
        return []
    h_img, w_img = frame.shape[:2]
    feats: list[np.ndarray | None] = []
    is_color = frame.ndim == 3 and frame.shape[2] >= 3
    for box in boxes_xyxy:
        x1 = max(0, min(w_img - 1, int(np.floor(float(box[0])))))
        y1 = max(0, min(h_img - 1, int(np.floor(float(box[1])))))
        x2 = max(x1 + 1, min(w_img, int(np.ceil(float(box[2])))))
        y2 = max(y1 + 1, min(h_img, int(np.ceil(float(box[3])))))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            feats.append(None)
            continue
        if is_color:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).reshape(-1)
            s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
            v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).reshape(-1)
            vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        else:
            vec = cv2.calcHist([crop], [0], None, [16], [0, 256]).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        feats.append(vec / norm if norm > 1e-8 else None)
    return feats


class BoTSORT(ByteTrack):
    """BoT-SORT tracker: ByteTrack + Sparse Optical Flow CMC + optional appearance gating."""

    def __init__(
        self,
        *,
        conf_high: float = 0.25,
        conf_low: float = 0.10,
        new_track_thresh: float | None = None,
        min_iou: float = 0.20,
        second_stage_min_iou: float = 0.15,
        confirm_hits: int = 5,
        confirm_window: int = 7,
        max_age: int = 30,
        tentative_max_age: int | None = None,
        class_ema_alpha: float = 0.35,
        history_maxlen: int = 64,
        return_confirmed_only: bool = False,
        cmc_enabled: bool = True,
        use_appearance: bool = False,
        appearance_weight: float = 0.15,
        appearance_thresh: float = 0.60,
    ) -> None:
        super().__init__(
            conf_high=conf_high,
            conf_low=conf_low,
            new_track_thresh=new_track_thresh,
            min_iou=min_iou,
            second_stage_min_iou=second_stage_min_iou,
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            max_age=max_age,
            tentative_max_age=tentative_max_age,
            class_ema_alpha=class_ema_alpha,
            history_maxlen=history_maxlen,
            return_confirmed_only=return_confirmed_only,
        )
        self.cmc_enabled = bool(cmc_enabled)
        self.use_appearance = bool(use_appearance)
        self.appearance_weight = float(appearance_weight)
        self.appearance_thresh = float(appearance_thresh)
        self.cmc = CameraMotionCompensator()
        self.last_warp_matrix: np.ndarray = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )

    def reset(self) -> None:
        super().reset()
        self.cmc.reset()
        self.last_warp_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def _predict_tracks(
        self,
        *,
        frame: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> None:
        resolved_warp: np.ndarray | None = None
        if warp_matrix is not None:
            resolved_warp = np.asarray(warp_matrix, dtype=np.float64).reshape(2, 3)
        elif self.cmc_enabled and frame is not None:
            exclude = (
                np.stack([t.bbox_xyxy for t in self.tracks], axis=0) if self.tracks else None
            )
            resolved_warp = self.cmc.estimate(frame, exclude_boxes_xyxy=exclude)

        if resolved_warp is not None:
            self.last_warp_matrix = resolved_warp
        else:
            self.last_warp_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        super()._predict_tracks(frame=frame, warp_matrix=resolved_warp)

    def _extract_features(
        self,
        frame: np.ndarray | None,
        boxes: np.ndarray,
    ) -> list[np.ndarray | None] | None:
        if not self.use_appearance or frame is None or len(boxes) == 0:
            return None
        return extract_patch_appearance(frame, boxes)

    def _associate(
        self,
        track_subset: list[Track],
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        det_feats: list[np.ndarray | None] | None,
        *,
        min_iou: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_subset or len(det_boxes) == 0:
            return [], list(range(len(track_subset))), list(range(len(det_boxes)))

        track_boxes = np.stack([t.bbox_xyxy for t in track_subset], axis=0)
        extra_cost: np.ndarray | None = None

        if self.use_appearance and det_feats is not None and self.appearance_weight > 0.0:
            n_t = len(track_subset)
            n_d = len(det_boxes)
            extra_cost = np.zeros((n_t, n_d), dtype=np.float64)
            for i, trk in enumerate(track_subset):
                if trk.appearance_feat is None:
                    continue
                for j, df in enumerate(det_feats):
                    if df is None:
                        continue
                    cos_sim = float(np.clip(np.dot(trk.appearance_feat, df), -1.0, 1.0))
                    cos_dist = 1.0 - cos_sim
                    if cos_dist > self.appearance_thresh:
                        extra_cost[i, j] = 0.5
                    else:
                        extra_cost[i, j] = self.appearance_weight * cos_dist

        return hungarian_iou_match(
            track_boxes,
            det_boxes,
            min_iou=min_iou,
            extra_cost=extra_cost,
        )
