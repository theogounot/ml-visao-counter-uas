"""Self-contained ByteTrack multi-object tracker with 2-stage Hungarian association."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from counter_uas.detection.evaluator import compute_iou_matrix
from counter_uas.tracking.state_machine import TemporalConfirmationFilter, Track, TrackState


def parse_detections(
    detections: Any,
    scores: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize detection inputs into ``(boxes_xyxy, scores, labels)`` arrays.

    Supports:
    - Separate arrays ``(boxes (N, 4), scores (N,), labels (N,))``
    - A ``DetectorPrediction`` instance (``boxes``, ``scores``, ``labels`` attrs)
    - Combined ``(N, 5)`` ``[x1, y1, x2, y2, score]`` or ``(N, 6)`` ``[..., score, cls]``
    """
    if detections is None:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )

    if hasattr(detections, "boxes") and hasattr(detections, "scores") and hasattr(detections, "labels"):
        boxes_arr = np.asarray(detections.boxes, dtype=np.float64).reshape(-1, 4)
        scores_arr = np.asarray(detections.scores, dtype=np.float64).reshape(-1)
        labels_arr = np.asarray(detections.labels, dtype=np.int64).reshape(-1)
        return boxes_arr, scores_arr, labels_arr

    arr = np.asarray(detections, dtype=np.float64)
    if arr.size == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape[1] >= 6 and scores is None:
        boxes_arr = arr[:, :4]
        scores_arr = arr[:, 4]
        labels_arr = arr[:, 5].astype(np.int64)
        return boxes_arr, scores_arr, labels_arr

    if arr.shape[1] == 5 and scores is None:
        boxes_arr = arr[:, :4]
        scores_arr = arr[:, 4]
        labels_arr = (
            np.asarray(labels, dtype=np.int64).reshape(-1)
            if labels is not None
            else np.zeros((len(boxes_arr),), dtype=np.int64)
        )
        return boxes_arr, scores_arr, labels_arr

    boxes_arr = arr[:, :4]
    scores_arr = (
        np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores is not None
        else np.ones((len(boxes_arr),), dtype=np.float64)
    )
    labels_arr = (
        np.asarray(labels, dtype=np.int64).reshape(-1)
        if labels is not None
        else np.zeros((len(boxes_arr),), dtype=np.int64)
    )
    return boxes_arr, scores_arr, labels_arr


def hungarian_iou_match(
    track_boxes: np.ndarray,
    det_boxes: np.ndarray,
    *,
    min_iou: float = 0.20,
    extra_cost: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve optimal bipartite IoU assignment via ``scipy.optimize.linear_sum_assignment``.

    Returns:
        ``(matches, unmatched_track_indices, unmatched_det_indices)``
    """
    n_tracks = len(track_boxes)
    n_dets = len(det_boxes)
    if n_tracks == 0 or n_dets == 0:
        return [], list(range(n_tracks)), list(range(n_dets))

    iou_matrix = compute_iou_matrix(track_boxes, det_boxes)
    cost_matrix = 1.0 - iou_matrix
    if extra_cost is not None:
        cost_matrix = cost_matrix + extra_cost

    # Large finite penalty for invalid pairs so linear_sum_assignment always stays feasible
    invalid = iou_matrix < min_iou
    cost_for_solve = np.where(invalid, 1e6, cost_matrix)

    row_ind, col_ind = linear_sum_assignment(cost_for_solve)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if iou_matrix[r, c] >= min_iou:
            matches.append((r, c))
            matched_tracks.add(r)
            matched_dets.add(c)

    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_tracks]
    unmatched_dets = [j for j in range(n_dets) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTrack:
    """Two-stage ByteTrack multi-object tracker with temporal confirmation.

    Stage 1 matches high-confidence detections (``>= conf_high``) to existing tracks.
    Stage 2 rescues low-confidence detections (``conf_low <= score < conf_high``)
    against tracks left unmatched after Stage 1, preserving tiny/distant microdrones
    across temporary confidence drops.
    """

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
    ) -> None:
        self.conf_high = float(conf_high)
        self.conf_low = float(conf_low)
        self.new_track_thresh = float(new_track_thresh if new_track_thresh is not None else conf_high)
        self.min_iou = float(min_iou)
        self.second_stage_min_iou = float(second_stage_min_iou)
        self.return_confirmed_only = bool(return_confirmed_only)

        self.confirmation = TemporalConfirmationFilter(
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            max_age=max_age,
            tentative_max_age=tentative_max_age,
            class_ema_alpha=class_ema_alpha,
            history_maxlen=history_maxlen,
        )
        self.tracks: list[Track] = []
        self.frame_idx: int = 0
        self._next_track_id: int = 1

    def reset(self) -> None:
        """Reset all tracker state and track IDs."""
        self.tracks = []
        self.frame_idx = 0
        self._next_track_id = 1

    @property
    def confirmed_tracks(self) -> list[Track]:
        """Return currently active ``CONFIRMED`` tracks."""
        return [t for t in self.tracks if t.state == TrackState.CONFIRMED]

    @property
    def lost_tracks(self) -> list[Track]:
        """Return currently coasting ``LOST`` tracks."""
        return [t for t in self.tracks if t.state == TrackState.LOST]

    def _predict_tracks(
        self,
        *,
        frame: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> None:
        for track in self.tracks:
            track.kalman.predict()
            if warp_matrix is not None:
                track.kalman.apply_affine_cmc(warp_matrix)
            track.bbox_xyxy = track.kalman.get_state_xyxy()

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
        return hungarian_iou_match(track_boxes, det_boxes, min_iou=min_iou)

    def _extract_features(
        self,
        frame: np.ndarray | None,
        boxes: np.ndarray,
    ) -> list[np.ndarray | None] | None:
        return None

    def update(
        self,
        detections: Any,
        scores: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        *,
        frame: np.ndarray | None = None,
        image_size: tuple[int, int] | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> list[Track]:
        """Advance the tracker by one frame and return active (or confirmed) tracks."""
        boxes_arr, scores_arr, labels_arr = parse_detections(detections, scores, labels)
        if image_size is None and frame is not None:
            image_size = (int(frame.shape[1]), int(frame.shape[0]))

        # Advance Kalman states (and optional CMC warp in subclasses)
        self._predict_tracks(frame=frame, warp_matrix=warp_matrix)

        # Partition detections into high-confidence and low-confidence rescue bands
        high_mask = scores_arr >= self.conf_high
        low_mask = (scores_arr >= self.conf_low) & (~high_mask)

        high_boxes = boxes_arr[high_mask]
        high_scores = scores_arr[high_mask]
        high_labels = labels_arr[high_mask]

        low_boxes = boxes_arr[low_mask]
        low_scores = scores_arr[low_mask]
        low_labels = labels_arr[low_mask]

        high_feats = self._extract_features(frame, high_boxes)

        # Split tracks: confirmed/lost pool vs tentative pool
        confirmed_pool = [t for t in self.tracks if t.is_confirmed]
        tentative_pool = [t for t in self.tracks if not t.is_confirmed]

        # Stage 1: match confirmed/lost tracks against high-confidence detections
        m1, u_conf_idx, u_high_idx = self._associate(
            confirmed_pool,
            high_boxes,
            high_scores,
            high_feats,
            min_iou=self.min_iou,
        )
        matched_track_ids: set[int] = set()
        for t_i, d_i in m1:
            trk = confirmed_pool[t_i]
            feat = high_feats[d_i] if high_feats is not None else None
            self.confirmation.mark_matched(
                trk,
                bbox_xyxy=high_boxes[d_i],
                confidence=float(high_scores[d_i]),
                class_id=int(high_labels[d_i]),
                frame_idx=self.frame_idx,
                image_size=image_size,
                appearance_feat=feat,
            )
            matched_track_ids.add(trk.track_id)

        # Stage 1b: match remaining high-confidence detections to tentative tracks
        rem_high_boxes = high_boxes[u_high_idx]
        rem_high_scores = high_scores[u_high_idx]
        rem_high_labels = high_labels[u_high_idx]
        rem_high_feats = [high_feats[i] for i in u_high_idx] if high_feats is not None else None

        m1b, u_tent_idx, u_rem_high_idx = self._associate(
            tentative_pool,
            rem_high_boxes,
            rem_high_scores,
            rem_high_feats,
            min_iou=self.min_iou,
        )
        for t_i, d_i in m1b:
            trk = tentative_pool[t_i]
            feat = rem_high_feats[d_i] if rem_high_feats is not None else None
            self.confirmation.mark_matched(
                trk,
                bbox_xyxy=rem_high_boxes[d_i],
                confidence=float(rem_high_scores[d_i]),
                class_id=int(rem_high_labels[d_i]),
                frame_idx=self.frame_idx,
                image_size=image_size,
                appearance_feat=feat,
            )
            matched_track_ids.add(trk.track_id)

        # Stage 2: ByteTrack low-confidence rescue on unmatched tracks (confirmed/lost
        # plus recently-active tentative tracks that have not yet missed a frame)
        rescue_candidates: list[Track] = [confirmed_pool[i] for i in u_conf_idx]
        still_unmatched_tentative: list[Track] = []
        for i in u_tent_idx:
            t_trk = tentative_pool[i]
            if t_trk.time_since_update == 0:
                rescue_candidates.append(t_trk)
            else:
                still_unmatched_tentative.append(t_trk)

        m2, u_rescue_idx, _ = self._associate(
            rescue_candidates,
            low_boxes,
            low_scores,
            None,
            min_iou=self.second_stage_min_iou,
        )
        for t_i, d_i in m2:
            trk = rescue_candidates[t_i]
            self.confirmation.mark_matched(
                trk,
                bbox_xyxy=low_boxes[d_i],
                confidence=float(low_scores[d_i]),
                class_id=int(low_labels[d_i]),
                frame_idx=self.frame_idx,
                image_size=image_size,
            )
            matched_track_ids.add(trk.track_id)

        # Mark remaining unmatched tracks as missed and purge expired tracks
        unmatched_tracks = [rescue_candidates[i] for i in u_rescue_idx] + still_unmatched_tentative
        surviving_tracks: list[Track] = [
            t for t in self.tracks if t.track_id in matched_track_ids
        ]
        for trk in unmatched_tracks:
            if self.confirmation.mark_missed(trk, frame_idx=self.frame_idx, image_size=image_size):
                surviving_tracks.append(trk)

        # Initialize new tracks for leftover high-confidence detections
        for d_local in u_rem_high_idx:
            score_val = float(rem_high_scores[d_local])
            if score_val < self.new_track_thresh:
                continue
            feat = rem_high_feats[d_local] if rem_high_feats is not None else None
            new_trk = self.confirmation.create_track(
                track_id=self._next_track_id,
                bbox_xyxy=rem_high_boxes[d_local],
                confidence=score_val,
                class_id=int(rem_high_labels[d_local]),
                frame_idx=self.frame_idx,
                image_size=image_size,
                appearance_feat=feat,
            )
            self._next_track_id += 1
            surviving_tracks.append(new_trk)

        self.tracks = sorted(surviving_tracks, key=lambda t: t.track_id)
        self.frame_idx += 1

        if self.return_confirmed_only:
            return [t for t in self.tracks if t.state == TrackState.CONFIRMED]
        return [t for t in self.tracks if t.time_since_update == 0]
