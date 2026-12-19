"""Multi-object tracking, Kalman filtering, CMC, temporal confirmation, and MOT metrics."""

from counter_uas.tracking.botsort import BoTSORT, CameraMotionCompensator
from counter_uas.tracking.bytetrack import ByteTrack, hungarian_iou_match, parse_detections
from counter_uas.tracking.kalman import KalmanBoxTracker, cxcywh_to_xyxy, xyxy_to_cxcywh
from counter_uas.tracking.mot_metrics import (
    MOTFrameData,
    MOTSequenceInput,
    aggregate_mot_sequences,
    evaluate_mot_sequence,
)
from counter_uas.tracking.state_machine import (
    TemporalConfirmationFilter,
    Track,
    TrackState,
)

__all__ = [
    "BoTSORT",
    "ByteTrack",
    "CameraMotionCompensator",
    "KalmanBoxTracker",
    "MOTFrameData",
    "MOTSequenceInput",
    "TemporalConfirmationFilter",
    "Track",
    "TrackState",
    "aggregate_mot_sequences",
    "cxcywh_to_xyxy",
    "evaluate_mot_sequence",
    "hungarian_iou_match",
    "parse_detections",
    "xyxy_to_cxcywh",
]
