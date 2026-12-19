"""Temporal confirmation state machine and Track representation for Counter-UAS."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from counter_uas.tracking.kalman import KalmanBoxTracker, xyxy_to_cxcywh

CLASS_ID_TO_NAME: dict[int, str] = {0: "drone", 1: "bird"}


class TrackState(StrEnum):
    """Lifecycle states for a tracked target."""

    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    LOST = "LOST"


@dataclass
class Track:
    """Tracked multi-frame target with Kalman state, EMA class probs, and normalized history."""

    track_id: int
    kalman: KalmanBoxTracker
    bbox_xyxy: np.ndarray
    confidence: float
    class_id: int
    conf_drone: float
    conf_bird: float
    state: TrackState = TrackState.TENTATIVE
    is_confirmed: bool = False
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    first_frame: int = 0
    last_frame: int = 0
    first_confirmed_frame: int | None = None
    recent_hits: deque[int] = field(default_factory=lambda: deque(maxlen=7))
    _history: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=64))
    _raw_history: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=64))
    _trail_px: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=64))
    appearance_feat: np.ndarray | None = None

    @property
    def class_name(self) -> str:
        """Human-readable class label (``'drone'`` or ``'bird'``)."""
        return CLASS_ID_TO_NAME.get(self.class_id, f"class_{self.class_id}")

    @property
    def is_active(self) -> bool:
        """Whether the track was matched to a detection on the latest frame."""
        return self.time_since_update == 0

    @property
    def velocity(self) -> tuple[float, float]:
        """Estimated ``(vx, vy)`` center velocity in pixels per frame."""
        return self.kalman.get_velocity()

    @property
    def center_px(self) -> tuple[float, float]:
        """Current center ``(cx, cy)`` in pixels."""
        cx = 0.5 * float(self.bbox_xyxy[0] + self.bbox_xyxy[2])
        cy = 0.5 * float(self.bbox_xyxy[1] + self.bbox_xyxy[3])
        return cx, cy

    @property
    def history(self) -> np.ndarray:
        """Normalized ``(T, 9)`` history array in ``[0, 1]``.

        Columns: ``[cx, cy, w, h, vx, vy, aspect_ratio, conf_drone, conf_bird]``, where
        ``cx, cy, w, h`` are divided by ``(img_w, img_h)``, ``vx, vy`` are mapped via
        ``0.5 + 0.5 * clip(v / (0.1 * dim), -1, 1)``, and ``aspect_ratio = w / (w + h)``.
        """
        if not self._history:
            return np.zeros((0, 9), dtype=np.float32)
        return np.stack(list(self._history), axis=0).astype(np.float32)

    @property
    def raw_history(self) -> np.ndarray:
        """Unnormalized pixel/ratio ``(T, 9)`` history array.

        Columns: ``[cx_px, cy_px, w_px, h_px, vx_px, vy_px, w/h, conf_drone, conf_bird]``.
        """
        if not self._raw_history:
            return np.zeros((0, 9), dtype=np.float32)
        return np.stack(list(self._raw_history), axis=0).astype(np.float32)

    @property
    def trail_px(self) -> np.ndarray:
        """Historical ``(T, 2)`` center coordinates in pixels for HUD trail rendering."""
        if not self._trail_px:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(list(self._trail_px), dtype=np.float32)

    def predict_future(self, horizon: int, *, return_boxes: bool = False) -> np.ndarray:
        """Linear constant-velocity Kalman projection for ``horizon`` future frames."""
        return self.kalman.predict_future(horizon, return_boxes=return_boxes)


class TemporalConfirmationFilter:
    """Temporal confirmation state machine (``TENTATIVE -> CONFIRMED -> LOST``).

    Requires ``confirm_hits`` matched detections within the last ``confirm_window``
    frames (e.g. ``5/7``) before confirming a track, and maintains an exponential
    moving average (EMA) of ``drone`` vs ``bird`` confidence to suppress single-frame
    glitches and transient 1-2 frame false positives.
    """

    def __init__(
        self,
        *,
        confirm_hits: int = 5,
        confirm_window: int = 7,
        max_age: int = 30,
        tentative_max_age: int | None = None,
        class_ema_alpha: float = 0.35,
        history_maxlen: int = 64,
        velocity_norm_scale: float = 0.10,
    ) -> None:
        if confirm_hits < 1:
            raise ValueError(f"confirm_hits must be >= 1, got {confirm_hits}")
        if confirm_window < confirm_hits:
            raise ValueError(
                f"confirm_window ({confirm_window}) must be >= confirm_hits ({confirm_hits})"
            )
        if not (0.0 < class_ema_alpha <= 1.0):
            raise ValueError(f"class_ema_alpha must be in (0, 1], got {class_ema_alpha}")

        self.confirm_hits = int(confirm_hits)
        self.confirm_window = int(confirm_window)
        self.max_age = int(max_age)
        self.tentative_max_age = (
            int(tentative_max_age) if tentative_max_age is not None else int(confirm_window)
        )
        self.class_ema_alpha = float(class_ema_alpha)
        self.history_maxlen = int(history_maxlen)
        self.velocity_norm_scale = float(velocity_norm_scale)

    def _append_history(
        self,
        track: Track,
        image_size: tuple[int, int] | None,
    ) -> None:
        cx, cy, w, h = xyxy_to_cxcywh(track.bbox_xyxy)
        vx, vy = track.kalman.get_velocity()
        aspect_raw = w / max(h, 1e-6)
        raw_vec = np.array(
            [cx, cy, w, h, vx, vy, aspect_raw, track.conf_drone, track.conf_bird],
            dtype=np.float32,
        )
        track._raw_history.append(raw_vec)
        track._trail_px.append((float(cx), float(cy)))

        if image_size is not None:
            img_w = max(1.0, float(image_size[0]))
            img_h = max(1.0, float(image_size[1]))
        else:
            img_w = max(1.0, float(cx + w))
            img_h = max(1.0, float(cy + h))

        v_scale_x = max(1.0, img_w * self.velocity_norm_scale)
        v_scale_y = max(1.0, img_h * self.velocity_norm_scale)

        cx_norm = float(np.clip(cx / img_w, 0.0, 1.0))
        cy_norm = float(np.clip(cy / img_h, 0.0, 1.0))
        w_norm = float(np.clip(w / img_w, 0.0, 1.0))
        h_norm = float(np.clip(h / img_h, 0.0, 1.0))
        vx_norm = float(np.clip(0.5 + 0.5 * (vx / v_scale_x), 0.0, 1.0))
        vy_norm = float(np.clip(0.5 + 0.5 * (vy / v_scale_y), 0.0, 1.0))
        aspect_norm = float(np.clip(w / max(w + h, 1e-6), 0.0, 1.0))

        norm_vec = np.array(
            [
                cx_norm,
                cy_norm,
                w_norm,
                h_norm,
                vx_norm,
                vy_norm,
                aspect_norm,
                float(np.clip(track.conf_drone, 0.0, 1.0)),
                float(np.clip(track.conf_bird, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        track._history.append(norm_vec)

    def create_track(
        self,
        *,
        track_id: int,
        bbox_xyxy: np.ndarray,
        confidence: float,
        class_id: int,
        frame_idx: int,
        image_size: tuple[int, int] | None = None,
        appearance_feat: np.ndarray | None = None,
    ) -> Track:
        """Initialize a new Track and evaluate immediate confirmation (if ``confirm_hits == 1``)."""
        bbox = np.asarray(bbox_xyxy, dtype=np.float64).reshape(4)
        kalman = KalmanBoxTracker(bbox)
        conf_val = float(np.clip(confidence, 0.0, 1.0))
        obs_drone = conf_val if int(class_id) == 0 else 0.0
        obs_bird = conf_val if int(class_id) == 1 else 0.0

        recent_hits: deque[int] = deque([1], maxlen=self.confirm_window)
        confirmed_now = len(recent_hits) >= self.confirm_hits
        state = TrackState.CONFIRMED if confirmed_now else TrackState.TENTATIVE

        track = Track(
            track_id=int(track_id),
            kalman=kalman,
            bbox_xyxy=kalman.get_state_xyxy(),
            confidence=conf_val,
            class_id=0 if obs_drone >= obs_bird else 1,
            conf_drone=obs_drone,
            conf_bird=obs_bird,
            state=state,
            is_confirmed=confirmed_now,
            age=1,
            hits=1,
            time_since_update=0,
            first_frame=int(frame_idx),
            last_frame=int(frame_idx),
            first_confirmed_frame=int(frame_idx) if confirmed_now else None,
            recent_hits=recent_hits,
            _history=deque(maxlen=self.history_maxlen),
            _raw_history=deque(maxlen=self.history_maxlen),
            _trail_px=deque(maxlen=self.history_maxlen),
            appearance_feat=appearance_feat,
        )
        self._append_history(track, image_size)
        return track

    def mark_matched(
        self,
        track: Track,
        *,
        bbox_xyxy: np.ndarray,
        confidence: float,
        class_id: int,
        frame_idx: int,
        image_size: tuple[int, int] | None = None,
        appearance_feat: np.ndarray | None = None,
    ) -> Track:
        """Update a track with a matched detection and evaluate confirmation."""
        bbox = np.asarray(bbox_xyxy, dtype=np.float64).reshape(4)
        track.bbox_xyxy = track.kalman.update(bbox)

        conf_val = float(np.clip(confidence, 0.0, 1.0))
        obs_drone = conf_val if int(class_id) == 0 else 0.0
        obs_bird = conf_val if int(class_id) == 1 else 0.0

        a = self.class_ema_alpha
        track.conf_drone = float((1.0 - a) * track.conf_drone + a * obs_drone)
        track.conf_bird = float((1.0 - a) * track.conf_bird + a * obs_bird)
        track.class_id = 0 if track.conf_drone >= track.conf_bird else 1
        track.confidence = conf_val

        track.age += 1
        track.hits += 1
        track.time_since_update = 0
        track.last_frame = int(frame_idx)
        track.recent_hits.append(1)

        if appearance_feat is not None:
            if track.appearance_feat is None:
                track.appearance_feat = appearance_feat
            else:
                blended = 0.8 * track.appearance_feat + 0.2 * appearance_feat
                norm = float(np.linalg.norm(blended))
                track.appearance_feat = blended / norm if norm > 1e-8 else blended

        if not track.is_confirmed and sum(track.recent_hits) >= self.confirm_hits:
            track.is_confirmed = True
            track.first_confirmed_frame = int(frame_idx)

        track.state = TrackState.CONFIRMED if track.is_confirmed else TrackState.TENTATIVE
        self._append_history(track, image_size)
        return track

    def mark_missed(
        self,
        track: Track,
        *,
        frame_idx: int,
        image_size: tuple[int, int] | None = None,
    ) -> bool:
        """Advance an unmatched track via Kalman prediction.

        Returns:
            ``True`` if the track should be kept alive, ``False`` if it expired
            and should be purged.
        """
        track.bbox_xyxy = track.kalman.get_state_xyxy()
        track.age += 1
        track.time_since_update += 1
        track.last_frame = int(frame_idx)
        track.recent_hits.append(0)

        if track.is_confirmed:
            track.state = TrackState.LOST
            keep = track.time_since_update <= self.max_age
        else:
            track.state = TrackState.TENTATIVE
            keep = track.time_since_update <= self.tentative_max_age

        if keep:
            self._append_history(track, image_size)
        return keep
