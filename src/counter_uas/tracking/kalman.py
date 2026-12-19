"""8-state constant-velocity Kalman Filter for 2D bounding-box tracking."""

from __future__ import annotations

import numpy as np


def xyxy_to_cxcywh(bbox: np.ndarray) -> np.ndarray:
    """Convert ``[x1, y1, x2, y2]`` bounding box to ``[cx, cy, w, h]``."""
    b = np.asarray(bbox, dtype=np.float64).reshape(4)
    w = max(1e-6, float(b[2] - b[0]))
    h = max(1e-6, float(b[3] - b[1]))
    cx = float(b[0]) + 0.5 * w
    cy = float(b[1]) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert ``[cx, cy, w, h, ...]`` state vector to ``[x1, y1, x2, y2]``."""
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    cx, cy, w, h = float(s[0]), float(s[1]), max(1e-6, float(s[2])), max(1e-6, float(s[3]))
    half_w = 0.5 * w
    half_h = 0.5 * h
    return np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dtype=np.float64)


class KalmanBoxTracker:
    """8-state constant-velocity Kalman Filter over ``[cx, cy, w, h, vx, vy, vw, vh]``.

    Uses scale-adaptive process and measurement noise (standard ByteTrack/SORT
    formulation) so filtering behaves consistently across microdrones, large targets,
    and 1080p/4K resolutions.
    """

    def __init__(
        self,
        initial_bbox_xyxy: np.ndarray,
        *,
        dt: float = 1.0,
        std_weight_position: float = 1.0 / 20.0,
        std_weight_velocity: float = 1.0 / 160.0,
        min_scale: float = 1.0,
    ) -> None:
        self.dt = float(dt)
        self.std_weight_position = float(std_weight_position)
        self.std_weight_velocity = float(std_weight_velocity)
        self.min_scale = float(min_scale)

        meas = xyxy_to_cxcywh(initial_bbox_xyxy)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = meas

        # State transition matrix F (constant velocity)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # Measurement matrix H (observes [cx, cy, w, h])
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

        # Initial covariance P: moderate position uncertainty, higher velocity uncertainty
        scale = self._reference_scale(meas)
        std_init = np.array(
            [
                2.0 * self.std_weight_position * scale,
                2.0 * self.std_weight_position * scale,
                2.0 * self.std_weight_position * scale,
                2.0 * self.std_weight_position * scale,
                10.0 * self.std_weight_velocity * scale,
                10.0 * self.std_weight_velocity * scale,
                10.0 * self.std_weight_velocity * scale,
                10.0 * self.std_weight_velocity * scale,
            ],
            dtype=np.float64,
        )
        self.P = np.diag(np.square(std_init))

    def _reference_scale(self, state_or_meas: np.ndarray | None = None) -> float:
        vec = self.x if state_or_meas is None else state_or_meas
        return max(self.min_scale, float(vec[2]), float(vec[3]))

    def _process_covariance(self) -> np.ndarray:
        scale = self._reference_scale()
        std_pos = self.std_weight_position * scale
        std_vel = self.std_weight_velocity * scale
        std = np.array(
            [std_pos, std_pos, std_pos, std_pos, std_vel, std_vel, std_vel, std_vel],
            dtype=np.float64,
        )
        return np.diag(np.square(std))

    def _measurement_covariance(self) -> np.ndarray:
        scale = self._reference_scale()
        std_meas = self.std_weight_position * scale
        std = np.array([std_meas, std_meas, std_meas, std_meas], dtype=np.float64)
        return np.diag(np.square(std))

    def predict(self) -> np.ndarray:
        """Advance the state by one step and return predicted ``[x1, y1, x2, y2]``."""
        # Guard against negative predicted dimensions
        if self.x[2] + self.x[6] * self.dt <= 1e-4:
            self.x[6] = 0.0
        if self.x[3] + self.x[7] * self.dt <= 1e-4:
            self.x[7] = 0.0

        self.x = self.F @ self.x
        self.x[2] = max(1e-4, float(self.x[2]))
        self.x[3] = max(1e-4, float(self.x[3]))

        Q = self._process_covariance()
        self.P = self.F @ self.P @ self.F.T + Q
        return self.get_state_xyxy()

    def update(self, bbox_xyxy: np.ndarray) -> np.ndarray:
        """Update the filter with a matched ``[x1, y1, x2, y2]`` measurement."""
        z = xyxy_to_cxcywh(bbox_xyxy)
        R = self._measurement_covariance()

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        # Solve S @ K^T = H @ P^T for numerical stability
        K = np.linalg.solve(S.T, self.H @ self.P.T).T

        self.x = self.x + (K @ y)
        self.x[2] = max(1e-4, float(self.x[2]))
        self.x[3] = max(1e-4, float(self.x[3]))

        I_KH = np.eye(8, dtype=np.float64) - (K @ self.H)
        # Joseph form keeps covariance symmetric and positive semidefinite
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return self.get_state_xyxy()

    def apply_affine_cmc(self, warp_matrix: np.ndarray) -> None:
        """Warp state position and velocity using a 2x3 camera motion affine matrix.

        Args:
            warp_matrix: ``(2, 3)`` matrix ``[A | t]`` mapping previous-frame pixel
                coordinates to current-frame pixel coordinates.
        """
        M = np.asarray(warp_matrix, dtype=np.float64).reshape(2, 3)
        A = M[:, :2]
        t = M[:, 2]

        # Warp center position: p' = A p + t
        pos = self.x[:2].copy()
        self.x[:2] = A @ pos + t

        # Warp scale proportionally to axis stretch in A
        sx = float(np.linalg.norm(A[:, 0]))
        sy = float(np.linalg.norm(A[:, 1]))
        if sx > 1e-6:
            self.x[2] = max(1e-4, float(self.x[2]) * sx)
            self.x[6] = float(self.x[6]) * sx
        if sy > 1e-6:
            self.x[3] = max(1e-4, float(self.x[3]) * sy)
            self.x[7] = float(self.x[7]) * sy

        # Rotate/scale velocity vector without translation
        vel = self.x[4:6].copy()
        self.x[4:6] = A @ vel

        # Transform position & velocity covariance blocks by block-diagonal A
        R_cov = np.eye(8, dtype=np.float64)
        R_cov[0:2, 0:2] = A
        R_cov[2, 2] = sx if sx > 1e-6 else 1.0
        R_cov[3, 3] = sy if sy > 1e-6 else 1.0
        R_cov[4:6, 4:6] = A
        R_cov[6, 6] = sx if sx > 1e-6 else 1.0
        R_cov[7, 7] = sy if sy > 1e-6 else 1.0
        self.P = R_cov @ self.P @ R_cov.T

    def get_state_cxcywh(self) -> np.ndarray:
        """Return a copy of the ``[cx, cy, w, h]`` bounding state."""
        return self.x[:4].copy()

    def get_state_xyxy(self) -> np.ndarray:
        """Return current estimated box in ``[x1, y1, x2, y2]`` format."""
        return cxcywh_to_xyxy(self.x)

    def get_velocity(self) -> tuple[float, float]:
        """Return ``(vx, vy)`` center velocity in units per step."""
        return float(self.x[4]), float(self.x[5])

    def predict_future(self, horizon: int, *, return_boxes: bool = False) -> np.ndarray:
        """Project linear constant-velocity trajectory over ``horizon`` future steps.

        Does not mutate filter state ``self.x`` or covariance ``self.P``.

        Args:
            horizon: Number of future steps >= 1.
            return_boxes: If True, return ``(horizon, 4)`` ``[cx, cy, w, h]``;
                otherwise return ``(horizon, 2)`` ``[cx, cy]``.
        """
        if horizon <= 0:
            cols = 4 if return_boxes else 2
            return np.zeros((0, cols), dtype=np.float64)

        state = self.x.copy()
        cols = 4 if return_boxes else 2
        out = np.zeros((horizon, cols), dtype=np.float64)
        for step in range(horizon):
            state = self.F @ state
            state[2] = max(1e-4, float(state[2]))
            state[3] = max(1e-4, float(state[3]))
            out[step] = state[:cols]
        return out
