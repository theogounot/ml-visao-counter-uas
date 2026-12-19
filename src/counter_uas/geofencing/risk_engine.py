"""Probabilistic geofence risk engine (CFM intrusion probability, TTI, Kalman baseline)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from counter_uas.geofencing.zones import GeofenceManager


class ThreatLevel(StrEnum):
    """Deterministic threat severity levels for C2 alerting and telemetry."""

    INFO = "INFO"
    MONITORING = "MONITORING"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

    @property
    def priority(self) -> int:
        """Numeric severity ranking for prioritizing targets in HUD PiP and logs."""
        return {
            ThreatLevel.INFO: 0,
            ThreatLevel.MONITORING: 1,
            ThreatLevel.WARNING: 2,
            ThreatLevel.CRITICAL: 3,
        }[self]


@dataclass(frozen=True)
class RiskAssessment:
    """Auditable per-track geofence intrusion and threat assessment."""

    track_id: int
    cls_name: str
    p_drone: float
    threat_level: ThreatLevel
    in_buffer_zone: bool
    in_critical_zone: bool
    p_intrusion: float
    p_buffer_intrusion: float
    tti_sec: float | None
    tti_critical_sec: float | None
    tti_buffer_sec: float | None
    kalman_intrusion_critical: bool
    kalman_intrusion_buffer: bool
    kalman_tti_sec: float | None
    near_geofence: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment to JSON-friendly dictionary."""
        return {
            "track_id": self.track_id,
            "cls_name": self.cls_name,
            "p_drone": float(self.p_drone),
            "threat_level": str(self.threat_level),
            "in_buffer_zone": self.in_buffer_zone,
            "in_critical_zone": self.in_critical_zone,
            "p_intrusion": float(self.p_intrusion),
            "p_buffer_intrusion": float(self.p_buffer_intrusion),
            "tti_sec": float(self.tti_sec) if self.tti_sec is not None else None,
            "tti_critical_sec": (
                float(self.tti_critical_sec) if self.tti_critical_sec is not None else None
            ),
            "tti_buffer_sec": (
                float(self.tti_buffer_sec) if self.tti_buffer_sec is not None else None
            ),
            "kalman_intrusion_critical": self.kalman_intrusion_critical,
            "kalman_intrusion_buffer": self.kalman_intrusion_buffer,
            "kalman_tti_sec": (
                float(self.kalman_tti_sec) if self.kalman_tti_sec is not None else None
            ),
            "near_geofence": self.near_geofence,
            "reason": self.reason,
        }


def displacements_to_absolute(
    current_xy: tuple[float, float] | np.ndarray,
    displacements: np.ndarray,
) -> np.ndarray:
    """Convert relative future displacements ``(..., H, 2)`` into absolute ``[0, 1]`` positions.

    Supports either cumulative displacements from ``current_xy`` or per-step deltas when
    called appropriately. By convention (matching LiFT-Track CFM), ``displacements`` are
    cumulative offsets ``y_h - current_xy``.
    """
    cur = np.asarray(current_xy, dtype=np.float64).reshape(2)
    disp = np.asarray(displacements, dtype=np.float64)
    if disp.ndim == 2:
        return np.clip(cur[None, :] + disp, 0.0, 1.0)
    if disp.ndim == 3:
        return np.clip(cur[None, None, :] + disp, 0.0, 1.0)
    raise ValueError(f"Expected 2D or 3D displacement array, got shape {disp.shape}")


def _first_intersection_time(
    points_xy: np.ndarray,
    polygon: Polygon,
    dt_sec: float,
) -> float | None:
    """Compute earliest time (in seconds from t=0 at ``points_xy[0]``) entering ``polygon``.

    Checks segment intersections along consecutive waypoints so fast targets cannot tunnel
    through narrow polygons between discrete future steps.
    """
    if len(points_xy) == 0:
        return None
    p0 = Point(float(points_xy[0, 0]), float(points_xy[0, 1]))
    if polygon.covers(p0):
        return 0.0

    for idx in range(len(points_xy) - 1):
        a = points_xy[idx]
        b = points_xy[idx + 1]
        if np.allclose(a, b):
            if polygon.covers(Point(float(b[0]), float(b[1]))):
                return float((idx + 1) * dt_sec)
            continue
        seg = LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
        if not seg.intersects(polygon):
            continue
        inter = seg.intersection(polygon)
        if inter.is_empty:
            continue
        # Project intersection onto segment [0, 1] to find earliest contact fraction
        min_frac = 1.0
        dx = float(b[0] - a[0])
        dy = float(b[1] - a[1])
        denom = dx * dx + dy * dy
        if denom <= 1e-12:
            min_frac = 0.0
        else:
            coords = _extract_coords(inter)
            for cx, cy in coords:
                frac = ((cx - float(a[0])) * dx + (cy - float(a[1])) * dy) / denom
                min_frac = min(min_frac, float(np.clip(frac, 0.0, 1.0)))
        return float((idx + min_frac) * dt_sec)
    return None


def _extract_coords(geom: Any) -> list[tuple[float, float]]:
    if geom.is_empty:
        return []
    if hasattr(geom, "coords"):
        return [(float(c[0]), float(c[1])) for c in geom.coords]
    if hasattr(geom, "geoms"):
        pts: list[tuple[float, float]] = []
        for sub in geom.geoms:
            pts.extend(_extract_coords(sub))
        return pts
    return []


class RiskEngine:
    """Computes probabilistic geofence intrusion metrics and deterministic threat severity."""

    def __init__(
        self,
        geofence: GeofenceManager,
        *,
        fps: float = 30.0,
        step_dt_sec: float | None = None,
        warning_tti_sec: float = 5.0,
        critical_tti_sec: float = 2.0,
        warning_intrusion_prob: float = 0.35,
        critical_intrusion_prob: float = 0.70,
        near_margin: float = 0.08,
    ) -> None:
        if fps <= 0.0 and step_dt_sec is None:
            raise ValueError(f"fps must be positive, got {fps}")
        self.geofence = geofence
        self.fps = float(fps)
        self.dt_sec = float(step_dt_sec) if step_dt_sec is not None else (1.0 / float(fps))
        self.warning_tti_sec = float(warning_tti_sec)
        self.critical_tti_sec = float(critical_tti_sec)
        self.warning_intrusion_prob = float(warning_intrusion_prob)
        self.critical_intrusion_prob = float(critical_intrusion_prob)
        self.near_margin = float(near_margin)

    @classmethod
    def from_config(cls, geofence: GeofenceManager, cfg: dict[str, Any], fps: float = 30.0) -> RiskEngine:
        """Instantiate RiskEngine from pipeline YAML configuration."""
        gf = cfg.get("geofencing", cfg)
        return cls(
            geofence=geofence,
            fps=fps,
            step_dt_sec=gf.get("step_dt_sec"),
            warning_tti_sec=float(gf.get("warning_tti_sec", 5.0)),
            critical_tti_sec=float(gf.get("critical_tti_sec", 2.0)),
            warning_intrusion_prob=float(gf.get("warning_intrusion_prob", 0.35)),
            critical_intrusion_prob=float(gf.get("critical_intrusion_prob", 0.70)),
            near_margin=float(gf.get("near_margin", 0.08)),
        )

    def assess_track(
        self,
        *,
        track_id: int,
        current_xy: tuple[float, float] | np.ndarray,
        cls_name: str,
        p_drone: float,
        cfm_trajectories: np.ndarray | None = None,
        kalman_trajectory: np.ndarray | None = None,
        velocity_xy: tuple[float, float] | None = None,
        horizon_len: int = 15,
    ) -> RiskAssessment:
        """Evaluate probabilistic intrusion, TTI, Kalman baseline, and ThreatLevel for one track.

        Args:
            track_id: Unique active track identifier.
            current_xy: Current normalized center ``(cx, cy)`` in ``[0, 1]``.
            cls_name: Confirmed class name (``"drone"`` or ``"bird"``).
            p_drone: Temporal drone probability in ``[0, 1]``.
            cfm_trajectories: Optional ``(M, H, 2)`` array of absolute normalized future points.
            kalman_trajectory: Optional ``(H, 2)`` array of absolute normalized Kalman points.
            velocity_xy: Optional normalized velocity ``(vx, vy)`` per step for Kalman fallback.
            horizon_len: Horizon steps when synthesizing Kalman ray from ``velocity_xy``.
        """
        cur = np.asarray(current_xy, dtype=np.float64).reshape(2)
        cx, cy = float(cur[0]), float(cur[1])

        in_critical = self.geofence.contains_critical(cx, cy)
        in_buffer = self.geofence.contains_buffer(cx, cy)
        near_gf = self.geofence.is_near_geofence(cx, cy, margin=self.near_margin)

        # Build Kalman linear trajectory baseline if not explicitly supplied
        if kalman_trajectory is not None:
            kalman_pts = np.asarray(kalman_trajectory, dtype=np.float64).reshape(-1, 2)
        elif velocity_xy is not None:
            vx, vy = float(velocity_xy[0]), float(velocity_xy[1])
            steps = np.arange(1, max(1, horizon_len) + 1, dtype=np.float64)[:, None]
            kalman_pts = np.clip(cur[None, :] + steps * np.array([[vx, vy]]), 0.0, 1.0)
        else:
            kalman_pts = np.repeat(cur[None, :], max(1, horizon_len), axis=0)

        kalman_path = np.vstack([cur[None, :], kalman_pts])
        kalman_tti_crit = _first_intersection_time(
            kalman_path, self.geofence.critical_zone.polygon_norm, self.dt_sec
        )
        kalman_tti_buf = _first_intersection_time(
            kalman_path, self.geofence.buffer_zone.polygon_norm, self.dt_sec
        )
        kalman_intrusion_crit = kalman_tti_crit is not None
        kalman_intrusion_buf = kalman_tti_buf is not None
        kalman_tti = kalman_tti_crit if kalman_tti_crit is not None else kalman_tti_buf

        # Evaluate CFM M-trajectory cone (or fall back to single Kalman trajectory)
        if cfm_trajectories is not None and len(cfm_trajectories) > 0:
            trajs = np.asarray(cfm_trajectories, dtype=np.float64)
            if trajs.ndim == 2:
                trajs = trajs[None, :, :]
        else:
            trajs = kalman_pts[None, :, :]

        num_samples = trajs.shape[0]
        crit_times: list[float] = []
        buf_times: list[float] = []

        crit_poly = self.geofence.critical_zone.polygon_norm
        buf_poly = self.geofence.buffer_zone.polygon_norm

        for m in range(num_samples):
            full_path = np.vstack([cur[None, :], trajs[m]])
            t_c = _first_intersection_time(full_path, crit_poly, self.dt_sec)
            if t_c is not None:
                crit_times.append(t_c)
            t_b = _first_intersection_time(full_path, buf_poly, self.dt_sec)
            if t_b is not None:
                buf_times.append(t_b)

        p_intrusion_crit = float(len(crit_times) / num_samples)
        p_intrusion_buf = float(len(buf_times) / num_samples)
        tti_crit = float(np.median(crit_times)) if crit_times else None
        tti_buf = float(np.median(buf_times)) if buf_times else None
        tti_effective = tti_crit if tti_crit is not None else tti_buf

        # Deterministic, auditable Threat Severity rules
        normalized_cls = cls_name.strip().lower()
        if normalized_cls == "bird":
            threat_level = ThreatLevel.INFO
            reason = "confirmed_bird_rejected"
        elif in_critical:
            threat_level = ThreatLevel.CRITICAL
            reason = "inside_critical_zone"
        elif p_intrusion_crit >= self.critical_intrusion_prob:
            threat_level = ThreatLevel.CRITICAL
            reason = f"p_intrusion={p_intrusion_crit:.2f}>={self.critical_intrusion_prob:.2f}"
        elif tti_crit is not None and tti_crit <= self.critical_tti_sec:
            threat_level = ThreatLevel.CRITICAL
            reason = f"tti_critical={tti_crit:.2f}s<={self.critical_tti_sec:.2f}s"
        elif in_buffer:
            threat_level = ThreatLevel.WARNING
            reason = "inside_buffer_zone"
        elif p_intrusion_crit >= self.warning_intrusion_prob:
            threat_level = ThreatLevel.WARNING
            reason = f"p_intrusion={p_intrusion_crit:.2f}>={self.warning_intrusion_prob:.2f}"
        elif p_intrusion_buf >= self.warning_intrusion_prob:
            threat_level = ThreatLevel.WARNING
            reason = f"p_buffer_intrusion={p_intrusion_buf:.2f}>={self.warning_intrusion_prob:.2f}"
        elif tti_effective is not None and tti_effective <= self.warning_tti_sec:
            threat_level = ThreatLevel.WARNING
            reason = f"tti={tti_effective:.2f}s<={self.warning_tti_sec:.2f}s"
        else:
            threat_level = ThreatLevel.MONITORING
            reason = "outside_zones_low_risk"

        return RiskAssessment(
            track_id=int(track_id),
            cls_name=normalized_cls,
            p_drone=float(p_drone),
            threat_level=threat_level,
            in_buffer_zone=in_buffer,
            in_critical_zone=in_critical,
            p_intrusion=p_intrusion_crit,
            p_buffer_intrusion=p_intrusion_buf,
            tti_sec=tti_effective,
            tti_critical_sec=tti_crit,
            tti_buffer_sec=tti_buf,
            kalman_intrusion_critical=kalman_intrusion_crit,
            kalman_intrusion_buffer=kalman_intrusion_buf,
            kalman_tti_sec=kalman_tti,
            near_geofence=near_gf,
            reason=reason,
        )
