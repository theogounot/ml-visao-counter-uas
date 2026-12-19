"""C2 Tactical HUD Renderer for Counter-UAS surveillance streams."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from counter_uas.geofencing.risk_engine import ThreatLevel
from counter_uas.geofencing.zones import GeofenceManager

# RGB color palette for aerospace / defense C2 console aesthetic
THREAT_COLORS_RGB: dict[ThreatLevel, tuple[int, int, int]] = {
    ThreatLevel.INFO: (56, 189, 248),       # Cyan / sky blue (confirmed bird)
    ThreatLevel.MONITORING: (16, 185, 129), # Emerald green
    ThreatLevel.WARNING: (245, 158, 11),    # Amber
    ThreatLevel.CRITICAL: (239, 68, 68),    # Bright tactical red
}

PANEL_BG_RGB: tuple[int, int, int] = (10, 16, 28)
PANEL_BORDER_RGB: tuple[int, int, int] = (56, 82, 118)
TEXT_PRIMARY_RGB: tuple[int, int, int] = (238, 244, 252)
TEXT_MUTED_RGB: tuple[int, int, int] = (148, 163, 184)
KALMAN_COLOR_RGB: tuple[int, int, int] = (203, 213, 225)


@dataclass(frozen=True)
class HUDTargetOverlay:
    """Visual payload for a single tracked target rendered on the tactical HUD."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    cls_name: str
    confidence: float
    p_drone: float
    threat_level: ThreatLevel
    k_loops: int
    p_intrusion: float
    tti_sec: float | None = None
    history_xy: np.ndarray | None = None          # (T, 2) normalized [0, 1]
    cfm_trajectories: np.ndarray | None = None    # (M, H, 2) normalized [0, 1]
    kalman_trajectory: np.ndarray | None = None   # (H, 2) normalized [0, 1]


@dataclass(frozen=True)
class HUDFrameTelemetry:
    """Frame-level C2 telemetry bar metadata."""

    frame_idx: int
    modality: str = "RGB"
    mode_label: str = "Full"
    fps: float = 0.0
    latency_ms: float = 0.0
    confirmed_targets: int = 0
    tentative_targets: int = 0
    denoising_mode: str = "none"
    sahi_passes: int = 1
    extra_note: str = ""


@dataclass
class TacticalHUDRenderer:
    """Renders defense-console HUD overlays onto RGB video frames."""

    geofence: GeofenceManager | None = None
    draw_geofences: bool = True
    draw_cfm_cone: bool = True
    draw_kalman_baseline: bool = True
    draw_pip_crop: bool = True
    draw_telemetry_panel: bool = True
    pip_size: tuple[int, int] = (220, 165)
    pip_zoom: int = 4
    font_scale: float = 0.50
    _scale_cache: dict[str, int] = field(default_factory=dict, repr=False)

    def render(
        self,
        frame_rgb: np.ndarray,
        targets: Sequence[HUDTargetOverlay],
        telemetry: HUDFrameTelemetry,
    ) -> np.ndarray:
        """Render full tactical HUD onto an RGB uint8 HWC frame and return a new RGB array."""
        canvas = np.ascontiguousarray(frame_rgb, dtype=np.uint8).copy()
        h, w = canvas.shape[:2]
        if h < 32 or w < 32:
            return canvas

        if self.draw_geofences and self.geofence is not None:
            self._draw_geofence_zones(canvas)

        # Draw trajectories/cones underneath boxes for clean layering
        for target in targets:
            color = THREAT_COLORS_RGB.get(target.threat_level, THREAT_COLORS_RGB[ThreatLevel.MONITORING])
            self._draw_history_trail(canvas, target.history_xy, color)
            if self.draw_cfm_cone and target.cfm_trajectories is not None:
                self._draw_cfm_cone(canvas, target, color)
            if self.draw_kalman_baseline and target.kalman_trajectory is not None:
                self._draw_kalman_line(canvas, target)

        for target in targets:
            self._draw_target_box(canvas, target)

        if self.draw_pip_crop and targets:
            priority_target = self._select_priority_target(targets)
            if priority_target is not None:
                self._draw_pip_inset(canvas, frame_rgb, priority_target)

        if self.draw_telemetry_panel:
            self._draw_telemetry_bar(canvas, targets, telemetry)

        return canvas

    def _norm_to_px(self, pts_norm: np.ndarray, width: int, height: int) -> np.ndarray:
        pts = np.asarray(pts_norm, dtype=np.float64).reshape(-1, 2)
        px = np.empty((len(pts), 2), dtype=np.int32)
        px[:, 0] = np.clip(np.round(pts[:, 0] * (width - 1)), 0, width - 1).astype(np.int32)
        px[:, 1] = np.clip(np.round(pts[:, 1] * (height - 1)), 0, height - 1).astype(np.int32)
        return px

    def _draw_dashed_polygon(
        self,
        canvas: np.ndarray,
        pts: np.ndarray,
        color: tuple[int, int, int],
        thickness: int = 2,
        dash_len: int = 12,
        gap_len: int = 8,
    ) -> None:
        n = len(pts)
        for i in range(n):
            p1 = pts[i].astype(np.float64)
            p2 = pts[(i + 1) % n].astype(np.float64)
            diff = p2 - p1
            dist = float(np.hypot(diff[0], diff[1]))
            if dist < 1.0:
                continue
            direction = diff / dist
            pos = 0.0
            while pos < dist:
                end = min(dist, pos + dash_len)
                a = tuple(np.round(p1 + direction * pos).astype(int))
                b = tuple(np.round(p1 + direction * end).astype(int))
                cv2.line(canvas, a, b, color, thickness, lineType=cv2.LINE_AA)
                pos += dash_len + gap_len

    def _draw_geofence_zones(self, canvas: np.ndarray) -> None:
        assert self.geofence is not None
        h, w = canvas.shape[:2]
        overlay = canvas.copy()

        buf_pts = self.geofence.buffer_zone.to_pixel_coords(w, h)
        crit_pts = self.geofence.critical_zone.to_pixel_coords(w, h)

        amber = THREAT_COLORS_RGB[ThreatLevel.WARNING]
        red = THREAT_COLORS_RGB[ThreatLevel.CRITICAL]

        cv2.fillPoly(overlay, [buf_pts], amber)
        cv2.fillPoly(overlay, [crit_pts], red)
        cv2.addWeighted(overlay, 0.11, canvas, 0.89, 0.0, dst=canvas)

        self._draw_dashed_polygon(canvas, buf_pts, amber, thickness=max(1, w // 480))
        cv2.polylines(canvas, [crit_pts], isClosed=True, color=red, thickness=max(2, w // 420), lineType=cv2.LINE_AA)

        # Zone corner tags
        res_factor = max(0.75, w / 1280.0)
        bx, by = int(buf_pts[:, 0].min()) + int(6 * res_factor), int(buf_pts[:, 1].min()) + int(18 * res_factor)
        cx, cy = int(crit_pts[:, 0].min()) + int(6 * res_factor), int(crit_pts[:, 1].min()) + int(20 * res_factor)
        scale = max(0.40, 0.50 * res_factor)
        thick_txt = max(1, int(round(res_factor)))
        cv2.putText(canvas, "BUFFER ZONE", (bx, min(h - 8, by)), cv2.FONT_HERSHEY_SIMPLEX, scale, amber, thick_txt, cv2.LINE_AA)
        cv2.putText(canvas, "NO-FLY / CRITICAL", (cx, min(h - 8, cy)), cv2.FONT_HERSHEY_SIMPLEX, scale, red, max(2, thick_txt), cv2.LINE_AA)

    def _draw_history_trail(
        self,
        canvas: np.ndarray,
        history_xy: np.ndarray | None,
        color: tuple[int, int, int],
    ) -> None:
        if history_xy is None or len(history_xy) < 2:
            return
        h, w = canvas.shape[:2]
        pts = self._norm_to_px(history_xy, w, h)
        n = len(pts)
        for i in range(n - 1):
            alpha = 0.25 + 0.75 * ((i + 1) / max(1, n - 1))
            seg_color = tuple(int(c * alpha) for c in color)
            thickness = 1 if alpha < 0.6 else 2
            cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), seg_color, thickness, lineType=cv2.LINE_AA)

    def _draw_cfm_cone(
        self,
        canvas: np.ndarray,
        target: HUDTargetOverlay,
        color: tuple[int, int, int],
    ) -> None:
        trajs = np.asarray(target.cfm_trajectories, dtype=np.float64)
        if trajs.ndim != 3 or trajs.shape[0] == 0 or trajs.shape[1] == 0:
            return
        h, w = canvas.shape[:2]
        x1, y1, x2, y2 = target.bbox_xyxy
        cx_norm = float(np.clip(0.5 * (x1 + x2) / max(1, w), 0.0, 1.0))
        cy_norm = float(np.clip(0.5 * (y1 + y2) / max(1, h), 0.0, 1.0))
        origin_px = self._norm_to_px(np.array([[cx_norm, cy_norm]]), w, h)[0]

        # Build shaded envelope across trajectories at each future step using convex hull
        all_pts_px = [origin_px]
        sample_px_list: list[np.ndarray] = []
        for m in range(trajs.shape[0]):
            path_px = np.vstack([origin_px[None, :], self._norm_to_px(trajs[m], w, h)])
            sample_px_list.append(path_px)
            all_pts_px.extend(path_px[1:].tolist())

        overlay = canvas.copy()
        if len(all_pts_px) >= 3:
            hull = cv2.convexHull(np.array(all_pts_px, dtype=np.int32))
            cv2.fillConvexPoly(overlay, hull, color, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, dst=canvas)

        # Draw individual sampled ODE paths + mean trajectory
        res_factor = max(0.75, w / 1280.0)
        sample_thick = max(1, int(round(0.8 * res_factor)))
        mean_thick = max(2, int(round(1.6 * res_factor)))
        line_overlay = canvas.copy()
        for path_px in sample_px_list:
            cv2.polylines(line_overlay, [path_px], isClosed=False, color=color, thickness=sample_thick, lineType=cv2.LINE_AA)
        cv2.addWeighted(line_overlay, 0.48, canvas, 0.52, 0.0, dst=canvas)

        mean_traj = np.mean(trajs, axis=0)
        mean_px = np.vstack([origin_px[None, :], self._norm_to_px(mean_traj, w, h)])
        cv2.polylines(canvas, [mean_px], isClosed=False, color=color, thickness=mean_thick, lineType=cv2.LINE_AA)
        cv2.circle(canvas, tuple(mean_px[-1]), max(3, int(round(3.5 * res_factor))), color, -1, lineType=cv2.LINE_AA)

    def _draw_kalman_line(self, canvas: np.ndarray, target: HUDTargetOverlay) -> None:
        assert target.kalman_trajectory is not None
        if len(target.kalman_trajectory) == 0:
            return
        h, w = canvas.shape[:2]
        x1, y1, x2, y2 = target.bbox_xyxy
        cx_norm = float(np.clip(0.5 * (x1 + x2) / max(1, w), 0.0, 1.0))
        cy_norm = float(np.clip(0.5 * (y1 + y2) / max(1, h), 0.0, 1.0))
        pts = np.vstack([np.array([[cx_norm, cy_norm]]), target.kalman_trajectory])
        px = self._norm_to_px(pts, w, h)
        for i in range(len(px) - 1):
            if i % 2 == 0:
                cv2.line(canvas, tuple(px[i]), tuple(px[i + 1]), KALMAN_COLOR_RGB, 1, lineType=cv2.LINE_AA)

    def _draw_target_box(self, canvas: np.ndarray, target: HUDTargetOverlay) -> None:
        h, w = canvas.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in target.bbox_xyxy]
        x1 = int(np.clip(x1, 0, w - 2))
        y1 = int(np.clip(y1, 0, h - 2))
        x2 = int(np.clip(x2, x1 + 2, w - 1))
        y2 = int(np.clip(y2, y1 + 2, h - 1))

        res_factor = max(0.75, w / 1280.0)
        box_pad = int(round(3 * res_factor)) if (x2 - x1) < 60 else 0
        dx1 = max(0, x1 - box_pad)
        dy1 = max(0, y1 - box_pad)
        dx2 = min(w - 1, x2 + box_pad)
        dy2 = min(h - 1, y2 + box_pad)

        color = THREAT_COLORS_RGB.get(target.threat_level, THREAT_COLORS_RGB[ThreatLevel.MONITORING])
        cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, max(1, int(round(res_factor * 0.9))), lineType=cv2.LINE_AA)

        # Tactical corner brackets
        bw = max(8, dx2 - dx1)
        bh = max(8, dy2 - dy1)
        blen = max(int(round(10 * res_factor)), min(int(round(28 * res_factor)), int(0.32 * min(bw, bh))))
        thick = max(2, int(round(1.6 * res_factor))) if target.threat_level in {ThreatLevel.MONITORING, ThreatLevel.INFO} else max(3, int(round(2.2 * res_factor)))

        corners = [
            ((dx1, dy1), (dx1 + blen, dy1), (dx1, dy1 + blen)),
            ((dx2, dy1), (dx2 - blen, dy1), (dx2, dy1 + blen)),
            ((dx1, dy2), (dx1 + blen, dy2), (dx1, dy2 - blen)),
            ((dx2, dy2), (dx2 - blen, dy2), (dx2, dy2 - blen)),
        ]
        for corner, p_h, p_v in corners:
            cv2.line(canvas, corner, p_h, color, thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, corner, p_v, color, thick, lineType=cv2.LINE_AA)

        # Top badge: #ID CLS CONF | K=X
        scale = max(0.40, 0.46 * res_factor)
        txt_thick = max(1, int(round(res_factor)))
        label = (
            f"#{target.track_id} {target.cls_name.upper()} "
            f"{target.confidence:.2f} | K={target.k_loops}"
        )
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, txt_thick)
        pad = max(4, int(round(5 * res_factor)))
        by2 = max(th + 2 * pad, dy1 - pad)
        by1 = max(0, by2 - th - 2 * pad)
        bx1 = min(dx1, max(0, w - tw - 2 * pad - 2))
        bx2 = min(w - 1, bx1 + tw + 2 * pad)

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), PANEL_BG_RGB, -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, max(1, int(round(0.8 * res_factor))))
        cv2.putText(
            canvas,
            label,
            (bx1 + pad, by2 - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            TEXT_PRIMARY_RGB,
            txt_thick,
            cv2.LINE_AA,
        )

        # Bottom risk readout pill for drones
        if target.cls_name.lower() == "drone":
            tti_txt = f"{target.tti_sec:.1f}s" if target.tti_sec is not None else "--"
            risk_label = f"{target.threat_level.value} | P(INV):{int(round(target.p_intrusion * 100)):d}% | TTI:{tti_txt}"
            (rw, rh), _ = cv2.getTextSize(risk_label, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.9, txt_thick)
            ry1 = min(h - rh - 2 * pad - 1, dy2 + pad)
            ry2 = min(h - 1, ry1 + rh + 2 * pad)
            rx1 = min(dx1, max(0, w - rw - 2 * pad - 2))
            rx2 = min(w - 1, rx1 + rw + 2 * pad)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), PANEL_BG_RGB, -1)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), color, max(1, int(round(0.8 * res_factor))))
            cv2.putText(
                canvas,
                risk_label,
                (rx1 + pad, ry2 - pad),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.9,
                color,
                txt_thick,
                cv2.LINE_AA,
            )

    def _select_priority_target(self, targets: Sequence[HUDTargetOverlay]) -> HUDTargetOverlay | None:
        if not targets:
            return None
        return max(
            targets,
            key=lambda t: (
                t.threat_level.priority,
                t.p_intrusion,
                -(t.tti_sec if t.tti_sec is not None else 999.0),
                t.confidence,
            ),
        )

    def _draw_pip_inset(
        self,
        canvas: np.ndarray,
        source_rgb: np.ndarray,
        target: HUDTargetOverlay,
    ) -> None:
        h, w = canvas.shape[:2]
        res_factor = max(0.75, w / 1280.0)
        pip_w = max(96, min(int(round(w * 0.23)), max(self.pip_size[0], int(round(w * 0.22)))))
        pip_h = max(72, min(int(round(h * 0.23)), max(self.pip_size[1], int(round(h * 0.22)))))
        margin = max(10, int(round(14 * res_factor)))
        header_h = max(20, int(round(24 * res_factor)))

        if w < pip_w + 2 * margin or h < pip_h + header_h + 60:
            return

        x1, y1, x2, y2 = target.bbox_xyxy
        bw = max(6.0, x2 - x1)
        bh = max(6.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Compute source window around target so resizing to (pip_w, pip_h) delivers ~4x optical zoom
        src_half_w = max(bw * 1.4, pip_w / max(1.0, float(self.pip_zoom) * 2.0))
        src_half_h = max(bh * 1.4, pip_h / max(1.0, float(self.pip_zoom) * 2.0))
        # Preserve aspect ratio of PiP box
        aspect = pip_w / max(1.0, float(pip_h))
        if src_half_w / max(1e-3, src_half_h) < aspect:
            src_half_w = src_half_h * aspect
        else:
            src_half_h = src_half_w / aspect

        sx1 = int(np.clip(round(cx - src_half_w), 0, max(0, w - 16)))
        sy1 = int(np.clip(round(cy - src_half_h), 0, max(0, h - 16)))
        sx2 = int(np.clip(round(cx + src_half_w), sx1 + 8, w))
        sy2 = int(np.clip(round(cy + src_half_h), sy1 + 8, h))

        crop = source_rgb[sy1:sy2, sx1:sx2]
        if crop.size == 0:
            return
        zoomed = cv2.resize(crop, (pip_w, pip_h), interpolation=cv2.INTER_CUBIC)

        # Place in bottom-right corner
        px2 = w - margin
        px1 = px2 - pip_w
        py2 = h - margin
        py1 = py2 - pip_h
        color = THREAT_COLORS_RGB.get(target.threat_level, THREAT_COLORS_RGB[ThreatLevel.MONITORING])

        # Draw header strip above PiP
        hdr_scale = max(0.38, 0.42 * res_factor)
        hdr_thick = max(1, int(round(res_factor)))
        cv2.rectangle(canvas, (px1, py1 - header_h), (px2, py1), PANEL_BG_RGB, -1)
        cv2.rectangle(canvas, (px1, py1 - header_h), (px2, py1), color, max(1, int(round(res_factor))))
        hdr = f"{self.pip_zoom}x ZOOM | #{target.track_id} {target.threat_level.value}"
        cv2.putText(
            canvas,
            hdr,
            (px1 + int(6 * res_factor), py1 - max(4, int(5 * res_factor))),
            cv2.FONT_HERSHEY_SIMPLEX,
            hdr_scale,
            color,
            hdr_thick,
            cv2.LINE_AA,
        )

        canvas[py1:py2, px1:px2] = zoomed

        # Crosshair centered on target inside PiP
        tcx = int(np.clip(px1 + (cx - sx1) / max(1.0, float(sx2 - sx1)) * pip_w, px1 + 2, px2 - 2))
        tcy = int(np.clip(py1 + (cy - sy1) / max(1.0, float(sy2 - sy1)) * pip_h, py1 + 2, py2 - 2))
        arm = max(8, int(round(12 * res_factor)))
        gap = max(3, int(round(4 * res_factor)))
        ch_thick = max(1, int(round(res_factor)))
        cv2.line(canvas, (tcx - arm, tcy), (tcx - gap, tcy), color, ch_thick, cv2.LINE_AA)
        cv2.line(canvas, (tcx + gap, tcy), (tcx + arm, tcy), color, ch_thick, cv2.LINE_AA)
        cv2.line(canvas, (tcx, tcy - arm), (tcx, tcy - gap), color, ch_thick, cv2.LINE_AA)
        cv2.line(canvas, (tcx, tcy + gap), (tcx, tcy + arm), color, ch_thick, cv2.LINE_AA)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, max(2, int(round(1.5 * res_factor))))

    def _draw_telemetry_bar(
        self,
        canvas: np.ndarray,
        targets: Sequence[HUDTargetOverlay],
        telemetry: HUDFrameTelemetry,
    ) -> None:
        h, w = canvas.shape[:2]
        res_factor = max(0.75, w / 1280.0)
        bar_h = max(32, int(round(38 * res_factor)))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), PANEL_BG_RGB, -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)
        cv2.line(canvas, (0, bar_h), (w, bar_h), PANEL_BORDER_RGB, max(1, int(round(res_factor))))

        if targets:
            max_threat = max(targets, key=lambda t: t.threat_level.priority).threat_level
            p_max = max(t.p_intrusion for t in targets)
            k_max = max(t.k_loops for t in targets)
            tti_vals = [t.tti_sec for t in targets if t.tti_sec is not None]
            tti_min_str = f"{min(tti_vals):.1f}s" if tti_vals else "--"
        else:
            max_threat = ThreatLevel.MONITORING
            p_max = 0.0
            k_max = 2
            tti_min_str = "--"

        status_color = THREAT_COLORS_RGB.get(max_threat, TEXT_PRIMARY_RGB) if targets else TEXT_MUTED_RGB
        status_text = max_threat.value if targets else "CLEAR"

        scale = max(0.38, 0.48 * res_factor)
        txt_thick = max(1, int(round(res_factor)))
        y_text = int(bar_h * 0.67)

        left_txt = (
            f"C2 | {telemetry.modality.upper()} | {telemetry.mode_label} "
            f"| F#{telemetry.frame_idx:04d}"
        )
        mid_txt = (
            f"FPS:{telemetry.fps:5.1f} ({telemetry.latency_ms:4.1f}ms) "
            f"| TGT:{telemetry.confirmed_targets} | K:{k_max}"
        )
        right_txt = f"{status_text} | P:{int(round(p_max * 100)):d}% | TTI:{tti_min_str}"

        cv2.putText(canvas, left_txt, (int(10 * res_factor), y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_PRIMARY_RGB, txt_thick, cv2.LINE_AA)

        (mw, _), _ = cv2.getTextSize(mid_txt, cv2.FONT_HERSHEY_SIMPLEX, scale, txt_thick)
        (rw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, scale, txt_thick)
        if w >= 720:
            mid_x = max(int(w * 0.42), (w - mw) // 2 - int(30 * res_factor))
            cv2.putText(canvas, mid_txt, (mid_x, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_MUTED_RGB, txt_thick, cv2.LINE_AA)

        right_x = max(10, w - rw - int(12 * res_factor))
        cv2.putText(canvas, right_txt, (right_x, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, status_color, max(txt_thick, 2) if max_threat == ThreatLevel.CRITICAL else txt_thick, cv2.LINE_AA)
