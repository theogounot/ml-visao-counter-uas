"""End-to-End 6-Layer Counter-UAS Surveillance Pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from counter_uas.detection.sahi_adaptive import (
    AdaptiveSAHIDetector,
    DetectorPrediction,
    ImageDetector,
    SAHIDetector,
    UltralyticsDetectorAdapter,
)
from counter_uas.geofencing.risk_engine import (
    RiskAssessment,
    RiskEngine,
    ThreatLevel,
    displacements_to_absolute,
)
from counter_uas.geofencing.zones import GeofenceManager
from counter_uas.telemetry.logger import IncidentLogger
from counter_uas.telemetry.profiler import PipelineProfiler, StageTimings
from counter_uas.tracking.kalman import xyxy_to_cxcywh
from counter_uas.tracking.state_machine import TemporalConfirmationFilter, Track
from counter_uas.visualization.demo_generator import save_compact_gif
from counter_uas.visualization.hud import (
    HUDFrameTelemetry,
    HUDTargetOverlay,
    TacticalHUDRenderer,
)

Modality = Literal["rgb", "ir"]


def detect_spectral_modality(
    frame_rgb: np.ndarray,
    *,
    ir_saturation_threshold: float = 12.0,
    chroma_diff_threshold: float = 6.0,
) -> Modality:
    """Auto-detect RGB vs grayscale/thermal IR modality using channel spread & HSV saturation."""
    if frame_rgb.ndim == 2 or (frame_rgb.ndim == 3 and frame_rgb.shape[2] == 1):
        return "ir"
    # Coarsely strided contiguous sampling keeps spectral check < 0.2 ms even on 4K frames
    stride = max(1, min(frame_rgb.shape[0], frame_rgb.shape[1]) // 64)
    arr = np.ascontiguousarray(frame_rgb[::stride, ::stride], dtype=np.uint8)
    mean_chroma_diff = float((arr.max(axis=2) - arr.min(axis=2)).mean())
    if mean_chroma_diff < float(chroma_diff_threshold):
        return "ir"
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[..., 1].mean())
    return "ir" if mean_sat < float(ir_saturation_threshold) else "rgb"


def binary_entropy(p: float) -> float:
    """Compute natural-log binary Shannon entropy in [0, ln(2)]."""
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(-(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc)))


def _kalman_future_normalized(
    track: Track,
    img_w: int,
    img_h: int,
    horizon: int,
) -> np.ndarray:
    """Extrapolate constant-velocity Kalman center trajectory in normalized [0, 1] coords."""
    cx_px, cy_px = track.center_px
    vx_px, vy_px = track.velocity
    steps = np.arange(1, max(1, horizon) + 1, dtype=np.float64)[:, None]
    pts_px = np.array([[cx_px, cy_px]], dtype=np.float64) + steps * np.array([[vx_px, vy_px]])
    pts_norm = np.column_stack(
        [
            np.clip(pts_px[:, 0] / max(1.0, float(img_w)), 0.0, 1.0),
            np.clip(pts_px[:, 1] / max(1.0, float(img_h)), 0.0, 1.0),
        ]
    )
    return pts_norm


def _kalman_cfm_cone_fallback(
    kalman_pts_norm: np.ndarray,
    num_samples: int = 16,
    base_sigma: float = 0.004,
    rng_seed: int = 42,
) -> np.ndarray:
    """Generate a smooth stochastic dispersion fan around Kalman ray when LiFT-Track is absent."""
    h = len(kalman_pts_norm)
    rng = np.random.default_rng(rng_seed)
    steps = np.arange(1, h + 1, dtype=np.float64)[:, None] / max(1.0, float(h))
    # Correlated random walk perturbations scaled with horizon
    noise = rng.normal(0.0, base_sigma, size=(num_samples, h, 2))
    cum_noise = np.cumsum(noise, axis=1) * (0.4 + 0.6 * steps[None, :, :])
    return np.clip(kalman_pts_norm[None, :, :] + cum_noise, 0.0, 1.0)


def _build_12d_temporal_sequence(
    track: Track,
    img_w: int,
    img_h: int,
    seq_len: int = 16,
) -> np.ndarray:
    """Build ``(T, 12)`` normalized kinematic+detection feature sequence for LiFT-Track.

    Features: ``[cx, cy, w, h, vx, vy, ax, ay, aspect_ratio, d_aspect, conf_drone, conf_bird]``
    matching ``counter_uas.temporal.dataset.compute_kinematic_features``.
    """
    raw = track.raw_history  # [cx_px, cy_px, w_px, h_px, vx_px, vy_px, w/h, conf_drone, conf_bird]
    if len(raw) == 0:
        cx, cy, w, h = xyxy_to_cxcywh(track.bbox_xyxy)
        raw = np.array(
            [[cx, cy, w, h, 0.0, 0.0, w / max(h, 1e-6), track.conf_drone, track.conf_bird]],
            dtype=np.float32,
        )

    boxes_cxcywh = np.column_stack(
        [
            raw[:, 0] / max(1.0, float(img_w)),
            raw[:, 1] / max(1.0, float(img_h)),
            raw[:, 2] / max(1.0, float(img_w)),
            raw[:, 3] / max(1.0, float(img_h)),
        ]
    ).astype(np.float32)
    conf_drone = np.clip(raw[:, 7], 0.0, 1.0).astype(np.float32)
    conf_bird = np.clip(raw[:, 8], 0.0, 1.0).astype(np.float32)

    try:
        from counter_uas.temporal.dataset import compute_kinematic_features

        feats = compute_kinematic_features(
            boxes_cxcywh,
            conf_drone=conf_drone,
            conf_bird=conf_bird,
        )
    except ImportError:
        t_actual = len(boxes_cxcywh)
        cx, cy, w, h = (
            np.clip(boxes_cxcywh[:, 0], 0.0, 1.0),
            np.clip(boxes_cxcywh[:, 1], 0.0, 1.0),
            np.clip(boxes_cxcywh[:, 2], 1e-4, 1.0),
            np.clip(boxes_cxcywh[:, 3], 1e-4, 1.0),
        )
        vx = np.zeros(t_actual, dtype=np.float32)
        vy = np.zeros(t_actual, dtype=np.float32)
        if t_actual >= 2:
            vx[1:], vy[1:] = cx[1:] - cx[:-1], cy[1:] - cy[:-1]
            vx[0], vy[0] = vx[1], vy[1]
        ax = np.zeros(t_actual, dtype=np.float32)
        ay = np.zeros(t_actual, dtype=np.float32)
        if t_actual >= 3:
            ax[2:], ay[2:] = vx[2:] - vx[1:-1], vy[2:] - vy[1:-1]
            ax[:2], ay[:2] = ax[2], ay[2]
        aspect = np.clip(w / np.maximum(h, 1e-4), 0.1, 10.0).astype(np.float32)
        d_aspect = np.zeros(t_actual, dtype=np.float32)
        if t_actual >= 2:
            d_aspect[1:] = aspect[1:] - aspect[:-1]
            d_aspect[0] = d_aspect[1]
        feats = np.stack(
            [cx, cy, w, h, vx, vy, ax, ay, aspect, d_aspect, conf_drone, conf_bird],
            axis=-1,
        ).astype(np.float32)

    if len(feats) >= seq_len:
        return feats[-seq_len:]
    pad_count = seq_len - len(feats)
    pad = np.repeat(feats[:1], pad_count, axis=0)
    return np.concatenate([pad, feats], axis=0)


class _SimpleFallbackTracker:
    """Minimal IoU + Kalman tracker used only when ByteTrack/BoTSORT are unavailable."""

    def __init__(self, confirm_hits: int = 5, confirm_window: int = 7, max_age: int = 30) -> None:
        self.confirm = TemporalConfirmationFilter(
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            max_age=max_age,
        )
        self._tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks = []
        self._next_id = 1

    def update(
        self,
        pred: DetectorPrediction,
        *,
        frame_idx: int,
        image_size: tuple[int, int],
        frame_rgb: np.ndarray | None = None,
    ) -> list[Track]:
        del frame_rgb
        # Predict existing tracks
        for tr in self._tracks:
            tr.kalman.predict()

        used_dets: set[int] = set()
        kept: list[Track] = []
        for tr in self._tracks:
            best_iou = 0.25
            best_idx = -1
            tbox = tr.kalman.get_state_xyxy()
            for d_idx in range(len(pred)):
                if d_idx in used_dets:
                    continue
                dbox = pred.boxes[d_idx]
                ix1 = max(tbox[0], dbox[0])
                iy1 = max(tbox[1], dbox[1])
                ix2 = min(tbox[2], dbox[2])
                iy2 = min(tbox[3], dbox[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                area_a = max(1e-6, (tbox[2] - tbox[0]) * (tbox[3] - tbox[1]))
                area_b = max(1e-6, (dbox[2] - dbox[0]) * (dbox[3] - dbox[1]))
                iou = inter / (area_a + area_b - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = d_idx
            if best_idx >= 0:
                used_dets.add(best_idx)
                self.confirm.mark_matched(
                    tr,
                    bbox_xyxy=pred.boxes[best_idx],
                    confidence=float(pred.scores[best_idx]),
                    class_id=int(pred.labels[best_idx]),
                    frame_idx=frame_idx,
                    image_size=image_size,
                )
                kept.append(tr)
            elif self.confirm.mark_missed(tr, frame_idx=frame_idx, image_size=image_size):
                kept.append(tr)

        for d_idx in range(len(pred)):
            if d_idx in used_dets or float(pred.scores[d_idx]) < 0.20:
                continue
            tr = self.confirm.create_track(
                track_id=self._next_id,
                bbox_xyxy=pred.boxes[d_idx],
                confidence=float(pred.scores[d_idx]),
                class_id=int(pred.labels[d_idx]),
                frame_idx=frame_idx,
                image_size=image_size,
            )
            self._next_id += 1
            kept.append(tr)

        self._tracks = kept
        return list(self._tracks)


@dataclass
class PipelineFrameResult:
    """Structured output returned for each frame processed by :class:`CounterUASPipeline`."""

    frame_idx: int
    modality: Modality
    detections: DetectorPrediction
    tracks: list[Track]
    confirmed_tracks: list[Track]
    assessments: list[RiskAssessment]
    hud_frame_rgb: np.ndarray
    timings: StageTimings
    sahi_passes: int = 1
    overlays: list[HUDTargetOverlay] = field(default_factory=list)


class CounterUASPipeline:
    """End-to-End 6-Layer Counter-UAS Surveillance Pipeline."""

    def __init__(
        self,
        config: dict[str, Any] | str | Path | None = None,
        *,
        rgb_detector: ImageDetector | AdaptiveSAHIDetector | SAHIDetector | None = None,
        ir_detector: ImageDetector | AdaptiveSAHIDetector | SAHIDetector | None = None,
        tracker: Any | None = None,
        temporal_model: Any | None = None,
        denoiser: Any | None = None,
        geofence: GeofenceManager | None = None,
        risk_engine: RiskEngine | None = None,
        hud_renderer: TacticalHUDRenderer | None = None,
        incident_logger: IncidentLogger | None = None,
        fps: float = 30.0,
        device: str | None = None,
    ) -> None:
        if config is None:
            default_path = Path("configs/pipeline/default.yaml")
            if default_path.exists():
                with default_path.open("r", encoding="utf-8") as fh:
                    self.cfg: dict[str, Any] = yaml.safe_load(fh) or {}
            else:
                self.cfg = {}
        elif isinstance(config, (str, Path)):
            with Path(config).open("r", encoding="utf-8") as fh:
                self.cfg = yaml.safe_load(fh) or {}
        else:
            self.cfg = dict(config)

        self.fps = float(fps)
        self.device = device

        # Layer 0 settings
        spec_cfg = self.cfg.get("spectral", {})
        self.auto_detect_modality = bool(spec_cfg.get("auto_detect", True))
        self.forced_modality: Modality = str(spec_cfg.get("forced_modality", "rgb")).lower()  # type: ignore[assignment]
        self.ir_saturation_threshold = float(spec_cfg.get("ir_saturation_threshold", 12.0))
        self.denoising_mode = str(spec_cfg.get("denoising_mode", "none")).lower()
        self.denoiser = denoiser

        # Layer 1 settings
        det_cfg = self.cfg.get("detection", {})
        self.conf_threshold = float(det_cfg.get("conf_threshold", 0.25))
        self.low_conf_threshold = float(det_cfg.get("low_conf_threshold", 0.10))
        self.sahi_cfg = det_cfg.get("sahi", {})
        self.sahi_mode = str(self.sahi_cfg.get("mode", "none")).lower()

        self.rgb_detector = rgb_detector or self._maybe_build_detector(
            det_cfg.get("rgb_weights"),
            imgsz=int(det_cfg.get("imgsz", 1280)),
            sahi_cfg=self.sahi_cfg,
        )
        self.ir_detector = ir_detector or self._maybe_build_detector(
            det_cfg.get("ir_weights"),
            imgsz=int(det_cfg.get("ir_imgsz", 640)),
            sahi_cfg={"mode": "none"},
        )

        # Layer 2 tracker
        trk_cfg = self.cfg.get("tracking", {})
        self.tracker = tracker or self._build_tracker(trk_cfg)

        # Layer 3 temporal (LiFT-Track or Kalman fallback)
        tmp_cfg = self.cfg.get("temporal", {})
        self.temporal_mode = str(tmp_cfg.get("model", "lift_track")).lower()
        self.history_len = int(tmp_cfg.get("history_len", 16))
        self.horizon_len = int(tmp_cfg.get("horizon_len", 15))
        self.k_min = int(tmp_cfg.get("looped_k_min", 2))
        self.k_max = int(tmp_cfg.get("looped_k_max", 8))
        self.ambiguity_entropy_threshold = float(tmp_cfg.get("ambiguity_entropy_threshold", 0.45))
        self.cfm_num_samples = int(tmp_cfg.get("cfm_num_samples", 16))
        self.cfm_ode_steps = int(tmp_cfg.get("cfm_ode_steps", 4))
        self.temporal_model = temporal_model or self._maybe_load_temporal_model(tmp_cfg)

        # Layer 4 geofencing & risk
        self.geofence = geofence or GeofenceManager.from_dict(self.cfg)
        self.risk_engine = risk_engine or RiskEngine.from_config(
            self.geofence, self.cfg, fps=self.fps
        )

        # Layer 5 telemetry & HUD
        viz_cfg = self.cfg.get("visualization", {})
        self.draw_hud = bool(viz_cfg.get("draw_hud", True))
        self.hud_renderer = hud_renderer or TacticalHUDRenderer(
            geofence=self.geofence,
            draw_cfm_cone=bool(viz_cfg.get("draw_cfm_cone", True)),
            draw_pip_crop=bool(viz_cfg.get("draw_pip_crop", True)),
            draw_telemetry_panel=bool(viz_cfg.get("draw_telemetry_panel", True)),
        )
        self.incident_logger = incident_logger
        self.profiler = PipelineProfiler()
        self._frame_idx = 0

    def _maybe_build_detector(
        self,
        weights_path: str | Path | None,
        *,
        imgsz: int,
        sahi_cfg: dict[str, Any],
    ) -> Any:
        if not weights_path:
            return None
        base = UltralyticsDetectorAdapter(
            weights_path=weights_path,
            imgsz=imgsz,
            conf_threshold=self.low_conf_threshold,
            device=self.device,
        )
        mode = str(sahi_cfg.get("mode", "none")).lower()
        if mode == "full":
            return SAHIDetector(
                detector=base,
                slice_size=int(sahi_cfg.get("slice_width", 640)),
                overlap_ratio=float(sahi_cfg.get("overlap_ratio", 0.20)),
                full_frame_imgsz=imgsz,
                conf_threshold=self.low_conf_threshold,
            )
        if mode == "adaptive":
            return AdaptiveSAHIDetector(
                detector=base,
                keyframe_interval=int(sahi_cfg.get("keyframe_interval", 5)),
                slice_size=int(sahi_cfg.get("slice_width", 640)),
                overlap_ratio=float(sahi_cfg.get("overlap_ratio", 0.20)),
                roi_margin_scale=float(sahi_cfg.get("roi_margin_scale", 2.5)),
                full_frame_imgsz=imgsz,
                conf_threshold=self.low_conf_threshold,
            )
        return base

    def _build_tracker(self, trk_cfg: dict[str, Any]) -> Any:
        algo = str(trk_cfg.get("algorithm", "bytetrack")).lower()
        confirm_hits = int(trk_cfg.get("confirm_hits", 5))
        confirm_window = int(trk_cfg.get("confirm_window", 7))
        max_age = int(trk_cfg.get("max_age", 30))
        ema_alpha = float(trk_cfg.get("class_ema_alpha", 0.35))

        try:
            if algo == "botsort":
                from counter_uas.tracking.botsort import BoTSORT

                return BoTSORT(
                    conf_high=self.conf_threshold,
                    conf_low=self.low_conf_threshold,
                    confirm_hits=confirm_hits,
                    confirm_window=confirm_window,
                    max_age=max_age,
                    class_ema_alpha=ema_alpha,
                )
            from counter_uas.tracking.bytetrack import ByteTrack

            return ByteTrack(
                conf_high=self.conf_threshold,
                conf_low=self.low_conf_threshold,
                confirm_hits=confirm_hits,
                confirm_window=confirm_window,
                max_age=max_age,
                class_ema_alpha=ema_alpha,
            )
        except ImportError:
            return _SimpleFallbackTracker(
                confirm_hits=confirm_hits,
                confirm_window=confirm_window,
                max_age=max_age,
            )

    def _maybe_load_temporal_model(self, tmp_cfg: dict[str, Any]) -> Any:
        ckpt = tmp_cfg.get("weights")
        if not ckpt or self.temporal_mode == "kalman":
            return None
        try:
            import torch

            from counter_uas.temporal.models import LiFTTrack, load_lift_track
        except ImportError:
            return None

        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            return None
        dev = self.device or "auto"
        try:
            return load_lift_track(
                ckpt_path,
                device=dev,
                horizon_len=self.horizon_len,
            )
        except RuntimeError:
            # Handle checkpoints saved before _HeadPair wrapper refactoring (cls_head.* -> heads.cls_head.*)
            resolved_dev = (
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if dev == "auto"
                else torch.device(dev)
            )
            payload = torch.load(ckpt_path, map_location=resolved_dev, weights_only=False)
            cfg = dict(payload.get("model_config", {}))
            model = LiFTTrack(**cfg).to(resolved_dev)
            sd = dict(payload.get("model_state_dict", payload))
            for k in list(sd.keys()):
                if k.startswith("cls_head."):
                    sd[f"heads.{k}"] = sd.pop(k)
            model.load_state_dict(sd, strict=False)
            model.eval()
            return model

    def reset(self) -> None:
        """Reset sequential state (tracker, Adaptive SAHI, frame counter, profiler)."""
        self._frame_idx = 0
        self.profiler = PipelineProfiler()
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        for det in (self.rgb_detector, self.ir_detector):
            if det is not None and hasattr(det, "reset"):
                det.reset()

    def _run_denoiser(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self.denoiser is None or self.denoising_mode == "none":
            return frame_rgb
        import torch

        tensor = (
            torch.from_numpy(frame_rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        param = next(self.denoiser.parameters(), None)
        if param is not None:
            tensor = tensor.to(device=param.device, dtype=param.dtype)
        with torch.no_grad():
            if hasattr(self.denoiser, "denoise"):
                out = self.denoiser.denoise(tensor)
            else:
                out = self.denoiser(tensor)
        out_np = (
            out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).detach().cpu().numpy() * 255.0
        ).astype(np.uint8)
        return out_np

    def _run_detector(self, frame_rgb: np.ndarray, modality: Modality) -> tuple[DetectorPrediction, int]:
        detector = self.ir_detector if (modality == "ir" and self.ir_detector is not None) else self.rgb_detector
        if detector is None:
            detector = self.rgb_detector or self.ir_detector
        if detector is None:
            return DetectorPrediction.empty(), 0

        if isinstance(detector, AdaptiveSAHIDetector):
            prev_passes = detector.stats.total_passes
            pred = detector.predict_frame(frame_rgb)
            passes = max(1, detector.stats.total_passes - prev_passes)
            return pred, passes
        if isinstance(detector, SAHIDetector):
            return detector.predict_image(frame_rgb)
        return detector.predict_image(frame_rgb), 1

    def _run_temporal_for_track(
        self,
        track: Track,
        img_w: int,
        img_h: int,
    ) -> tuple[float, int, np.ndarray, np.ndarray]:
        """Return ``(p_drone_temporal, k_loops, cfm_trajs_M_H_2, kalman_traj_H_2)``."""
        kalman_traj = _kalman_future_normalized(track, img_w, img_h, self.horizon_len)
        cx_px, cy_px = track.center_px
        cx_norm = float(np.clip(cx_px / max(1.0, float(img_w)), 0.0, 1.0))
        cy_norm = float(np.clip(cy_px / max(1.0, float(img_h)), 0.0, 1.0))
        near_gf = self.geofence.is_near_geofence(cx_norm, cy_norm, margin=self.risk_engine.near_margin)

        p_drone_ema = float(track.conf_drone / max(1e-6, track.conf_drone + track.conf_bird))
        ent = binary_entropy(p_drone_ema)
        is_ambiguous = ent >= self.ambiguity_entropy_threshold

        # If LiFT-Track temporal model is available, invoke its predict_step API
        if self.temporal_model is not None and hasattr(self.temporal_model, "predict_step"):
            seq = _build_12d_temporal_sequence(track, img_w, img_h, seq_len=self.history_len)
            out = self.temporal_model.predict_step(
                seq,
                near_geofence=near_gf,
                num_samples=self.cfm_num_samples,
                ode_steps=self.cfm_ode_steps,
            )
            p_drone = float(out.get("p_drone", p_drone_ema))
            k_loops = int(out.get("k_loops", self.k_max if (near_gf or is_ambiguous) else self.k_min))
            raw_trajs = np.asarray(out["trajectories_M_H_2"], dtype=np.float64)
            if bool(out.get("is_relative", False)):
                cfm_trajs = displacements_to_absolute((cx_norm, cy_norm), raw_trajs)
            else:
                cfm_trajs = np.clip(raw_trajs, 0.0, 1.0)
            return p_drone, k_loops, cfm_trajs, kalman_traj

        # Fallback: adaptive K rule + Kalman dispersion cone
        if near_gf or is_ambiguous:
            k_loops = self.k_max if near_gf and is_ambiguous else max(self.k_min, (self.k_min + self.k_max) // 2 + 1)
        else:
            k_loops = self.k_min
        cfm_trajs = _kalman_cfm_cone_fallback(
            kalman_traj,
            num_samples=self.cfm_num_samples,
            rng_seed=42 + int(track.track_id),
        )
        return p_drone_ema, k_loops, cfm_trajs, kalman_traj

    def process_frame(self, frame_rgb: np.ndarray) -> PipelineFrameResult:
        """Run all 6 Counter-UAS layers on a single RGB uint8 HWC frame."""
        frame = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        img_h, img_w = frame.shape[:2]
        self.profiler.start_frame()

        # Layer 0: Spectral Diagnosis & Optional IR Denoising
        with self.profiler.stage("spectral"):
            modality: Modality = (
                detect_spectral_modality(frame, ir_saturation_threshold=self.ir_saturation_threshold)
                if self.auto_detect_modality
                else self.forced_modality
            )
            proc_frame = self._run_denoiser(frame) if modality == "ir" else frame

        # Layer 1: Detection (+ Adaptive SAHI if configured)
        with self.profiler.stage("detect"):
            detections, sahi_passes = self._run_detector(proc_frame, modality)

        # Layer 2: Multi-Object Tracking + Temporal Confirmation
        with self.profiler.stage("track"):
            tracks: list[Track] = self._update_tracker(detections, proc_frame, img_w, img_h)

        confirmed_tracks = [t for t in tracks if t.is_confirmed]

        # Layer 3 & 4: Temporal Reasoning (LiFT-Track) + Geofencing Risk Engine
        assessments: list[RiskAssessment] = []
        overlays: list[HUDTargetOverlay] = []

        # Track per-track temporal + geofence separately in profiler
        temporal_results: list[tuple[Track, float, int, np.ndarray, np.ndarray]] = []
        with self.profiler.stage("temporal"):
            for tr in confirmed_tracks:
                p_drone, k_loops, cfm_trajs, kalman_traj = self._run_temporal_for_track(
                    tr, img_w, img_h
                )
                temporal_results.append((tr, p_drone, k_loops, cfm_trajs, kalman_traj))

        with self.profiler.stage("geofence"):
            for tr, p_drone, k_loops, cfm_trajs, kalman_traj in temporal_results:
                cx_px, cy_px = tr.center_px
                cx_norm = float(np.clip(cx_px / max(1.0, float(img_w)), 0.0, 1.0))
                cy_norm = float(np.clip(cy_px / max(1.0, float(img_h)), 0.0, 1.0))
                cls_name = "drone" if p_drone >= 0.5 else "bird"

                risk = self.risk_engine.assess_track(
                    track_id=tr.track_id,
                    current_xy=(cx_norm, cy_norm),
                    cls_name=cls_name,
                    p_drone=p_drone,
                    cfm_trajectories=cfm_trajs,
                    kalman_trajectory=kalman_traj,
                    horizon_len=self.horizon_len,
                )
                assessments.append(risk)

                hist = tr.history
                hist_xy = hist[:, :2] if len(hist) > 0 else np.array([[cx_norm, cy_norm]])
                overlays.append(
                    HUDTargetOverlay(
                        track_id=tr.track_id,
                        bbox_xyxy=tuple(float(v) for v in tr.bbox_xyxy),
                        cls_name=cls_name,
                        confidence=float(tr.confidence),
                        p_drone=p_drone,
                        threat_level=risk.threat_level,
                        k_loops=k_loops,
                        p_intrusion=risk.p_intrusion,
                        tti_sec=risk.tti_sec,
                        history_xy=hist_xy,
                        cfm_trajectories=cfm_trajs,
                        kalman_trajectory=kalman_traj,
                    )
                )

        # Layer 5: Render HUD & Log Incidents
        prev_fps = self.profiler.history[-1].fps if self.profiler.history else self.fps
        prev_ms = self.profiler.history[-1].total_ms if self.profiler.history else 0.0
        mode_label = (
            f"SAHI-{self.sahi_mode.upper()}" if self.sahi_mode != "none" else "FULL-FRAME"
        )
        hud_telemetry = HUDFrameTelemetry(
            frame_idx=self._frame_idx,
            modality=modality.upper(),
            mode_label=mode_label,
            fps=prev_fps,
            latency_ms=prev_ms,
            confirmed_targets=len(confirmed_tracks),
            tentative_targets=max(0, len(tracks) - len(confirmed_tracks)),
            denoising_mode=self.denoising_mode,
            sahi_passes=sahi_passes,
        )

        with self.profiler.stage("hud"):
            hud_frame = (
                self.hud_renderer.render(proc_frame, overlays, hud_telemetry)
                if self.draw_hud
                else proc_frame.copy()
            )

        timings = self.profiler.end_frame()

        if self.incident_logger is not None:
            for (tr, p_drone, k_loops, cfm_trajs, _), risk in zip(
                temporal_results, assessments, strict=True
            ):
                if risk.threat_level in {ThreatLevel.WARNING, ThreatLevel.CRITICAL, ThreatLevel.INFO}:
                    self.incident_logger.log_event(
                        frame_idx=self._frame_idx,
                        track_id=tr.track_id,
                        cls=risk.cls_name,
                        confidence=float(tr.confidence),
                        p_drone_temporal=p_drone,
                        k_loops=k_loops,
                        p_intrusion=risk.p_intrusion,
                        tti_sec=risk.tti_sec,
                        threat_level=risk.threat_level.value,
                        trajectory=np.mean(cfm_trajs, axis=0),
                        fps=timings.fps,
                        latency_ms=timings.total_ms,
                        frame_rgb=proc_frame,
                        annotated_rgb=hud_frame,
                        bbox_xyxy=tr.bbox_xyxy,
                        reason=risk.reason,
                    )

        res = PipelineFrameResult(
            frame_idx=self._frame_idx,
            modality=modality,
            detections=detections,
            tracks=tracks,
            confirmed_tracks=confirmed_tracks,
            assessments=assessments,
            hud_frame_rgb=hud_frame,
            timings=timings,
            sahi_passes=sahi_passes,
            overlays=overlays,
        )
        self._frame_idx += 1
        return res

    def _update_tracker(
        self,
        detections: DetectorPrediction,
        frame_rgb: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> list[Track]:
        if isinstance(self.tracker, _SimpleFallbackTracker):
            return self.tracker.update(
                detections,
                frame_idx=self._frame_idx,
                image_size=(img_w, img_h),
                frame_rgb=frame_rgb,
            )
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        try:
            return self.tracker.update(
                detections,
                frame=frame_bgr,
                image_size=(img_w, img_h),
            )
        except TypeError:
            return self.tracker.update(detections)

    def run_frames(
        self,
        frames_rgb: list[np.ndarray],
        *,
        save_gif_path: str | Path | None = None,
        gif_fps: float = 12.0,
    ) -> list[PipelineFrameResult]:
        """Process a list of RGB frames and optionally export a compact HUD GIF."""
        results = [self.process_frame(fr) for fr in frames_rgb]
        if save_gif_path is not None and results:
            save_compact_gif([r.hud_frame_rgb for r in results], save_gif_path, fps=gif_fps)
        return results
