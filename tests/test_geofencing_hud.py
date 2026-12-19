"""Fast CPU unit tests for geofencing, telemetry, tactical HUD, and end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from counter_uas.detection.sahi_adaptive import DetectorPrediction
from counter_uas.geofencing import (
    BufferZone,
    CriticalZone,
    GeofenceManager,
    RiskEngine,
    ThreatLevel,
    displacements_to_absolute,
    load_geofence_from_yaml,
)
from counter_uas.pipeline import CounterUASPipeline, detect_spectral_modality
from counter_uas.telemetry import IncidentLogger, PipelineProfiler
from counter_uas.visualization import (
    HUDFrameTelemetry,
    HUDTargetOverlay,
    TacticalHUDRenderer,
    create_hud_showcase_figure,
    save_compact_gif,
)


def test_geofence_zones_and_yaml_loading() -> None:
    buf = BufferZone([(0.10, 0.10), (0.90, 0.10), (0.90, 0.90), (0.10, 0.90)])
    crit = CriticalZone([(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)])
    gf = GeofenceManager(buffer_zone=buf, critical_zone=crit)

    assert gf.contains_critical(0.50, 0.50)
    assert gf.contains_buffer(0.20, 0.50)
    assert not gf.contains_critical(0.20, 0.50)
    assert not gf.contains_buffer(0.05, 0.05)
    assert gf.is_near_geofence(0.06, 0.50, margin=0.08)
    assert not gf.is_near_geofence(0.01, 0.01, margin=0.05)

    px_coords = crit.to_pixel_coords(1920, 1080)
    assert px_coords.shape == (4, 2)
    assert px_coords.dtype == np.int32
    assert px_coords[0, 0] == pytest.approx(round(0.35 * 1919), abs=1)

    yaml_gf = load_geofence_from_yaml(Path("configs/pipeline/default.yaml"))
    assert yaml_gf.contains_critical(0.50, 0.50)
    assert yaml_gf.contains_buffer(0.20, 0.20)

    demo_gf = load_geofence_from_yaml(Path("configs/pipeline/c2_demo.yaml"))
    assert demo_gf.contains_critical(0.50, 0.50)


def test_risk_engine_cfm_probability_tti_and_severity_transitions() -> None:
    gf = GeofenceManager.default()
    # Default: Buffer [0.15..0.85], Critical [0.30..0.70]
    engine = RiskEngine(gf, fps=10.0, warning_tti_sec=5.0, critical_tti_sec=2.0)

    # 1) Confirmed bird inside CriticalZone -> ALWAYS INFO (never alarms)
    bird_risk = engine.assess_track(
        track_id=1,
        current_xy=(0.50, 0.50),
        cls_name="bird",
        p_drone=0.12,
        cfm_trajectories=np.full((16, 10, 2), 0.50),
    )
    assert bird_risk.threat_level == ThreatLevel.INFO
    assert bird_risk.reason == "confirmed_bird_rejected"

    # 2) Drone far outside moving away -> MONITORING
    away_trajs = np.zeros((16, 10, 2), dtype=np.float64)
    for h in range(10):
        away_trajs[:, h, 0] = 0.05
        away_trajs[:, h, 1] = 0.05 - 0.002 * (h + 1)
    safe_risk = engine.assess_track(
        track_id=2,
        current_xy=(0.05, 0.05),
        cls_name="drone",
        p_drone=0.95,
        cfm_trajectories=np.clip(away_trajs, 0.0, 1.0),
        velocity_xy=(0.0, -0.002),
    )
    assert safe_risk.threat_level == ThreatLevel.MONITORING
    assert safe_risk.p_intrusion == pytest.approx(0.0)
    assert safe_risk.tti_sec is None
    assert not safe_risk.kalman_intrusion_critical

    # 3) Drone outside BufferZone, 8/16 CFM trajectories (0.50 >= 0.35) entering CriticalZone at ~3.0s -> WARNING
    # Kalman ray goes parallel along y=0.10 (misses CriticalZone!), demonstrating CFM advantage
    cur = np.array([0.10, 0.10], dtype=np.float64)
    trajs = np.zeros((16, 35, 2), dtype=np.float64)
    for m in range(16):
        for h in range(35):
            t = h + 1
            if m < 8:
                # Enters CriticalZone [0.30, 0.70] around step 25..30 (2.5-3.0s at 10 fps)
                trajs[m, h] = [0.10 + 0.009 * t, 0.10 + 0.009 * t]
            else:
                trajs[m, h] = [0.10 + 0.005 * t, 0.08]
    warn_risk = engine.assess_track(
        track_id=3,
        current_xy=cur,
        cls_name="drone",
        p_drone=0.88,
        cfm_trajectories=trajs,
        velocity_xy=(0.01, 0.0),
        horizon_len=35,
    )
    assert warn_risk.p_intrusion == pytest.approx(0.50)
    assert warn_risk.tti_critical_sec is not None
    assert 2.0 < warn_risk.tti_critical_sec <= 5.0
    assert not warn_risk.kalman_intrusion_critical
    assert warn_risk.threat_level == ThreatLevel.WARNING

    # 4) 12/16 trajectories (0.75 >= 0.70) entering CriticalZone -> CRITICAL
    trajs_crit = trajs.copy()
    for m in range(8, 12):
        for h in range(35):
            t = h + 1
            trajs_crit[m, h] = [0.10 + 0.009 * t, 0.10 + 0.009 * t]
    crit_prob_risk = engine.assess_track(
        track_id=4,
        current_xy=cur,
        cls_name="drone",
        p_drone=0.92,
        cfm_trajectories=trajs_crit,
        velocity_xy=(0.01, 0.0),
    )
    assert crit_prob_risk.p_intrusion == pytest.approx(0.75)
    assert crit_prob_risk.threat_level == ThreatLevel.CRITICAL

    # 5) Inside BufferZone -> WARNING; inside CriticalZone -> CRITICAL
    buf_risk = engine.assess_track(
        track_id=5,
        current_xy=(0.20, 0.50),
        cls_name="drone",
        p_drone=0.90,
        cfm_trajectories=np.full((16, 5, 2), 0.20),
    )
    assert buf_risk.in_buffer_zone
    assert buf_risk.threat_level == ThreatLevel.WARNING

    inside_crit = engine.assess_track(
        track_id=6,
        current_xy=(0.50, 0.50),
        cls_name="drone",
        p_drone=0.99,
        cfm_trajectories=np.full((16, 5, 2), 0.50),
    )
    assert inside_crit.in_critical_zone
    assert inside_crit.tti_sec == pytest.approx(0.0)
    assert inside_crit.threat_level == ThreatLevel.CRITICAL

    # Displacement helper check
    abs_trajs = displacements_to_absolute((0.5, 0.5), np.full((4, 3, 2), 0.1))
    assert abs_trajs.shape == (4, 3, 2)
    assert np.allclose(abs_trajs, 0.6)


def test_incident_logger_jsonl_sqlite_and_4x_crop(tmp_path: Path) -> None:
    frame = np.full((240, 320, 3), 60, dtype=np.uint8)
    frame[100:120, 140:160] = (220, 80, 40)

    with IncidentLogger(output_dir=tmp_path / "incidents", crop_zoom=4) as logger:
        rec_info = logger.log_event(
            frame_idx=1,
            track_id=10,
            cls="bird",
            confidence=0.81,
            p_drone_temporal=0.10,
            k_loops=2,
            p_intrusion=0.0,
            tti_sec=None,
            threat_level="INFO",
            trajectory=[[0.5, 0.5]],
            fps=30.0,
            latency_ms=12.5,
            frame_rgb=frame,
            bbox_xyxy=(140.0, 100.0, 160.0, 120.0),
        )
        assert rec_info.crop_path is None

        rec_crit = logger.log_event(
            frame_idx=2,
            track_id=11,
            cls="drone",
            confidence=0.94,
            p_drone_temporal=0.97,
            k_loops=8,
            p_intrusion=0.875,
            tti_sec=1.2,
            threat_level="CRITICAL",
            trajectory=[[0.45, 0.45], [0.48, 0.48]],
            fps=28.4,
            latency_ms=35.2,
            frame_rgb=frame,
            annotated_rgb=frame,
            bbox_xyxy=(140.0, 100.0, 160.0, 120.0),
            reason="inside_critical_zone",
        )
        assert rec_crit.crop_path is not None
        assert rec_crit.snapshot_path is not None
        crop_path = Path(rec_crit.crop_path)
        snap_path = Path(rec_crit.snapshot_path)
        assert crop_path.exists()
        assert snap_path.exists()

        with Image.open(crop_path) as im:
            # 20x20 box with padding >= 32x32 base, zoomed 4x -> >= 128x128
            assert im.width >= 128
            assert im.height >= 128

        jsonl_rows = logger.read_jsonl()
        sqlite_rows = logger.query_sqlite(threat_level="CRITICAL")
        assert len(jsonl_rows) == 2
        assert len(sqlite_rows) == 1
        assert sqlite_rows[0]["k_loops"] == 8
        assert sqlite_rows[0]["p_intrusion"] == pytest.approx(0.875)
        summary = logger.summary()
        assert summary["crops_saved"] == 1
        assert summary["counts_by_threat"]["CRITICAL"] == 1


def test_profiler_and_tactical_hud_renderer(tmp_path: Path) -> None:
    profiler = PipelineProfiler()
    profiler.start_frame()
    with profiler.stage("spectral"):
        _ = np.zeros((16, 16))
    profiler.record_stage("detect", 10.0)
    profiler.record_stage("track", 2.0)
    profiler.record_stage("temporal", 3.0)
    profiler.record_stage("geofence", 1.0)
    profiler.record_stage("hud", 4.0)
    timings = profiler.end_frame()
    assert timings.total_ms > 0.0
    assert profiler.summary()["num_frames"] == 1

    gf = GeofenceManager.default()
    renderer = TacticalHUDRenderer(geofence=gf)
    frame = np.full((480, 640, 3), 24, dtype=np.uint8)
    cfm = np.linspace([0.38, 0.38], [0.55, 0.55], 10)[None, :, :] + np.random.default_rng(0).normal(
        0.0, 0.01, size=(16, 10, 2)
    )
    overlay = HUDTargetOverlay(
        track_id=7,
        bbox_xyxy=(220.0, 170.0, 250.0, 200.0),
        cls_name="drone",
        confidence=0.93,
        p_drone=0.96,
        threat_level=ThreatLevel.CRITICAL,
        k_loops=8,
        p_intrusion=0.88,
        tti_sec=1.1,
        history_xy=np.array([[0.32, 0.32], [0.35, 0.35], [0.37, 0.37]]),
        cfm_trajectories=np.clip(cfm, 0.0, 1.0),
        kalman_trajectory=np.linspace([0.38, 0.38], [0.55, 0.55], 10),
    )
    tel = HUDFrameTelemetry(
        frame_idx=12,
        modality="RGB",
        mode_label="SAHI-ADAPTIVE",
        fps=32.5,
        latency_ms=30.7,
        confirmed_targets=1,
    )
    rendered = renderer.render(frame, [overlay], tel)
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8
    assert not np.array_equal(rendered, frame)

    gif_path = save_compact_gif([rendered, rendered], tmp_path / "test_hud.gif", fps=10.0)
    assert gif_path.exists()
    assert gif_path.stat().st_size > 0

    fig_path = create_hud_showcase_figure(
        [("Panel A", rendered), ("Panel B", rendered)],
        tmp_path / "showcase.png",
    )
    assert fig_path.exists()


class _SyntheticScriptedDetector:
    """Mock detector returning a drone approaching geofence + a bird over consecutive frames."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self.call_idx = 0

    def predict_image(self, image: np.ndarray, imgsz: int | None = None) -> DetectorPrediction:
        del image, imgsz
        i = self.call_idx
        self.call_idx += 1
        # Drone moves smoothly from top-left (0.10, 0.10) toward CriticalZone (0.35, 0.35)
        dx = int(round((0.10 + 0.018 * i) * self.width))
        dy = int(round((0.10 + 0.018 * i) * self.height))
        drone_box = np.array([dx - 18, dy - 14, dx + 18, dy + 14], dtype=np.float64)

        # Bird flies inside CriticalZone (0.50, 0.50) -> must stay INFO
        bx = int(round((0.48 + 0.005 * i) * self.width))
        by = int(round(0.50 * self.height))
        bird_box = np.array([bx - 10, by - 8, bx + 10, by + 8], dtype=np.float64)

        return DetectorPrediction(
            boxes=np.vstack([drone_box, bird_box]),
            scores=np.array([0.92, 0.85], dtype=np.float64),
            labels=np.array([0, 1], dtype=np.int64),
        )

    def predict_batch(
        self, images: list[np.ndarray], imgsz: int | None = None
    ) -> list[DetectorPrediction]:
        return [self.predict_image(im, imgsz=imgsz) for im in images]


def test_spectral_detection_and_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    rgb_img = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb_img[..., 0] = 40
    rgb_img[..., 1] = 180
    rgb_img[..., 2] = 240
    assert detect_spectral_modality(rgb_img) == "rgb"

    ir_img = np.full((120, 160, 3), 128, dtype=np.uint8)
    assert detect_spectral_modality(ir_img) == "ir"

    cfg = {
        "spectral": {"auto_detect": True, "ir_saturation_threshold": 12.0, "denoising_mode": "none"},
        "detection": {"conf_threshold": 0.25, "low_conf_threshold": 0.10, "sahi": {"mode": "none"}},
        "tracking": {"algorithm": "bytetrack", "confirm_hits": 3, "confirm_window": 5, "max_age": 15},
        "temporal": {"model": "kalman", "horizon_len": 12, "looped_k_min": 2, "looped_k_max": 8},
        "geofencing": {
            "buffer_zone": [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
            "critical_zone": [[0.30, 0.30], [0.70, 0.30], [0.70, 0.70], [0.30, 0.70]],
            "warning_tti_sec": 5.0,
            "critical_tti_sec": 2.0,
            "warning_intrusion_prob": 0.35,
            "critical_intrusion_prob": 0.70,
        },
        "visualization": {"draw_hud": True, "draw_cfm_cone": True, "draw_pip_crop": True},
    }

    frames = []
    for _ in range(14):
        fr = np.zeros((480, 640, 3), dtype=np.uint8)
        fr[..., 1] = 60
        fr[..., 2] = 150
        frames.append(fr)

    with IncidentLogger(output_dir=tmp_path / "incidents") as logger:
        pipe = CounterUASPipeline(
            config=cfg,
            rgb_detector=_SyntheticScriptedDetector(640, 480),
            incident_logger=logger,
            fps=10.0,
        )
        results = pipe.run_frames(frames, save_gif_path=tmp_path / "smoke.gif", gif_fps=10.0)

    assert len(results) == 14
    assert (tmp_path / "smoke.gif").exists()
    # Early frames (before confirm_hits=3) have 0 confirmed tracks; later frames confirm both drone & bird
    assert len(results[0].confirmed_tracks) == 0
    assert len(results[-1].confirmed_tracks) == 2

    # Final frames: drone has escalated into WARNING/CRITICAL while bird remains INFO
    drone_levels = [
        a.threat_level for r in results[3:] for a in r.assessments if a.cls_name == "drone"
    ]
    bird_levels = [
        a.threat_level for r in results[3:] for a in r.assessments if a.cls_name == "bird"
    ]
    assert any(lvl in {ThreatLevel.WARNING, ThreatLevel.CRITICAL} for lvl in drone_levels)
    assert all(lvl == ThreatLevel.INFO for lvl in bird_levels)
    assert any(ov.k_loops > 2 for r in results[5:] for ov in r.overlays if ov.cls_name == "drone")
