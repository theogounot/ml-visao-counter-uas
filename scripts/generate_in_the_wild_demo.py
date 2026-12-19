"""Generate 1080p@30fps C2 HUD demo clips (DUT RGB, Anti-UAV IR, Det-Fly 4K SAHI, and In-The-Wild)."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
import typer

from counter_uas.detection.sahi_adaptive import AdaptiveSAHIDetector, UltralyticsDetectorAdapter
from counter_uas.geofencing.risk_engine import RiskEngine
from counter_uas.geofencing.zones import BufferZone, CriticalZone, GeofenceManager
from counter_uas.pipeline import CounterUASPipeline
from counter_uas.visualization.run_week3_demos import (
    _find_anti_uav_ir_video,
    _find_det_fly_4k_sequence,
    _find_dut_video_and_window,
    _load_frame_dir,
    _load_video_frames,
)

app = typer.Typer(help="Generate 1080p H.264 C2 HUD demo clips on LCAA H100.")

WILD_VIDEO_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/0/0f/"
    "BLM_drone_training_%2834216006294%29.webm"
)
WILD_VIDEO_ATTRIBUTION = (
    "BLM drone training (34216006294).webm — U.S. Bureau of Land Management (Public Domain)"
)


def _find_ffmpeg() -> str:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("ffmpeg not found in PATH or imageio_ffmpeg.") from exc


def _letterbox_1080p(frame_rgb: np.ndarray, bg_rgb: tuple[int, int, int] = (11, 17, 32)) -> np.ndarray:
    """Resize preserving aspect ratio and pad onto a 1920x1080 RGB canvas."""
    h, w = frame_rgb.shape[:2]
    if (w, h) == (1920, 1080):
        return np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    scale = min(1920.0 / max(1, w), 1080.0 / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (nw, nh), interpolation=interp)
    canvas = np.empty((1080, 1920, 3), dtype=np.uint8)
    canvas[:, :] = bg_rgb
    x0 = (1920 - nw) // 2
    y0 = (1080 - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _write_mp4_1080p(
    frames_rgb: list[np.ndarray],
    out_path: Path,
    *,
    source_fps: float,
    target_fps: int = 30,
) -> dict[str, Any]:
    """Encode RGB frames to 1920x1080 H.264 MP4 at target_fps using ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        f"{source_fps:.3f}",
        "-i",
        "-",
        "-r",
        str(target_fps),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_rgb:
            frame_1080 = _letterbox_1080p(fr)
            proc.stdin.write(frame_1080.tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {out_path}")

    duration_sec = len(frames_rgb) / max(1.0, float(source_fps))
    return {
        "path": str(out_path),
        "num_source_frames": len(frames_rgb),
        "source_fps": round(float(source_fps), 2),
        "output_fps": target_fps,
        "duration_sec": round(duration_sec, 2),
        "size_bytes": out_path.stat().st_size,
    }


def _download_wild_video(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        WILD_VIDEO_URL,
        headers={"User-Agent": "counter-uas-academic-demo/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dest


def _extract_wild_flight_frames(
    video_path: Path,
    *,
    start_sec: float = 15.0,
    end_sec: float = 23.5,
) -> tuple[list[np.ndarray], float]:
    """Extract clean outdoor flight frames and center-crop 1920x1280 -> 1920x1080."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open wild video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps < 1.0:
        fps = 30.0
    start_idx = int(round(start_sec * fps))
    end_idx = int(round(end_sec * fps))

    frames: list[np.ndarray] = []
    idx = 0
    while idx <= end_idx:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx >= start_idx:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if w == 1920 and h > 1080:
                # Keep upper-middle 1080px so sky and drone flight zone stay framed
                y0 = max(0, min(h - 1080, 40))
                rgb = rgb[y0 : y0 + 1080, :, :]
            frames.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        idx += 1
    cap.release()
    return frames, fps


def _summarize_results(results: list[Any], pipe: CounterUASPipeline) -> dict[str, Any]:
    total = max(1, len(results))
    det_frames = sum(1 for r in results if len(r.detections) > 0)
    drone_frames = sum(
        1
        for r in results
        if len(r.detections) > 0 and any(int(lbl) == 0 for lbl in r.detections.labels)
    )
    confirmed_frames = sum(1 for r in results if len(r.confirmed_tracks) > 0)
    critical = sum(
        1
        for r in results
        for a in r.assessments
        if a.threat_level.value == "CRITICAL"
    )
    warning = sum(
        1
        for r in results
        for a in r.assessments
        if a.threat_level.value == "WARNING"
    )
    prof = pipe.profiler.summary()
    return {
        "frames": len(results),
        "frames_with_detections": det_frames,
        "frames_with_drone_det": drone_frames,
        "drone_detection_rate_pct": round(100.0 * drone_frames / total, 2),
        "frames_with_confirmed_track": confirmed_frames,
        "confirmed_track_rate_pct": round(100.0 * confirmed_frames / total, 2),
        "critical_assessments": critical,
        "warning_assessments": warning,
        "avg_fps": round(float(prof.get("avg_fps", 0.0)), 2),
        "total_ms_mean": round(float(prof.get("total_ms_mean", 0.0)), 2),
    }


@app.command()
def main(
    base_dir: Annotated[Path, typer.Option()] = Path("."),
    repo_dir: Annotated[Path, typer.Option()] = Path("."),
    wild_video: Annotated[Path | None, typer.Option()] = None,
    out_dir: Annotated[Path | None, typer.Option()] = None,
    rgb_weights: Annotated[Path, typer.Option()] = Path(
        "./runs/week1_yolo26s_baseline/train/weights/best.pt"
    ),
    ir_weights: Annotated[Path, typer.Option()] = Path(
        "./runs/exp5_ir_transfer/train/weights/best.pt"
    ),
    sahi_weights: Annotated[Path, typer.Option()] = Path(
        "./runs/exp2_yolo26s_640/train/weights/best.pt"
    ),
    lift_track_weights: Annotated[Path, typer.Option()] = Path(
        "./runs/exp6_lift_track/lift_track_best.pt"
    ),
    device: Annotated[str, typer.Option()] = "cuda:0",
) -> None:
    """Render 4 crisp 1080p@30fps C2 HUD MP4 clips + sample frames + summary JSON."""
    clips_dir = out_dir or (repo_dir / "docs" / "video" / "clips")
    clips_dir.mkdir(parents=True, exist_ok=True)
    lt_weights_arg = str(lift_track_weights) if lift_track_weights.exists() else None
    sahi_w_path = sahi_weights if sahi_weights.exists() else rgb_weights

    summary: dict[str, Any] = {"device": device, "clips": {}}

    # Shared RGB detector @ 1280
    rgb_det = UltralyticsDetectorAdapter(rgb_weights, imgsz=1280, conf_threshold=0.10, device=device)

    # 1. DUT RGB C2 (120 frames @ 15fps -> 8.0s @ 30fps)
    dut_root = base_dir / "data" / "raw" / "dut_anti_uav" / "tracking"
    dut_vid_dir, dut_start, dut_gf = _find_dut_video_and_window(dut_root, num_frames=120)
    rgb_frames = _load_frame_dir(dut_vid_dir, start_frame=dut_start, max_frames=120, stride=1)
    for fr in rgb_frames[:2]:
        rgb_det.predict_image(fr)

    rgb_pipe = CounterUASPipeline(
        config={
            "spectral": {"auto_detect": True, "ir_saturation_threshold": 12.0},
            "detection": {"conf_threshold": 0.25, "low_conf_threshold": 0.10, "sahi": {"mode": "none"}},
            "tracking": {"algorithm": "botsort", "confirm_hits": 3, "confirm_window": 5, "max_age": 20},
            "temporal": {"model": "lift_track", "weights": lt_weights_arg, "horizon_len": 15, "looped_k_min": 2, "looped_k_max": 8},
            "visualization": {"draw_hud": True, "draw_cfm_cone": True, "draw_pip_crop": True},
        },
        rgb_detector=rgb_det,
        geofence=dut_gf,
        risk_engine=RiskEngine(dut_gf, fps=15.0),
        fps=15.0,
        device=device,
    )
    rgb_results = rgb_pipe.run_frames(rgb_frames)
    rgb_mp4_meta = _write_mp4_1080p(
        [r.hud_frame_rgb for r in rgb_results],
        clips_dir / "demo_rgb_dut_1080p.mp4",
        source_fps=15.0,
        target_fps=30,
    )
    summary["clips"]["rgb_dut"] = {
        "sequence": dut_vid_dir.name,
        **_summarize_results(rgb_results, rgb_pipe),
        **rgb_mp4_meta,
    }
    typer.echo(f"[1/4] DUT RGB C2 -> {rgb_mp4_meta['path']} ({summary['clips']['rgb_dut']['drone_detection_rate_pct']}% det)")

    # 2. Anti-UAV IR Night (120 frames @ 15fps -> 8.0s @ 30fps)
    anti_uav_root = base_dir / "data" / "raw" / "anti_uav"
    ir_mp4, ir_start, ir_gf = _find_anti_uav_ir_video(anti_uav_root, num_frames=120)
    ir_frames, _ = _load_video_frames(ir_mp4, start_frame=ir_start, max_frames=120, stride=1)
    ir_det = UltralyticsDetectorAdapter(ir_weights, imgsz=640, conf_threshold=0.10, device=device)
    for fr in ir_frames[:2]:
        ir_det.predict_image(fr)

    ir_pipe = CounterUASPipeline(
        config={
            "spectral": {"auto_detect": True, "ir_saturation_threshold": 12.0},
            "detection": {"conf_threshold": 0.25, "low_conf_threshold": 0.10, "sahi": {"mode": "none"}},
            "tracking": {"algorithm": "botsort", "confirm_hits": 3, "confirm_window": 5, "max_age": 20},
            "temporal": {"model": "lift_track", "weights": lt_weights_arg, "horizon_len": 15, "looped_k_min": 2, "looped_k_max": 8},
            "visualization": {"draw_hud": True, "draw_cfm_cone": True, "draw_pip_crop": True},
        },
        ir_detector=ir_det,
        geofence=ir_gf,
        risk_engine=RiskEngine(ir_gf, fps=15.0),
        fps=15.0,
        device=device,
    )
    ir_results = ir_pipe.run_frames(ir_frames)
    ir_mp4_meta = _write_mp4_1080p(
        [r.hud_frame_rgb for r in ir_results],
        clips_dir / "demo_ir_night_1080p.mp4",
        source_fps=15.0,
        target_fps=30,
    )
    summary["clips"]["ir_night"] = {
        "sequence": ir_mp4.parent.name,
        **_summarize_results(ir_results, ir_pipe),
        **ir_mp4_meta,
    }
    typer.echo(f"[2/4] Anti-UAV IR Night -> {ir_mp4_meta['path']} ({summary['clips']['ir_night']['drone_detection_rate_pct']}% det)")

    # 3. Det-Fly 4K Adaptive SAHI K=5 (60 frames @ 8fps -> 7.5s @ 30fps)
    det_fly_root = base_dir / "data" / "raw" / "det_fly"
    df_paths = _find_det_fly_4k_sequence(base_dir, det_fly_root, max_frames=60)
    df_frames = [
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for p in df_paths
        if (bgr := cv2.imread(str(p))) is not None
    ]
    sahi_base = UltralyticsDetectorAdapter(sahi_w_path, imgsz=640, conf_threshold=0.10, device=device)
    sahi_det = AdaptiveSAHIDetector(
        detector=sahi_base,
        keyframe_interval=5,
        slice_size=1024,
        overlap_ratio=0.20,
        roi_min_size=512,
        roi_max_size=768,
        roi_margin_scale=3.0,
        full_frame_imgsz=1024,
        conf_threshold=0.15,
    )
    for fr in df_frames[:2]:
        sahi_det.predict_frame(fr)
    sahi_det.reset()

    df_gf = GeofenceManager.default()
    df_pipe = CounterUASPipeline(
        config={
            "spectral": {"auto_detect": True, "ir_saturation_threshold": 12.0},
            "detection": {"conf_threshold": 0.25, "low_conf_threshold": 0.10, "sahi": {"mode": "adaptive"}},
            "tracking": {"algorithm": "bytetrack", "confirm_hits": 2, "confirm_window": 4, "max_age": 15},
            "temporal": {"model": "lift_track", "weights": lt_weights_arg, "horizon_len": 15, "looped_k_min": 2, "looped_k_max": 8},
            "visualization": {"draw_hud": True, "draw_cfm_cone": True, "draw_pip_crop": True},
        },
        rgb_detector=sahi_det,
        geofence=df_gf,
        risk_engine=RiskEngine(df_gf, fps=10.0),
        fps=10.0,
        device=device,
    )
    df_results = df_pipe.run_frames(df_frames)
    df_mp4_meta = _write_mp4_1080p(
        [r.hud_frame_rgb for r in df_results],
        clips_dir / "demo_4k_sahi_1080p.mp4",
        source_fps=8.0,
        target_fps=30,
    )
    summary["clips"]["detfly_4k_sahi"] = {
        "sequence": df_paths[0].parent.name,
        "sahi_avg_passes": round(sahi_det.stats.avg_passes_per_frame, 2),
        **_summarize_results(df_results, df_pipe),
        **df_mp4_meta,
    }
    typer.echo(f"[3/4] Det-Fly 4K SAHI -> {df_mp4_meta['path']} ({summary['clips']['detfly_4k_sahi']['drone_detection_rate_pct']}% det)")

    # 4. In-The-Wild Public Domain Internet Drone Video (BLM Drone Training)
    wild_path = wild_video or (base_dir / "data" / "raw" / "in_the_wild" / "blm_drone_training.webm")
    if not wild_path.exists():
        _download_wild_video(wild_path)
    wild_frames, wild_fps = _extract_wild_flight_frames(wild_path, start_sec=15.0, end_sec=23.5)

    # Upper-sky/mid-air geofence matching where the quadcopter hovers & maneuvers
    wild_gf = GeofenceManager(
        buffer_zone=BufferZone([(0.24, 0.08), (0.66, 0.08), (0.66, 0.48), (0.24, 0.48)]),
        critical_zone=CriticalZone([(0.32, 0.13), (0.58, 0.13), (0.58, 0.36), (0.32, 0.36)]),
    )
    wild_pipe = CounterUASPipeline(
        config={
            "spectral": {"auto_detect": True, "ir_saturation_threshold": 12.0},
            "detection": {"conf_threshold": 0.25, "low_conf_threshold": 0.10, "sahi": {"mode": "none"}},
            "tracking": {"algorithm": "botsort", "confirm_hits": 3, "confirm_window": 5, "max_age": 20},
            "temporal": {"model": "lift_track", "weights": lt_weights_arg, "horizon_len": 15, "looped_k_min": 2, "looped_k_max": 8},
            "visualization": {"draw_hud": True, "draw_cfm_cone": True, "draw_pip_crop": True},
        },
        rgb_detector=rgb_det,
        geofence=wild_gf,
        risk_engine=RiskEngine(wild_gf, fps=wild_fps),
        fps=wild_fps,
        device=device,
    )
    wild_results = wild_pipe.run_frames(wild_frames)
    wild_mp4_meta = _write_mp4_1080p(
        [r.hud_frame_rgb for r in wild_results],
        clips_dir / "demo_in_the_wild_1080p.mp4",
        source_fps=wild_fps,
        target_fps=30,
    )
    summary["clips"]["in_the_wild"] = {
        "source": WILD_VIDEO_ATTRIBUTION,
        "url": WILD_VIDEO_URL,
        **_summarize_results(wild_results, wild_pipe),
        **wild_mp4_meta,
    }
    # Export 3 sample frames for visual verification
    for idx_i, f_idx in enumerate(
        [int(len(wild_results) * 0.15), int(len(wild_results) * 0.50), int(len(wild_results) * 0.85)]
    ):
        bgr = cv2.cvtColor(wild_results[f_idx].hud_frame_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(clips_dir / f"wild_sample_{idx_i}.png"), bgr)

    summary_path = clips_dir / "clips_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    typer.echo(
        f"[4/4] In-The-Wild -> {wild_mp4_meta['path']} "
        f"({summary['clips']['in_the_wild']['drone_detection_rate_pct']}% det, "
        f"{summary['clips']['in_the_wild']['confirmed_track_rate_pct']}% tracked)"
    )


if __name__ == "__main__":
    app()
