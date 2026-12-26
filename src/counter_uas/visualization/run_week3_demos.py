"""End-to-end Week 3 C2 HUD demo generator and stage-by-stage pipeline benchmark."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
import typer

from counter_uas.detection.sahi_adaptive import AdaptiveSAHIDetector, UltralyticsDetectorAdapter
from counter_uas.geofencing.risk_engine import RiskEngine
from counter_uas.geofencing.zones import BufferZone, CriticalZone, GeofenceManager
from counter_uas.pipeline import CounterUASPipeline
from counter_uas.telemetry.logger import IncidentLogger
from counter_uas.visualization.demo_generator import create_hud_showcase_figure

app = typer.Typer(help="Generate Week 3 C2 HUD demos (RGB, IR, 4K SAHI) and pipeline benchmarks.")


def _load_video_frames(
    video_path: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 75,
    stride: int = 1,
) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps < 1.0:
        fps = 25.0

    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx >= start_frame and ((idx - start_frame) % max(1, stride) == 0):
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames, fps


def _natural_sort_key(path: Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _load_frame_dir(
    frame_dir: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 75,
    stride: int = 1,
) -> list[np.ndarray]:
    imgs = sorted(
        (p for p in frame_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=_natural_sort_key,
    )
    selected = imgs[start_frame::max(1, stride)][:max_frames]
    frames: list[np.ndarray] = []
    for p in selected:
        bgr = cv2.imread(str(p))
        if bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


def _find_dut_video_and_window(
    dut_tracking_root: Path,
    preferred_video: str | None = None,
    num_frames: int = 75,
) -> tuple[Path, int, GeofenceManager]:
    """Select a DUT tracking sequence with strong motion and place geofence around the final segment."""
    vid_root = dut_tracking_root / "Anti-UAV-Tracking-V0"
    gt_root = dut_tracking_root / "Anti-UAV-Tracking-V0GT"
    candidates = sorted(vid_root.iterdir(), key=_natural_sort_key) if vid_root.exists() else []
    if preferred_video:
        candidates = [vid_root / preferred_video] + [c for c in candidates if c.name != preferred_video]

    best_choice: tuple[float, Path, int, GeofenceManager] | None = None
    for vid_dir in candidates:
        if not vid_dir.is_dir():
            continue
        gt_file = gt_root / f"{vid_dir.name}_gt.txt"
        if not gt_file.exists():
            continue
        first_img = next(
            (p for p in sorted(vid_dir.iterdir(), key=_natural_sort_key) if p.suffix.lower() in {".jpg", ".png"}),
            None,
        )
        if first_img is None:
            continue
        sample = cv2.imread(str(first_img))
        if sample is None:
            continue
        ih, iw = sample.shape[:2]

        pts: list[tuple[float, float]] = []
        with gt_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = [float(x) for x in line.strip().replace(",", " ").split() if x]
                if len(parts) >= 4:
                    cx = (parts[0] + 0.5 * parts[2]) / iw
                    cy = (parts[1] + 0.5 * parts[3]) / ih
                    pts.append((float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))))
        if len(pts) < num_frames:
            continue

        # Find window of `num_frames` with highest end-to-end displacement
        for start in range(0, len(pts) - num_frames + 1, 25):
            win = pts[start : start + num_frames]
            disp = float(np.hypot(win[-1][0] - win[0][0], win[-1][1] - win[0][1]))
            if best_choice is None or disp > best_choice[0]:
                # Place CriticalZone around the last 15% of the trajectory so MONITORING -> WARNING -> CRITICAL is visible
                tx, ty = win[int(len(win) * 0.85)]
                cx_min = float(np.clip(tx - 0.10, 0.05, 0.75))
                cy_min = float(np.clip(ty - 0.10, 0.05, 0.75))
                cx_max = float(np.clip(cx_min + 0.20, cx_min + 0.14, 0.95))
                cy_max = float(np.clip(cy_min + 0.20, cy_min + 0.14, 0.95))

                bx_min = float(np.clip(cx_min - 0.10, 0.02, 0.75))
                by_min = float(np.clip(cy_min - 0.10, 0.02, 0.75))
                bx_max = float(np.clip(cx_max + 0.10, bx_min + 0.22, 0.98))
                by_max = float(np.clip(cy_max + 0.10, by_min + 0.22, 0.98))

                gf = GeofenceManager(
                    buffer_zone=BufferZone([(bx_min, by_min), (bx_max, by_min), (bx_max, by_max), (bx_min, by_max)]),
                    critical_zone=CriticalZone([(cx_min, cy_min), (cx_max, cy_min), (cx_max, cy_max), (cx_min, cy_max)]),
                )
                best_choice = (disp, vid_dir, start, gf)

    if best_choice is None:
        raise FileNotFoundError(f"No suitable DUT tracking video found in {dut_tracking_root}")
    return best_choice[1], best_choice[2], best_choice[3]


def _find_anti_uav_ir_video(anti_uav_root: Path, num_frames: int = 75) -> tuple[Path, int, GeofenceManager]:
    """Find an Anti-UAV test IR video with visible target motion."""
    test_dir = anti_uav_root / "test"
    seq_dirs = sorted(test_dir.iterdir()) if test_dir.exists() else []
    for seq in seq_dirs:
        ir_mp4 = seq / "infrared.mp4"
        ir_json = seq / "infrared.json"
        if not (ir_mp4.exists() and ir_json.exists()):
            continue
        with ir_json.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        exist = meta.get("exist", [])
        rects = meta.get("gt_rect", [])
        if sum(exist[:num_frames]) < int(0.8 * num_frames):
            continue
        cap = cv2.VideoCapture(str(ir_mp4))
        iw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        ih = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 512)
        cap.release()
        valid_pts = [
            ((r[0] + 0.5 * r[2]) / max(1, iw), (r[1] + 0.5 * r[3]) / max(1, ih))
            for ex, r in zip(exist[:num_frames], rects[:num_frames], strict=False)
            if ex == 1 and len(r) == 4 and r[2] > 0 and r[3] > 0
        ]
        if len(valid_pts) < 40:
            continue
        tx, ty = valid_pts[int(len(valid_pts) * 0.82)]
        cx_min = float(np.clip(tx - 0.10, 0.05, 0.75))
        cy_min = float(np.clip(ty - 0.10, 0.05, 0.75))
        cx_max = float(np.clip(cx_min + 0.20, cx_min + 0.14, 0.95))
        cy_max = float(np.clip(cy_min + 0.20, cy_min + 0.14, 0.95))
        bx_min = float(np.clip(cx_min - 0.10, 0.02, 0.75))
        by_min = float(np.clip(cy_min - 0.10, 0.02, 0.75))
        bx_max = float(np.clip(cx_max + 0.10, bx_min + 0.22, 0.98))
        by_max = float(np.clip(cy_max + 0.10, by_min + 0.22, 0.98))
        gf = GeofenceManager(
            buffer_zone=BufferZone([(bx_min, by_min), (bx_max, by_min), (bx_max, by_max), (bx_min, by_max)]),
            critical_zone=CriticalZone([(cx_min, cy_min), (cx_max, cy_min), (cx_max, cy_max), (cx_min, cy_max)]),
        )
        return ir_mp4, 0, gf
    raise FileNotFoundError(f"No suitable Anti-UAV IR video found in {anti_uav_root}")


def _find_det_fly_4k_sequence(
    base_dir: Path,
    det_fly_root: Path,
    max_frames: int = 50,
) -> list[Path]:
    """Find a held-out test 4K Det-Fly sequence with tiny (<1% area) drones."""
    manifest_path = base_dir / "data" / "manifests" / "det_fly.parquet"
    if manifest_path.exists():
        import pandas as pd

        df = pd.read_parquet(manifest_path)
        sub = df[(df["split"] == "test") & (df["width"] >= 3840) & (df["size_bucket"] == "tiny")]
        if len(sub) > 0:
            counts = sub.groupby("group_id").size().sort_values(ascending=False)
            best_gid = str(counts.index[0])
            seq_df = sub[sub["group_id"] == best_gid]
            paths = sorted((Path(p) for p in seq_df["path"].tolist()), key=_natural_sort_key)
            paths = [p for p in paths if p.exists()]
            if len(paths) >= 15:
                return paths[:max_frames]

    imgs = sorted(det_fly_root.rglob("*.jpg"))
    if not imgs:
        imgs = sorted(det_fly_root.rglob("*.png"))
    if not imgs:
        raise FileNotFoundError(f"No Det-Fly images found under {det_fly_root}")
    return sorted(imgs, key=_natural_sort_key)[:max_frames]


def _pick_showcase_frame(results: list[Any]) -> np.ndarray:
    """Pick the most informative frame (prefer CRITICAL/WARNING with confirmed targets)."""
    best = results[len(results) // 2]
    best_score = -1.0
    for r in results:
        if not r.assessments:
            continue
        max_prio = max(a.threat_level.priority for a in r.assessments)
        max_p = max(a.p_intrusion for a in r.assessments)
        score = max_prio * 10.0 + max_p + 0.01 * len(r.confirmed_tracks)
        if score > best_score:
            best_score = score
            best = r
    return best.hud_frame_rgb


@app.command()
def main(
    base_dir: Annotated[
        Path, typer.Option(help="Workspace base directory.")
    ] = Path("."),
    repo_dir: Annotated[
        Path, typer.Option(help="Repository root for saving outputs.")
    ] = Path("."),
    rgb_weights: Annotated[
        Path, typer.Option(help="Trained RGB YOLO26s checkpoint.")
    ] = Path("./runs/week1_yolo26s_baseline/train/weights/best.pt"),
    ir_weights: Annotated[
        Path, typer.Option(help="Trained IR YOLO26s checkpoint.")
    ] = Path("./runs/exp5_ir_transfer/train/weights/best.pt"),
    sahi_weights: Annotated[
        Path, typer.Option(help="Trained 640px YOLO26s checkpoint for Adaptive SAHI.")
    ] = Path("./runs/exp2_yolo26s_640/train/weights/best.pt"),
    lift_track_weights: Annotated[
        Path, typer.Option(help="Trained LiFT-Track checkpoint.")
    ] = Path("./runs/exp6_lift_track/lift_track_best.pt"),
    device: Annotated[str, typer.Option(help="Torch device for inference.")] = "cuda:0",
) -> None:
    """Generate real H100 demo GIFs, 3-panel showcase PNG, and end-to-end latency benchmark."""
    assets_dir = repo_dir / "docs" / "assets"
    fig_dir = repo_dir / "experiments" / "figures"
    res_dir = repo_dir / "experiments" / "results"
    inc_root = base_dir / "runs" / "week3_demo_incidents"
    assets_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    lt_weights_arg = str(lift_track_weights) if lift_track_weights.exists() else None
    sahi_w_path = sahi_weights if sahi_weights.exists() else rgb_weights

    benchmark_rows: list[dict[str, Any]] = []
    showcase_panels: list[tuple[str, np.ndarray]] = []

    # ------------------------------------------------------------------
    # Demo 1: RGB C2 Geofence + LiFT-Track CFM (DUT Anti-UAV Tracking)
    # ------------------------------------------------------------------
    dut_root = base_dir / "data" / "raw" / "dut_anti_uav" / "tracking"
    dut_vid_dir, dut_start, dut_gf = _find_dut_video_and_window(dut_root, num_frames=75)
    rgb_frames = _load_frame_dir(dut_vid_dir, start_frame=dut_start, max_frames=75, stride=1)

    rgb_det = UltralyticsDetectorAdapter(rgb_weights, imgsz=1280, conf_threshold=0.10, device=device)
    # Warmup 2 frames so CUDA/TensorRT kernels are warmed before profiling
    for fr in rgb_frames[:2]:
        rgb_det.predict_image(fr)

    with IncidentLogger(output_dir=inc_root / "rgb_c2", snapshot_cooldown_frames=5) as rgb_logger:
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
            risk_engine=RiskEngine(dut_gf, fps=25.0),
            incident_logger=rgb_logger,
            fps=25.0,
            device=device,
        )
        rgb_results = rgb_pipe.run_frames(
            rgb_frames,
            save_gif_path=assets_dir / "demo_rgb_geofence_cfm.gif",
            gif_fps=12.0,
        )
        rgb_summary = rgb_pipe.profiler.summary()
        rgb_inc = rgb_logger.summary()

    benchmark_rows.append(
        {
            "scenario": "rgb_c2_yolo26s_1280",
            "sequence": dut_vid_dir.name,
            "resolution": f"{rgb_frames[0].shape[1]}x{rgb_frames[0].shape[0]}",
            **rgb_summary,
            "incidents_logged": rgb_inc["total_records"],
            "crops_saved": rgb_inc["crops_saved"],
            "critical_events": rgb_inc["counts_by_threat"].get("CRITICAL", 0),
            "warning_events": rgb_inc["counts_by_threat"].get("WARNING", 0),
        }
    )
    showcase_panels.append(("RGB C2 — BoT-SORT + LiFT-Track CFM", _pick_showcase_frame(rgb_results)))

    # ------------------------------------------------------------------
    # Demo 2: Thermal IR Night (Anti-UAV Test IR + YOLO26s-IR Transfer)
    # ------------------------------------------------------------------
    anti_uav_root = base_dir / "data" / "raw" / "anti_uav"
    ir_mp4, ir_start, ir_gf = _find_anti_uav_ir_video(anti_uav_root, num_frames=75)
    ir_frames, ir_fps = _load_video_frames(ir_mp4, start_frame=ir_start, max_frames=75, stride=1)

    ir_det = UltralyticsDetectorAdapter(ir_weights, imgsz=640, conf_threshold=0.10, device=device)
    for fr in ir_frames[:2]:
        ir_det.predict_image(fr)

    with IncidentLogger(output_dir=inc_root / "ir_night", snapshot_cooldown_frames=5) as ir_logger:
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
            risk_engine=RiskEngine(ir_gf, fps=ir_fps),
            incident_logger=ir_logger,
            fps=ir_fps,
            device=device,
        )
        ir_results = ir_pipe.run_frames(
            ir_frames,
            save_gif_path=assets_dir / "demo_ir_night.gif",
            gif_fps=12.0,
        )
        ir_summary = ir_pipe.profiler.summary()
        ir_inc = ir_logger.summary()

    benchmark_rows.append(
        {
            "scenario": "ir_night_yolo26s_ir_640",
            "sequence": ir_mp4.parent.name,
            "resolution": f"{ir_frames[0].shape[1]}x{ir_frames[0].shape[0]}",
            **ir_summary,
            "incidents_logged": ir_inc["total_records"],
            "crops_saved": ir_inc["crops_saved"],
            "critical_events": ir_inc["counts_by_threat"].get("CRITICAL", 0),
            "warning_events": ir_inc["counts_by_threat"].get("WARNING", 0),
        }
    )
    showcase_panels.append(("Thermal IR Night — YOLO26s-IR + CFM", _pick_showcase_frame(ir_results)))

    # ------------------------------------------------------------------
    # Demo 3: 4K Det-Fly with Adaptive SAHI (K=5) + 4x PiP Zoom
    # ------------------------------------------------------------------
    det_fly_root = base_dir / "data" / "raw" / "det_fly"
    df_paths = _find_det_fly_4k_sequence(base_dir, det_fly_root, max_frames=45)
    df_frames = []
    for p in df_paths:
        bgr = cv2.imread(str(p))
        if bgr is not None:
            df_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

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
    with IncidentLogger(output_dir=inc_root / "detfly_4k_sahi", snapshot_cooldown_frames=5) as df_logger:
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
            risk_engine=RiskEngine(df_gf, fps=15.0),
            incident_logger=df_logger,
            fps=15.0,
            device=device,
        )
        df_results = df_pipe.run_frames(
            df_frames,
            save_gif_path=assets_dir / "demo_4k_sahi_adaptive.gif",
            gif_fps=10.0,
        )
        df_summary = df_pipe.profiler.summary()
        df_inc = df_logger.summary()

    benchmark_rows.append(
        {
            "scenario": "detfly_4k_adaptive_sahi_k5",
            "sequence": df_paths[0].parent.name,
            "resolution": f"{df_frames[0].shape[1]}x{df_frames[0].shape[0]}",
            **df_summary,
            "sahi_avg_passes": round(sahi_det.stats.avg_passes_per_frame, 2),
            "incidents_logged": df_inc["total_records"],
            "crops_saved": df_inc["crops_saved"],
            "critical_events": df_inc["counts_by_threat"].get("CRITICAL", 0),
            "warning_events": df_inc["counts_by_threat"].get("WARNING", 0),
        }
    )
    showcase_panels.append(("4K Det-Fly — Adaptive SAHI (K=5) + 4x PiP", _pick_showcase_frame(df_results)))

    # ------------------------------------------------------------------
    # Save 3-panel showcase PNG + benchmark CSV & JSON
    # ------------------------------------------------------------------
    create_hud_showcase_figure(showcase_panels, fig_dir / "week3_hud_showcase.png")

    csv_path = res_dir / "week3_pipeline_benchmark.csv"
    fieldnames = sorted({k for row in benchmark_rows for k in row})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(benchmark_rows)

    json_path = res_dir / "week3_pipeline_benchmark.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "device": device,
                "lift_track_weights_used": lt_weights_arg,
                "pid": os.getpid(),
                "scenarios": benchmark_rows,
            },
            fh,
            indent=2,
        )

    typer.echo(f"Generated Week 3 demos & benchmarks -> {csv_path}")


if __name__ == "__main__":
    app()
