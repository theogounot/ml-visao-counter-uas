"""Time the full 6-layer pipeline (HUD included) on the local GPU, or export a HUD clip.

Decoding and incident logging are outside the timed section, as in ``week3_pipeline_benchmark.csv``.

    python scripts/benchmark_pipeline.py --source video.webm --scenario rgb_c2_demo
    python scripts/benchmark_pipeline.py --source video.webm --hud-out hud.mp4 --hold 6
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer
import yaml

from counter_uas.pipeline import CounterUASPipeline
from counter_uas.telemetry.logger import IncidentLogger


def _read_frames(source: Path, max_frames: int, crop_16_9: bool) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(source))
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if crop_16_9:
            height = bgr.shape[1] * 9 // 16
            top = max(0, (bgr.shape[0] - height) // 2)
            bgr = bgr[top : top + height]
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not frames:
        raise typer.BadParameter(f"no readable frames in {source}")
    return frames, float(cap.get(cv2.CAP_PROP_FPS) or 30.0)


def main(
    source: Annotated[Path, typer.Option(help="Input video.")],
    config: Annotated[Path, typer.Option()] = Path("configs/pipeline/c2_demo.yaml"),
    weights_dir: Annotated[Path, typer.Option()] = Path("weights"),
    scenario: Annotated[str, typer.Option(help="Row label in the CSV.")] = "rgb_c2_demo",
    sahi: Annotated[str | None, typer.Option(help="Override: none, full or adaptive.")] = None,
    max_frames: Annotated[int, typer.Option()] = 240,
    repeats: Annotated[int, typer.Option()] = 3,
    output_csv: Annotated[Path, typer.Option(help="Rows are appended.")] = Path(
        "outputs/pipeline_benchmark.csv"
    ),
    hud_out: Annotated[Path | None, typer.Option(help="Write a 16:9 HUD MP4 and exit.")] = None,
    hold: Annotated[int, typer.Option(help="Source repeats each image N times; keep the last.")] = 1,
) -> None:
    """Benchmark the pipeline or export its HUD."""
    import torch

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if sahi is not None:
        cfg["detection"]["sahi"]["mode"] = sahi
    cfg["detection"]["rgb_weights"] = str(weights_dir / "yolo26s_rgb_1280.pt")
    cfg["detection"]["ir_weights"] = str(weights_dir / "yolo26s_ir_transfer_640.pt")
    cfg["temporal"]["weights"] = str(weights_dir / "lift_track_best.pt")
    frames, fps = _read_frames(source, max_frames, crop_16_9=hud_out is not None)
    height, width = frames[0].shape[:2]
    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    rows = []
    for repeat in range(1, 2 if hud_out else repeats + 1):
        with tempfile.TemporaryDirectory() as tmp, IncidentLogger(output_dir=Path(tmp)) as logger:
            pipe = CounterUASPipeline(config=cfg, incident_logger=logger, fps=fps)
            results = pipe.run_frames(frames)
            summary = pipe.profiler.summary()
        if hud_out is not None:
            shown = results[hold - 1 :: hold]
            hud_out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(hud_out), cv2.VideoWriter_fourcc(*"mp4v"), fps / hold, (width, height)
            )
            for res in shown:
                writer.write(cv2.cvtColor(res.hud_frame_rgb, cv2.COLOR_RGB2BGR))
            writer.release()
            tracked = sum(bool(res.assessments) for res in shown)
            typer.echo(f"{hud_out}: {len(shown)} images, confirmed target in {tracked}")
            return
        rows.append(
            {
                "scenario": scenario,
                "repeat": repeat,
                "hardware": hardware,
                "resolution": f"{width}x{height}",
                "tracker": cfg["tracking"]["algorithm"],
                "sahi": cfg["detection"]["sahi"]["mode"],
                **{key: round(value, 3) for key, value in summary.items()},
            }
        )
        typer.echo(f"{scenario} #{repeat}: {summary['avg_fps']:.1f} FPS")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    is_new = not output_csv.exists()
    with output_csv.open("a", newline="", encoding="utf-8") as fh:
        writer_csv = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if is_new:
            writer_csv.writeheader()
        writer_csv.writerows(rows)


if __name__ == "__main__":
    typer.run(main)
