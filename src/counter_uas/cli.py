"""Unified CLI for the Counter-UAS Surveillance System."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from counter_uas import __version__
from counter_uas.data.run_exp1 import main as exp1_main

app = typer.Typer(
    name="counter-uas",
    help="Passive Optical Counter-UAS Surveillance System (Detection, SAHI, LiFT-Track, Geofencing).",
    no_args_is_help=True,
)
data_app = typer.Typer(help="Exp 1 dataset conversion, leakage audit, and builders.", no_args_is_help=True)
data_app.command("exp1")(exp1_main)
app.add_typer(data_app, name="data")
console = Console()


@app.command()
def version() -> None:
    """Print package version."""
    console.print(f"[bold cyan]counter-uas[/bold cyan] v{__version__}")


@app.command()
def info(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to pipeline YAML configuration.",
        ),
    ] = Path("configs/pipeline/default.yaml"),
) -> None:
    """Display active pipeline configuration summary."""
    import yaml

    if not config.exists():
        console.print(f"[red]Config not found:[/red] {config}")
        raise typer.Exit(code=1)

    with config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    console.print(f"[bold green]Loaded config:[/bold green] {config}")
    console.print(
        f"  Detection: rgb={cfg['detection']['rgb_model']}, "
        f"ir={cfg['detection']['ir_model']}, imgsz={cfg['detection']['imgsz']}, "
        f"sahi={cfg['detection']['sahi']['mode']}"
    )
    console.print(
        f"  Tracking: {cfg['tracking']['algorithm']} "
        f"(confirm {cfg['tracking']['confirm_hits']}/{cfg['tracking']['confirm_window']})"
    )
    console.print(
        f"  Temporal: {cfg['temporal']['model']} "
        f"(K={cfg['temporal']['looped_k_min']}..{cfg['temporal']['looped_k_max']}, "
        f"CFM samples={cfg['temporal']['cfm_num_samples']})"
    )


@app.command()
def run(
    source: Annotated[
        Path,
        typer.Option("--source", "-s", help="Path to input video file or directory of image frames."),
    ],
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to pipeline YAML configuration."),
    ] = Path("configs/pipeline/default.yaml"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for HUD artifacts and incident logs."),
    ] = Path("outputs/c2_run"),
    rgb_weights: Annotated[
        Path | None,
        typer.Option("--rgb-weights", help="Optional RGB detector checkpoint path."),
    ] = None,
    ir_weights: Annotated[
        Path | None,
        typer.Option("--ir-weights", help="Optional IR detector checkpoint path."),
    ] = None,
    lift_track_weights: Annotated[
        Path | None,
        typer.Option("--lift-track-weights", help="Optional LiFT-Track checkpoint path."),
    ] = None,
    save_gif: Annotated[
        bool,
        typer.Option("--save-gif/--no-save-gif", help="Export compact HUD GIF to output-dir."),
    ] = True,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", help="Optional limit on frames processed."),
    ] = None,
    fps: Annotated[
        float,
        typer.Option("--fps", help="Stream frame rate used for TTI calculation."),
    ] = 30.0,
) -> None:
    """Run the 6-layer Counter-UAS surveillance pipeline on a video or frame directory."""
    import cv2
    import yaml

    from counter_uas.pipeline import CounterUASPipeline
    from counter_uas.telemetry.logger import IncidentLogger

    if not source.exists():
        console.print(f"[red]Source not found:[/red] {source}")
        raise typer.Exit(code=1)

    with config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if rgb_weights is not None:
        cfg.setdefault("detection", {})["rgb_weights"] = str(rgb_weights)
    if ir_weights is not None:
        cfg.setdefault("detection", {})["ir_weights"] = str(ir_weights)
    if lift_track_weights is not None:
        cfg.setdefault("temporal", {})["weights"] = str(lift_track_weights)

    frames_rgb = []
    if source.is_dir():
        img_paths = sorted(
            p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if max_frames is not None:
            img_paths = img_paths[:max_frames]
        for p in img_paths:
            bgr = cv2.imread(str(p))
            if bgr is not None:
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    else:
        cap = cv2.VideoCapture(str(source))
        vid_fps = cap.get(cv2.CAP_PROP_FPS)
        if vid_fps and vid_fps > 1.0:
            fps = float(vid_fps)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max_frames is not None and len(frames_rgb) >= max_frames:
                break
        cap.release()

    if not frames_rgb:
        console.print(f"[red]No readable frames found in:[/red] {source}")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    with IncidentLogger(output_dir=output_dir / "incidents") as logger:
        pipe = CounterUASPipeline(config=cfg, incident_logger=logger, fps=fps)
        gif_path = (output_dir / "demo_hud.gif") if save_gif else None
        results = pipe.run_frames(frames_rgb, save_gif_path=gif_path, gif_fps=min(15.0, fps))
        summary = pipe.profiler.summary()
        inc_summary = logger.summary()

    console.print(
        f"[bold green]Processed {len(results)} frames[/bold green] | "
        f"avg_fps={summary['avg_fps']:.2f} | total_ms={summary['total_ms_mean']:.2f} | "
        f"incidents={inc_summary['total_records']}"
    )


if __name__ == "__main__":
    app()
