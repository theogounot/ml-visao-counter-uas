"""Compact GIF exporter and publication showcase PNG generator for C2 HUD demos."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _resize_frame_rgb(frame_rgb: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    if w <= max_width:
        return frame_rgb
    new_h = max(2, int(round(h * (max_width / float(w)))))
    pil = Image.fromarray(frame_rgb)
    resized = pil.resize((max_width, new_h), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def save_compact_gif(
    frames_rgb: Sequence[np.ndarray],
    output_path: str | Path,
    *,
    fps: float = 12.0,
    max_width: int = 860,
    max_size_mb: float = 5.5,
) -> Path:
    """Save a sequence of RGB frames as a crisp, Git-friendly animated GIF under ``max_size_mb``."""
    if not frames_rgb:
        raise ValueError("Cannot export empty frame sequence to GIF.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / max(1.0, float(fps)))))

    # Try progressively tighter width / color quantization only if file exceeds max_size_mb
    width_candidates = [max_width, min(max_width, 720), min(max_width, 640)]
    color_candidates = [256, 128, 96]

    for target_w, colors in zip(width_candidates, color_candidates, strict=True):
        pil_frames = [
            Image.fromarray(_resize_frame_rgb(np.asarray(fr, dtype=np.uint8), target_w)).quantize(
                colors=colors, method=Image.Quantize.MEDIANCUT
            )
            for fr in frames_rgb
        ]
        pil_frames[0].save(
            out,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
            disposal=2,
        )
        size_mb = out.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_size_mb:
            return out

    # Final fallback: subsample every other frame if still above budget
    subsampled = frames_rgb[::2] or frames_rgb[:1]
    pil_frames = [
        Image.fromarray(_resize_frame_rgb(np.asarray(fr, dtype=np.uint8), 640)).quantize(
            colors=96, method=Image.Quantize.MEDIANCUT
        )
        for fr in subsampled
    ]
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms * 2,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out


def create_hud_showcase_figure(
    panels: Sequence[tuple[str, np.ndarray]],
    output_path: str | Path,
    *,
    suptitle: str = "Counter-UAS C2 Tactical HUD — RGB, Thermal IR & 4K Adaptive SAHI",
    dpi: int = 200,
) -> Path:
    """Create a multi-panel publication figure from rendered RGB HUD frames."""
    if not panels:
        raise ValueError("At least one (title, frame_rgb) panel is required.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 4.3), dpi=dpi)
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0b1120")
    for ax, (title, frame) in zip(axes, panels, strict=True):
        ax.imshow(np.asarray(frame, dtype=np.uint8))
        ax.set_title(title, color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(1.2)

    fig.suptitle(suptitle, color="#f8fafc", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
