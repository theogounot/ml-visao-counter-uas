"""Render the 5-minute 1920x1080@30fps animated conference presentation video with Kokoro-82M TTS."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import soundfile as sf
import typer
from PIL import Image, ImageDraw, ImageFont

app = typer.Typer(help="Synthesize Kokoro-82M TTS and render the 5-min Counter-UAS conference video.")

W, H = 1920, 1080
FPS = 30
SR = 24000

# Aerospace / Defense Dark C2 Palette
BG = (11, 17, 32)  # #0B1120
PANEL = (17, 24, 39)  # #111827
CARD = (30, 41, 59)  # #1E293B
BORDER = (51, 65, 85)  # #334155
WHITE = (248, 250, 252)  # #F8FAFC
MUTED = (148, 163, 184)  # #94A3B8
CYAN = (56, 189, 248)  # #38BDF8
EMERALD = (16, 185, 129)  # #10B981
AMBER = (245, 158, 11)  # #F59E0B
RED = (239, 68, 68)  # #EF4444
PURPLE = (167, 139, 250)  # #A78BFA

FONT_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


class FontBook:
    """Cached TrueType font loader."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size=size)
        return self._cache[key]


FONTS = FontBook()


@dataclass
class SceneSpec:
    idx: int
    title: str
    narration: str
    audio_path: Path | None = None
    audio_dur: float = 0.0
    total_dur: float = 0.0


def _find_ffmpeg() -> str:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _ease_out(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


def _clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))


def _parse_script(script_path: Path) -> list[SceneSpec]:
    text = script_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"### Scene (\d+)\s*[—-]\s*([^\n(]+?)(?:\s*\([^)]*\))?\n\*\*\[.*?\]\*\*\n\n([^\n]+)"
    )
    scenes: list[SceneSpec] = []
    for m in pattern.finditer(text):
        scenes.append(
            SceneSpec(
                idx=int(m.group(1)),
                title=m.group(2).strip(),
                narration=m.group(3).strip(),
            )
        )
    if len(scenes) != 10:
        raise RuntimeError(f"Expected 10 scenes in {script_path}, found {len(scenes)}")
    return scenes


def _synthesize_audio(
    scenes: list[SceneSpec],
    audio_dir: Path,
    *,
    voice: str = "am_michael",
    speed: float = 1.06,
    pad_sec: float = 0.45,
) -> None:
    from kokoro_onnx import Kokoro

    model_path = Path(os.path.expanduser("~/.cache/kokoro-onnx/kokoro-v1.0.onnx"))
    voices_path = Path(os.path.expanduser("~/.cache/kokoro-onnx/voices-v1.0.bin"))
    if not (model_path.exists() and voices_path.exists()):
        raise FileNotFoundError(
            f"Kokoro ONNX files missing in {model_path.parent}. Download kokoro-v1.0.onnx and voices-v1.0.bin."
        )
    kokoro = Kokoro(str(model_path), str(voices_path))
    audio_dir.mkdir(parents=True, exist_ok=True)
    silence = np.zeros(int(round(pad_sec * SR)), dtype=np.float32)

    for sc in scenes:
        samples, sr = kokoro.create(sc.narration, voice=voice, speed=speed, lang="en-us")
        if sr != SR:
            raise RuntimeError(f"Unexpected sample rate {sr}, expected {SR}")
        sc.audio_dur = len(samples) / float(SR)
        # Live demo scenes get a bit more breathing room to showcase the real HUD clips
        extra_tail = 3.0 if sc.idx in (8, 9) else 0.0
        tail = np.zeros(int(round((pad_sec + extra_tail) * SR)), dtype=np.float32)
        padded = np.concatenate([np.zeros(int(0.2 * SR), dtype=np.float32), samples.astype(np.float32), tail])
        if len(silence) == 0:
            padded = samples.astype(np.float32)
        wav_path = audio_dir / f"scene_{sc.idx:02d}.wav"
        sf.write(str(wav_path), padded, SR)
        sc.audio_path = wav_path
        sc.total_dur = len(padded) / float(SR)


def _draw_grid_bg(t_global: float) -> Image.Image:
    """Create dark navy C2 background with subtle tactical grid."""
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    grid_col = (19, 30, 52)
    for x in range(0, W, 80):
        draw.line([(x, 64), (x, H - 84)], fill=grid_col, width=1)
    for y in range(64, H - 84, 80):
        draw.line([(0, y), (W, y)], fill=grid_col, width=1)
    # Subtle animated horizontal radar sweep line
    sweep_y = 64 + int((t_global * 45.0) % (H - 148))
    draw.line([(0, sweep_y), (W, sweep_y)], fill=(26, 48, 78), width=2)
    return img


def _draw_chrome(
    img: Image.Image,
    scene: SceneSpec,
    p: float,
    t_global: float,
    total_dur: float,
) -> None:
    """Draw top C2 header bar and bottom lower-third caption bar."""
    draw = ImageDraw.Draw(img)
    # Top bar
    draw.rectangle([(0, 0), (W, 64)], fill=PANEL)
    draw.line([(0, 64), (W, 64)], fill=BORDER, width=2)
    draw.ellipse([(28, 22), (44, 38)], fill=EMERALD)
    draw.text(
        (58, 17),
        "COUNTER-UAS  //  PASSIVE OPTICAL SURVEILLANCE",
        font=FONTS.get(FONT_MONO_B, 22),
        fill=WHITE,
    )
    badge = f"SCENE {scene.idx:02d}/10  |  {scene.title.upper()}"
    bw = draw.textlength(badge, font=FONTS.get(FONT_MONO_B, 20))
    draw.text((W - bw - 36, 19), badge, font=FONTS.get(FONT_MONO_B, 20), fill=CYAN)

    # Bottom caption bar
    draw.rectangle([(0, H - 84), (W, H)], fill=PANEL)
    draw.line([(0, H - 84), (W, H - 84)], fill=BORDER, width=2)

    # Split narration into short readable chunks timed across p in [0, 1]
    words = scene.narration.split()
    chunk_size = 16
    chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
    c_idx = min(len(chunks) - 1, int(p * len(chunks)))
    caption = chunks[c_idx] if chunks else ""
    draw.text((48, H - 56), caption, font=FONTS.get(FONT_REG, 24), fill=WHITE)

    # Timecode + progress bar
    tc = f"{int(t_global // 60):02d}:{int(t_global % 60):02d} / {int(total_dur // 60):02d}:{int(total_dur % 60):02d}"
    tw = draw.textlength(tc, font=FONTS.get(FONT_MONO_B, 20))
    draw.text((W - tw - 40, H - 54), tc, font=FONTS.get(FONT_MONO_B, 20), fill=MUTED)
    prog_w = int(W * _clamp01(t_global / max(1.0, total_dur)))
    draw.rectangle([(0, H - 6), (prog_w, H)], fill=CYAN)


def _draw_card(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] = CARD,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 14,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_kpi_box(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    value: str,
    label: str,
    accent: tuple[int, int, int],
    alpha_p: float,
) -> None:
    if alpha_p <= 0.02:
        return
    _draw_card(draw, (x, y, x + w, y + h), outline=accent, width=2)
    draw.rectangle([(x + 16, y + 14), (x + 22, y + h - 14)], fill=accent)
    draw.text((x + 38, y + 20), value, font=FONTS.get(FONT_BOLD, 42), fill=WHITE)
    draw.text((x + 38, y + 76), label, font=FONTS.get(FONT_REG, 22), fill=MUTED)


def _render_scene_1(img: Image.Image, p: float, t: float) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((80, 120), "PASSIVE OPTICAL COUNTER-UAS", font=FONTS.get(FONT_MONO_B, 24), fill=CYAN)
    draw.text(
        (80, 165),
        "6-Layer Real-Time Detection,\nTracking & Probabilistic Geofencing",
        font=FONTS.get(FONT_BOLD, 56),
        fill=WHITE,
    )
    draw.text(
        (80, 325),
        "RGB  •  4K Air-to-Air  •  Thermal Infrared  •  Edge RTX 5050 & C2 H100",
        font=FONTS.get(FONT_REG, 26),
        fill=MUTED,
    )

    kpis = [
        ("94.5%", "YOLO26s mAP@0.5 (23.8k clean test)", CYAN),
        ("0 Errors", "Bird -> Drone Misclassifications", EMERALD),
        ("76.6 FPS", "RTX 5050 Edge FP16 @ 1280px", AMBER),
        ("40.6 px", "LiFT-Track minADE (-71% vs Kalman)", PURPLE),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        col_i = i % 2
        row_i = i // 2
        ap = _ease_out((p - i * 0.12) / 0.25)
        _draw_kpi_box(draw, 80 + col_i * 470, 420 + row_i * 155, 445, 130, val, lbl, col, ap)

    # Animated radar / optical reticle on right
    cx, cy = 1460, 500
    for r in (100, 190, 280, 360):
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(38, 65, 98), width=2)
    draw.line([(cx - 380, cy), (cx + 380, cy)], fill=(38, 65, 98), width=1)
    draw.line([(cx, cy - 380), (cx, cy + 380)], fill=(38, 65, 98), width=1)
    ang = t * 1.4
    sx = cx + int(360 * math.cos(ang))
    sy = cy + int(360 * math.sin(ang))
    draw.line([(cx, cy), (sx, sy)], fill=CYAN, width=3)

    # Animated drone target approaching inner ring
    dx = cx + int(220 * math.cos(t * 0.55 + 0.8))
    dy = cy + int(160 * math.sin(t * 0.45 + 0.8))
    draw.rectangle([(dx - 24, dy - 24), (dx + 24, dy + 24)], outline=RED, width=3)
    draw.text((dx + 30, dy - 18), "TGT #01 DRONE", font=FONTS.get(FONT_MONO_B, 18), fill=RED)
    # Bird decoy
    bx = cx + int(290 * math.cos(-t * 0.4 + 2.5))
    by = cy + int(240 * math.sin(-t * 0.35 + 2.5))
    draw.ellipse([(bx - 12, by - 12), (bx + 12, by + 12)], outline=EMERALD, width=2)
    draw.text((bx + 18, by - 10), "BIRD (IGNORED)", font=FONTS.get(FONT_MONO, 16), fill=EMERALD)


def _render_scene_2(img: Image.Image, p: float, t: float) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "SYSTEM ARCHITECTURE & ML FOUNDATIONS", font=FONTS.get(FONT_BOLD, 42), fill=WHITE)
    draw.text((70, 148), "Six modular layers aligned with MLiE_3 through MLiE_11", font=FONTS.get(FONT_REG, 24), fill=MUTED)

    layers = [
        ("L0", "Spectral Diagnosis & IR Denoising", "Auto RGB/IR  •  U-Net vs Rectified Flow", "MLiE_11", CYAN),
        ("L1", "SOTA Perception & Adaptive SAHI", "YOLO26 (STAL)  •  RF-DETR  •  WBF", "MLiE_3/4/6", CYAN),
        ("L2", "MOT Tracking & Temporal Filter", "BoT-SORT CMC  •  N-of-M Confirmation", "MLiE_4", EMERALD),
        ("L3", "LiFT-Track (Looped Flow Transformer)", "Adaptive K=2..8  •  4-Step CFM ODE", "MLiE_5/6/11", PURPLE),
        ("L4", "Probabilistic Geofencing & Risk", "Shapely Zones  •  P(intrusion) & TTI", "MLiE_11", AMBER),
        ("L5", "Telemetry, Audit & C2 Tactical HUD", "JSONL/SQLite  •  4x PiP  •  Live HUD", "Systems", RED),
    ]
    active_idx = int(p * 9.0) % 6
    for i, (tag, title, sub, course, col) in enumerate(layers):
        ap = _ease_out((p - i * 0.08) / 0.20)
        if ap <= 0.01:
            continue
        y0 = 205 + i * 124
        is_active = i == active_idx
        outline = col if is_active else BORDER
        _draw_card(draw, (70, y0, 1340, y0 + 104), outline=outline, width=3 if is_active else 2)
        draw.rounded_rectangle([(90, y0 + 20), (170, y0 + 84)], radius=10, fill=col)
        tw = draw.textlength(tag, font=FONTS.get(FONT_MONO_B, 28))
        draw.text((130 - tw / 2, y0 + 36), tag, font=FONTS.get(FONT_MONO_B, 28), fill=BG)
        draw.text((196, y0 + 18), title, font=FONTS.get(FONT_BOLD, 28), fill=WHITE)
        draw.text((196, y0 + 58), sub, font=FONTS.get(FONT_REG, 21), fill=MUTED)
        # Course badge
        draw.rounded_rectangle([(1140, y0 + 30), (1315, y0 + 74)], radius=8, fill=PANEL, outline=col, width=2)
        cw = draw.textlength(course, font=FONTS.get(FONT_MONO_B, 20))
        draw.text((1227 - cw / 2, y0 + 40), course, font=FONTS.get(FONT_MONO_B, 20), fill=col)
        # Pulse arrow to next layer
        if i < 5:
            py = y0 + 104
            draw.line([(130, py), (130, py + 20)], fill=CYAN if is_active else BORDER, width=4)

    # Right summary panel
    _draw_card(draw, (1380, 205, 1850, 930), outline=CYAN, width=2)
    draw.text((1415, 235), "4 UNIFIED DATASETS", font=FONTS.get(FONT_MONO_B, 24), fill=CYAN)
    ds = [
        ("DUT Anti-UAV", "10k imgs + 20 track videos"),
        ("Mendeley D vs B", "20,952 imgs (DINOv2 clean)"),
        ("Det-Fly 4K", "13,271 4K air-to-air"),
        ("Anti-UAV RGB+IR", "Paired thermal + 91 test seqs"),
    ]
    for i, (dn, dd) in enumerate(ds):
        yy = 295 + i * 95
        draw.text((1415, yy), dn, font=FONTS.get(FONT_BOLD, 25), fill=WHITE)
        draw.text((1415, yy + 34), dd, font=FONTS.get(FONT_REG, 20), fill=MUTED)

    draw.line([(1415, 690), (1815, 690)], fill=BORDER, width=2)
    draw.text((1415, 715), "DUAL-HARDWARE", font=FONTS.get(FONT_MONO_B, 22), fill=AMBER)
    draw.text((1415, 755), "Edge: RTX 5050 Laptop (FP16)", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.text((1415, 792), "C2 Cluster: 2x H100 80GB", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    pulse = int(6 + 4 * math.sin(t * 5.0))
    draw.ellipse([(1415, 845), (1415 + 2 * pulse, 845 + 2 * pulse)], fill=EMERALD)
    draw.text((1445, 840), "End-to-End 6-Layer Verified", font=FONTS.get(FONT_BOLD, 21), fill=EMERALD)


def _draw_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    max_w: int,
    h: int,
    frac: float,
    col: tuple[int, int, int],
    label: str,
    val_str: str,
) -> None:
    draw.text((x, y - 30), label, font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.rounded_rectangle([(x, y), (x + max_w, y + h)], radius=6, fill=PANEL, outline=BORDER, width=1)
    bw = max(6, int(max_w * _clamp01(frac)))
    draw.rounded_rectangle([(x, y), (x + bw, y + h)], radius=6, fill=col)
    draw.text((x + max_w + 18, y + 2), val_str, font=FONTS.get(FONT_MONO_B, 22), fill=col)


def _paste_figure(
    img: Image.Image,
    fig_path: Path,
    box: tuple[int, int, int, int],
    *,
    zoom_p: float = 0.0,
) -> None:
    if not fig_path.exists():
        return
    src = Image.open(fig_path).convert("RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    if zoom_p > 0.0:
        # Subtle smooth Ken Burns zoom (up to 12%)
        zf = 1.0 + 0.12 * _clamp01(zoom_p)
        cw, ch = int(src.width / zf), int(src.height / zf)
        cx = int((src.width - cw) * 0.5)
        cy = int((src.height - ch) * 0.5)
        src = src.crop((cx, cy, cx + cw, cy + ch))
    scale = min(bw / src.width, bh / src.height)
    nw, nh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = box[0] + (bw - nw) // 2
    oy = box[1] + (bh - nh) // 2
    img.paste(resized, (ox, oy))


def _render_scene_3(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "EXP 1: DINOV2 ANTI-LEAKAGE AUDIT & MANIFOLD", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "DINOv2 cosine >= 0.92 clustering + GroupShuffleSplit on 20,952 Mendeley images",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    _draw_card(draw, (70, 200, 940, 540), outline=CYAN, width=2)
    draw.text((100, 222), "CROSS-SPLIT LEAKAGE CONTAMINATION", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    anim = _ease_out(p / 0.45)
    _draw_bar(draw, 100, 300, 530, 34, 0.117 * 5.0 * anim, RED, "Naive Split (74 leaked clusters)", "11.7% (2,451 imgs)")
    _draw_bar(draw, 100, 400, 530, 34, 0.01 * anim, EMERALD, "GroupShuffleSplit (Clean)", "0.0% Leakage")
    draw.text(
        (100, 470),
        "Fixed upstream Mendeley bird class_id=0 & 48% polygon bugs",
        font=FONTS.get(FONT_REG, 22),
        fill=AMBER,
    )

    _draw_card(draw, (70, 565, 940, 935), outline=EMERALD, width=2)
    draw.text((100, 590), "ZERO-SHOT GENERALIZATION TO DUT TEST", font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)
    _draw_bar(draw, 100, 675, 530, 34, (0.122 / 0.30) * anim, RED, "Trained on Naive Mendeley", "0.122 mAP@0.5")
    _draw_bar(draw, 100, 775, 530, 34, (0.247 / 0.30) * anim, EMERALD, "Trained on Clean Mendeley", "0.247 mAP (>2x)")
    draw.text(
        (100, 860),
        "Common Held-Out mAP@0.5:0.95: 0.204 -> 0.340 (+13.6 pp)",
        font=FONTS.get(FONT_BOLD, 22),
        fill=WHITE,
    )

    _draw_card(draw, (970, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((1000, 222), "MANIFOLD LEARNING: DINOv2 t-SNE (RGB vs IR)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    _paste_figure(img, repo_dir / "experiments/figures/exp1_tsne_rgb_vs_ir.png", (990, 265, 1830, 915), zoom_p=0.0)


def _render_scene_4(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "EXP 2 & 3: SOTA DETECTORS & ADAPTIVE SAHI", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "Evaluated on 23,779 clean test images (H100 & RTX 5050 FP16) + 4K Det-Fly",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    _draw_card(draw, (70, 200, 950, 935), outline=CYAN, width=2)
    draw.text((100, 222), "DETECTOR BENCHMARK (23,779 TEST IMAGES)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    rows = [
        ("YOLO26s @ 1280 (RTX 5050: 76.6 FPS)", 0.9454, "94.5% mAP", CYAN),
        ("YOLO26s @ 640 (RTX 5050: 240.9 FPS)", 0.9457, "94.6% mAP", CYAN),
        ("RF-DETR Small @ 640 (H100: 155.5 FPS)", 0.9443, "AP_s 0.689", PURPLE),
        ("WBF Ensemble (YOLO26s + RF-DETR)", 0.9447, "-42% FAR", EMERALD),
    ]
    for i, (lbl, val, tag, col) in enumerate(rows):
        _draw_bar(draw, 100, 305 + i * 105, 580, 32, val * anim, col, lbl, tag)

    draw.line([(100, 725), (920, 725)], fill=BORDER, width=2)
    draw.text((100, 750), "4K DET-FLY ADAPTIVE SAHI (K=5)", font=FONTS.get(FONT_MONO_B, 22), fill=AMBER)
    draw.text((100, 795), "• 1.71x – 2.11x faster than Full SAHI (12.04 vs 7.05 FPS)", font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((100, 835), "• Higher mAP@0.5 (0.915 vs 0.894) & AP_tiny (0.537 vs 0.517)", font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((100, 875), "• -45% to -54% False Alarm Rate (6.57 passes/frame)", font=FONTS.get(FONT_BOLD, 23), fill=EMERALD)

    _draw_card(draw, (980, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((1010, 222), "SAHI PARETO FRONTIER (SPEED vs ACCURACY)", font=FONTS.get(FONT_MONO_B, 22), fill=AMBER)
    _paste_figure(img, repo_dir / "experiments/figures/exp3_sahi_pareto.png", (1000, 265, 1830, 915), zoom_p=p * 0.6)


def _render_scene_5(img: Image.Image, p: float, _repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "EXP 4: DRONE VS. BIRD DISCRIMINATION", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "Eliminating scale-shortcut bias via Multi-Scale Bird Copy-Paste & Hard Negatives",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    # Left: Animated Confusion Matrix
    _draw_card(draw, (70, 200, 900, 935), outline=EMERALD, width=2)
    draw.text((100, 225), "CLEAN TEST CONFUSION MATRIX (23,779 IMGS)", font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)
    # 2x2 grid
    cells = [
        (160, 340, "23,278", "True Drone", EMERALD),
        (510, 340, "0", "Drone -> Bird", CYAN),
        (160, 600, "0 (0.0%)", "Bird -> Drone", EMERALD),
        (510, 600, "3,474", "True Bird", EMERALD),
    ]
    for cx, cy, val, lbl, col in cells:
        _draw_card(draw, (cx, cy, cx + 310, cy + 210), fill=PANEL, outline=col, width=3)
        draw.text((cx + 30, cy + 45), val, font=FONTS.get(FONT_BOLD, 50), fill=col)
        draw.text((cx + 30, cy + 125), lbl, font=FONTS.get(FONT_REG, 24), fill=WHITE)
    draw.text((100, 865), "Zero cross-class errors across 26,752 GT objects!", font=FONTS.get(FONT_BOLD, 25), fill=EMERALD)

    # Right: FAR/min on 20 DUT tracking videos
    _draw_card(draw, (930, 200, 1850, 935), outline=CYAN, width=2)
    draw.text((960, 225), "FALSE ALARM RATE ON 20 DUT TRACKING VIDEOS", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    far_rows = [
        ("Mendeley Raw @ 640 (No Copy-Paste)", 208.4 / 220.0, "208.4 / min", RED),
        ("RGB Unified @ 640 (+ Anti-Shortcut)", 155.7 / 220.0, "155.7 / min (-25.3%)", AMBER),
        ("Drone-Only @ 640 (Misses Birds: 63 FP)", 140.3 / 220.0, "140.3 / min", MUTED),
        ("RGB Unified @ 1280 (Baseline)", 116.0 / 220.0, "116.0 / min (-44.4%)", EMERALD),
    ]
    for i, (lbl, frac, val, col) in enumerate(far_rows):
        _draw_bar(draw, 960, 325 + i * 125, 580, 36, frac * anim, col, lbl, val)
    draw.text(
        (960, 855),
        "DUT Tracking F1 rises from 0.858 (Raw) -> 0.923 (Unified 1280)",
        font=FONTS.get(FONT_BOLD, 24),
        fill=WHITE,
    )


def _render_scene_6(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "EXP 5 & 7: RGB vs. IR & THERMAL DENOISING (MLiE_11)", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "Cross-spectral transfer + Rectified Flow vs. MSE U-Net under severe thermal noise",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    # Left: RGB vs IR
    _draw_card(draw, (70, 200, 920, 540), outline=AMBER, width=2)
    draw.text((100, 222), "EXP 5: ANTI-UAV THERMAL IR (17,103 FRAMES)", font=FONTS.get(FONT_MONO_B, 22), fill=AMBER)
    _draw_bar(draw, 100, 305, 580, 34, 0.2243 * anim, RED, "RGB Zero-Shot on IR", "22.4% mAP@0.5")
    _draw_bar(draw, 100, 395, 580, 34, 0.8987 * anim, MUTED, "IR From Scratch @ 640", "89.9% mAP@0.5")
    _draw_bar(draw, 100, 485, 580, 34, 0.9219 * anim, EMERALD, "IR Transfer Learning @ 640", "92.2% (173.5 FPS)")

    # Bottom-left: Exp 7 summary
    _draw_card(draw, (70, 565, 920, 935), outline=PURPLE, width=2)
    draw.text((100, 590), "EXP 7: SEVERE NOISE (SIGMA = 0.20, FPN + POISSON)", font=FONTS.get(FONT_MONO_B, 22), fill=PURPLE)
    _draw_bar(draw, 100, 675, 580, 32, 0.4011 * anim, RED, "Noisy IR (No Denoising, 16.2 dB)", "40.1% mAP@0.5")
    _draw_bar(draw, 100, 765, 580, 32, 0.8394 * anim, CYAN, "U-Net MSE (33.38 dB PSNR)", "83.9% mAP@0.5")
    _draw_bar(draw, 100, 855, 580, 32, 0.8467 * anim, EMERALD, "Rectified Flow 4-Step (33.12 dB)", "84.7% (+44.6 pp)")

    # Right: Visual comparison with animated wipe highlight
    _draw_card(draw, (950, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((980, 222), "PSNR vs. mAP@0.5: SHARP FLOW BEATS MSE BLUR", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    _paste_figure(img, repo_dir / "experiments/figures/exp7_psnr_vs_map.png", (970, 265, 1830, 915), zoom_p=p * 0.5)


def _render_scene_7(img: Image.Image, p: float, t: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "EXP 6: MOT TRACKING & LiFT-TRACK (LOOPED FLOW)", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "BoT-SORT CMC + Weight-Shared Looped Transformer (K=2..8) + 4-Step CFM ODE",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    # Left: Looped Transformer animated schematic
    _draw_card(draw, (70, 200, 920, 590), outline=PURPLE, width=2)
    draw.text((100, 222), "ADAPTIVE TEST-TIME COMPUTE LOOP", font=FONTS.get(FONT_MONO_B, 22), fill=PURPLE)
    k_vals = [1, 2, 4, 6, 8]
    active_k = k_vals[int((t * 2.2) % len(k_vals))]
    for i, kv in enumerate(k_vals):
        bx = 105 + i * 158
        by = 290
        is_on = kv <= active_k
        col = PURPLE if is_on else BORDER
        _draw_card(draw, (bx, by, bx + 132, by + 110), fill=PANEL, outline=col, width=3 if kv == active_k else 2)
        draw.text((bx + 34, by + 22), f"K={kv}", font=FONTS.get(FONT_MONO_B, 28), fill=WHITE if is_on else MUTED)
        draw.text((bx + 18, by + 64), "Loop" if kv > 1 else "Init", font=FONTS.get(FONT_REG, 18), fill=CYAN if is_on else MUTED)
        if i < len(k_vals) - 1:
            draw.line([(bx + 132, by + 55), (bx + 158, by + 55)], fill=col, width=3)

    draw.text((100, 435), "BoT-SORT CMC (DUT 20 vids): IDSW 20,403 -> 39  |  bg_FAR -45.7%", font=FONTS.get(FONT_BOLD, 22), fill=EMERALD)
    draw.text((100, 475), "Anti-UAV Test-Time Scaling: minADE 45.6 px (K=1) -> 40.4 px (K=4)", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.text((100, 515), "Kinematic F1 (Ambiguous): 97.8% (K=1) -> 99.4% (K=8)", font=FONTS.get(FONT_REG, 22), fill=CYAN)

    # Bottom-left: Trajectory error bars
    _draw_card(draw, (70, 610, 920, 935), outline=CYAN, width=2)
    draw.text((100, 632), "ANTI-UAV TRAJECTORY minADE (LOWER IS BETTER)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    _draw_bar(draw, 100, 705, 580, 28, (140.9 / 150.0) * anim, RED, "Kalman Linear Baseline", "140.9 px")
    _draw_bar(draw, 100, 785, 580, 28, (71.8 / 150.0) * anim, AMBER, "LSTM / Mamba / Looped", "71.8 – 72.6 px")
    _draw_bar(draw, 100, 865, 580, 28, (40.6 / 150.0) * anim, EMERALD, "LiFT-Track Adaptive (CFM)", "40.6 px (-71%)")

    # Right: CFM trajectory cone figure
    _draw_card(draw, (950, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((980, 222), "PROBABILISTIC CFM CONE vs. LINEAR KALMAN", font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)
    _paste_figure(img, repo_dir / "experiments/figures/exp6_cfm_trajectories.png", (970, 265, 1830, 915), zoom_p=p * 0.5)


class ClipPlayer:
    """Sequential OpenCV reader for embedding 1080p MP4 clips smoothly."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open clip: {path}")
        self.total_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.last_rgb: np.ndarray | None = None

    def get_frame(self, idx: int) -> Image.Image:
        target = min(self.total_frames - 1, max(0, idx))
        cur = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        if target < cur:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        while cur <= target:
            ok, bgr = self.cap.read()
            if not ok:
                break
            self.last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cur += 1
        if self.last_rgb is None:
            return Image.new("RGB", (1920, 1080), BG)
        return Image.fromarray(self.last_rgb)

    def close(self) -> None:
        self.cap.release()


def _render_live_demo_scene(
    img: Image.Image,
    p: float,
    clip_a: ClipPlayer,
    clip_b: ClipPlayer,
    label_a: str,
    label_b: str,
) -> None:
    draw = ImageDraw.Draw(img)
    use_b = p >= 0.50
    sub_p = (p - 0.50) * 2.0 if use_b else p * 2.0
    player = clip_b if use_b else clip_a
    frame_idx = int(_clamp01(sub_p) * (player.total_frames - 1))
    frame_pil = player.get_frame(frame_idx)

    # Embed inside sleek 16:9 monitor frame (leaving top banner + C2 HUD bar completely unobstructed)
    box_w, box_h = 1502, 845
    x0 = (W - box_w) // 2
    y0 = 132
    # Live tag banner cleanly above the 16:9 monitor frame
    tag = label_b if use_b else label_a
    tw = draw.textlength(tag, font=FONTS.get(FONT_MONO_B, 22))
    draw.rounded_rectangle([(x0, 80), (x0 + 36 + int(tw), 120)], radius=8, fill=PANEL, outline=EMERALD, width=2)
    draw.text((x0 + 18, 88), tag, font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)

    resized = frame_pil.resize((box_w, box_h), Image.Resampling.BILINEAR)
    img.paste(resized, (x0, y0))
    draw.rectangle([(x0 - 2, y0 - 2), (x0 + box_w + 2, y0 + box_h + 2)], outline=CYAN, width=3)


def _render_scene_10(img: Image.Image, p: float, _repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "CONCLUSION, REPRODUCIBILITY & FUTURE WORK", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "Complete open-source Counter-UAS stack validated from edge laptop to 2x H100 cluster",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    cards = [
        ("LEAKAGE-FREE DATA", "DINOv2 audit (11.7% -> 0.0%) & >2x DUT zero-shot mAP", CYAN),
        ("SOTA PERCEPTION", "YOLO26s 94.5% mAP @ 76.6 FPS Edge; Adaptive SAHI 2.1x", EMERALD),
        ("ZERO BIRD CONFUSION", "0 bird->drone errors across 23.8k test imgs (-44% FAR)", AMBER),
        ("LIFT-TRACK + IR", "40.6 px minADE (-71% vs Kalman); RF Denoising +44.6 pp", PURPLE),
    ]
    for i, (t_txt, d_txt, col) in enumerate(cards):
        ap = _ease_out((p - i * 0.10) / 0.25)
        if ap <= 0.02:
            continue
        cx = 70 + (i % 2) * 900
        cy = 215 + (i // 2) * 165
        _draw_card(draw, (cx, cy, cx + 870, cy + 140), outline=col, width=2)
        draw.text((cx + 28, cy + 24), t_txt, font=FONTS.get(FONT_MONO_B, 25), fill=col)
        draw.text((cx + 28, cy + 72), d_txt, font=FONTS.get(FONT_REG, 24), fill=WHITE)

    _draw_card(draw, (70, 575, 940, 920), outline=CYAN, width=2)
    draw.text((100, 602), "ENGINEERING & REPRODUCIBILITY", font=FONTS.get(FONT_MONO_B, 23), fill=CYAN)
    for j, line in enumerate([
        "• 51 unit & smoke tests passing (pytest)",
        "• Strictly typed Python 3.12 + ruff lint clean",
        "• Reproducible Slurm scripts + YAML configs",
        "• Real-world zero-shot validation (82.8% det)",
    ]):
        draw.text((100, 660 + j * 56), line, font=FONTS.get(FONT_REG, 24), fill=WHITE)

    _draw_card(draw, (970, 575, 1850, 920), outline=AMBER, width=2)
    draw.text((1000, 602), "FUTURE WORK (MLiE_10, 12–14)", font=FONTS.get(FONT_MONO_B, 23), fill=AMBER)
    for j, line in enumerate([
        "• Multi-drone swarm interaction graphs (GNNs)",
        "• Active PTZ camera steering via RL / DQN",
        "• Synthetic rare-angle drone generation (Diffusion)",
        "• TensorRT INT8 edge deployment on Jetson Orin",
    ]):
        draw.text((1000, 660 + j * 56), line, font=FONTS.get(FONT_REG, 24), fill=WHITE)


def _render_scene_video(
    scene: SceneSpec,
    out_mp4: Path,
    t_offset: float,
    total_dur: float,
    repo_dir: Path,
    clips_dir: Path,
    ffmpeg_exe: str,
) -> None:
    num_frames = max(1, int(round(scene.total_dur * FPS)))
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
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(scene.audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(out_mp4),
    ]

    clip_a: ClipPlayer | None = None
    clip_b: ClipPlayer | None = None
    if scene.idx == 8:
        clip_a = ClipPlayer(clips_dir / "demo_rgb_dut_1080p.mp4")
        clip_b = ClipPlayer(clips_dir / "demo_ir_night_1080p.mp4")
    elif scene.idx == 9:
        clip_a = ClipPlayer(clips_dir / "demo_4k_sahi_1080p.mp4")
        clip_b = ClipPlayer(clips_dir / "demo_in_the_wild_1080p.mp4")

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f_i in range(num_frames):
            t_local = f_i / float(FPS)
            p = f_i / float(max(1, num_frames - 1))
            t_global = t_offset + t_local

            img = _draw_grid_bg(t_global)
            if scene.idx == 1:
                _render_scene_1(img, p, t_local)
            elif scene.idx == 2:
                _render_scene_2(img, p, t_local)
            elif scene.idx == 3:
                _render_scene_3(img, p, repo_dir)
            elif scene.idx == 4:
                _render_scene_4(img, p, repo_dir)
            elif scene.idx == 5:
                _render_scene_5(img, p, repo_dir)
            elif scene.idx == 6:
                _render_scene_6(img, p, repo_dir)
            elif scene.idx == 7:
                _render_scene_7(img, p, t_local, repo_dir)
            elif scene.idx == 8 and clip_a and clip_b:
                _render_live_demo_scene(
                    img,
                    p,
                    clip_a,
                    clip_b,
                    "LIVE H100  |  DUT RGB (video15) — 17.4 FPS",
                    "LIVE H100  |  ANTI-UAV IR NIGHT — 18.7 FPS",
                )
            elif scene.idx == 9 and clip_a and clip_b:
                _render_live_demo_scene(
                    img,
                    p,
                    clip_a,
                    clip_b,
                    "LIVE H100  |  4K DET-FLY ADAPTIVE SAHI (K=5) + 4x PiP",
                    "IN-THE-WILD ZERO-SHOT  |  PUBLIC DOMAIN BLM DRONE (82.8% DET)",
                )
            elif scene.idx == 10:
                _render_scene_10(img, p, repo_dir)

            _draw_chrome(img, scene, p, t_global, total_dur)
            proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close()
        if clip_a:
            clip_a.close()
        if clip_b:
            clip_b.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed on scene {scene.idx} with exit code {rc}")


@app.command()
def main(
    repo_dir: Annotated[Path, typer.Option()] = Path("."),
    script_path: Annotated[Path, typer.Option()] = Path("docs/video/script_5min.md"),
    clips_dir: Annotated[Path, typer.Option()] = Path("docs/video/clips"),
    out_path: Annotated[Path, typer.Option()] = Path("docs/video/counter_uas_presentation_5min.mp4"),
    voice: Annotated[str, typer.Option()] = "am_michael",
    speed: Annotated[float, typer.Option()] = 1.07,
) -> None:
    """Generate TTS audio and render the 1920x1080@30fps 5-minute conference video."""
    t0 = time.time()
    ffmpeg_exe = _find_ffmpeg()
    scenes = _parse_script(repo_dir / script_path if not script_path.is_absolute() else script_path)

    build_dir = repo_dir / "docs" / "video" / "_build"
    audio_dir = build_dir / "audio"
    segs_dir = build_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(f"Synthesizing {len(scenes)} scenes via Kokoro-82M (voice={voice}, speed={speed})...")
    _synthesize_audio(scenes, audio_dir, voice=voice, speed=speed, pad_sec=0.45)
    total_dur = sum(s.total_dur for s in scenes)
    typer.echo(f"Total audio+scene duration: {total_dur:.2f}s ({total_dur/60:.2f} min)")

    t_offset = 0.0
    seg_paths: list[Path] = []
    for sc in scenes:
        seg_mp4 = segs_dir / f"scene_{sc.idx:02d}.mp4"
        typer.echo(f"Rendering Scene {sc.idx:02d}/10 ({sc.total_dur:.2f}s): {sc.title}")
        _render_scene_video(
            sc,
            seg_mp4,
            t_offset,
            total_dur,
            repo_dir,
            repo_dir / clips_dir if not clips_dir.is_absolute() else clips_dir,
            ffmpeg_exe,
        )
        seg_paths.append(seg_mp4)
        t_offset += sc.total_dur

    concat_txt = build_dir / "concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in seg_paths) + "\n",
        encoding="utf-8",
    )
    out_abs = repo_dir / out_path if not out_path.is_absolute() else out_path
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out_abs),
        ],
        check=True,
    )

    meta = {
        "output": str(out_abs),
        "duration_sec": round(total_dur, 2),
        "size_bytes": out_abs.stat().st_size,
        "voice": voice,
        "speed": speed,
        "render_wall_sec": round(time.time() - t0, 2),
        "scenes": [
            {
                "idx": s.idx,
                "title": s.title,
                "audio_dur": round(s.audio_dur, 2),
                "total_dur": round(s.total_dur, 2),
            }
            for s in scenes
        ],
    }
    (build_dir / "render_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    typer.echo(
        f"Done! {out_abs} ({meta['duration_sec']}s, {meta['size_bytes'] / (1024*1024):.1f} MB) "
        f"in {meta['render_wall_sec']}s."
    )


if __name__ == "__main__":
    app()
