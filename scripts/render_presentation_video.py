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
    speed: float = 1.05,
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

    for sc in scenes:
        samples, sr = kokoro.create(sc.narration, voice=voice, speed=speed, lang="en-us")
        if sr != SR:
            raise RuntimeError(f"Unexpected sample rate {sr}, expected {SR}")
        sc.audio_dur = len(samples) / float(SR)
        # Live demo scenes get extra visual breathing room for the real video clips
        extra_tail = 2.5 if sc.idx == 8 else (1.5 if sc.idx == 9 else 0.0)
        tail = np.zeros(int(round((pad_sec + extra_tail) * SR)), dtype=np.float32)
        lead = np.zeros(int(0.2 * SR), dtype=np.float32)
        padded = np.concatenate([lead, samples.astype(np.float32), tail])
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
    sweep_y = 64 + int((t_global * 45.0) % (H - 148))
    draw.line([(0, sweep_y), (W, sweep_y)], fill=(26, 48, 78), width=2)
    return img


def _split_caption_chunks(text: str, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, max_px: int = 1600) -> list[str]:
    """Split narration into clean single-line caption chunks that never collide with timecode."""
    words = text.split()
    chunks: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join([*cur, w])
        if cur and draw.textlength(cand, font=font) > max_px:
            chunks.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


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

    cap_font = FONTS.get(FONT_REG, 24)
    chunks = _split_caption_chunks(scene.narration, draw, cap_font, max_px=1580)
    # Map caption index across the spoken audio window (not trailing demo silence)
    spoken_frac = min(1.0, (scene.audio_dur + 0.3) / max(0.5, scene.total_dur))
    p_spoken = _clamp01(p / max(0.05, spoken_frac))
    c_idx = min(len(chunks) - 1, int(p_spoken * len(chunks)))
    caption = chunks[c_idx] if chunks else ""
    draw.text((48, H - 56), caption, font=cap_font, fill=WHITE)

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
    draw.text((x, y - 32), label, font=FONTS.get(FONT_REG, 22), fill=WHITE)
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
        zf = 1.0 + 0.10 * _clamp01(zoom_p)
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


def _render_scene_1(img: Image.Image, p: float, t: float) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((80, 118), "PASSIVE OPTICAL COUNTER-UAS", font=FONTS.get(FONT_MONO_B, 24), fill=CYAN)
    draw.text(
        (80, 162),
        "Passive Anti-Drone Detection,\nTracking & Path Forecasting",
        font=FONTS.get(FONT_BOLD, 54),
        fill=WHITE,
    )
    draw.text(
        (80, 322),
        "Daylight RGB  •  4K Images  •  Thermal IR  •  Virtual Geofencing",
        font=FONTS.get(FONT_REG, 25),
        fill=MUTED,
    )

    kpis = [
        ("94.5%", "mAP@0.5 on 23.8k RGB test images", CYAN),
        ("0 / 3,798", "Test birds labelled as drones", EMERALD),
        ("76 FPS", "Detector only, RTX 5050 laptop", AMBER),
        ("17 FPS", "Full 6-layer pipeline, H100", PURPLE),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        col_i = i % 2
        row_i = i // 2
        ap = _ease_out((p - i * 0.12) / 0.25)
        _draw_kpi_box(draw, 80 + col_i * 470, 415 + row_i * 155, 445, 130, val, lbl, col, ap)

    # Animated optical reticle on right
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
    draw.text((dx + 30, dy - 18), "DRONE — ALERT", font=FONTS.get(FONT_MONO_B, 18), fill=RED)
    # Bird decoy safely ignored
    bx = cx + int(290 * math.cos(-t * 0.4 + 2.5))
    by = cy + int(240 * math.sin(-t * 0.35 + 2.5))
    draw.ellipse([(bx - 12, by - 12), (bx + 12, by + 12)], outline=EMERALD, width=2)
    draw.text((bx + 18, by - 10), "BIRD — INFO", font=FONTS.get(FONT_MONO_B, 16), fill=EMERALD)


def _render_scene_2(img: Image.Image, p: float, t: float) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "HOW THE SYSTEM WORKS: 6 MODULAR LAYERS", font=FONTS.get(FONT_BOLD, 42), fill=WHITE)
    draw.text((70, 148), "Connecting our machine learning course foundations to real-world surveillance", font=FONTS.get(FONT_REG, 24), fill=MUTED)

    layers = [
        ("L0", "Spectrum Check & Optional Denoising", "Auto RGB vs. Thermal IR  •  Rectified Flow & U-Net", "MLiE_11", CYAN),
        ("L1", "Small-Target Detection", "YOLO26 & RF-DETR  •  Adaptive SAHI for 4K Images", "MLiE_3/4/6", CYAN),
        ("L2", "Multi-Frame Tracking & Filtering", "BoT-SORT  •  Ignores 1-Frame Flicker & Noise", "MLiE_4", EMERALD),
        ("L3", "LiFT-Track Future Path Predictor", "Adaptive Loop Depth  •  Flow Matching Samples", "MLiE_5/6/11", PURPLE),
        ("L4", "Virtual Geofencing & Risk Score", "No-Fly Zones  •  Intrusion Probability & Countdown", "Geometry", AMBER),
        ("L5", "Live Tactical Display & Audit Log", "4x Target Zoom  •  Automatic Incident Recording", "Systems", RED),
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
        draw.rounded_rectangle([(1140, y0 + 30), (1315, y0 + 74)], radius=8, fill=PANEL, outline=col, width=2)
        cw = draw.textlength(course, font=FONTS.get(FONT_MONO_B, 20))
        draw.text((1227 - cw / 2, y0 + 40), course, font=FONTS.get(FONT_MONO_B, 20), fill=col)
        if i < 5:
            py = y0 + 104
            draw.line([(130, py), (130, py + 20)], fill=CYAN if is_active else BORDER, width=4)

    _draw_card(draw, (1380, 205, 1850, 930), outline=CYAN, width=2)
    draw.text((1415, 235), "4 PUBLIC DATASETS", font=FONTS.get(FONT_MONO_B, 24), fill=CYAN)
    ds = [
        ("DUT Anti-UAV", "10k daylight imgs + 20 videos"),
        ("Mendeley Drone vs Bird", "20,952 imgs (cleaned)"),
        ("Det-Fly 4K", "13,271 wide aerial 4K frames"),
        ("Anti-UAV RGB + IR", "Paired RGB & thermal videos"),
    ]
    for i, (dn, dd) in enumerate(ds):
        yy = 295 + i * 95
        draw.text((1415, yy), dn, font=FONTS.get(FONT_BOLD, 25), fill=WHITE)
        draw.text((1415, yy + 34), dd, font=FONTS.get(FONT_REG, 20), fill=MUTED)

    draw.line([(1415, 690), (1815, 690)], fill=BORDER, width=2)
    draw.text((1415, 715), "TESTED HARDWARE", font=FONTS.get(FONT_MONO_B, 22), fill=AMBER)
    draw.text((1415, 755), "RTX 5050 laptop: detector only", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.text((1415, 792), "H100: full 6-layer pipeline", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    pulse = int(6 + 4 * math.sin(t * 5.0))
    draw.ellipse([(1415, 845), (1415 + 2 * pulse, 845 + 2 * pulse)], fill=EMERALD)
    draw.text((1445, 840), "End-to-end run on H100", font=FONTS.get(FONT_BOLD, 21), fill=EMERALD)


def _render_scene_3(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "CLEAN DATA FIRST: AUDITING FOR DUPLICATES", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "DINOv2 embeddings find near-duplicate images; label checks catch mislabeled birds",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    _draw_card(draw, (70, 200, 940, 540), outline=CYAN, width=2)
    draw.text((100, 222), "VAL + TEST IMAGES IN SHARED NEAR-DUPLICATE GROUPS", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    anim = _ease_out(p / 0.45)
    _draw_bar(draw, 100, 305, 510, 34, 0.932 * anim, RED, "Original Mendeley split", "93% shared")
    _draw_bar(draw, 100, 405, 510, 34, 0.01 * anim, EMERALD, "Our group-based split", "0% shared")
    draw.text(
        (100, 475),
        "No duplicates reached the training set: the overlap is val vs. test",
        font=FONTS.get(FONT_REG, 22),
        fill=AMBER,
    )

    _draw_card(draw, (70, 565, 940, 935), outline=EMERALD, width=2)
    draw.text((100, 590), "mAP@0.5 ON AN UNSEEN DRONE DATASET (DUT)", font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)
    _draw_bar(draw, 100, 680, 510, 34, 0.122 * anim, RED, "Trained on original split", "12.2%")
    _draw_bar(draw, 100, 780, 510, 34, 0.247 * anim, EMERALD, "Trained on group-based split", "24.7%")
    draw.text(
        (100, 862),
        "The training mix also changed, so the cause is not isolated",
        font=FONTS.get(FONT_BOLD, 22),
        fill=WHITE,
    )

    _draw_card(draw, (970, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((1000, 222), "DINOV2 VISUAL MAP: DRONES (RED) vs. BIRDS (BLUE)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    _paste_figure(img, repo_dir / "experiments/figures/exp1_tsne_drone_vs_bird.png", (990, 265, 1830, 915), zoom_p=0.0)


def _render_scene_4(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "SPOTTING TINY DRONES FAST: YOLO26, RF-DETR & SAHI", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "23,779 RGB test images (mAP@0.5) plus a 2,065-image 4K benchmark",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    _draw_card(draw, (70, 200, 950, 935), outline=CYAN, width=2)
    draw.text((100, 222), "DETECTOR COMPARISON (mAP@0.5)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    rows = [
        ("YOLO26s @ 1280 (RTX 5050: 76.6 FPS)", 0.9454, "94.5%", CYAN),
        ("YOLO26s @ 640 (RTX 5050: 240.9 FPS)", 0.9457, "94.6%", CYAN),
        ("RF-DETR Transformer (H100: 155 FPS)", 0.9443, "94.4%", PURPLE),
        ("WBF Ensemble (fewer false alarms, lower recall)", 0.9447, "94.5%", EMERALD),
    ]
    for i, (lbl, val, tag, col) in enumerate(rows):
        _draw_bar(draw, 100, 305 + i * 105, 580, 32, val * anim, col, lbl, tag)

    draw.line([(100, 725), (920, 725)], fill=BORDER, width=2)
    draw.text((100, 750), "4K DET-FLY: mAP@0.5  |  FPS  |  FALSE ALARMS PER IMAGE", font=FONTS.get(FONT_MONO_B, 21), fill=AMBER)
    draw.text((100, 795), "• SAHI on every frame:  89.4%  |  7.1 FPS  |  0.19", font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((100, 835), "• Adaptive SAHI (K=5):  91.5%  |  12.0 FPS  |  0.11", font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((100, 875), "• Full frame at 1280 px:  92.8%  |  23.4 FPS  |  0.04  (best)", font=FONTS.get(FONT_BOLD, 23), fill=EMERALD)

    _draw_card(draw, (980, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((1010, 222), "4K SPEED vs. ACCURACY (HIGHER & RIGHT IS BETTER)", font=FONTS.get(FONT_MONO_B, 21), fill=AMBER)
    _paste_figure(img, repo_dir / "experiments/figures/exp3_sahi_pareto.png", (1000, 265, 1830, 915), zoom_p=p * 0.5)


def _render_scene_5(img: Image.Image, p: float, repo_dir: Path) -> None:
    """Practical Drone vs. Bird comparison with 3 real HUD photos + false alarm results."""
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "DRONE vs. BIRD: WHAT WORKS AND WHAT IT COSTS", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "Real HUD frames, bird test set, and 20 isolated drone videos",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    clips_dir = repo_dir / "docs" / "video" / "clips"
    examples = [
        (
            clips_dir / "bird_example_crow_hud.png",
            "1. CROWS IN NO-FLY ZONE",
            "Labelled BIRD (low conf.)  •  No alarm",
            CYAN,
        ),
        (
            clips_dir / "bird_example_seagull_hud.png",
            "2. SEAGULL CLOSE-UP",
            "Not detected  •  No alarm",
            EMERALD,
        ),
        (
            clips_dir / "drone_example_dut_hud.png",
            "3. DRONE IN NO-FLY ZONE",
            "CRITICAL alert  •  Cone + 4x zoom",
            RED,
        ),
    ]

    # Top row: 3 real visual examples side by side
    card_w = 570
    gap = 35
    x_start = 70
    for i, (img_p, title, verdict, col) in enumerate(examples):
        ap = _ease_out((p - i * 0.12) / 0.28)
        if ap <= 0.02:
            continue
        x0 = x_start + i * (card_w + gap)
        _draw_card(draw, (x0, 198, x0 + card_w, 608), outline=col, width=3)
        draw.text((x0 + 18, 210), title, font=FONTS.get(FONT_MONO_B, 20), fill=col)
        _paste_figure(img, img_p, (x0 + 14, 244, x0 + card_w - 14, 550))
        # Verdict pill at bottom of card
        draw.rounded_rectangle([(x0 + 14, 558), (x0 + card_w - 14, 598)], radius=8, fill=PANEL, outline=col, width=2)
        vw = draw.textlength(verdict, font=FONTS.get(FONT_BOLD, 21))
        draw.text((x0 + card_w // 2 - vw / 2, 566), verdict, font=FONTS.get(FONT_BOLD, 21), fill=WHITE)

    # Bottom row: Clean practical numbers (Left: Test-set separation, Right: Real-video false alarm drop)
    anim = _ease_out((p - 0.15) / 0.45)
    _draw_card(draw, (70, 632, 930, 945), outline=EMERALD, width=2)
    draw.text((100, 652), "TEST BIRDS LABELLED AS DRONES (OUT OF 3,798)", font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)
    draw.text((100, 696), "• Trained without birds: 63   •   With raw bird images: 1", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.text((100, 734), "• Plus synthetic small birds and empty backgrounds: 0", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.rounded_rectangle([(100, 782), (900, 922)], radius=10, fill=PANEL, outline=EMERALD, width=2)
    draw.text((125, 798), "0 / 3,798", font=FONTS.get(FONT_BOLD, 48), fill=EMERALD)
    draw.text((380, 804), "Birds labelled as drones", font=FONTS.get(FONT_BOLD, 26), fill=WHITE)
    draw.text((380, 844), "3,474 detected as birds, the rest missed", font=FONTS.get(FONT_REG, 22), fill=MUTED)
    draw.text((380, 878), "(YOLO26s at 1280 px, confidence 0.25)", font=FONTS.get(FONT_REG, 20), fill=CYAN)

    _draw_card(draw, (960, 632, 1850, 945), outline=CYAN, width=2)
    draw.text((990, 652), "FALSE ALARMS / MINUTE (20 REAL DRONE VIDEOS)", font=FONTS.get(FONT_MONO_B, 22), fill=CYAN)
    _draw_bar(draw, 990, 720, 540, 26, (208.4 / 220.0) * anim, RED, "Raw bird images, 640 px", "208 / min")
    _draw_bar(draw, 990, 786, 540, 26, (155.7 / 220.0) * anim, EMERALD, "Full recipe, 640 px", "156 / min (-25%)")
    _draw_bar(draw, 990, 852, 540, 26, (140.3 / 220.0) * anim, MUTED, "Drone-only (no birds), 640 px", "140 / min")
    draw.text(
        (990, 896),
        "Full recipe at 1280 px: 116 / min (higher resolution also helps)",
        font=FONTS.get(FONT_BOLD, 22),
        fill=AMBER,
    )


def _render_scene_6(img: Image.Image, p: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "THERMAL VISION & NOISE CLEANUP", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "mAP@0.5 on Anti-UAV thermal test frames; sensor noise is synthetic",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    _draw_card(draw, (70, 200, 920, 540), outline=AMBER, width=2)
    draw.text((100, 222), "DAYLIGHT MODEL vs. THERMAL ADAPTATION", font=FONTS.get(FONT_MONO_B, 21), fill=AMBER)
    _draw_bar(draw, 100, 305, 560, 34, 0.2243 * anim, RED, "Daylight model directly on thermal", "22.4%")
    _draw_bar(draw, 100, 395, 560, 34, 0.8987 * anim, MUTED, "Trained on thermal only", "89.9%")
    _draw_bar(draw, 100, 485, 560, 34, 0.9219 * anim, EMERALD, "Adapted from daylight to thermal", "92.2%")

    _draw_card(draw, (70, 565, 920, 935), outline=PURPLE, width=2)
    draw.text((100, 590), "RECOVERY FROM STRONG SYNTHETIC NOISE", font=FONTS.get(FONT_MONO_B, 21), fill=PURPLE)
    _draw_bar(draw, 100, 675, 560, 32, 0.4011 * anim, RED, "No denoising", "40.1%")
    _draw_bar(draw, 100, 765, 560, 32, 0.8394 * anim, CYAN, "U-Net denoiser (42 ms)", "83.9%")
    _draw_bar(draw, 100, 855, 560, 32, 0.8467 * anim, EMERALD, "Rectified Flow, 4 steps (175 ms)", "84.7%")

    _draw_card(draw, (950, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((980, 222), "RECTIFIED FLOW vs. U-NET ACROSS NOISE LEVELS", font=FONTS.get(FONT_MONO_B, 21), fill=CYAN)
    _paste_figure(img, repo_dir / "experiments/figures/exp7_psnr_vs_map.png", (970, 265, 1830, 915), zoom_p=p * 0.45)


def _render_scene_7(img: Image.Image, p: float, t: float, repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "TRACKING & LiFT-TRACK PATH PREDICTION", font=FONTS.get(FONT_BOLD, 40), fill=WHITE)
    draw.text(
        (70, 145),
        "BoT-SORT links detections over time; LiFT-Track samples 16 possible future paths",
        font=FONTS.get(FONT_REG, 23),
        fill=MUTED,
    )

    anim = _ease_out(p / 0.45)
    _draw_card(draw, (70, 200, 920, 590), outline=PURPLE, width=2)
    draw.text((100, 222), "ADAPTIVE LOOP DEPTH (MORE COMPUTE WHEN RISKY)", font=FONTS.get(FONT_MONO_B, 20), fill=PURPLE)
    steps = [
        ("K=2", "Distant and clear"),
        ("K=6", "Near OR ambiguous"),
        ("K=8", "Near AND ambiguous"),
    ]
    active_i = int((t * 1.8) % len(steps))
    for i, (k_lbl, desc) in enumerate(steps):
        bx = 100 + i * 265
        by = 285
        is_on = i <= active_i
        col = PURPLE if is_on else BORDER
        _draw_card(draw, (bx, by, bx + 235, by + 115), fill=PANEL, outline=col, width=3 if i == active_i else 2)
        draw.text((bx + 88, by + 18), k_lbl, font=FONTS.get(FONT_MONO_B, 30), fill=WHITE if is_on else MUTED)
        draw.text((bx + 18, by + 68), desc, font=FONTS.get(FONT_REG, 19), fill=CYAN if is_on else MUTED)
        if i < len(steps) - 1:
            draw.line([(bx + 235, by + 58), (bx + 265, by + 58)], fill=col, width=3)

    draw.text((100, 435), "• Identity switches (DUT, 3-of-5 rule): ByteTrack 84, BoT-SORT 40", font=FONTS.get(FONT_BOLD, 22), fill=EMERALD)
    draw.text((100, 476), "• 8-of-10 confirmation: -44% background, -9% total false alarms", font=FONTS.get(FONT_REG, 22), fill=WHITE)
    draw.text((100, 517), "• In our tests, adaptive depth did not beat a fixed K=4", font=FONTS.get(FONT_REG, 22), fill=CYAN)

    _draw_card(draw, (70, 610, 920, 935), outline=CYAN, width=2)
    draw.text((100, 632), "MEAN-PATH ERROR IN PIXELS (LOWER IS BETTER)", font=FONTS.get(FONT_MONO_B, 21), fill=CYAN)
    rows = [
        ("Kalman", "140.9", "25.8", RED),
        ("LSTM", "71.8", "34.7", AMBER),
        ("LiFT-Track, mean path", "71.9", "34.7", EMERALD),
        ("LiFT-Track, best of 16 samples", "40.6", "21.1", PURPLE),
    ]
    head = FONTS.get(FONT_MONO_B, 20)
    draw.text((560, 672), "Anti-UAV", font=head, fill=MUTED)
    draw.text((720, 672), "Unseen DUT", font=head, fill=MUTED)
    for i, (name, anti, dut, col) in enumerate(rows):
        if anim < i * 0.2:
            continue
        yy = 710 + i * 42
        draw.text((100, yy), name, font=FONTS.get(FONT_REG, 23), fill=WHITE)
        draw.text((560, yy), anti, font=FONTS.get(FONT_MONO_B, 23), fill=col)
        draw.text((720, yy), dut, font=FONTS.get(FONT_MONO_B, 23), fill=col)
    draw.text(
        (100, 888),
        "Best-of-16 picks the closest sample after the fact, so it is not comparable to one path",
        font=FONTS.get(FONT_REG, 19),
        fill=MUTED,
    )

    _draw_card(draw, (950, 200, 1850, 935), outline=BORDER, width=2)
    draw.text((980, 222), "SAMPLED PATHS vs. KALMAN LINE (SELECTED CASES)", font=FONTS.get(FONT_MONO_B, 21), fill=EMERALD)
    _paste_figure(img, repo_dir / "experiments/figures/exp6_cfm_trajectories.png", (970, 265, 1830, 915), zoom_p=p * 0.45)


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


def _render_split_screen_bird_vs_drone(
    img: Image.Image,
    p: float,
    bird_a: ClipPlayer,
    drone_a: ClipPlayer,
    bird_b: ClipPlayer,
    drone_b: ClipPlayer,
) -> None:
    """Render side-by-side HUD playback: bird footage (left) and drone footage (right)."""
    draw = ImageDraw.Draw(img)
    second_pair = p >= 0.50
    sub_p = (p - 0.50) * 2.0 if second_pair else p * 2.0

    if not second_pair:
        left_player, right_player = bird_a, drone_a
        heading = "REAL FOOTAGE 1/2: PERCHED CROWS AND QUADCOPTER DRONE"
        left_tag = "CROWS IN NO-FLY ZONE  ->  BIRD / INFO"
        right_tag = "DRONE IN NO-FLY ZONE  ->  CRITICAL ALERT"
        left_note = "One crow is tracked as BIRD at low confidence; the other is mostly missed."
        left_head, left_result = "BIRD LABEL, NO ALARM", "Result: 0 Warning / 0 Critical alerts"
        right_note = "Tracked in 93% of frames, with sampled paths and a 4x zoom."
    else:
        left_player, right_player = bird_b, drone_b
        heading = "REAL FOOTAGE 2/2: DISTANT GEESE AND UNSEEN PUBLIC DRONE"
        left_tag = "DISTANT GEESE  ->  NOT DETECTED, NO ALARM"
        right_tag = "UNSEEN OUTDOOR DRONE  ->  INTERMITTENT TRACK"
        left_note = "The detector does not pick up the flock, so nothing is classified."
        left_head, left_result = "NO DETECTION, NO ALARM", "Result: no false alarm, but no bird recognition either"
        right_note = "Drone detected in 83% of frames; confirmed track in 55%."

    draw.text((48, 84), heading, font=FONTS.get(FONT_BOLD, 34), fill=WHITE)

    # Two exact 16:9 side-by-side monitors
    mw, mh = 896, 504
    lx0, rx0, y0 = 44, 980, 198

    # Left banner (Bird / Safe)
    draw.rounded_rectangle([(lx0, 140), (lx0 + mw, 186)], radius=8, fill=PANEL, outline=EMERALD, width=2)
    draw.text((lx0 + 18, 150), left_tag, font=FONTS.get(FONT_MONO_B, 20), fill=EMERALD)

    # Right banner (Drone / Alert)
    draw.rounded_rectangle([(rx0, 140), (rx0 + mw, 186)], radius=8, fill=PANEL, outline=RED, width=2)
    draw.text((rx0 + 18, 150), right_tag, font=FONTS.get(FONT_MONO_B, 20), fill=RED)

    lf = left_player.get_frame(int(_clamp01(sub_p) * (left_player.total_frames - 1)))
    rf = right_player.get_frame(int(_clamp01(sub_p) * (right_player.total_frames - 1)))

    img.paste(lf.resize((mw, mh), Image.Resampling.BILINEAR), (lx0, y0))
    img.paste(rf.resize((mw, mh), Image.Resampling.BILINEAR), (rx0, y0))

    draw.rectangle([(lx0 - 2, y0 - 2), (lx0 + mw + 2, y0 + mh + 2)], outline=EMERALD, width=3)
    draw.rectangle([(rx0 - 2, y0 - 2), (rx0 + mw + 2, y0 + mh + 2)], outline=RED, width=3)

    # Bottom takeaway cards under each monitor
    _draw_card(draw, (lx0, 722, lx0 + mw, 946), outline=EMERALD, width=2)
    draw.text((lx0 + 22, 742), left_head, font=FONTS.get(FONT_MONO_B, 24), fill=EMERALD)
    draw.text((lx0 + 22, 790), left_note, font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((lx0 + 22, 845), "Same YOLO26 + BoT-SORT + LiFT-Track weights on both sides", font=FONTS.get(FONT_REG, 20), fill=MUTED)
    draw.text((lx0 + 22, 886), left_result, font=FONTS.get(FONT_BOLD, 23), fill=EMERALD)

    _draw_card(draw, (rx0, 722, rx0 + mw, 946), outline=RED, width=2)
    draw.text((rx0 + 22, 742), "DRONE TRACK CONFIRMED", font=FONTS.get(FONT_MONO_B, 24), fill=RED)
    draw.text((rx0 + 22, 790), right_note, font=FONTS.get(FONT_REG, 23), fill=WHITE)
    draw.text((rx0 + 22, 845), "Geofence position was chosen for each demo clip", font=FONTS.get(FONT_REG, 20), fill=MUTED)
    draw.text((rx0 + 22, 886), "Result: critical alert while the track is confirmed in the zone", font=FONTS.get(FONT_BOLD, 23), fill=RED)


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

    box_w, box_h = 1502, 845
    x0 = (W - box_w) // 2
    y0 = 132
    tag = label_b if use_b else label_a
    tw = draw.textlength(tag, font=FONTS.get(FONT_MONO_B, 22))
    draw.rounded_rectangle([(x0, 80), (x0 + 36 + int(tw), 120)], radius=8, fill=PANEL, outline=EMERALD, width=2)
    draw.text((x0 + 18, 88), tag, font=FONTS.get(FONT_MONO_B, 22), fill=EMERALD)

    resized = frame_pil.resize((box_w, box_h), Image.Resampling.BILINEAR)
    img.paste(resized, (x0, y0))
    draw.rectangle([(x0 - 2, y0 - 2), (x0 + box_w + 2, y0 + box_h + 2)], outline=CYAN, width=3)


def _render_scene_10(img: Image.Image, p: float, _repo_dir: Path) -> None:
    draw = ImageDraw.Draw(img)
    draw.text((70, 95), "SUMMARY & WHAT COMES NEXT", font=FONTS.get(FONT_BOLD, 42), fill=WHITE)
    draw.text(
        (70, 148),
        "An open-source anti-drone camera pipeline: what worked and what did not",
        font=FONTS.get(FONT_REG, 24),
        fill=MUTED,
    )

    cards = [
        ("DATA", "Label repair and group-based splits with no shared near-duplicates", CYAN),
        ("DETECTION", "94.5% mAP@0.5 RGB, 92.2% thermal; full frame beat SAHI on 4K", EMERALD),
        ("BIRDS", "0 of 3,798 test birds labelled as drones; wild clips are harder", AMBER),
        ("FORECASTING", "Mean path ties with LSTM; Kalman wins on unseen DUT videos", PURPLE),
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
    draw.text((100, 602), "OPEN-SOURCE & REPRODUCIBLE", font=FONTS.get(FONT_MONO_B, 23), fill=CYAN)
    for j, line in enumerate([
        "• Python package with automated tests and CI",
        "• Ready-to-run configs, trained weights & HUD",
        "• Full pipeline: about 17 FPS at 1080p on an H100",
        "• Full technical report & experiment tables included",
    ]):
        draw.text((100, 660 + j * 56), line, font=FONTS.get(FONT_REG, 24), fill=WHITE)

    _draw_card(draw, (970, 575, 1850, 920), outline=AMBER, width=2)
    draw.text((1000, 602), "NEXT STEPS", font=FONTS.get(FONT_MONO_B, 23), fill=AMBER)
    for j, line in enumerate([
        "• Calibrate the path cone (now ~70% at nominal 90%)",
        "• Evaluate on real bird trajectories",
        "• Time the full pipeline on edge hardware",
        "• Drone swarms (GNN) and camera steering (RL)",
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

    players: list[ClipPlayer] = []
    if scene.idx == 8:
        players = [
            ClipPlayer(clips_dir / "demo_bird_crow_1080p.mp4"),
            ClipPlayer(clips_dir / "demo_rgb_dut_1080p.mp4"),
            ClipPlayer(clips_dir / "demo_bird_geese_1080p.mp4"),
            ClipPlayer(clips_dir / "demo_in_the_wild_1080p.mp4"),
        ]
    elif scene.idx == 9:
        players = [
            ClipPlayer(clips_dir / "demo_ir_night_1080p.mp4"),
            ClipPlayer(clips_dir / "demo_4k_sahi_1080p.mp4"),
        ]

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
            elif scene.idx == 8:
                _render_split_screen_bird_vs_drone(img, p, players[0], players[1], players[2], players[3])
            elif scene.idx == 9:
                _render_live_demo_scene(
                    img,
                    p,
                    players[0],
                    players[1],
                    "DEMO  |  THERMAL INFRARED (DAYTIME CLIP, ANTI-UAV TEST)",
                    "DEMO  |  4K DET-FLY SAMPLED FRAMES — ADAPTIVE SAHI + 4x ZOOM",
                )
            elif scene.idx == 10:
                _render_scene_10(img, p, repo_dir)

            _draw_chrome(img, scene, p, t_global, total_dur)
            proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close()
        for pl in players:
            pl.close()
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
    speed: Annotated[float, typer.Option()] = 1.05,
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
