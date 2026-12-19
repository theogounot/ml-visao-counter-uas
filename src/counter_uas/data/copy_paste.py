"""Multi-Scale Bird Copy-Paste and Hard-Negative Balancing to prevent scale shortcuts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from counter_uas.data.schema import BBox, ImageRecord


@dataclass(slots=True)
class BirdCutout:
    """Extracted bird crop with soft feathered alpha mask."""

    crop_bgr: np.ndarray
    alpha_mask: np.ndarray
    source_image_id: str


def _build_feathered_mask(height: int, width: int) -> np.ndarray:
    """Build a smooth elliptical feathered alpha mask in [0.0, 1.0]."""
    mask = np.zeros((height, width), dtype=np.float32)
    center = (width // 2, height // 2)
    axes = (max(1, int(width * 0.44)), max(1, int(height * 0.44)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    ksize_w = max(3, (width // 4) | 1)
    ksize_h = max(3, (height // 4) | 1)
    blurred = cv2.GaussianBlur(mask, (ksize_w, ksize_h), sigmaX=0)
    peak = float(blurred.max())
    if peak > 1e-6:
        blurred = blurred / peak
    return np.clip(blurred, 0.0, 1.0)


def extract_bird_cutouts(
    records: Sequence[ImageRecord],
    *,
    min_box_px: int = 16,
    max_cutouts: int = 400,
    train_only: bool = True,
    seed: int = 42,
) -> list[BirdCutout]:
    """Extract bird cutouts from manifest records (strictly train-only by default)."""
    rng = np.random.default_rng(seed)
    candidates: list[tuple[ImageRecord, BBox]] = []
    for rec in records:
        if train_only and rec.split != "train":
            continue
        if rec.modality != "rgb":
            continue
        for box in rec.boxes:
            if box.class_id != 1:
                continue
            bw_px = box.width * rec.width
            bh_px = box.height * rec.height
            if bw_px >= min_box_px and bh_px >= min_box_px:
                candidates.append((rec, box))

    if not candidates:
        return []

    if len(candidates) > max_cutouts:
        chosen_idx = rng.choice(len(candidates), size=max_cutouts, replace=False)
        candidates = [candidates[int(i)] for i in chosen_idx]

    cutouts: list[BirdCutout] = []
    img_cache_path: str | None = None
    img_cache: np.ndarray | None = None

    for rec, box in candidates:
        if rec.path != img_cache_path:
            img_cache = cv2.imread(rec.path, cv2.IMREAD_COLOR)
            img_cache_path = rec.path
        if img_cache is None:
            continue

        h_img, w_img = img_cache.shape[:2]
        x1, y1, x2, y2 = box.to_xyxy(w_img, h_img, clip=True)
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(w_img, int(np.ceil(x2))), min(h_img, int(np.ceil(y2)))
        if (ix2 - ix1) < min_box_px or (iy2 - iy1) < min_box_px:
            continue

        crop = img_cache[iy1:iy2, ix1:ix2].copy()
        mask = _build_feathered_mask(crop.shape[0], crop.shape[1])
        cutouts.append(BirdCutout(crop_bgr=crop, alpha_mask=mask, source_image_id=rec.image_id))

    return cutouts


def _intersection_over_min_area(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / min(area_a, area_b)


def synthesize_copy_paste_image(
    bg_record: ImageRecord,
    cutouts: Sequence[BirdCutout],
    output_dir: Path,
    *,
    num_paste_range: tuple[int, int] = (1, 3),
    target_buckets: tuple[str, ...] = ("tiny", "small"),
    max_overlap_ratio: float = 0.05,
    rng: np.random.Generator | None = None,
) -> ImageRecord | None:
    """Paste 1-3 downscaled bird cutouts onto a background image without box collisions."""
    if not cutouts:
        return None
    rng = rng or np.random.default_rng(42)

    bg_img = cv2.imread(bg_record.path, cv2.IMREAD_COLOR)
    if bg_img is None:
        return None
    img_h, img_w = bg_img.shape[:2]
    img_area = float(img_w * img_h)

    existing_xyxy = [b.to_xyxy(img_w, img_h, clip=True) for b in bg_record.boxes]
    new_boxes: list[BBox] = list(bg_record.boxes)

    n_paste = int(rng.integers(num_paste_range[0], num_paste_range[1] + 1))
    pasted_count = 0

    for _ in range(n_paste):
        cutout = cutouts[int(rng.integers(0, len(cutouts)))]
        ch, cw = cutout.crop_bgr.shape[:2]
        aspect = cw / max(1, ch)

        bucket = str(rng.choice(target_buckets))
        if bucket == "tiny":
            target_area_ratio = float(rng.uniform(0.0012, 0.0085))
        else:
            target_area_ratio = float(rng.uniform(0.0110, 0.0420))

        target_area_px = target_area_ratio * img_area
        target_h = max(8, int(round(np.sqrt(target_area_px / max(0.2, aspect)))))
        target_w = max(8, int(round(target_h * aspect)))
        if target_w >= img_w - 4 or target_h >= img_h - 4:
            continue

        placed = False
        for _attempt in range(30):
            x1 = int(rng.integers(2, max(3, img_w - target_w - 2)))
            y_max = max(3, int((img_h - target_h - 2) * 0.80))
            y1 = int(rng.integers(2, max(3, y_max)))
            x2 = x1 + target_w
            y2 = y1 + target_h
            cand = (float(x1), float(y1), float(x2), float(y2))
            if any(
                _intersection_over_min_area(cand, ex) > max_overlap_ratio for ex in existing_xyxy
            ):
                continue

            resized_crop = cv2.resize(
                cutout.crop_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
            resized_alpha = cv2.resize(
                cutout.alpha_mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )[..., None]

            roi = bg_img[y1:y2, x1:x2].astype(np.float32)
            blended = resized_alpha * resized_crop.astype(np.float32) + (1.0 - resized_alpha) * roi
            bg_img[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

            existing_xyxy.append(cand)
            new_boxes.append(
                BBox.from_xyxy(1, float(x1), float(y1), float(x2), float(y2), img_w, img_h)
            )
            pasted_count += 1
            placed = True
            break

        if not placed:
            continue

    if pasted_count == 0:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    out_id = f"cp_{bg_record.image_id}"
    out_path = (output_dir / f"{out_id}.jpg").resolve()
    cv2.imwrite(str(out_path), bg_img)

    return ImageRecord(
        image_id=out_id,
        path=str(out_path),
        source_dataset="synthetic_copy_paste",
        modality="rgb",
        split="train",
        group_id=bg_record.group_id,
        width=img_w,
        height=img_h,
        boxes=new_boxes,
        attributes={"base_image_id": bg_record.image_id, "pasted_birds": pasted_count},
    )


def generate_copy_paste_records(
    records: Sequence[ImageRecord],
    output_dir: Path,
    *,
    copy_paste_ratio: float = 0.25,
    min_box_px: int = 16,
    seed: int = 42,
) -> list[ImageRecord]:
    """Generate multi-scale copy-paste small-bird records strictly from train split."""
    train_rgb = [r for r in records if r.split == "train" and r.modality == "rgb"]
    if not train_rgb or copy_paste_ratio <= 0.0:
        return []

    cutouts = extract_bird_cutouts(train_rgb, min_box_px=min_box_px, train_only=True, seed=seed)
    if not cutouts:
        return []

    # Prefer wide-view backgrounds (Det-Fly / DUT / backgrounds) to diversify scale
    preferred = [
        r
        for r in train_rgb
        if r.source_dataset in {"det_fly", "dut_anti_uav"} or r.size_bucket == "background"
    ]
    pool = preferred if preferred else train_rgb

    target_count = max(1, int(round(len(train_rgb) * copy_paste_ratio)))
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(
        len(pool), size=min(target_count, len(pool)), replace=False
    ).tolist()

    augmented: list[ImageRecord] = []
    for idx in chosen_indices:
        rec = synthesize_copy_paste_image(pool[idx], cutouts, output_dir, rng=rng)
        if rec is not None:
            augmented.append(rec)
    return augmented


def sample_hard_negatives(
    records: Sequence[ImageRecord],
    *,
    target_ratio: float = 0.08,
    seed: int = 42,
) -> list[ImageRecord]:
    """Balance background (hard-negative) frames in train split to ~target_ratio."""
    rng = np.random.default_rng(seed)
    train_pos = [r for r in records if r.split == "train" and r.size_bucket != "background"]
    train_bg = [r for r in records if r.split == "train" and r.size_bucket == "background"]
    non_train = [r for r in records if r.split != "train"]

    if not train_bg or target_ratio <= 0.0:
        return [*train_pos, *non_train]

    desired_bg = int(round((target_ratio / max(1e-6, 1.0 - target_ratio)) * len(train_pos)))
    if len(train_bg) > desired_bg > 0:
        keep_idx = sorted(rng.choice(len(train_bg), size=desired_bg, replace=False).tolist())
        train_bg = [train_bg[i] for i in keep_idx]

    return [*train_pos, *train_bg, *non_train]
