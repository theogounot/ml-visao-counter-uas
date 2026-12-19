"""YOLO dataset builder using symlinks and unified regime YAML generation."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from counter_uas.data.copy_paste import generate_copy_paste_records, sample_hard_negatives
from counter_uas.data.schema import CLASS_NAMES, ImageRecord


def _safe_stem(image_id: str) -> str:
    return image_id.replace("/", "_").replace("\\", "_").replace(" ", "_")


def _link_or_copy(src: Path, dst: Path, *, use_symlinks: bool = True) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlinks:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def summarize_records(records: Sequence[ImageRecord]) -> dict[str, Any]:
    """Compute per-split, per-source, class, and size-bucket summary statistics."""
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    class_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"drones": 0, "birds": 0})

    for rec in records:
        split_counts[rec.split] += 1
        source_counts[rec.source_dataset] += 1
        bucket_counts[rec.size_bucket] += 1
        class_counts[rec.split]["drones"] += rec.num_drones
        class_counts[rec.split]["birds"] += rec.num_birds

    return {
        "total_images": len(records),
        "splits": dict(split_counts),
        "sources": dict(source_counts),
        "size_buckets": dict(bucket_counts),
        "class_boxes_by_split": dict(class_counts),
    }


def build_yolo_dataset(
    records: Sequence[ImageRecord],
    output_dir: Path,
    *,
    dataset_name: str,
    names: dict[int, str] | None = None,
    use_symlinks: bool = True,
    clean_existing: bool = True,
) -> Path:
    """Materialize a YOLO dataset directory (symlinked images + .txt labels + data.yaml)."""
    names = names if names is not None else dict(CLASS_NAMES)
    allowed_ids = set(names.keys())
    ds_dir = (Path(output_dir) / dataset_name).resolve()

    if clean_existing and ds_dir.exists():
        shutil.rmtree(ds_dir)

    for split in ("train", "val", "test"):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for rec in records:
        src_img = Path(rec.path)
        if not src_img.exists():
            raise FileNotFoundError(f"Source image missing while building {dataset_name}: {src_img}")
        stem = _safe_stem(rec.image_id)
        ext = src_img.suffix or ".jpg"
        dst_img = ds_dir / "images" / rec.split / f"{stem}{ext}"
        dst_lbl = ds_dir / "labels" / rec.split / f"{stem}.txt"

        _link_or_copy(src_img, dst_img, use_symlinks=use_symlinks)
        lines = [b.to_yolo_line() for b in rec.boxes if b.class_id in allowed_ids]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_payload: dict[str, Any] = {
        "path": str(ds_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): str(v) for k, v in sorted(names.items())},
    }
    yaml_path = ds_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(yaml_payload, fh, sort_keys=False)

    stats = summarize_records(records)
    stats["dataset_name"] = dataset_name
    stats["names"] = yaml_payload["names"]
    (ds_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return yaml_path


def stratified_cap_train_by_source(
    records: Sequence[ImageRecord],
    *,
    max_per_source: int | None = None,
    seed: int = 42,
) -> list[ImageRecord]:
    """Optionally cap oversized sources in train while keeping all val/test untouched."""
    if max_per_source is None or max_per_source <= 0:
        return list(records)

    rng = np.random.default_rng(seed)
    by_source_train: dict[str, list[ImageRecord]] = defaultdict(list)
    out: list[ImageRecord] = []

    for rec in records:
        if rec.split == "train":
            by_source_train[rec.source_dataset].append(rec)
        else:
            out.append(rec)

    for src, recs in sorted(by_source_train.items()):
        if len(recs) <= max_per_source:
            out.extend(recs)
            continue
        # Preserve size-bucket / class diversity via stratified indices
        buckets = defaultdict(list)
        for i, r in enumerate(recs):
            buckets[(r.size_bucket, r.num_birds > 0, r.num_drones > 0)].append(i)
        selected: list[int] = []
        for _, idxs in sorted(buckets.items()):
            quota = max(1, int(round(max_per_source * (len(idxs) / len(recs)))))
            if len(idxs) <= quota:
                selected.extend(idxs)
            else:
                selected.extend(rng.choice(idxs, size=quota, replace=False).tolist())
        if len(selected) > max_per_source:
            selected = rng.choice(selected, size=max_per_source, replace=False).tolist()
        for i in sorted(selected):
            out.append(recs[i])
        _ = src
    return out


def prepare_rgb_unified_records(
    records: Sequence[ImageRecord],
    *,
    copy_paste_dir: Path | None = None,
    copy_paste_ratio: float = 0.25,
    hard_negative_ratio: float = 0.08,
    max_per_source_train: int | None = None,
    seed: int = 42,
) -> list[ImageRecord]:
    """Assemble balanced RGB unified dataset with optional copy-paste birds and hard negatives."""
    rgb_records = [r for r in records if r.modality == "rgb"]
    rgb_records = stratified_cap_train_by_source(
        rgb_records, max_per_source=max_per_source_train, seed=seed
    )
    if copy_paste_dir is not None and copy_paste_ratio > 0.0:
        cp_records = generate_copy_paste_records(
            rgb_records,
            copy_paste_dir,
            copy_paste_ratio=copy_paste_ratio,
            seed=seed,
        )
        rgb_records = [*rgb_records, *cp_records]

    rgb_records = sample_hard_negatives(
        rgb_records, target_ratio=hard_negative_ratio, seed=seed
    )
    return rgb_records


def prepare_ir_specialist_records(records: Sequence[ImageRecord]) -> list[ImageRecord]:
    """Filter IR-modality records for specialist infrared detector training."""
    return [r for r in records if r.modality == "ir"]


def prepare_rgb_ir_unified_records(
    rgb_records: Sequence[ImageRecord],
    ir_records: Sequence[ImageRecord],
    *,
    max_ir_train_ratio: float = 0.5,
    seed: int = 42,
) -> list[ImageRecord]:
    """Balance RGB unified and IR records for joint RGB+IR training."""
    rgb_train = [r for r in rgb_records if r.split == "train"]
    ir_train = [r for r in ir_records if r.split == "train"]
    ir_eval = [r for r in ir_records if r.split != "train"]
    rgb_eval = [r for r in rgb_records if r.split != "train"]

    max_ir = max(len(ir_train), int(round(len(rgb_train) * max_ir_train_ratio))) if rgb_train else len(ir_train)
    if len(ir_train) > max_ir > 0:
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(ir_train), size=max_ir, replace=False).tolist())
        ir_train = [ir_train[i] for i in chosen]

    return [*rgb_train, *ir_train, *rgb_eval, *ir_eval]
