"""Unified data schema, coordinate transforms, taxonomy mapping, and Parquet manifest I/O."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

CLASS_NAMES: dict[int, str] = {0: "drone", 1: "bird"}
NAME_TO_CLASS_ID: dict[str, int] = {"drone": 0, "bird": 1}

DEFAULT_DRONE_ALIASES: frozenset[str] = frozenset(
    {"uav", "drone", "quadcopter", "multirotor", "fixedwing", "fixed-wing", "rotary"}
)
DEFAULT_BIRD_ALIASES: frozenset[str] = frozenset({"bird", "ave", "birds"})

Modality = Literal["rgb", "ir"]
SplitName = Literal["train", "val", "test"]
SizeBucket = Literal["tiny", "small", "medium", "background"]

TINY_MAX_AREA_RATIO = 0.01
SMALL_MAX_AREA_RATIO = 0.05

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "path",
    "source_dataset",
    "modality",
    "split",
    "group_id",
    "width",
    "height",
    "num_drones",
    "num_birds",
    "min_bbox_area_ratio",
    "size_bucket",
    "boxes_json",
)


def compute_area_ratio(width_norm: float, height_norm: float) -> float:
    """Compute normalized bounding-box area ratio in [0.0, 1.0]."""
    w = max(0.0, min(1.0, float(width_norm)))
    h = max(0.0, min(1.0, float(height_norm)))
    return w * h


def assign_size_bucket(
    area_ratio: float | None,
    tiny_max: float = TINY_MAX_AREA_RATIO,
    small_max: float = SMALL_MAX_AREA_RATIO,
) -> SizeBucket:
    """Assign standardized size bucket from normalized bbox area ratio."""
    if area_ratio is None or area_ratio <= 0.0:
        return "background"
    if area_ratio < tiny_max:
        return "tiny"
    if area_ratio < small_max:
        return "small"
    return "medium"


def xyxy_to_yolo_xywhn(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    *,
    clip: bool = True,
) -> tuple[float, float, float, float]:
    """Convert pixel [x1, y1, x2, y2] coordinates to normalized YOLO (xc, yc, w, h)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h}).")

    if clip:
        x1 = max(0.0, min(float(img_w), float(x1)))
        x2 = max(0.0, min(float(img_w), float(x2)))
        y1 = max(0.0, min(float(img_h), float(y1)))
        y2 = max(0.0, min(float(img_h), float(y2)))

    bw = float(x2) - float(x1)
    bh = float(y2) - float(y1)
    if bw <= 0.0 or bh <= 0.0:
        raise ValueError(f"Degenerate bounding box after clipping: ({x1}, {y1}, {x2}, {y2}).")

    xc = ((float(x1) + float(x2)) / 2.0) / float(img_w)
    yc = ((float(y1) + float(y2)) / 2.0) / float(img_h)
    wn = bw / float(img_w)
    hn = bh / float(img_h)
    return (
        max(0.0, min(1.0, xc)),
        max(0.0, min(1.0, yc)),
        max(1e-7, min(1.0, wn)),
        max(1e-7, min(1.0, hn)),
    )


def xywh_to_yolo_xywhn(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    *,
    clip: bool = True,
) -> tuple[float, float, float, float]:
    """Convert pixel top-left [x, y, w, h] coordinates to normalized YOLO (xc, yc, w, h)."""
    return xyxy_to_yolo_xywhn(x, y, x + w, y + h, img_w, img_h, clip=clip)


def yolo_xywhn_to_xyxy(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
    *,
    clip: bool = True,
) -> tuple[float, float, float, float]:
    """Convert normalized YOLO (xc, yc, w, h) to pixel [x1, y1, x2, y2]."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h}).")

    x1 = (float(x_center) - float(width) / 2.0) * float(img_w)
    y1 = (float(y_center) - float(height) / 2.0) * float(img_h)
    x2 = (float(x_center) + float(width) / 2.0) * float(img_w)
    y2 = (float(y_center) + float(height) / 2.0) * float(img_h)
    if clip:
        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
    return x1, y1, x2, y2


def load_taxonomy_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load unified dataset YAML configuration if present."""
    if config_path is None:
        default_path = Path("configs/datasets/unified.yaml")
        if default_path.exists():
            config_path = default_path
    if config_path is not None and config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


def map_class_name(
    raw_name: str,
    *,
    drone_aliases: frozenset[str] = DEFAULT_DRONE_ALIASES,
    bird_aliases: frozenset[str] = DEFAULT_BIRD_ALIASES,
) -> int | None:
    """Map a dataset-specific class string to unified taxonomy ID (0=drone, 1=bird)."""
    normalized = raw_name.strip().lower()
    if normalized in drone_aliases or "drone" in normalized or "uav" in normalized:
        return 0
    if normalized in bird_aliases or "bird" in normalized:
        return 1
    return None


def normalize_split_name(raw_split: str) -> SplitName:
    """Normalize split directory aliases ('valid' -> 'val')."""
    s = raw_split.strip().lower()
    if s in {"train", "training"}:
        return "train"
    if s in {"val", "valid", "validation"}:
        return "val"
    if s in {"test", "testing"}:
        return "test"
    raise ValueError(f"Unsupported split name: {raw_split!r}")


class BBox(BaseModel):
    """Normalized YOLO-format bounding box in unified Counter-UAS taxonomy."""

    class_id: int = Field(ge=0, le=1)
    x_center: float = Field(ge=0.0, le=1.0)
    y_center: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.class_id]

    @property
    def area_ratio(self) -> float:
        return compute_area_ratio(self.width, self.height)

    @property
    def size_bucket(self) -> SizeBucket:
        return assign_size_bucket(self.area_ratio)

    def to_yolo_line(self) -> str:
        return (
            f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )

    def to_xyxy(self, img_w: int, img_h: int, *, clip: bool = True) -> tuple[float, float, float, float]:
        return yolo_xywhn_to_xyxy(
            self.x_center, self.y_center, self.width, self.height, img_w, img_h, clip=clip
        )

    @classmethod
    def from_xyxy(
        cls,
        class_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        img_w: int,
        img_h: int,
        *,
        clip: bool = True,
    ) -> BBox:
        xc, yc, wn, hn = xyxy_to_yolo_xywhn(x1, y1, x2, y2, img_w, img_h, clip=clip)
        return cls(class_id=class_id, x_center=xc, y_center=yc, width=wn, height=hn)

    @classmethod
    def from_xywh(
        cls,
        class_id: int,
        x: float,
        y: float,
        w: float,
        h: float,
        img_w: int,
        img_h: int,
        *,
        clip: bool = True,
    ) -> BBox:
        xc, yc, wn, hn = xywh_to_yolo_xywhn(x, y, w, h, img_w, img_h, clip=clip)
        return cls(class_id=class_id, x_center=xc, y_center=yc, width=wn, height=hn)


class ImageRecord(BaseModel):
    """Canonical per-image record stored in unified Parquet manifests."""

    image_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    modality: Modality
    split: SplitName
    group_id: str = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    boxes: list[BBox] = Field(default_factory=list)
    num_drones: int = 0
    num_birds: int = 0
    min_bbox_area_ratio: float = 0.0
    size_bucket: SizeBucket = "background"
    sequence_id: str | None = None
    frame_index: int | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("path")
    @classmethod
    def _strip_path(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def _sync_box_summary(self) -> ImageRecord:
        self.num_drones = sum(1 for b in self.boxes if b.class_id == 0)
        self.num_birds = sum(1 for b in self.boxes if b.class_id == 1)
        if self.boxes:
            self.min_bbox_area_ratio = min(b.area_ratio for b in self.boxes)
            self.size_bucket = assign_size_bucket(self.min_bbox_area_ratio)
        else:
            self.min_bbox_area_ratio = 0.0
            self.size_bucket = "background"
        return self


class TrackingSequenceRecord(BaseModel):
    """Manifest record for isolated tracking/evaluation video sequences."""

    sequence_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    modality: Modality
    split: SplitName = "test"
    root_dir: str = Field(min_length=1)
    num_frames: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    gt_path: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


def records_to_dataframe(records: Sequence[ImageRecord]) -> pd.DataFrame:
    """Convert ImageRecord list to a normalized Parquet-ready DataFrame."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        rows.append(
            {
                "image_id": rec.image_id,
                "path": rec.path,
                "source_dataset": rec.source_dataset,
                "modality": rec.modality,
                "split": rec.split,
                "group_id": rec.group_id,
                "width": int(rec.width),
                "height": int(rec.height),
                "num_drones": int(rec.num_drones),
                "num_birds": int(rec.num_birds),
                "min_bbox_area_ratio": float(rec.min_bbox_area_ratio),
                "size_bucket": rec.size_bucket,
                "sequence_id": rec.sequence_id,
                "frame_index": rec.frame_index,
                "boxes_json": json.dumps([b.model_dump() for b in rec.boxes]),
                "attributes_json": json.dumps(rec.attributes),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                *REQUIRED_MANIFEST_COLUMNS,
                "sequence_id",
                "frame_index",
                "attributes_json",
            ]
        )
    return pd.DataFrame(rows)


def dataframe_to_records(df: pd.DataFrame) -> list[ImageRecord]:
    """Reconstruct validated ImageRecord instances from a manifest DataFrame."""
    validate_manifest_df(df)
    records: list[ImageRecord] = []
    for row in df.to_dict(orient="records"):
        raw_boxes = json.loads(row["boxes_json"]) if row.get("boxes_json") else []
        boxes = [BBox(**b) for b in raw_boxes]
        attrs_raw = row.get("attributes_json")
        attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) and attrs_raw else {}
        seq_id = row.get("sequence_id")
        if pd.isna(seq_id):
            seq_id = None
        frame_idx = row.get("frame_index")
        frame_index = None if frame_idx is None or pd.isna(frame_idx) else int(frame_idx)
        records.append(
            ImageRecord(
                image_id=str(row["image_id"]),
                path=str(row["path"]),
                source_dataset=str(row["source_dataset"]),
                modality=row["modality"],
                split=row["split"],
                group_id=str(row["group_id"]),
                width=int(row["width"]),
                height=int(row["height"]),
                boxes=boxes,
                sequence_id=seq_id,
                frame_index=frame_index,
                attributes=attrs,
            )
        )
    return records


def validate_manifest_df(df: pd.DataFrame) -> None:
    """Validate required columns, allowed categorical values, and numeric invariants."""
    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Manifest DataFrame missing required columns: {missing}")

    if df.empty:
        return

    for col in ("image_id", "path", "source_dataset", "modality", "split", "group_id", "size_bucket"):
        if df[col].isna().any():
            raise ValueError(f"Manifest column {col!r} contains null values.")

    bad_modalities = set(df["modality"].unique()) - {"rgb", "ir"}
    if bad_modalities:
        raise ValueError(f"Invalid modality values: {sorted(bad_modalities)}")

    bad_splits = set(df["split"].unique()) - {"train", "val", "test"}
    if bad_splits:
        raise ValueError(f"Invalid split values: {sorted(bad_splits)}")

    bad_buckets = set(df["size_bucket"].unique()) - {"tiny", "small", "medium", "background"}
    if bad_buckets:
        raise ValueError(f"Invalid size_bucket values: {sorted(bad_buckets)}")

    if (df["width"] <= 0).any() or (df["height"] <= 0).any():
        raise ValueError("Image width and height must be strictly positive.")
    if (df["num_drones"] < 0).any() or (df["num_birds"] < 0).any():
        raise ValueError("Class counts cannot be negative.")


def save_manifest(records_or_df: Sequence[ImageRecord] | pd.DataFrame, output_path: Path) -> Path:
    """Validate and save an ImageRecord manifest to Parquet."""
    df = (
        records_or_df.copy()
        if isinstance(records_or_df, pd.DataFrame)
        else records_to_dataframe(records_or_df)
    )
    validate_manifest_df(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load and validate an image manifest Parquet file."""
    df = pd.read_parquet(manifest_path)
    validate_manifest_df(df)
    return df


def save_tracking_manifest(
    sequences: Sequence[TrackingSequenceRecord], output_path: Path
) -> Path:
    """Save isolated tracking sequence manifest to Parquet."""
    rows = [
        {
            "sequence_id": seq.sequence_id,
            "source_dataset": seq.source_dataset,
            "modality": seq.modality,
            "split": seq.split,
            "root_dir": seq.root_dir,
            "num_frames": int(seq.num_frames),
            "width": int(seq.width),
            "height": int(seq.height),
            "gt_path": seq.gt_path,
            "attributes_json": json.dumps(seq.attributes),
        }
        for seq in sequences
    ]
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path
