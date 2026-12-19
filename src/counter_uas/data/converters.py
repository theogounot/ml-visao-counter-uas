"""Dataset converters for DUT Anti-UAV, Mendeley Drone-vs-Bird, Det-Fly, and Anti-UAV."""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from counter_uas.data.schema import (
    BBox,
    ImageRecord,
    Modality,
    SplitName,
    TrackingSequenceRecord,
    map_class_name,
    normalize_split_name,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _get_image_size(image_path: Path) -> tuple[int, int]:
    """Read (width, height) from image header without decoding full pixels."""
    with Image.open(image_path) as img:
        w, h = img.size
    return int(w), int(h)


def _natural_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.stem)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _parse_voc_xml(
    xml_path: Path,
    img_w: int | None = None,
    img_h: int | None = None,
    default_class_id: int | None = None,
) -> tuple[list[BBox], int, int]:
    """Parse Pascal VOC XML annotations into unified BBox objects."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    w = img_w or 0
    h = img_h or 0
    if size_node is not None:
        w_text = size_node.findtext("width")
        h_text = size_node.findtext("height")
        if (w <= 0) and w_text and int(float(w_text)) > 0:
            w = int(float(w_text))
        if (h <= 0) and h_text and int(float(h_text)) > 0:
            h = int(float(h_text))
    if w <= 0 or h <= 0:
        raise ValueError(f"Could not determine image size for {xml_path}")

    boxes: list[BBox] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        cls_id = map_class_name(raw_name)
        if cls_id is None:
            cls_id = default_class_id
        if cls_id is None:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        try:
            boxes.append(BBox.from_xyxy(cls_id, xmin, ymin, xmax, ymax, w, h, clip=True))
        except ValueError:
            continue
    return boxes, w, h


def _parse_yolo_txt(
    txt_path: Path,
    class_map: dict[int, int],
    *,
    forced_class_id: int | None = None,
) -> list[BBox]:
    """Parse YOLO bbox (5 fields) or segmentation polygon (>5 fields) .txt labels."""
    if not txt_path.exists():
        return []
    boxes: list[BBox] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        raw_cls = int(float(parts[0]))
        if forced_class_id is not None:
            cls_id = forced_class_id
        elif raw_cls in class_map:
            cls_id = class_map[raw_cls]
        else:
            continue

        if len(parts) == 5:
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            coords = [max(0.0, min(1.0, float(v))) for v in parts[1:]]
            xs = coords[0::2]
            ys = coords[1::2]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            bw = xmax - xmin
            bh = ymax - ymin
            xc = (xmin + xmax) / 2.0
            yc = (ymin + ymax) / 2.0
        else:
            continue

        if bw <= 0.0 or bh <= 0.0:
            continue
        boxes.append(
            BBox(
                class_id=cls_id,
                x_center=max(0.0, min(1.0, xc)),
                y_center=max(0.0, min(1.0, yc)),
                width=min(1.0, bw),
                height=min(1.0, bh),
            )
        )
    return boxes


def _assign_group_splits(
    group_ids: list[str],
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, SplitName]:
    """Deterministically assign unique group_ids to train/val/test without leakage."""
    unique_groups = sorted(set(group_ids))
    if not unique_groups:
        return {}
    if len(unique_groups) == 1:
        return {unique_groups[0]: "train"}
    if len(unique_groups) == 2:
        return {unique_groups[0]: "train", unique_groups[1]: "val"}

    train_r, val_r, test_r = split_ratios
    total = train_r + val_r + test_r
    train_r, val_r, test_r = train_r / total, val_r / total, test_r / total

    arr = np.arange(len(unique_groups))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_r + test_r), random_state=seed)
    train_idx, temp_idx = next(gss1.split(arr, groups=unique_groups))

    mapping: dict[str, SplitName] = {}
    for i in train_idx:
        mapping[unique_groups[i]] = "train"

    if len(temp_idx) == 1:
        mapping[unique_groups[temp_idx[0]]] = "val"
    else:
        val_frac_of_temp = val_r / (val_r + test_r)
        temp_groups = [unique_groups[i] for i in temp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_frac_of_temp), random_state=seed + 1)
        val_rel, test_rel = next(gss2.split(np.arange(len(temp_idx)), groups=temp_groups))
        for i in val_rel:
            mapping[temp_groups[i]] = "val"
        for i in test_rel:
            mapping[temp_groups[i]] = "test"
    return mapping


def _find_subdir_case_insensitive(parent: Path, candidates: tuple[str, ...]) -> Path | None:
    if not parent.exists():
        return None
    by_lower = {p.name.lower(): p for p in parent.iterdir() if p.is_dir()}
    for name in candidates:
        match = by_lower.get(name.lower())
        if match is not None:
            return match
    return None


def _collect_images_in_dir(directory: Path) -> list[Path]:
    return sorted((p for p in directory.rglob("*") if _is_image_file(p)), key=_natural_sort_key)


def convert_dut_anti_uav(
    root_dir: Path,
    *,
    tracking_manifest_out: Path | None = None,
) -> tuple[list[ImageRecord], list[TrackingSequenceRecord]]:
    """Convert DUT Anti-UAV detection splits and isolate the 20 tracking sequences."""
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"DUT Anti-UAV directory not found: {root_dir}")

    # Locate detection root
    det_root = _find_subdir_case_insensitive(root_dir, ("detection", "dut-anti-uav-detection"))
    if det_root is None:
        nested = _find_subdir_case_insensitive(root_dir, ("dut-anti-uav", "dut_anti_uav"))
        if nested is not None:
            det_root = _find_subdir_case_insensitive(nested, ("detection",)) or nested
        else:
            det_root = root_dir

    records: list[ImageRecord] = []
    det_train_paths: set[Path] = set()

    for split_dir in sorted(p for p in det_root.iterdir() if p.is_dir()):
        try:
            split = normalize_split_name(split_dir.name)
        except ValueError:
            continue

        img_dir = _find_subdir_case_insensitive(split_dir, ("img", "images", "jpegimages")) or split_dir
        xml_dir = _find_subdir_case_insensitive(split_dir, ("xml", "annotations", "ann"))
        lbl_dir = _find_subdir_case_insensitive(split_dir, ("labels", "label"))

        for img_path in _collect_images_in_dir(img_dir):
            w, h = _get_image_size(img_path)
            boxes: list[BBox] = []
            xml_candidate = (
                (xml_dir / f"{img_path.stem}.xml") if xml_dir else img_path.with_suffix(".xml")
            )
            txt_candidate = (
                (lbl_dir / f"{img_path.stem}.txt") if lbl_dir else img_path.with_suffix(".txt")
            )
            if xml_candidate.exists():
                boxes, w, h = _parse_voc_xml(xml_candidate, img_w=w, img_h=h, default_class_id=0)
            elif txt_candidate.exists():
                boxes = _parse_yolo_txt(txt_candidate, {0: 0})

            img_id = f"dut_{split}_{img_path.stem}"
            resolved = img_path.resolve()
            if split == "train":
                det_train_paths.add(resolved)
            records.append(
                ImageRecord(
                    image_id=img_id,
                    path=str(resolved),
                    source_dataset="dut_anti_uav",
                    modality="rgb",
                    split=split,
                    group_id=f"dut_{split}_{img_path.stem}",
                    width=w,
                    height=h,
                    boxes=boxes,
                )
            )

    # Locate isolated tracking sequences
    trk_root = _find_subdir_case_insensitive(root_dir, ("tracking", "dut-anti-uav-tracking", "sequences"))
    if trk_root is None:
        nested = _find_subdir_case_insensitive(root_dir, ("dut-anti-uav", "dut_anti_uav"))
        if nested is not None:
            trk_root = _find_subdir_case_insensitive(nested, ("tracking", "sequences"))

    tracking_sequences: list[TrackingSequenceRecord] = []
    if trk_root is not None and trk_root.exists():
        # Support Tracking/Anti-UAV-Tracking-V0/video01..20 + Anti-UAV-Tracking-V0GT/video01_gt.txt
        seq_parent = (
            _find_subdir_case_insensitive(
                trk_root, ("anti-uav-tracking-v0", "test", "sequences")
            )
            or trk_root
        )
        gt_root = _find_subdir_case_insensitive(trk_root, ("anti-uav-tracking-v0gt", "gt"))
        for seq_dir in sorted(p for p in seq_parent.iterdir() if p.is_dir()):
            if seq_dir.name.lower() in {"anti-uav-tracking-v0gt", "gt"}:
                continue
            img_sub = _find_subdir_case_insensitive(seq_dir, ("img", "images", "jpegimages")) or seq_dir
            frames = _collect_images_in_dir(img_sub)
            if not frames:
                continue
            for frame in frames:
                if frame.resolve() in det_train_paths:
                    raise RuntimeError(
                        f"Tracking frame {frame} overlaps with DUT detection train split!"
                    )
            w, h = _get_image_size(frames[0])
            gt_path: Path | None = None
            gt_candidates = [
                *(
                    [gt_root / f"{seq_dir.name}_gt.txt", gt_root / f"{seq_dir.name}.txt"]
                    if gt_root is not None
                    else []
                ),
                seq_dir / f"{seq_dir.name}_gt.txt",
                seq_dir / f"{seq_dir.name}_gt_first.txt",
                seq_dir / "groundtruth_rect.txt",
                seq_dir / "gt.txt",
                seq_dir / f"{seq_dir.name}.txt",
                seq_dir / "annotations.json",
            ]
            for cand in gt_candidates:
                if cand.exists():
                    gt_path = cand.resolve()
                    break
            tracking_sequences.append(
                TrackingSequenceRecord(
                    sequence_id=f"dut_trk_{seq_dir.name}",
                    source_dataset="dut_anti_uav_tracking",
                    modality="rgb",
                    split="test",
                    root_dir=str(seq_dir.resolve()),
                    num_frames=len(frames),
                    width=w,
                    height=h,
                    gt_path=str(gt_path) if gt_path else None,
                )
            )

    if tracking_manifest_out is not None and tracking_sequences:
        from counter_uas.data.schema import save_tracking_manifest

        save_tracking_manifest(tracking_sequences, tracking_manifest_out)

    return records, tracking_sequences


def _resolve_mendeley_class_map(root_dir: Path, strict_yaml: bool = True) -> dict[int, int]:
    """Read data.yaml / classes.txt to guarantee 0=drone and 1=bird mapping."""
    yaml_candidates = [
        p
        for name in ("data.yaml", "dataset.yaml")
        for p in [root_dir / name, *root_dir.glob(f"*/{name}")]
        if p.exists()
    ]
    if yaml_candidates:
        with yaml_candidates[0].open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        names = cfg.get("names")
        mapping: dict[int, int] = {}
        if isinstance(names, list):
            for idx, raw_name in enumerate(names):
                unified = map_class_name(str(raw_name))
                if unified is not None:
                    mapping[idx] = unified
        elif isinstance(names, dict):
            for k, raw_name in names.items():
                unified = map_class_name(str(raw_name))
                if unified is not None:
                    mapping[int(k)] = unified
        if mapping:
            return mapping

    for txt_name in ("classes.txt", "obj.names"):
        for cand in [root_dir / txt_name, *root_dir.glob(f"*/{txt_name}")]:
            if cand.exists():
                lines = [ln.strip() for ln in cand.read_text(encoding="utf-8").splitlines() if ln.strip()]
                mapping = {}
                for idx, raw_name in enumerate(lines):
                    unified = map_class_name(raw_name)
                    if unified is not None:
                        mapping[idx] = unified
                if mapping:
                    return mapping

    if strict_yaml:
        raise ValueError(
            f"Could not verify Mendeley class indices in {root_dir}: missing data.yaml/classes.txt."
        )
    return {0: 0, 1: 1}


def _infer_mendeley_class_from_filename(stem: str) -> int | None:
    """Infer true class from Mendeley filename prefix (BTR/BV/BT=bird, DTR/DV/DT=drone)."""
    upper = stem.upper()
    if upper.startswith(("BTR", "BV", "BT", "BIRD")):
        return 1
    if upper.startswith(("DTR", "DV", "DT", "DRONE")):
        return 0
    return None


def convert_mendeley_drone_bird(
    root_dir: Path,
    *,
    strict_yaml: bool = True,
) -> list[ImageRecord]:
    """Convert Mendeley Drone-vs-Bird dataset with verified 0=drone, 1=bird mapping."""
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Mendeley dataset directory not found: {root_dir}")

    class_map = _resolve_mendeley_class_map(root_dir, strict_yaml=strict_yaml)

    # Descend into Dataset/ (or nested split container) whenever root_dir has no direct split/images dirs
    split_or_img_names = ("train", "val", "valid", "test", "images", "img")
    if _find_subdir_case_insensitive(root_dir, split_or_img_names) is None:
        dataset_sub = _find_subdir_case_insensitive(root_dir, ("dataset",))
        if (
            dataset_sub is not None
            and _find_subdir_case_insensitive(dataset_sub, split_or_img_names) is not None
        ):
            root_dir = dataset_sub
        else:
            for sub in sorted(
                p for p in root_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
            ):
                if _find_subdir_case_insensitive(sub, split_or_img_names) is not None:
                    root_dir = sub
                    break

    records: list[ImageRecord] = []

    # Layout A: <root>/<split>/images & labels
    split_pairs: list[tuple[SplitName, Path, Path]] = []
    for child in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        try:
            split = normalize_split_name(child.name)
        except ValueError:
            continue
        img_dir = _find_subdir_case_insensitive(child, ("images", "img")) or child
        lbl_dir = _find_subdir_case_insensitive(child, ("labels", "label")) or child
        split_pairs.append((split, img_dir, lbl_dir))

    # Layout B: <root>/images/<split> & <root>/labels/<split>
    if not split_pairs:
        imgs_root = _find_subdir_case_insensitive(root_dir, ("images", "img"))
        lbls_root = _find_subdir_case_insensitive(root_dir, ("labels", "label"))
        if imgs_root is not None:
            for child in sorted(p for p in imgs_root.iterdir() if p.is_dir()):
                try:
                    split = normalize_split_name(child.name)
                except ValueError:
                    continue
                lbl_split = (
                    _find_subdir_case_insensitive(lbls_root, (child.name, split))
                    if lbls_root
                    else None
                )
                split_pairs.append((split, child, lbl_split or child))

    seen_ids: dict[str, int] = defaultdict(int)
    for split, img_dir, lbl_dir in split_pairs:
        for img_path in _collect_images_in_dir(img_dir):
            w, h = _get_image_size(img_path)
            rel_txt = img_path.relative_to(img_dir).with_suffix(".txt")
            txt_path = lbl_dir / rel_txt
            if not txt_path.exists():
                txt_path = lbl_dir / f"{img_path.stem}.txt"
            forced_cls = _infer_mendeley_class_from_filename(img_path.stem)
            boxes = _parse_yolo_txt(txt_path, class_map, forced_class_id=forced_cls)

            base_id = f"mendeley_{split}_{img_path.stem}"
            seen_ids[base_id] += 1
            image_id = base_id if seen_ids[base_id] == 1 else f"{base_id}_{seen_ids[base_id]}"
            records.append(
                ImageRecord(
                    image_id=image_id,
                    path=str(img_path.resolve()),
                    source_dataset="mendeley",
                    modality="rgb",
                    split=split,
                    group_id=image_id,
                    width=w,
                    height=h,
                    boxes=boxes,
                )
            )
    return records


def _extract_det_fly_group(img_path: Path, root_dir: Path, block_size: int = 50) -> tuple[str, str]:
    """Extract sequence/scene group_id and scenario label from Det-Fly path."""
    rel = img_path.relative_to(root_dir)
    scenario = "unknown"
    for part in rel.parts[:-1]:
        low = part.lower()
        if low in {"sky", "urban", "field", "mountain"}:
            scenario = low
            break

    stem = img_path.stem
    tokens = re.split(r"[_-]+", stem)
    if len(tokens) >= 2 and tokens[-1].isdigit():
        seq_prefix = "_".join(tokens[:-1])
    elif stem.isdigit():
        # Contiguous numeric frames in Det-Fly (e.g. JPEGImages/010/0104048.jpg)
        parent_tag = img_path.parent.name if img_path.parent != root_dir else "root"
        seq_prefix = f"{parent_tag}_blk{int(stem) // max(1, block_size):05d}"
    else:
        seq_prefix = stem
    group_id = f"det_fly_{scenario}_{seq_prefix}"
    return group_id, scenario


def _find_det_fly_annotation(
    img_path: Path,
    root_dir: Path,
    ann_roots: list[Path],
    rel_xml_index: dict[str, Path],
    stem_xml_index: dict[str, Path],
    txt_index: dict[str, Path],
) -> tuple[Path | None, str]:
    """Pair Det-Fly image with its annotation by relative path/stem (ignoring XML <filename>)."""
    same_dir_xml = img_path.with_suffix(".xml")
    if same_dir_xml.exists():
        return same_dir_xml, "xml"

    rel = img_path.relative_to(root_dir)
    sub_rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    for ann_root in ann_roots:
        cand = ann_root / sub_rel.with_suffix(".xml")
        if cand.exists():
            return cand, "xml"

    rel_key = f"{img_path.parent.name}/{img_path.stem}"
    if rel_key in rel_xml_index:
        return rel_xml_index[rel_key], "xml"
    if img_path.stem in stem_xml_index:
        return stem_xml_index[img_path.stem], "xml"

    same_dir_txt = img_path.with_suffix(".txt")
    if same_dir_txt.exists():
        return same_dir_txt, "txt"
    if img_path.stem in txt_index:
        return txt_index[img_path.stem], "txt"
    return None, "none"


def convert_det_fly(
    root_dir: Path,
    *,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[ImageRecord]:
    """Convert Det-Fly 4K dataset preserving native resolution and sequence groups."""
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Det-Fly directory not found: {root_dir}")

    # Collect images and locate matching XML or YOLO annotations
    all_images = _collect_images_in_dir(root_dir)
    if not all_images:
        return []

    ann_roots = [
        p
        for p in root_dir.iterdir()
        if p.is_dir() and p.name.lower() in {"annotations", "xml", "ann"}
    ]
    all_xmls = list(root_dir.rglob("*.xml"))
    rel_xml_index: dict[str, Path] = {f"{p.parent.name}/{p.stem}": p for p in all_xmls}
    stem_xml_index: dict[str, Path] = {p.stem: p for p in all_xmls}
    txt_index: dict[str, Path] = {
        p.stem: p
        for p in root_dir.rglob("*.txt")
        if p.name.lower() not in {"classes.txt", "train.txt", "val.txt", "test.txt", "readme.txt"}
    }

    # Check if explicit train/val/test split folders exist
    explicit_splits: list[SplitName | None] = []
    group_ids: list[str] = []
    scenarios: list[str] = []

    for img_path in all_images:
        rel_parts = [part.lower() for part in img_path.relative_to(root_dir).parts[:-1]]
        detected_split: SplitName | None = None
        for part in rel_parts:
            if part in {"train", "val", "valid", "test"}:
                detected_split = normalize_split_name(part)
                break
        explicit_splits.append(detected_split)
        gid, scenario = _extract_det_fly_group(img_path, root_dir)
        group_ids.append(gid)
        scenarios.append(scenario)

    if all(s is not None for s in explicit_splits):
        split_lookup = None
    else:
        split_lookup = _assign_group_splits(group_ids, split_ratios=split_ratios, seed=seed)

    records: list[ImageRecord] = []
    for idx, img_path in enumerate(all_images):
        w, h = _get_image_size(img_path)
        boxes: list[BBox] = []
        ann_path, ann_kind = _find_det_fly_annotation(
            img_path, root_dir, ann_roots, rel_xml_index, stem_xml_index, txt_index
        )
        if ann_path is not None and ann_kind == "xml":
            boxes, w, h = _parse_voc_xml(ann_path, img_w=w, img_h=h, default_class_id=0)
        elif ann_path is not None and ann_kind == "txt":
            boxes = _parse_yolo_txt(ann_path, {0: 0})

        gid = group_ids[idx]
        split = explicit_splits[idx] or split_lookup[gid]  # type: ignore[index]
        records.append(
            ImageRecord(
                image_id=f"det_fly_{idx:06d}_{img_path.stem}",
                path=str(img_path.resolve()),
                source_dataset="det_fly",
                modality="rgb",
                split=split,
                group_id=gid,
                width=w,
                height=h,
                boxes=boxes,
                sequence_id=gid,
                attributes={"scenario": scenarios[idx]},
            )
        )
    return records


def _load_anti_uav_json(json_path: Path) -> tuple[list[int], list[list[float]], dict[str, Any]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    exist = [int(x) for x in data.get("exist", [])]
    gt_rect = data.get("gt_rect", [])
    attrs = {k: v for k, v in data.items() if k not in {"exist", "gt_rect"}}
    return exist, gt_rect, attrs


def _find_anti_uav_modality_source(
    seq_dir: Path, modality: Modality
) -> tuple[list[Path] | Path | None, Path | None]:
    """Locate frame directory or video file + matching label JSON inside an Anti-UAV sequence."""
    if modality == "rgb":
        dir_names = ("visible", "rgb")
        json_names = ("visible.json", "rgb.json", "rgb_label.json", "label.json")
        video_names = ("visible.mp4", "visible.avi", "rgb.mp4")
    else:
        dir_names = ("infrared", "ir")
        json_names = ("infrared.json", "ir.json", "ir_label.json", "label.json")
        video_names = ("infrared.mp4", "infrared.avi", "ir.mp4")

    # Find label JSON (case-insensitive)
    by_lower_files = {p.name.lower(): p for p in seq_dir.iterdir() if p.is_file()}
    json_path: Path | None = None
    for jname in json_names:
        if jname in by_lower_files:
            json_path = by_lower_files[jname]
            break

    frame_dir = _find_subdir_case_insensitive(seq_dir, dir_names)
    if frame_dir is not None:
        frames = _collect_images_in_dir(frame_dir)
        if frames:
            return frames, json_path

    # Flat Anti-UAV410 sequence: frames directly inside seq_dir + IR_label.json
    if modality == "ir":
        direct_frames = sorted((p for p in seq_dir.iterdir() if _is_image_file(p)), key=_natural_sort_key)
        if direct_frames:
            return direct_frames, json_path

    for vname in video_names:
        if vname in by_lower_files:
            return by_lower_files[vname], json_path

    return None, json_path


def _extract_selected_video_frames(
    video_path: Path,
    frame_indices: list[int],
    out_dir: Path,
) -> dict[int, Path]:
    """Decode and save requested frame indices from a video file in a single sequential pass."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, Path] = {}
    missing_set: set[int] = set()
    for idx in frame_indices:
        candidate = out_dir / f"frame_{idx:06d}.jpg"
        if candidate.exists():
            result[idx] = candidate
        else:
            missing_set.add(idx)

    if not missing_set:
        return result

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open Anti-UAV video: {video_path}")
    max_target = max(missing_set)
    try:
        frame_idx = 0
        while frame_idx <= max_target:
            if not cap.grab():
                break
            if frame_idx in missing_set:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    out_path = out_dir / f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), frame)
                    result[frame_idx] = out_path
            frame_idx += 1
    finally:
        cap.release()
    return result


def _load_anti_uav_label_new(root_dir: Path) -> dict[str, Any]:
    """Load optional per-sequence attribute metadata from label_new/{train,val,test}.json."""
    label_dir = _find_subdir_case_insensitive(root_dir, ("label_new",))
    if label_dir is None:
        return {}
    seq_attrs_map: dict[str, Any] = {}
    for json_file in sorted(label_dir.glob("*.json")):
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            for seq_key, val in payload.items():
                seq_attrs_map[str(seq_key)] = val
    return seq_attrs_map


def _process_anti_uav_sequence(
    split: SplitName,
    seq_dir: Path,
    *,
    root_dir: Path,
    train_frame_stride: int,
    val_test_frame_stride: int,
    hard_negative_absent_ratio: float,
    modalities: tuple[Modality, ...],
    extracted_frames_dir: Path | None,
    label_new_attrs: dict[str, Any],
    seed: int,
) -> list[ImageRecord]:
    video_id = seq_dir.name
    group_id = f"anti_uav_{video_id}"
    stride = max(1, train_frame_stride if split == "train" else val_test_frame_stride)
    rng = np.random.default_rng(seed + (abs(hash(video_id)) % 100_000))
    seq_records: list[ImageRecord] = []

    for modality in modalities:
        source, json_path = _find_anti_uav_modality_source(seq_dir, modality)
        if source is None or json_path is None or not json_path.exists():
            continue

        exist, gt_rect, seq_attrs = _load_anti_uav_json(json_path)
        if not exist:
            continue
        if video_id in label_new_attrs:
            seq_attrs = {**seq_attrs, "challenge_attrs": label_new_attrs[video_id]}

        visible_indices = [
            i
            for i in range(0, len(exist), stride)
            if exist[i] == 1
            and i < len(gt_rect)
            and isinstance(gt_rect[i], list)
            and len(gt_rect[i]) == 4
            and gt_rect[i][2] > 0
            and gt_rect[i][3] > 0
        ]
        absent_indices = [i for i, flag in enumerate(exist) if flag == 0]
        num_hard_neg = int(round(len(visible_indices) * hard_negative_absent_ratio))
        if absent_indices and num_hard_neg > 0:
            chosen_absent = sorted(
                rng.choice(
                    absent_indices,
                    size=min(num_hard_neg, len(absent_indices)),
                    replace=False,
                ).tolist()
            )
        else:
            chosen_absent = []

        selected_indices = sorted(set(visible_indices) | set(chosen_absent))
        if not selected_indices:
            continue

        if isinstance(source, list):
            frame_paths = {idx: source[idx] for idx in selected_indices if 0 <= idx < len(source)}
        else:
            target_extract = (
                (extracted_frames_dir / split / video_id / modality)
                if extracted_frames_dir is not None
                else (root_dir / "_extracted_frames" / split / video_id / modality)
            )
            frame_paths = _extract_selected_video_frames(source, selected_indices, target_extract)

        if not frame_paths:
            continue
        first_path = next(iter(frame_paths.values()))
        w, h = _get_image_size(first_path)

        visible_set = set(visible_indices)
        for idx in selected_indices:
            img_path = frame_paths.get(idx)
            if img_path is None:
                continue
            boxes: list[BBox] = []
            if idx in visible_set:
                x, y, bw, bh = (float(v) for v in gt_rect[idx])
                try:
                    boxes.append(BBox.from_xywh(0, x, y, bw, bh, w, h, clip=True))
                except ValueError:
                    continue
            seq_records.append(
                ImageRecord(
                    image_id=f"anti_uav_{modality}_{video_id}_{idx:06d}",
                    path=str(img_path.resolve()),
                    source_dataset="anti_uav",
                    modality=modality,
                    split=split,
                    group_id=group_id,
                    width=w,
                    height=h,
                    boxes=boxes,
                    sequence_id=video_id,
                    frame_index=idx,
                    attributes=seq_attrs,
                )
            )
    return seq_records


def convert_anti_uav(
    root_dir: Path,
    *,
    train_frame_stride: int = 12,
    val_test_frame_stride: int = 1,
    hard_negative_absent_ratio: float = 0.08,
    modalities: tuple[Modality, ...] = ("rgb", "ir"),
    extracted_frames_dir: Path | None = None,
    num_workers: int | None = None,
    seed: int = 42,
) -> list[ImageRecord]:
    """Convert Anti-UAV paired RGB/IR sequences with video-level split integrity."""
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Anti-UAV directory not found: {root_dir}")

    ignored_dirs = {"label_new", "annotations", "_extracted_frames", "cache"}
    seq_entries: list[tuple[SplitName | None, Path]] = []
    for child in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        if child.name.startswith(".") or child.name.lower() in ignored_dirs:
            continue
        try:
            split = normalize_split_name(child.name)
            for seq_dir in sorted(p for p in child.iterdir() if p.is_dir()):
                if not seq_dir.name.startswith("."):
                    seq_entries.append((split, seq_dir))
        except ValueError:
            seq_entries.append((None, child))

    if any(s is None for s, _ in seq_entries):
        seq_groups = [f"anti_uav_{seq_dir.name}" for _, seq_dir in seq_entries]
        split_map = _assign_group_splits(seq_groups, seed=seed)
    else:
        split_map = {}

    label_new_attrs = _load_anti_uav_label_new(root_dir)
    tasks = [
        (maybe_split or split_map[f"anti_uav_{seq_dir.name}"], seq_dir)
        for maybe_split, seq_dir in seq_entries
    ]
    workers = num_workers if num_workers is not None else min(8, os.cpu_count() or 4)

    def _run_one(item: tuple[SplitName, Path]) -> list[ImageRecord]:
        sp, sdir = item
        return _process_anti_uav_sequence(
            sp,
            sdir,
            root_dir=root_dir,
            train_frame_stride=train_frame_stride,
            val_test_frame_stride=val_test_frame_stride,
            hard_negative_absent_ratio=hard_negative_absent_ratio,
            modalities=modalities,
            extracted_frames_dir=extracted_frames_dir,
            label_new_attrs=label_new_attrs,
            seed=seed,
        )

    records: list[ImageRecord] = []
    if workers <= 1 or len(tasks) <= 1:
        for item in tasks:
            records.extend(_run_one(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(_run_one, tasks):
                records.extend(chunk)
    return records
