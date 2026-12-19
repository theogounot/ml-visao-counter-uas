"""Unit tests for Exp 4 (Drone vs. Bird / DUT FAR) and Exp 5 (RGB vs. IR / Anti-UAV attributes)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from counter_uas.data.schema import (
    BBox,
    ImageRecord,
    TrackingSequenceRecord,
    save_manifest,
    save_tracking_manifest,
)
from counter_uas.detection.evaluator import DetectionSample
from counter_uas.detection.multimodal_eval import (
    build_exp4_ablation_datasets,
    compute_anti_uav_attribute_metrics,
    evaluate_samples_video_far,
    load_anti_uav_attributes,
    load_dut_tracking_sequences,
    parse_dut_tracking_gt,
    plot_exp4_drone_vs_bird,
    plot_exp5_rgb_vs_ir,
    prepare_rgb_drone_only_records,
    prepare_rgb_mendeley_raw_records,
)


def _make_dummy_image(path: Path, width: int = 100, height: int = 100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color=(20, 40, 60)).save(path)
    return path


def _sample(
    image_id: str,
    width: int,
    height: int,
    gt_boxes: list[list[float]],
    gt_labels: list[int],
    pred_boxes: list[list[float]],
    pred_scores: list[float],
    pred_labels: list[int],
) -> DetectionSample:
    return DetectionSample(
        image_id=image_id,
        width=width,
        height=height,
        gt_boxes=np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4),
        gt_labels=np.asarray(gt_labels, dtype=np.int64).reshape(-1),
        pred_boxes=np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4),
        pred_scores=np.asarray(pred_scores, dtype=np.float64).reshape(-1),
        pred_labels=np.asarray(pred_labels, dtype=np.int64).reshape(-1),
    )


def test_exp4_ablation_dataset_builders_symlink_and_filter(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    manifests_dir = tmp_path / "manifests"
    processed_dir = tmp_path / "processed"

    dut_img = _make_dummy_image(raw_dir / "dut.jpg")
    detfly_img = _make_dummy_image(raw_dir / "detfly.jpg")
    anti_rgb_img = _make_dummy_image(raw_dir / "anti_rgb.jpg")
    anti_ir_img = _make_dummy_image(raw_dir / "anti_ir.jpg")
    mend_img = _make_dummy_image(raw_dir / "mendeley.jpg")
    cp_img = _make_dummy_image(raw_dir / "cp.jpg")

    drone_box = BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.1, height=0.1)
    bird_box = BBox(class_id=1, x_center=0.2, y_center=0.2, width=0.1, height=0.1)

    records = [
        ImageRecord(
            image_id="dut_1",
            path=str(dut_img),
            source_dataset="dut_anti_uav",
            modality="rgb",
            split="train",
            group_id="g_dut",
            width=100,
            height=100,
            boxes=[drone_box],
        ),
        ImageRecord(
            image_id="det_1",
            path=str(detfly_img),
            source_dataset="det_fly",
            modality="rgb",
            split="val",
            group_id="g_det",
            width=100,
            height=100,
            boxes=[drone_box],
        ),
        ImageRecord(
            image_id="anti_rgb_1",
            path=str(anti_rgb_img),
            source_dataset="anti_uav",
            modality="rgb",
            split="test",
            group_id="g_anti",
            width=100,
            height=100,
            boxes=[drone_box],
        ),
        ImageRecord(
            image_id="anti_ir_1",
            path=str(anti_ir_img),
            source_dataset="anti_uav",
            modality="ir",
            split="test",
            group_id="g_anti",
            width=100,
            height=100,
            boxes=[drone_box],
        ),
        ImageRecord(
            image_id="mend_1",
            path=str(mend_img),
            source_dataset="mendeley",
            modality="rgb",
            split="train",
            group_id="g_mend",
            width=100,
            height=100,
            boxes=[drone_box, bird_box],
        ),
        ImageRecord(
            image_id="cp_1",
            path=str(cp_img),
            source_dataset="synthetic_copy_paste",
            modality="rgb",
            split="train",
            group_id="g_cp",
            width=100,
            height=100,
            boxes=[bird_box],
        ),
    ]
    save_manifest(records, manifests_dir / "all_clean.parquet")

    drone_only = prepare_rgb_drone_only_records(records)
    assert [r.image_id for r in drone_only] == ["dut_1", "det_1", "anti_rgb_1"]
    assert all(r.num_birds == 0 for r in drone_only)

    mendeley_raw = prepare_rgb_mendeley_raw_records(records)
    assert [r.image_id for r in mendeley_raw] == ["dut_1", "det_1", "anti_rgb_1", "mend_1"]

    built = build_exp4_ablation_datasets(manifests_dir, processed_dir, use_symlinks=True)
    assert set(built.keys()) == {"rgb_drone_only", "rgb_mendeley_raw"}

    drone_cfg = yaml.safe_load(built["rgb_drone_only"].read_text(encoding="utf-8"))
    assert drone_cfg["names"] == {0: "drone"}
    symlinked_dut = processed_dir / "rgb_drone_only" / "images" / "train" / "dut_1.jpg"
    assert symlinked_dut.is_symlink()

    mend_cfg = yaml.safe_load(built["rgb_mendeley_raw"].read_text(encoding="utf-8"))
    assert mend_cfg["names"] == {0: "drone", 1: "bird"}
    assert (processed_dir / "rgb_mendeley_raw" / "images" / "train" / "mend_1.jpg").is_symlink()
    assert not (processed_dir / "rgb_mendeley_raw" / "images" / "train" / "cp_1.jpg").exists()


def test_dut_tracking_gt_parser_and_video_far_per_min(tmp_path: Path) -> None:
    seq_dir = tmp_path / "video01"
    for idx in range(1, 4):
        _make_dummy_image(seq_dir / f"{idx:05d}.jpg", width=1000, height=1000)

    gt_path = tmp_path / "video01_gt.txt"
    # Frame 1: drone present; Frame 2: absent (0 0 0 0); Frame 3: drone present
    gt_path.write_text("100 100 50 50\n0 0 0 0\n200 200 60 60\n", encoding="utf-8")

    parsed = parse_dut_tracking_gt(gt_path, width=1000, height=1000)
    assert len(parsed) == 3
    assert parsed[0].tolist() == [[100.0, 100.0, 150.0, 150.0]]
    assert parsed[1].shape == (0, 4)
    assert parsed[2].tolist() == [[200.0, 200.0, 260.0, 260.0]]

    trk_manifest = tmp_path / "dut_tracking.parquet"
    save_tracking_manifest(
        [
            TrackingSequenceRecord(
                sequence_id="dut_trk_video01",
                source_dataset="dut_anti_uav_tracking",
                modality="rgb",
                split="test",
                root_dir=str(seq_dir),
                num_frames=3,
                width=1000,
                height=1000,
                gt_path=str(gt_path),
            )
        ],
        trk_manifest,
    )
    loaded = load_dut_tracking_sequences(trk_manifest, default_fps=30.0)
    assert len(loaded) == 1
    assert loaded[0]["fps"] == 30.0
    assert len(loaded[0]["frames"]) == 3

    # 1800 frames at 30 FPS = 1.0 minute exact!
    # 10 TP drones, 3 unmatched FP drones, 1 bird FP -> FAR_drone/min = 3.0, FAR_all/min = 4.0
    samples: list[DetectionSample] = []
    for i in range(1800):
        if i < 10:
            samples.append(
                _sample(
                    f"f{i}",
                    1000,
                    1000,
                    gt_boxes=[[100, 100, 150, 150]],
                    gt_labels=[0],
                    pred_boxes=[[100, 100, 150, 150]],
                    pred_scores=[0.9],
                    pred_labels=[0],
                )
            )
        elif i < 13:
            samples.append(
                _sample(
                    f"f{i}",
                    1000,
                    1000,
                    gt_boxes=[],
                    gt_labels=[],
                    pred_boxes=[[500, 500, 550, 550]],
                    pred_scores=[0.7],
                    pred_labels=[0],
                )
            )
        elif i == 13:
            samples.append(
                _sample(
                    f"f{i}",
                    1000,
                    1000,
                    gt_boxes=[],
                    gt_labels=[],
                    pred_boxes=[[600, 600, 650, 650]],
                    pred_scores=[0.7],
                    pred_labels=[1],
                )
            )
        else:
            samples.append(_sample(f"f{i}", 1000, 1000, [], [], [], [], []))

    res = evaluate_samples_video_far([("dut_trk_video01", 30.0, samples)], conf_threshold=0.25)
    assert res["duration_min"] == pytest.approx(1.0)
    assert res["tp_drone"] == 10
    assert res["fp_drone"] == 3
    assert res["fp_bird"] == 1
    assert res["far_drone_per_min"] == pytest.approx(3.0)
    assert res["far_all_per_min"] == pytest.approx(4.0)
    assert res["recall_drone"] == pytest.approx(1.0)


def test_anti_uav_attribute_metrics_and_plots(tmp_path: Path) -> None:
    label_json = tmp_path / "test.json"
    label_json.write_text(
        json.dumps(
            {
                "seq_a": ["TC", "OC", "TC-EASY"],
                "seq_b": ["FM", "LR"],
            }
        ),
        encoding="utf-8",
    )
    seq_attrs = load_anti_uav_attributes(label_json)
    assert seq_attrs["seq_a"] == ["TC", "OC", "TC-EASY"]

    # seq_a: tiny GT (40x40 in 1000x1000 = 0.0016) matched perfectly
    # seq_b: small GT (150x150 in 1000x1000 = 0.0225) missed completely + 1 false bird pred
    samples = [
        _sample(
            "a0",
            1000,
            1000,
            gt_boxes=[[100, 100, 140, 140]],
            gt_labels=[0],
            pred_boxes=[[100, 100, 140, 140]],
            pred_scores=[0.95],
            pred_labels=[0],
        ),
        _sample(
            "b0",
            1000,
            1000,
            gt_boxes=[[300, 300, 450, 450]],
            gt_labels=[0],
            pred_boxes=[[700, 700, 740, 740]],
            pred_scores=[0.80],
            pred_labels=[1],
        ),
    ]
    rows = compute_anti_uav_attribute_metrics(
        samples=samples,
        sample_sequence_ids=["seq_a", "seq_b"],
        seq_attributes=seq_attrs,
        class_names={0: "drone", 1: "bird"},
    )
    by_attr = {r["attribute"]: r for r in rows}

    assert by_attr["ALL"]["num_sequences"] == 2
    assert by_attr["ALL"]["recall"] == pytest.approx(0.5)
    assert by_attr["ALL"]["bird_fp_count"] == 1
    assert by_attr["TC"]["mAP50"] == pytest.approx(1.0)
    assert by_attr["TC"]["AP_tiny"] == pytest.approx(1.0)
    assert by_attr["FM"]["mAP50"] == pytest.approx(0.0)
    assert by_attr["FM"]["recall"] == pytest.approx(0.0)

    # Test plot generators
    exp5_png = tmp_path / "exp5.png"
    summary_rows = [
        {"model": "RGB Zero-Shot", "modality": "ir", "mAP50": 0.25, "mAP50_95": 0.12, "AP_tiny": 0.10},
        {"model": "IR Transfer", "modality": "ir", "mAP50": 0.92, "mAP50_95": 0.62, "AP_tiny": 0.58},
    ]
    attr_plot_rows = [
        {"model": "RGB Zero-Shot", "modality": "ir", "attribute": "ALL", "mAP50": 0.25},
        {"model": "RGB Zero-Shot", "modality": "ir", "attribute": "TC", "mAP50": 0.20},
        {"model": "IR Transfer", "modality": "ir", "attribute": "ALL", "mAP50": 0.92},
        {"model": "IR Transfer", "modality": "ir", "attribute": "TC", "mAP50": 0.90},
    ]
    plot_exp5_rgb_vs_ir(summary_rows, attr_plot_rows, exp5_png)
    assert exp5_png.exists() and exp5_png.stat().st_size > 0

    exp4_png = tmp_path / "exp4.png"
    cm_sample = [[90, 0, 10], [20, 75, 5], [15, 5, 0]]
    plot_exp4_drone_vs_bird(
        [
            {
                "label": "Drone-Only\n(@640)",
                "mendeley_cm": [[90, 0, 10], [80, 0, 20], [30, 0, 0]],
                "dut_trk_far_per_min": 4.2,
                "mendeley_drone_f1": 0.62,
                "mendeley_bird_f1": 0.0,
            },
            {
                "label": "RGB Unified\n(@640)",
                "mendeley_cm": cm_sample,
                "dut_trk_far_per_min": 0.4,
                "mendeley_drone_f1": 0.91,
                "mendeley_bird_f1": 0.89,
            },
        ],
        exp4_png,
    )
    assert exp4_png.exists() and exp4_png.stat().st_size > 0

    # Ensure pandas dataframe round-trip works cleanly
    assert not pd.DataFrame(rows).empty
