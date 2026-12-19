"""Unit tests for stratified detection evaluation and reproducible training wrapper."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from counter_uas.detection import evaluator, trainer
from counter_uas.detection.evaluator import (
    DetectionSample,
    compute_area_ratios,
    compute_confusion_matrix,
    compute_detection_metrics,
    flatten_metrics_row,
    load_yolo_labels,
    plot_confusion_matrix,
    resolve_yolo_split,
    save_evaluation_results,
)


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


def test_compute_area_ratios_and_perfect_stratified_ap() -> None:
    # 1000x1000 image -> area = 1_000_000
    # tiny: 50x50 = 2500 -> 0.0025 (< 1%)
    # small: 150x150 = 22500 -> 0.0225 (1% - 5%)
    # medium: 300x300 = 90000 -> 0.09 (> 5%)
    boxes = np.array([[0, 0, 50, 50], [100, 100, 250, 250], [400, 400, 700, 700]], dtype=np.float64)
    ratios = compute_area_ratios(boxes, width=1000, height=1000)
    assert np.allclose(ratios, [0.0025, 0.0225, 0.09])

    samples = [
        _sample(
            "img1",
            1000,
            1000,
            gt_boxes=boxes.tolist(),
            gt_labels=[0, 1, 0],
            pred_boxes=boxes.tolist(),
            pred_scores=[0.95, 0.90, 0.85],
            pred_labels=[0, 1, 0],
        )
    ]
    metrics = compute_detection_metrics(samples, conf_threshold=0.25, iou_threshold=0.50)

    assert metrics["mAP50"] == pytest.approx(1.0)
    assert metrics["mAP50_95"] == pytest.approx(1.0)
    assert metrics["AP_tiny"] == pytest.approx(1.0)
    assert metrics["AP_small"] == pytest.approx(1.0)
    assert metrics["AP_medium"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["far_per_image"] == pytest.approx(0.0)


def test_stratified_buckets_isolate_false_positives_and_misses() -> None:
    # Image 1000x1000:
    # - 1 tiny drone GT (0.0025) matched accurately
    # - 1 medium drone GT (0.09) missed completely
    # - 1 medium false positive drone prediction (0.09)
    # AP_tiny should still be 1.0! AP_medium should be 0.0! AP_small should be None (0 GT).
    samples = [
        _sample(
            "img_isolated",
            1000,
            1000,
            gt_boxes=[[10, 10, 60, 60], [500, 500, 800, 800]],
            gt_labels=[0, 0],
            pred_boxes=[[10, 10, 60, 60], [100, 100, 400, 400]],
            pred_scores=[0.95, 0.80],
            pred_labels=[0, 0],
        )
    ]
    metrics = compute_detection_metrics(samples, conf_threshold=0.25, iou_threshold=0.50)

    assert metrics["AP_tiny"] == pytest.approx(1.0)
    assert metrics["AP_small"] is None
    assert metrics["AP_medium"] == pytest.approx(0.0)
    assert metrics["stratified"]["tiny"]["total_gt"] == 1
    assert metrics["stratified"]["small"]["total_gt"] == 0
    assert metrics["stratified"]["medium"]["total_gt"] == 1


def test_confusion_matrix_drone_bird_background() -> None:
    # GT: 2 drones, 1 bird
    # Preds:
    # - drone 1 -> predicted drone (TP drone)
    # - drone 2 -> predicted bird (drone confused as bird)
    # - bird 1  -> missed (bird -> background FN)
    # - bg FP   -> predicted drone on empty region (background -> drone FP)
    # - low conf pred (0.10 < 0.25) -> ignored in operating-point confusion matrix
    samples = [
        _sample(
            "cm_img",
            1000,
            1000,
            gt_boxes=[[0, 0, 100, 100], [200, 200, 300, 300], [400, 400, 500, 500]],
            gt_labels=[0, 0, 1],
            pred_boxes=[
                [0, 0, 100, 100],
                [200, 200, 300, 300],
                [700, 700, 800, 800],
                [850, 850, 900, 900],
            ],
            pred_scores=[0.90, 0.80, 0.60, 0.10],
            pred_labels=[0, 1, 0, 1],
        )
    ]
    cm = compute_confusion_matrix(samples, class_ids=[0, 1], conf_threshold=0.25, iou_threshold=0.50)
    expected = np.array(
        [
            [1, 1, 0],  # true drone: 1 drone, 1 bird, 0 bg
            [0, 0, 1],  # true bird: 0 drone, 0 bird, 1 bg
            [1, 0, 0],  # true bg: 1 drone FP, 0 bird FP, 0
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cm, expected)

    metrics = compute_detection_metrics(samples, conf_threshold=0.25, iou_threshold=0.50)
    assert metrics["per_class"]["drone"]["precision"] == pytest.approx(0.5)
    assert metrics["per_class"]["drone"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["bird"]["precision"] == pytest.approx(0.0)
    assert metrics["per_class"]["bird"]["recall"] == pytest.approx(0.0)
    assert metrics["far_per_image"] == pytest.approx(1.0)


def test_yolo_label_loading_export_and_confusion_plot(tmp_path: Path) -> None:
    img_dir = tmp_path / "images" / "test"
    lbl_dir = tmp_path / "labels" / "test"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    img_path = img_dir / "sample_01.jpg"
    img_path.write_bytes(b"fake")
    lbl_path = lbl_dir / "sample_01.txt"
    lbl_path.write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.2 0.2\n", encoding="utf-8")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(tmp_path), "test": "images/test", "names": {0: "drone", 1: "bird"}}),
        encoding="utf-8",
    )

    images, class_names = resolve_yolo_split(data_yaml, split="test")
    assert images == [img_path]
    assert class_names == {0: "drone", 1: "bird"}

    boxes, labels = load_yolo_labels(lbl_path, width=1000, height=1000)
    assert boxes.shape == (2, 4)
    assert np.allclose(boxes[0], [450.0, 450.0, 550.0, 550.0])
    assert labels.tolist() == [0, 1]

    sample = DetectionSample(
        image_id=str(img_path),
        width=1000,
        height=1000,
        gt_boxes=boxes,
        gt_labels=labels,
        pred_boxes=boxes,
        pred_scores=np.array([0.9, 0.85]),
        pred_labels=labels,
    )
    metrics = compute_detection_metrics([sample], class_names=class_names)
    metrics["split"] = "test"
    metrics["imgsz"] = 1280
    metrics["ms_per_image"] = 5.0
    metrics["fps"] = 200.0

    row = flatten_metrics_row(metrics, model_name="yolo26s", dataset_name="synthetic")
    out_csv = tmp_path / "out" / "results.csv"
    out_json = tmp_path / "out" / "results.json"
    out_png = tmp_path / "out" / "cm.png"
    save_evaluation_results([row], out_csv, raw_metrics=metrics, output_json=out_json)
    plot_confusion_matrix(
        metrics["confusion_matrix"]["matrix"],
        metrics["confusion_matrix"]["labels"],
        out_png,
    )

    assert out_csv.exists()
    assert out_json.exists()
    assert out_png.exists() and out_png.stat().st_size > 0
    with out_csv.open("r", encoding="utf-8") as fh:
        parsed_rows = list(csv.DictReader(fh))
    assert len(parsed_rows) == 1
    assert parsed_rows[0]["model"] == "yolo26s"
    assert float(parsed_rows[0]["mAP50"]) == pytest.approx(1.0)


def test_trainer_config_and_reproducibility_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = Path("configs/models/yolo26s_baseline.yaml")
    assert cfg_path.exists()
    cfg = trainer.load_training_config(cfg_path)
    assert cfg["seed"] == 42
    assert cfg["train"]["imgsz"] == 1280

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(tmp_path), "train": "images/train", "val": "images/val", "names": {0: "drone", 1: "bird"}}),
        encoding="utf-8",
    )

    class FakeModel:
        def train(self, **kwargs: object) -> SimpleNamespace:
            project = Path(str(kwargs["project"]))
            name = str(kwargs["name"])
            run_dir = project / name
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"weights")
            (run_dir / "results.csv").write_text(
                "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.82,0.54\n",
                encoding="utf-8",
            )
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.82, "metrics/mAP50-95(B)": 0.54})

    monkeypatch.setattr(trainer, "load_ultralytics_model", lambda _weights: FakeModel())
    monkeypatch.setattr(evaluator, "load_ultralytics_model", lambda _weights: FakeModel())

    out_dir = tmp_path / "run_out"
    result = trainer.train_detector(
        config_path=cfg_path,
        data_yaml=data_yaml,
        output_dir=out_dir,
        overrides={"epochs": 1, "imgsz": 640, "batch": 8, "device": "cpu"},
    )

    assert (out_dir / "effective_config.yaml").exists()
    assert (out_dir / "run_metadata.json").exists()
    assert (out_dir / "train_metrics.json").exists()
    assert (out_dir / "train_metrics.csv").exists()

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["seed"] == 42
    assert result["train_metrics"]["metrics/mAP50(B)"] == pytest.approx(0.82)


def test_safe_stem_matches_dataset_builder_and_leakage_subsets() -> None:
    import pandas as pd

    from counter_uas.data.dataset_builder import _safe_stem
    from counter_uas.detection.experiments import compute_leakage_subsets, safe_stem

    for image_id in ("mendeley/train/img 01.jpg", "dut\\val\\x", "plain"):
        assert safe_stem(image_id) == _safe_stem(image_id)

    # Naive (original) splits: a,b train; c,d test. Groups: {a,c} duplicates; d unique; e,f new.
    naive_df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d", "e"],
            "path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"],
            "split": ["train", "train", "test", "test", "val"],
        }
    )
    clean_df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d", "e"],
            "path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"],
            "group_id": ["g1", "g2", "g1", "g3", "g4"],
            "split": ["train", "train", "train", "test", "test"],
        }
    )
    subsets = compute_leakage_subsets(naive_df, clean_df)
    assert sorted(subsets["naive_test_all"]["image_id"]) == ["c", "d"]
    assert subsets["naive_test_contaminated"]["image_id"].tolist() == ["c"]
    assert subsets["naive_test_leakfree"]["image_id"].tolist() == ["d"]
    assert sorted(subsets["clean_test"]["image_id"]) == ["d", "e"]
    # d (g3) and e (g4) never appear in naive train groups {g1, g2}
    assert sorted(subsets["common_heldout"]["image_id"]) == ["d", "e"]
