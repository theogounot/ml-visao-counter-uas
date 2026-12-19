"""CPU unit tests for SAHI slicing, Adaptive SAHI, and WBF ensemble."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from counter_uas.detection.evaluator import DetectionSample
from counter_uas.detection.sahi_adaptive import (
    AdaptiveSAHIDetector,
    DetectorPrediction,
    SAHIDetector,
    generate_slices,
    merge_predictions,
)
from counter_uas.detection.wbf_ensemble import (
    build_wbf_samples,
    evaluate_wbf_ensemble,
    fuse_predictions_wbf,
)


class _DummyGridDetector:
    """Synthetic detector that reports fixed target boxes whenever they fall inside a crop/frame."""

    def __init__(self, frame_targets: list[list[tuple[float, float, float, float, float, int]]]) -> None:
        """``frame_targets`` is a list per frame of ``(x1, y1, x2, y2, score, cls)``."""
        self.frame_targets = frame_targets
        self.current_frame = 0
        self.calls: list[tuple[int, int]] = []  # (width, height) of each crop seen

    def _detect_from_patch(self, patch: np.ndarray) -> DetectorPrediction:
        # Encode full-frame offset in channel 0/1 or detect only when patch covers target:
        # Here we embed the crop's (x1, y1) origin in pixel (0, 0) using uint16-like encoding
        # Wait: simpler and cleaner: read encoded (x1, y1) from synthetic image marker or
        # test tiny-object visibility: crops <= 1024 see tiny objects, full 4K frame only sees large!
        h, w = patch.shape[:2]
        self.calls.append((w, h))
        # Read origin stored by helper `_make_coord_encoded_frame`? No, dummy test frames are uniform;
        # Instead, encode target masks directly as bright pixel patches on black background!
        boxes: list[list[float]] = []
        scores: list[float] = []
        labels: list[int] = []
        # Any non-zero connected rectangle in channel 0 (drone) or channel 1 (bird)
        for cls_id in (0, 1):
            ys, xs = np.where(patch[:, :, cls_id] > 100)
            if len(xs) > 0:
                x1, x2 = float(xs.min()), float(xs.max() + 1)
                y1, y2 = float(ys.min()), float(ys.max() + 1)
                bw, bh = x2 - x1, y2 - y1
                # Simulate detector resolution limit: on full 4K downscaled pass (w > 1500),
                # tiny targets (< 30px) are missed, whereas in SAHI/ROI crops (w <= 1024) they are caught!
                if w > 1500 and max(bw, bh) < 30.0:
                    continue
                boxes.append([x1, y1, x2, y2])
                scores.append(0.92 if cls_id == 0 else 0.88)
                labels.append(cls_id)

        if not boxes:
            return DetectorPrediction.empty()
        return DetectorPrediction(
            boxes=np.asarray(boxes, dtype=np.float64),
            scores=np.asarray(scores, dtype=np.float64),
            labels=np.asarray(labels, dtype=np.int64),
        )

    def predict_image(self, image: np.ndarray, imgsz: int | None = None) -> DetectorPrediction:
        _ = imgsz
        return self._detect_from_patch(image)

    def predict_batch(
        self, images: Sequence[np.ndarray], imgsz: int | None = None
    ) -> list[DetectorPrediction]:
        _ = imgsz
        return [self._detect_from_patch(img) for img in images]


def _paint_target(
    frame: np.ndarray, box: tuple[int, int, int, int], cls_id: int = 0
) -> None:
    x1, y1, x2, y2 = box
    frame[y1:y2, x1:x2, cls_id] = 255


def test_generate_slices_coverage_and_overlap() -> None:
    slices = generate_slices(width=3840, height=2160, slice_size=640, overlap_ratio=0.20)
    # step = 512 -> x starts cover 0..3200, y starts cover 0..1520
    assert len(slices) >= 24
    # Every slice must have exact 640x640 size and stay inside bounds
    for x1, y1, x2, y2 in slices:
        assert 0 <= x1 < x2 <= 3840
        assert 0 <= y1 < y2 <= 2160
        assert (x2 - x1, y2 - y1) == (640, 640)

    # Bottom-right corner must be fully covered
    assert any(x2 == 3840 and y2 == 2160 for _, _, x2, y2 in slices)

    # Image smaller than slice size yields single full slice
    small_slices = generate_slices(width=400, height=300, slice_size=640, overlap_ratio=0.20)
    assert small_slices == [(0, 0, 400, 300)]


def test_merge_predictions_nmm_and_nms() -> None:
    p1 = DetectorPrediction(
        boxes=np.array([[100.0, 100.0, 140.0, 140.0]]),
        scores=np.array([0.90]),
        labels=np.array([0]),
    )
    p2 = DetectorPrediction(
        boxes=np.array([[102.0, 102.0, 142.0, 142.0], [300.0, 300.0, 340.0, 340.0]]),
        scores=np.array([0.70, 0.85]),
        labels=np.array([0, 1]),
    )
    merged_nmm = merge_predictions(
        [p1, p2], image_width=1000, image_height=1000, method="nmm", iou_threshold=0.50
    )
    assert len(merged_nmm) == 2
    assert merged_nmm.labels.tolist() == [0, 1]
    assert merged_nmm.scores[0] == pytest.approx(0.90)
    # Coordinates are score-weighted average between p1 (0.9) and p2 (0.7)
    assert 100.0 < merged_nmm.boxes[0, 0] < 102.0

    merged_nms = merge_predictions(
        [p1, p2], image_width=1000, image_height=1000, method="nms", iou_threshold=0.50
    )
    assert len(merged_nms) == 2
    assert np.allclose(merged_nms.boxes[0], [100.0, 100.0, 140.0, 140.0])


def test_sahi_catches_tiny_target_missed_by_full_frame() -> None:
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    # 20x20 tiny drone in middle-right
    _paint_target(frame, (2500, 1200, 2520, 1220), cls_id=0)

    detector = _DummyGridDetector([])
    # Full-frame misses the 20x20 target
    full_pred = detector.predict_image(frame)
    assert len(full_pred) == 0

    # Full SAHI catches it accurately
    sahi = SAHIDetector(detector, slice_size=640, overlap_ratio=0.20, batch_size=8)
    sahi_pred, passes = sahi.predict_image(frame)
    assert passes > 10
    assert len(sahi_pred) == 1
    assert sahi_pred.labels[0] == 0
    assert np.allclose(sahi_pred.boxes[0], [2500.0, 1200.0, 2520.0, 1220.0], atol=1.0)


def test_adaptive_sahi_tracks_tiny_drone_with_fewer_passes() -> None:
    detector = _DummyGridDetector([])
    adaptive = AdaptiveSAHIDetector(
        detector,
        keyframe_interval=5,
        slice_size=640,
        overlap_ratio=0.20,
        roi_min_size=384,
        roi_max_size=640,
        intermediate_full_frame=True,
    )

    # Simulate 6 sequential 4K frames with a moving 20x20 drone
    for idx in range(6):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        x = 1800 + idx * 18
        y = 900 + idx * 10
        _paint_target(frame, (x, y, x + 20, y + 20), cls_id=0)

        pred = adaptive.predict_frame(frame)
        assert len(pred) == 1
        assert pred.labels[0] == 0
        # Bounding box should closely track true moving coordinates even on intermediate frames!
        assert abs(pred.boxes[0, 0] - x) <= 1.0
        assert abs(pred.boxes[0, 1] - y) <= 1.0

    # Frame 0 and Frame 5 are keyframes; Frames 1..4 use 1 ROI + 1 full-frame = 2 passes each
    assert adaptive.stats.keyframes == 2
    assert adaptive.stats.intermediate_frames == 4
    assert adaptive.stats.per_frame_passes[1:5] == [2, 2, 2, 2]
    assert adaptive.stats.per_frame_passes[0] > 20
    assert adaptive.stats.avg_passes_per_frame < adaptive.stats.per_frame_passes[0] / 2.0


def test_wbf_ensemble_fuses_boxes_and_computes_metrics() -> None:
    p_yolo = DetectorPrediction(
        boxes=np.array([[100.0, 100.0, 150.0, 150.0], [500.0, 500.0, 540.0, 540.0]]),
        scores=np.array([0.90, 0.40]),
        labels=np.array([0, 1]),
    )
    p_detr = DetectorPrediction(
        boxes=np.array([[104.0, 102.0, 154.0, 152.0]]),
        scores=np.array([0.80]),
        labels=np.array([0]),
    )
    fused = fuse_predictions_wbf(
        [p_yolo, p_detr],
        image_width=1000,
        image_height=1000,
        weights=[2.0, 1.0],
        iou_thr=0.55,
    )
    assert len(fused) == 2
    # Drone box was detected by both models -> higher score, weighted closer to YOLO (weight 2)
    assert fused.labels[0] == 0
    assert 100.0 < fused.boxes[0, 0] < 103.0
    assert fused.scores[0] == pytest.approx((2.0 * 0.90 + 1.0 * 0.80) / 3.0, abs=1e-4)

    # Bird box detected only by YOLO -> score scaled by 2/(2+1) in WBF avg mode
    assert fused.labels[1] == 1
    assert fused.scores[1] == pytest.approx((2.0 * 0.40) / 3.0, abs=1e-4)

    # End-to-end sample alignment and metric calculation
    sample_a = DetectionSample(
        image_id="img_01",
        width=1000,
        height=1000,
        gt_boxes=np.array([[101.0, 101.0, 151.0, 151.0]]),
        gt_labels=np.array([0]),
        pred_boxes=p_yolo.boxes[:1],
        pred_scores=p_yolo.scores[:1],
        pred_labels=p_yolo.labels[:1],
    )
    sample_b = DetectionSample(
        image_id="img_01",
        width=1000,
        height=1000,
        gt_boxes=np.array([[101.0, 101.0, 151.0, 151.0]]),
        gt_labels=np.array([0]),
        pred_boxes=p_detr.boxes,
        pred_scores=p_detr.scores,
        pred_labels=p_detr.labels,
    )
    aligned = build_wbf_samples([[sample_a], [sample_b]], weights=[1.5, 1.0])
    assert len(aligned) == 1
    metrics = evaluate_wbf_ensemble(
        [[sample_a], [sample_b]],
        weights=[1.5, 1.0],
        combined_time_sec=0.02,
    )
    assert metrics["mAP50"] == pytest.approx(1.0)
    assert metrics["fps"] == pytest.approx(50.0)


def test_exp2_exp3_runners_and_plots_with_synthetic_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv
    from types import SimpleNamespace

    import cv2
    import pandas as pd

    from counter_uas.detection import exp2_exp3
    from counter_uas.detection.exp2_exp3 import (
        ModelSpec,
        normalize_torch_device,
        order_manifest_sequentially,
        parse_model_spec,
        run_exp2_benchmark,
        run_exp3_sahi_benchmark,
    )

    assert normalize_torch_device(None) is None
    assert normalize_torch_device("auto") is None
    assert normalize_torch_device("0") == "cuda:0"
    assert normalize_torch_device(1) == "cuda:1"
    assert normalize_torch_device("cuda:0") == "cuda:0"
    assert normalize_torch_device("cpu") == "cpu"

    spec = parse_model_spec("yolo26s_640:ultralytics:/tmp/fake.pt:640:16")
    assert spec.name == "yolo26s_640"
    assert spec.imgsz == 640
    assert spec.batch == 16

    # Build minimal synthetic YOLO dataset + manifest
    ds_dir = tmp_path / "ds"
    (ds_dir / "images" / "test").mkdir(parents=True)
    (ds_dir / "labels" / "test").mkdir(parents=True)

    rows = []
    for src, gid, fname, box in [
        ("det_fly", "seq_a", "0100010.jpg", (200, 200, 220, 220)),
        ("det_fly", "seq_a", "0100002.jpg", (180, 190, 200, 210)),
        ("dut_anti_uav", "dut_1", "dut_001.jpg", (100, 100, 140, 140)),
    ]:
        image_id = f"{src}_{fname.replace('.jpg', '')}"
        stem = image_id
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        x1, y1, x2, y2 = box
        img[y1:y2, x1:x2, 0] = 255
        img_path = ds_dir / "images" / "test" / f"{stem}.jpg"
        cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        xc = ((x1 + x2) * 0.5) / 1280.0
        yc = ((y1 + y2) * 0.5) / 720.0
        bw = (x2 - x1) / 1280.0
        bh = (y2 - y1) / 720.0
        (ds_dir / "labels" / "test" / f"{stem}.txt").write_text(
            f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
        )
        rows.append(
            {
                "image_id": image_id,
                "path": str(img_path),
                "source_dataset": src,
                "split": "test",
                "group_id": gid,
                "width": 1280,
                "height": 720,
            }
        )

    manifest_df = pd.DataFrame(rows)
    manifest_path = tmp_path / "manifest.parquet"
    manifest_df.to_parquet(manifest_path, index=False)

    # Verify natural numerical frame sorting
    ordered = order_manifest_sequentially(manifest_df[manifest_df["source_dataset"] == "det_fly"])
    assert ordered["image_id"].tolist() == ["det_fly_0100002", "det_fly_0100010"]

    # Fake Ultralytics model returning exact GT-like predictions
    fake_weights_a = tmp_path / "m_a.pt"
    fake_weights_b = tmp_path / "m_b.pt"
    fake_weights_a.write_bytes(b"a")
    fake_weights_b.write_bytes(b"b")

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        def __init__(self, boxes: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
            self.xyxy = _FakeTensor(boxes)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)

        def __len__(self) -> int:
            return len(self.xyxy._arr)

    class _FakeUltraModel:
        def predict(self, source: list[object], **kwargs: object) -> list[SimpleNamespace]:
            _ = kwargs
            outs = []
            for item in source:
                arr = np.asarray(item) if not isinstance(item, str) else cv2.cvtColor(
                    cv2.imread(item), cv2.COLOR_BGR2RGB
                )
                ys, xs = np.where(arr[:, :, 0] > 100)
                if len(xs) > 0:
                    boxes = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float64)
                    res = SimpleNamespace(
                        boxes=_FakeBoxes(
                            boxes=boxes,
                            conf=np.array([0.92]),
                            cls=np.array([0]),
                        )
                    )
                else:
                    res = SimpleNamespace(boxes=None)
                outs.append(res)
            return outs

    monkeypatch.setattr(exp2_exp3, "load_ultralytics_model", lambda _w: _FakeUltraModel())
    monkeypatch.setattr(
        "counter_uas.detection.sahi_adaptive.load_ultralytics_model",
        lambda _w: _FakeUltraModel(),
    )

    exp2_csv = tmp_path / "exp2.csv"
    exp2_json = tmp_path / "exp2.json"
    exp2_png = tmp_path / "exp2.png"
    cache_dir = tmp_path / "eval_cache"
    exp2_rows = run_exp2_benchmark(
        models=[
            ModelSpec("m_a", "ultralytics", fake_weights_a, 640, batch=2),
            ModelSpec("m_b", "ultralytics", fake_weights_b, 1280, batch=2),
        ],
        ensembles=[("wbf_ab", "m_a", "m_b", 1.0, 1.0)],
        manifest=manifest_path,
        dataset_dir=ds_dir,
        output_csv=exp2_csv,
        output_json=exp2_json,
        figure_png=exp2_png,
        sources=("det_fly", "dut_anti_uav"),
        cache_dir=cache_dir,
    )
    assert exp2_csv.exists() and exp2_json.exists() and exp2_png.exists()
    assert (cache_dir / "m_a__det_fly.json").exists()
    assert any(r["model"] == "wbf_ab" and r["dataset"] == "rgb_unified_test_all" for r in exp2_rows)

    # Re-run using cache even if load_ultralytics_model would raise
    monkeypatch.setattr(exp2_exp3, "load_ultralytics_model", lambda _w: (_ for _ in ()).throw(RuntimeError("no infer")))
    exp2_rows_cached = run_exp2_benchmark(
        models=[
            ModelSpec("m_a", "ultralytics", fake_weights_a, 640, batch=2),
            ModelSpec("m_b", "ultralytics", fake_weights_b, 1280, batch=2),
        ],
        ensembles=[("wbf_ab", "m_a", "m_b", 1.0, 1.0)],
        manifest=manifest_path,
        dataset_dir=ds_dir,
        output_csv=exp2_csv,
        output_json=exp2_json,
        figure_png=exp2_png,
        sources=("det_fly", "dut_anti_uav"),
        cache_dir=cache_dir,
    )
    assert len(exp2_rows_cached) == len(exp2_rows)

    exp3_csv = tmp_path / "exp3.csv"
    exp3_json = tmp_path / "exp3.json"
    exp3_png = tmp_path / "exp3.png"
    exp3_rows = run_exp3_sahi_benchmark(
        weights_1280=fake_weights_b,
        weights_640=fake_weights_a,
        manifest=manifest_path,
        dataset_dir=ds_dir,
        output_csv=exp3_csv,
        output_json=exp3_json,
        figure_png=exp3_png,
        datasets=("det_fly",),
        slice_size=640,
        keyframe_ks=(3, 5),
    )
    assert exp3_csv.exists() and exp3_json.exists() and exp3_png.exists()
    with exp3_csv.open("r", encoding="utf-8") as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == len(exp3_rows)
    assert any("sahi_adaptive_k3" in r["model"] for r in parsed)
