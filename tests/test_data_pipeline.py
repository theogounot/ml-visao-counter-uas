"""Fast CPU unit tests for the Counter-UAS data pipeline and Exp 1 anti-leakage engine."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from counter_uas.data.converters import (
    convert_anti_uav,
    convert_det_fly,
    convert_dut_anti_uav,
    convert_mendeley_drone_bird,
)
from counter_uas.data.copy_paste import (
    extract_bird_cutouts,
    sample_hard_negatives,
    synthesize_copy_paste_image,
)
from counter_uas.data.dataset_builder import build_yolo_dataset
from counter_uas.data.leakage_audit import (
    assign_clean_group_splits,
    run_leakage_audit,
)
from counter_uas.data.manifold_viz import (
    plot_leakage_audit,
    plot_tsne_drone_vs_bird,
    plot_tsne_rgb_vs_ir,
)
from counter_uas.data.run_exp1 import run_exp1_pipeline
from counter_uas.data.schema import (
    BBox,
    ImageRecord,
    assign_size_bucket,
    compute_area_ratio,
    dataframe_to_records,
    load_manifest,
    save_manifest,
    xywh_to_yolo_xywhn,
    xyxy_to_yolo_xywhn,
    yolo_xywhn_to_xyxy,
)


def _write_dummy_image(path: Path, width: int = 128, height: int = 96, color: tuple[int, int, int] = (80, 120, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def _write_voc_xml(path: Path, width: int, height: int, objects: list[tuple[str, int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    objs_xml = []
    for name, x1, y1, x2, y2 in objects:
        objs_xml.append(
            f"<object><name>{name}</name><bndbox>"
            f"<xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
            f"</bndbox></object>"
        )
    content = (
        f"<annotation><size><width>{width}</width><height>{height}</height></size>"
        f"{''.join(objs_xml)}</annotation>"
    )
    path.write_text(content, encoding="utf-8")


def test_schema_coordinates_and_buckets(tmp_path: Path) -> None:
    xc, yc, wn, hn = xyxy_to_yolo_xywhn(10, 20, 110, 120, 200, 200)
    assert pytest.approx((xc, yc, wn, hn), rel=1e-5) == (0.3, 0.35, 0.5, 0.5)

    x1, y1, x2, y2 = yolo_xywhn_to_xyxy(xc, yc, wn, hn, 200, 200)
    assert pytest.approx((x1, y1, x2, y2), rel=1e-5) == (10.0, 20.0, 110.0, 120.0)

    xc2, yc2, wn2, hn2 = xywh_to_yolo_xywhn(10, 20, 100, 100, 200, 200)
    assert pytest.approx((xc2, yc2, wn2, hn2), rel=1e-5) == (0.3, 0.35, 0.5, 0.5)

    assert compute_area_ratio(0.1, 0.05) == pytest.approx(0.005)
    assert assign_size_bucket(0.0) == "background"
    assert assign_size_bucket(0.009) == "tiny"
    assert assign_size_bucket(0.025) == "small"
    assert assign_size_bucket(0.08) == "medium"

    with pytest.raises(ValueError):
        xyxy_to_yolo_xywhn(50, 50, 40, 60, 100, 100)

    rec = ImageRecord(
        image_id="img_1",
        path=str(tmp_path / "img_1.jpg"),
        source_dataset="dut_anti_uav",
        modality="rgb",
        split="train",
        group_id="g1",
        width=1000,
        height=1000,
        boxes=[
            BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.05, height=0.05),
            BBox(class_id=1, x_center=0.2, y_center=0.2, width=0.30, height=0.30),
        ],
    )
    assert rec.num_drones == 1
    assert rec.num_birds == 1
    assert rec.min_bbox_area_ratio == pytest.approx(0.0025)
    assert rec.size_bucket == "tiny"

    pq_path = tmp_path / "manifest.parquet"
    save_manifest([rec], pq_path)
    loaded_df = load_manifest(pq_path)
    roundtrip = dataframe_to_records(loaded_df)
    assert len(roundtrip) == 1
    assert roundtrip[0].image_id == "img_1"
    assert len(roundtrip[0].boxes) == 2


def test_convert_dut_anti_uav_and_tracking_isolation(tmp_path: Path) -> None:
    dut_root = tmp_path / "DUT-Anti-UAV"
    for split in ("train", "val", "test"):
        img = _write_dummy_image(dut_root / "Detection" / split / "img" / f"{split}_01.jpg", 640, 480)
        _write_voc_xml(
            dut_root / "Detection" / split / "xml" / f"{split}_01.xml",
            640,
            480,
            [("UAV", 100, 100, 140, 140)],
        )
        assert img.exists()

    for seq in ("01", "02"):
        _write_dummy_image(dut_root / "Tracking" / seq / "0001.jpg", 640, 480)
        _write_dummy_image(dut_root / "Tracking" / seq / "0002.jpg", 640, 480)
        (dut_root / "Tracking" / seq / "groundtruth_rect.txt").write_text("10,10,20,20\n", encoding="utf-8")

    trk_manifest = tmp_path / "dut_tracking.parquet"
    det_records, trk_seqs = convert_dut_anti_uav(dut_root, tracking_manifest_out=trk_manifest)

    assert len(det_records) == 3
    assert {r.split for r in det_records} == {"train", "val", "test"}
    assert all(r.num_drones == 1 and r.num_birds == 0 for r in det_records)
    assert len(trk_seqs) == 2
    assert all(seq.split == "test" and seq.num_frames == 2 for seq in trk_seqs)
    assert trk_manifest.exists()


def test_convert_mendeley_remaps_inverted_classes(tmp_path: Path) -> None:
    m_root = tmp_path / "mendeley"
    m_root.mkdir()
    # Intentionally inverted: raw 0=bird, raw 1=drone
    (m_root / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "bird", 1: "drone"}}),
        encoding="utf-8",
    )
    _write_dummy_image(m_root / "train" / "images" / "a.jpg", 640, 640)
    (m_root / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (m_root / "train" / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8"
    )

    _write_dummy_image(m_root / "valid" / "images" / "b.jpg", 640, 640)
    (m_root / "valid" / "labels").mkdir(parents=True, exist_ok=True)
    (m_root / "valid" / "labels" / "b.txt").write_text("1 0.4 0.4 0.1 0.1\n", encoding="utf-8")

    records = convert_mendeley_drone_bird(m_root)
    assert len(records) == 2
    by_id = {r.image_id: r for r in records}
    train_rec = by_id["mendeley_train_a"]
    val_rec = by_id["mendeley_val_b"]

    assert train_rec.boxes[0].class_id == 1  # bird
    assert train_rec.boxes[1].class_id == 0  # drone
    assert val_rec.split == "val"
    assert val_rec.boxes[0].class_id == 0  # drone


def test_convert_det_fly_preserves_4k_and_sequence_groups(tmp_path: Path) -> None:
    df_root = tmp_path / "Det-Fly"
    for seq_name in ("sky_01", "urban_02", "field_03", "mountain_04"):
        for f_idx in range(3):
            stem = f"{seq_name}_{f_idx:04d}"
            _write_dummy_image(
                df_root / seq_name.split("_")[0].title() / "JPEGImages" / f"{stem}.jpg",
                3840,
                2160,
            )
            _write_voc_xml(
                df_root / seq_name.split("_")[0].title() / "Annotations" / f"{stem}.xml",
                3840,
                2160,
                [("drone", 100, 100, 130, 130)],
            )

    records = convert_det_fly(df_root, seed=42)
    assert len(records) == 12
    assert all(r.width == 3840 and r.height == 2160 for r in records)
    assert all(r.size_bucket == "tiny" for r in records)

    # No group_id may appear in more than one split
    group_splits: dict[str, set[str]] = {}
    for r in records:
        group_splits.setdefault(r.group_id, set()).add(r.split)
    assert all(len(splits) == 1 for splits in group_splits.values())


def test_convert_anti_uav_stride_and_hard_negatives(tmp_path: Path) -> None:
    au_root = tmp_path / "Anti-UAV"
    seq_dir = au_root / "train" / "uav_seq_01"
    for mod_dir in ("visible", "infrared"):
        for idx in range(10):
            _write_dummy_image(seq_dir / mod_dir / f"{idx:06d}.jpg", 320, 240)

    exist = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    gt_rect = [[50, 50, 30, 20] if e else [0, 0, 0, 0] for e in exist]
    payload = json.dumps({"exist": exist, "gt_rect": gt_rect, "OC": [0] * 10})
    (seq_dir / "visible.json").write_text(payload, encoding="utf-8")
    (seq_dir / "infrared.json").write_text(payload, encoding="utf-8")

    records = convert_anti_uav(
        au_root,
        train_frame_stride=2,
        hard_negative_absent_ratio=0.5,
        seed=42,
    )
    rgb_recs = [r for r in records if r.modality == "rgb"]
    ir_recs = [r for r in records if r.modality == "ir"]
    assert len(rgb_recs) == len(ir_recs)
    assert any(r.size_bucket == "background" for r in rgb_recs)
    assert any(r.num_drones == 1 for r in ir_recs)
    assert {r.group_id for r in records} == {"anti_uav_uav_seq_01"}


def test_converters_real_dataset_quirks(tmp_path: Path) -> None:
    # 1. DUT Tracking nested Anti-UAV-Tracking-V0 + Anti-UAV-Tracking-V0GT
    dut_root = tmp_path / "dut_anti_uav"
    _write_dummy_image(dut_root / "detection" / "train" / "img" / "t1.jpg", 320, 240)
    _write_voc_xml(dut_root / "detection" / "train" / "xml" / "t1.xml", 320, 240, [("UAV", 10, 10, 40, 40)])
    _write_dummy_image(dut_root / "tracking" / "Anti-UAV-Tracking-V0" / "video01" / "0001.jpg", 320, 240)
    (dut_root / "tracking" / "Anti-UAV-Tracking-V0GT").mkdir(parents=True, exist_ok=True)
    gt_file = dut_root / "tracking" / "Anti-UAV-Tracking-V0GT" / "video01_gt.txt"
    gt_file.write_text("54 178 142 56\n", encoding="utf-8")
    _, trk_seqs = convert_dut_anti_uav(dut_root)
    assert len(trk_seqs) == 1
    assert trk_seqs[0].sequence_id == "dut_trk_video01"
    assert trk_seqs[0].gt_path == str(gt_file.resolve())

    # 2. Mendeley top-level data.yaml + Dataset/ subdir + BTR upstream class_id=0 bug + polygon labels (>5 fields)
    m_top = tmp_path / "mendeley_drone_bird"
    m_root = m_top / "Dataset"
    m_root.mkdir(parents=True)
    (m_top / "data.yaml").write_text(yaml.safe_dump({"names": ["Drone", "Bird"]}), encoding="utf-8")
    _write_dummy_image(m_root / "train" / "images" / "BTR_0001.jpg", 640, 640)
    _write_dummy_image(m_root / "train" / "images" / "DTR_0001.jpg", 640, 640)
    (m_root / "train" / "labels").mkdir(parents=True, exist_ok=True)
    # BTR has buggy raw class 0 AND polygon coordinates!
    (m_root / "train" / "labels" / "BTR_0001.txt").write_text(
        "0 0.2 0.2 0.4 0.2 0.4 0.5 0.2 0.5\n", encoding="utf-8"
    )
    (m_root / "train" / "labels" / "DTR_0001.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
    )
    m_recs = convert_mendeley_drone_bird(m_top)
    m_by_id = {r.image_id: r for r in m_recs}
    btr_rec = m_by_id["mendeley_train_BTR_0001"]
    dtr_rec = m_by_id["mendeley_train_DTR_0001"]
    assert btr_rec.boxes[0].class_id == 1  # inferred Bird from BTR prefix!
    assert btr_rec.boxes[0].x_center == pytest.approx(0.3, rel=1e-5)
    assert btr_rec.boxes[0].y_center == pytest.approx(0.35, rel=1e-5)
    assert btr_rec.boxes[0].width == pytest.approx(0.2, rel=1e-5)
    assert btr_rec.boxes[0].height == pytest.approx(0.3, rel=1e-5)
    assert dtr_rec.boxes[0].class_id == 0  # Drone

    # 3. Det-Fly JPEGImages/{010,020} + Annotations/{010,020} with shortened <filename>
    df_root = tmp_path / "det_fly"
    _write_dummy_image(df_root / "JPEGImages" / "010" / "0104048.jpg", 320, 240)
    (df_root / "Annotations" / "010").mkdir(parents=True, exist_ok=True)
    (df_root / "Annotations" / "010" / "0104048.xml").write_text(
        "<annotation><filename>4048.jpg</filename><size><width>320</width><height>240</height></size>"
        "<object><name>UAV</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )
    df_recs = convert_det_fly(df_root)
    assert len(df_recs) == 1
    assert df_recs[0].num_drones == 1
    assert "blk" in df_recs[0].group_id

    # 4. Anti-UAV .mp4 video extraction + label_new/*.json + ignoring label_new dir
    au_root = tmp_path / "anti_uav"
    (au_root / "label_new").mkdir(parents=True)
    (au_root / "label_new" / "train.json").write_text(
        json.dumps({"seqA": ["SV", "FM"]}), encoding="utf-8"
    )
    seq_dir = au_root / "train" / "seqA"
    seq_dir.mkdir(parents=True)
    for vid_name in ("visible.mp4", "infrared.mp4"):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(seq_dir / vid_name), fourcc, 10.0, (160, 120))
        for _ in range(5):
            writer.write(np.full((120, 160, 3), 100, dtype=np.uint8))
        writer.release()
    lbl = json.dumps(
        {
            "exist": [1, 1, 1, 0, 1],
            "gt_rect": [[20, 20, 30, 30], [22, 20, 30, 30], [24, 22, 30, 30], [], [26, 24, 30, 30]],
        }
    )
    (seq_dir / "visible.json").write_text(lbl, encoding="utf-8")
    (seq_dir / "infrared.json").write_text(lbl, encoding="utf-8")

    au_recs = convert_anti_uav(
        au_root,
        train_frame_stride=2,
        hard_negative_absent_ratio=1.0,
        extracted_frames_dir=tmp_path / "extracted",
    )
    assert len(au_recs) == 8  # 3 visible (0,2,4) + 1 absent (3) per modality (rgb + ir)
    assert all(r.attributes.get("challenge_attrs") == ["SV", "FM"] for r in au_recs)
    assert all(Path(r.path).exists() for r in au_recs)


def test_leakage_audit_eliminates_cross_split_duplicates(tmp_path: Path) -> None:
    # Build 12 records with 4 duplicate clusters leaking across original train/val/test splits
    rows = []
    embs = []
    rng = np.random.default_rng(123)
    base_dirs = [rng.normal(size=16) for _ in range(4)]

    for c_idx, base in enumerate(base_dirs):
        for copy_idx, orig_split in enumerate(("train", "val", "test")):
            idx = c_idx * 3 + copy_idx
            rows.append(
                ImageRecord(
                    image_id=f"m_{idx}",
                    path=str(tmp_path / f"m_{idx}.jpg"),
                    source_dataset="mendeley",
                    modality="rgb",
                    split=orig_split,  # intentionally contaminated across splits
                    group_id=f"orig_{idx}",
                    width=640,
                    height=640,
                    boxes=[
                        BBox(
                            class_id=c_idx % 2,
                            x_center=0.5,
                            y_center=0.5,
                            width=0.2,
                            height=0.2,
                        )
                    ],
                )
            )
            # Tiny perturbation -> cosine similarity > 0.99
            embs.append(base + rng.normal(scale=0.01, size=16))

    df_before = pd.DataFrame(
        [
            {
                "image_id": r.image_id,
                "path": r.path,
                "source_dataset": r.source_dataset,
                "modality": r.modality,
                "split": r.split,
                "group_id": r.group_id,
                "width": r.width,
                "height": r.height,
                "num_drones": r.num_drones,
                "num_birds": r.num_birds,
                "min_bbox_area_ratio": r.min_bbox_area_ratio,
                "size_bucket": r.size_bucket,
                "sequence_id": None,
                "frame_index": None,
                "boxes_json": json.dumps([b.model_dump() for b in r.boxes]),
                "attributes_json": "{}",
            }
            for r in rows
        ]
    )

    df_clean, metrics, normed_embs = run_leakage_audit(
        df_before,
        embeddings=np.vstack(embs).astype(np.float32),
        threshold=0.92,
        use_gpu=False,
        output_json=tmp_path / "audit.json",
        output_csv=tmp_path / "audit.csv",
    )

    assert metrics["num_clusters"] == 4
    assert metrics["cross_split_clusters_before"] == 4
    assert metrics["contaminated_images_before"] == 12
    assert metrics["cross_split_clusters_after"] == 0
    assert (tmp_path / "audit.json").exists()
    assert (tmp_path / "audit.csv").exists()

    # Verify zero group_id overlap across splits
    split_groups = {
        sp: set(df_clean.loc[df_clean["split"] == sp, "group_id"])
        for sp in ("train", "val", "test")
    }
    assert not (split_groups["train"] & split_groups["val"])
    assert not (split_groups["train"] & split_groups["test"])
    assert not (split_groups["val"] & split_groups["test"])

    # Also test assign_clean_group_splits directly
    reassigned = assign_clean_group_splits(df_clean, seed=7)
    assert len(reassigned) == len(df_clean)

    # Manifold figure generation smoke test
    fig1 = plot_tsne_drone_vs_bird(normed_embs, df_clean, output_path=tmp_path / "tsne_db.png")
    fig2 = plot_tsne_rgb_vs_ir(normed_embs, df_clean, output_path=tmp_path / "tsne_ri.png")
    fig3 = plot_leakage_audit(
        df_before, df_clean, metrics, output_path=tmp_path / "leakage.png"
    )
    assert fig1.exists() and fig1.stat().st_size > 1000
    assert fig2.exists() and fig2.stat().st_size > 1000
    assert fig3.exists() and fig3.stat().st_size > 1000


def test_copy_paste_and_hard_negatives(tmp_path: Path) -> None:
    bird_path = _write_dummy_image(tmp_path / "bird.jpg", 300, 300, color=(40, 40, 200))
    bg_path = _write_dummy_image(tmp_path / "bg.jpg", 640, 480, color=(200, 220, 240))

    bird_rec = ImageRecord(
        image_id="bird_src",
        path=str(bird_path),
        source_dataset="mendeley",
        modality="rgb",
        split="train",
        group_id="g_bird",
        width=300,
        height=300,
        boxes=[BBox(class_id=1, x_center=0.5, y_center=0.5, width=0.4, height=0.4)],
    )
    bg_rec = ImageRecord(
        image_id="bg_src",
        path=str(bg_path),
        source_dataset="det_fly",
        modality="rgb",
        split="train",
        group_id="g_bg",
        width=640,
        height=480,
        boxes=[BBox(class_id=0, x_center=0.8, y_center=0.8, width=0.1, height=0.1)],
    )
    empty_rec = ImageRecord(
        image_id="empty_src",
        path=str(bg_path),
        source_dataset="anti_uav",
        modality="rgb",
        split="train",
        group_id="g_empty",
        width=640,
        height=480,
        boxes=[],
    )

    cutouts = extract_bird_cutouts([bird_rec], min_box_px=16)
    assert len(cutouts) == 1

    rng = np.random.default_rng(42)
    aug = synthesize_copy_paste_image(
        bg_rec, cutouts, tmp_path / "cp_out", num_paste_range=(2, 2), rng=rng
    )
    assert aug is not None
    assert Path(aug.path).exists()
    assert aug.num_drones == 1
    assert aug.num_birds == 2
    assert aug.size_bucket in {"tiny", "small"}
    for b in aug.boxes:
        assert 0.0 <= b.x_center <= 1.0
        assert 0.0 <= b.y_center <= 1.0
        assert 0.0 < b.width <= 1.0
        assert 0.0 < b.height <= 1.0

    # Hard-negative balancing
    many_bg = [empty_rec.model_copy(update={"image_id": f"bg_{i}"}) for i in range(20)]
    balanced = sample_hard_negatives([bird_rec, bg_rec, *many_bg], target_ratio=0.33, seed=42)
    bg_kept = sum(1 for r in balanced if r.size_bucket == "background")
    assert bg_kept == 1

    # YOLO dataset builder with symlink/labels
    yaml_path = build_yolo_dataset(
        [bird_rec, aug, empty_rec],
        tmp_path / "yolo_out",
        dataset_name="test_ds",
    )
    assert yaml_path.exists()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["names"] == {0: "drone", 1: "bird"}
    lbl_file = tmp_path / "yolo_out" / "test_ds" / "labels" / "train" / "cp_bg_src.txt"
    assert lbl_file.exists()
    assert len(lbl_file.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_run_exp1_end_to_end_synthetic(tmp_path: Path) -> None:
    raw = tmp_path / "raw"

    # 1. DUT Anti-UAV
    for sp in ("train", "val", "test"):
        _write_dummy_image(raw / "dut_anti_uav" / "Detection" / sp / "img" / f"d_{sp}.jpg", 320, 240)
        _write_voc_xml(
            raw / "dut_anti_uav" / "Detection" / sp / "xml" / f"d_{sp}.xml",
            320,
            240,
            [("UAV", 20, 20, 50, 50)],
        )

    # 2. Mendeley (with 9 samples)
    m_dir = raw / "mendeley_drone_bird"
    m_dir.mkdir(parents=True)
    (m_dir / "data.yaml").write_text(yaml.safe_dump({"names": ["bird", "drone"]}), encoding="utf-8")
    for idx in range(9):
        sp = ("train", "valid", "test")[idx % 3]
        _write_dummy_image(m_dir / sp / "images" / f"m_{idx}.jpg", 256, 256)
        (m_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
        cls_raw = idx % 2
        (m_dir / sp / "labels" / f"m_{idx}.txt").write_text(
            f"{cls_raw} 0.5 0.5 0.3 0.3\n", encoding="utf-8"
        )

    # 3. Det-Fly
    for seq in ("sky_1", "urban_2", "field_3"):
        _write_dummy_image(raw / "det_fly" / "JPEGImages" / f"{seq}_01.jpg", 320, 240)
        _write_voc_xml(
            raw / "det_fly" / "Annotations" / f"{seq}_01.xml",
            320,
            240,
            [("drone", 10, 10, 22, 22)],
        )

    # 4. Anti-UAV (RGB + IR)
    for sp, vid in (("train", "v1"), ("val", "v2"), ("test", "v3")):
        v_dir = raw / "anti_uav" / sp / vid
        for mod in ("visible", "infrared"):
            for f in range(4):
                _write_dummy_image(v_dir / mod / f"{f:06d}.jpg", 256, 256)
        lbl = json.dumps({"exist": [1, 1, 0, 1], "gt_rect": [[40, 40, 20, 20], [42, 40, 20, 20], [0, 0, 0, 0], [44, 42, 20, 20]]})
        (v_dir / "visible.json").write_text(lbl, encoding="utf-8")
        (v_dir / "infrared.json").write_text(lbl, encoding="utf-8")

    def mock_extractor(paths: list[Path]) -> np.ndarray:
        rng = np.random.default_rng(42)
        out = np.zeros((len(paths), 16), dtype=np.float32)
        for i, p in enumerate(paths):
            # Cluster Mendeley samples in groups of 3 to force cross-split leakage detection
            seed_val = int(p.stem.split("_")[-1]) // 3 if p.stem.startswith("m_") else i + 100
            local_rng = np.random.default_rng(seed_val)
            out[i] = local_rng.normal(size=16) + rng.normal(scale=0.01, size=16)
        return out

    summary = run_exp1_pipeline(
        raw_dir=raw,
        processed_dir=tmp_path / "processed",
        manifests_dir=tmp_path / "manifests",
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        cache_dir=tmp_path / "cache",
        anti_uav_stride=1,
        copy_paste_ratio=0.25,
        extractor=mock_extractor,
    )

    assert Path(summary["inventory_csv"]).exists()
    assert set(summary["built_yamls"].keys()) == {
        "mendeley_naive",
        "mendeley_clean",
        "rgb_unified",
        "ir_specialist",
        "rgb_ir_unified",
    }
    assert set(summary["generated_figures"].keys()) == {
        "leakage_audit",
        "tsne_drone_vs_bird",
        "tsne_rgb_vs_ir",
    }
    assert summary["audit_metrics"]["cross_split_clusters_after"] == 0
