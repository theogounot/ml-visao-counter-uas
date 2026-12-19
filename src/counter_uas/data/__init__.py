"""Data ingestion, schema, anti-leakage audit, manifold visualization, and dataset builders."""

from counter_uas.data.converters import (
    convert_anti_uav,
    convert_det_fly,
    convert_dut_anti_uav,
    convert_mendeley_drone_bird,
)
from counter_uas.data.copy_paste import (
    generate_copy_paste_records,
    sample_hard_negatives,
    synthesize_copy_paste_image,
)
from counter_uas.data.dataset_builder import (
    build_yolo_dataset,
    prepare_ir_specialist_records,
    prepare_rgb_ir_unified_records,
    prepare_rgb_unified_records,
)
from counter_uas.data.leakage_audit import (
    DINOv2Extractor,
    assign_clean_group_splits,
    cluster_near_duplicates,
    compute_leakage_metrics,
    find_duplicate_edges,
    run_leakage_audit,
)
from counter_uas.data.manifold_viz import (
    plot_leakage_audit,
    plot_tsne_drone_vs_bird,
    plot_tsne_rgb_vs_ir,
)
from counter_uas.data.schema import (
    CLASS_NAMES,
    BBox,
    ImageRecord,
    TrackingSequenceRecord,
    assign_size_bucket,
    compute_area_ratio,
    load_manifest,
    save_manifest,
    xywh_to_yolo_xywhn,
    xyxy_to_yolo_xywhn,
    yolo_xywhn_to_xyxy,
)

__all__ = [
    "CLASS_NAMES",
    "BBox",
    "DINOv2Extractor",
    "ImageRecord",
    "TrackingSequenceRecord",
    "assign_clean_group_splits",
    "assign_size_bucket",
    "build_yolo_dataset",
    "cluster_near_duplicates",
    "compute_area_ratio",
    "compute_leakage_metrics",
    "convert_anti_uav",
    "convert_det_fly",
    "convert_dut_anti_uav",
    "convert_mendeley_drone_bird",
    "find_duplicate_edges",
    "generate_copy_paste_records",
    "load_manifest",
    "plot_leakage_audit",
    "plot_tsne_drone_vs_bird",
    "plot_tsne_rgb_vs_ir",
    "prepare_ir_specialist_records",
    "prepare_rgb_ir_unified_records",
    "prepare_rgb_unified_records",
    "run_leakage_audit",
    "sample_hard_negatives",
    "save_manifest",
    "synthesize_copy_paste_image",
    "xywh_to_yolo_xywhn",
    "xyxy_to_yolo_xywhn",
    "yolo_xywhn_to_xyxy",
]
