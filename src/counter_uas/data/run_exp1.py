"""End-to-end Exp 1 pipeline: convert datasets, audit leakage, plot manifolds, and build YOLO regimes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from counter_uas.data.converters import (
    convert_anti_uav,
    convert_det_fly,
    convert_dut_anti_uav,
    convert_mendeley_drone_bird,
)
from counter_uas.data.dataset_builder import (
    build_yolo_dataset,
    prepare_ir_specialist_records,
    prepare_rgb_ir_unified_records,
    prepare_rgb_unified_records,
)
from counter_uas.data.leakage_audit import (
    DINOv2Extractor,
    EmbeddingExtractor,
    load_or_extract_embeddings,
    run_leakage_audit,
)
from counter_uas.data.manifold_viz import (
    plot_leakage_audit,
    plot_tsne_drone_vs_bird,
    plot_tsne_rgb_vs_ir,
)
from counter_uas.data.schema import (
    CLASS_NAMES,
    ImageRecord,
    dataframe_to_records,
    records_to_dataframe,
    save_manifest,
)

app = typer.Typer(help="Exp 1 data conversion, DINOv2 leakage audit, and dataset builder.")
console = Console()


def _resolve_dataset_dir(
    raw_dir: Path, override: Path | None, candidates: tuple[str, ...]
) -> Path | None:
    if override is not None:
        return override if override.exists() else None
    if not raw_dir.exists():
        return None
    by_lower = {p.name.lower(): p for p in raw_dir.iterdir() if p.is_dir()}
    for name in candidates:
        match = by_lower.get(name.lower())
        if match is not None:
            return match
    return None


def compute_dataset_inventory(df: pd.DataFrame, stage_label: str = "raw_converted") -> pd.DataFrame:
    """Summarize image, class, and size-bucket counts per dataset, modality, and split."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "stage",
                "source_dataset",
                "modality",
                "split",
                "num_images",
                "num_drones",
                "num_birds",
                "tiny",
                "small",
                "medium",
                "background",
            ]
        )
    grouped = (
        df.groupby(["source_dataset", "modality", "split"], dropna=False)
        .agg(
            num_images=("image_id", "count"),
            num_drones=("num_drones", "sum"),
            num_birds=("num_birds", "sum"),
            tiny=("size_bucket", lambda s: int((s == "tiny").sum())),
            small=("size_bucket", lambda s: int((s == "small").sum())),
            medium=("size_bucket", lambda s: int((s == "medium").sum())),
            background=("size_bucket", lambda s: int((s == "background").sum())),
        )
        .reset_index()
    )
    grouped.insert(0, "stage", stage_label)
    return grouped


def _stratified_sample_for_manifold(
    df: pd.DataFrame,
    max_per_group: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample balanced rows across (source_dataset, modality) for fast manifold plotting."""
    if df.empty:
        return df
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _, sub_df in df.groupby(["source_dataset", "modality"], sort=True):
        if len(sub_df) <= max_per_group:
            parts.append(sub_df)
        else:
            idx = sorted(rng.choice(len(sub_df), size=max_per_group, replace=False).tolist())
            parts.append(sub_df.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def run_exp1_pipeline(
    *,
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    results_dir: Path = Path("experiments/results"),
    figures_dir: Path = Path("experiments/figures"),
    cache_dir: Path = Path("cache"),
    dut_dir: Path | None = None,
    mendeley_dir: Path | None = None,
    det_fly_dir: Path | None = None,
    anti_uav_dir: Path | None = None,
    similarity_threshold: float = 0.92,
    batch_size: int = 128,
    anti_uav_stride: int = 12,
    anti_uav_eval_stride: int = 5,
    copy_paste_ratio: float = 0.25,
    hard_negative_ratio: float = 0.08,
    max_per_source_train: int | None = None,
    seed: int = 42,
    use_symlinks: bool = True,
    build_yolo: bool = True,
    generate_figures: bool = True,
    extractor: EmbeddingExtractor | Callable[[Sequence[Path]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Execute the full Exp 1 data pipeline and return artifact paths and audit metrics."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    resolved_dut = _resolve_dataset_dir(
        raw_dir, dut_dir, ("dut_anti_uav", "dut-anti-uav", "dut")
    )
    resolved_mendeley = _resolve_dataset_dir(
        raw_dir,
        mendeley_dir,
        ("mendeley_drone_bird", "mendeley", "drone_vs_bird", "drone-vs-bird"),
    )
    resolved_det_fly = _resolve_dataset_dir(raw_dir, det_fly_dir, ("det_fly", "det-fly", "detfly"))
    resolved_anti_uav = _resolve_dataset_dir(
        raw_dir, anti_uav_dir, ("anti_uav", "anti-uav", "antiuav", "anti-uav410")
    )

    dut_records: list[ImageRecord] = []
    if resolved_dut is not None:
        dut_records, _ = convert_dut_anti_uav(
            resolved_dut, tracking_manifest_out=manifests_dir / "dut_tracking.parquet"
        )
        save_manifest(dut_records, manifests_dir / "dut_anti_uav.parquet")

    mendeley_naive_records: list[ImageRecord] = []
    if resolved_mendeley is not None:
        mendeley_naive_records = convert_mendeley_drone_bird(resolved_mendeley)
        save_manifest(mendeley_naive_records, manifests_dir / "mendeley_naive.parquet")

    det_fly_records: list[ImageRecord] = []
    if resolved_det_fly is not None:
        det_fly_records = convert_det_fly(resolved_det_fly, seed=seed)
        save_manifest(det_fly_records, manifests_dir / "det_fly.parquet")

    anti_uav_records: list[ImageRecord] = []
    if resolved_anti_uav is not None:
        anti_uav_records = convert_anti_uav(
            resolved_anti_uav,
            train_frame_stride=anti_uav_stride,
            val_test_frame_stride=anti_uav_eval_stride,
            hard_negative_absent_ratio=hard_negative_ratio,
            extracted_frames_dir=processed_dir / "_anti_uav_frames",
            seed=seed,
        )
        save_manifest(anti_uav_records, manifests_dir / "anti_uav.parquet")

    all_raw_records = [
        *dut_records,
        *mendeley_naive_records,
        *det_fly_records,
        *anti_uav_records,
    ]
    if not all_raw_records:
        raise RuntimeError(f"No datasets found under raw_dir={raw_dir}")

    raw_df = records_to_dataframe(all_raw_records)
    inventory_parts = [compute_dataset_inventory(raw_df, stage_label="raw_converted")]

    active_extractor = extractor or DINOv2Extractor(batch_size=batch_size, cache_dir=cache_dir)

    # Exp 1 Leakage Audit on Mendeley
    mendeley_clean_records: list[ImageRecord] = []
    audit_metrics: dict[str, Any] = {}
    mendeley_before_df = records_to_dataframe(mendeley_naive_records)
    mendeley_clean_df = pd.DataFrame()
    mendeley_embs = np.empty((0, 0), dtype=np.float32)

    if not mendeley_before_df.empty:
        mendeley_clean_df, audit_metrics, mendeley_embs = run_leakage_audit(
            mendeley_before_df,
            extractor=active_extractor,
            cache_npy_path=cache_dir / "mendeley_dinov2_small.npy",
            threshold=similarity_threshold,
            seed=seed,
            output_json=results_dir / "exp1_leakage_audit.json",
            output_csv=results_dir / "exp1_leakage_audit.csv",
        )
        save_manifest(mendeley_clean_df, manifests_dir / "mendeley_clean.parquet")
        mendeley_clean_records = dataframe_to_records(mendeley_clean_df)
        inventory_parts.append(
            compute_dataset_inventory(mendeley_clean_df, stage_label="mendeley_clean")
        )

    cleaned_all_records = [
        *dut_records,
        *mendeley_clean_records,
        *det_fly_records,
        *anti_uav_records,
    ]
    cleaned_all_df = records_to_dataframe(cleaned_all_records)
    save_manifest(cleaned_all_df, manifests_dir / "all_clean.parquet")

    # Build unified training regimes
    rgb_unified_records = prepare_rgb_unified_records(
        cleaned_all_records,
        copy_paste_dir=processed_dir / "_copy_paste_birds",
        copy_paste_ratio=copy_paste_ratio,
        hard_negative_ratio=hard_negative_ratio,
        max_per_source_train=max_per_source_train,
        seed=seed,
    )
    if rgb_unified_records:
        rgb_unified_df = records_to_dataframe(rgb_unified_records)
        save_manifest(rgb_unified_df, manifests_dir / "rgb_unified.parquet")
        inventory_parts.append(compute_dataset_inventory(rgb_unified_df, stage_label="rgb_unified"))

    ir_records = prepare_ir_specialist_records(cleaned_all_records)
    if ir_records:
        ir_df = records_to_dataframe(ir_records)
        save_manifest(ir_df, manifests_dir / "ir_specialist.parquet")
        inventory_parts.append(compute_dataset_inventory(ir_df, stage_label="ir_specialist"))

    rgb_ir_records = prepare_rgb_ir_unified_records(rgb_unified_records, ir_records, seed=seed)
    if rgb_ir_records and ir_records:
        rgb_ir_df = records_to_dataframe(rgb_ir_records)
        save_manifest(rgb_ir_df, manifests_dir / "rgb_ir_unified.parquet")
        inventory_parts.append(compute_dataset_inventory(rgb_ir_df, stage_label="rgb_ir_unified"))

    inventory_df = pd.concat(inventory_parts, ignore_index=True)
    inventory_csv = results_dir / "exp1_dataset_inventory.csv"
    inventory_df.to_csv(inventory_csv, index=False)

    built_yamls: dict[str, Path] = {}
    if build_yolo:
        if mendeley_naive_records:
            built_yamls["mendeley_naive"] = build_yolo_dataset(
                mendeley_naive_records,
                processed_dir,
                dataset_name="mendeley_naive",
                names=CLASS_NAMES,
                use_symlinks=use_symlinks,
            )
        if mendeley_clean_records:
            built_yamls["mendeley_clean"] = build_yolo_dataset(
                mendeley_clean_records,
                processed_dir,
                dataset_name="mendeley_clean",
                names=CLASS_NAMES,
                use_symlinks=use_symlinks,
            )
        if rgb_unified_records:
            built_yamls["rgb_unified"] = build_yolo_dataset(
                rgb_unified_records,
                processed_dir,
                dataset_name="rgb_unified",
                names=CLASS_NAMES,
                use_symlinks=use_symlinks,
            )
        if ir_records:
            built_yamls["ir_specialist"] = build_yolo_dataset(
                ir_records,
                processed_dir,
                dataset_name="ir_specialist",
                names={0: "drone"},
                use_symlinks=use_symlinks,
            )
        if rgb_ir_records and ir_records:
            built_yamls["rgb_ir_unified"] = build_yolo_dataset(
                rgb_ir_records,
                processed_dir,
                dataset_name="rgb_ir_unified",
                names=CLASS_NAMES,
                use_symlinks=use_symlinks,
            )

    generated_figures: dict[str, Path] = {}
    if generate_figures:
        if not mendeley_clean_df.empty and audit_metrics:
            generated_figures["leakage_audit"] = plot_leakage_audit(
                mendeley_before_df,
                mendeley_clean_df,
                audit_metrics,
                output_path=figures_dir / "exp1_leakage_audit.png",
                inventory_df=raw_df,
            )

        # Manifold visualization across sampled datasets/modalities
        manifold_df = _stratified_sample_for_manifold(cleaned_all_df, max_per_group=800, seed=seed)
        if len(manifold_df) >= 3:
            manifold_paths = [Path(p) for p in manifold_df["path"].tolist()]
            manifold_embs = load_or_extract_embeddings(
                manifold_paths,
                extractor=active_extractor,
                cache_npy_path=cache_dir / "manifold_sample_dinov2_small.npy",
            )
            generated_figures["tsne_drone_vs_bird"] = plot_tsne_drone_vs_bird(
                manifold_embs,
                manifold_df,
                output_path=figures_dir / "exp1_tsne_drone_vs_bird.png",
                seed=seed,
            )
            if manifold_df["modality"].nunique() >= 2:
                generated_figures["tsne_rgb_vs_ir"] = plot_tsne_rgb_vs_ir(
                    manifold_embs,
                    manifold_df,
                    output_path=figures_dir / "exp1_tsne_rgb_vs_ir.png",
                    seed=seed,
                )

    return {
        "inventory_csv": inventory_csv,
        "audit_metrics": audit_metrics,
        "built_yamls": built_yamls,
        "generated_figures": generated_figures,
    }


@app.command()
def main(
    raw_dir: Annotated[
        Path, typer.Option(help="Root directory containing raw datasets.")
    ] = Path("data/raw"),
    processed_dir: Annotated[
        Path, typer.Option(help="Output directory for YOLO datasets and symlinks.")
    ] = Path("data/processed"),
    manifests_dir: Annotated[
        Path, typer.Option(help="Output directory for Parquet manifests.")
    ] = Path("data/manifests"),
    results_dir: Annotated[
        Path, typer.Option(help="Output directory for Exp 1 CSV/JSON tables.")
    ] = Path("experiments/results"),
    figures_dir: Annotated[
        Path, typer.Option(help="Output directory for Exp 1 PNG figures.")
    ] = Path("experiments/figures"),
    cache_dir: Annotated[
        Path, typer.Option(help="Cache directory for DINOv2 weights/npy.")
    ] = Path("cache"),
    dut_dir: Annotated[Path | None, typer.Option(help="Override path to DUT Anti-UAV.")] = None,
    mendeley_dir: Annotated[
        Path | None, typer.Option(help="Override path to Mendeley Drone vs Bird.")
    ] = None,
    det_fly_dir: Annotated[Path | None, typer.Option(help="Override path to Det-Fly.")] = None,
    anti_uav_dir: Annotated[Path | None, typer.Option(help="Override path to Anti-UAV.")] = None,
    similarity_threshold: Annotated[
        float, typer.Option(help="DINOv2 cosine similarity threshold.")
    ] = 0.92,
    batch_size: Annotated[int, typer.Option(help="DINOv2 batch size.")] = 128,
    anti_uav_stride: Annotated[
        int, typer.Option(help="Frame stride for Anti-UAV train split.")
    ] = 12,
    anti_uav_eval_stride: Annotated[
        int, typer.Option(help="Frame stride for Anti-UAV val/test detection splits.")
    ] = 5,
    copy_paste_ratio: Annotated[
        float, typer.Option(help="Ratio of train copy-paste small birds.")
    ] = 0.25,
    hard_negative_ratio: Annotated[
        float, typer.Option(help="Target train hard-negative ratio.")
    ] = 0.08,
    max_per_source_train: Annotated[
        int | None, typer.Option(help="Optional cap on train images per source dataset.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    skip_yolo_build: Annotated[
        bool, typer.Option(help="Skip building YOLO symlinked datasets.")
    ] = False,
    skip_figures: Annotated[bool, typer.Option(help="Skip generating PNG figures.")] = False,
) -> None:
    """Run Exp 1 end-to-end: convert, audit leakage, visualize manifolds, and build datasets."""
    summary = run_exp1_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        results_dir=results_dir,
        figures_dir=figures_dir,
        cache_dir=cache_dir,
        dut_dir=dut_dir,
        mendeley_dir=mendeley_dir,
        det_fly_dir=det_fly_dir,
        anti_uav_dir=anti_uav_dir,
        similarity_threshold=similarity_threshold,
        batch_size=batch_size,
        anti_uav_stride=anti_uav_stride,
        anti_uav_eval_stride=anti_uav_eval_stride,
        copy_paste_ratio=copy_paste_ratio,
        hard_negative_ratio=hard_negative_ratio,
        max_per_source_train=max_per_source_train,
        seed=seed,
        build_yolo=not skip_yolo_build,
        generate_figures=not skip_figures,
    )

    table = Table(title="Exp 1 Pipeline Summary")
    table.add_column("Artifact / Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Inventory CSV", str(summary["inventory_csv"]))
    for name, path in summary["built_yamls"].items():
        table.add_row(f"YOLO Dataset ({name})", str(path))
    for name, path in summary["generated_figures"].items():
        table.add_row(f"Figure ({name})", str(path))
    if summary["audit_metrics"]:
        m = summary["audit_metrics"]
        table.add_row(
            "Contaminated Before (%)",
            f"{m.get('contaminated_images_before', 0)} ({m.get('contaminated_pct_before', 0.0)}%)",
        )
        table.add_row("Cross-Split After", str(m.get("cross_split_clusters_after", 0)))
    console.print(table)


if __name__ == "__main__":
    app()
