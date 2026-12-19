"""Exp 1 leakage delta-mAP proof and Week 1 per-source baseline evaluation runners.

Both runners consume the Parquet manifests and symlinked YOLO datasets produced by
``counter_uas.data.run_exp1`` and the weights produced by ``counter_uas.detection.trainer``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from counter_uas.detection.evaluator import (
    DEFAULT_CLASS_NAMES,
    evaluate_ultralytics_model,
    flatten_metrics_row,
    plot_confusion_matrix,
    save_evaluation_results,
)


def safe_stem(image_id: str) -> str:
    """Mirror ``counter_uas.data.dataset_builder._safe_stem`` (symlink naming in YOLO dirs)."""
    return image_id.replace("/", "_").replace("\\", "_").replace(" ", "_")


def yolo_image_path(dataset_dir: Path, split: str, image_id: str, source_path: str) -> Path:
    """Resolve the symlinked YOLO image path for a manifest row."""
    ext = Path(source_path).suffix or ".jpg"
    return dataset_dir / "images" / split / f"{safe_stem(image_id)}{ext}"


def write_subset_yaml(
    image_paths: list[Path],
    output_dir: Path,
    subset_name: str,
    names: dict[int, str] | None = None,
) -> Path:
    """Write an Ultralytics data.yaml whose ``test`` split is an explicit image list file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    list_path = output_dir / f"{subset_name}.txt"
    list_path.write_text("\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8")
    yaml_path = output_dir / f"{subset_name}.yaml"
    payload = {
        "path": str(output_dir),
        "test": str(list_path),
        "names": {int(k): str(v) for k, v in (names or DEFAULT_CLASS_NAMES).items()},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def compute_leakage_subsets(
    naive_df: pd.DataFrame,
    clean_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Partition test images by group-level contamination w.r.t. the *naive* train split.

    ``naive_df`` holds original Mendeley splits; ``clean_df`` holds DINOv2 ``group_id`` and the
    re-done GroupShuffleSplit. Rows are joined on ``image_id``.

    Returns
    -------
    dict with:
      - ``naive_test_all``: original test split.
      - ``naive_test_contaminated``: original test images whose near-duplicate group has >= 1
        member in the original train split (leaked).
      - ``naive_test_leakfree``: original test images whose group never appears in original train.
      - ``clean_test``: re-split clean test set.
      - ``common_heldout``: clean-test images whose group never appears in naive train either,
        i.e. unseen at group level by BOTH models (fair cross-evaluation set).
    """
    groups = clean_df[["image_id", "group_id"]].rename(columns={"group_id": "gid"})
    naive = naive_df.merge(groups, on="image_id", how="left", validate="one_to_one")
    if naive["gid"].isna().any():
        missing = int(naive["gid"].isna().sum())
        raise ValueError(f"{missing} naive images missing from clean manifest group mapping")

    naive_train_groups = set(naive.loc[naive["split"] == "train", "gid"].astype(str))
    naive_test = naive[naive["split"] == "test"].copy()
    contaminated_mask = naive_test["gid"].astype(str).isin(naive_train_groups)

    clean_test = clean_df[clean_df["split"] == "test"].copy()
    common_mask = ~clean_test["group_id"].astype(str).isin(naive_train_groups)

    return {
        "naive_test_all": naive_test.drop(columns=["gid"]),
        "naive_test_contaminated": naive_test[contaminated_mask].drop(columns=["gid"]),
        "naive_test_leakfree": naive_test[~contaminated_mask].drop(columns=["gid"]),
        "clean_test": clean_test,
        "common_heldout": clean_test[common_mask],
    }


def _eval_one(
    *,
    weights: Path,
    data_yaml: Path,
    model_name: str,
    eval_set: str,
    imgsz: int,
    batch: int,
    device: str | None,
    conf: float,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = evaluate_ultralytics_model(
        weights_path=weights,
        data_yaml=data_yaml,
        split="test",
        imgsz=imgsz,
        conf_threshold=conf,
        batch=batch,
        device=device,
    )
    row = flatten_metrics_row(metrics, model_name=model_name, dataset_name=eval_set)
    if extra:
        row = {**extra, **row}
    metrics["eval_set"] = eval_set
    metrics["model_name"] = model_name
    return row, metrics


def run_leakage_delta(
    *,
    naive_weights: Path,
    clean_weights: Path,
    naive_manifest: Path,
    clean_manifest: Path,
    naive_dataset_dir: Path,
    clean_dataset_dir: Path,
    dut_data_yaml: Path | None,
    output_csv: Path,
    output_json: Path | None,
    work_dir: Path,
    imgsz: int = 640,
    batch: int = 32,
    device: str | None = None,
    conf: float = 0.25,
) -> list[dict[str, Any]]:
    """Evaluate naive vs clean Mendeley models on contaminated / leak-free / external test sets."""
    naive_df = pd.read_parquet(naive_manifest)
    clean_df = pd.read_parquet(clean_manifest)
    subsets = compute_leakage_subsets(naive_df, clean_df)

    yamls: dict[str, Path] = {}
    subset_sizes: dict[str, int] = {}
    for name, df in subsets.items():
        ds_dir = clean_dataset_dir if name in {"clean_test", "common_heldout"} else naive_dataset_dir
        paths = [
            yolo_image_path(ds_dir, "test", str(r.image_id), str(r.path))
            for r in df.itertuples(index=False)
        ]
        subset_sizes[name] = len(paths)
        if paths:
            yamls[name] = write_subset_yaml(paths, work_dir, name)

    plan: list[tuple[str, Path, str]] = [
        ("yolo26s_mendeley_naive", naive_weights, "naive_test_all"),
        ("yolo26s_mendeley_naive", naive_weights, "naive_test_contaminated"),
        ("yolo26s_mendeley_naive", naive_weights, "naive_test_leakfree"),
        ("yolo26s_mendeley_naive", naive_weights, "common_heldout"),
        ("yolo26s_mendeley_clean", clean_weights, "clean_test"),
        ("yolo26s_mendeley_clean", clean_weights, "common_heldout"),
    ]
    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    for model_name, weights, eval_set in plan:
        if eval_set not in yamls:
            continue
        row, metrics = _eval_one(
            weights=weights,
            data_yaml=yamls[eval_set],
            model_name=model_name,
            eval_set=eval_set,
            imgsz=imgsz,
            batch=batch,
            device=device,
            conf=conf,
        )
        rows.append(row)
        raw.append(metrics)

    if dut_data_yaml is not None and dut_data_yaml.exists():
        for model_name, weights in (
            ("yolo26s_mendeley_naive", naive_weights),
            ("yolo26s_mendeley_clean", clean_weights),
        ):
            row, metrics = _eval_one(
                weights=weights,
                data_yaml=dut_data_yaml,
                model_name=model_name,
                eval_set="dut_test_external",
                imgsz=imgsz,
                batch=batch,
                device=device,
                conf=conf,
            )
            rows.append(row)
            raw.append(metrics)

    save_evaluation_results(
        rows=rows,
        output_csv=output_csv,
        raw_metrics={"subset_sizes": subset_sizes, "evaluations": raw},
        output_json=output_json,
    )
    return rows


def run_baseline_eval(
    *,
    weights: Path,
    manifest: Path,
    dataset_dir: Path,
    output_csv: Path,
    output_json: Path | None,
    confusion_png: Path | None,
    work_dir: Path,
    model_name: str = "yolo26s_rgb_unified",
    sources: tuple[str, ...] = ("dut_anti_uav", "mendeley", "det_fly", "anti_uav"),
    imgsz: int = 1280,
    batch: int = 16,
    device: str | None = None,
    conf: float = 0.25,
) -> list[dict[str, Any]]:
    """Evaluate a trained baseline on the full test split and per-source clean test subsets."""
    df = pd.read_parquet(manifest)
    test_df = df[df["split"] == "test"]

    eval_sets: dict[str, pd.DataFrame] = {"rgb_unified_test_all": test_df}
    for src in sources:
        sub = test_df[test_df["source_dataset"] == src]
        if not sub.empty:
            eval_sets[f"{src}_test"] = sub

    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    for eval_set, sub in eval_sets.items():
        paths = [
            yolo_image_path(dataset_dir, "test", str(r.image_id), str(r.path))
            for r in sub.itertuples(index=False)
        ]
        yaml_path = write_subset_yaml(paths, work_dir, eval_set)
        row, metrics = _eval_one(
            weights=weights,
            data_yaml=yaml_path,
            model_name=model_name,
            eval_set=eval_set,
            imgsz=imgsz,
            batch=batch,
            device=device,
            conf=conf,
        )
        rows.append(row)
        raw.append(metrics)
        if confusion_png is not None and eval_set == "rgb_unified_test_all":
            cm = metrics["confusion_matrix"]
            plot_confusion_matrix(
                cm["matrix"],
                cm["labels"],
                confusion_png,
                title=f"YOLO26s rgb_unified - test (conf={conf}, IoU=0.5)",
            )

    save_evaluation_results(rows=rows, output_csv=output_csv, raw_metrics=raw, output_json=output_json)
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 1 leakage delta-mAP and Week 1 baseline eval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_leak = sub.add_parser("leakage-delta", help="Naive vs clean Mendeley delta-mAP proof")
    p_leak.add_argument("--naive-weights", type=Path, required=True)
    p_leak.add_argument("--clean-weights", type=Path, required=True)
    p_leak.add_argument("--naive-manifest", type=Path, required=True)
    p_leak.add_argument("--clean-manifest", type=Path, required=True)
    p_leak.add_argument("--naive-dataset-dir", type=Path, required=True)
    p_leak.add_argument("--clean-dataset-dir", type=Path, required=True)
    p_leak.add_argument("--dut-data", type=Path, default=None)
    p_leak.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp1_leakage_delta_map.csv"))
    p_leak.add_argument("--output-json", type=Path, default=Path("experiments/results/exp1_leakage_delta_map.json"))
    p_leak.add_argument("--work-dir", type=Path, required=True)
    p_leak.add_argument("--imgsz", type=int, default=640)
    p_leak.add_argument("--batch", type=int, default=32)
    p_leak.add_argument("--device", type=str, default=None)
    p_leak.add_argument("--conf", type=float, default=0.25)

    p_base = sub.add_parser("baseline-eval", help="Per-source stratified eval of the baseline")
    p_base.add_argument("--weights", type=Path, required=True)
    p_base.add_argument("--manifest", type=Path, required=True)
    p_base.add_argument("--dataset-dir", type=Path, required=True)
    p_base.add_argument("--output-csv", type=Path, default=Path("experiments/results/week1_baseline_yolo26s.csv"))
    p_base.add_argument("--output-json", type=Path, default=Path("experiments/results/week1_baseline_yolo26s.json"))
    p_base.add_argument("--confusion-png", type=Path, default=Path("experiments/figures/week1_baseline_confusion_matrix.png"))
    p_base.add_argument("--work-dir", type=Path, required=True)
    p_base.add_argument("--model-name", type=str, default="yolo26s_rgb_unified")
    p_base.add_argument("--imgsz", type=int, default=1280)
    p_base.add_argument("--batch", type=int, default=16)
    p_base.add_argument("--device", type=str, default=None)
    p_base.add_argument("--conf", type=float, default=0.25)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "leakage-delta":
        rows = run_leakage_delta(
            naive_weights=args.naive_weights,
            clean_weights=args.clean_weights,
            naive_manifest=args.naive_manifest,
            clean_manifest=args.clean_manifest,
            naive_dataset_dir=args.naive_dataset_dir,
            clean_dataset_dir=args.clean_dataset_dir,
            dut_data_yaml=args.dut_data,
            output_csv=args.output_csv,
            output_json=args.output_json,
            work_dir=args.work_dir,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
        )
    else:
        rows = run_baseline_eval(
            weights=args.weights,
            manifest=args.manifest,
            dataset_dir=args.dataset_dir,
            output_csv=args.output_csv,
            output_json=args.output_json,
            confusion_png=args.confusion_png,
            work_dir=args.work_dir,
            model_name=args.model_name,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
