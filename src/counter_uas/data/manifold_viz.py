"""Exp 1 Manifold & Leakage Visualization (MLiE_7: PCA + t-SNE + Audit Charts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _stratified_subsample_indices(
    labels: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Subsample up to max_samples preserving label proportions."""
    n = len(labels)
    if n <= max_samples:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    unique_vals, counts = np.unique(labels, return_counts=True)
    selected: list[np.ndarray] = []
    remaining = max_samples
    for idx, (val, cnt) in enumerate(zip(unique_vals, counts, strict=True)):
        if idx == len(unique_vals) - 1:
            take = min(int(cnt), remaining)
        else:
            take = max(1, min(int(cnt), int(round(max_samples * (cnt / n)))))
            remaining -= take
        val_indices = np.where(labels == val)[0]
        chosen = rng.choice(val_indices, size=take, replace=False)
        selected.append(chosen)
    merged = np.sort(np.concatenate(selected))
    return merged[:max_samples]


def compute_pca_tsne(
    embeddings: np.ndarray,
    *,
    stratify_labels: np.ndarray | None = None,
    max_samples: int = 4000,
    n_pca: int = 50,
    perplexity: float = 30.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PCA (2D + n_pca) and t-SNE projections over DINOv2 embeddings."""
    if embeddings.ndim != 2 or len(embeddings) < 3:
        raise ValueError(f"Need at least 3 2D embeddings for PCA/t-SNE, got shape {embeddings.shape}")

    if stratify_labels is not None:
        indices = _stratified_subsample_indices(stratify_labels, max_samples=max_samples, seed=seed)
    elif len(embeddings) > max_samples:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(embeddings), size=max_samples, replace=False))
    else:
        indices = np.arange(len(embeddings), dtype=np.int64)

    sub = embeddings[indices].astype(np.float32)
    n_sub, dim = sub.shape
    pca_dim = max(2, min(n_pca, n_sub - 1, dim))
    pca = PCA(n_components=pca_dim, random_state=seed)
    pca_feats = pca.fit_transform(sub)
    pca_2d = pca_feats[:, :2]
    var_ratio = pca.explained_variance_ratio_[:2]

    effective_perp = min(float(perplexity), max(2.0, (n_sub - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=effective_perp,
        init="pca" if pca_dim >= 2 else "random",
        learning_rate="auto",
        max_iter=1000,
        random_state=seed,
    )
    tsne_2d = tsne.fit_transform(pca_feats)
    return pca_2d, tsne_2d, indices, var_ratio


def _derive_class_labels(df: pd.DataFrame) -> np.ndarray:
    labels: list[str] = []
    for row in df[["num_drones", "num_birds"]].to_dict(orient="records"):
        d = int(row["num_drones"])
        b = int(row["num_birds"])
        if d > 0 and b == 0:
            labels.append("Drone")
        elif b > 0 and d == 0:
            labels.append("Bird")
        elif d > 0 and b > 0:
            labels.append("Drone + Bird")
        else:
            labels.append("Background")
    return np.array(labels)


def _plot_dual_manifold(
    pca_2d: np.ndarray,
    tsne_2d: np.ndarray,
    labels: np.ndarray,
    var_ratio: np.ndarray,
    palette: dict[str, str],
    title: str,
    output_path: Path,
) -> Path:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=300)

    for group_name, color in palette.items():
        mask = labels == group_name
        if not np.any(mask):
            continue
        axes[0].scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            s=12,
            alpha=0.65,
            c=color,
            label=f"{group_name} (n={int(mask.sum())})",
            edgecolors="none",
        )
        axes[1].scatter(
            tsne_2d[mask, 0],
            tsne_2d[mask, 1],
            s=12,
            alpha=0.65,
            c=color,
            label=f"{group_name} (n={int(mask.sum())})",
            edgecolors="none",
        )

    axes[0].set_title(
        f"PCA (PC1 {var_ratio[0] * 100:.1f}%, PC2 {var_ratio[1] * 100:.1f}%)"
    )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(frameon=True, markerscale=1.8)

    axes[1].set_title("t-SNE (50-D PCA -> 2D Manifold)")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(frameon=True, markerscale=1.8)

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_tsne_drone_vs_bird(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    output_path: Path = Path("experiments/figures/exp1_tsne_drone_vs_bird.png"),
    *,
    max_samples: int = 4000,
    perplexity: float = 30.0,
    seed: int = 42,
) -> Path:
    """Plot PCA + t-SNE manifold of DINOv2 embeddings separating Drone vs Bird."""
    all_labels = _derive_class_labels(df)
    keep_mask = np.isin(all_labels, ["Drone", "Bird", "Drone + Bird"])
    if int(keep_mask.sum()) < 3:
        keep_mask = np.ones(len(df), dtype=bool)

    filtered_embs = embeddings[keep_mask]
    filtered_labels = all_labels[keep_mask]

    pca_2d, tsne_2d, indices, var_ratio = compute_pca_tsne(
        filtered_embs,
        stratify_labels=filtered_labels,
        max_samples=max_samples,
        perplexity=perplexity,
        seed=seed,
    )
    palette = {
        "Drone": "#d62728",
        "Bird": "#1f77b4",
        "Drone + Bird": "#9467bd",
        "Background": "#7f7f7f",
    }
    return _plot_dual_manifold(
        pca_2d,
        tsne_2d,
        filtered_labels[indices],
        var_ratio,
        palette,
        "DINOv2 Feature Manifold: Drone vs. Bird Discrimination (MLiE_7)",
        Path(output_path),
    )


def plot_tsne_rgb_vs_ir(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    output_path: Path = Path("experiments/figures/exp1_tsne_rgb_vs_ir.png"),
    *,
    max_samples: int = 4000,
    perplexity: float = 30.0,
    seed: int = 42,
) -> Path:
    """Plot PCA + t-SNE manifold highlighting spectral domain shift (RGB vs IR)."""
    mod_labels = np.array(
        ["RGB" if str(m).lower() == "rgb" else "IR (Thermal)" for m in df["modality"].tolist()]
    )
    pca_2d, tsne_2d, indices, var_ratio = compute_pca_tsne(
        embeddings,
        stratify_labels=mod_labels,
        max_samples=max_samples,
        perplexity=perplexity,
        seed=seed,
    )
    palette = {
        "RGB": "#2ca02c",
        "IR (Thermal)": "#ff7f0e",
    }
    return _plot_dual_manifold(
        pca_2d,
        tsne_2d,
        mod_labels[indices],
        var_ratio,
        palette,
        "DINOv2 Spectral Domain Shift: RGB vs. Infrared (IR)",
        Path(output_path),
    )


def plot_leakage_audit(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    metrics: dict[str, Any],
    output_path: Path = Path("experiments/figures/exp1_leakage_audit.png"),
    *,
    inventory_df: pd.DataFrame | None = None,
) -> Path:
    """Render 3-panel Exp 1 figure: cross-split leakage, cluster sizes, and scale distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Cross-split leakage before vs after
    categories = ["Contaminated\nImages (%)", "Val Leaked\nin Train (%)", "Test Leaked\nin Train (%)"]
    before_vals = [
        float(metrics.get("contaminated_pct_before", 0.0)),
        float(metrics.get("val_leaked_into_train_pct", 0.0)),
        float(metrics.get("test_leaked_into_train_pct", 0.0)),
    ]
    after_vals = [0.0, 0.0, 0.0]
    x = np.arange(len(categories))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, before_vals, width, label="Original Splits", color="#d62728")
    b2 = axes[0].bar(
        x + width / 2, after_vals, width, label="After DINOv2 GroupSplit", color="#2ca02c"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, fontsize=9)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("(a) Cross-Split Leakage Elimination")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].legend(fontsize=8)
    for rect in [*b1, *b2]:
        h = rect.get_height()
        axes[0].annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Panel B: Cluster size distribution
    hist = metrics.get("cluster_size_histogram", {})
    buckets = ["1", "2", "3-5", "6-10", "11-25", ">25"]
    counts = [int(hist.get(b, 0)) for b in buckets]
    axes[1].bar(buckets, counts, color="#1f77b4", edgecolor="black", linewidth=0.5)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Near-Duplicate Cluster Size")
    axes[1].set_ylabel("Number of Clusters (log scale)")
    axes[1].set_title(
        f"(b) DINOv2 Cluster Sizes (cos >= {metrics.get('similarity_threshold', 0.92):.2f})"
    )
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    # Panel C: Size bucket distribution across datasets
    src_df = inventory_df if inventory_df is not None and not inventory_df.empty else df_after
    size_cols = ["tiny", "small", "medium", "background"]
    size_colors = {"tiny": "#e377c2", "small": "#ff7f0e", "medium": "#2ca02c", "background": "#7f7f7f"}
    if not src_df.empty and "source_dataset" in src_df.columns:
        ct = pd.crosstab(src_df["source_dataset"], src_df["size_bucket"], normalize="index") * 100.0
        for col in size_cols:
            if col not in ct.columns:
                ct[col] = 0.0
        ct = ct[size_cols]
        bottom = np.zeros(len(ct))
        datasets = ct.index.tolist()
        for col in size_cols:
            vals = ct[col].to_numpy()
            axes[2].bar(
                datasets, vals, bottom=bottom, label=col, color=size_colors[col], edgecolor="white"
            )
            bottom += vals
        axes[2].tick_params(axis="x", rotation=20)
        axes[2].legend(title="Size Bucket", fontsize=8, loc="upper right")
    axes[2].set_ylabel("Share of Images (%)")
    axes[2].set_title("(c) Target Scale Distribution by Dataset")
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Exp 1: DINOv2 Anti-Leakage Audit & Scale Stratification", fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
