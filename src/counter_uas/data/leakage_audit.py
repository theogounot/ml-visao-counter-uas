"""Exp 1 Anti-Leakage Engine: DINOv2 embeddings, chunked cosine similarity, and clean group splits."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from counter_uas.data.schema import SplitName


class EmbeddingExtractor(Protocol):
    """Protocol for pluggable image embedding extractors (DINOv2 or test mocks)."""

    def extract(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Return an (N, D) float32 array of L2-normalized embeddings."""
        ...


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D float array."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for embeddings, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


class DINOv2Extractor:
    """Batched GPU/CPU DINOv2 embedding extractor via transformers (with timm fallback)."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        *,
        batch_size: int = 128,
        device: str | None = None,
        cache_dir: Path | None = None,
        use_bf16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.cache_dir = cache_dir
        self.use_bf16 = use_bf16

    def extract(self, image_paths: Sequence[Path]) -> np.ndarray:
        if not image_paths:
            return np.empty((0, 384), dtype=np.float32)

        import torch

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache_kwargs: dict[str, Any] = {}
        if self.cache_dir is not None and not os.environ.get("HF_HOME"):
            hf_hub_sub = self.cache_dir / "huggingface" / "hub"
            cache_kwargs["cache_dir"] = str(hf_hub_sub if hf_hub_sub.exists() else self.cache_dir)

        try:
            from transformers import AutoImageProcessor, AutoModel

            processor = AutoImageProcessor.from_pretrained(self.model_name, **cache_kwargs)
            model = AutoModel.from_pretrained(self.model_name, **cache_kwargs).to(dev).eval()
            backend = "transformers"
        except Exception:
            import timm

            timm_name = "vit_small_patch14_dinov2.lvd142m"
            model = timm.create_model(timm_name, pretrained=True, num_classes=0).to(dev).eval()
            data_cfg = timm.data.resolve_model_data_config(model)
            transform = timm.data.create_transform(**data_cfg, is_training=False)
            backend = "timm"

        all_embs: list[np.ndarray] = []
        amp_enabled = dev.startswith("cuda") and self.use_bf16

        def _load_rgb(path: Path) -> Image.Image:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > 640:
                    rgb.thumbnail((640, 640))
                return rgb

        with torch.inference_mode(), ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            for start in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[start : start + self.batch_size]
                pil_images = list(pool.map(_load_rgb, batch_paths))

                if backend == "transformers":
                    inputs = processor(images=pil_images, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(dev, non_blocking=True)
                    with torch.autocast(
                        device_type="cuda" if dev.startswith("cuda") else "cpu",
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        outputs = model(pixel_values=pixel_values)
                        feats = outputs.last_hidden_state[:, 0, :]
                else:
                    tensor_batch = torch.stack([transform(im) for im in pil_images]).to(
                        dev, non_blocking=True
                    )
                    with torch.autocast(
                        device_type="cuda" if dev.startswith("cuda") else "cpu",
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        feats = model(tensor_batch)

                all_embs.append(feats.float().cpu().numpy())

        return l2_normalize(np.vstack(all_embs))


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def find_duplicate_edges(
    embeddings: np.ndarray,
    *,
    threshold: float = 0.92,
    chunk_size: int = 1024,
    use_gpu: bool = True,
) -> list[tuple[int, int, float]]:
    """Find upper-triangular pairs (i < j) with cosine similarity >= threshold."""
    normed = l2_normalize(embeddings)
    n = normed.shape[0]
    if n < 2:
        return []

    edges: list[tuple[int, int, float]] = []

    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                tensor = torch.from_numpy(normed).cuda()
                for start in range(0, n, chunk_size):
                    end = min(start + chunk_size, n)
                    sim = torch.mm(tensor[start:end], tensor.T)
                    rows, cols = torch.where(sim >= threshold)
                    rows_np = rows.cpu().numpy() + start
                    cols_np = cols.cpu().numpy()
                    sims_np = sim[rows, cols].float().cpu().numpy()
                    mask = cols_np > rows_np
                    for r, c, s in zip(rows_np[mask], cols_np[mask], sims_np[mask], strict=True):
                        edges.append((int(r), int(c), float(s)))
                return edges
        except ImportError:
            pass

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = normed[start:end] @ normed.T
        rows, cols = np.where(sim >= threshold)
        global_rows = rows + start
        mask = cols > global_rows
        for r, c, s in zip(global_rows[mask], cols[mask], sim[rows[mask], cols[mask]], strict=True):
            edges.append((int(r), int(c), float(s)))
    return edges


def cluster_near_duplicates(
    embeddings: np.ndarray,
    *,
    threshold: float = 0.92,
    chunk_size: int = 1024,
    group_prefix: str = "cluster",
    use_gpu: bool = True,
) -> tuple[list[str], list[tuple[int, int, float]]]:
    """Group near-duplicate images into connected components via Union-Find."""
    n = embeddings.shape[0]
    edges = find_duplicate_edges(
        embeddings, threshold=threshold, chunk_size=chunk_size, use_gpu=use_gpu
    )
    uf = UnionFind(n)
    for i, j, _ in edges:
        uf.union(i, j)

    root_to_id: dict[int, str] = {}
    group_ids: list[str] = []
    next_idx = 0
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_id:
            root_to_id[root] = f"{group_prefix}_{next_idx:06d}"
            next_idx += 1
        group_ids.append(root_to_id[root])
    return group_ids, edges


def _dominant_strat_key(row: dict[str, Any]) -> str:
    drones = int(row.get("num_drones", 0))
    birds = int(row.get("num_birds", 0))
    if drones > 0 and birds > 0:
        cls_label = "both"
    elif drones > 0:
        cls_label = "drone"
    elif birds > 0:
        cls_label = "bird"
    else:
        cls_label = "background"
    src = str(row.get("source_dataset", "unknown"))
    return f"{src}__{cls_label}"


def assign_clean_group_splits(
    df: pd.DataFrame,
    *,
    group_col: str = "group_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits at group level with class/source stratification."""
    out = df.copy()
    if out.empty:
        return out

    total = train_ratio + val_ratio + test_ratio
    va_r = val_ratio / total
    te_r = test_ratio / total

    # Aggregate each group_id to its dominant stratum so stratification preserves class mix
    group_strata: dict[str, str] = {}
    strata_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in out[[group_col, "source_dataset", "num_drones", "num_birds"]].to_dict(
        orient="records"
    ):
        gid = str(row[group_col])
        strata_counts[gid][_dominant_strat_key(row)] += 1
    for gid, cnt in strata_counts.items():
        group_strata[gid] = cnt.most_common(1)[0][0]

    # Partition within each stratum independently using GroupShuffleSplit so every class stays balanced
    stratum_to_groups: dict[str, list[str]] = defaultdict(list)
    for gid, stratum in sorted(group_strata.items()):
        stratum_to_groups[stratum].append(gid)

    group_to_split: dict[str, SplitName] = {}
    for offset, (_, gids) in enumerate(sorted(stratum_to_groups.items())):
        n_g = len(gids)
        if n_g == 1:
            group_to_split[gids[0]] = "train"
            continue
        if n_g == 2:
            group_to_split[gids[0]] = "train"
            group_to_split[gids[1]] = "val"
            continue

        idx_arr = np.arange(n_g)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=(va_r + te_r), random_state=seed + offset)
        tr_idx, tmp_idx = next(gss1.split(idx_arr, groups=gids))
        for i in tr_idx:
            group_to_split[gids[i]] = "train"

        if len(tmp_idx) == 1:
            group_to_split[gids[tmp_idx[0]]] = "val"
        else:
            tmp_gids = [gids[i] for i in tmp_idx]
            val_frac = va_r / (va_r + te_r)
            gss2 = GroupShuffleSplit(
                n_splits=1, test_size=(1.0 - val_frac), random_state=seed + 1000 + offset
            )
            va_rel, te_rel = next(gss2.split(np.arange(len(tmp_gids)), groups=tmp_gids))
            for i in va_rel:
                group_to_split[tmp_gids[i]] = "val"
            for i in te_rel:
                group_to_split[tmp_gids[i]] = "test"

    out["split"] = out[group_col].astype(str).map(group_to_split)

    # Hard invariant: zero group_id overlap across splits
    split_groups = {
        sp: set(out.loc[out["split"] == sp, group_col].astype(str)) for sp in ("train", "val", "test")
    }
    if (
        (split_groups["train"] & split_groups["val"])
        or (split_groups["train"] & split_groups["test"])
        or (split_groups["val"] & split_groups["test"])
    ):
        raise AssertionError("Group overlap detected across clean splits!")

    return out


def _bucket_cluster_size(size: int) -> str:
    if size == 1:
        return "1"
    if size == 2:
        return "2"
    if size <= 5:
        return "3-5"
    if size <= 10:
        return "6-10"
    if size <= 25:
        return "11-25"
    return ">25"


def compute_leakage_metrics(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    *,
    group_col: str = "group_id",
) -> dict[str, Any]:
    """Compute cross-split contamination metrics before and after anti-leakage regrouping."""
    total_images = len(df_after)
    cluster_sizes = df_after[group_col].value_counts().to_dict()
    num_clusters = len(cluster_sizes)
    multi_clusters = {k: int(v) for k, v in cluster_sizes.items() if v > 1}
    duplicate_excess = total_images - num_clusters

    # Check how original splits were spread across discovered clusters
    before_groups: dict[str, set[str]] = defaultdict(set)
    before_counts: dict[str, list[str]] = defaultdict(list)
    for orig_split, gid in zip(
        df_before["split"].astype(str), df_after[group_col].astype(str), strict=True
    ):
        before_groups[gid].add(orig_split)
        before_counts[gid].append(orig_split)

    cross_split_clusters_before = 0
    contaminated_images_before = 0
    val_leaked_into_train = 0
    test_leaked_into_train = 0
    pair_breakdown: Counter[str] = Counter()

    for gid, splits_present in before_groups.items():
        if len(splits_present) > 1:
            cross_split_clusters_before += 1
            contaminated_images_before += len(before_counts[gid])
            key = "+".join(sorted(splits_present))
            pair_breakdown[key] += 1
            if "train" in splits_present:
                val_leaked_into_train += sum(1 for s in before_counts[gid] if s == "val")
                test_leaked_into_train += sum(1 for s in before_counts[gid] if s == "test")

    after_groups: dict[str, set[str]] = defaultdict(set)
    for new_split, gid in zip(
        df_after["split"].astype(str), df_after[group_col].astype(str), strict=True
    ):
        after_groups[gid].add(new_split)
    cross_split_clusters_after = sum(1 for s in after_groups.values() if len(s) > 1)

    size_hist: Counter[str] = Counter()
    for sz in cluster_sizes.values():
        size_hist[_bucket_cluster_size(int(sz))] += 1

    orig_val_total = int((df_before["split"] == "val").sum())
    orig_test_total = int((df_before["split"] == "test").sum())

    return {
        "total_images": int(total_images),
        "num_clusters": int(num_clusters),
        "num_singleton_clusters": int(num_clusters - len(multi_clusters)),
        "num_multi_image_clusters": int(len(multi_clusters)),
        "max_cluster_size": int(max(cluster_sizes.values())) if cluster_sizes else 0,
        "duplicate_excess_images": int(duplicate_excess),
        "duplicate_excess_pct": round(100.0 * duplicate_excess / max(1, total_images), 2),
        "cross_split_clusters_before": int(cross_split_clusters_before),
        "contaminated_images_before": int(contaminated_images_before),
        "contaminated_pct_before": round(
            100.0 * contaminated_images_before / max(1, total_images), 2
        ),
        "val_leaked_into_train_count": int(val_leaked_into_train),
        "val_leaked_into_train_pct": round(
            100.0 * val_leaked_into_train / max(1, orig_val_total), 2
        ),
        "test_leaked_into_train_count": int(test_leaked_into_train),
        "test_leaked_into_train_pct": round(
            100.0 * test_leaked_into_train / max(1, orig_test_total), 2
        ),
        "cross_split_pair_breakdown_before": dict(pair_breakdown),
        "cross_split_clusters_after": int(cross_split_clusters_after),
        "cluster_size_histogram": {
            k: int(size_hist.get(k, 0)) for k in ("1", "2", "3-5", "6-10", "11-25", ">25")
        },
        "split_counts_before": {
            str(k): int(v) for k, v in df_before["split"].value_counts().to_dict().items()
        },
        "split_counts_after": {
            str(k): int(v) for k, v in df_after["split"].value_counts().to_dict().items()
        },
    }


def load_or_extract_embeddings(
    image_paths: Sequence[Path],
    *,
    extractor: EmbeddingExtractor | Callable[[Sequence[Path]], np.ndarray] | None = None,
    cache_npy_path: Path | None = None,
) -> np.ndarray:
    """Load cached embeddings if shape matches, otherwise extract and optionally cache."""
    if cache_npy_path is not None and cache_npy_path.exists():
        cached = np.load(cache_npy_path)
        if cached.shape[0] == len(image_paths):
            return l2_normalize(cached)

    if extractor is None:
        extractor = DINOv2Extractor()

    if hasattr(extractor, "extract"):
        embs = extractor.extract(image_paths)
    elif callable(extractor):
        embs = extractor(image_paths)
    else:
        raise TypeError("extractor must be callable or implement .extract(image_paths)")

    embs = l2_normalize(embs)
    if cache_npy_path is not None:
        cache_npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_npy_path, embs)
    return embs


def run_leakage_audit(
    df: pd.DataFrame,
    *,
    extractor: EmbeddingExtractor | Callable[[Sequence[Path]], np.ndarray] | None = None,
    embeddings: np.ndarray | None = None,
    cache_npy_path: Path | None = None,
    threshold: float = 0.92,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    group_prefix: str = "mendeley_cluster",
    use_gpu: bool = True,
    output_json: Path | None = None,
    output_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    """Run full DINOv2 anti-leakage audit and produce clean GroupShuffleSplit manifest."""
    if df.empty:
        return df.copy(), compute_leakage_metrics(df, df), np.empty((0, 0), dtype=np.float32)

    df_before = df.copy().reset_index(drop=True)
    if embeddings is None:
        paths = [Path(p) for p in df_before["path"].tolist()]
        embeddings = load_or_extract_embeddings(
            paths, extractor=extractor, cache_npy_path=cache_npy_path
        )
    else:
        embeddings = l2_normalize(embeddings)

    if len(embeddings) != len(df_before):
        raise ValueError(
            f"Embedding count ({len(embeddings)}) does not match manifest rows ({len(df_before)})."
        )

    group_ids, edges = cluster_near_duplicates(
        embeddings,
        threshold=threshold,
        group_prefix=group_prefix,
        use_gpu=use_gpu,
    )

    df_clustered = df_before.copy()
    df_clustered["group_id"] = group_ids

    df_clean = assign_clean_group_splits(
        df_clustered,
        group_col="group_id",
        train_ratio=split_ratios[0],
        val_ratio=split_ratios[1],
        test_ratio=split_ratios[2],
        seed=seed,
    )

    metrics = compute_leakage_metrics(df_before, df_clean)
    metrics["similarity_threshold"] = float(threshold)
    metrics["num_similarity_edges"] = int(len(edges))
    metrics["seed"] = int(seed)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_rows = [
            {"metric": k, "value": json.dumps(v) if isinstance(v, dict) else v}
            for k, v in metrics.items()
        ]
        pd.DataFrame(summary_rows).to_csv(output_csv, index=False)

    return df_clean, metrics, embeddings
