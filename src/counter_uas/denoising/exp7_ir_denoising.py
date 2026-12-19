"""Exp 7: Thermal IR Noise Robustness & Denoising (U-Net vs. Rectified Flow, PSNR vs. mAP)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from counter_uas.denoising.metrics import (
    benchmark_latency,
    compute_psnr,
    compute_psnr_batch,
    compute_ssim,
    compute_ssim_batch,
)
from counter_uas.denoising.noise import (
    DEFAULT_SIGMA_LEVELS,
    add_synthetic_ir_noise_numpy,
    add_synthetic_ir_noise_torch,
)
from counter_uas.detection.evaluator import (
    IMAGE_EXTENSIONS,
    DetectionSample,
    _image_to_label_path,
    compute_area_ratios,
    compute_detection_metrics,
    load_ultralytics_model,
    load_yolo_labels,
)
from counter_uas.detection.trainer import (
    collect_git_metadata,
    collect_hardware_metadata,
    set_global_seed,
)

IR_CLASS_NAMES: dict[int, str] = {0: "drone"}


def list_images(directory: Path) -> list[Path]:
    """Return sorted image paths inside ``directory``."""
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return sorted(
        p for p in directory.rglob("*") if (p.is_file() or p.is_symlink()) and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def extract_sequence_id(image_path: Path) -> str:
    """Extract Anti-UAV sequence identifier from filename stem."""
    parts = image_path.stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else image_path.stem


def select_stratified_test_images(image_paths: list[Path], max_images: int | None) -> list[Path]:
    """Select an evenly spaced stratified subset across all Anti-UAV test sequences."""
    if max_images is None or max_images <= 0 or max_images >= len(image_paths):
        return list(image_paths)

    by_seq: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(image_paths):
        by_seq[extract_sequence_id(p)].append(p)

    seqs = sorted(by_seq.keys())
    total = len(image_paths)
    selected: list[Path] = []

    # First pass: proportional evenly spaced allocation per sequence (at least 1 per sequence)
    quotas: dict[str, int] = {}
    for seq in seqs:
        seq_len = len(by_seq[seq])
        q = max(1, int(round(max_images * (seq_len / total))))
        quotas[seq] = min(seq_len, q)

    # Adjust quotas down or up so sum(quotas) == max_images
    diff = sum(quotas.values()) - max_images
    if diff > 0:
        for seq in sorted(seqs, key=lambda s: quotas[s], reverse=True):
            if diff == 0:
                break
            take = min(diff, quotas[seq] - 1)
            quotas[seq] -= take
            diff -= take
    elif diff < 0:
        need = -diff
        for seq in sorted(seqs, key=lambda s: len(by_seq[s]) - quotas[s], reverse=True):
            if need == 0:
                break
            avail = len(by_seq[seq]) - quotas[seq]
            add = min(need, avail)
            quotas[seq] += add
            need -= add

    for seq in seqs:
        frames = by_seq[seq]
        k = quotas[seq]
        idxs = np.linspace(0, len(frames) - 1, num=k, dtype=int)
        for idx in idxs:
            selected.append(frames[int(idx)])

    return selected[:max_images]


def _load_rgb_uint8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resolve_torch_device(device_arg: str) -> Any:
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _build_denoiser(model_type: str, model_cfg: dict[str, Any]) -> Any:
    from counter_uas.denoising.rectified_flow import RectifiedFlowDenoiser
    from counter_uas.denoising.unet import UNetDenoiser

    in_ch = int(model_cfg.get("in_channels", 3))
    base_ch = int(model_cfg.get("base_channels", 32))
    mults = tuple(int(m) for m in model_cfg.get("channel_mults", (1, 2, 4, 4)))
    if model_type == "unet":
        return UNetDenoiser(in_channels=in_ch, base_channels=base_ch, channel_mults=mults)
    if model_type == "rectified_flow":
        time_dim = int(model_cfg.get("time_embed_dim", 64))
        return RectifiedFlowDenoiser(
            in_channels=in_ch,
            base_channels=base_ch,
            channel_mults=mults,
            time_embed_dim=time_dim,
        )
    raise ValueError(f"Unknown denoiser model_type: {model_type}")


def load_denoiser_checkpoint(weights_path: Path, device: Any) -> tuple[str, Any, dict[str, Any]]:
    """Load a trained U-Net or Rectified Flow checkpoint."""
    import torch

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model_type = str(ckpt["model_type"])
    model_cfg = dict(ckpt.get("model_config", {}))
    model = _build_denoiser(model_type, model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model_type, model, ckpt


def train_denoiser(
    *,
    model_type: str,
    train_dir: Path,
    val_dir: Path,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    crop_size: int = 256,
    lr: float = 3e-4,
    sigma_min: float = 0.03,
    sigma_max: float = 0.22,
    val_sigma: float = 0.15,
    val_max_images: int = 256,
    base_channels: int = 32,
    workers: int = 6,
    seed: int = 42,
    device_arg: str = "auto",
) -> dict[str, Any]:
    """Train either ``unet`` or ``rectified_flow`` IR denoiser on random crops."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class IRCropDataset(Dataset[torch.Tensor]):
        def __init__(self, paths: list[Path], patch_size: int, train_mode: bool) -> None:
            self.paths = paths
            self.patch_size = patch_size
            self.train_mode = train_mode

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, index: int) -> torch.Tensor:
            img = _load_rgb_uint8(self.paths[index])
            h, w, _ = img.shape
            if self.train_mode and self.patch_size > 0 and (h >= self.patch_size and w >= self.patch_size):
                y0 = random.randint(0, h - self.patch_size)
                x0 = random.randint(0, w - self.patch_size)
                img = img[y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]
                if random.random() < 0.5:
                    img = np.ascontiguousarray(img[:, ::-1, :])
            t = torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
            return t

    set_global_seed(seed)
    device = _resolve_torch_device(device_arg)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_paths = list_images(train_dir)
    val_paths = select_stratified_test_images(list_images(val_dir), val_max_images)

    model_cfg: dict[str, Any] = {
        "in_channels": 3,
        "base_channels": base_channels,
        "channel_mults": [1, 2, 4, 4],
        "time_embed_dim": 64,
    }
    model = _build_denoiser(model_type, model_cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    run_dir = output_dir / model_type
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = IRCropDataset(train_paths, crop_size, train_mode=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
        drop_last=True,
    )

    # Preload fixed validation tensors so val metrics are deterministic and zero-overhead
    val_clean_list = [torch.from_numpy(_load_rgb_uint8(p)).permute(2, 0, 1).float() / 255.0 for p in val_paths]
    val_clean = torch.stack(val_clean_list, dim=0)
    val_noisy = add_synthetic_ir_noise_torch(val_clean, sigma=val_sigma, seed=seed + 999)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    noise_gen = torch.Generator(device=device).manual_seed(seed + 101)
    history: list[dict[str, Any]] = []
    best_psnr = -1.0
    best_ssim = 0.0
    best_epoch = 0
    t_start = time.perf_counter()

    def _evaluate_val() -> tuple[float, float]:
        model.eval()
        psnr_vals: list[torch.Tensor] = []
        ssim_vals: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(val_clean), 32):
                vc = val_clean[start : start + 32].to(device)
                vn = val_noisy[start : start + 32].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vh = model.denoise(vn) if model_type == "unet" else model.denoise(vn, steps=4)
                vh_f = vh.float().clamp(0.0, 1.0)
                psnr_vals.append(compute_psnr_batch(vc, vh_f))
                ssim_vals.append(compute_ssim_batch(vc, vh_f))
        mean_psnr = float(torch.cat(psnr_vals).mean().item())
        mean_ssim = float(torch.cat(ssim_vals).mean().item())
        return mean_psnr, mean_ssim

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        ep_t0 = time.perf_counter()

        for clean_batch in train_loader:
            clean_batch = clean_batch.to(device, non_blocking=True)
            bsz = clean_batch.shape[0]
            sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(
                (bsz,), device=device, dtype=torch.float32, generator=noise_gen
            )
            noisy_batch = add_synthetic_ir_noise_torch(clean_batch, sigmas, generator=noise_gen)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = model.compute_loss(clean_batch, noisy_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss += float(loss.detach().item())
            n_batches += 1

        scheduler.step()
        avg_loss = ep_loss / max(1, n_batches)
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "epoch_sec": round(time.perf_counter() - ep_t0, 2),
        }

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_psnr, val_ssim = _evaluate_val()
            row["val_psnr"] = round(val_psnr, 4)
            row["val_ssim"] = round(val_ssim, 5)
            ckpt_payload = {
                "model_type": model_type,
                "model_config": model_cfg,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_psnr": val_psnr,
                "val_ssim": val_ssim,
                "seed": seed,
            }
            torch.save(ckpt_payload, run_dir / "last.pt")
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_ssim = val_ssim
                best_epoch = epoch
                torch.save(ckpt_payload, run_dir / "best.pt")
            print(
                f"[{model_type}] epoch {epoch:03d}/{epochs} | loss={avg_loss:.6f} | "
                f"val_psnr={val_psnr:.2f} dB | val_ssim={val_ssim:.4f} | dt={row['epoch_sec']:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[{model_type}] epoch {epoch:03d}/{epochs} | loss={avg_loss:.6f} | dt={row['epoch_sec']:.1f}s",
                flush=True,
            )
        history.append(row)

    total_sec = round(time.perf_counter() - t_start, 2)
    summary = {
        "model_type": model_type,
        "params": param_count,
        "epochs": epochs,
        "batch_size": batch_size,
        "crop_size": crop_size,
        "train_images": len(train_paths),
        "val_images": len(val_paths),
        "val_sigma": val_sigma,
        "best_epoch": best_epoch,
        "best_val_psnr": round(best_psnr, 4),
        "best_val_ssim": round(best_ssim, 5),
        "train_time_sec": total_sec,
        "best_weights": str(run_dir / "best.pt"),
        "seed": seed,
        "git": collect_git_metadata(),
        "hardware": collect_hardware_metadata(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    (run_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_detector_on_tensor_batch(
    detector: Any,
    batch_tensor: Any,
    *,
    imgsz: int,
    eval_conf_min: float,
    max_det: int,
    device_str: str,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    results = detector.predict(
        source=batch_tensor,
        imgsz=imgsz,
        conf=eval_conf_min,
        iou=0.70,
        max_det=max_det,
        device=device_str,
        verbose=False,
    )
    outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for res in results:
        if res.boxes is not None and len(res.boxes) > 0:
            outputs.append(
                (
                    res.boxes.xyxy.detach().cpu().numpy().astype(np.float64),
                    res.boxes.conf.detach().cpu().numpy().astype(np.float64),
                    res.boxes.cls.detach().cpu().numpy().astype(np.int64),
                )
            )
        else:
            outputs.append(
                (
                    np.zeros((0, 4), dtype=np.float64),
                    np.zeros((0,), dtype=np.float64),
                    np.zeros((0,), dtype=np.int64),
                )
            )
    return outputs


def _evaluate_condition(
    *,
    condition_name: str,
    method_key: str,
    sigma: float,
    ode_steps: int | None,
    clean_uint8: list[np.ndarray],
    image_paths: list[Path],
    gt_data: list[tuple[int, int, np.ndarray, np.ndarray]],
    detector: Any,
    denoiser: Any | None,
    denoiser_latency_ms: float,
    detector_latency_ms: float,
    imgsz: int,
    batch_size: int,
    conf_threshold: float,
    iou_threshold: float,
    eval_conf_min: float,
    max_det: int,
    device: Any,
    device_str: str,
    use_bf16: bool,
    noise_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    psnr_list: list[float] = []
    ssim_list: list[float] = []
    samples: list[DetectionSample] = []

    gen = torch.Generator(device=device).manual_seed(noise_seed)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(clean_uint8), batch_size):
            chunk_imgs = clean_uint8[start : start + batch_size]
            chunk_paths = image_paths[start : start + batch_size]
            chunk_gt = gt_data[start : start + batch_size]

            clean_np = np.stack(chunk_imgs, axis=0)
            clean_t = torch.from_numpy(clean_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

            if sigma > 0.0:
                noisy_t = add_synthetic_ir_noise_torch(clean_t, sigma=sigma, generator=gen)
            else:
                noisy_t = clean_t

            if denoiser is None:
                restored_t = noisy_t
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if ode_steps is None:
                        restored_t = denoiser.denoise(noisy_t)
                    else:
                        restored_t = denoiser.denoise(noisy_t, steps=ode_steps)
                restored_t = restored_t.float().clamp(0.0, 1.0)

            if sigma > 0.0:
                psnr_vals = compute_psnr_batch(clean_t, restored_t).cpu().tolist()
                ssim_vals = compute_ssim_batch(clean_t, restored_t).cpu().tolist()
                psnr_list.extend(float(v) for v in psnr_vals)
                ssim_list.extend(float(v) for v in ssim_vals)
            else:
                psnr_list.extend([float("inf")] * len(chunk_imgs))
                ssim_list.extend([1.0] * len(chunk_imgs))

            det_outputs = _run_detector_on_tensor_batch(
                detector,
                restored_t,
                imgsz=imgsz,
                eval_conf_min=eval_conf_min,
                max_det=max_det,
                device_str=device_str,
            )

            for img_path, (width, height, gt_boxes, gt_labels), (pb, ps, pl) in zip(
                chunk_paths, chunk_gt, det_outputs, strict=True
            ):
                samples.append(
                    DetectionSample(
                        image_id=str(img_path),
                        width=width,
                        height=height,
                        gt_boxes=gt_boxes,
                        gt_labels=gt_labels,
                        pred_boxes=pb,
                        pred_scores=ps,
                        pred_labels=pl,
                    )
                )

    elapsed = time.perf_counter() - t0
    det_metrics = compute_detection_metrics(
        samples=samples,
        class_names=IR_CLASS_NAMES,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    finite_psnr = [v for v in psnr_list if np.isfinite(v)]
    mean_psnr = float(np.mean(finite_psnr)) if finite_psnr else None
    mean_ssim = float(np.mean(ssim_list)) if ssim_list else None
    drone_op = det_metrics.get("per_class", {}).get("drone", {})

    row: dict[str, Any] = {
        "condition": condition_name,
        "method": method_key,
        "sigma": round(float(sigma), 4),
        "ode_steps": "" if ode_steps is None else int(ode_steps),
        "num_images": len(samples),
        "psnr_db": "" if mean_psnr is None else round(mean_psnr, 4),
        "ssim": "" if mean_ssim is None else round(mean_ssim, 5),
        "mAP50": round(float(det_metrics["mAP50"]), 6) if det_metrics["mAP50"] is not None else "",
        "mAP50_95": round(float(det_metrics["mAP50_95"]), 6) if det_metrics["mAP50_95"] is not None else "",
        "AP_tiny": round(float(det_metrics["AP_tiny"]), 6) if det_metrics["AP_tiny"] is not None else "",
        "AP50_tiny": round(float(det_metrics["AP50_tiny"]), 6) if det_metrics["AP50_tiny"] is not None else "",
        "AP_small": round(float(det_metrics["AP_small"]), 6) if det_metrics["AP_small"] is not None else "",
        "AP50_small": round(float(det_metrics["AP50_small"]), 6) if det_metrics["AP50_small"] is not None else "",
        "precision": round(float(drone_op.get("precision", det_metrics["precision"])), 6),
        "recall": round(float(drone_op.get("recall", det_metrics["recall"])), 6),
        "f1": round(float(drone_op.get("f1", det_metrics["f1"])), 6),
        "far_per_image": round(float(det_metrics["far_per_image"]), 6),
        "denoiser_ms": round(float(denoiser_latency_ms), 4),
        "detector_ms": round(float(detector_latency_ms), 4),
        "total_ms": round(float(denoiser_latency_ms + detector_latency_ms), 4),
        "eval_sec": round(elapsed, 2),
    }

    raw = {
        **row,
        "stratified": det_metrics["stratified"],
        "confusion_matrix": det_metrics["confusion_matrix"],
    }
    return row, raw


def _pick_visual_examples(
    image_paths: list[Path],
    gt_data: list[tuple[int, int, np.ndarray, np.ndarray]],
    detector: Any,
    imgsz: int,
    device: Any,
    device_str: str,
    num_examples: int = 3,
) -> list[int]:
    """Select diverse test frames containing tiny/small thermal drones detected cleanly."""
    import torch

    candidates: list[tuple[int, str, float]] = []
    for idx, (path, (w, h, gt_boxes, _)) in enumerate(zip(image_paths, gt_data, strict=True)):
        if len(gt_boxes) == 0:
            continue
        ratios = compute_area_ratios(gt_boxes, w, h)
        min_ratio = float(ratios.min())
        if 0.0005 <= min_ratio <= 0.02:
            candidates.append((idx, extract_sequence_id(path), min_ratio))

    if not candidates:
        return list(range(min(num_examples, len(image_paths))))

    # Sample evenly across distinct sequences and verify strong clean confidence
    step = max(1, len(candidates) // 24)
    sampled = candidates[::step][:24]
    chosen: list[int] = []
    seen_seqs: set[str] = set()

    with torch.inference_mode():
        for idx, seq, _ in sampled:
            if seq in seen_seqs:
                continue
            img = _load_rgb_uint8(image_paths[idx])
            t = torch.from_numpy(img).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            preds = _run_detector_on_tensor_batch(
                detector, t, imgsz=imgsz, eval_conf_min=0.25, max_det=10, device_str=device_str
            )
            _, ps, _ = preds[0]
            if len(ps) > 0 and float(ps.max()) >= 0.60:
                chosen.append(idx)
                seen_seqs.add(seq)
            if len(chosen) >= num_examples:
                break

    for idx, _, _ in sampled:
        if len(chosen) >= num_examples:
            break
        if idx not in chosen:
            chosen.append(idx)
    return chosen[:num_examples]


def plot_exp7_psnr_vs_map(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Generate 3-panel Exp 7 publication figure: PSNR vs sigma, mAP/AP_tiny recovery, PSNR vs mAP."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    clean_rows = [r for r in rows if r["method"] == "clean"]
    clean_map50 = float(clean_rows[0]["mAP50"]) if clean_rows else None
    clean_aptiny = float(clean_rows[0]["AP_tiny"]) if clean_rows and clean_rows[0]["AP_tiny"] != "" else None

    styles: dict[str, dict[str, Any]] = {
        "noisy": {"label": "Noisy (No Denoising)", "color": "#4c566a", "marker": "x", "ls": "--"},
        "unet": {"label": "U-Net Denoising", "color": "#2e86de", "marker": "o", "ls": "-"},
        "rf_1step": {"label": "Rectified Flow (1-step)", "color": "#f39c12", "marker": "^", "ls": "-."},
        "rf_2step": {"label": "Rectified Flow (2-step)", "color": "#e67e22", "marker": "s", "ls": ":"},
        "rf_4step": {"label": "Rectified Flow (4-step)", "color": "#c0392b", "marker": "D", "ls": "-"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=300)

    # Panel (a): PSNR vs sigma
    ax0 = axes[0]
    for method, st in styles.items():
        sub = sorted([r for r in rows if r["method"] == method and r["psnr_db"] != ""], key=lambda x: float(x["sigma"]))
        if not sub:
            continue
        xs = [float(r["sigma"]) for r in sub]
        ys = [float(r["psnr_db"]) for r in sub]
        ax0.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=2.0, ms=6)
    ax0.set_title("(a) Image Reconstruction Quality vs. Noise Severity")
    ax0.set_xlabel(r"Thermal Noise Severity $\sigma$")
    ax0.set_ylabel("PSNR (dB)")
    ax0.grid(True, alpha=0.3, linestyle="--")
    ax0.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel (b): mAP@0.5 & AP_tiny vs sigma
    ax1 = axes[1]
    if clean_map50 is not None:
        ax1.axhline(clean_map50, color="#27ae60", linestyle="--", lw=1.6, label=f"Clean mAP@0.5 ({clean_map50:.3f})")
    if clean_aptiny is not None:
        ax1.axhline(clean_aptiny, color="#27ae60", linestyle=":", lw=1.5, label=f"Clean AP_tiny ({clean_aptiny:.3f})")

    for method, st in styles.items():
        sub = sorted([r for r in rows if r["method"] == method and r["mAP50"] != ""], key=lambda x: float(x["sigma"]))
        if not sub:
            continue
        xs = [float(r["sigma"]) for r in sub]
        ys_map = [float(r["mAP50"]) for r in sub]
        ax1.plot(xs, ys_map, label=f"{st['label']} (mAP@0.5)", color=st["color"], marker=st["marker"], lw=2.0, ms=6)
        if all(r["AP_tiny"] != "" for r in sub):
            ys_tiny = [float(r["AP_tiny"]) for r in sub]
            ax1.plot(xs, ys_tiny, color=st["color"], marker=st["marker"], linestyle=":", lw=1.4, ms=4.5, alpha=0.8)

    ax1.set_title("(b) Detection Recovery (Solid: mAP@0.5, Dotted: AP_tiny)")
    ax1.set_xlabel(r"Thermal Noise Severity $\sigma$")
    ax1.set_ylabel("Detection AP")
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, ncol=1)

    # Panel (c): PSNR vs mAP@0.5 scatter / trajectory (MLiE_11 insight)
    ax2 = axes[2]
    for method, st in styles.items():
        sub = sorted(
            [r for r in rows if r["method"] == method and r["psnr_db"] != "" and r["mAP50"] != ""],
            key=lambda x: float(x["sigma"]),
        )
        if not sub:
            continue
        psnrs = [float(r["psnr_db"]) for r in sub]
        maps = [float(r["mAP50"]) for r in sub]
        ax2.plot(psnrs, maps, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=1.8, ms=6)
        for r in sub:
            if float(r["sigma"]) in (0.10, 0.20) and method in ("noisy", "unet", "rf_4step"):
                if method == "noisy":
                    offset = (5, 4)
                elif method == "unet":
                    offset = (5, -11)
                else:
                    offset = (-34, 6)
                ax2.annotate(
                    f"σ={float(r['sigma']):.2f}",
                    (float(r["psnr_db"]), float(r["mAP50"])),
                    textcoords="offset points",
                    xytext=offset,
                    fontsize=7.5,
                    color=st["color"],
                )
    if clean_map50 is not None:
        ax2.axhline(clean_map50, color="#27ae60", linestyle="--", lw=1.5, label="Clean Upper Bound")

    ax2.set_title(r"(c) $\mathrm{MLiE\_11}$ Trade-off: Pixelwise PSNR vs. Detection mAP@0.5")
    ax2.set_xlabel("PSNR (dB)")
    ax2.set_ylabel("Downstream mAP@0.5")
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle("Exp 7: Infrared Thermal Noise Robustness — U-Net vs. Rectified Flow Denoising", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_exp7_visual_comparison(
    examples: list[dict[str, Any]],
    output_path: Path,
    sigma: float = 0.15,
) -> None:
    """Plot qualitative Clean | Noisy | U-Net | Rectified Flow (4-step) grid with 4x tiny-UAV zoom."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(examples)
    col_keys = [
        ("clean", "Clean (Reference)"),
        ("noisy", f"Noisy (σ={sigma:.2f})"),
        ("unet", "U-Net Denoising"),
        ("rf_4step", "Rectified Flow (4-step)"),
    ]

    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.8 * n_rows), dpi=250, squeeze=False)
    for row_idx, ex in enumerate(examples):
        gt_box = ex["gt_box"]
        h, w = ex["clean"]["image"].shape[:2]
        cx = 0.5 * (gt_box[0] + gt_box[2])
        cy = 0.5 * (gt_box[1] + gt_box[3])
        bw = max(gt_box[2] - gt_box[0], 12.0)
        bh = max(gt_box[3] - gt_box[1], 12.0)
        half_crop = max(24.0, 2.0 * max(bw, bh))
        x1 = int(max(0, cx - half_crop))
        y1 = int(max(0, cy - half_crop))
        x2 = int(min(w, cx + half_crop))
        y2 = int(min(h, cy + half_crop))

        for col_idx, (key, title) in enumerate(col_keys):
            ax = axes[row_idx, col_idx]
            panel = ex[key]
            img = panel["image"]
            psnr = panel.get("psnr")
            ssim = panel.get("ssim")
            conf = panel.get("conf", 0.0)
            pred_box = panel.get("pred_box")

            ax.imshow(img)
            ax.add_patch(
                Rectangle(
                    (gt_box[0], gt_box[1]),
                    gt_box[2] - gt_box[0],
                    gt_box[3] - gt_box[1],
                    fill=False,
                    edgecolor="#2ecc71",
                    linewidth=1.3,
                    linestyle="--",
                )
            )
            if pred_box is not None:
                ax.add_patch(
                    Rectangle(
                        (pred_box[0], pred_box[1]),
                        pred_box[2] - pred_box[0],
                        pred_box[3] - pred_box[1],
                        fill=False,
                        edgecolor="#ff4757",
                        linewidth=1.5,
                    )
                )

            # 4x zoomed inset in bottom-right (or top-left if target is in bottom-right)
            loc = "upper left" if (cx > 0.55 * w and cy > 0.55 * h) else "lower right"
            axins = inset_axes(ax, width="36%", height="36%", loc=loc, borderpad=0.6)
            axins.imshow(img[y1:y2, x1:x2])
            axins.set_xticks([])
            axins.set_yticks([])
            for spine in axins.spines.values():
                spine.set_edgecolor("#f1c40f")
                spine.set_linewidth(1.5)

            if row_idx == 0:
                ax.set_title(title, fontsize=11, pad=6)

            metric_str = (
                f"PSNR: ∞ | SSIM: 1.000 | Det: {conf:.2f}"
                if psnr is None or not np.isfinite(psnr)
                else f"PSNR: {psnr:.2f} dB | SSIM: {ssim:.3f} | Det: {conf:.2f}"
            )
            ax.text(
                0.02,
                0.96,
                metric_str,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.2,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 2.5, "edgecolor": "none"},
            )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"Exp 7 Qualitative IR Denoising Comparison (σ={sigma:.2f}, Green Dashed=GT, Red=YOLO26s-IR, 4× Target Inset)",
        fontsize=12.5,
        y=1.01,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.03, wspace=0.04, hspace=0.08)
    fig.savefig(output_path, bbox_inches="tight", dpi=175)
    plt.close(fig)


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run full Exp 7 evaluation: PSNR/SSIM, latency, downstream YOLO26s-IR mAP recovery, and plots."""
    import torch

    set_global_seed(args.seed)
    device = _resolve_torch_device(args.device)
    device_str = "0" if device.type == "cuda" else "cpu"
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    all_test = list_images(args.test_dir)
    test_paths = select_stratified_test_images(all_test, args.max_images)
    print(f"Exp 7 eval on {len(test_paths)}/{len(all_test)} stratified IR test frames (device={device})", flush=True)

    clean_uint8: list[np.ndarray] = []
    gt_data: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for p in test_paths:
        img = _load_rgb_uint8(p)
        h, w = img.shape[:2]
        gt_boxes, gt_labels = load_yolo_labels(_image_to_label_path(p), w, h)
        clean_uint8.append(img)
        gt_data.append((w, h, gt_boxes, gt_labels))

    detector = load_ultralytics_model(args.detector_weights)
    _, unet_model, _ = load_denoiser_checkpoint(args.unet_weights, device)
    _, rf_model, _ = load_denoiser_checkpoint(args.rf_weights, device)

    # Benchmark single-frame latency (640x512, B=1) on target device
    sample_h, sample_w = clean_uint8[0].shape[:2]
    dummy_t = torch.rand((1, 3, sample_h, sample_w), device=device, dtype=torch.float32)

    def _run_det_one(x: torch.Tensor) -> Any:
        return detector.predict(source=x, imgsz=args.imgsz, conf=0.001, device=device_str, verbose=False)

    det_lat = benchmark_latency(_run_det_one, dummy_t, warmup=10, iters=50)
    det_ms = det_lat["mean_ms"]

    def _run_unet_one(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            return unet_model.denoise(x)

    unet_ms = benchmark_latency(_run_unet_one, dummy_t, warmup=20, iters=100)["mean_ms"]

    rf_latencies: dict[int, float] = {}
    for steps in args.rf_steps:

        def _run_rf_one(x: torch.Tensor, s: int = steps) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                return rf_model.denoise(x, steps=s)

        rf_latencies[steps] = benchmark_latency(_run_rf_one, dummy_t, warmup=20, iters=100)["mean_ms"]

    print(
        f"Latency (640x512, B=1): detector={det_ms:.2f}ms | unet={unet_ms:.2f}ms | "
        + " | ".join(f"rf_{s}step={rf_latencies[s]:.2f}ms" for s in args.rf_steps),
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []

    # 1. Clean upper-bound reference
    clean_row, clean_raw = _evaluate_condition(
        condition_name="Clean (Reference)",
        method_key="clean",
        sigma=0.0,
        ode_steps=None,
        clean_uint8=clean_uint8,
        image_paths=test_paths,
        gt_data=gt_data,
        detector=detector,
        denoiser=None,
        denoiser_latency_ms=0.0,
        detector_latency_ms=det_ms,
        imgsz=args.imgsz,
        batch_size=args.batch,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        eval_conf_min=args.eval_conf_min,
        max_det=args.max_det,
        device=device,
        device_str=device_str,
        use_bf16=use_bf16,
        noise_seed=args.seed,
    )
    rows.append(clean_row)
    raw_results.append(clean_raw)
    print(f"[clean] mAP50={clean_row['mAP50']} | AP_tiny={clean_row['AP_tiny']}", flush=True)

    # 2. Evaluate across all sigma levels
    for sig_idx, sigma in enumerate(args.sigmas):
        cond_seed = args.seed + (sig_idx + 1) * 10000
        specs: list[tuple[str, str, Any | None, int | None, float]] = [
            ("Noisy (No Denoising)", "noisy", None, None, 0.0),
            ("U-Net Denoising", "unet", unet_model, None, unet_ms),
        ]
        for steps in args.rf_steps:
            specs.append((f"Rectified Flow ({steps}-step)", f"rf_{steps}step", rf_model, steps, rf_latencies[steps]))

        for label, method_key, denoiser_mod, steps, d_ms in specs:
            row, raw = _evaluate_condition(
                condition_name=label,
                method_key=method_key,
                sigma=sigma,
                ode_steps=steps,
                clean_uint8=clean_uint8,
                image_paths=test_paths,
                gt_data=gt_data,
                detector=detector,
                denoiser=denoiser_mod,
                denoiser_latency_ms=d_ms,
                detector_latency_ms=det_ms,
                imgsz=args.imgsz,
                batch_size=args.batch,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                eval_conf_min=args.eval_conf_min,
                max_det=args.max_det,
                device=device,
                device_str=device_str,
                use_bf16=use_bf16,
                noise_seed=cond_seed,
            )
            rows.append(row)
            raw_results.append(raw)
            print(
                f"[sigma={sigma:.2f} | {method_key}] PSNR={row['psnr_db']} | SSIM={row['ssim']} | "
                f"mAP50={row['mAP50']} | AP_tiny={row['AP_tiny']} | R={row['recall']}",
                flush=True,
            )

    # Export CSV + JSON
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "experiment": "exp7_ir_denoising",
        "detector_weights": str(args.detector_weights),
        "unet_weights": str(args.unet_weights),
        "rf_weights": str(args.rf_weights),
        "num_test_images": len(test_paths),
        "total_test_images": len(all_test),
        "sigmas": [float(s) for s in args.sigmas],
        "rf_steps": [int(s) for s in args.rf_steps],
        "latency_ms": {
            "detector": det_ms,
            "unet": unet_ms,
            **{f"rf_{s}step": rf_latencies[s] for s in args.rf_steps},
        },
        "rows": rows,
        "detailed": raw_results,
        "git": collect_git_metadata(),
        "hardware": collect_hardware_metadata(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Generate plots
    plot_exp7_psnr_vs_map(rows, args.psnr_map_png)

    # Visual comparison grid at sigma=0.15
    vis_sigma = 0.15 if 0.15 in args.sigmas else float(args.sigmas[len(args.sigmas) // 2])
    ex_indices = _pick_visual_examples(test_paths, gt_data, detector, args.imgsz, device, device_str, num_examples=3)
    examples: list[dict[str, Any]] = []
    with torch.inference_mode():
        for idx in ex_indices:
            clean_img = clean_uint8[idx]
            _, _, gt_boxes, _ = gt_data[idx]
            gt_box = gt_boxes[0]
            clean_f = clean_img.astype(np.float32) / 255.0
            noisy_f = add_synthetic_ir_noise_numpy(clean_f, sigma=vis_sigma, seed=args.seed + idx)
            noisy_t = torch.from_numpy(noisy_f).to(device=device).permute(2, 0, 1).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                unet_t = unet_model.denoise(noisy_t)
                rf4_t = rf_model.denoise(noisy_t, steps=4)
            unet_f = unet_t.float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            rf4_f = rf4_t.float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()

            ex_entry: dict[str, Any] = {"gt_box": gt_box, "clean": {"image": clean_img}}
            for key, arr_f in [("clean", clean_f), ("noisy", noisy_f), ("unet", unet_f), ("rf_4step", rf4_f)]:
                t_in = torch.from_numpy(arr_f).to(device=device).permute(2, 0, 1).unsqueeze(0)
                pb, ps, _ = _run_detector_on_tensor_batch(
                    detector, t_in, imgsz=args.imgsz, eval_conf_min=0.10, max_det=5, device_str=device_str
                )[0]
                best_conf = float(ps[0]) if len(ps) > 0 else 0.0
                best_box = pb[0] if len(pb) > 0 and best_conf >= args.conf else None
                ex_entry[key] = {
                    "image": np.rint(arr_f * 255.0).astype(np.uint8),
                    "psnr": None if key == "clean" else compute_psnr(clean_f, arr_f),
                    "ssim": 1.0 if key == "clean" else compute_ssim(clean_f, arr_f),
                    "conf": best_conf,
                    "pred_box": best_box,
                }
            examples.append(ex_entry)

    plot_exp7_visual_comparison(examples, args.visual_png, sigma=vis_sigma)
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 7 Thermal IR Denoising & Detection Recovery CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Train U-Net and/or Rectified Flow IR denoisers.")
    p_train.add_argument("--model", choices=["unet", "rectified_flow", "both"], default="both")
    p_train.add_argument(
        "--train-dir",
        type=Path,
        default=Path("./data/processed/ir_specialist/images/train"),
    )
    p_train.add_argument(
        "--val-dir",
        type=Path,
        default=Path("./data/processed/ir_specialist/images/val"),
    )
    p_train.add_argument("--output-dir", type=Path, default=Path("./runs/exp7_denoising"))
    p_train.add_argument("--epochs", type=int, default=50)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--crop-size", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--sigma-min", type=float, default=0.03)
    p_train.add_argument("--sigma-max", type=float, default=0.22)
    p_train.add_argument("--val-sigma", type=float, default=0.15)
    p_train.add_argument("--val-max-images", type=int, default=256)
    p_train.add_argument("--base-channels", type=int, default=32)
    p_train.add_argument("--workers", type=int, default=6)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", type=str, default="auto")

    p_eval = subparsers.add_parser("eval", help="Evaluate denoisers + YOLO26s-IR and generate Exp 7 plots.")
    p_eval.add_argument(
        "--test-dir",
        type=Path,
        default=Path("./data/processed/ir_specialist/images/test"),
    )
    p_eval.add_argument(
        "--unet-weights",
        type=Path,
        default=Path("./runs/exp7_denoising/unet/best.pt"),
    )
    p_eval.add_argument(
        "--rf-weights",
        type=Path,
        default=Path("./runs/exp7_denoising/rectified_flow/best.pt"),
    )
    p_eval.add_argument("--detector-weights", type=Path, required=True)
    p_eval.add_argument("--sigmas", type=float, nargs="+", default=list(DEFAULT_SIGMA_LEVELS))
    p_eval.add_argument("--rf-steps", type=int, nargs="+", default=[1, 2, 4])
    p_eval.add_argument("--max-images", type=int, default=2000)
    p_eval.add_argument("--imgsz", type=int, default=640)
    p_eval.add_argument("--batch", type=int, default=32)
    p_eval.add_argument("--conf", type=float, default=0.25)
    p_eval.add_argument("--iou", type=float, default=0.50)
    p_eval.add_argument("--eval-conf-min", type=float, default=0.001)
    p_eval.add_argument("--max-det", type=int, default=300)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--device", type=str, default="auto")
    p_eval.add_argument("--output-csv", type=Path, default=Path("experiments/results/exp7_denoising_ir.csv"))
    p_eval.add_argument("--output-json", type=Path, default=Path("experiments/results/exp7_denoising_ir.json"))
    p_eval.add_argument("--psnr-map-png", type=Path, default=Path("experiments/figures/exp7_psnr_vs_map.png"))
    p_eval.add_argument("--visual-png", type=Path, default=Path("experiments/figures/exp7_visual_comparison.png"))

    p_plot = subparsers.add_parser("plot", help="Regenerate Exp 7 PSNR vs. mAP plot from saved CSV/JSON.")
    p_plot.add_argument("--input-csv", type=Path, default=Path("experiments/results/exp7_denoising_ir.csv"))
    p_plot.add_argument("--output-png", type=Path, default=Path("experiments/figures/exp7_psnr_vs_map.png"))

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        models = ["unet", "rectified_flow"] if args.model == "both" else [args.model]
        for m in models:
            train_denoiser(
                model_type=m,
                train_dir=args.train_dir,
                val_dir=args.val_dir,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                crop_size=args.crop_size,
                lr=args.lr,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                val_sigma=args.val_sigma,
                val_max_images=args.val_max_images,
                base_channels=args.base_channels,
                workers=args.workers,
                seed=args.seed,
                device_arg=args.device,
            )
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "plot":
        with args.input_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        plot_exp7_psnr_vs_map(rows, args.output_png)


if __name__ == "__main__":
    main()
