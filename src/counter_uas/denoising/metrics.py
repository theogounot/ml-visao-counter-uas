"""Image restoration metrics (PSNR, SSIM) and latency benchmarking utilities."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    import torch


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _to_numpy_float(arr: np.ndarray, data_range: float) -> np.ndarray:
    x = np.asarray(arr)
    if x.dtype == np.uint8:
        return x.astype(np.float64) * (data_range / 255.0)
    return x.astype(np.float64)


def compute_psnr(
    clean: np.ndarray | torch.Tensor,
    restored: np.ndarray | torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between ``clean`` and ``restored`` images."""
    if _is_torch_tensor(clean) or _is_torch_tensor(restored):
        vals = compute_psnr_batch(clean, restored, data_range=data_range)  # type: ignore[arg-type]
        return float(vals.mean().item())

    a = _to_numpy_float(np.asarray(clean), data_range)
    b = _to_numpy_float(np.asarray(restored), data_range)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for PSNR: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((data_range * data_range) / mse))


def compute_psnr_batch(
    clean: torch.Tensor,
    restored: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample PSNR (dB) for ``(C, H, W)`` or ``(B, C, H, W)`` tensors."""
    import torch

    a = clean.detach().to(dtype=torch.float32)
    b = restored.detach().to(dtype=torch.float32)
    if a.ndim == 3:
        a = a.unsqueeze(0)
    if b.ndim == 3:
        b = b.unsqueeze(0)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for PSNR batch: {tuple(a.shape)} vs {tuple(b.shape)}")

    mse = torch.mean((a - b) ** 2, dim=(1, 2, 3))
    psnr = torch.full_like(mse, float("inf"))
    nonzero = mse > 0.0
    psnr[nonzero] = 10.0 * torch.log10((data_range * data_range) / mse[nonzero])
    return psnr


def _gaussian_window_2d(window_size: int, sigma: float, channels: int, device: Any, dtype: Any) -> Any:
    import torch

    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).view(1, 1, window_size, window_size)
    return g2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim_batch(
    clean: torch.Tensor,
    restored: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute per-sample Structural Similarity Index (SSIM) for PyTorch tensors."""
    import torch
    import torch.nn.functional as F

    a = clean.detach().to(dtype=torch.float32)
    b = restored.detach().to(dtype=torch.float32)
    if a.ndim == 3:
        a = a.unsqueeze(0)
    if b.ndim == 3:
        b = b.unsqueeze(0)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for SSIM batch: {tuple(a.shape)} vs {tuple(b.shape)}")

    _, channels, height, width = a.shape
    win = min(window_size, height, width)
    if win % 2 == 0:
        win = max(1, win - 1)
    pad = win // 2

    kernel = _gaussian_window_2d(win, sigma, channels, a.device, a.dtype)
    mu1 = F.conv2d(a, kernel, padding=pad, groups=channels)
    mu2 = F.conv2d(b, kernel, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(a * a, kernel, padding=pad, groups=channels) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(b * b, kernel, padding=pad, groups=channels) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(a * b, kernel, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def compute_ssim(
    clean: np.ndarray | torch.Tensor,
    restored: np.ndarray | torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute Structural Similarity Index (SSIM) between ``clean`` and ``restored`` images."""
    if _is_torch_tensor(clean) or _is_torch_tensor(restored):
        vals = compute_ssim_batch(
            clean,  # type: ignore[arg-type]
            restored,  # type: ignore[arg-type]
            data_range=data_range,
            window_size=window_size,
            sigma=sigma,
        )
        return float(vals.mean().item())

    a = _to_numpy_float(np.asarray(clean), data_range)
    b = _to_numpy_float(np.asarray(restored), data_range)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for SSIM: {a.shape} vs {b.shape}")
    if a.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image for NumPy SSIM, got shape {a.shape}")

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    truncate = ((window_size - 1) / 2.0) / sigma

    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]

    channel_ssims: list[float] = []
    for ch in range(a.shape[2]):
        x = a[..., ch]
        y = b[..., ch]
        mu1 = gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")
        mu2 = gaussian_filter(y, sigma=sigma, truncate=truncate, mode="reflect")
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        s1_sq = np.maximum(0.0, gaussian_filter(x * x, sigma=sigma, truncate=truncate, mode="reflect") - mu1_sq)
        s2_sq = np.maximum(0.0, gaussian_filter(y * y, sigma=sigma, truncate=truncate, mode="reflect") - mu2_sq)
        s12 = gaussian_filter(x * y, sigma=sigma, truncate=truncate, mode="reflect") - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        channel_ssims.append(float(np.mean(num / den)))

    return float(np.mean(channel_ssims))


def benchmark_latency(
    fn: Callable[[torch.Tensor], Any],
    sample_input: torch.Tensor,
    *,
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, float]:
    """Benchmark forward latency (ms/frame and FPS) with proper CUDA synchronization."""
    import torch

    is_cuda = sample_input.is_cuda
    with torch.inference_mode():
        for _ in range(max(1, warmup)):
            fn(sample_input)
        if is_cuda:
            torch.cuda.synchronize(sample_input.device)

        times_ms: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            fn(sample_input)
            if is_cuda:
                torch.cuda.synchronize(sample_input.device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    batch_size = int(sample_input.shape[0]) if sample_input.ndim >= 4 else 1
    ms_per_frame = mean_ms / max(1, batch_size)
    return {
        "mean_ms": round(ms_per_frame, 4),
        "median_ms": round(float(np.median(arr)) / max(1, batch_size), 4),
        "p95_ms": round(float(np.percentile(arr, 95)) / max(1, batch_size), 4),
        "fps": round(1000.0 / ms_per_frame, 2) if ms_per_frame > 0.0 else 0.0,
    }
