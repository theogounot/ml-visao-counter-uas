"""Thermal IR noise simulation, denoising models (U-Net & Rectified Flow), and Exp 7 metrics."""

from __future__ import annotations

from typing import Any

from counter_uas.denoising.metrics import (
    benchmark_latency,
    compute_psnr,
    compute_psnr_batch,
    compute_ssim,
    compute_ssim_batch,
)
from counter_uas.denoising.noise import (
    DEFAULT_SIGMA_LEVELS,
    IRNoiseConfig,
    add_synthetic_ir_noise_numpy,
    add_synthetic_ir_noise_torch,
)

__all__ = [
    "DEFAULT_SIGMA_LEVELS",
    "IRNoiseConfig",
    "RectifiedFlowDenoiser",
    "UNetDenoiser",
    "add_synthetic_ir_noise_numpy",
    "add_synthetic_ir_noise_torch",
    "benchmark_latency",
    "compute_psnr",
    "compute_psnr_batch",
    "compute_ssim",
    "compute_ssim_batch",
]


def __getattr__(name: str) -> Any:
    if name == "UNetDenoiser":
        from counter_uas.denoising.unet import UNetDenoiser

        return UNetDenoiser
    if name == "RectifiedFlowDenoiser":
        from counter_uas.denoising.rectified_flow import RectifiedFlowDenoiser

        return RectifiedFlowDenoiser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
