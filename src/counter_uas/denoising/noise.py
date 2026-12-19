"""Realistic synthetic infrared (IR) thermal sensor noise simulation.

Models the three dominant noise sources of uncooled microbolometer IR sensors:
1. Additive Gaussian sensor readout noise.
2. Signal-dependent Poisson (photon shot) noise.
3. Vertical column-wise Fixed-Pattern Noise (FPN) stripes (offset + subtle gain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

DEFAULT_SIGMA_LEVELS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
_POISSON_MAX_SCALE = 1e5
_SHOT_FLOOR = 0.02


@dataclass(frozen=True)
class IRNoiseConfig:
    """Component weights relative to the overall noise severity ``sigma``."""

    readout_ratio: float = 0.65
    shot_ratio: float = 0.45
    stripe_ratio: float = 0.50
    stripe_gain_ratio: float = 0.15
    correlated_channels: bool = True


def _validate_sigma(sigma: float) -> float:
    val = float(sigma)
    if val < 0.0:
        raise ValueError(f"Noise severity sigma must be >= 0, got {sigma}")
    return val


def add_synthetic_ir_noise_numpy(
    image: np.ndarray,
    sigma: float,
    *,
    seed: int | None = None,
    config: IRNoiseConfig | None = None,
) -> np.ndarray:
    """Apply deterministic synthetic microbolometer IR noise to a NumPy image.

    Parameters
    ----------
    image:
        Clean image array of shape ``(H, W)`` or ``(H, W, C)``.
        ``uint8`` inputs are interpreted in ``[0, 255]`` and returned as ``uint8``;
        floating-point inputs are interpreted in ``[0, 1]`` and returned as ``float32``.
    sigma:
        Noise severity level (e.g. ``0.05``, ``0.10``, ``0.15``, ``0.20``).
    seed:
        Optional RNG seed for deterministic noise generation.
    config:
        Optional component weighting configuration.
    """
    sig = _validate_sigma(sigma)
    cfg = config or IRNoiseConfig()

    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) array, got shape {arr.shape}")

    is_uint8 = arr.dtype == np.uint8
    clean = arr.astype(np.float32) / 255.0 if is_uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)

    if sig == 0.0:
        return arr.copy() if is_uint8 else clean.copy()

    rng = np.random.default_rng(seed)
    height, width = clean.shape[:2]

    if clean.ndim == 2:
        lum = clean
        noise_shape: tuple[int, ...] = (height, width)
        col_shape: tuple[int, ...] = (1, width)
    else:
        channels = clean.shape[2]
        lum = np.mean(clean, axis=2, keepdims=True)
        noise_shape = (height, width, 1 if cfg.correlated_channels else channels)
        col_shape = (1, width, 1)

    readout_std = cfg.readout_ratio * sig
    shot_std = cfg.shot_ratio * sig
    stripe_std = cfg.stripe_ratio * sig
    stripe_gain_std = cfg.stripe_gain_ratio * sig

    # 1. Gaussian sensor readout noise
    readout = rng.normal(0.0, readout_std, size=noise_shape).astype(np.float32)

    # 2. Signal-dependent Poisson (photon shot) noise
    shot_base = np.clip(lum, _SHOT_FLOOR, 1.0)
    if not cfg.correlated_channels and clean.ndim == 3:
        shot_base = np.broadcast_to(shot_base, noise_shape)
    if shot_std > 0.0:
        lam_scale = 1.0 / (shot_std * shot_std)
        if lam_scale <= _POISSON_MAX_SCALE:
            counts = rng.poisson(shot_base * lam_scale).astype(np.float32)
            shot = (counts / np.float32(lam_scale)) - shot_base
        else:
            shot = rng.normal(0.0, 1.0, size=noise_shape).astype(np.float32) * (
                np.sqrt(shot_base) * np.float32(shot_std)
            )
    else:
        shot = np.zeros(noise_shape, dtype=np.float32)

    # 3. Uncooled microbolometer vertical column-stripe Fixed-Pattern Noise (FPN)
    col_offset = rng.normal(0.0, stripe_std, size=col_shape).astype(np.float32)
    col_gain = (1.0 + rng.normal(0.0, stripe_gain_std, size=col_shape)).astype(np.float32)

    if clean.ndim == 3 and cfg.correlated_channels:
        # Apply monochrome thermal FPN/readout/shot uniformly while preserving tiny channel deltas
        noisy = lum * col_gain + (clean - lum) + col_offset + readout + shot
    else:
        noisy = clean * col_gain + col_offset + readout + shot

    noisy = np.clip(noisy, 0.0, 1.0)
    if is_uint8:
        return np.rint(noisy * 255.0).astype(np.uint8)
    return noisy.astype(np.float32)


def add_synthetic_ir_noise_torch(
    images: torch.Tensor,
    sigma: float | torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    config: IRNoiseConfig | None = None,
) -> torch.Tensor:
    """Apply synthetic microbolometer IR noise to a PyTorch tensor in ``[0, 1]``.

    Parameters
    ----------
    images:
        Tensor of shape ``(C, H, W)`` or ``(B, C, H, W)`` with values in ``[0, 1]``.
    sigma:
        Scalar noise severity or 1D tensor of shape ``(B,)`` for per-sample severities.
    generator:
        Optional ``torch.Generator`` matching ``images.device``.
    seed:
        Optional seed used if ``generator`` is not supplied.
    config:
        Optional component weighting configuration.
    """
    import torch

    if images.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got {tuple(images.shape)}")

    cfg = config or IRNoiseConfig()
    squeeze_batch = images.ndim == 3
    orig_dtype = images.dtype
    x = images.unsqueeze(0) if squeeze_batch else images
    x_f = x.detach().to(dtype=torch.float32).clamp(0.0, 1.0)
    bsz, channels, height, width = x_f.shape

    if isinstance(sigma, torch.Tensor):
        sig = sigma.to(device=x_f.device, dtype=torch.float32).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(bsz)
        elif sig.numel() != bsz:
            raise ValueError(f"Expected sigma of length 1 or {bsz}, got {sig.numel()}")
        if torch.any(sig < 0.0):
            raise ValueError("Noise severity sigma must be >= 0")
    else:
        sig_val = _validate_sigma(sigma)
        if sig_val == 0.0:
            out = x_f.to(dtype=orig_dtype)
            return out.squeeze(0) if squeeze_batch else out
        sig = torch.full((bsz,), sig_val, device=x_f.device, dtype=torch.float32)

    gen = generator
    if gen is None and seed is not None:
        gen = torch.Generator(device=x_f.device).manual_seed(int(seed))

    sig_4d = sig.view(bsz, 1, 1, 1)
    readout_std = sig_4d * cfg.readout_ratio
    shot_std = sig_4d * cfg.shot_ratio
    stripe_std = sig_4d * cfg.stripe_ratio
    stripe_gain_std = sig_4d * cfg.stripe_gain_ratio

    lum = x_f.mean(dim=1, keepdim=True)
    noise_ch = 1 if cfg.correlated_channels else channels

    # 1. Gaussian sensor readout noise
    readout = torch.randn((bsz, noise_ch, height, width), device=x_f.device, dtype=torch.float32, generator=gen)
    readout = readout * readout_std

    # 2. Signal-dependent Poisson (photon shot) noise
    shot_base = lum.clamp(min=_SHOT_FLOOR, max=1.0)
    if noise_ch > 1:
        shot_base = shot_base.expand(bsz, noise_ch, height, width)

    min_shot = float(shot_std.min().item())
    if float(shot_std.max().item()) == 0.0:
        shot = torch.zeros_like(readout)
    elif min_shot > 0.0 and (1.0 / (min_shot * min_shot)) <= _POISSON_MAX_SCALE:
        lam_scale = 1.0 / (shot_std * shot_std)
        counts = torch.poisson(shot_base * lam_scale, generator=gen)
        shot = (counts / lam_scale) - shot_base
    else:
        # CLT Gaussian approximation avoids huge Poisson rate overflow for very small sigma
        z_shot = torch.randn(shot_base.shape, device=x_f.device, dtype=torch.float32, generator=gen)
        shot = z_shot * torch.sqrt(shot_base) * shot_std

    # 3. Vertical column-stripe Fixed-Pattern Noise (FPN)
    col_offset = (
        torch.randn((bsz, 1, 1, width), device=x_f.device, dtype=torch.float32, generator=gen) * stripe_std
    )
    col_gain = 1.0 + (
        torch.randn((bsz, 1, 1, width), device=x_f.device, dtype=torch.float32, generator=gen) * stripe_gain_std
    )

    if cfg.correlated_channels:
        noisy = lum * col_gain + (x_f - lum) + col_offset + readout + shot
    else:
        noisy = x_f * col_gain + col_offset + readout + shot

    noisy = noisy.clamp(0.0, 1.0).to(dtype=orig_dtype)
    return noisy.squeeze(0) if squeeze_batch else noisy
