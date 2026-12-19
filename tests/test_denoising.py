"""Unit tests for IR thermal noise synthesis, metrics, U-Net, Rectified Flow, and Exp 7 plotting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from counter_uas.denoising.exp7_ir_denoising import (
    plot_exp7_psnr_vs_map,
    plot_exp7_visual_comparison,
    select_stratified_test_images,
)
from counter_uas.denoising.metrics import compute_psnr, compute_ssim
from counter_uas.denoising.noise import DEFAULT_SIGMA_LEVELS, add_synthetic_ir_noise_numpy


def test_numpy_noise_determinism_and_monotone_degradation() -> None:
    rng = np.random.default_rng(0)
    clean = np.clip(0.3 + 0.2 * rng.normal(size=(64, 80, 3)), 0.0, 1.0).astype(np.float32)

    noisy_a = add_synthetic_ir_noise_numpy(clean, sigma=0.15, seed=123)
    noisy_b = add_synthetic_ir_noise_numpy(clean, sigma=0.15, seed=123)
    noisy_c = add_synthetic_ir_noise_numpy(clean, sigma=0.15, seed=456)

    assert noisy_a.dtype == np.float32
    assert noisy_a.shape == clean.shape
    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a, noisy_c)
    assert float(noisy_a.min()) >= 0.0 and float(noisy_a.max()) <= 1.0

    # Zero noise leaves image exact; higher sigma lowers PSNR monotonically
    zero = add_synthetic_ir_noise_numpy(clean, sigma=0.0, seed=123)
    assert np.allclose(zero, clean)

    psnrs = [compute_psnr(clean, add_synthetic_ir_noise_numpy(clean, sigma=s, seed=42)) for s in DEFAULT_SIGMA_LEVELS]
    assert psnrs[0] > psnrs[1] > psnrs[2] > psnrs[3]

    # Uint8 roundtrip check
    clean_u8 = np.full((32, 32, 3), 128, dtype=np.uint8)
    noisy_u8 = add_synthetic_ir_noise_numpy(clean_u8, sigma=0.10, seed=7)
    assert noisy_u8.dtype == np.uint8
    assert noisy_u8.shape == clean_u8.shape


def test_psnr_and_ssim_known_values_numpy() -> None:
    clean = np.full((64, 64, 3), 0.5, dtype=np.float32)
    assert math.isinf(compute_psnr(clean, clean))
    assert compute_ssim(clean, clean) == pytest.approx(1.0, abs=1e-6)

    # Constant offset of 0.1 -> MSE = 0.01 -> PSNR = 20.0 dB
    shifted = np.full((64, 64, 3), 0.6, dtype=np.float32)
    assert compute_psnr(clean, shifted) == pytest.approx(20.0, abs=1e-4)

    # Textured image: noisy degrades SSIM strictly below 1.0
    yy, xx = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
    tex = np.stack([0.5 * (yy + xx)] * 3, axis=-1).astype(np.float32)
    noisy = add_synthetic_ir_noise_numpy(tex, sigma=0.20, seed=9)
    ssim_val = compute_ssim(tex, noisy)
    assert 0.0 < ssim_val < 0.9


def test_stratified_test_selection_and_plots(tmp_path: Path) -> None:
    paths = [Path(f"anti_uav_ir_seq{s:02d}_{f:06d}.jpg") for s in range(5) for f in range(0, 200, 5)]
    subset = select_stratified_test_images(paths, max_images=25)
    assert len(subset) == 25
    seqs = {"_".join(p.stem.split("_")[:-1]) for p in subset}
    assert len(seqs) == 5

    rows = [
        {"method": "clean", "sigma": 0.0, "psnr_db": "", "mAP50": 0.92, "AP_tiny": 0.81},
        {"method": "noisy", "sigma": 0.05, "psnr_db": 27.1, "mAP50": 0.85, "AP_tiny": 0.70},
        {"method": "noisy", "sigma": 0.15, "psnr_db": 17.6, "mAP50": 0.45, "AP_tiny": 0.25},
        {"method": "unet", "sigma": 0.05, "psnr_db": 31.2, "mAP50": 0.89, "AP_tiny": 0.76},
        {"method": "unet", "sigma": 0.15, "psnr_db": 25.4, "mAP50": 0.74, "AP_tiny": 0.56},
        {"method": "rf_4step", "sigma": 0.05, "psnr_db": 30.8, "mAP50": 0.90, "AP_tiny": 0.78},
        {"method": "rf_4step", "sigma": 0.15, "psnr_db": 25.1, "mAP50": 0.78, "AP_tiny": 0.62},
    ]
    p1 = tmp_path / "psnr_map.png"
    plot_exp7_psnr_vs_map(rows, p1)
    assert p1.exists() and p1.stat().st_size > 0

    img = np.full((128, 160, 3), 100, dtype=np.uint8)
    ex = [
        {
            "gt_box": np.array([70.0, 56.0, 86.0, 72.0]),
            "clean": {"image": img, "psnr": None, "ssim": 1.0, "conf": 0.92, "pred_box": [70, 56, 86, 72]},
            "noisy": {"image": img, "psnr": 17.5, "ssim": 0.41, "conf": 0.0, "pred_box": None},
            "unet": {"image": img, "psnr": 25.4, "ssim": 0.78, "conf": 0.65, "pred_box": [70, 56, 86, 72]},
            "rf_4step": {"image": img, "psnr": 25.1, "ssim": 0.80, "conf": 0.79, "pred_box": [70, 56, 86, 72]},
        }
    ]
    p2 = tmp_path / "visual.png"
    plot_exp7_visual_comparison(ex, p2, sigma=0.15)
    assert p2.exists() and p2.stat().st_size > 0


def test_torch_noise_metrics_unet_and_rectified_flow() -> None:
    torch = pytest.importorskip("torch")
    from counter_uas.denoising.metrics import compute_psnr_batch, compute_ssim_batch
    from counter_uas.denoising.noise import add_synthetic_ir_noise_torch
    from counter_uas.denoising.rectified_flow import RectifiedFlowDenoiser
    from counter_uas.denoising.unet import UNetDenoiser

    torch.manual_seed(42)
    clean = torch.rand((2, 3, 64, 80), dtype=torch.float32)

    # Deterministic torch noise + tensor sigma
    n1 = add_synthetic_ir_noise_torch(clean, sigma=0.15, seed=99)
    n2 = add_synthetic_ir_noise_torch(clean, sigma=0.15, seed=99)
    assert torch.equal(n1, n2)
    assert n1.shape == clean.shape
    assert float(n1.min()) >= 0.0 and float(n1.max()) <= 1.0

    sig_vec = torch.tensor([0.05, 0.20])
    n_vec = add_synthetic_ir_noise_torch(clean, sigma=sig_vec, seed=99)
    psnr_vec = compute_psnr_batch(clean, n_vec)
    ssim_vec = compute_ssim_batch(clean, n_vec)
    assert psnr_vec.shape == (2,)
    assert ssim_vec.shape == (2,)
    assert float(psnr_vec[0]) > float(psnr_vec[1])
    assert float(ssim_vec[0]) > float(ssim_vec[1])

    # U-Net Denoiser forward & loss
    unet = UNetDenoiser(in_channels=3, base_channels=16, channel_mults=(1, 2, 2))
    out_unet = unet(n1).detach()
    assert out_unet.shape == clean.shape
    assert float(out_unet.min()) >= 0.0 and float(out_unet.max()) <= 1.0
    loss_u, info_u = unet.compute_loss(clean, n1)
    assert loss_u.ndim == 0 and info_u["loss"] >= 0.0

    # Rectified Flow forward, velocity loss, and 1/2/4-step ODE sampling
    rf = RectifiedFlowDenoiser(in_channels=3, base_channels=16, channel_mults=(1, 2, 2), time_embed_dim=32)
    t = torch.tensor([0.0, 0.5])
    vel = rf(n1, t)
    assert vel.shape == clean.shape
    loss_rf, info_rf = rf.compute_loss(clean, n1, t=t)
    assert loss_rf.ndim == 0 and info_rf["loss"] >= 0.0

    for steps in (1, 2, 4):
        restored = rf.sample(n1, steps=steps)
        assert restored.shape == clean.shape
        assert float(restored.min()) >= 0.0 and float(restored.max()) <= 1.0
