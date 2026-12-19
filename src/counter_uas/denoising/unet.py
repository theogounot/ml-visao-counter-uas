"""Lightweight Residual U-Net Denoiser for thermal IR imagery (MLiE_11)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from counter_uas.denoising._blocks import UNetBackbone


class UNetDenoiser(nn.Module):
    """Residual Encoder-Decoder U-Net with skip connections for IR denoising.

    Predicts a residual correction ``r = net(x_noisy)`` and outputs
    ``x_hat = clamp(x_noisy + r, 0, 1)``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4, 4),
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.backbone = UNetBackbone(
            in_channels=in_channels,
            out_channels=in_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=None,
            groups=groups,
        )

    def forward(self, x_noisy: torch.Tensor) -> torch.Tensor:
        """Denoise ``x_noisy`` (shape ``(B, C, H, W)`` in ``[0, 1]``)."""
        residual = self.backbone(x_noisy)
        return torch.clamp(x_noisy + residual, 0.0, 1.0)

    def denoise(self, x_noisy: torch.Tensor) -> torch.Tensor:
        """Alias for :meth:`forward` matching the common denoiser interface."""
        return self.forward(x_noisy)

    def compute_loss(
        self,
        x_clean: torch.Tensor,
        x_noisy: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute pixelwise MSE reconstruction loss (direct PSNR objective)."""
        x_hat = self.forward(x_noisy)
        loss = F.mse_loss(x_hat, x_clean)
        return loss, {"loss": float(loss.detach().item())}
