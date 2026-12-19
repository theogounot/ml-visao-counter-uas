"""Shared U-Net building blocks with optional sinusoidal time + FiLM modulation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for continuous flow time ``t in [0, 1]``."""

    def __init__(self, embed_dim: int, max_period: float = 1000.0) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even, got {embed_dim}")
        self.embed_dim = embed_dim
        self.max_period = max_period
        half = embed_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_flat = t.reshape(-1).to(dtype=torch.float32) * 1000.0
        args = t_flat[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _num_groups(channels: int, max_groups: int) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual conv block with GroupNorm, SiLU, and optional FiLM time conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_dim: int | None = None,
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_channels, groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_num_groups(out_channels, groups), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.time_proj = nn.Linear(time_dim, out_channels * 2) if time_dim is not None else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.norm2(h)
        if self.time_proj is not None and t_emb is not None:
            scale, shift = self.time_proj(self.act(t_emb)).chunk(2, dim=-1)
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.act(h))
        return h + self.skip(x)


class Downsample2d(nn.Module):
    """Spatial 2x downsampling via strided 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2d(nn.Module):
    """Spatial 2x upsampling via nearest-neighbor interpolation + 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNetBackbone(nn.Module):
    """Encoder-decoder U-Net with skip connections shared by U-Net and Rectified Flow."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        *,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4, 4),
        time_dim: int | None = None,
        groups: int = 8,
    ) -> None:
        super().__init__()
        if len(channel_mults) < 2:
            raise ValueError("channel_mults must have at least 2 levels")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.divisor = 2 ** (len(channel_mults) - 1)

        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        chs = [base_channels * m for m in channel_mults]
        cur_ch = base_channels
        for idx, next_ch in enumerate(chs):
            self.enc_blocks.append(
                nn.ModuleList(
                    [
                        ResBlock(cur_ch, next_ch, time_dim=time_dim, groups=groups),
                        ResBlock(next_ch, next_ch, time_dim=time_dim, groups=groups),
                    ]
                )
            )
            cur_ch = next_ch
            if idx < len(chs) - 1:
                self.downs.append(Downsample2d(cur_ch))

        self.mid_block1 = ResBlock(cur_ch, cur_ch, time_dim=time_dim, groups=groups)
        self.mid_block2 = ResBlock(cur_ch, cur_ch, time_dim=time_dim, groups=groups)

        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for idx in range(len(chs) - 1, -1, -1):
            skip_ch = chs[idx]
            self.dec_blocks.append(
                nn.ModuleList(
                    [
                        ResBlock(cur_ch + skip_ch, skip_ch, time_dim=time_dim, groups=groups),
                        ResBlock(skip_ch, skip_ch, time_dim=time_dim, groups=groups),
                    ]
                )
            )
            cur_ch = skip_ch
            if idx > 0:
                self.ups.append(Upsample2d(cur_ch))

        self.out_norm = nn.GroupNorm(_num_groups(cur_ch, groups), cur_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(cur_ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_h = (self.divisor - height % self.divisor) % self.divisor
        pad_w = (self.divisor - width % self.divisor) % self.divisor
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect" if height > 1 and width > 1 else "replicate")

        h = self.stem(x)
        skips: list[torch.Tensor] = []

        for idx, (b1, b2) in enumerate(self.enc_blocks):
            h = b1(h, t_emb)
            h = b2(h, t_emb)
            skips.append(h)
            if idx < len(self.downs):
                h = self.downs[idx](h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        for idx, (b1, b2) in enumerate(self.dec_blocks):
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = b1(h, t_emb)
            h = b2(h, t_emb)
            if idx < len(self.ups):
                h = self.ups[idx](h)

        out = self.out_conv(self.out_act(self.out_norm(h)))
        if pad_h or pad_w:
            out = out[:, :, :height, :width]
        return out
