"""Rectified Flow / Conditional Flow Matching Denoiser for thermal IR imagery (MLiE_11)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from counter_uas.denoising._blocks import SinusoidalTimeEmbedding, UNetBackbone


class RectifiedFlowDenoiser(nn.Module):
    """Straight-path Conditional Flow Matching denoiser ``v_theta(x_t, t)``.

    Training interpolates linearly from noisy observation ``x_0 = x_noisy`` to clean
    image ``x_1 = x_clean`` via ``x_t = (1 - t) * x_noisy + t * x_clean`` and regresses
    the constant target velocity ``x_clean - x_noisy``. Inference integrates the learned
    velocity field using deterministic Euler steps (``steps in {1, 2, 4}``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4, 4),
        time_embed_dim: int = 64,
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.time_embed_dim = time_embed_dim

        time_mlp_dim = base_channels * 4
        self.sin_emb = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_mlp_dim),
            nn.SiLU(),
            nn.Linear(time_mlp_dim, time_mlp_dim),
        )
        self.backbone = UNetBackbone(
            in_channels=in_channels,
            out_channels=in_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=time_mlp_dim,
            groups=groups,
        )

    def _embed_time(self, t: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        if t.ndim == 0:
            t_vec = t.expand(batch_size)
        else:
            t_vec = t.reshape(-1)
            if t_vec.numel() == 1 and batch_size > 1:
                t_vec = t_vec.expand(batch_size)
            elif t_vec.numel() != batch_size:
                raise ValueError(f"Expected t with 1 or {batch_size} elements, got {t_vec.numel()}")
        return self.time_mlp(self.sin_emb(t_vec.to(device=device)))

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        """Predict velocity field ``v_theta(x_t, t)`` for state ``x_t`` at time ``t``."""
        t_tensor = (
            t
            if isinstance(t, torch.Tensor)
            else torch.tensor(float(t), device=x_t.device, dtype=torch.float32)
        )
        t_emb = self._embed_time(t_tensor, x_t.shape[0], x_t.device)
        return self.backbone(x_t, t_emb)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        """Alias for :meth:`predict_velocity`."""
        return self.predict_velocity(x_t, t)

    def compute_loss(
        self,
        x_clean: torch.Tensor,
        x_noisy: torch.Tensor,
        t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute velocity-matching MSE ``||v_theta(x_t, t) - (x_clean - x_noisy)||^2``."""
        bsz = x_clean.shape[0]
        if t is None:
            t_vec = torch.rand(bsz, device=x_clean.device, dtype=torch.float32)
        else:
            t_vec = t.to(device=x_clean.device, dtype=torch.float32).reshape(-1)
            if t_vec.numel() == 1 and bsz > 1:
                t_vec = t_vec.expand(bsz)

        t_4d = t_vec.view(bsz, 1, 1, 1).to(dtype=x_clean.dtype)
        x_t = (1.0 - t_4d) * x_noisy + t_4d * x_clean
        target_v = x_clean - x_noisy
        pred_v = self.predict_velocity(x_t, t_vec)
        loss = F.mse_loss(pred_v, target_v)
        return loss, {"loss": float(loss.detach().item())}

    def sample(
        self,
        x_noisy: torch.Tensor,
        *,
        steps: int = 4,
        clamp_output: bool = True,
    ) -> torch.Tensor:
        """Integrate the learned ODE from ``t=0`` (noisy) to ``t=1`` (clean) via Euler steps."""
        if steps < 1:
            raise ValueError(f"ODE steps must be >= 1, got {steps}")

        dt = 1.0 / float(steps)
        x = x_noisy
        bsz = x.shape[0]
        for step in range(steps):
            t_val = torch.full((bsz,), step * dt, device=x.device, dtype=torch.float32)
            v = self.predict_velocity(x, t_val)
            x = x + dt * v
        return torch.clamp(x, 0.0, 1.0) if clamp_output else x

    def denoise(self, x_noisy: torch.Tensor, *, steps: int = 4) -> torch.Tensor:
        """Denoise ``x_noisy`` using ``steps`` deterministic Euler ODE steps."""
        return self.sample(x_noisy, steps=steps, clamp_output=True)
