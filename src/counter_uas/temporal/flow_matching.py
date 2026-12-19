"""Conditional Flow Matching (Rectified Flow) trajectory distribution head (MLiE_11)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal embedding for continuous flow time ``t in [0, 1]``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be even, got {dim}")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _FiLMResBlock1D(nn.Module):
    """Residual 1D temporal convolution block with FiLM conditioning."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, H, C), cond: (B, C_cond)
        h = self.norm1(x)
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = F.silu(h)
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.silu(self.norm2(h)))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return x + h


class ConditionalFlowMatcher(nn.Module):
    """Straight-path Conditional Flow Matching (CFM) for future trajectory displacements.

    Learns the conditional velocity field ``v_theta(y_t, t | h)`` transporting Gaussian
    noise ``y_0 ~ N(0, I)`` to scaled relative displacements ``y_1 = disp_scale * d_future``
    along straight paths ``y_t = (1 - t) * y_0 + t * y_1``.
    """

    def __init__(
        self,
        cond_dim: int,
        horizon_len: int = 15,
        hidden_dim: int = 192,
        time_dim: int = 32,
        disp_scale: float = 10.0,
        num_blocks: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.horizon_len = horizon_len
        self.hidden_dim = hidden_dim
        self.disp_scale = float(disp_scale)

        self.in_proj = nn.Linear(2, hidden_dim)
        self.horizon_pos = nn.Parameter(torch.randn(1, horizon_len, hidden_dim) * 0.02)

        self.sin_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [_FiLMResBlock1D(hidden_dim, hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 2)

    def _format_time(self, t: torch.Tensor | float, batch_size: int, device: torch.device) -> torch.Tensor:
        if isinstance(t, torch.Tensor):
            t_vec = t.to(device=device, dtype=torch.float32).reshape(-1)
            if t_vec.numel() == 1 and batch_size > 1:
                t_vec = t_vec.expand(batch_size)
            elif t_vec.numel() != batch_size:
                raise ValueError(f"Expected t with 1 or {batch_size} entries, got {t_vec.numel()}")
            return t_vec
        return torch.full((batch_size,), float(t), device=device, dtype=torch.float32)

    def predict_velocity(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor | float,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ODE velocity ``v_theta(y_t, t | cond)`` of shape ``(B, H, 2)``."""
        bsz, h_len, _ = y_t.shape
        if h_len != self.horizon_len:
            raise ValueError(f"Expected horizon_len={self.horizon_len}, got {h_len}")

        t_vec = self._format_time(t, bsz, y_t.device)
        ctx = self.cond_proj(cond) + self.time_mlp(self.sin_emb(t_vec)).to(dtype=cond.dtype)
        h = self.in_proj(y_t) + self.horizon_pos.to(dtype=y_t.dtype)
        for blk in self.blocks:
            h = blk(h, ctx)
        return self.out_proj(self.out_norm(h))

    def compute_loss(
        self,
        cond: torch.Tensor,
        target_disp: torch.Tensor,
        *,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Conditional Flow Matching velocity MSE loss."""
        bsz = target_disp.shape[0]
        y_1 = target_disp * self.disp_scale
        y_0 = torch.randn_like(y_1) if noise is None else noise.to(dtype=y_1.dtype, device=y_1.device)

        if t is None:
            t_vec = torch.rand((bsz,), device=y_1.device, dtype=torch.float32)
        else:
            t_vec = self._format_time(t, bsz, y_1.device)

        t_3d = t_vec.view(bsz, 1, 1).to(dtype=y_1.dtype)
        y_t = (1.0 - t_3d) * y_0 + t_3d * y_1
        target_v = y_1 - y_0
        pred_v = self.predict_velocity(y_t, t_vec, cond)
        loss = F.mse_loss(pred_v, target_v)
        return loss, {"cfm_loss": float(loss.detach().item())}

    def sample(
        self,
        cond: torch.Tensor,
        *,
        num_samples: int = 16,
        steps: int = 4,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate the straight-path ODE in ``steps`` Euler steps to draw ``M`` trajectories.

        Returns relative displacements of shape ``(B, M, H, 2)``.
        """
        if steps < 1:
            raise ValueError(f"ODE steps must be >= 1, got {steps}")
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")

        bsz = cond.shape[0]
        cond_exp = cond.unsqueeze(1).expand(bsz, num_samples, self.cond_dim).reshape(bsz * num_samples, self.cond_dim)

        if deterministic:
            y = torch.zeros(
                (bsz * num_samples, self.horizon_len, 2),
                device=cond.device,
                dtype=cond.dtype,
            )
        else:
            y = torch.randn(
                (bsz * num_samples, self.horizon_len, 2),
                device=cond.device,
                dtype=cond.dtype,
                generator=generator,
            )

        dt = 1.0 / float(steps)
        for step in range(steps):
            t_val = step * dt
            v = self.predict_velocity(y, t_val, cond_exp)
            y = y + dt * v

        disp = y.view(bsz, num_samples, self.horizon_len, 2) / self.disp_scale
        return disp
