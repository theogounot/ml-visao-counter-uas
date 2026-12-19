"""Temporal models for Counter-UAS (Kalman, LSTM, Mamba SSM, Looped Transformer, LiFT-Track)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from counter_uas.temporal.dataset import (
    DEFAULT_H_FUTURE,
    DEFAULT_T_HIST,
    FEATURE_DIM,
    compute_kinematic_features,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from counter_uas.temporal.flow_matching import ConditionalFlowMatcher

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU smoke environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    ConditionalFlowMatcher = None  # type: ignore[assignment,misc]
    _HAS_TORCH = False


def binary_entropy_norm(p: float) -> float:
    """Normalized binary Shannon entropy in ``[0.0, 1.0]`` (base-2)."""
    p_clip = min(max(float(p), 1e-6), 1.0 - 1e-6)
    h = -(p_clip * math.log2(p_clip) + (1.0 - p_clip) * math.log2(1.0 - p_clip))
    return float(min(max(h, 0.0), 1.0))


def select_k_loops(
    entropy: float,
    near_geofence: bool = False,
    *,
    k_min: int = 2,
    k_max: int = 8,
    entropy_threshold: float = 0.45,
) -> int:
    """Adaptive Test-Time Compute policy choosing loop depth ``K in [k_min, k_max]``.

    - Clear, distant targets stay at ``k_min`` (default 2).
    - Near-geofence OR ambiguous kinematics escalate to intermediate/high loops (``6``).
    - Both near-geofence AND ambiguous kinematics escalate to ``k_max`` (default 8).
    """
    k_lo = max(1, int(k_min))
    k_hi = max(k_lo, int(k_max))
    ambiguous = float(entropy) >= float(entropy_threshold)
    if near_geofence and ambiguous:
        return k_hi
    if near_geofence or ambiguous:
        mid = max(k_lo + 1, min(k_hi, int(round(0.75 * k_hi))))
        return mid
    return k_lo


def prepare_history_array(
    history_seq: np.ndarray,
    *,
    target_len: int = DEFAULT_T_HIST,
) -> np.ndarray:
    """Normalize a ``(T, 4)``, ``(T, 9)``, or ``(T, 12)`` sequence into ``(target_len, 12)`` float32."""
    arr = np.asarray(history_seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty history_seq, got shape {arr.shape}")
    if arr.shape[1] == 4:
        arr = compute_kinematic_features(arr)
    elif arr.shape[1] == 9:
        # Track.history layout: [cx, cy, w, h, vx, vy, aspect_ratio, conf_drone, conf_bird]
        arr = compute_kinematic_features(arr[:, :4], conf_drone=arr[:, 7], conf_bird=arr[:, 8])
    elif arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected feature dim 4, 9, or {FEATURE_DIM}, got {arr.shape[1]}")

    if arr.shape[0] < target_len:
        pad = np.repeat(arr[:1], target_len - arr.shape[0], axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    elif arr.shape[0] > target_len:
        arr = arr[-target_len:]
    return arr.astype(np.float32, copy=False)


class KalmanBaseline:
    """Constant-velocity 2D Kalman filter baseline (deterministic linear extrapolation)."""

    def __init__(
        self,
        horizon_len: int = DEFAULT_H_FUTURE,
        process_noise: float = 1e-4,
        measurement_noise: float = 1e-3,
    ) -> None:
        self.horizon_len = int(horizon_len)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._Q = np.eye(4, dtype=np.float64) * self.process_noise
        self._R = np.eye(2, dtype=np.float64) * self.measurement_noise
        self._I = np.eye(4, dtype=np.float64)

    def _filter_and_extrapolate_one(self, hist: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        # hist: (T, 12) or (T, 4)
        t_len = hist.shape[0]
        x = np.array([float(hist[0, 0]), float(hist[0, 1]), 0.0, 0.0], dtype=np.float64)
        if t_len >= 2:
            x[2] = float(hist[1, 0] - hist[0, 0])
            x[3] = float(hist[1, 1] - hist[0, 1])
        P = np.diag([self.measurement_noise, self.measurement_noise, 0.05, 0.05])

        for t in range(1, t_len):
            x = self._F @ x
            P = self._F @ P @ self._F.T + self._Q
            z = np.array([float(hist[t, 0]), float(hist[t, 1])], dtype=np.float64)
            y = z - self._H @ x
            S = self._H @ P @ self._H.T + self._R
            K = P @ self._H.T @ np.linalg.inv(S)
            x = x + K @ y
            P = (self._I - K @ self._H) @ P

        last_xy = hist[-1, :2].astype(np.float32)
        fut_abs = np.zeros((self.horizon_len, 2), dtype=np.float32)
        state = x.copy()
        for step in range(self.horizon_len):
            state = self._F @ state
            fut_abs[step, 0] = float(state[0])
            fut_abs[step, 1] = float(state[1])
        fut_disp = (fut_abs - last_xy[None, :]).astype(np.float32)

        if hist.shape[1] >= 12:
            # EMA of detector class confidence (Kalman has no kinematic classifier)
            p_ema = 0.5
            for t in range(t_len):
                cd = float(hist[t, 10])
                cb = float(hist[t, 11])
                denom = cd + cb
                obs = (cd / denom) if denom > 1e-6 else 0.5
                p_ema = 0.65 * p_ema + 0.35 * obs
            p_drone = float(np.clip(p_ema, 1e-4, 1.0 - 1e-4))
        else:
            p_drone = 0.5
        return fut_disp, fut_abs, p_drone

    def predict_batch(self, history: np.ndarray) -> dict[str, np.ndarray]:
        """Run Kalman extrapolation over a batch ``(B, T, D)``."""
        arr = np.asarray(history, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D batch (B, T, D), got {arr.shape}")
        bsz = arr.shape[0]
        disps = np.zeros((bsz, self.horizon_len, 2), dtype=np.float32)
        abss = np.zeros((bsz, self.horizon_len, 2), dtype=np.float32)
        probs = np.zeros((bsz,), dtype=np.float32)
        for i in range(bsz):
            d, a, p = self._filter_and_extrapolate_one(arr[i])
            disps[i] = d
            abss[i] = a
            probs[i] = p
        return {"pred_disp": disps, "pred_abs": abss, "p_drone": probs}

    def predict_step(
        self,
        history_seq: np.ndarray,
        *,
        near_geofence: bool = False,
        num_samples: int = 16,
    ) -> dict[str, Any]:
        """Unified single-track inference API matching :class:`LiFTTrack`."""
        del near_geofence
        arr = prepare_history_array(history_seq, target_len=max(2, len(history_seq)))
        disp, fut_abs, p_drone = self._filter_and_extrapolate_one(arr)
        trajs = np.broadcast_to(fut_abs[None, :, :], (num_samples, self.horizon_len, 2)).copy()
        disps = np.broadcast_to(disp[None, :, :], (num_samples, self.horizon_len, 2)).copy()
        return {
            "p_drone": float(p_drone),
            "trajectories_M_H_2": trajs,
            "k_loops": 1,
            "entropy": binary_entropy_norm(p_drone),
            "mean_trajectory_H_2": fut_abs,
            "displacements_M_H_2": disps,
        }


if _HAS_TORCH:

    def _center_trajectory_features(history: torch.Tensor) -> torch.Tensor:
        """Make spatial positions translation-invariant by centering ``(cx, cy)`` at the last frame."""
        centered = history.clone()
        centered[:, :, 0:2] = centered[:, :, 0:2] - centered[:, -1:, 0:2]
        return centered


    class _HeadPair(nn.Module):
        """Shared classification + deterministic displacement heads."""

        def __init__(self, d_model: int, horizon_len: int) -> None:
            super().__init__()
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            self.traj_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, horizon_len * 2),
            )
            self.horizon_len = horizon_len

        def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logit = self.cls_head(h).squeeze(-1)
            disp = self.traj_head(h).view(h.shape[0], self.horizon_len, 2)
            return logit, disp


    class LSTMForecaster(nn.Module):
        """2-layer Encoder-Decoder LSTM baseline (`MLiE_5`)."""

        model_name: str = "lstm"

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            hidden_dim: int = 128,
            num_layers: int = 2,
            horizon_len: int = DEFAULT_H_FUTURE,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.feature_dim = feature_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.horizon_len = horizon_len

            self.in_proj = nn.Linear(feature_dim, hidden_dim)
            self.encoder = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.decoder = nn.LSTM(
                input_size=2 + hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.step_proj = nn.Linear(hidden_dim, 2)
            self.cls_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, history: torch.Tensor) -> dict[str, torch.Tensor]:
            bsz = history.shape[0]
            enc_in = F.gelu(self.in_proj(_center_trajectory_features(history)))
            _, (h_n, c_n) = self.encoder(enc_in)
            ctx = h_n[-1]
            cls_logit = self.cls_head(ctx).squeeze(-1)

            # Autoregressive / step-conditioned LSTM decoder over H_future steps
            dec_state = (h_n, c_n)
            prev_step = torch.zeros((bsz, 1, 2), device=history.device, dtype=history.dtype)
            ctx_step = ctx.unsqueeze(1)
            preds: list[torch.Tensor] = []
            for _ in range(self.horizon_len):
                dec_in = torch.cat([prev_step, ctx_step], dim=-1)
                dec_out, dec_state = self.decoder(dec_in, dec_state)
                delta = self.step_proj(dec_out)
                next_disp = prev_step + delta
                preds.append(next_disp)
                prev_step = next_disp
            pred_disp = torch.cat(preds, dim=1)
            return {"cls_logit": cls_logit, "pred_disp": pred_disp, "latent": ctx}


    class _SelectiveSSMBlock(nn.Module):
        """Pure-PyTorch Selective State Space block (Mamba-style O(L) scan)."""

        def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_inner = d_model * expand
            self.d_state = d_state
            self.dt_rank = max(8, d_model // 8)

            self.norm = nn.LayerNorm(d_model)
            self.in_proj = nn.Linear(d_model, self.d_inner * 2)
            self.conv1d = nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner,
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)

            a_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
            self.A_log = nn.Parameter(torch.log(a_init))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            h = self.norm(x)
            xz = self.in_proj(h)
            x_b, z_b = xz.chunk(2, dim=-1)

            x_c = self.conv1d(x_b.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
            x_c = F.silu(x_c)

            ssm_params = self.x_proj(x_c)
            dt_in, b_mat, c_mat = torch.split(
                ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            dt = F.softplus(self.dt_proj(dt_in))
            A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

            state = torch.zeros(
                (bsz, self.d_inner, self.d_state),
                device=x.device,
                dtype=torch.float32,
            )
            ys: list[torch.Tensor] = []
            x_f = x_c.float()
            dt_f = dt.float()
            b_f = b_mat.float()
            c_f = c_mat.float()
            d_vec = self.D.float().view(1, self.d_inner)

            for t in range(seq_len):
                dt_t = dt_f[:, t, :]  # (B, d_inner)
                dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
                dBx = (dt_t * x_f[:, t, :]).unsqueeze(-1) * b_f[:, t, :].unsqueeze(1)
                state = state * dA + dBx
                y_t = (state * c_f[:, t, :].unsqueeze(1)).sum(dim=-1) + d_vec * x_f[:, t, :]
                ys.append(y_t)

            y = torch.stack(ys, dim=1).to(dtype=x.dtype)
            y = y * F.silu(z_b)
            return x + self.drop(self.out_proj(y))


    class MambaSSMForecaster(nn.Module):
        """Pure-PyTorch Selective State Space Model (Mamba) forecaster."""

        model_name: str = "mamba"

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            d_model: int = 128,
            num_layers: int = 3,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            horizon_len: int = DEFAULT_H_FUTURE,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.in_proj = nn.Linear(feature_dim, d_model)
            self.blocks = nn.ModuleList(
                [
                    _SelectiveSSMBlock(
                        d_model=d_model,
                        d_state=d_state,
                        d_conv=d_conv,
                        expand=expand,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.out_norm = nn.LayerNorm(d_model)
            self.pool_proj = nn.Linear(d_model * 2, d_model)
            self.heads = _HeadPair(d_model, horizon_len)

        def forward(self, history: torch.Tensor) -> dict[str, torch.Tensor]:
            z = self.in_proj(_center_trajectory_features(history))
            for blk in self.blocks:
                z = blk(z)
            z = self.out_norm(z)
            pooled = torch.tanh(self.pool_proj(torch.cat([z[:, -1, :], z.mean(dim=1)], dim=-1)))
            cls_logit, pred_disp = self.heads(pooled)
            return {"cls_logit": cls_logit, "pred_disp": pred_disp, "latent": pooled}


    class _LoopedTransformerBlock(nn.Module):
        """Pre-LN Transformer block shared across recurrent reasoning loops."""

        def __init__(
            self,
            d_model: int,
            nhead: int,
            dim_feedforward: int,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True,
            )
            self.drop1 = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h, need_weights=False)
            x = x + self.drop1(attn_out)
            x = x + self.ffn(self.norm2(x))
            return x


    class _LoopedBackbone(nn.Module):
        """Weight-shared Looped Transformer backbone with input injection and loop embeddings."""

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            history_len: int = DEFAULT_T_HIST,
            d_model: int = 128,
            nhead: int = 4,
            dim_feedforward: int = 256,
            k_max: int = 8,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.history_len = history_len
            self.k_max = k_max

            self.in_proj = nn.Linear(feature_dim, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, history_len, d_model) * 0.02)
            self.inj_proj = nn.Linear(d_model, d_model)
            self.loop_emb = nn.Embedding(k_max, d_model)
            self.block = _LoopedTransformerBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            self.out_norm = nn.LayerNorm(d_model)
            self.attn_pool = nn.Linear(d_model, 1)

        def encode_input(self, history: torch.Tensor) -> torch.Tensor:
            t_len = history.shape[1]
            pos = self.pos_emb[:, -t_len:, :].to(dtype=history.dtype)
            return self.in_proj(_center_trajectory_features(history)) + pos

        def pool(self, z: torch.Tensor) -> torch.Tensor:
            weights = F.softmax(self.attn_pool(z), dim=1)
            global_ctx = (weights * z).sum(dim=1)
            return self.out_norm(global_ctx + z[:, -1, :])

        def step(self, z: torch.Tensor, x_emb: torch.Tensor, loop_idx: int) -> torch.Tensor:
            idx = min(loop_idx, self.k_max - 1)
            l_emb = self.loop_emb.weight[idx].view(1, 1, -1).to(dtype=x_emb.dtype)
            z_in = x_emb + l_emb if loop_idx == 0 else z + self.inj_proj(x_emb) + l_emb
            return self.block(z_in)

        def forward(
            self,
            history: torch.Tensor,
            *,
            k_loops: int | None = None,
        ) -> list[torch.Tensor]:
            loops = self.k_max if k_loops is None else int(k_loops)
            if loops < 1 or loops > self.k_max:
                raise ValueError(f"k_loops must be in [1, {self.k_max}], got {loops}")
            x_emb = self.encode_input(history)
            z = x_emb
            latents: list[torch.Tensor] = []
            for k in range(loops):
                z = self.step(z, x_emb, k)
                latents.append(self.pool(z))
            return latents


    class LoopedTransformerForecaster(nn.Module):
        """Deterministic Weight-Shared Looped Transformer with Deep Supervision (`MLiE_6`)."""

        model_name: str = "looped_transformer"

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            history_len: int = DEFAULT_T_HIST,
            horizon_len: int = DEFAULT_H_FUTURE,
            d_model: int = 128,
            nhead: int = 4,
            dim_feedforward: int = 256,
            k_max: int = 8,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.k_max = k_max
            self.horizon_len = horizon_len
            self.backbone = _LoopedBackbone(
                feature_dim=feature_dim,
                history_len=history_len,
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                k_max=k_max,
                dropout=dropout,
            )
            self.heads = _HeadPair(d_model, horizon_len)

        def forward(
            self,
            history: torch.Tensor,
            *,
            k_loops: int | None = None,
            return_all_loops: bool = False,
        ) -> dict[str, Any]:
            latents = self.backbone(history, k_loops=k_loops)
            if not return_all_loops:
                cls_logit, pred_disp = self.heads(latents[-1])
                return {"cls_logit": cls_logit, "pred_disp": pred_disp, "latent": latents[-1]}

            logits: list[torch.Tensor] = []
            disps: list[torch.Tensor] = []
            for h in latents:
                lg, dp = self.heads(h)
                logits.append(lg)
                disps.append(dp)
            return {
                "cls_logit": logits[-1],
                "pred_disp": disps[-1],
                "all_cls_logits": logits,
                "all_pred_disps": disps,
                "latents": latents,
            }


    class LiFTTrack(nn.Module):
        """Looped Flow Transformer (`LiFT-Track`) combining Adaptive Looped Compute + CFM."""

        model_name: str = "lift_track"

        def __init__(
            self,
            feature_dim: int = FEATURE_DIM,
            history_len: int = DEFAULT_T_HIST,
            horizon_len: int = DEFAULT_H_FUTURE,
            d_model: int = 128,
            nhead: int = 4,
            dim_feedforward: int = 256,
            k_max: int = 8,
            k_min: int = 2,
            ambiguity_entropy_threshold: float = 0.45,
            cfm_hidden_dim: int = 192,
            cfm_time_dim: int = 32,
            cfm_disp_scale: float = 20.0,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.feature_dim = feature_dim
            self.history_len = history_len
            self.horizon_len = horizon_len
            self.d_model = d_model
            self.nhead = nhead
            self.dim_feedforward = dim_feedforward
            self.k_max = k_max
            self.k_min = k_min
            self.ambiguity_entropy_threshold = ambiguity_entropy_threshold

            self.backbone = _LoopedBackbone(
                feature_dim=feature_dim,
                history_len=history_len,
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                k_max=k_max,
                dropout=dropout,
            )
            self.heads = _HeadPair(d_model, horizon_len)
            self.cls_head = self.heads.cls_head
            self.cfm = ConditionalFlowMatcher(
                cond_dim=d_model,
                horizon_len=horizon_len,
                hidden_dim=cfm_hidden_dim,
                time_dim=cfm_time_dim,
                disp_scale=cfm_disp_scale,
                dropout=min(0.1, dropout),
            )

        def get_config(self) -> dict[str, Any]:
            """Return serializable constructor hyperparameters."""
            return {
                "feature_dim": self.feature_dim,
                "history_len": self.history_len,
                "horizon_len": self.horizon_len,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "dim_feedforward": self.dim_feedforward,
                "k_max": self.k_max,
                "k_min": self.k_min,
                "ambiguity_entropy_threshold": self.ambiguity_entropy_threshold,
                "cfm_hidden_dim": self.cfm.hidden_dim,
                "cfm_time_dim": self.cfm.sin_emb.dim,
                "cfm_disp_scale": self.cfm.disp_scale,
            }

        def forward_loops(
            self,
            history: torch.Tensor,
            *,
            k_loops: int | None = None,
        ) -> dict[str, Any]:
            """Run ``k_loops`` recurrent iterations and return latent states, logits, and mean displacements."""
            latents = self.backbone(history, k_loops=k_loops)
            logits: list[torch.Tensor] = []
            mu_disps: list[torch.Tensor] = []
            for h in latents:
                lg, mu = self.heads(h)
                logits.append(lg)
                mu_disps.append(mu)
            return {
                "latents": latents,
                "all_cls_logits": logits,
                "all_mu_disps": mu_disps,
                "latent": latents[-1],
                "cls_logit": logits[-1],
                "mu_disp": mu_disps[-1],
            }

        def forward(
            self,
            history: torch.Tensor,
            *,
            k_loops: int | None = None,
            num_samples: int = 16,
            ode_steps: int = 4,
            deterministic: bool = False,
        ) -> dict[str, Any]:
            """Full forward pass producing Head 1 logits and Head 2 Residual-CFM trajectory samples."""
            out = self.forward_loops(history, k_loops=k_loops)
            resid_samples = self.cfm.sample(
                out["latent"],
                num_samples=num_samples,
                steps=ode_steps,
                deterministic=deterministic,
            )
            samples = out["mu_disp"].unsqueeze(1) + resid_samples
            out["samples_disp"] = samples  # (B, M, H, 2)
            out["pred_disp"] = out["mu_disp"]
            return out

        def compute_deep_supervision_loss(
            self,
            history: torch.Tensor,
            labels: torch.Tensor,
            future_disp: torch.Tensor,
            *,
            traj_mask: torch.Tensor | None = None,
            cls_weight: float = 0.5,
            traj_weight: float = 1.0,
            cfm_weight: float = 1.0,
        ) -> tuple[torch.Tensor, dict[str, float]]:
            """Deep Supervision across every loop ``k = 1..k_max`` on Head 1, Mean Head, and Residual CFM."""
            out = self.forward_loops(history, k_loops=self.k_max)
            latents: list[torch.Tensor] = out["latents"]
            logits: list[torch.Tensor] = out["all_cls_logits"]
            mu_disps: list[torch.Tensor] = out["all_mu_disps"]

            k_count = len(latents)
            raw_weights = [float(i + 1) for i in range(k_count)]
            norm_w = [w / sum(raw_weights) for w in raw_weights]
            scale = self.cfm.disp_scale
            mask = (
                torch.ones((history.shape[0],), device=history.device, dtype=torch.bool)
                if traj_mask is None
                else traj_mask.bool()
            )

            total_cls = torch.zeros((), device=history.device, dtype=torch.float32)
            total_traj = torch.zeros((), device=history.device, dtype=torch.float32)
            total_cfm = torch.zeros((), device=history.device, dtype=torch.float32)
            for k_idx, (h_k, lg_k, mu_k) in enumerate(zip(latents, logits, mu_disps, strict=True)):
                w_k = norm_w[k_idx]
                total_cls = total_cls + w_k * F.binary_cross_entropy_with_logits(lg_k.float(), labels.float())
                if mask.any():
                    total_traj = total_traj + w_k * F.smooth_l1_loss(
                        mu_k[mask].float() * scale, future_disp[mask].float() * scale, beta=0.5
                    )
                    resid_target = (future_disp[mask] - mu_k[mask].detach()).float()
                    cfm_loss_k, _ = self.cfm.compute_loss(h_k[mask], resid_target)
                    total_cfm = total_cfm + w_k * cfm_loss_k.float()

            total_loss = cls_weight * total_cls + traj_weight * total_traj + cfm_weight * total_cfm
            return total_loss, {
                "loss": float(total_loss.detach().item()),
                "cls_loss": float(total_cls.detach().item()),
                "traj_loss": float(total_traj.detach().item()),
                "cfm_loss": float(total_cfm.detach().item()),
            }

        @torch.no_grad()
        def predict_step(
            self,
            history_seq: np.ndarray | torch.Tensor,
            *,
            near_geofence: bool = False,
            num_samples: int = 16,
            ode_steps: int = 4,
            k_min: int | None = None,
            k_max: int | None = None,
            entropy_threshold: float | None = None,
            generator: torch.Generator | None = None,
        ) -> dict[str, Any]:
            """Single-track Adaptive Test-Time Compute inference API for ``pipeline.py``.

            Accepts ``history_seq`` of shape ``(T, 4)``, ``(T, 9)``, or ``(T, 12)`` and returns:
            ``{p_drone, trajectories_M_H_2, k_loops, entropy}`` (with normalized ``[0, 1]`` coords).
            """
            self.eval()
            device = next(self.parameters()).device
            dtype = next(self.parameters()).dtype

            if isinstance(history_seq, torch.Tensor):
                arr_np = history_seq.detach().cpu().numpy()
            else:
                arr_np = np.asarray(history_seq, dtype=np.float32)

            prep_np = prepare_history_array(arr_np, target_len=self.history_len)
            last_pos = prep_np[-1, :2].copy()
            x = torch.from_numpy(prep_np).unsqueeze(0).to(device=device, dtype=dtype)

            k_lo = max(1, int(self.k_min if k_min is None else k_min))
            k_hi = min(self.k_max, int(self.k_max if k_max is None else k_max))
            thresh = float(self.ambiguity_entropy_threshold if entropy_threshold is None else entropy_threshold)

            x_emb = self.backbone.encode_input(x)
            z = x_emb
            for k in range(k_lo):
                z = self.backbone.step(z, x_emb, k)

            h_cur = self.backbone.pool(z)
            p_init = float(torch.sigmoid(self.cls_head(h_cur)).item())
            ent_init = binary_entropy_norm(p_init)

            k_target = select_k_loops(
                ent_init,
                near_geofence=near_geofence,
                k_min=k_lo,
                k_max=k_hi,
                entropy_threshold=thresh,
            )

            for k in range(k_lo, k_target):
                z = self.backbone.step(z, x_emb, k)
            if k_target > k_lo:
                h_cur = self.backbone.pool(z)

            lg_cur, mu_disp_t = self.heads(h_cur)
            p_drone = float(torch.sigmoid(lg_cur).item())
            ent_final = binary_entropy_norm(p_drone)

            resid_t = self.cfm.sample(
                h_cur,
                num_samples=num_samples,
                steps=ode_steps,
                generator=generator,
            )
            disp_t = mu_disp_t.unsqueeze(1) + resid_t
            disp_np = disp_t[0].float().cpu().numpy()
            mu_np = mu_disp_t[0].float().cpu().numpy()
            trajs_abs = disp_np + last_pos[None, None, :]

            return {
                "p_drone": p_drone,
                "trajectories_M_H_2": trajs_abs.astype(np.float32),
                "k_loops": int(k_target),
                "entropy": float(ent_final),
                "mean_trajectory_H_2": (mu_np + last_pos[None, :]).astype(np.float32),
                "displacements_M_H_2": disp_np.astype(np.float32),
            }

        @classmethod
        def from_checkpoint(cls, checkpoint_path: str | Path, device: str = "auto") -> LiFTTrack:
            """Load a trained ``LiFTTrack`` checkpoint from disk."""
            ckpt_path = Path(checkpoint_path)
            dev = (
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if device == "auto"
                else torch.device(device)
            )
            ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
            cfg = dict(ckpt.get("model_config", {}))
            model = cls(**cfg).to(dev)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            return model


    LoopedFlowTransformer = LiFTTrack

else:  # pragma: no cover - placeholders when torch is absent
    LSTMForecaster = None  # type: ignore[assignment,misc]
    MambaSSMForecaster = None  # type: ignore[assignment,misc]
    LoopedTransformerForecaster = None  # type: ignore[assignment,misc]
    LiFTTrack = None  # type: ignore[assignment,misc]
    LoopedFlowTransformer = None  # type: ignore[assignment,misc]


def load_lift_track(
    checkpoint_path: str | Path | None = None,
    *,
    device: str = "auto",
    horizon_len: int = DEFAULT_H_FUTURE,
) -> Any:
    """Load ``LiFTTrack`` if checkpoint & PyTorch are available, else return ``KalmanBaseline``."""
    if checkpoint_path is None or not _HAS_TORCH:
        return KalmanBaseline(horizon_len=horizon_len)
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.exists():
        return KalmanBaseline(horizon_len=horizon_len)
    return LiFTTrack.from_checkpoint(ckpt_p, device=device)
