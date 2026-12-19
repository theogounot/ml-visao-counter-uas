"""Exp 6: Training and evaluation pipeline for temporal models, Test-Time Scaling, and LiFT-Track."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Polygon as MplPolygon

if TYPE_CHECKING:  # pragma: no cover
    import torch
    import torch.nn as nn

from counter_uas.detection.trainer import (
    collect_git_metadata,
    collect_hardware_metadata,
    set_global_seed,
)
from counter_uas.temporal.dataset import (
    DEFAULT_H_FUTURE,
    DEFAULT_T_HIST,
    FEATURE_DIM,
    TrajectorySequence,
    WindowDatasetArrays,
    build_torch_dataset,
    extract_trajectory_windows,
    generate_kinematic_bird_sequences,
    load_anti_uav_sequences,
    load_dut_tracking_sequences,
)
from counter_uas.temporal.models import (
    KalmanBaseline,
    LiFTTrack,
    LoopedTransformerForecaster,
    LSTMForecaster,
    MambaSSMForecaster,
    binary_entropy_norm,
    select_k_loops,
)

# 2D chi-square 90% quantile (df=2): -2 * ln(1 - 0.90) = 4.60517
CHI2_90_DF2: float = 4.605170185988092


def _compute_f1(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> float:
    pred = (y_prob >= thresh).astype(np.int64)
    truth = y_true.astype(np.int64)
    tp = int(np.sum((pred == 1) & (truth == 1)))
    fp = int(np.sum((pred == 1) & (truth == 0)))
    fn = int(np.sum((pred == 0) & (truth == 1)))
    denom = 2 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 0 else 0.0


def compute_trajectory_metrics(
    pred_disp: np.ndarray,
    gt_disp: np.ndarray,
    *,
    samples_disp: np.ndarray | None = None,
    homoscedastic_sigma: float | None = None,
    width_ref: int = 1920,
    height_ref: int = 1080,
) -> dict[str, float]:
    """Compute ADE, FDE (norm & 1080p px), minADE@16, minFDE@16, Coverage@90%, and 2D NLL."""
    # pred_disp, gt_disp: (N, H, 2)
    diff = pred_disp - gt_disp
    dists_norm = np.linalg.norm(diff, axis=-1)  # (N, H)
    ade_norm = float(np.mean(dists_norm))
    fde_norm = float(np.mean(dists_norm[:, -1]))

    scale_px = np.array([float(width_ref), float(height_ref)], dtype=np.float32)
    dists_px = np.linalg.norm(diff * scale_px[None, None, :], axis=-1)
    ade_px = float(np.mean(dists_px))
    fde_px = float(np.mean(dists_px[:, -1]))

    if samples_disp is not None:
        # samples_disp: (N, M, H, 2)
        s_diff = samples_disp - gt_disp[:, None, :, :]
        s_dists_norm = np.linalg.norm(s_diff, axis=-1)  # (N, M, H)
        s_dists_px = np.linalg.norm(s_diff * scale_px[None, None, None, :], axis=-1)

        min_ade_norm = float(np.mean(np.min(np.mean(s_dists_norm, axis=-1), axis=1)))
        min_fde_norm = float(np.mean(np.min(s_dists_norm[:, :, -1], axis=1)))
        min_ade_px = float(np.mean(np.min(np.mean(s_dists_px, axis=-1), axis=1)))
        min_fde_px = float(np.mean(np.min(s_dists_px[:, :, -1], axis=1)))

        mu = np.mean(samples_disp, axis=1)  # (N, H, 2)
        std = np.maximum(np.std(samples_disp, axis=1, ddof=1), 2e-3)  # (N, H, 2) ~3.8px localization floor
        err = gt_disp - mu
        z2 = (err[..., 0] / std[..., 0]) ** 2 + (err[..., 1] / std[..., 1]) ** 2
        cov90 = float(np.mean(z2 <= CHI2_90_DF2))
        nll = float(
            np.mean(
                0.5
                * (
                    math.log(2.0 * math.pi) * 2.0
                    + 2.0 * np.log(std[..., 0])
                    + 2.0 * np.log(std[..., 1])
                    + z2
                )
            )
        )
    else:
        min_ade_norm = ade_norm
        min_fde_norm = fde_norm
        min_ade_px = ade_px
        min_fde_px = fde_px
        cov90 = 0.0
        sig = float(homoscedastic_sigma) if homoscedastic_sigma and homoscedastic_sigma > 0 else float(
            max(np.sqrt(np.mean(diff**2)), 1e-4)
        )
        z2 = (diff[..., 0] ** 2 + diff[..., 1] ** 2) / (sig**2)
        nll = float(np.mean(0.5 * (2.0 * math.log(2.0 * math.pi * (sig**2)) + z2)))

    return {
        "ade_norm": round(ade_norm, 6),
        "fde_norm": round(fde_norm, 6),
        "ade_px": round(ade_px, 2),
        "fde_px": round(fde_px, 2),
        "min_ade_norm": round(min_ade_norm, 6),
        "min_fde_norm": round(min_fde_norm, 6),
        "min_ade_px": round(min_ade_px, 2),
        "min_fde_px": round(min_fde_px, 2),
        "coverage_90": round(cov90, 4),
        "nll": round(nll, 4),
    }


def _count_parameters(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _benchmark_torch_latency(
    fn: Any,
    sample_x: Any,
    *,
    warmup: int = 25,
    iters: int = 150,
) -> float:
    import torch

    device = sample_x.device
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    return round((dt / iters) * 1000.0, 3)


def _benchmark_kalman_latency(kalman: KalmanBaseline, sample_np: np.ndarray, iters: int = 150) -> float:
    for _ in range(20):
        kalman.predict_step(sample_np)
    t0 = time.perf_counter()
    for _ in range(iters):
        kalman.predict_step(sample_np)
    return round(((time.perf_counter() - t0) / iters) * 1000.0, 3)


def _build_datasets(cfg: dict[str, Any], seed: int) -> dict[str, WindowDatasetArrays]:
    dcfg = cfg["data"]
    t_hist = int(dcfg.get("history_len", DEFAULT_T_HIST))
    h_future = int(dcfg.get("horizon_len", DEFAULT_H_FUTURE))
    min_run = t_hist + h_future

    anti_seqs = load_anti_uav_sequences(
        Path(dcfg["anti_uav_root"]),
        splits=("train", "val", "test"),
        modalities=tuple(dcfg.get("modalities", ("rgb", "ir"))),
        min_run_len=min_run,
    )
    dut_seqs = load_dut_tracking_sequences(
        Path(dcfg["dut_tracking_root"]),
        min_run_len=min_run,
    )

    def _ref_boxes(seqs: list[TrajectorySequence]) -> np.ndarray | None:
        if not seqs:
            return None
        return np.concatenate([s.boxes_cxcywh for s in seqs], axis=0)

    train_drones = anti_seqs["train"]
    val_drones = anti_seqs["val"]
    test_drones = anti_seqs["test"]

    n_bird_train = max(10, int(round(len(train_drones) * float(dcfg.get("bird_ratio_train", 0.50)) * 2.5)))
    n_bird_val = max(10, int(round(len(val_drones) * float(dcfg.get("bird_ratio_eval", 0.50)) * 2.5)))
    n_bird_test = max(10, int(round(len(test_drones) * float(dcfg.get("bird_ratio_eval", 0.50)) * 2.5)))

    train_birds = generate_kinematic_bird_sequences(
        n_bird_train, seq_length=120, split="train", seed=seed + 101, reference_boxes=_ref_boxes(train_drones)
    )
    val_birds = generate_kinematic_bird_sequences(
        n_bird_val, seq_length=120, split="val", seed=seed + 202, reference_boxes=_ref_boxes(val_drones)
    )
    test_birds = generate_kinematic_bird_sequences(
        n_bird_test, seq_length=120, split="test", seed=seed + 303, reference_boxes=_ref_boxes(test_drones)
    )

    ambig_p = float(dcfg.get("ambiguous_conf_prob", 0.35))
    return {
        "train_mixed": extract_trajectory_windows(
            train_drones + train_birds,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("train_stride", 4)),
            ambiguous_conf_prob=ambig_p,
            seed=seed + 1,
        ),
        "val_mixed": extract_trajectory_windows(
            val_drones + val_birds,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("val_stride", 6)),
            ambiguous_conf_prob=ambig_p,
            seed=seed + 2,
        ),
        "val_drones": extract_trajectory_windows(
            val_drones,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("val_stride", 6)),
            ambiguous_conf_prob=ambig_p,
            seed=seed + 3,
        ),
        "anti_uav_test_drones": extract_trajectory_windows(
            test_drones,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("test_stride", 5)),
            ambiguous_conf_prob=ambig_p,
            seed=seed + 4,
        ),
        "dut_test_drones": extract_trajectory_windows(
            dut_seqs,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("dut_stride", 4)),
            ambiguous_conf_prob=ambig_p,
            seed=seed + 5,
        ),
        "kinematic_test_mixed": extract_trajectory_windows(
            test_drones + test_birds,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("test_stride", 5)),
            ambiguous_conf_prob=0.50,
            seed=seed + 6,
        ),
        "kinematic_test_ambiguous": extract_trajectory_windows(
            test_drones + test_birds,
            t_hist=t_hist,
            h_future=h_future,
            stride=int(dcfg.get("test_stride", 5)),
            ambiguous_conf_prob=1.0,
            seed=seed + 7,
        ),
    }


def _train_single_model(
    model_key: str,
    model: nn.Module,
    train_data: WindowDatasetArrays,
    val_data: WindowDatasetArrays,
    *,
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> Path:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    tcfg = cfg["training"]
    mcfg = cfg["model"]
    epochs = int(tcfg.get("epochs", 40))
    batch_size = int(tcfg.get("batch_size", 256))
    lr = float(tcfg.get("lr", 1e-3))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    cls_w = float(tcfg.get("cls_loss_weight", 0.5))
    traj_w = float(tcfg.get("traj_loss_weight", 1.0))
    cfm_w = float(tcfg.get("cfm_loss_weight", 1.0))
    disp_scale = float(mcfg.get("cfm_disp_scale", 10.0))
    use_bf16 = bool(tcfg.get("amp_bf16", True)) and device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_loader = DataLoader(
        build_torch_dataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(tcfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        build_torch_dataset(val_data),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=int(tcfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val = float("inf")
    ckpt_path = out_dir / f"{model_key}_best.pt"
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_steps = 0
        for batch in train_loader:
            hist = batch["history"].to(device, non_blocking=True)
            fdisp = batch["future_disp"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)
            drone_mask = lbl > 0.5

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if isinstance(model, LiFTTrack):
                    loss, _ = model.compute_deep_supervision_loss(
                        hist,
                        lbl,
                        fdisp,
                        traj_mask=drone_mask,
                        cls_weight=cls_w,
                        traj_weight=traj_w,
                        cfm_weight=cfm_w,
                    )
                elif isinstance(model, LoopedTransformerForecaster):
                    out = model(hist, k_loops=model.k_max, return_all_loops=True)
                    logits = out["all_cls_logits"]
                    disps = out["all_pred_disps"]
                    raw_w = [float(i + 1) for i in range(len(logits))]
                    norm_w = [w / sum(raw_w) for w in raw_w]
                    loss = torch.zeros((), device=device, dtype=torch.float32)
                    for w_k, lg_k, dp_k in zip(norm_w, logits, disps, strict=True):
                        l_c = F.binary_cross_entropy_with_logits(lg_k.float(), lbl.float())
                        l_t = (
                            F.smooth_l1_loss(
                                dp_k[drone_mask].float() * disp_scale,
                                fdisp[drone_mask].float() * disp_scale,
                                beta=0.5,
                            )
                            if drone_mask.any()
                            else torch.zeros((), device=device)
                        )
                        loss = loss + w_k * (cls_w * l_c + traj_w * l_t)
                else:
                    out = model(hist)
                    l_c = F.binary_cross_entropy_with_logits(out["cls_logit"].float(), lbl.float())
                    l_t = (
                        F.smooth_l1_loss(
                            out["pred_disp"][drone_mask].float() * disp_scale,
                            fdisp[drone_mask].float() * disp_scale,
                            beta=0.5,
                        )
                        if drone_mask.any()
                        else torch.zeros((), device=device)
                    )
                    loss = cls_w * l_c + traj_w * l_t

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_loss += float(loss.detach().item())
            tr_steps += 1

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                hist = batch["history"].to(device, non_blocking=True)
                fdisp = batch["future_disp"].to(device, non_blocking=True)
                lbl = batch["label"].to(device, non_blocking=True)
                drone_mask = lbl > 0.5
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if isinstance(model, LiFTTrack):
                        out = model.forward_loops(hist, k_loops=model.k_max)
                        l_c = F.binary_cross_entropy_with_logits(out["cls_logit"].float(), lbl.float())
                        if drone_mask.any():
                            l_t = F.smooth_l1_loss(
                                out["mu_disp"][drone_mask].float() * disp_scale,
                                fdisp[drone_mask].float() * disp_scale,
                                beta=0.5,
                            )
                            resid_t = (fdisp[drone_mask] - out["mu_disp"][drone_mask].detach()).float()
                            l_cfm = model.cfm.compute_loss(out["latent"][drone_mask], resid_t)[0].float()
                        else:
                            l_t = torch.zeros((), device=device)
                            l_cfm = torch.zeros((), device=device)
                        v_loss = cls_w * l_c + traj_w * l_t + cfm_w * l_cfm
                    else:
                        out = model(hist)
                        l_c = F.binary_cross_entropy_with_logits(out["cls_logit"].float(), lbl.float())
                        l_t = (
                            F.smooth_l1_loss(
                                out["pred_disp"][drone_mask].float() * disp_scale,
                                fdisp[drone_mask].float() * disp_scale,
                                beta=0.5,
                            )
                            if drone_mask.any()
                            else torch.zeros((), device=device)
                        )
                        v_loss = cls_w * l_c + traj_w * l_t
                val_loss += float(v_loss.item())
                val_steps += 1

        val_avg = val_loss / max(1, val_steps)
        tr_avg = tr_loss / max(1, tr_steps)
        if val_avg < best_val:
            best_val = val_avg
            payload: dict[str, Any] = {
                "model_key": model_key,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_avg,
                "config": cfg,
            }
            if isinstance(model, LiFTTrack):
                payload["model_config"] = model.get_config()
            torch.save(payload, ckpt_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{model_key}] epoch={epoch:02d}/{epochs} train_loss={tr_avg:.4f} val_loss={val_avg:.4f} best={best_val:.4f}",
                flush=True,
            )

    return ckpt_path


def _predict_torch_batched(
    model: nn.Module,
    arrays: WindowDatasetArrays,
    *,
    device: torch.device,
    batch_size: int = 512,
    k_loops: int | None = None,
    num_samples: int = 16,
    ode_steps: int = 4,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    import torch

    model.eval()
    n = len(arrays)
    pred_disps: list[np.ndarray] = []
    samples_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            x = torch.from_numpy(arrays.history[start : start + batch_size]).to(device)
            if isinstance(model, LiFTTrack):
                out = model.forward_loops(x, k_loops=k_loops or model.k_max)
                latent = out["latent"]
                mu_disp = out["mu_disp"]
                bsz = latent.shape[0]
                cond_exp = latent.unsqueeze(1).expand(bsz, num_samples, model.d_model).reshape(bsz * num_samples, model.d_model)
                y = torch.randn((bsz * num_samples, model.horizon_len, 2), device=device, dtype=latent.dtype, generator=gen)
                dt = 1.0 / float(ode_steps)
                for s in range(ode_steps):
                    v = model.cfm.predict_velocity(y, s * dt, cond_exp)
                    y = y + dt * v
                resid = y.view(bsz, num_samples, model.horizon_len, 2) / model.cfm.disp_scale
                samp = mu_disp.unsqueeze(1) + resid
                samples_list.append(samp.cpu().numpy())
                pred_disps.append(mu_disp.cpu().numpy())
                probs_list.append(torch.sigmoid(out["cls_logit"]).cpu().numpy())
            elif isinstance(model, LoopedTransformerForecaster):
                out = model(x, k_loops=k_loops or model.k_max)
                pred_disps.append(out["pred_disp"].cpu().numpy())
                probs_list.append(torch.sigmoid(out["cls_logit"]).cpu().numpy())
            else:
                out = model(x)
                pred_disps.append(out["pred_disp"].cpu().numpy())
                probs_list.append(torch.sigmoid(out["cls_logit"]).cpu().numpy())

    res: dict[str, np.ndarray] = {
        "pred_disp": np.concatenate(pred_disps, axis=0),
        "p_drone": np.concatenate(probs_list, axis=0),
    }
    if samples_list:
        res["samples_disp"] = np.concatenate(samples_list, axis=0)
    return res


def _evaluate_adaptive_lift_track(
    model: LiFTTrack,
    arrays: WindowDatasetArrays,
    *,
    device: torch.device,
    k_min: int = 2,
    k_max: int = 8,
    entropy_threshold: float = 0.45,
    num_samples: int = 16,
    ode_steps: int = 4,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], float]:
    """Evaluate Adaptive Test-Time Compute routing across a dataset."""
    import torch

    model.eval()
    n = len(arrays)
    x_all = torch.from_numpy(arrays.history).to(device)
    bsz = 512
    preds: list[np.ndarray] = []
    samps: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    k_used: list[int] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        for start in range(0, n, bsz):
            x = x_all[start : start + bsz]
            x_emb = model.backbone.encode_input(x)
            z = x_emb
            for k in range(k_min):
                z = model.backbone.step(z, x_emb, k)
            h_lo = model.backbone.pool(z)
            p_lo = torch.sigmoid(model.cls_head(h_lo)).squeeze(-1).cpu().numpy()

            latents_by_k: dict[int, torch.Tensor] = {k_min: h_lo}
            logits_by_k: dict[int, torch.Tensor] = {k_min: model.cls_head(h_lo).squeeze(-1)}
            for k in range(k_min, k_max):
                z = model.backbone.step(z, x_emb, k)
                h_k = model.backbone.pool(z)
                latents_by_k[k + 1] = h_k
                logits_by_k[k + 1] = model.cls_head(h_k).squeeze(-1)

            chosen_latents = h_lo.clone()
            chosen_logits = logits_by_k[k_min].clone()
            chosen_mus = model.heads.traj_head(h_lo).view(x.shape[0], model.horizon_len, 2)
            for i in range(x.shape[0]):
                cx, cy = float(x[i, -1, 0].item()), float(x[i, -1, 1].item())
                near_geo = 0.20 <= cx <= 0.80 and 0.20 <= cy <= 0.80
                ent = binary_entropy_norm(float(p_lo[i]))
                k_i = select_k_loops(
                    ent,
                    near_geofence=near_geo,
                    k_min=k_min,
                    k_max=k_max,
                    entropy_threshold=entropy_threshold,
                )
                k_used.append(k_i)
                chosen_latents[i] = latents_by_k[k_i][i]
                chosen_logits[i] = logits_by_k[k_i][i]
                if k_i > k_min:
                    chosen_mus[i] = model.heads.traj_head(latents_by_k[k_i][i : i + 1]).view(model.horizon_len, 2)

            b_cur = chosen_latents.shape[0]
            cond_exp = chosen_latents.unsqueeze(1).expand(b_cur, num_samples, model.d_model).reshape(b_cur * num_samples, model.d_model)
            y = torch.randn((b_cur * num_samples, model.horizon_len, 2), device=device, dtype=chosen_latents.dtype, generator=gen)
            dt = 1.0 / float(ode_steps)
            for s in range(ode_steps):
                v = model.cfm.predict_velocity(y, s * dt, cond_exp)
                y = y + dt * v
            resid = y.view(b_cur, num_samples, model.horizon_len, 2) / model.cfm.disp_scale
            samp = chosen_mus.unsqueeze(1) + resid
            samps.append(samp.cpu().numpy())
            preds.append(chosen_mus.cpu().numpy())
            probs.append(torch.sigmoid(chosen_logits).cpu().numpy())

    return (
        {
            "pred_disp": np.concatenate(preds, axis=0),
            "samples_disp": np.concatenate(samps, axis=0),
            "p_drone": np.concatenate(probs, axis=0),
        },
        float(np.mean(k_used)),
    )


def plot_exp6_test_time_scaling(
    model_rows: list[dict[str, Any]],
    scaling_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Create 3-panel publication figure for Exp 6 model comparison and Test-Time Scaling."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)

    # Panel (a): Model comparison on DUT Tracking Zero-Shot (FDE / minFDE vs Ambiguous Kinematic F1)
    ax = axes[0]
    dut_rows = [r for r in model_rows if r["eval_split"] == "dut_tracking_zeroshot"]
    order = [
        ("kalman", "Kalman"),
        ("lstm", "LSTM"),
        ("mamba", "Mamba SSM"),
        ("looped_transformer_k8", "Looped Tr. (K=8)"),
        ("lift_track_k8", "LiFT-Track (K=8)"),
        ("lift_track_adaptive", "LiFT-Track (Adap.)"),
    ]
    labels, fdes, min_fdes, f1_ambs = [], [], [], []
    row_by_key = {r["model"]: r for r in dut_rows}
    for key, lbl in order:
        if key in row_by_key:
            r = row_by_key[key]
            labels.append(lbl)
            fdes.append(float(r["fde_px"]))
            min_fdes.append(float(r["min_fde_px"]))
            f1_ambs.append(float(r["f1_kinematic_ambig"]) * 100.0)

    x_idx = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x_idx - w / 2, fdes, width=w, label="Mean FDE @ 1080p (px)", color="#4c78a8", alpha=0.88)
    b2 = ax.bar(x_idx + w / 2, min_fdes, width=w, label="minFDE@16 @ 1080p (px)", color="#e45756", alpha=0.90)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Final Displacement Error (px @ 1080p, ↓)")
    ax.set_ylim(0.0, max(fdes + min_fdes + [1.0]) * 1.28)
    ax.set_title("(a) DUT Zero-Shot Error & Kinematic F1")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax_f1 = ax.twinx()
    ax_f1.plot(x_idx, f1_ambs, color="#2ca02c", marker="D", linewidth=2.0, markersize=5.5, label="Ambig. Kin. F1 (%)")
    ax_f1.set_ylabel("Ambiguous Kinematic F1 (%, ↑)", color="#2ca02c")
    ax_f1.set_ylim(45.0, 103.0)
    ax_f1.grid(False)
    lines1, lbs1 = ax.get_legend_handles_labels()
    lines2, lbs2 = ax_f1.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbs1 + lbs2, loc="upper right", fontsize=7.4, framealpha=0.9)

    # Panel (b): Test-Time Scaling Curve (K = 1, 2, 4, 6, 8)
    ax_b = axes[1]
    for split_key, split_lbl, color, ls in [
        ("anti_uav_test", "Anti-UAV Test (91 seqs)", "#1f77b4", "-"),
        ("dut_tracking_zeroshot", "DUT Tracking Zero-Shot (20 vids)", "#d62728", "--"),
    ]:
        lift_sc = sorted(
            [r for r in scaling_rows if r["model"] == "lift_track" and r["eval_split"] == split_key],
            key=lambda r: int(r["k_loops"]),
        )
        if lift_sc:
            ks = [int(r["k_loops"]) for r in lift_sc]
            mfde = [float(r["min_fde_px"]) for r in lift_sc]
            ax_b.plot(ks, mfde, marker="o", linestyle=ls, color=color, linewidth=2.2, label=f"{split_lbl} (minFDE@16)")

    ax_b2 = ax_b.twinx()
    kin_sc = sorted(
        [r for r in scaling_rows if r["model"] == "lift_track" and r["eval_split"] == "anti_uav_test"],
        key=lambda r: int(r["k_loops"]),
    )
    if kin_sc:
        ks = [int(r["k_loops"]) for r in kin_sc]
        f1s = [float(r["f1_kinematic_ambig"]) * 100.0 for r in kin_sc]
        ax_b2.plot(ks, f1s, marker="s", linestyle=":", color="#2ca02c", linewidth=2.0, label="Ambig. Kinematic F1 (%)")
        ax_b2.set_ylabel("Ambiguous Kinematic F1 (%, ↑)", color="#2ca02c")
        ax_b2.grid(False)

    ax_b.set_xlabel("Recurrent Loop Depth K (Test-Time Compute)")
    ax_b.set_ylabel("minFDE@16 @ 1080p (px, ↓)")
    ax_b.set_xticks([1, 2, 4, 6, 8])
    ax_b.set_title("(b) LiFT-Track Test-Time Compute Scaling")
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.5, framealpha=0.9)

    # Panel (c): Latency vs minFDE@16 Pareto + Parameter Count
    ax_c = axes[2]
    palette = {
        "kalman": "#7f7f7f",
        "lstm": "#ff7f0e",
        "mamba": "#9467bd",
        "looped_transformer_k8": "#8c564b",
        "lift_track_k8": "#d62728",
        "lift_track_adaptive": "#2ca02c",
    }
    offsets = {
        "kalman": (8, 4),
        "lstm": (6, 6),
        "mamba": (-18, -18),
        "looped_transformer_k8": (6, -14),
        "lift_track_k8": (-26, 10),
        "lift_track_adaptive": (-38, -22),
    }
    lats_all, errs_all = [], []
    for key, lbl in order:
        if key not in row_by_key:
            continue
        r = row_by_key[key]
        lat = float(r["latency_ms"])
        err = float(r["min_fde_px"])
        lats_all.append(lat)
        errs_all.append(err)
        params_k = float(r["params_k"])
        sz = max(60.0, min(420.0, 50.0 + params_k * 0.45))
        ax_c.scatter(lat, err, s=sz, color=palette.get(key, "#1f77b4"), alpha=0.88, edgecolors="black", linewidth=0.8)
        ax_c.annotate(
            f"{lbl}\n({params_k:.0f}k)",
            (lat, err),
            textcoords="offset points",
            xytext=offsets.get(key, (6, 4)),
            fontsize=7.6,
        )
    if lats_all and errs_all:
        ax_c.set_xlim(min(lats_all) - 1.0, max(lats_all) + 2.2)
        ax_c.set_ylim(min(errs_all) * 0.82, max(errs_all) * 1.15)
    ax_c.set_xlabel("Single-Track Inference Latency (ms, ↓)")
    ax_c.set_ylabel("minFDE@16 @ 1080p (px, ↓)")
    ax_c.set_title("(c) Accuracy vs. Latency & Parameter Efficiency")

    fig.suptitle("Exp 6: Temporal Forecasting, Kinematic Discrimination & Adaptive Test-Time Scaling (LiFT-Track)", fontsize=12.5, y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_exp6_cfm_trajectories(
    examples: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot qualitative grid showing History, GT Future, Kalman failure on turns, and LiFT-Track CFM cone."""
    if not examples:
        return
    n_ex = len(examples)
    cols = min(3, n_ex)
    rows = math.ceil(n_ex / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), dpi=180)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= n_ex:
            ax.axis("off")
            continue
        ex = examples[idx]
        hist = np.asarray(ex["history_xy"], dtype=np.float32)  # (T, 2)
        gt = np.asarray(ex["gt_xy"], dtype=np.float32)  # (H, 2)
        kal = np.asarray(ex["kalman_xy"], dtype=np.float32)  # (H, 2)
        cfm_samples = np.asarray(ex["cfm_samples_xy"], dtype=np.float32)  # (M, H, 2)
        cfm_mean = np.mean(cfm_samples, axis=0)
        cfm_std = np.std(cfm_samples, axis=0)

        # Draw 16 CFM sample trajectories
        for m in range(cfm_samples.shape[0]):
            ax.plot(
                np.concatenate([[hist[-1, 0]], cfm_samples[m, :, 0]]),
                np.concatenate([[hist[-1, 1]], cfm_samples[m, :, 1]]),
                color="#ff6b6b",
                alpha=0.28,
                linewidth=1.0,
                label="CFM Samples (M=16)" if m == 0 else None,
            )

        # 90% uncertainty envelope (mean +/- 1.96*std radial polygon)
        upper = cfm_mean + 1.645 * cfm_std
        lower = cfm_mean - 1.645 * cfm_std
        poly_pts = np.concatenate([upper, lower[::-1]], axis=0)
        ax.add_patch(MplPolygon(poly_pts, closed=True, facecolor="#ff6b6b", alpha=0.14, edgecolor="none", label="CFM 90% Cone"))

        ax.plot(hist[:, 0], hist[:, 1], color="#1f77b4", marker="o", markersize=2.8, linewidth=2.0, label="History (16f)")
        ax.plot(
            np.concatenate([[hist[-1, 0]], gt[:, 0]]),
            np.concatenate([[hist[-1, 1]], gt[:, 1]]),
            color="#2ca02c",
            marker="s",
            markersize=3.0,
            linewidth=2.3,
            label="GT Future (15f)",
        )
        ax.plot(
            np.concatenate([[hist[-1, 0]], kal[:, 0]]),
            np.concatenate([[hist[-1, 1]], kal[:, 1]]),
            color="#555555",
            linestyle="--",
            linewidth=1.8,
            label="Kalman Linear",
        )
        ax.plot(
            np.concatenate([[hist[-1, 0]], cfm_mean[:, 0]]),
            np.concatenate([[hist[-1, 1]], cfm_mean[:, 1]]),
            color="#d62728",
            linewidth=2.2,
            label="LiFT-Track Mean",
        )

        # Invert y-axis to match image coordinates (top=0, bottom=1) with square box limits
        all_pts = np.concatenate([hist, gt, kal, cfm_mean], axis=0)
        xmin, ymin = np.min(all_pts, axis=0)
        xmax, ymax = np.max(all_pts, axis=0)
        half = max(0.04, 0.65 * max(float(xmax - xmin), float(ymax - ymin)))
        cx_mid = 0.5 * float(xmin + xmax)
        cy_mid = 0.5 * float(ymin + ymax)
        ax.set_xlim(cx_mid - half, cx_mid + half)
        ax.set_ylim(cy_mid + half, cy_mid - half)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.set_title(
            f"{ex['seq_id']}\nKalman FDE={ex['kalman_fde_px']:.1f}px | LiFT minFDE@16={ex['lift_min_fde_px']:.1f}px",
            fontsize=9.2,
        )
        if idx == 0:
            ax.legend(loc="best", fontsize=7.2, framealpha=0.88)

    fig.suptitle("Exp 6 Qualitative: Maneuvering Drone Trajectories — Kalman Linear vs. LiFT-Track CFM Cone (M=16)", fontsize=12.5, y=1.01)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def run_exp6(cfg: dict[str, Any], *, epochs_override: int | None = None, skip_train: bool = False) -> dict[str, Any]:
    """Train and evaluate all 5 temporal models + Test-Time Scaling + publication plots."""
    import torch

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building Exp 6 trajectory datasets (device={device}, seed={seed})...", flush=True)
    datasets = _build_datasets(cfg, seed=seed)
    for name, ds in datasets.items():
        print(f"  {name}: {len(ds)} windows (drones={int(ds.labels.sum())}, birds={int((1 - ds.labels).sum())})", flush=True)

    mcfg = cfg["model"]
    dcfg = cfg["data"]
    t_hist = int(dcfg.get("history_len", DEFAULT_T_HIST))
    h_future = int(dcfg.get("horizon_len", DEFAULT_H_FUTURE))
    d_model = int(mcfg.get("d_model", 128))
    k_max = int(mcfg.get("k_max", 8))
    k_min = int(mcfg.get("k_min", 2))
    num_samples = int(mcfg.get("cfm_num_samples", 16))
    ode_steps = int(mcfg.get("cfm_ode_steps", 4))
    ent_thresh = float(mcfg.get("ambiguity_entropy_threshold", 0.45))

    trained_models: dict[str, nn.Module] = {
        "lstm": LSTMForecaster(
            feature_dim=FEATURE_DIM,
            hidden_dim=int(mcfg.get("lstm_hidden", 128)),
            num_layers=int(mcfg.get("lstm_layers", 2)),
            horizon_len=h_future,
            dropout=float(mcfg.get("dropout", 0.1)),
        ),
        "mamba": MambaSSMForecaster(
            feature_dim=FEATURE_DIM,
            d_model=d_model,
            num_layers=int(mcfg.get("mamba_layers", 3)),
            d_state=int(mcfg.get("mamba_d_state", 16)),
            d_conv=int(mcfg.get("mamba_d_conv", 4)),
            expand=int(mcfg.get("mamba_expand", 2)),
            horizon_len=h_future,
            dropout=float(mcfg.get("dropout", 0.1)),
        ),
        "looped_transformer": LoopedTransformerForecaster(
            feature_dim=FEATURE_DIM,
            history_len=t_hist,
            horizon_len=h_future,
            d_model=d_model,
            nhead=int(mcfg.get("nhead", 4)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 256)),
            k_max=k_max,
            dropout=float(mcfg.get("dropout", 0.1)),
        ),
        "lift_track": LiFTTrack(
            feature_dim=FEATURE_DIM,
            history_len=t_hist,
            horizon_len=h_future,
            d_model=d_model,
            nhead=int(mcfg.get("nhead", 4)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 256)),
            k_max=k_max,
            k_min=k_min,
            ambiguity_entropy_threshold=ent_thresh,
            cfm_hidden_dim=int(mcfg.get("cfm_hidden_dim", 192)),
            cfm_time_dim=int(mcfg.get("cfm_time_dim", 32)),
            cfm_disp_scale=float(mcfg.get("cfm_disp_scale", 10.0)),
            dropout=float(mcfg.get("dropout", 0.1)),
        ),
    }

    ckpts: dict[str, Path] = {}
    for key, mdl in trained_models.items():
        ckpt_p = run_dir / f"{key}_best.pt"
        if skip_train and ckpt_p.exists():
            print(f"Skipping train for {key}, loading {ckpt_p}", flush=True)
        else:
            ckpt_p = _train_single_model(
                key,
                mdl,
                datasets["train_mixed"],
                datasets["val_mixed"],
                cfg=cfg,
                device=device,
                out_dir=run_dir,
            )
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ckpt["model_state_dict"])
        mdl.to(device).eval()
        ckpts[key] = ckpt_p

    # Benchmark latencies
    kalman = KalmanBaseline(horizon_len=h_future)
    sample_np = datasets["dut_test_drones"].history[0]
    sample_t = torch.from_numpy(sample_np).unsqueeze(0).to(device)

    latencies: dict[str, float] = {
        "kalman": _benchmark_kalman_latency(kalman, sample_np),
        "lstm": _benchmark_torch_latency(lambda z: trained_models["lstm"](z), sample_t),
        "mamba": _benchmark_torch_latency(lambda z: trained_models["mamba"](z), sample_t),
    }
    for k_val in mcfg.get("eval_k_grid", [1, 2, 4, 6, 8]):
        kv = int(k_val)
        latencies[f"looped_transformer_k{kv}"] = _benchmark_torch_latency(
            lambda z, kk=kv: trained_models["looped_transformer"](z, k_loops=kk), sample_t
        )
        latencies[f"lift_track_k{kv}"] = _benchmark_torch_latency(
            lambda z, kk=kv: trained_models["lift_track"](
                z, k_loops=kk, num_samples=num_samples, ode_steps=ode_steps
            ),
            sample_t,
        )

    # Compute homoscedastic validation RMSE per deterministic model for fair NLL baseline
    val_drones = datasets["val_drones"]
    kal_val = kalman.predict_batch(val_drones.history)["pred_disp"]
    homo_sigma: dict[str, float] = {
        "kalman": float(np.sqrt(np.mean((kal_val - val_drones.future_disp) ** 2))),
    }
    for key in ("lstm", "mamba", "looped_transformer"):
        pred_v = _predict_torch_batched(trained_models[key], val_drones, device=device)["pred_disp"]
        homo_sigma[key] = float(np.sqrt(np.mean((pred_v - val_drones.future_disp) ** 2)))

    # Evaluate classification F1 on mixed + ambiguous-confidence kinematic test
    kin_mix = datasets["kinematic_test_mixed"]
    kin_amb = datasets["kinematic_test_ambiguous"]

    def _eval_kin_f1(model_or_kalman: Any, k_loops: int | None = None) -> tuple[float, float]:
        if isinstance(model_or_kalman, KalmanBaseline):
            pm = model_or_kalman.predict_batch(kin_mix.history)["p_drone"]
            pa = model_or_kalman.predict_batch(kin_amb.history)["p_drone"]
        else:
            pm = _predict_torch_batched(model_or_kalman, kin_mix, device=device, k_loops=k_loops)["p_drone"]
            pa = _predict_torch_batched(model_or_kalman, kin_amb, device=device, k_loops=k_loops)["p_drone"]
        return round(_compute_f1(kin_mix.labels, pm), 4), round(_compute_f1(kin_amb.labels, pa), 4)

    # Evaluate across both real-drone test splits
    eval_splits = [
        ("anti_uav_test", datasets["anti_uav_test_drones"]),
        ("dut_tracking_zeroshot", datasets["dut_test_drones"]),
    ]

    model_rows: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []

    for split_name, ds in eval_splits:
        # 1. Kalman
        kal_out = kalman.predict_batch(ds.history)
        kal_m = compute_trajectory_metrics(
            kal_out["pred_disp"], ds.future_disp, homoscedastic_sigma=homo_sigma["kalman"]
        )
        f1_m, f1_a = _eval_kin_f1(kalman)
        model_rows.append(
            {
                "model": "kalman",
                "eval_split": split_name,
                "num_windows": len(ds),
                "k_loops": 1,
                "params_k": 0.0,
                "latency_ms": latencies["kalman"],
                "f1_kinematic_mixed": f1_m,
                "f1_kinematic_ambig": f1_a,
                **kal_m,
            }
        )

        # 2. LSTM & Mamba
        for key in ("lstm", "mamba"):
            mdl = trained_models[key]
            out = _predict_torch_batched(mdl, ds, device=device)
            tm = compute_trajectory_metrics(
                out["pred_disp"], ds.future_disp, homoscedastic_sigma=homo_sigma[key]
            )
            f1_m, f1_a = _eval_kin_f1(mdl)
            model_rows.append(
                {
                    "model": key,
                    "eval_split": split_name,
                    "num_windows": len(ds),
                    "k_loops": 1,
                    "params_k": round(_count_parameters(mdl) / 1000.0, 2),
                    "latency_ms": latencies[key],
                    "f1_kinematic_mixed": f1_m,
                    "f1_kinematic_ambig": f1_a,
                    **tm,
                }
            )

        # 3. Looped Transformer & LiFT-Track across K grid
        lift = trained_models["lift_track"]
        assert isinstance(lift, LiFTTrack)
        lt = trained_models["looped_transformer"]
        for k_val in mcfg.get("eval_k_grid", [1, 2, 4, 6, 8]):
            kv = int(k_val)
            # Looped Transformer
            lt_out = _predict_torch_batched(lt, ds, device=device, k_loops=kv)
            lt_m = compute_trajectory_metrics(
                lt_out["pred_disp"], ds.future_disp, homoscedastic_sigma=homo_sigma["looped_transformer"]
            )
            lt_f1_m, lt_f1_a = _eval_kin_f1(lt, k_loops=kv)
            lt_row = {
                "model": "looped_transformer",
                "eval_split": split_name,
                "num_windows": len(ds),
                "k_loops": kv,
                "params_k": round(_count_parameters(lt) / 1000.0, 2),
                "latency_ms": latencies[f"looped_transformer_k{kv}"],
                "f1_kinematic_mixed": lt_f1_m,
                "f1_kinematic_ambig": lt_f1_a,
                **lt_m,
            }
            scaling_rows.append(lt_row)
            if kv == k_max:
                model_rows.append({**lt_row, "model": f"looped_transformer_k{kv}"})

            # LiFT-Track
            lf_out = _predict_torch_batched(
                lift, ds, device=device, k_loops=kv, num_samples=num_samples, ode_steps=ode_steps, seed=seed
            )
            lf_m = compute_trajectory_metrics(
                lf_out["pred_disp"], ds.future_disp, samples_disp=lf_out["samples_disp"]
            )
            lf_f1_m, lf_f1_a = _eval_kin_f1(lift, k_loops=kv)
            lf_row = {
                "model": "lift_track",
                "eval_split": split_name,
                "num_windows": len(ds),
                "k_loops": kv,
                "params_k": round(_count_parameters(lift) / 1000.0, 2),
                "latency_ms": latencies[f"lift_track_k{kv}"],
                "f1_kinematic_mixed": lf_f1_m,
                "f1_kinematic_ambig": lf_f1_a,
                **lf_m,
            }
            scaling_rows.append(lf_row)
            if kv == k_max:
                model_rows.append({**lf_row, "model": f"lift_track_k{kv}"})

        # 4. LiFT-Track Adaptive Test-Time Compute
        adap_out, mean_k = _evaluate_adaptive_lift_track(
            lift,
            ds,
            device=device,
            k_min=k_min,
            k_max=k_max,
            entropy_threshold=ent_thresh,
            num_samples=num_samples,
            ode_steps=ode_steps,
            seed=seed,
        )
        adap_m = compute_trajectory_metrics(
            adap_out["pred_disp"], ds.future_disp, samples_disp=adap_out["samples_disp"]
        )
        adap_mix_out, _ = _evaluate_adaptive_lift_track(
            lift, kin_mix, device=device, k_min=k_min, k_max=k_max, entropy_threshold=ent_thresh, seed=seed
        )
        adap_amb_out, _ = _evaluate_adaptive_lift_track(
            lift, kin_amb, device=device, k_min=k_min, k_max=k_max, entropy_threshold=ent_thresh, seed=seed
        )
        # Approximate weighted latency between k_min and k_max
        frac_hi = max(0.0, min(1.0, (mean_k - k_min) / max(1, k_max - k_min)))
        adap_lat = round(
            (1.0 - frac_hi) * latencies[f"lift_track_k{k_min}"] + frac_hi * latencies[f"lift_track_k{k_max}"],
            3,
        )
        model_rows.append(
            {
                "model": "lift_track_adaptive",
                "eval_split": split_name,
                "num_windows": len(ds),
                "k_loops": round(mean_k, 2),
                "params_k": round(_count_parameters(lift) / 1000.0, 2),
                "latency_ms": adap_lat,
                "f1_kinematic_mixed": round(_compute_f1(kin_mix.labels, adap_mix_out["p_drone"]), 4),
                "f1_kinematic_ambig": round(_compute_f1(kin_amb.labels, adap_amb_out["p_drone"]), 4),
                **adap_m,
            }
        )

    # Save CSV & JSON results
    res_csv = Path(cfg["output"]["results_csv"])
    res_csv.parent.mkdir(parents=True, exist_ok=True)
    with res_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(model_rows[0].keys()))
        writer.writeheader()
        writer.writerows(model_rows)

    sc_csv = Path(cfg["output"]["scaling_csv"])
    sc_csv.parent.mkdir(parents=True, exist_ok=True)
    with sc_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(scaling_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scaling_rows)

    # Build qualitative CFM trajectory examples from DUT zero-shot maneuvering windows
    dut_ds = datasets["dut_test_drones"]
    kal_dut = kalman.predict_batch(dut_ds.history)
    lf_dut = _predict_torch_batched(
        trained_models["lift_track"],
        dut_ds,
        device=device,
        k_loops=k_max,
        num_samples=num_samples,
        ode_steps=ode_steps,
        seed=seed,
    )
    scale_px = np.array([1920.0, 1080.0], dtype=np.float32)
    kal_fde_per = np.linalg.norm((kal_dut["pred_disp"][:, -1] - dut_ds.future_disp[:, -1]) * scale_px, axis=-1)
    lf_s_fde = np.min(
        np.linalg.norm((lf_dut["samples_disp"][:, :, -1] - dut_ds.future_disp[:, None, -1]) * scale_px, axis=-1),
        axis=1,
    )
    # Pick diverse sequences where target is maneuvering (high Kalman error vs strong LiFT recovery)
    gap = kal_fde_per - lf_s_fde
    picked_seqs: set[str] = set()
    qual_examples: list[dict[str, Any]] = []
    for idx in np.argsort(-gap):
        seq_key = dut_ds.sequence_ids[int(idx)].split("_run")[0]
        if seq_key in picked_seqs:
            continue
        if kal_fde_per[int(idx)] < 8.0:
            continue
        picked_seqs.add(seq_key)
        last_xy = dut_ds.last_pos[int(idx)]
        qual_examples.append(
            {
                "seq_id": seq_key,
                "history_xy": dut_ds.history[int(idx), :, :2],
                "gt_xy": dut_ds.future_abs[int(idx)],
                "kalman_xy": last_xy[None, :] + kal_dut["pred_disp"][int(idx)],
                "cfm_samples_xy": last_xy[None, None, :] + lf_dut["samples_disp"][int(idx)],
                "kalman_fde_px": float(kal_fde_per[int(idx)]),
                "lift_min_fde_px": float(lf_s_fde[int(idx)]),
            }
        )
        if len(qual_examples) >= 6:
            break

    plot_exp6_test_time_scaling(model_rows, scaling_rows, Path(cfg["output"]["scaling_fig"]))
    plot_exp6_cfm_trajectories(qual_examples, Path(cfg["output"]["trajectories_fig"]))

    res_json = Path(cfg["output"]["results_json"])
    payload = {
        "experiment": "exp6_lift_track",
        "checkpoints": {k: str(v) for k, v in ckpts.items()},
        "dataset_summary": {k: len(v) for k, v in datasets.items()},
        "kinematic_bird_sim_transparent": True,
        "nll_note": "Deterministic baselines use homoscedastic validation RMSE sigma; LiFT-Track uses sample-wise heteroscedastic CFM distribution.",
        "model_rows": model_rows,
        "scaling_rows": scaling_rows,
        "git": collect_git_metadata(),
        "hardware": collect_hardware_metadata(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    res_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exp 6 complete. Saved CSV -> {res_csv}, Scaling -> {sc_csv}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Exp 6 temporal models and LiFT-Track.")
    parser.add_argument("--config", type=Path, default=Path("configs/models/lift_track.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_exp6(cfg, epochs_override=args.epochs, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
