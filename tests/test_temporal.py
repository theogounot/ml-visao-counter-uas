"""Unit tests for temporal datasets, Kalman baseline, Adaptive Test-Time Compute, CFM, and LiFT-Track."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from counter_uas.temporal.dataset import (
    DEFAULT_H_FUTURE,
    DEFAULT_T_HIST,
    FEATURE_DIM,
    compute_kinematic_features,
    extract_trajectory_windows,
    generate_kinematic_bird_sequences,
    load_anti_uav_sequences,
    load_dut_tracking_sequences,
)
from counter_uas.temporal.models import (
    KalmanBaseline,
    binary_entropy_norm,
    load_lift_track,
    prepare_history_array,
    select_k_loops,
)
from counter_uas.temporal.train_exp6 import (
    compute_trajectory_metrics,
    plot_exp6_cfm_trajectories,
    plot_exp6_test_time_scaling,
)


def test_compute_kinematic_features_constant_velocity() -> None:
    t_len = 16
    t = np.arange(t_len, dtype=np.float32)
    cx = 0.20 + 0.01 * t
    cy = 0.50 - 0.005 * t
    w = np.full(t_len, 0.04, dtype=np.float32)
    h = np.full(t_len, 0.02, dtype=np.float32)
    boxes = np.stack([cx, cy, w, h], axis=-1)

    feats = compute_kinematic_features(boxes)
    assert feats.shape == (t_len, FEATURE_DIM)
    assert feats.dtype == np.float32
    assert np.allclose(feats[:, 4], 0.01, atol=1e-5)
    assert np.allclose(feats[:, 5], -0.005, atol=1e-5)
    assert np.allclose(feats[:, 6:8], 0.0, atol=1e-5)
    assert np.allclose(feats[:, 8], 2.0, atol=1e-5)
    assert np.allclose(feats[:, 9], 0.0, atol=1e-5)


def test_loaders_bird_sim_and_windowing(tmp_path: Path) -> None:
    # Build tiny Anti-UAV mock sequence with gap (tests contiguous run filter >= 31)
    anti_seq = tmp_path / "anti_uav" / "test" / "seq_01"
    anti_seq.mkdir(parents=True)
    exist = [1] * 35 + [0] * 5 + [1] * 10  # second run < 31 should be ignored
    gt_rect = [[100.0 + i * 2.0, 200.0 + i, 40.0, 20.0] for i in range(len(exist))]
    (anti_seq / "visible.json").write_text(json.dumps({"exist": exist, "gt_rect": gt_rect}), encoding="utf-8")

    anti_out = load_anti_uav_sequences(tmp_path / "anti_uav", splits=("test",), modalities=("rgb",))
    assert len(anti_out["test"]) == 1
    assert anti_out["test"][0].boxes_cxcywh.shape == (35, 4)
    assert anti_out["test"][0].is_synthetic is False

    # Build tiny DUT tracking mock
    gt_dir = tmp_path / "dut_tracking" / "Anti-UAV-Tracking-V0GT"
    gt_dir.mkdir(parents=True)
    lines = [f"{200 + i * 3} {300 + i * 2} 50 30\n" for i in range(40)]
    (gt_dir / "video01_gt.txt").write_text("".join(lines), encoding="utf-8")

    dut_out = load_dut_tracking_sequences(tmp_path / "dut_tracking")
    assert len(dut_out) == 1
    assert dut_out[0].split == "dut_test"
    assert dut_out[0].boxes_cxcywh.shape == (40, 4)

    birds = generate_kinematic_bird_sequences(3, seq_length=45, split="test", seed=7)
    assert len(birds) == 3
    assert all(b.is_synthetic and b.source_dataset == "kinematic_bird_sim" and b.label == 0 for b in birds)

    windows = extract_trajectory_windows(anti_out["test"] + dut_out + birds, stride=4, seed=42)
    assert windows.history.shape[1:] == (DEFAULT_T_HIST, FEATURE_DIM)
    assert windows.future_disp.shape[1:] == (DEFAULT_H_FUTURE, 2)
    assert windows.future_abs.shape[1:] == (DEFAULT_H_FUTURE, 2)
    assert len(windows) > 0


def test_kalman_baseline_and_adaptive_policy() -> None:
    t = np.arange(16, dtype=np.float32)
    boxes = np.stack([0.1 + 0.01 * t, 0.2 + 0.005 * t, np.full(16, 0.03), np.full(16, 0.03)], axis=-1)
    hist = compute_kinematic_features(
        boxes,
        conf_drone=np.full(16, 0.9, dtype=np.float32),
        conf_bird=np.full(16, 0.05, dtype=np.float32),
    )

    kalman = KalmanBaseline(horizon_len=15)
    step = kalman.predict_step(hist, near_geofence=False, num_samples=16)
    assert set(["p_drone", "trajectories_M_H_2", "k_loops", "entropy"]).issubset(step.keys())
    assert step["trajectories_M_H_2"].shape == (16, 15, 2)
    assert step["p_drone"] > 0.8
    # Last future point at t=30 should be close to (0.1 + 0.30, 0.2 + 0.15)
    assert np.allclose(step["trajectories_M_H_2"][0, -1], [0.40, 0.35], atol=0.01)

    # Short sequence auto-padding (both (T, 4) and Track.history (T, 9))
    short_prep = prepare_history_array(boxes[:5], target_len=16)
    assert short_prep.shape == (16, 12)
    hist_9 = np.column_stack([boxes[:6], np.zeros((6, 3), dtype=np.float32), np.full(6, 0.85), np.full(6, 0.05)])
    prep_9 = prepare_history_array(hist_9, target_len=16)
    assert prep_9.shape == (16, 12)
    assert np.allclose(prep_9[:, 10], 0.85)

    assert binary_entropy_norm(0.5) == pytest.approx(1.0, abs=1e-4)
    assert binary_entropy_norm(0.999) < 0.05
    assert select_k_loops(0.10, near_geofence=False) == 2
    assert select_k_loops(0.10, near_geofence=True) == 6
    assert select_k_loops(0.80, near_geofence=False) == 6
    assert select_k_loops(0.80, near_geofence=True) == 8

    # Fallback loader without checkpoint returns KalmanBaseline
    fallback = load_lift_track(None)
    assert isinstance(fallback, KalmanBaseline)


def test_metrics_and_publication_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    gt = rng.normal(0.0, 0.03, size=(20, 15, 2)).astype(np.float32)
    samples = gt[:, None, :, :] + rng.normal(0.0, 0.01, size=(20, 16, 15, 2)).astype(np.float32)
    pred = samples.mean(axis=1)

    m = compute_trajectory_metrics(pred, gt, samples_disp=samples)
    assert m["min_fde_px"] <= m["fde_px"] + 1e-6
    assert 0.5 <= m["coverage_90"] <= 1.0

    model_rows = [
        {"model": mname, "eval_split": "dut_tracking_zeroshot", "fde_px": 20.0 - i * 2, "min_fde_px": 20.0 - i * 2.5, "f1_kinematic_ambig": 0.70 + i * 0.05, "latency_ms": 0.5 + i * 0.3, "params_k": 100.0 + i * 50}
        for i, mname in enumerate(["kalman", "lstm", "mamba", "looped_transformer_k8", "lift_track_k8", "lift_track_adaptive"])
    ]
    scaling_rows = [
        {"model": "lift_track", "eval_split": sp, "k_loops": k, "min_fde_px": 14.0 - k * 0.5, "f1_kinematic_ambig": 0.80 + k * 0.015}
        for sp in ("anti_uav_test", "dut_tracking_zeroshot")
        for k in (1, 2, 4, 6, 8)
    ]
    p_sc = tmp_path / "scaling.png"
    plot_exp6_test_time_scaling(model_rows, scaling_rows, p_sc)
    assert p_sc.exists() and p_sc.stat().st_size > 0

    ex = [
        {
            "seq_id": "dut_trk_video01",
            "history_xy": np.stack([np.linspace(0.2, 0.4, 16), np.linspace(0.3, 0.45, 16)], axis=-1),
            "gt_xy": np.stack([np.linspace(0.41, 0.55, 15), 0.45 + 0.08 * np.sin(np.linspace(0, 1.5, 15))], axis=-1),
            "kalman_xy": np.stack([np.linspace(0.41, 0.55, 15), np.linspace(0.46, 0.60, 15)], axis=-1),
            "cfm_samples_xy": rng.normal(0.0, 0.01, size=(16, 15, 2)) + np.stack([np.linspace(0.41, 0.55, 15), 0.45 + 0.08 * np.sin(np.linspace(0, 1.5, 15))], axis=-1)[None, :, :],
            "kalman_fde_px": 42.1,
            "lift_min_fde_px": 9.4,
        }
    ]
    p_tr = tmp_path / "trajs.png"
    plot_exp6_cfm_trajectories(ex, p_tr)
    assert p_tr.exists() and p_tr.stat().st_size > 0


def test_torch_temporal_models_and_lift_track(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from counter_uas.temporal.flow_matching import ConditionalFlowMatcher
    from counter_uas.temporal.models import (
        LiFTTrack,
        LoopedTransformerForecaster,
        LSTMForecaster,
        MambaSSMForecaster,
    )

    torch.manual_seed(42)
    bsz, t_hist, h_fut = 4, 16, 15
    hist = torch.randn((bsz, t_hist, 12), dtype=torch.float32)
    fdisp = torch.randn((bsz, h_fut, 2), dtype=torch.float32) * 0.05
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    lstm = LSTMForecaster(hidden_dim=32, num_layers=2, horizon_len=h_fut)
    out_l = lstm(hist)
    assert out_l["cls_logit"].shape == (bsz,)
    assert out_l["pred_disp"].shape == (bsz, h_fut, 2)

    mamba = MambaSSMForecaster(d_model=32, num_layers=2, d_state=8, horizon_len=h_fut)
    out_m = mamba(hist)
    assert out_m["cls_logit"].shape == (bsz,)
    assert out_m["pred_disp"].shape == (bsz, h_fut, 2)

    looped = LoopedTransformerForecaster(d_model=32, nhead=4, dim_feedforward=64, k_max=4, horizon_len=h_fut)
    out_lt = looped(hist, k_loops=4, return_all_loops=True)
    assert len(out_lt["all_cls_logits"]) == 4
    assert len(out_lt["all_pred_disps"]) == 4

    cfm = ConditionalFlowMatcher(cond_dim=32, horizon_len=h_fut, hidden_dim=48, time_dim=16)
    loss_c, _ = cfm.compute_loss(torch.randn(bsz, 32), fdisp)
    assert loss_c.ndim == 0
    samp_c = cfm.sample(torch.randn(bsz, 32), num_samples=16, steps=4)
    assert samp_c.shape == (bsz, 16, h_fut, 2)

    lift = LiFTTrack(
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        k_max=8,
        k_min=2,
        cfm_hidden_dim=48,
        cfm_time_dim=16,
    )
    loss, metrics = lift.compute_deep_supervision_loss(hist, labels, fdisp)
    assert loss.ndim == 0 and metrics["cfm_loss"] >= 0.0
    loss.backward()

    # Check predict_step API with full (16, 12) and short (5, 4) sequences
    hist_np = hist[0].numpy()
    res_geo = lift.predict_step(hist_np, near_geofence=True, num_samples=16, ode_steps=4)
    assert res_geo["trajectories_M_H_2"].shape == (16, h_fut, 2)
    assert res_geo["k_loops"] >= 6
    assert 0.0 <= res_geo["p_drone"] <= 1.0
    assert 0.0 <= res_geo["entropy"] <= 1.0

    short_boxes = np.full((5, 4), 0.5, dtype=np.float32)
    res_short = lift.predict_step(short_boxes, near_geofence=False)
    assert res_short["trajectories_M_H_2"].shape == (16, h_fut, 2)

    # Checkpoint save & load roundtrip
    ckpt_p = tmp_path / "lift_track_best.pt"
    torch.save({"model_state_dict": lift.state_dict(), "model_config": lift.get_config()}, ckpt_p)
    reloaded = load_lift_track(ckpt_p, device="cpu")
    assert isinstance(reloaded, LiFTTrack)
    res_rel = reloaded.predict_step(hist_np, near_geofence=False)
    assert res_rel["trajectories_M_H_2"].shape == (16, h_fut, 2)
