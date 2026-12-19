"""Unit tests for Kalman filter, ByteTrack, BoT-SORT CMC, temporal state machine, and MOT metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from counter_uas.tracking import (
    BoTSORT,
    ByteTrack,
    KalmanBoxTracker,
    MOTFrameData,
    MOTSequenceInput,
    TemporalConfirmationFilter,
    TrackState,
    aggregate_mot_sequences,
    evaluate_mot_sequence,
)
from counter_uas.tracking.exp6_tracking import (
    CachedSequenceDetections,
    _load_cached_sequence,
    _save_cached_sequence,
    evaluate_suite_configs,
    plot_exp6_tracking_far,
)


def test_kalman_velocity_convergence_and_future_projection() -> None:
    """Kalman filter should converge to true linear velocity and project future without mutating state."""
    true_vx, true_vy = 6.0, -3.5
    w, h = 40.0, 30.0
    cx0, cy0 = 200.0, 300.0

    init_box = np.array([cx0 - w / 2, cy0 - h / 2, cx0 + w / 2, cy0 + h / 2], dtype=np.float64)
    kf = KalmanBoxTracker(init_box)

    for t in range(1, 20):
        kf.predict()
        cx = cx0 + true_vx * t
        cy = cy0 + true_vy * t
        meas = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)
        kf.update(meas)

    vx_est, vy_est = kf.get_velocity()
    assert abs(vx_est - true_vx) < 0.35
    assert abs(vy_est - true_vy) < 0.35

    state_before = kf.get_state_cxcywh()
    future_centers = kf.predict_future(horizon=5)
    assert future_centers.shape == (5, 2)
    # Must not mutate Kalman state
    np.testing.assert_allclose(kf.get_state_cxcywh(), state_before)

    expected_step5 = np.array([cx0 + true_vx * (19 + 5), cy0 + true_vy * (19 + 5)])
    assert np.linalg.norm(future_centers[-1] - expected_step5) < 2.0

    future_boxes = kf.predict_future(horizon=4, return_boxes=True)
    assert future_boxes.shape == (4, 4)


def test_bytetrack_low_conf_rescue_and_no_spurious_spawn() -> None:
    """ByteTrack Stage 2 should rescue low-conf detections for active tracks without spawning on noise."""
    tracker = ByteTrack(
        conf_high=0.25,
        conf_low=0.10,
        min_iou=0.20,
        second_stage_min_iou=0.15,
        confirm_hits=3,
        confirm_window=5,
    )

    # Frame 0: high-conf detection initializes track #1
    box0 = np.array([[100.0, 100.0, 140.0, 140.0]])
    active0 = tracker.update(box0, np.array([0.80]), np.array([0]), image_size=(640, 480))
    assert len(active0) == 1
    tid = active0[0].track_id
    assert active0[0].state == TrackState.TENTATIVE

    # Frame 1: target confidence drops to 0.14 (rescue band), plus an unrelated 0.15 noise box
    boxes1 = np.array(
        [
            [104.0, 102.0, 144.0, 142.0],
            [400.0, 300.0, 440.0, 340.0],
        ]
    )
    active1 = tracker.update(boxes1, np.array([0.14, 0.15]), np.array([0, 0]), image_size=(640, 480))
    # Only track #1 should be active; unrelated low-conf noise must NOT spawn a track
    assert len(active1) == 1
    assert active1[0].track_id == tid
    assert active1[0].hits == 2

    # Frame 2: another rescue detection (0.16) confirms the 3/5 track!
    box2 = np.array([[108.0, 104.0, 148.0, 144.0]])
    active2 = tracker.update(box2, np.array([0.16]), np.array([0]), image_size=(640, 480))
    assert len(active2) == 1
    assert active2[0].track_id == tid
    assert active2[0].state == TrackState.CONFIRMED
    assert active2[0].is_confirmed is True


def test_botsort_cmc_survives_camera_pan() -> None:
    """BoT-SORT CMC should compensate a large camera pan where raw ByteTrack loses IoU."""
    import cv2

    rng = np.random.default_rng(7)
    h, w = 240, 320
    # Smooth non-periodic multi-scale synthetic scene (mimicking sky/terrain/buildings)
    canvas = np.full((h + 80, w + 100, 3), 80, dtype=np.uint8)
    for _ in range(45):
        cx = int(rng.integers(10, w + 90))
        cy = int(rng.integers(10, h + 70))
        rx = int(rng.integers(8, 28))
        ry = int(rng.integers(8, 28))
        color = tuple(int(c) for c in rng.integers(30, 245, size=3))
        cv2.rectangle(canvas, (cx, cy), (cx + rx, cy + ry), color, thickness=-1)
        cv2.circle(canvas, (cx, cy), max(4, rx // 2), (255, 255, 255), thickness=2)

    frame0 = canvas[30 : 30 + h, 40 : 40 + w].copy()
    # Camera pans right by +30 px and down by +15 px -> world objects shift (-30, -15) in image
    dx_cam, dy_cam = 30, 15
    frame1 = canvas[30 + dy_cam : 30 + dy_cam + h, 40 + dx_cam : 40 + dx_cam + w].copy()

    box0 = np.array([[150.0, 100.0, 174.0, 124.0]])  # 24x24 microdrone
    box1 = np.array([[150.0 - dx_cam, 100.0 - dy_cam, 174.0 - dx_cam, 124.0 - dy_cam]])  # IoU=0 vs box0!

    bt = ByteTrack(confirm_hits=1, confirm_window=1, min_iou=0.20)
    t0_bt = bt.update(box0, np.array([0.85]), np.array([0]), frame=frame0)
    t1_bt = bt.update(box1, np.array([0.85]), np.array([0]), frame=frame1)
    assert t1_bt[0].track_id != t0_bt[0].track_id  # Uncompensated ByteTrack suffers ID switch

    bs = BoTSORT(confirm_hits=1, confirm_window=1, min_iou=0.20, cmc_enabled=True)
    t0_bs = bs.update(box0, np.array([0.85]), np.array([0]), frame=frame0)
    t1_bs = bs.update(box1, np.array([0.85]), np.array([0]), frame=frame1)
    assert len(t1_bs) == 1
    assert t1_bs[0].track_id == t0_bs[0].track_id  # BoT-SORT preserves ID via CMC


def test_state_machine_confirmation_fp_rejection_ema_and_history() -> None:
    """State machine must reject 1-2 frame FPs, smooth EMA glitches, and normalize history to [0, 1]."""
    tracker = ByteTrack(
        conf_high=0.25,
        conf_low=0.10,
        confirm_hits=3,
        confirm_window=5,
        max_age=4,
        tentative_max_age=3,
        class_ema_alpha=0.35,
    )

    # 2-frame transient false positive must stay TENTATIVE, never CONFIRMED, then expire
    fp_box = np.array([[20.0, 20.0, 40.0, 40.0]])
    tracker.update(fp_box, np.array([0.60]), np.array([0]), image_size=(640, 480))
    tracker.update(fp_box, np.array([0.60]), np.array([0]), image_size=(640, 480))
    assert len(tracker.confirmed_tracks) == 0
    for _ in range(4):
        tracker.update(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), image_size=(640, 480))
    assert len(tracker.tracks) == 0

    # Persistent drone track with a 1-frame bird classification glitch
    drone_box = np.array([[200.0, 150.0, 230.0, 180.0]])
    tracker.update(drone_box, np.array([0.90]), np.array([0]), image_size=(640, 480))
    tracker.update(drone_box, np.array([0.88]), np.array([0]), image_size=(640, 480))
    active = tracker.update(drone_box, np.array([0.85]), np.array([0]), image_size=(640, 480))
    assert len(active) == 1
    trk = active[0]
    assert trk.state == TrackState.CONFIRMED
    assert trk.first_confirmed_frame == 8  # frames 0..5 were FP + 4 empty frames, 6,7,8 = drone

    # Single-frame bird glitch (class_id=1, conf=0.55) must NOT flip EMA class_id from drone (0)
    active_glitch = tracker.update(drone_box, np.array([0.55]), np.array([1]), image_size=(640, 480))
    assert active_glitch[0].class_id == 0
    assert active_glitch[0].class_name == "drone"

    # Normalized history must have shape (T, 9) strictly in [0, 1]
    hist = active_glitch[0].history
    assert hist.shape == (4, 9)
    assert np.all(hist >= 0.0) and np.all(hist <= 1.0)

    # Transition CONFIRMED -> LOST on miss, then back to CONFIRMED on re-match
    tracker.update(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), image_size=(640, 480))
    assert len(tracker.lost_tracks) == 1
    assert tracker.lost_tracks[0].state == TrackState.LOST
    reacq = tracker.update(drone_box, np.array([0.80]), np.array([0]), image_size=(640, 480))
    assert len(reacq) == 1
    assert reacq[0].state == TrackState.CONFIRMED

    # Direct TemporalConfirmationFilter N=5/7 window test (survives 2 non-consecutive misses)
    filt = TemporalConfirmationFilter(confirm_hits=5, confirm_window=7, max_age=10)
    t_obj = filt.create_track(
        track_id=42,
        bbox_xyxy=drone_box[0],
        confidence=0.80,
        class_id=0,
        frame_idx=0,
        image_size=(640, 480),
    )
    pattern = [1, 0, 1, 1, 0, 1]  # total with initial hit = 5 hits in 7 frames
    for idx, hit in enumerate(pattern, start=1):
        if hit:
            filt.mark_matched(t_obj, bbox_xyxy=drone_box[0], confidence=0.80, class_id=0, frame_idx=idx, image_size=(640, 480))
        else:
            t_obj.kalman.predict()
            assert filt.mark_missed(t_obj, frame_idx=idx, image_size=(640, 480))
    assert t_obj.state == TrackState.CONFIRMED
    assert t_obj.first_confirmed_frame == 6


def test_mot_metrics_exact_math() -> None:
    """Verify exact MOTA, IDF1, HOTA, IDSW, FAR/min, and TTFC calculations."""
    gt_box = np.array([[100.0, 100.0, 150.0, 150.0]])
    fp_box = np.array([[400.0, 400.0, 430.0, 430.0]])

    # 1) Perfect 10-frame sequence -> MOTA=1, IDF1=1, HOTA=1, IDSW=0, FAR=0, TTFC=1
    perfect_frames = [
        MOTFrameData(
            frame_idx=t,
            gt_boxes=gt_box,
            gt_ids=np.array([1]),
            pred_boxes=gt_box,
            pred_ids=np.array([7]),
        )
        for t in range(10)
    ]
    res_perf = evaluate_mot_sequence(
        MOTSequenceInput(sequence_id="perf", fps=30.0, frames=perfect_frames)
    )
    assert res_perf["mota"] == pytest.approx(1.0)
    assert res_perf["idf1"] == pytest.approx(1.0)
    assert res_perf["hota"] == pytest.approx(1.0)
    assert res_perf["idsw"] == 0
    assert res_perf["far_per_min"] == pytest.approx(0.0)
    assert res_perf["ttfc_frames"] == pytest.approx(1.0)

    # 2) Track split halfway (5 frames ID=1, 5 frames ID=2) + 1 FP on frame 0 over 30 frames (1 sec @ 30 FPS)
    #    Total GT = 10, Total Pred = 11 (10 TP + 1 FP), IDSW = 1
    #    MOTA = 1 - (0 + 1 + 1)/10 = 0.80
    #    IDF1 = 2 * 5 / (10 + 11) = 10/21
    #    HOTA: at every alpha, TP=10, FP=1, FN=0 -> DetA = 10/11; AssA = 5/(10+5-5)*0.5 + 5/(10+6-5)*0.5 ...
    split_frames = []
    for t in range(10):
        pid = 1 if t < 5 else 2
        if t == 0:
            p_boxes = np.vstack([gt_box, fp_box])
            p_ids = np.array([pid, 99])
        else:
            p_boxes = gt_box
            p_ids = np.array([pid])
        split_frames.append(
            MOTFrameData(
                frame_idx=t,
                gt_boxes=gt_box,
                gt_ids=np.array([1]),
                pred_boxes=p_boxes,
                pred_ids=p_ids,
            )
        )
    res_split = evaluate_mot_sequence(
        MOTSequenceInput(sequence_id="split", fps=30.0, frames=split_frames)
    )
    assert res_split["idsw"] == 1
    assert res_split["fp"] == 1
    assert res_split["fn"] == 0
    assert res_split["mota"] == pytest.approx(0.8)
    assert res_split["idf1"] == pytest.approx(10.0 / 21.0)
    # Exact HOTA check: DetA = 10/11, AssA = (5*(5/10) + 5*(5/10))/10 = 0.5
    expected_deta = 10.0 / 11.0
    expected_assa = 0.5
    assert res_split["hota"] == pytest.approx(math.sqrt(expected_deta * expected_assa), rel=1e-5)

    # 3) FAR/min & reduction check over 10 frames @ 30 FPS -> 1/180 min -> 1 FP => 180.0 FAR/min
    agg = aggregate_mot_sequences(
        [MOTSequenceInput(sequence_id="split", fps=30.0, frames=split_frames)],
        reference_far_per_min=180.0,
    )
    assert agg["far_per_min"] == pytest.approx(180.0)
    assert agg["far_reduction_pct"] == pytest.approx(0.0)


def test_exp6_cached_sweep_and_plot(tmp_path: Path) -> None:
    """Verify exp6_tracking cache roundtrip, 8-config sweep, and PNG figure generation on CPU."""
    n_frames = 30
    gt_boxes = [np.array([[100.0 + 2 * t, 100.0, 130.0 + 2 * t, 130.0]]) for t in range(n_frames)]
    pred_boxes = []
    pred_scores = []
    pred_labels = []
    for t in range(n_frames):
        # Add persistent target (with low-conf dip at frame 10) + 1-frame FP glitches on frames 3 and 17
        b_list = [[100.0 + 2 * t, 100.0, 130.0 + 2 * t, 130.0]]
        s_list = [0.18 if t == 10 else 0.85]
        l_list = [0]
        if t in (3, 17):
            b_list.append([400.0, 350.0, 420.0, 370.0])
            s_list.append(0.60)
            l_list.append(0)
        pred_boxes.append(np.asarray(b_list, dtype=np.float64))
        pred_scores.append(np.asarray(s_list, dtype=np.float64))
        pred_labels.append(np.asarray(l_list, dtype=np.int64))

    warps = np.repeat(np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32), n_frames, axis=0)
    cached = CachedSequenceDetections(
        sequence_id="video_smoke",
        suite="dut_tracking",
        width=640,
        height=480,
        fps=30.0,
        gt_boxes_list=gt_boxes,
        pred_boxes_list=pred_boxes,
        pred_scores_list=pred_scores,
        pred_labels_list=pred_labels,
        cmc_warps=warps,
        attributes=["SV"],
    )
    cache_file = tmp_path / "video_smoke.npz"
    _save_cached_sequence(cache_file, cached)
    reloaded = _load_cached_sequence(cache_file)
    assert reloaded.sequence_id == "video_smoke"
    assert len(reloaded.gt_boxes_list) == n_frames

    rows, _ = evaluate_suite_configs([reloaded], suite_name="dut_tracking", modality="rgb")
    assert len(rows) == 8
    raw_row = next(r for r in rows if r["config_id"] == "raw_detector")
    bt5_row = next(r for r in rows if r["config_id"] == "bytetrack_n5")
    assert raw_row["fp"] == 2
    assert raw_row["bg_fp"] == 2
    assert bt5_row["fp"] == 0
    assert bt5_row["bg_fp"] == 0
    assert bt5_row["far_reduction_pct"] == pytest.approx(100.0)
    assert bt5_row["bg_far_reduction_pct"] == pytest.approx(100.0)

    fig_path = tmp_path / "exp6_tracking_far.png"
    plot_exp6_tracking_far(rows, fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
