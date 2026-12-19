"""Rigorous MOT evaluation metrics: MOTA, IDF1, HOTA, IDSW, FAR/min, and TTFC."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from counter_uas.detection.evaluator import compute_iou_matrix

HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))


@dataclass
class MOTFrameData:
    """Ground-truth and predicted track states for a single video frame."""

    frame_idx: int
    gt_boxes: np.ndarray  # (G, 4) xyxy
    gt_ids: np.ndarray  # (G,) int64
    pred_boxes: np.ndarray  # (P, 4) xyxy
    pred_ids: np.ndarray  # (P,) int64


@dataclass
class MOTSequenceInput:
    """All frames and metadata for a single MOT sequence evaluation."""

    sequence_id: str
    fps: float
    frames: list[MOTFrameData] = field(default_factory=list)


def _match_frame_iou(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Optimal 1-to-1 frame matching maximizing IoU subject to ``IoU >= iou_threshold``."""
    n_g = len(gt_boxes)
    n_p = len(pred_boxes)
    if n_g == 0 or n_p == 0:
        return [], list(range(n_g)), list(range(n_p))

    iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)
    invalid = iou_mat < iou_threshold
    cost = np.where(invalid, 1e6, 1.0 - iou_mat)
    r_ind, c_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int, float]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    for r, c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
        iou_val = float(iou_mat[r, c])
        if iou_val >= iou_threshold:
            matches.append((r, c, iou_val))
            matched_g.add(r)
            matched_p.add(c)

    unmatched_g = [i for i in range(n_g) if i not in matched_g]
    unmatched_p = [j for j in range(n_p) if j not in matched_p]
    return matches, unmatched_g, unmatched_p


def evaluate_mot_sequence(
    seq: MOTSequenceInput,
    *,
    iou_threshold: float = 0.50,
    eval_hota: bool = True,
) -> dict[str, Any]:
    """Compute CLEAR MOT (MOTA/MOTP/IDSW), IDF1, HOTA, FAR/min, and TTFC for one sequence."""
    frames = seq.frames
    n_frames = len(frames)
    fps = float(seq.fps) if seq.fps > 0 else 30.0
    duration_min = (n_frames / fps) / 60.0 if n_frames > 0 else 0.0

    total_gt = 0
    total_pred = 0
    tp = 0
    fp = 0
    bg_fp = 0
    fn = 0
    idsw = 0
    iou_sum = 0.0

    last_gt_to_pred: dict[int, int] = {}
    gt_appear_first: dict[int, int] = {}
    gt_confirm_first: dict[int, int] = {}

    # For IDF1: count co-occurrences (gt_id, pred_id) matched at iou_threshold
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)

    for frame in frames:
        g_boxes = np.asarray(frame.gt_boxes, dtype=np.float64).reshape(-1, 4)
        g_ids = np.asarray(frame.gt_ids, dtype=np.int64).reshape(-1)
        p_boxes = np.asarray(frame.pred_boxes, dtype=np.float64).reshape(-1, 4)
        p_ids = np.asarray(frame.pred_ids, dtype=np.int64).reshape(-1)

        total_gt += len(g_boxes)
        total_pred += len(p_boxes)

        for gid in g_ids.tolist():
            gt_counts[gid] += 1
            if gid not in gt_appear_first:
                gt_appear_first[gid] = int(frame.frame_idx)
        for pid in p_ids.tolist():
            pred_counts[pid] += 1

        matches, unmatched_g, unmatched_p = _match_frame_iou(g_boxes, p_boxes, iou_threshold)
        fn += len(unmatched_g)
        fp += len(unmatched_p)
        if unmatched_p:
            if len(g_boxes) == 0:
                bg_fp += len(unmatched_p)
            else:
                iou_full = compute_iou_matrix(g_boxes, p_boxes)
                max_gt_iou = iou_full.max(axis=0)
                for p_idx in unmatched_p:
                    if float(max_gt_iou[p_idx]) < 0.05:
                        bg_fp += 1

        for g_idx, p_idx, iou_val in matches:
            gid = int(g_ids[g_idx])
            pid = int(p_ids[p_idx])
            tp += 1
            iou_sum += iou_val
            pair_counts[(gid, pid)] += 1

            if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                idsw += 1
            last_gt_to_pred[gid] = pid

            if gid not in gt_confirm_first:
                gt_confirm_first[gid] = int(frame.frame_idx)

    # CLEAR MOT
    mota = float(1.0 - (fn + fp + idsw) / total_gt) if total_gt > 0 else (1.0 if fp == 0 else 0.0)
    motp = float(iou_sum / tp) if tp > 0 else 0.0

    # IDF1 via global bipartite matching maximizing IDTP
    unique_gt_ids = sorted(gt_counts.keys())
    unique_pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if unique_gt_ids and unique_pred_ids:
        gt_idx_map = {gid: i for i, gid in enumerate(unique_gt_ids)}
        pr_idx_map = {pid: j for j, pid in enumerate(unique_pred_ids)}
        overlap = np.zeros((len(unique_gt_ids), len(unique_pred_ids)), dtype=np.int64)
        for (gid, pid), cnt in pair_counts.items():
            overlap[gt_idx_map[gid], pr_idx_map[pid]] = cnt
        r_ind, c_ind = linear_sum_assignment(-overlap)
        idtp = int(sum(int(overlap[r, c]) for r, c in zip(r_ind.tolist(), c_ind.tolist(), strict=True)))

    idp = float(idtp / total_pred) if total_pred > 0 else 0.0
    idr = float(idtp / total_gt) if total_gt > 0 else 0.0
    idf1 = float((2.0 * idtp) / (total_gt + total_pred)) if (total_gt + total_pred) > 0 else 0.0

    # HOTA across alpha in [0.05..0.95]
    hota_val = 0.0
    deta_val = 0.0
    assa_val = 0.0
    if eval_hota:
        hota_val, deta_val, assa_val = _compute_hota_for_sequence(frames)

    # Time-to-First-Confirm (in frames & ms from GT first appearance to first confirmed TP)
    ttfc_frames_list: list[int] = []
    for gid, t_start in gt_appear_first.items():
        if gid in gt_confirm_first:
            ttfc_frames_list.append(gt_confirm_first[gid] - t_start + 1)
    ttfc_frames = float(np.mean(ttfc_frames_list)) if ttfc_frames_list else float("nan")
    ttfc_ms = (ttfc_frames / fps) * 1000.0 if ttfc_frames_list else float("nan")

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / total_gt) if total_gt > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    far_per_min = float(fp / duration_min) if duration_min > 0 else 0.0
    bg_far_per_min = float(bg_fp / duration_min) if duration_min > 0 else 0.0

    return {
        "sequence_id": seq.sequence_id,
        "frames": n_frames,
        "fps": fps,
        "duration_min": duration_min,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "tp": tp,
        "fp": fp,
        "bg_fp": bg_fp,
        "fn": fn,
        "idsw": idsw,
        "mota": mota,
        "motp": motp,
        "idf1": idf1,
        "idp": idp,
        "idr": idr,
        "idtp": idtp,
        "hota": hota_val,
        "deta": deta_val,
        "assa": assa_val,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far_per_min": far_per_min,
        "bg_far_per_min": bg_far_per_min,
        "ttfc_frames": ttfc_frames,
        "ttfc_ms": ttfc_ms,
        "ttfc_samples": ttfc_frames_list,
    }


def _accumulate_hota_counts(
    frames: Sequence[MOTFrameData],
    alpha_tp: np.ndarray,
    alpha_fp: np.ndarray,
    alpha_fn: np.ndarray,
    alpha_assa_sum: np.ndarray,
) -> None:
    """Accumulate per-alpha HOTA TP/FP/FN and association similarity for one sequence."""
    if not frames:
        return

    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    frame_ious: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for frame in frames:
        g_boxes = np.asarray(frame.gt_boxes, dtype=np.float64).reshape(-1, 4)
        g_ids = np.asarray(frame.gt_ids, dtype=np.int64).reshape(-1)
        p_boxes = np.asarray(frame.pred_boxes, dtype=np.float64).reshape(-1, 4)
        p_ids = np.asarray(frame.pred_ids, dtype=np.int64).reshape(-1)
        for gid in g_ids.tolist():
            gt_counts[gid] += 1
        for pid in p_ids.tolist():
            pred_counts[pid] += 1
        frame_ious.append((g_ids, p_ids, compute_iou_matrix(g_boxes, p_boxes)))

    for a_idx, alpha in enumerate(HOTA_ALPHAS):
        tpa: dict[tuple[int, int], int] = defaultdict(int)
        matched_pairs: list[tuple[int, int]] = []

        for g_ids, p_ids, iou_mat in frame_ious:
            n_g, n_p = len(g_ids), len(p_ids)
            if n_g == 0 or n_p == 0:
                alpha_fn[a_idx] += n_g
                alpha_fp[a_idx] += n_p
                continue
            cost = np.where(iou_mat < alpha, 1e6, 1.0 - iou_mat)
            r_ind, c_ind = linear_sum_assignment(cost)
            frame_tp = 0
            for r, c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
                if iou_mat[r, c] >= alpha:
                    pair = (int(g_ids[r]), int(p_ids[c]))
                    tpa[pair] += 1
                    matched_pairs.append(pair)
                    frame_tp += 1
            alpha_tp[a_idx] += frame_tp
            alpha_fn[a_idx] += n_g - frame_tp
            alpha_fp[a_idx] += n_p - frame_tp

        for gid, pid in matched_pairs:
            tpa_gp = tpa[(gid, pid)]
            denom = gt_counts[gid] + pred_counts[pid] - tpa_gp
            if denom > 0:
                alpha_assa_sum[a_idx] += float(tpa_gp / denom)


def _finalize_hota_from_counts(
    alpha_tp: np.ndarray,
    alpha_fp: np.ndarray,
    alpha_fn: np.ndarray,
    alpha_assa_sum: np.ndarray,
) -> tuple[float, float, float]:
    """Compute mean (HOTA, DetA, AssA) across all alpha thresholds."""
    hota_vals: list[float] = []
    deta_vals: list[float] = []
    assa_vals: list[float] = []
    for a_idx in range(len(HOTA_ALPHAS)):
        tp_a = int(alpha_tp[a_idx])
        fp_a = int(alpha_fp[a_idx])
        fn_a = int(alpha_fn[a_idx])
        if tp_a == 0 and fp_a == 0 and fn_a == 0:
            hota_vals.append(1.0)
            deta_vals.append(1.0)
            assa_vals.append(1.0)
        elif tp_a == 0:
            hota_vals.append(0.0)
            deta_vals.append(0.0)
            assa_vals.append(0.0)
        else:
            deta = float(tp_a / (tp_a + fp_a + fn_a))
            assa = float(alpha_assa_sum[a_idx] / tp_a)
            deta_vals.append(deta)
            assa_vals.append(assa)
            hota_vals.append(float(np.sqrt(max(0.0, deta * assa))))
    return float(np.mean(hota_vals)), float(np.mean(deta_vals)), float(np.mean(assa_vals))


def _compute_hota_for_sequence(frames: Sequence[MOTFrameData]) -> tuple[float, float, float]:
    """Compute (HOTA, DetA, AssA) across standard 19 alpha IoU thresholds."""
    if not frames:
        return 0.0, 0.0, 0.0
    n_a = len(HOTA_ALPHAS)
    alpha_tp = np.zeros(n_a, dtype=np.int64)
    alpha_fp = np.zeros(n_a, dtype=np.int64)
    alpha_fn = np.zeros(n_a, dtype=np.int64)
    alpha_assa_sum = np.zeros(n_a, dtype=np.float64)
    _accumulate_hota_counts(frames, alpha_tp, alpha_fp, alpha_fn, alpha_assa_sum)
    return _finalize_hota_from_counts(alpha_tp, alpha_fp, alpha_fn, alpha_assa_sum)


def aggregate_mot_sequences(
    sequences: Sequence[MOTSequenceInput],
    *,
    iou_threshold: float = 0.50,
    reference_far_per_min: float | None = None,
    reference_bg_far_per_min: float | None = None,
) -> dict[str, Any]:
    """Evaluate and aggregate MOT metrics micro-averaged across a corpus of sequences.

    Note: IDs are scoped per sequence so IDF1 and HOTA combine exact global counts
    across all videos without cross-video ID collisions.
    """
    per_seq: list[dict[str, Any]] = []
    total_frames = 0
    total_duration_sec = 0.0
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_bg_fp = 0
    total_fn = 0
    total_idsw = 0
    total_iou_sum = 0.0
    total_idtp = 0
    all_ttfc_frames: list[int] = []
    all_ttfc_ms: list[float] = []

    n_a = len(HOTA_ALPHAS)
    alpha_tp = np.zeros(n_a, dtype=np.int64)
    alpha_fp = np.zeros(n_a, dtype=np.int64)
    alpha_fn = np.zeros(n_a, dtype=np.int64)
    alpha_assa_sum = np.zeros(n_a, dtype=np.float64)

    for seq in sequences:
        res = evaluate_mot_sequence(seq, iou_threshold=iou_threshold, eval_hota=False)
        fps = float(seq.fps) if seq.fps > 0 else 30.0
        total_frames += res["frames"]
        total_duration_sec += res["frames"] / fps
        total_gt += res["total_gt"]
        total_pred += res["total_pred"]
        total_tp += res["tp"]
        total_fp += res["fp"]
        total_bg_fp += res["bg_fp"]
        total_fn += res["fn"]
        total_idsw += res["idsw"]
        total_idtp += res["idtp"]
        total_iou_sum += res["motp"] * res["tp"]
        for f_delta in res["ttfc_samples"]:
            all_ttfc_frames.append(f_delta)
            all_ttfc_ms.append((f_delta / fps) * 1000.0)

        _accumulate_hota_counts(seq.frames, alpha_tp, alpha_fp, alpha_fn, alpha_assa_sum)
        res_clean = {k: v for k, v in res.items() if k != "ttfc_samples"}
        per_seq.append(res_clean)

    total_dur_min = total_duration_sec / 60.0
    mota = (
        float(1.0 - (total_fn + total_fp + total_idsw) / total_gt)
        if total_gt > 0
        else (1.0 if total_fp == 0 else 0.0)
    )
    motp = float(total_iou_sum / total_tp) if total_tp > 0 else 0.0
    idp = float(total_idtp / total_pred) if total_pred > 0 else 0.0
    idr = float(total_idtp / total_gt) if total_gt > 0 else 0.0
    idf1 = float((2.0 * total_idtp) / (total_gt + total_pred)) if (total_gt + total_pred) > 0 else 0.0
    hota_val, deta_val, assa_val = _finalize_hota_from_counts(
        alpha_tp, alpha_fp, alpha_fn, alpha_assa_sum
    )

    precision = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    recall = float(total_tp / total_gt) if total_gt > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    far_per_min = float(total_fp / total_dur_min) if total_dur_min > 0 else 0.0
    far_reduction_pct = (
        float(100.0 * (reference_far_per_min - far_per_min) / reference_far_per_min)
        if reference_far_per_min is not None and reference_far_per_min > 0.0
        else 0.0
    )
    bg_far_per_min = float(total_bg_fp / total_dur_min) if total_dur_min > 0 else 0.0
    bg_far_reduction_pct = (
        float(100.0 * (reference_bg_far_per_min - bg_far_per_min) / reference_bg_far_per_min)
        if reference_bg_far_per_min is not None and reference_bg_far_per_min > 0.0
        else 0.0
    )

    ttfc_frames = float(np.mean(all_ttfc_frames)) if all_ttfc_frames else None
    ttfc_ms = float(np.mean(all_ttfc_ms)) if all_ttfc_ms else None

    return {
        "num_sequences": len(sequences),
        "total_frames": total_frames,
        "duration_min": round(total_dur_min, 4),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "tp": total_tp,
        "fp": total_fp,
        "bg_fp": total_bg_fp,
        "fn": total_fn,
        "idsw": total_idsw,
        "mota": round(mota, 6),
        "motp": round(motp, 6),
        "idf1": round(idf1, 6),
        "idp": round(idp, 6),
        "idr": round(idr, 6),
        "hota": round(hota_val, 6),
        "deta": round(deta_val, 6),
        "assa": round(assa_val, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "far_per_min": round(far_per_min, 4),
        "far_reduction_pct": round(far_reduction_pct, 2),
        "bg_far_per_min": round(bg_far_per_min, 4),
        "bg_far_reduction_pct": round(bg_far_reduction_pct, 2),
        "ttfc_frames": round(ttfc_frames, 3) if ttfc_frames is not None else None,
        "ttfc_ms": round(ttfc_ms, 2) if ttfc_ms is not None else None,
        "per_sequence": per_seq,
    }
