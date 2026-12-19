"""Trajectory window extraction and kinematic feature engineering for Exp 6 & LiFT-Track."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

FEATURE_NAMES: tuple[str, ...] = (
    "cx",
    "cy",
    "w",
    "h",
    "vx",
    "vy",
    "ax",
    "ay",
    "aspect_ratio",
    "d_aspect",
    "conf_drone",
    "conf_bird",
)
FEATURE_DIM: int = len(FEATURE_NAMES)
DEFAULT_T_HIST: int = 16
DEFAULT_H_FUTURE: int = 15


@dataclass(frozen=True)
class TrajectorySequence:
    """Contiguous normalized bounding-box sequence for a single target."""

    sequence_id: str
    source_dataset: str
    modality: str
    split: str
    width: int
    height: int
    boxes_cxcywh: np.ndarray  # (L, 4) float32 in [0, 1]
    label: int  # 1 = drone, 0 = bird
    is_synthetic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WindowDatasetArrays:
    """In-memory NumPy arrays for windowed trajectory training and evaluation."""

    history: np.ndarray  # (N, T_hist, 12) float32
    future_disp: np.ndarray  # (N, H_future, 2) float32
    future_abs: np.ndarray  # (N, H_future, 2) float32
    last_pos: np.ndarray  # (N, 2) float32
    labels: np.ndarray  # (N,) int64 (1=drone, 0=bird)
    is_synthetic: np.ndarray  # (N,) bool
    is_ambiguous: np.ndarray  # (N,) bool
    sequence_ids: list[str]
    sources: list[str]

    def __len__(self) -> int:
        return int(self.history.shape[0])


def compute_kinematic_features(
    boxes_cxcywh: np.ndarray,
    conf_drone: np.ndarray | None = None,
    conf_bird: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 12-dim per-step kinematic + detection feature tensor ``(T, 12)``.

    Features per timestep:
    ``[cx, cy, w, h, vx, vy, ax, ay, aspect_ratio, d_aspect, conf_drone, conf_bird]``.
    """
    boxes = np.asarray(boxes_cxcywh, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected boxes shape (T, 4), got {boxes.shape}")
    t_len = boxes.shape[0]
    if t_len == 0:
        raise ValueError("boxes_cxcywh must have at least 1 timestep")

    cx = np.clip(boxes[:, 0], 0.0, 1.0)
    cy = np.clip(boxes[:, 1], 0.0, 1.0)
    w = np.clip(boxes[:, 2], 1e-4, 1.0)
    h = np.clip(boxes[:, 3], 1e-4, 1.0)

    vx = np.zeros(t_len, dtype=np.float32)
    vy = np.zeros(t_len, dtype=np.float32)
    if t_len >= 2:
        vx[1:] = cx[1:] - cx[:-1]
        vy[1:] = cy[1:] - cy[:-1]
        vx[0] = vx[1]
        vy[0] = vy[1]

    ax = np.zeros(t_len, dtype=np.float32)
    ay = np.zeros(t_len, dtype=np.float32)
    if t_len >= 3:
        ax[2:] = vx[2:] - vx[1:-1]
        ay[2:] = vy[2:] - vy[1:-1]
        ax[0] = ax[2]
        ay[0] = ay[2]
        ax[1] = ax[2]
        ay[1] = ay[2]

    aspect = np.clip(w / np.maximum(h, 1e-4), 0.1, 10.0).astype(np.float32)
    d_aspect = np.zeros(t_len, dtype=np.float32)
    if t_len >= 2:
        d_aspect[1:] = aspect[1:] - aspect[:-1]
        d_aspect[0] = d_aspect[1]

    if conf_drone is None:
        c_drone = np.ones(t_len, dtype=np.float32)
    else:
        c_drone = np.clip(np.asarray(conf_drone, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if c_drone.shape[0] != t_len:
            raise ValueError(f"conf_drone length {c_drone.shape[0]} != {t_len}")

    if conf_bird is None:
        c_bird = np.zeros(t_len, dtype=np.float32)
    else:
        c_bird = np.clip(np.asarray(conf_bird, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if c_bird.shape[0] != t_len:
            raise ValueError(f"conf_bird length {c_bird.shape[0]} != {t_len}")

    feats = np.stack(
        [cx, cy, w, h, vx, vy, ax, ay, aspect, d_aspect, c_drone, c_bird],
        axis=-1,
    )
    return feats.astype(np.float32, copy=False)


def _natural_sort_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.stem)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _probe_video_size(video_path: Path, default_size: tuple[int, int]) -> tuple[int, int]:
    if not video_path.exists():
        return default_size
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return default_size
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w > 0 and h > 0:
            return w, h
    finally:
        cap.release()
    return default_size


def _probe_image_folder_size(seq_dir: Path, default_size: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    img_dir = seq_dir / "img" if (seq_dir / "img").is_dir() else seq_dir
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        imgs = sorted(img_dir.glob(ext), key=_natural_sort_key)
        if imgs:
            with Image.open(imgs[0]) as im:
                return int(im.size[0]), int(im.size[1])
    return default_size


def _xywh_pixels_to_cxcywh_norm(
    rects: list[list[float]],
    width: int,
    height: int,
) -> np.ndarray:
    arr = np.asarray(rects, dtype=np.float32)
    x = arr[:, 0]
    y = arr[:, 1]
    bw = np.maximum(arr[:, 2], 1.0)
    bh = np.maximum(arr[:, 3], 1.0)
    cx = np.clip((x + 0.5 * bw) / float(width), 0.0, 1.0)
    cy = np.clip((y + 0.5 * bh) / float(height), 0.0, 1.0)
    nw = np.clip(bw / float(width), 1e-4, 1.0)
    nh = np.clip(bh / float(height), 1e-4, 1.0)
    return np.stack([cx, cy, nw, nh], axis=-1).astype(np.float32)


def _split_contiguous_runs(
    exist: list[int],
    gt_rect: list[Any],
    min_run_len: int,
) -> list[list[list[float]]]:
    runs: list[list[list[float]]] = []
    current: list[list[float]] = []
    n = min(len(exist), len(gt_rect))
    for i in range(n):
        rect = gt_rect[i]
        valid = (
            int(exist[i]) == 1
            and isinstance(rect, (list, tuple))
            and len(rect) == 4
            and float(rect[2]) > 0.0
            and float(rect[3]) > 0.0
        )
        if valid:
            current.append([float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])])
        else:
            if len(current) >= min_run_len:
                runs.append(current)
            current = []
    if len(current) >= min_run_len:
        runs.append(current)
    return runs


def load_anti_uav_sequences(
    anti_uav_root: Path,
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    modalities: tuple[str, ...] = ("rgb", "ir"),
    min_run_len: int = DEFAULT_T_HIST + DEFAULT_H_FUTURE,
) -> dict[str, list[TrajectorySequence]]:
    """Load contiguous visible-drone trajectories from Anti-UAV JSON + video headers."""
    root = Path(anti_uav_root)
    if not root.exists():
        raise FileNotFoundError(f"Anti-UAV directory not found: {root}")

    out: dict[str, list[TrajectorySequence]] = {sp: [] for sp in splits}
    for sp in splits:
        sp_dir = root / sp
        if not sp_dir.is_dir():
            continue
        for seq_dir in sorted(p for p in sp_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for mod in modalities:
                json_name = "visible.json" if mod == "rgb" else "infrared.json"
                vid_name = "visible.mp4" if mod == "rgb" else "infrared.mp4"
                json_path = seq_dir / json_name
                if not json_path.exists():
                    continue
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                exist = [int(x) for x in payload.get("exist", [])]
                gt_rect = payload.get("gt_rect", [])
                runs = _split_contiguous_runs(exist, gt_rect, min_run_len=min_run_len)
                if not runs:
                    continue
                default_size = (1920, 1080) if mod == "rgb" else (640, 512)
                w, h = _probe_video_size(seq_dir / vid_name, default_size=default_size)
                for r_idx, run in enumerate(runs):
                    boxes = _xywh_pixels_to_cxcywh_norm(run, width=w, height=h)
                    out[sp].append(
                        TrajectorySequence(
                            sequence_id=f"anti_uav_{sp}_{seq_dir.name}_{mod}_run{r_idx}",
                            source_dataset="anti_uav",
                            modality=mod,
                            split=sp,
                            width=w,
                            height=h,
                            boxes_cxcywh=boxes,
                            label=1,
                            is_synthetic=False,
                            metadata={"raw_seq": seq_dir.name, "run_idx": r_idx},
                        )
                    )
    return out


def load_dut_tracking_sequences(
    dut_tracking_root: Path,
    *,
    min_run_len: int = DEFAULT_T_HIST + DEFAULT_H_FUTURE,
) -> list[TrajectorySequence]:
    """Load the 20 isolated DUT Anti-UAV tracking GT sequences as zero-shot test set."""
    root = Path(dut_tracking_root)
    if not root.exists():
        raise FileNotFoundError(f"DUT tracking directory not found: {root}")

    gt_dir = root / "Anti-UAV-Tracking-V0GT"
    vid_root = root / "Anti-UAV-Tracking-V0"
    if not gt_dir.is_dir():
        gt_dir = root

    gt_files = sorted(gt_dir.glob("*_gt.txt"), key=_natural_sort_key)
    if not gt_files:
        gt_files = sorted(gt_dir.glob("*.txt"), key=_natural_sort_key)

    sequences: list[TrajectorySequence] = []
    for gt_file in gt_files:
        seq_name = gt_file.stem.replace("_gt", "")
        seq_img_dir = vid_root / seq_name
        w, h = _probe_image_folder_size(seq_img_dir, default_size=(1920, 1080))

        lines = [ln.strip() for ln in gt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        exist: list[int] = []
        rects: list[list[float]] = []
        for ln in lines:
            parts = [p for p in re.split(r"[\s,;]+", ln) if p]
            if len(parts) < 4:
                exist.append(0)
                rects.append([0.0, 0.0, 0.0, 0.0])
                continue
            vals = [float(parts[i]) for i in range(4)]
            valid = vals[2] > 0.0 and vals[3] > 0.0
            exist.append(1 if valid else 0)
            rects.append(vals)

        runs = _split_contiguous_runs(exist, rects, min_run_len=min_run_len)
        for r_idx, run in enumerate(runs):
            boxes = _xywh_pixels_to_cxcywh_norm(run, width=w, height=h)
            sequences.append(
                TrajectorySequence(
                    sequence_id=f"dut_trk_{seq_name}_run{r_idx}",
                    source_dataset="dut_tracking",
                    modality="rgb",
                    split="dut_test",
                    width=w,
                    height=h,
                    boxes_cxcywh=boxes,
                    label=1,
                    is_synthetic=False,
                    metadata={"raw_seq": seq_name, "run_idx": r_idx},
                )
            )
    return sequences


def generate_kinematic_bird_sequences(
    num_sequences: int,
    *,
    seq_length: int = 80,
    split: str = "train",
    seed: int = 42,
    reference_boxes: np.ndarray | None = None,
) -> list[TrajectorySequence]:
    """Generate realistic avian-flight trajectories explicitly tagged ``kinematic_bird_sim``.

    Models non-hovering cruise speed, curvilinear glide-flap dynamics, periodic wing-beat
    aspect-ratio modulation (2.5-6.5 Hz equivalent), and erratic turn-rate/jerk bursts while
    matching target scale distribution to real drones to prevent scale shortcuts.
    """
    rng = np.random.default_rng(seed)
    sequences: list[TrajectorySequence] = []

    for idx in range(num_sequences):
        cx = float(rng.uniform(0.15, 0.85))
        cy = float(rng.uniform(0.15, 0.85))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        base_speed = float(rng.uniform(0.0025, 0.0135))

        if reference_boxes is not None and len(reference_boxes) > 0:
            ref = reference_boxes[int(rng.integers(0, len(reference_boxes)))]
            base_w = float(np.clip(ref[2] * rng.uniform(0.85, 1.15), 0.006, 0.14))
            base_h = float(np.clip(ref[3] * rng.uniform(0.85, 1.15), 0.006, 0.14))
        else:
            base_w = float(rng.uniform(0.012, 0.065))
            base_h = float(rng.uniform(0.010, 0.055))

        wing_freq = float(rng.uniform(0.14, 0.34))  # cycles per frame (~4-8 Hz @ 25-30fps)
        wing_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        wing_amp = float(rng.uniform(0.18, 0.42))
        glide_period = float(rng.uniform(22.0, 48.0))
        turn_bias = float(rng.normal(0.0, 0.035))

        boxes = np.zeros((seq_length, 4), dtype=np.float32)
        for t in range(seq_length):
            # Periodic glide-flap envelope: birds alternate flapping bursts and gliding
            flap_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * t / glide_period + wing_phase)
            # Erratic avian turn-rate + occasional sharp bank burst
            if rng.random() < 0.08:
                theta += float(rng.normal(0.0, 0.35))
            theta += turn_bias + float(rng.normal(0.0, 0.065)) * flap_env

            speed = base_speed * (0.75 + 0.55 * flap_env) + float(rng.normal(0.0, 0.0008))
            speed = float(np.clip(speed, 0.0015, 0.022))

            dx = speed * float(np.cos(theta))
            dy = speed * float(np.sin(theta))
            nx = cx + dx
            ny = cy + dy

            if nx < 0.04 or nx > 0.96:
                theta = np.pi - theta
                nx = float(np.clip(nx, 0.04, 0.96))
            if ny < 0.04 or ny > 0.96:
                theta = -theta
                ny = float(np.clip(ny, 0.04, 0.96))
            cx, cy = nx, ny

            beat = float(np.sin(2.0 * np.pi * wing_freq * t + wing_phase)) * flap_env
            wt = float(np.clip(base_w * (1.0 + wing_amp * beat), 0.004, 0.25))
            ht = float(np.clip(base_h * (1.0 - 0.45 * wing_amp * beat), 0.004, 0.25))
            boxes[t] = (cx, cy, wt, ht)

        sequences.append(
            TrajectorySequence(
                sequence_id=f"kinematic_bird_sim_{split}_{idx:05d}",
                source_dataset="kinematic_bird_sim",
                modality="rgb",
                split=split,
                width=1920,
                height=1080,
                boxes_cxcywh=boxes,
                label=0,
                is_synthetic=True,
                metadata={"generator": "kinematic_bird_sim", "wing_freq": wing_freq},
            )
        )
    return sequences


def synthesize_detector_confidences(
    label: int,
    length: int,
    rng: np.random.Generator,
    *,
    ambiguous: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic detector class confidences, including ambiguous/dropout segments."""
    if ambiguous:
        # Overlapping detector uncertainty: forces temporal model to rely on kinematics
        c_drone = rng.uniform(0.28, 0.56, size=length).astype(np.float32)
        c_bird = rng.uniform(0.28, 0.56, size=length).astype(np.float32)
        return c_drone, c_bird

    main = np.clip(rng.normal(0.82, 0.09, size=length), 0.35, 0.99).astype(np.float32)
    other = np.clip(rng.normal(0.06, 0.04, size=length), 0.0, 0.32).astype(np.float32)

    # Occasional brief low-confidence / missed detection flicker
    if length >= 6 and rng.random() < 0.35:
        start = int(rng.integers(0, length - 3))
        dur = int(rng.integers(1, 4))
        main[start : start + dur] = rng.uniform(0.12, 0.36, size=dur).astype(np.float32)
        other[start : start + dur] = rng.uniform(0.10, 0.34, size=dur).astype(np.float32)

    if label == 1:
        return main, other
    return other, main


def extract_trajectory_windows(
    sequences: list[TrajectorySequence],
    *,
    t_hist: int = DEFAULT_T_HIST,
    h_future: int = DEFAULT_H_FUTURE,
    stride: int = 4,
    ambiguous_conf_prob: float = 0.35,
    max_windows_per_seq: int | None = None,
    seed: int = 42,
) -> WindowDatasetArrays:
    """Slice contiguous sequences into ``(T_hist, 12)`` histories and ``(H_future, 2)`` futures."""
    rng = np.random.default_rng(seed)
    win_len = t_hist + h_future

    hist_list: list[np.ndarray] = []
    fdisp_list: list[np.ndarray] = []
    fabs_list: list[np.ndarray] = []
    last_list: list[np.ndarray] = []
    labels: list[int] = []
    synth_flags: list[bool] = []
    ambig_flags: list[bool] = []
    seq_ids: list[str] = []
    sources: list[str] = []

    for seq in sequences:
        boxes = seq.boxes_cxcywh
        if len(boxes) < win_len:
            continue
        starts = list(range(0, len(boxes) - win_len + 1, max(1, stride)))
        if max_windows_per_seq is not None and len(starts) > max_windows_per_seq:
            pick = np.linspace(0, len(starts) - 1, num=max_windows_per_seq, dtype=int)
            starts = [starts[int(i)] for i in pick]

        for s in starts:
            hist_boxes = boxes[s : s + t_hist]
            fut_boxes = boxes[s + t_hist : s + win_len]
            is_ambig = bool(rng.random() < ambiguous_conf_prob)
            c_drone, c_bird = synthesize_detector_confidences(
                seq.label, t_hist, rng, ambiguous=is_ambig
            )
            feats = compute_kinematic_features(hist_boxes, conf_drone=c_drone, conf_bird=c_bird)
            last_xy = hist_boxes[-1, :2].astype(np.float32)
            fut_xy = fut_boxes[:, :2].astype(np.float32)
            disp_xy = (fut_xy - last_xy[None, :]).astype(np.float32)

            hist_list.append(feats)
            fdisp_list.append(disp_xy)
            fabs_list.append(fut_xy)
            last_list.append(last_xy)
            labels.append(int(seq.label))
            synth_flags.append(bool(seq.is_synthetic))
            ambig_flags.append(is_ambig)
            seq_ids.append(seq.sequence_id)
            sources.append(seq.source_dataset)

    if not hist_list:
        return WindowDatasetArrays(
            history=np.zeros((0, t_hist, FEATURE_DIM), dtype=np.float32),
            future_disp=np.zeros((0, h_future, 2), dtype=np.float32),
            future_abs=np.zeros((0, h_future, 2), dtype=np.float32),
            last_pos=np.zeros((0, 2), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int64),
            is_synthetic=np.zeros((0,), dtype=bool),
            is_ambiguous=np.zeros((0,), dtype=bool),
            sequence_ids=[],
            sources=[],
        )

    return WindowDatasetArrays(
        history=np.stack(hist_list, axis=0).astype(np.float32),
        future_disp=np.stack(fdisp_list, axis=0).astype(np.float32),
        future_abs=np.stack(fabs_list, axis=0).astype(np.float32),
        last_pos=np.stack(last_list, axis=0).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        is_synthetic=np.asarray(synth_flags, dtype=bool),
        is_ambiguous=np.asarray(ambig_flags, dtype=bool),
        sequence_ids=seq_ids,
        sources=sources,
    )


def build_torch_dataset(arrays: WindowDatasetArrays) -> Any:
    """Wrap :class:`WindowDatasetArrays` in a ``torch.utils.data.Dataset``."""
    import torch
    from torch.utils.data import Dataset

    class _TrajectoryTorchDataset(Dataset[dict[str, torch.Tensor]]):
        def __init__(self, data: WindowDatasetArrays) -> None:
            self.history = torch.from_numpy(data.history)
            self.future_disp = torch.from_numpy(data.future_disp)
            self.future_abs = torch.from_numpy(data.future_abs)
            self.last_pos = torch.from_numpy(data.last_pos)
            self.labels = torch.from_numpy(data.labels).to(torch.float32)

        def __len__(self) -> int:
            return int(self.history.shape[0])

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "history": self.history[idx],
                "future_disp": self.future_disp[idx],
                "future_abs": self.future_abs[idx],
                "last_pos": self.last_pos[idx],
                "label": self.labels[idx],
            }

    return _TrajectoryTorchDataset(arrays)
