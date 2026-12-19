"""Per-stage latency profiler for the 6-layer Counter-UAS pipeline."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

STAGE_NAMES: tuple[str, ...] = (
    "spectral",
    "detect",
    "track",
    "temporal",
    "geofence",
    "hud",
)


@dataclass(frozen=True)
class StageTimings:
    """Single-frame latency breakdown (milliseconds) and instantaneous FPS."""

    spectral_ms: float = 0.0
    detect_ms: float = 0.0
    track_ms: float = 0.0
    temporal_ms: float = 0.0
    geofence_ms: float = 0.0
    hud_ms: float = 0.0
    total_ms: float = 0.0
    fps: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Return flat dictionary of stage timings and FPS."""
        return {
            "spectral_ms": float(self.spectral_ms),
            "detect_ms": float(self.detect_ms),
            "track_ms": float(self.track_ms),
            "temporal_ms": float(self.temporal_ms),
            "geofence_ms": float(self.geofence_ms),
            "hud_ms": float(self.hud_ms),
            "total_ms": float(self.total_ms),
            "fps": float(self.fps),
        }


@dataclass
class PipelineProfiler:
    """Accumulates per-stage and end-to-end latencies across frames."""

    history: list[StageTimings] = field(default_factory=list)
    _frame_start: float = 0.0
    _current: dict[str, float] = field(default_factory=dict)

    def start_frame(self) -> None:
        """Mark the beginning of a frame."""
        self._current = {name: 0.0 for name in STAGE_NAMES}
        self._frame_start = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure elapsed wall-clock milliseconds for a named pipeline stage."""
        if name not in STAGE_NAMES:
            raise ValueError(f"Unknown pipeline stage '{name}'. Expected one of {STAGE_NAMES}.")
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._current[name] = self._current.get(name, 0.0) + dt_ms

    def record_stage(self, name: str, elapsed_ms: float) -> None:
        """Manually add elapsed milliseconds for a named stage."""
        if name not in STAGE_NAMES:
            raise ValueError(f"Unknown pipeline stage '{name}'. Expected one of {STAGE_NAMES}.")
        self._current[name] = self._current.get(name, 0.0) + float(elapsed_ms)

    def end_frame(self) -> StageTimings:
        """Finalize current frame timings, append to history, and return :class:`StageTimings`."""
        total_ms = max(1e-6, (time.perf_counter() - self._frame_start) * 1000.0)
        fps = 1000.0 / total_ms
        timings = StageTimings(
            spectral_ms=self._current.get("spectral", 0.0),
            detect_ms=self._current.get("detect", 0.0),
            track_ms=self._current.get("track", 0.0),
            temporal_ms=self._current.get("temporal", 0.0),
            geofence_ms=self._current.get("geofence", 0.0),
            hud_ms=self._current.get("hud", 0.0),
            total_ms=total_ms,
            fps=fps,
        )
        self.history.append(timings)
        return timings

    def summary(self) -> dict[str, Any]:
        """Compute mean and p95 latencies across all recorded frames."""
        if not self.history:
            return {
                "num_frames": 0,
                "avg_fps": 0.0,
                **{f"{name}_ms_mean": 0.0 for name in (*STAGE_NAMES, "total")},
                "total_ms_p95": 0.0,
            }

        out: dict[str, Any] = {"num_frames": len(self.history)}
        for name in (*STAGE_NAMES, "total"):
            vals = np.array([getattr(t, f"{name}_ms") for t in self.history], dtype=np.float64)
            out[f"{name}_ms_mean"] = float(np.mean(vals))
            out[f"{name}_ms_p95"] = float(np.percentile(vals, 95))

        total_mean = out["total_ms_mean"]
        out["avg_fps"] = float(1000.0 / total_mean) if total_mean > 0.0 else 0.0
        return out
