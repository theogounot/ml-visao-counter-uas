"""Asynchronous-safe JSONL + SQLite IncidentLogger with 4x zoomed crops & snapshots."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class IncidentRecord:
    """Structured incident record emitted by the Counter-UAS telemetry layer."""

    incident_id: str
    timestamp: str
    frame_idx: int
    track_id: int
    cls: str
    confidence: float
    p_drone_temporal: float
    k_loops: int
    p_intrusion: float
    tti_sec: float | None
    threat_level: str
    trajectory_json: str
    fps: float
    latency_ms: float
    crop_path: str | None = None
    snapshot_path: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return {
            "incident_id": self.incident_id,
            "timestamp": self.timestamp,
            "frame_idx": self.frame_idx,
            "track_id": self.track_id,
            "cls": self.cls,
            "confidence": self.confidence,
            "p_drone_temporal": self.p_drone_temporal,
            "k_loops": self.k_loops,
            "p_intrusion": self.p_intrusion,
            "tti_sec": self.tti_sec,
            "threat_level": self.threat_level,
            "trajectory_json": self.trajectory_json,
            "fps": self.fps,
            "latency_ms": self.latency_ms,
            "crop_path": self.crop_path,
            "snapshot_path": self.snapshot_path,
            "reason": self.reason,
        }


def save_zoomed_crop(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | np.ndarray,
    output_path: str | Path,
    *,
    zoom_factor: int = 4,
    min_crop_size: int = 32,
    pad_ratio: float = 0.35,
) -> Path:
    """Extract a padded target crop from an RGB image, zoom by ``zoom_factor``, and save PNG."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_h, img_w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    half_w = max(min_crop_size * 0.5, bw * (0.5 + pad_ratio))
    half_h = max(min_crop_size * 0.5, bh * (0.5 + pad_ratio))

    cx1 = int(np.clip(np.floor(cx - half_w), 0, max(0, img_w - 1)))
    cy1 = int(np.clip(np.floor(cy - half_h), 0, max(0, img_h - 1)))
    cx2 = int(np.clip(np.ceil(cx + half_w), cx1 + 1, img_w))
    cy2 = int(np.clip(np.ceil(cy + half_h), cy1 + 1, img_h))

    crop = image_rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = image_rgb

    zoom = max(1, int(zoom_factor))
    target_w = max(1, crop.shape[1] * zoom)
    target_h = max(1, crop.shape[0] * zoom)
    zoomed = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(zoomed, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)
    return out_path


class IncidentLogger:
    """Writes Counter-UAS telemetry to JSONL, SQLite, 4x target crops, and snapshots."""

    def __init__(
        self,
        output_dir: str | Path = "incidents",
        *,
        save_jsonl: bool = True,
        save_sqlite: bool = True,
        save_crops: bool = True,
        crop_zoom: int = 4,
        snapshot_cooldown_frames: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_jsonl = bool(save_jsonl)
        self.save_sqlite = bool(save_sqlite)
        self.save_crops = bool(save_crops)
        self.crop_zoom = max(1, int(crop_zoom))
        self.snapshot_cooldown_frames = max(1, int(snapshot_cooldown_frames))

        self.jsonl_path = self.output_dir / "incidents.jsonl"
        self.sqlite_path = self.output_dir / "incidents.db"
        self.crops_dir = self.output_dir / "crops"
        self.snapshots_dir = self.output_dir / "snapshots"

        if self.save_crops:
            self.crops_dir.mkdir(parents=True, exist_ok=True)
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._last_snapshot_frame: dict[int, int] = {}
        self._conn: sqlite3.Connection | None = None
        if self.save_sqlite:
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        self._conn = sqlite3.connect(str(self.sqlite_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                frame_idx INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                cls TEXT NOT NULL,
                confidence REAL NOT NULL,
                p_drone_temporal REAL NOT NULL,
                k_loops INTEGER NOT NULL,
                p_intrusion REAL NOT NULL,
                tti_sec REAL,
                threat_level TEXT NOT NULL,
                trajectory_json TEXT NOT NULL,
                fps REAL NOT NULL,
                latency_ms REAL NOT NULL,
                crop_path TEXT,
                snapshot_path TEXT,
                reason TEXT
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incidents_track_threat "
            "ON incidents (track_id, threat_level)"
        )
        self._conn.commit()

    def __enter__(self) -> IncidentLogger:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close open SQLite connections cleanly."""
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def log_event(
        self,
        *,
        frame_idx: int,
        track_id: int,
        cls: str,
        confidence: float,
        p_drone_temporal: float,
        k_loops: int,
        p_intrusion: float,
        tti_sec: float | None,
        threat_level: str,
        trajectory: list[Any] | np.ndarray | dict[str, Any],
        fps: float,
        latency_ms: float,
        frame_rgb: np.ndarray | None = None,
        annotated_rgb: np.ndarray | None = None,
        bbox_xyxy: tuple[float, float, float, float] | np.ndarray | None = None,
        reason: str = "",
        timestamp: str | None = None,
    ) -> IncidentRecord:
        """Record an incident to JSONL/SQLite and save 4x crop + snapshot for WARNING/CRITICAL."""
        incident_id = uuid.uuid4().hex[:12]
        ts = timestamp or datetime.now(UTC).isoformat()

        if isinstance(trajectory, np.ndarray):
            traj_payload: Any = trajectory.tolist()
        else:
            traj_payload = trajectory
        traj_json = json.dumps(traj_payload)

        crop_path_str: str | None = None
        snapshot_path_str: str | None = None
        is_alert = str(threat_level).upper() in {"WARNING", "CRITICAL"}

        if self.save_crops and is_alert:
            last_snap = self._last_snapshot_frame.get(int(track_id), -10**9)
            if (int(frame_idx) - last_snap) >= self.snapshot_cooldown_frames:
                self._last_snapshot_frame[int(track_id)] = int(frame_idx)
                stem = f"f{int(frame_idx):06d}_t{int(track_id)}_{str(threat_level).lower()}"

                if frame_rgb is not None and bbox_xyxy is not None:
                    crop_file = self.crops_dir / f"{stem}_{incident_id}.png"
                    save_zoomed_crop(
                        frame_rgb,
                        bbox_xyxy,
                        crop_file,
                        zoom_factor=self.crop_zoom,
                    )
                    crop_path_str = str(crop_file)

                snap_src = annotated_rgb if annotated_rgb is not None else frame_rgb
                if snap_src is not None:
                    snap_file = self.snapshots_dir / f"{stem}_{incident_id}.png"
                    cv2.imwrite(str(snap_file), cv2.cvtColor(snap_src, cv2.COLOR_RGB2BGR))
                    snapshot_path_str = str(snap_file)

        record = IncidentRecord(
            incident_id=incident_id,
            timestamp=ts,
            frame_idx=int(frame_idx),
            track_id=int(track_id),
            cls=str(cls),
            confidence=float(confidence),
            p_drone_temporal=float(p_drone_temporal),
            k_loops=int(k_loops),
            p_intrusion=float(p_intrusion),
            tti_sec=float(tti_sec) if tti_sec is not None else None,
            threat_level=str(threat_level).upper(),
            trajectory_json=traj_json,
            fps=float(fps),
            latency_ms=float(latency_ms),
            crop_path=crop_path_str,
            snapshot_path=snapshot_path_str,
            reason=reason,
        )

        if self.save_jsonl:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_dict()) + "\n")

        if self.save_sqlite and self._conn is not None:
            self._conn.execute(
                """
                INSERT INTO incidents (
                    incident_id, timestamp, frame_idx, track_id, cls, confidence,
                    p_drone_temporal, k_loops, p_intrusion, tti_sec, threat_level,
                    trajectory_json, fps, latency_ms, crop_path, snapshot_path, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.incident_id,
                    record.timestamp,
                    record.frame_idx,
                    record.track_id,
                    record.cls,
                    record.confidence,
                    record.p_drone_temporal,
                    record.k_loops,
                    record.p_intrusion,
                    record.tti_sec,
                    record.threat_level,
                    record.trajectory_json,
                    record.fps,
                    record.latency_ms,
                    record.crop_path,
                    record.snapshot_path,
                    record.reason,
                ),
            )
            self._conn.commit()

        return record

    def read_jsonl(self) -> list[dict[str, Any]]:
        """Read all logged incident records from the JSONL file."""
        if not self.jsonl_path.exists():
            return []
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def query_sqlite(self, threat_level: str | None = None) -> list[dict[str, Any]]:
        """Query logged incidents from SQLite, optionally filtering by threat level."""
        if not self.save_sqlite or self._conn is None:
            return []
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        if threat_level is not None:
            rows = cur.execute(
                "SELECT * FROM incidents WHERE threat_level = ? ORDER BY frame_idx ASC",
                (threat_level.upper(),),
            ).fetchall()
        else:
            rows = cur.execute("SELECT * FROM incidents ORDER BY frame_idx ASC").fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        """Return counts per threat level and artifact counts."""
        records = self.read_jsonl()
        counts: dict[str, int] = {"INFO": 0, "MONITORING": 0, "WARNING": 0, "CRITICAL": 0}
        crops = 0
        snapshots = 0
        for rec in records:
            lvl = str(rec.get("threat_level", "")).upper()
            counts[lvl] = counts.get(lvl, 0) + 1
            if rec.get("crop_path"):
                crops += 1
            if rec.get("snapshot_path"):
                snapshots += 1
        return {
            "total_records": len(records),
            "counts_by_threat": counts,
            "crops_saved": crops,
            "snapshots_saved": snapshots,
        }
