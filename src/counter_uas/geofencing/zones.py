"""Normalized [0, 1] Shapely geofence zones with pixel scaling and YAML loading."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from shapely.geometry import Point, Polygon

ZoneType = Literal["buffer", "critical"]

DEFAULT_BUFFER_COORDS: tuple[tuple[float, float], ...] = (
    (0.15, 0.15),
    (0.85, 0.15),
    (0.85, 0.85),
    (0.15, 0.85),
)

DEFAULT_CRITICAL_COORDS: tuple[tuple[float, float], ...] = (
    (0.30, 0.30),
    (0.70, 0.30),
    (0.70, 0.70),
    (0.30, 0.70),
)


def _validate_normalized_coords(coords: Sequence[Sequence[float]], name: str) -> list[tuple[float, float]]:
    if len(coords) < 3:
        raise ValueError(f"Geofence polygon '{name}' requires at least 3 vertices, got {len(coords)}.")
    cleaned: list[tuple[float, float]] = []
    for pt in coords:
        if len(pt) != 2:
            raise ValueError(f"Geofence vertex in '{name}' must have 2 coordinates, got {pt}.")
        x = float(pt[0])
        y = float(pt[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Geofence vertex ({x}, {y}) in '{name}' must be normalized in [0, 1]."
            )
        cleaned.append((x, y))
    return cleaned


@dataclass(frozen=True)
class GeofenceZone:
    """Single virtual geofence zone backed by a Shapely polygon in [0, 1] coordinates."""

    name: str
    zone_type: ZoneType
    normalized_coords: tuple[tuple[float, float], ...]
    polygon_norm: Polygon = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validated = _validate_normalized_coords(self.normalized_coords, self.name)
        poly = Polygon(validated)
        if not poly.is_valid or poly.area <= 0.0:
            raise ValueError(f"Geofence polygon '{self.name}' is invalid or degenerate.")
        object.__setattr__(self, "normalized_coords", tuple(validated))
        object.__setattr__(self, "polygon_norm", poly)

    def contains_normalized(self, x: float, y: float) -> bool:
        """Return True if normalized point ``(x, y)`` lies inside or on the zone boundary."""
        return bool(self.polygon_norm.covers(Point(float(x), float(y))))

    def distance_normalized(self, x: float, y: float) -> float:
        """Return Euclidean distance in normalized [0, 1] coordinates (0.0 if inside)."""
        return float(self.polygon_norm.distance(Point(float(x), float(y))))

    def to_pixel_coords(self, width: int, height: int) -> np.ndarray:
        """Scale normalized vertices to ``(N, 2)`` int32 pixel coordinates."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
        pts = np.array(
            [
                [
                    int(np.clip(round(x * (width - 1)), 0, width - 1)),
                    int(np.clip(round(y * (height - 1)), 0, height - 1)),
                ]
                for x, y in self.normalized_coords
            ],
            dtype=np.int32,
        )
        return pts

    def to_pixel_polygon(self, width: int, height: int) -> Polygon:
        """Return a Shapely Polygon scaled to pixel coordinates ``(width, height)``."""
        pts = self.to_pixel_coords(width=width, height=height)
        return Polygon([(float(p[0]), float(p[1])) for p in pts])


class BufferZone(GeofenceZone):
    """Outer warning perimeter (Buffer Zone)."""

    def __init__(
        self,
        normalized_coords: Sequence[Sequence[float]] = DEFAULT_BUFFER_COORDS,
        name: str = "BufferZone",
    ) -> None:
        super().__init__(
            name=name,
            zone_type="buffer",
            normalized_coords=tuple((float(p[0]), float(p[1])) for p in normalized_coords),
        )


class CriticalZone(GeofenceZone):
    """Inner restricted No-Fly Zone (Critical Zone)."""

    def __init__(
        self,
        normalized_coords: Sequence[Sequence[float]] = DEFAULT_CRITICAL_COORDS,
        name: str = "CriticalZone",
    ) -> None:
        super().__init__(
            name=name,
            zone_type="critical",
            normalized_coords=tuple((float(p[0]), float(p[1])) for p in normalized_coords),
        )


@dataclass(frozen=True)
class GeofenceManager:
    """Manages paired BufferZone + CriticalZone polygons and spatial queries."""

    buffer_zone: BufferZone
    critical_zone: CriticalZone

    @classmethod
    def default(cls) -> GeofenceManager:
        """Create default concentric BufferZone and CriticalZone."""
        return cls(buffer_zone=BufferZone(), critical_zone=CriticalZone())

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> GeofenceManager:
        """Build a ``GeofenceManager`` from a pipeline YAML ``geofencing`` section."""
        gf = cfg.get("geofencing", cfg)
        buf_coords = gf.get("buffer_zone", DEFAULT_BUFFER_COORDS)
        crit_coords = gf.get("critical_zone", DEFAULT_CRITICAL_COORDS)
        return cls(
            buffer_zone=BufferZone(buf_coords, name=str(gf.get("buffer_name", "BufferZone"))),
            critical_zone=CriticalZone(
                crit_coords, name=str(gf.get("critical_name", "CriticalZone (No-Fly)"))
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> GeofenceManager:
        """Load geofence polygons from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Geofence YAML not found: {yaml_path}")
        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

    def contains_critical(self, x: float, y: float) -> bool:
        """Check if normalized point ``(x, y)`` is inside the Critical / No-Fly Zone."""
        return self.critical_zone.contains_normalized(x, y)

    def contains_buffer(self, x: float, y: float) -> bool:
        """Check if normalized point ``(x, y)`` is inside the Buffer Zone."""
        return self.buffer_zone.contains_normalized(x, y)

    def distance_to_critical(self, x: float, y: float) -> float:
        """Normalized Euclidean distance from ``(x, y)`` to CriticalZone."""
        return self.critical_zone.distance_normalized(x, y)

    def distance_to_buffer(self, x: float, y: float) -> float:
        """Normalized Euclidean distance from ``(x, y)`` to BufferZone."""
        return self.buffer_zone.distance_normalized(x, y)

    def is_near_geofence(self, x: float, y: float, margin: float = 0.08) -> bool:
        """Return True if point is inside either zone or within ``margin`` normalized units."""
        return (
            self.contains_critical(x, y)
            or self.contains_buffer(x, y)
            or self.distance_to_critical(x, y) <= margin
            or self.distance_to_buffer(x, y) <= margin
        )


def load_geofence_from_yaml(path: str | Path) -> GeofenceManager:
    """Convenience wrapper to load a :class:`GeofenceManager` from YAML."""
    return GeofenceManager.from_yaml(path)
