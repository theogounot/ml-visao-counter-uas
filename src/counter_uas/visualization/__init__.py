"""Tactical HUD renderer and compact demo GIF/showcase figure generators."""

from counter_uas.visualization.demo_generator import (
    create_hud_showcase_figure,
    save_compact_gif,
)
from counter_uas.visualization.hud import (
    THREAT_COLORS_RGB,
    HUDFrameTelemetry,
    HUDTargetOverlay,
    TacticalHUDRenderer,
)

__all__ = [
    "HUDFrameTelemetry",
    "HUDTargetOverlay",
    "THREAT_COLORS_RGB",
    "TacticalHUDRenderer",
    "create_hud_showcase_figure",
    "save_compact_gif",
]
