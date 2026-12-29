"""The session's speed of sound, from the bundle's site-wide and per-node temperatures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.core.sound_speed import (
    DEFAULT_HUMIDITY_FRACTION,
    SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS,
    default_environment_sound_speed_mps,
    speed_of_sound_mps,
)


@dataclass(frozen=True, slots=True)
class SessionSoundSpeed:
    speed_mps: float
    std_mps: float
    temperature_was_measured: bool


def _node_temperature_c(node: Mapping[str, Any]) -> float | None:
    """The operator's value for the node, as in the live solves, else the node's own reading."""
    override_c = node.get("temperature_override_c")
    return override_c if override_c is not None else (node.get("environment") or {}).get("temperature_c")


def session_sound_speed(manifest: Mapping[str, Any], config: ClockSolveConfig) -> SessionSoundSpeed:
    """Readings at the nodes, averaged; without any, the site's; without that, a default that is far less certain."""
    site = manifest.get("environment") or {}
    at_nodes = [value for value in map(_node_temperature_c, manifest.get("nodes", [])) if value is not None]
    site_was_measured = site.get("source") != "fallback" and site.get("temperature_c") is not None
    temperature_c = float(np.mean(at_nodes)) if at_nodes else site.get("temperature_c")
    humidity = site.get("humidity_fraction")
    speed = (
        speed_of_sound_mps(temperature_c, DEFAULT_HUMIDITY_FRACTION if humidity is None else humidity)
        if temperature_c is not None
        else default_environment_sound_speed_mps()
    )
    measured = bool(at_nodes) or site_was_measured
    temperature_std_c = config.live_temperature_std_c if measured else config.fallback_temperature_std_c
    return SessionSoundSpeed(speed, temperature_std_c * SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS, measured)
