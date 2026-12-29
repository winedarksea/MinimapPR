"""Air conditions a calibration bundle keeps, site-wide and per node.

Only measurements young enough for the live solves are recorded; the
timestamp says when each was taken.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from minimappr.core.environment import LiveEnvironmentProvider, StaticEnvironmentProvider
from minimappr.core.sound_speed import speed_of_sound_mps


def site_environment_manifest_fields(
    environment_provider: LiveEnvironmentProvider | StaticEnvironmentProvider,
) -> dict[str, Any]:
    conditions = environment_provider.get_conditions(location_m=None)
    # Asked for separately: the sensor with the newest temperature need not measure wind.
    wind = environment_provider.latest_wind_sample()
    return {
        "temperature_c": float(conditions.temperature_c),
        "humidity_fraction": float(conditions.humidity_fraction),
        "speed_of_sound_mps": speed_of_sound_mps(
            temperature_c=conditions.temperature_c,
            humidity_fraction=conditions.humidity_fraction,
        ),
        "source": "live" if conditions.metadata.get("source") == "live" else "fallback",
        "wind_speed_mps": None if wind is None else wind.wind_speed_mps,
        "wind_dir_deg": None if wind is None else wind.wind_dir_deg,
        "wind_node_id": None if wind is None else wind.node_id,
        "wind_timestamp_ns": None if wind is None else wind.timestamp_ns,
    }


def node_environment_manifest_fields(
    node_id: str,
    node_row: Mapping[str, Any] | None,
    environment_provider: LiveEnvironmentProvider | StaticEnvironmentProvider,
) -> dict[str, Any]:
    sample = environment_provider.latest_node_sample(node_id)
    overrides = (node_row or {}).get("overrides") or {}
    return {
        "environment": None
        if sample is None
        else {
            "temperature_c": sample.temperature_c,
            "humidity_fraction": sample.humidity_fraction,
            "timestamp_ns": sample.timestamp_ns,
        },
        # Replaces the site temperature in solves whose sensors all carry one.
        "temperature_override_c": overrides.get("temperature_c"),
    }
