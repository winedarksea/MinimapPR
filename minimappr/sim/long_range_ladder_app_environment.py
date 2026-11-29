"""App environment of the long-range ladder replays.

The replay bridge's base environment is tuned for small test scenes (a trigger
that fires on any signal, no cooldown, a 5 cm SRP grid, a 300-3500 Hz
localization band, ...). A baseline of what a deployment does at long range
must run the shipped behaviour instead, so every behavioural key that base
environment overrides is put back to the value ``Settings.from_env()`` gives
when that key is unset. Infrastructure keys (storage mode, journal budgets,
classifier command) stay as the bridge sets them. The app is told the scene's
air (temperature, humidity) as an operator would configure it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from enum import Enum

from minimappr.config import Settings
from minimappr.sim.replay_app_environment import without_persisted_config_overrides
from minimappr.sim.fixture_audio_scenarios import SIM_ENVIRONMENT

# Env var -> Settings attribute, for each behavioural key the bridge base environment overrides.
PRODUCTION_DEFAULT_SETTING_BY_ENVIRONMENT_VARIABLE: dict[str, str] = {
    "MINIMAPPR_TRIGGER_RMS": "trigger_rms",
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "trigger_cooldown_seconds",
    "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS": "localization_window_seconds",
    "MINIMAPPR_LOCALIZATION_ALGORITHM": "localization_algorithm",
    "MINIMAPPR_LOCALIZATION_STRATEGY": "localization_strategy",
    "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ": "localization_band_min_hz",
    "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ": "localization_band_max_hz",
    "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M": "localization_srp_grid_resolution_m",
    "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M": "localization_search_padding_m",
    "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE": "classification_audio_source",
    "MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED": "birdnet_chunked_dispatch_enabled",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS": "reporting_window_seconds",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "classification_window_seconds",
    "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS": "max_sensor_buffer_seconds",
    # The bridge pins one fusion worker; production runs `fusion_worker_count` (2).
    "MINIMAPPR_FUSION_WORKER_COUNT": "fusion_worker_count",
}
# Room for every detection of a ladder bundle in one listing (observability only).
DETECTIONS_LISTING_ENVIRONMENT = {"MINIMAPPR_COP_DETECTIONS_MAX_ITEMS": "1000"}


@contextmanager
def _without_environment_variables(names: list[str]) -> Iterator[None]:
    saved = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _environment_text(value: object) -> str:
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


def production_default_environment() -> dict[str, str]:
    with _without_environment_variables(list(PRODUCTION_DEFAULT_SETTING_BY_ENVIRONMENT_VARIABLE)):
        with without_persisted_config_overrides():
            settings = Settings.from_env()
    return {
        name: _environment_text(getattr(settings, attribute))
        for name, attribute in PRODUCTION_DEFAULT_SETTING_BY_ENVIRONMENT_VARIABLE.items()
    }


def ladder_app_environment(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Shipped behaviour + the scene's air + listing room, then the caller's overrides (e.g. a candidate flag)."""
    return {
        **production_default_environment(),
        "MINIMAPPR_DEFAULT_TEMPERATURE_C": repr(float(SIM_ENVIRONMENT["temperature_c"])),
        "MINIMAPPR_DEFAULT_HUMIDITY": repr(float(SIM_ENVIRONMENT["humidity_fraction"])),
        **DETECTIONS_LISTING_ENVIRONMENT,
        **dict(overrides or {}),
    }
