"""App environment for the bird chorus gate: the pipeline as shipped.

The replay bridge's base environment (``replay_app_environment``) is tuned
for plumbing tests: a trigger that fires on any signal, no cooldown, 1 s
reporting buckets, a 20 ms SRP window on a fine grid. A use-case gate must
measure what a deployment runs, so this module puts the shipped
``Settings.from_env()`` default back for each of those keys. The defaults are
read from ``Settings`` itself (with the names unset), never copied here, so a
changed default changes the gate with it.

Backend plumbing the bridge needs (journal/spool storage, sidecar budgets,
direct-vs-sidecar switch) is left as the bridge sets it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from enum import Enum

from minimappr.config import Settings
from minimappr.sim.replay_app_environment import without_persisted_config_overrides

ENVIRONMENT_VARIABLE_PREFIX = "MINIMAPPR_"

# Keys the bridge base environment pins to bench values (see module docstring).
BENCH_TUNED_ENVIRONMENT_VARIABLES: tuple[str, ...] = (
    "MINIMAPPR_TRIGGER_RMS",
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS",
    "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS",
    "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS",
    "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ",
    "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ",
    "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M",
    "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M",
    "MINIMAPPR_LOCALIZATION_ALGORITHM",
    "MINIMAPPR_LOCALIZATION_STRATEGY",
    "MINIMAPPR_FUSION_WORKER_COUNT",
    "MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED",
    "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE",
)


def settings_field_for_environment_variable(name: str) -> str:
    if not name.startswith(ENVIRONMENT_VARIABLE_PREFIX):
        raise ValueError(f"{name} is not a MINIMAPPR_ environment variable")
    return name[len(ENVIRONMENT_VARIABLE_PREFIX):].lower()


def environment_value_text(value: object) -> str:
    """A Settings value spelled the way ``Settings.from_env`` parses it back."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (int, str)):
        return str(value)
    raise TypeError(f"no environment spelling for {type(value).__name__} value {value!r}")


def shipped_default_environment(names: Iterable[str] = BENCH_TUNED_ENVIRONMENT_VARIABLES) -> dict[str, str]:
    """``Settings.from_env()`` defaults for ``names``, read with those names unset."""
    names = tuple(names)
    present = {name: os.environ[name] for name in names if name in os.environ}
    for name in present:
        del os.environ[name]
    try:
        with without_persisted_config_overrides():
            settings = Settings.from_env()
    finally:
        os.environ.update(present)
    return {name: environment_value_text(getattr(settings, settings_field_for_environment_variable(name))) for name in names}


def bird_chorus_app_environment(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Shipped defaults for the bench-tuned keys, then ``overrides`` (e.g. Wave 1 flags under test)."""
    environment = shipped_default_environment()
    environment.update(overrides or {})
    return environment
