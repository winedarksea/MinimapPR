"""Settings keys added by the Wave 2 integration (faint and continuous
detection, plans 2E/2F): defaults, validation, the flat-config entries, the
sidecar env handoff and the config projections their consumers take.

``Settings`` (config.py) declares the fields; this module owns their default
values and validation so config.py carries no new operational constants.

- ``omni_scan_noise_floor_relative_enabled`` / ``omni_scan_relative_db``:
  the omni scanner's gate relative to each node's tracked sub-band floor
  (``core/omni_scan_noise_floor_gate.py``), OR'd with ``omni_scan_min_rms``.
- ``multi_node_bearing_*`` timing: the propagation-scaled corroboration
  window and emission-time alignment (``core/bearing_fusion_timing.py``).
- ``dsp_stream_inactivity_evict_seconds``: after this long unheard a node's
  trigger state resets; the sidecar reads the same env var for its stale purge.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from minimappr.core.bearing_fusion_timing import BearingFusionTimingConfig
from minimappr.core.omni_scan_noise_floor_gate import OmniScanNoiseFloorGateConfig

_DEFAULT_BEARING_TIMING = BearingFusionTimingConfig()
_DEFAULT_OMNI_SCAN_GATE = OmniScanNoiseFloorGateConfig()

# On (wave 4 replay): omni recall 0/26 -> 15-20/26 (the scan-window containment
# ceiling) on quiet and rain; 30 min rain noise-only: 22 gate passes/h, all
# classified 'unknown' at 0.0 by the real omni chain (no false detections).
DEFAULT_OMNI_SCAN_NOISE_FLOOR_RELATIVE_ENABLED = True
DEFAULT_OMNI_SCAN_RELATIVE_DB = _DEFAULT_OMNI_SCAN_GATE.relative_db
DEFAULT_MULTI_NODE_BEARING_PROPAGATION_MARGIN_SECONDS = _DEFAULT_BEARING_TIMING.propagation_margin_seconds
DEFAULT_MULTI_NODE_BEARING_MAXIMUM_PROPAGATION_WINDOW_SECONDS = (
    _DEFAULT_BEARING_TIMING.maximum_propagation_window_seconds
)
DEFAULT_MULTI_NODE_BEARING_ASSUMED_SOURCE_SPEED_STD_MPS = _DEFAULT_BEARING_TIMING.assumed_source_speed_std_mps
DEFAULT_MULTI_NODE_BEARING_MAXIMUM_EMISSION_SPREAD_SECONDS = _DEFAULT_BEARING_TIMING.maximum_emission_spread_seconds
# The sidecar's `--dsp-stream-inactivity-evict-seconds` default.
DEFAULT_DSP_STREAM_INACTIVITY_EVICT_SECONDS = 3600

FAINT_CONTINUOUS_DETECTION_SETTING_DEFAULTS: dict[str, object] = {
    "omni_scan_noise_floor_relative_enabled": DEFAULT_OMNI_SCAN_NOISE_FLOOR_RELATIVE_ENABLED,
    "omni_scan_relative_db": DEFAULT_OMNI_SCAN_RELATIVE_DB,
    "multi_node_bearing_propagation_margin_seconds": DEFAULT_MULTI_NODE_BEARING_PROPAGATION_MARGIN_SECONDS,
    "multi_node_bearing_maximum_propagation_window_seconds": (
        DEFAULT_MULTI_NODE_BEARING_MAXIMUM_PROPAGATION_WINDOW_SECONDS
    ),
    "multi_node_bearing_assumed_source_speed_std_mps": DEFAULT_MULTI_NODE_BEARING_ASSUMED_SOURCE_SPEED_STD_MPS,
    "multi_node_bearing_maximum_emission_spread_seconds": DEFAULT_MULTI_NODE_BEARING_MAXIMUM_EMISSION_SPREAD_SECONDS,
    "dsp_stream_inactivity_evict_seconds": DEFAULT_DSP_STREAM_INACTIVITY_EVICT_SECONDS,
}
FAINT_CONTINUOUS_DETECTION_SETTING_KEYS: tuple[str, ...] = tuple(FAINT_CONTINUOUS_DETECTION_SETTING_DEFAULTS)
# Read by the sidecar at spawn (the others are Python-only).
SIDECAR_FORWARDED_FAINT_CONTINUOUS_DETECTION_SETTING_KEYS: tuple[str, ...] = ("dsp_stream_inactivity_evict_seconds",)


def omni_scan_noise_floor_gate_config_from_settings(settings) -> OmniScanNoiseFloorGateConfig:
    return OmniScanNoiseFloorGateConfig(
        enabled=bool(settings.omni_scan_noise_floor_relative_enabled),
        relative_db=float(settings.omni_scan_relative_db),
    )


def bearing_fusion_timing_config_from_settings(settings) -> BearingFusionTimingConfig:
    return BearingFusionTimingConfig(
        propagation_margin_seconds=float(settings.multi_node_bearing_propagation_margin_seconds),
        maximum_propagation_window_seconds=float(settings.multi_node_bearing_maximum_propagation_window_seconds),
        assumed_source_speed_std_mps=float(settings.multi_node_bearing_assumed_source_speed_std_mps),
        maximum_emission_spread_seconds=float(settings.multi_node_bearing_maximum_emission_spread_seconds),
    )


def faint_continuous_detection_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {setting_key: getattr(settings, setting_key) for setting_key in FAINT_CONTINUOUS_DETECTION_SETTING_KEYS}


def sidecar_faint_continuous_detection_environment(settings) -> dict[str, str]:
    """Env handoff for the sidecar-read keys (a test double falls back to the defaults)."""
    environment: dict[str, str] = {}
    for setting_key in SIDECAR_FORWARDED_FAINT_CONTINUOUS_DETECTION_SETTING_KEYS:
        value = getattr(settings, setting_key, None)
        if value is None:
            value = FAINT_CONTINUOUS_DETECTION_SETTING_DEFAULTS[setting_key]
        environment[f"MINIMAPPR_{setting_key.upper()}"] = str(int(value))
    return environment


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def faint_continuous_detection_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    for setting_key in (
        "omni_scan_relative_db",
        "multi_node_bearing_maximum_propagation_window_seconds",
        "multi_node_bearing_maximum_emission_spread_seconds",
    ):
        value = getattr(settings, setting_key)
        if not (_is_finite_number(value) and value > 0.0):
            errors.append(f"{setting_key} must be a finite value > 0")
    for setting_key in (
        "multi_node_bearing_propagation_margin_seconds",
        "multi_node_bearing_assumed_source_speed_std_mps",
    ):
        value = getattr(settings, setting_key)
        if not (_is_finite_number(value) and value >= 0.0):
            errors.append(f"{setting_key} must be a finite value >= 0")
    inactivity_seconds = settings.dsp_stream_inactivity_evict_seconds
    if isinstance(inactivity_seconds, bool) or not isinstance(inactivity_seconds, int) or inactivity_seconds < 1:
        errors.append("dsp_stream_inactivity_evict_seconds must be an integer >= 1")
    return errors


def faint_continuous_detection_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validation on the PATCH-merged view, so a persisted override can never fail the next startup."""
    if not any(key in coerced for key in FAINT_CONTINUOUS_DETECTION_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in FAINT_CONTINUOUS_DETECTION_SETTING_KEYS}
    )
    return faint_continuous_detection_setting_errors(merged_view)
