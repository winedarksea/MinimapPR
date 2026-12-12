"""Settings keys of the three-point-node height-constrained solve
(``core/height_constrained_horizontal_solve.py``): defaults, env loading,
validation, flat-config entries and the PATCH allowlist.

``Settings`` (config.py) declares the fields; this module owns their defaults
(``SettingSpec`` pattern). Python ingest and the handoff re-solve read them
from ``Settings`` on every solve; the Rust sidecar gets them in its spawn
environment (``sidecar_height_constrained_environment``), so under the
sidecar a PATCH needs a restart. Off by default: it turns
renders that today stay omni into placed or bearing detections, which moves
the detection gate counts.

The height band is site-frame z (metres relative to the site origin's
altitude), published on every result as an assumption, never as a measurement.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from minimappr.core.height_constrained_horizontal_geometry import HeightConstrainedSolverConfig
from minimappr.core.localization_overhaul_config import sidecar_environment_value, sidecar_environment_variable_name
from minimappr.core.setting_spec import SettingSpec, settings_values_from_environment

DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED = False
# Ground to low canopy above a site origin set at ground level: spans a
# speaker on a stand and most perched or low-flying birds.
DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M = 0.0
DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M = 10.0
# A placed fix's radial 1-sigma must stay under a quarter of max(range, node
# aperture): the E8 range-resolved tolerance is 10 % of range, and a 2.5-sigma
# claim should still fall inside it more often than not.
DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION = 0.25
# The tier scorer's bearing-correct tolerance is 10 deg (TierScoringConfig).
DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG = 10.0

HEIGHT_CONSTRAINED_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "localization_height_constrained_enabled", bool, DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED, True,
        "Three single-mic nodes: solve horizontally on the published source height band instead of"
        " leaving the detection at its node; claim range only when bounded, else bearing or heard.",
    ),
    SettingSpec(
        "localization_height_constrained_source_z_min_m", float,
        DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M, True,
        "Lowest assumed source height, site-frame z (m).",
    ),
    SettingSpec(
        "localization_height_constrained_source_z_max_m", float,
        DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M, True,
        "Highest assumed source height, site-frame z (m); equal to the minimum for a known plane.",
    ),
    SettingSpec(
        "localization_height_constrained_max_radial_std_fraction", float,
        DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION, True,
        "Radial 1-sigma, as a fraction of max(range, node aperture), above which range is not claimed.",
    ),
    SettingSpec(
        "localization_height_constrained_max_bearing_std_deg", float,
        DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG, True,
        "Bearing 1-sigma (deg) above which not even a bearing is claimed (heard only).",
    ),
)
HEIGHT_CONSTRAINED_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in HEIGHT_CONSTRAINED_SETTING_SPECS)
HEIGHT_CONSTRAINED_PATCH_ALLOWLIST: dict[str, type] = {
    spec.key: spec.patch_coercion_type for spec in HEIGHT_CONSTRAINED_SETTING_SPECS if spec.patchable
}


def sidecar_height_constrained_environment(settings) -> dict[str, str]:
    """Spawn env of the sidecar (``height_constrained_solve_config.rs``).

    A partial settings object (test double) takes the spec defaults, as the
    sibling ``sidecar_*_environment`` helpers do.
    """
    return {
        sidecar_environment_variable_name(spec.key): sidecar_environment_value(getattr(settings, spec.key, spec.default))
        for spec in HEIGHT_CONSTRAINED_SETTING_SPECS
    }


def height_constrained_settings_from_env() -> dict[str, Any]:
    return settings_values_from_environment(HEIGHT_CONSTRAINED_SETTING_SPECS)


def height_constrained_solver_config_from_settings(settings) -> HeightConstrainedSolverConfig:
    return HeightConstrainedSolverConfig(
        source_z_min_m=float(settings.localization_height_constrained_source_z_min_m),
        source_z_max_m=float(settings.localization_height_constrained_source_z_max_m),
        max_radial_std_fraction=float(settings.localization_height_constrained_max_radial_std_fraction),
        max_bearing_std_rad=math.radians(float(settings.localization_height_constrained_max_bearing_std_deg)),
        max_range_m=float(settings.localization_far_field_max_range_m),
        bearing_projection_range_m=float(settings.localization_far_field_default_range_m),
    )


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def height_constrained_setting_errors(values) -> list[str]:
    """Errors on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    z_min = values.localization_height_constrained_source_z_min_m
    z_max = values.localization_height_constrained_source_z_max_m
    if not (_is_finite_number(z_min) and _is_finite_number(z_max)):
        errors.append("localization_height_constrained_source_z_min_m/_max_m must be finite")
    elif z_min > z_max:
        errors.append("localization_height_constrained_source_z_min_m must be <= localization_height_constrained_source_z_max_m")
    fraction = values.localization_height_constrained_max_radial_std_fraction
    if not (_is_finite_number(fraction) and fraction > 0.0):
        errors.append("localization_height_constrained_max_radial_std_fraction must be a finite value > 0")
    bearing_deg = values.localization_height_constrained_max_bearing_std_deg
    if not (_is_finite_number(bearing_deg) and 0.0 < bearing_deg <= 180.0):
        errors.append("localization_height_constrained_max_bearing_std_deg must be in (0, 180]")
    return errors


def height_constrained_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in HEIGHT_CONSTRAINED_SETTING_KEYS}


def height_constrained_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in HEIGHT_CONSTRAINED_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in HEIGHT_CONSTRAINED_SETTING_KEYS}
    )
    return height_constrained_setting_errors(merged_view)


__all__ = [
    "DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED",
    "DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG",
    "DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION",
    "DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M",
    "DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M",
    "HEIGHT_CONSTRAINED_PATCH_ALLOWLIST",
    "HEIGHT_CONSTRAINED_SETTING_KEYS",
    "HEIGHT_CONSTRAINED_SETTING_SPECS",
    "height_constrained_flat_config_entries",
    "height_constrained_patch_errors",
    "height_constrained_setting_errors",
    "height_constrained_settings_from_env",
    "height_constrained_solver_config_from_settings",
    "sidecar_height_constrained_environment",
]
