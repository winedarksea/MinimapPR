"""The ``aerial`` label category (use-case plan 3D).

Drones and aircraft used to share ``vehicle`` with cars and trucks, so a
drone track coasted, went stale and took process noise on a ground-vehicle
schedule. With ``tracking_aerial_category_enabled`` the taxonomy files those
labels under ``aerial`` (``core/taxonomy.py``) and the tracker reads
``track_stale_seconds_aerial`` / ``kalman_process_noise_aerial`` for them.
With the flag off, ``aerial`` resolves like any unlisted category (the base
values), exactly as before.

``TrackingConfig.stale_seconds_for`` / ``process_noise_for`` (config.py) resolve
``aerial`` themselves (same flag, same 0-inherits-base rule). The tracker still
goes through the two functions here because it also accepts duck-typed configs
(injected test configs, ``SimpleNamespace``) that carry the aerial fields but no
per-category resolver; for a real ``TrackingConfig`` both paths agree.
"""

from __future__ import annotations

AERIAL_LABEL_CATEGORY = "aerial"
# Name tokens that filed a label under ``vehicle`` and now file it under
# ``aerial`` (the same two tokens, so no label changes category except these).
AERIAL_LABEL_NAME_TOKENS = ("drone", "aircraft")
# The category aerial labels filed under before the flag (HASS / model vocabularies).
PRE_AERIAL_LABEL_CATEGORY = "vehicle"


def is_aerial_label_name(label: str) -> bool:
    value = (label or "").strip().lower()
    return any(token in value for token in AERIAL_LABEL_NAME_TOKENS)


def _is_aerial_category_in_use(tracking_config: object, label_category: str | None) -> bool:
    return bool(getattr(tracking_config, "tracking_aerial_category_enabled", False)) and (
        (label_category or "").strip().lower() == AERIAL_LABEL_CATEGORY
    )


def stale_seconds_for_category(tracking_config: object, label_category: str) -> float:
    """Stale window for *label_category*; a 0 aerial override inherits the base window."""
    if _is_aerial_category_in_use(tracking_config, label_category):
        override = float(getattr(tracking_config, "track_stale_seconds_aerial"))
        return override if override > 0.0 else float(tracking_config.track_stale_seconds)
    resolver = getattr(tracking_config, "stale_seconds_for", None)
    if callable(resolver):
        return float(resolver(label_category))
    return float(tracking_config.track_stale_seconds)


def process_noise_for_category(tracking_config: object, label_category: str) -> float | None:
    """Kalman ``q`` for *label_category*; ``None`` when the config has no
    per-category resolver (injected test configs keep the filter default)."""
    if _is_aerial_category_in_use(tracking_config, label_category):
        override = float(getattr(tracking_config, "kalman_process_noise_aerial"))
        return override if override > 0.0 else float(tracking_config.kalman_process_noise)
    resolver = getattr(tracking_config, "process_noise_for", None)
    if callable(resolver):
        return float(resolver(label_category))
    return None


def hass_detection_classes_with_aerial(
    detection_classes: tuple[str, ...], *, aerial_category_enabled: bool
) -> tuple[str, ...]:
    """HASS detection classes, with ``aerial`` added wherever ``vehicle`` is listed
    while the flag is on: drones leave the ``vehicle`` sensor, so they get their own
    rather than silently vanishing from Home Assistant."""
    normalised_classes = {str(name).strip().lower() for name in detection_classes}
    if (
        not aerial_category_enabled
        or PRE_AERIAL_LABEL_CATEGORY not in normalised_classes
        or AERIAL_LABEL_CATEGORY in normalised_classes
    ):
        return tuple(detection_classes)
    return (*detection_classes, AERIAL_LABEL_CATEGORY)
