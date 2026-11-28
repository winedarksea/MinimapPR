"""The ``aerial`` label category (use-case plan 3D).

Drones and aircraft used to share ``vehicle`` with cars and trucks, so a
drone track coasted, went stale and took process noise on a ground-vehicle
schedule. With ``tracking_aerial_category_enabled`` the taxonomy files those
labels under ``aerial`` (``core/taxonomy.py``) and the tracker reads
``track_stale_seconds_aerial`` / ``kalman_process_noise_aerial`` for them.
With the flag off, ``aerial`` resolves like any unlisted category (the base
values), exactly as before.

``TrackingConfig.stale_seconds_for`` / ``process_noise_for`` (config.py) do not
know ``aerial`` yet; the tracker resolves per-category values through the two
functions here, which handle ``aerial`` and delegate everything else.
"""

from __future__ import annotations

AERIAL_LABEL_CATEGORY = "aerial"
# Name tokens that filed a label under ``vehicle`` and now file it under
# ``aerial`` (the same two tokens, so no label changes category except these).
AERIAL_LABEL_NAME_TOKENS = ("drone", "aircraft")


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
