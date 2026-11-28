"""Settings keys added by the use-case plan contract 0B: fast-target (drone)
tracking and live track publishing. Defaults, validation and the flat-config
entries live here so config.py carries no new operational constants.

Every default leaves today's behaviour unchanged; the behaviour itself lands in
Wave 3 (3A live publisher, 3D velocity initialisation / aerial category /
speed-aware gate):

- ``tracking_two_point_velocity_initialization_enabled``: seed a new track's
  velocity from its first two fixes instead of zero.
- ``tracking_aerial_category_enabled``: route aircraft/drone labels to their own
  ``aerial`` category instead of sharing ``vehicle``.
- ``track_stale_seconds_aerial`` / ``kalman_process_noise_aerial``: that
  category's stale window and Kalman ``q``. Defaults equal the ``vehicle``
  values, so enabling the category alone changes nothing until tuned.
- ``tracking_speed_aware_association_gate_enabled`` / ``_scale``: widen the
  association gate by ``scale * |velocity| * dt`` so a fast target's next fix
  is not gated out of its own track.
- ``live_track_publishing_enabled``: emit ``track_update`` / ``track_removed``
  live events at solve rate (shapes: ``api/live_track_event_shapes.py``).
- ``live_track_provisional_tracks_visible_enabled``: publish tracks that are
  not yet classified, flagged ``provisional``.
- ``tracking_two_point_velocity_initialization_max_birth_speed_mps`` /
  ``_max_pairing_seconds``: the birth-pairing bounds of the two-point
  initialisation (``core/track_velocity_initialisation.py``).
- ``live_track_publish_min_interval_seconds`` / ``live_track_stale_after_seconds``
  / ``live_track_removal_sweep_interval_seconds`` /
  ``live_track_publish_queue_max_items``: publisher tuning
  (``core/live_track_publisher.py``).

Tracking runs in Python on both ingest paths, so nothing is forwarded to the
Rust sidecar.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

DEFAULT_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED = False
DEFAULT_TRACKING_AERIAL_CATEGORY_ENABLED = False
# Equal to the vehicle defaults (config.py) because drones share that category today.
DEFAULT_TRACK_STALE_SECONDS_AERIAL = 60.0
DEFAULT_KALMAN_PROCESS_NOISE_AERIAL = 4.0
DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED = False
# 1.0 = widen by exactly the distance the track's velocity covers in dt.
DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE = 1.0
DEFAULT_LIVE_TRACK_PUBLISHING_ENABLED = False
DEFAULT_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED = False
# 30 m/s (108 km/h) covers survey / sport multirotors with margin over the
# 25 m/s gate scene. It is also the price: two unclassified sources closer than
# association_distance + speed * dt (32 m at 0.8 s) can pair, so it is kept no
# higher than needed (E6 birds 40 m apart must stay apart).
DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS = 30.0
# Covers one missed 0.8 s solve.
DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS = 2.0
# Per-track publish floor. Cadence solves arrive every 0.5 s and event solves can
# burst faster; 0.25 s keeps every cadence solve while capping a burst at 4/s.
DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS = 0.25
# Equal to the vehicle/aerial ``track_stale_seconds``: past it the tracker would
# only coast the track, so the live map stops showing it.
DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS = 60.0
# How often published tracks are checked for drop/reap/stale while no solve arrives.
DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS = 1.0
# Pending broadcasts; past this the oldest is dropped (a stalled hub must not grow memory).
DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS = 256

# Keys projected into TrackingConfig (the TrackManager's snapshot).
FAST_TARGET_TRACKING_CONFIG_DEFAULTS: dict[str, object] = {
    "tracking_two_point_velocity_initialization_enabled": DEFAULT_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED,
    "tracking_aerial_category_enabled": DEFAULT_TRACKING_AERIAL_CATEGORY_ENABLED,
    "track_stale_seconds_aerial": DEFAULT_TRACK_STALE_SECONDS_AERIAL,
    "kalman_process_noise_aerial": DEFAULT_KALMAN_PROCESS_NOISE_AERIAL,
    "tracking_speed_aware_association_gate_enabled": DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED,
    "tracking_speed_aware_association_gate_scale": DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE,
    "tracking_two_point_velocity_initialization_max_birth_speed_mps": (
        DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS
    ),
    "tracking_two_point_velocity_initialization_max_pairing_seconds": (
        DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS
    ),
}
LIVE_TRACK_PUBLISHING_DEFAULTS: dict[str, object] = {
    "live_track_publishing_enabled": DEFAULT_LIVE_TRACK_PUBLISHING_ENABLED,
    "live_track_provisional_tracks_visible_enabled": DEFAULT_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED,
    "live_track_publish_min_interval_seconds": DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS,
    "live_track_stale_after_seconds": DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS,
    "live_track_removal_sweep_interval_seconds": DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS,
    "live_track_publish_queue_max_items": DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS,
}
FAST_TARGET_TRACKING_SETTING_DEFAULTS: dict[str, object] = {
    **FAST_TARGET_TRACKING_CONFIG_DEFAULTS,
    **LIVE_TRACK_PUBLISHING_DEFAULTS,
}
FAST_TARGET_TRACKING_SETTING_KEYS: tuple[str, ...] = tuple(FAST_TARGET_TRACKING_SETTING_DEFAULTS)
FAST_TARGET_TRACKING_CONFIG_KEYS: tuple[str, ...] = tuple(FAST_TARGET_TRACKING_CONFIG_DEFAULTS)

# Settings value type per key, for the PATCH allowlist / overrides file.
FAST_TARGET_TRACKING_SETTING_TYPES: dict[str, type] = {
    key: type(default) for key, default in FAST_TARGET_TRACKING_SETTING_DEFAULTS.items()
}


def fast_target_tracking_config_kwargs(settings) -> dict[str, object]:
    """``TrackingConfig`` constructor kwargs for the tracking half of the keys."""
    return {key: getattr(settings, key) for key in FAST_TARGET_TRACKING_CONFIG_KEYS}


def fast_target_tracking_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in FAST_TARGET_TRACKING_SETTING_KEYS}


def _is_finite_at_least(value: object, lower_bound: float, *, inclusive: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return value >= lower_bound if inclusive else value > lower_bound


def fast_target_tracking_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    # 0.0 inherits the base value, matching the other per-category overrides.
    for key in ("track_stale_seconds_aerial", "kalman_process_noise_aerial"):
        if not _is_finite_at_least(getattr(settings, key), 0.0, inclusive=True):
            errors.append(f"{key}: must be a finite value >= 0")
    for key in (
        "tracking_speed_aware_association_gate_scale",
        "tracking_two_point_velocity_initialization_max_birth_speed_mps",
        "tracking_two_point_velocity_initialization_max_pairing_seconds",
        "live_track_stale_after_seconds",
        "live_track_removal_sweep_interval_seconds",
    ):
        if not _is_finite_at_least(getattr(settings, key), 0.0, inclusive=False):
            errors.append(f"{key}: must be a finite value > 0")
    if not _is_finite_at_least(settings.live_track_publish_min_interval_seconds, 0.0, inclusive=True):
        errors.append("live_track_publish_min_interval_seconds: must be a finite value >= 0")
    queue_max_items = settings.live_track_publish_queue_max_items
    if isinstance(queue_max_items, bool) or not isinstance(queue_max_items, int) or queue_max_items < 1:
        errors.append("live_track_publish_queue_max_items: must be an integer >= 1")
    return errors


def fast_target_tracking_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in FAST_TARGET_TRACKING_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in FAST_TARGET_TRACKING_SETTING_KEYS}
    )
    return fast_target_tracking_setting_errors(merged_view)
