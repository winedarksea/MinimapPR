"""Wire shapes for the live ``track_update`` / ``track_removed`` websocket events.

The frontend's ``LiveEvent`` (``minimappr-frontend/src/state.rs``) is
``#[serde(tag = "type", rename_all = "snake_case")]`` with newtype variants, so
a variant's struct is deserialized from the *same* JSON object as the tag:
fields must sit flat at the top level next to ``"type"``. The older
``{"type": "track_updated", "track": {...}}`` shape matches no variant and falls
through to ``LiveEvent::Unknown``. It is still emitted by the split-mode DB poll
in ``main.py`` (only when the live relay is off) and by BLE tracking
(``core/ble_tracking.py``); those updates reach the map on the REST poll only.

``Track`` (``state/models.rs``) declares serde aliases (``track_id``/``id``,
``last_update_ns``/``last_seen_ns``, ``sensor_count``/``update_count``). serde
rejects an object carrying both a field and its alias as a duplicate field, so
these builders emit only the canonical names.

``track_removed`` deserializes into the frontend's ``LiveEvent::TrackRemoved``
(plan 3C).

Pinned by ``tests/test_live_track_event_shape.py`` against the Rust sources.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Mapping

from minimappr.models import TrackState

TRACK_UPDATE_EVENT_TYPE = "track_update"
TRACK_REMOVED_EVENT_TYPE = "track_removed"
# Taxonomy's sentinel for "no category yet"; published as null so the map can
# style an unclassified track without string-matching a sentinel.
_UNCLASSIFIED_LABEL_CATEGORY = "unknown"


class TrackRemovalReason(str, Enum):
    # A track that should never have been shown (e.g. a provisional track whose
    # label resolved to a category that is not tracked, or ambient-only audio).
    RETRACTED = "retracted"
    # The tracker dropped it (stale past the drop multiplier).
    DROPPED = "dropped"
    # No update within the stale window; the publisher stops sending it.
    STALE = "stale"


def _published_label_category(label_category: str | None) -> str | None:
    normalized = (label_category or "").strip().lower()
    if not normalized or normalized == _UNCLASSIFIED_LABEL_CATEGORY:
        return None
    return normalized


def build_track_update_event(
    track: TrackState | Mapping[str, Any],
    *,
    provisional: bool,
    server_time_ns: int | None = None,
) -> dict[str, Any]:
    """Flat ``track_update`` payload deserializable as the frontend ``Track``.

    ``provisional`` marks a track published before it has a label the
    reporting policy trusts (plan 3A decides when).
    """
    state = track if isinstance(track, TrackState) else TrackState.model_validate(dict(track))
    return {
        "type": TRACK_UPDATE_EVENT_TYPE,
        # Older readers (and the alert path) key off ``event_type``.
        "event_type": TRACK_UPDATE_EVENT_TYPE,
        "track_id": state.id,
        "label": state.label,
        "label_category": _published_label_category(state.label_category),
        "provisional": bool(provisional),
        "confidence": float(state.confidence),
        "tqi": float(state.tqi),
        "status": state.status,
        "track_kind": state.track_kind,
        "position_m": list(state.position_m),
        "position_geo": state.position_geo.model_dump(mode="json") if state.position_geo else None,
        "position_covariance_m2": state.position_covariance_m2,
        "velocity_mps": list(state.velocity_mps),
        "first_seen_ns": int(state.first_seen_ns),
        "last_update_ns": int(state.last_seen_ns),
        "sensor_count": int(state.update_count),
        "contributor_count": int(state.contributor_count),
        "contributors": [contributor.model_dump(mode="json") for contributor in state.contributors],
        "server_time_ns": time.time_ns() if server_time_ns is None else int(server_time_ns),
    }


def build_track_removed_event(
    track_id: str,
    *,
    reason: TrackRemovalReason,
    last_update_ns: int | None = None,
    server_time_ns: int | None = None,
) -> dict[str, Any]:
    """Flat ``track_removed`` payload: the map deletes ``track_id``."""
    if not track_id:
        raise ValueError("track_removed requires a non-empty track_id")
    return {
        "type": TRACK_REMOVED_EVENT_TYPE,
        "event_type": TRACK_REMOVED_EVENT_TYPE,
        "track_id": track_id,
        "reason": TrackRemovalReason(reason).value,
        "last_update_ns": None if last_update_ns is None else int(last_update_ns),
        "server_time_ns": time.time_ns() if server_time_ns is None else int(server_time_ns),
    }
