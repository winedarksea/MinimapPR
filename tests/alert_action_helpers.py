"""Shared by the alert action tests: alerts with the snapshot a rule stores, and their raw rows."""

from __future__ import annotations

import time
from typing import Any

from minimappr.storage.db import Storage
from tests.effector_test_helpers import heard_detection, heard_track

SECOND_NS = 1_000_000_000


def evidence(**fields: Any) -> dict[str, Any]:
    """The snapshot of a call that was located, heard just now."""
    return {
        "event_time_ns": time.time_ns(),
        "label": "coyote",
        "source_node_id": "mic-1",
        "reporting_modality": "localized",
        "spatial_display_mode": "localized",
        "range_projection_mode": "range_refined",
        "position_m": [10.0, 0.0, 2.0],
        **fields,
    }


async def store_alert(
    storage: Storage, alert_id: str = "alr-1", *, heard: dict[str, Any] | None = None, **fields: Any
) -> str:
    return await storage.insert_alert(
        **{
            "alert_id": alert_id,
            "timestamp_ns": time.time_ns(),
            "rule_id": "look",
            "detection_id": None,
            "track_id": None,
            "destination": "log",
            "priority": "high",
            "status": "action_failed",
            "payload": {"failure_class": "the rule's own reason", **({"evidence": heard} if heard else {})},
            **fields,
        }
    )


async def store_located_track(
    storage: Storage, *, range_mode: str | None = "range_refined", detection: dict[str, Any] | None = None, **track: Any
) -> None:
    """A live track with the detection that placed it, which says how the distance was found."""
    state = heard_track(**{"status": "confirmed", **track})
    await storage.upsert_track(state)
    features = {} if range_mode is None else {"localization_range_projection_mode": range_mode}
    placed_by = heard_detection(
        **{
            "track_id": state.id,
            "source_node_id": None,
            "timestamp_ns": state.last_seen_ns,
            "feature_summary": features,
            **(detection or {}),
        }
    )
    await storage.insert_detection(placed_by, snippet_path=None, snippet_expires_ns=None)


async def raw_alert(storage: Storage, alert_id: str = "alr-1") -> dict[str, Any]:
    rows = await storage._require_db().execute_fetchall("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    return dict(rows[0])


async def set_raw_payload(storage: Storage, payload_json: str, alert_id: str = "alr-1") -> None:
    await storage._require_db().execute("UPDATE alerts SET payload_json = ? WHERE id = ?", (payload_json, alert_id))
    await storage._require_db().commit()
