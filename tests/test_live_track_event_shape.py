"""The live `track_update` / `track_removed` payloads must match the frontend.

The frontend's `LiveEvent` enum is `#[serde(tag = "type", rename_all =
"snake_case")]` with newtype variants, so `TrackUpdate(Track)` reads the
`Track` fields from the same flat object as the tag. The backend's historical
`{"type": "track_updated", "track": {...}}` matched no variant and fell into
`LiveEvent::Unknown`, dropping every live track update without a server-side
symptom. These tests pin the flat shape and check it against the Rust sources
(string-level: tag field, variant naming, `Track` field names/aliases/types).

Mirrors `minimappr-frontend/src/state.rs::LiveEvent` and
`minimappr-frontend/src/state/models.rs::Track` — update both together.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from minimappr.api.live_track_event_shapes import (
    TRACK_REMOVED_EVENT_TYPE,
    TRACK_UPDATE_EVENT_TYPE,
    TrackRemovalReason,
    build_track_removed_event,
    build_track_update_event,
)
from minimappr.models import ContributorSummary, GeoPoint, TrackState

FRONTEND_SOURCE = Path(__file__).resolve().parents[1] / "minimappr-frontend" / "src"
LIVE_EVENT_ENUM_SOURCE = FRONTEND_SOURCE / "state.rs"
TRACK_STRUCT_SOURCE = FRONTEND_SOURCE / "state" / "models.rs"


def _snake_case(variant_name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", variant_name).lower()


def _live_event_enum() -> tuple[str, str, list[str], bool]:
    """(tag field, rename_all, variant names, has a #[serde(other)] catch-all)."""
    source = LIVE_EVENT_ENUM_SOURCE.read_text()
    match = re.search(
        r'#\[serde\(tag\s*=\s*"(?P<tag>\w+)"\s*,\s*rename_all\s*=\s*"(?P<rename>\w+)"\)\]\s*'
        r"pub enum LiveEvent\s*\{(?P<body>.*?)\n\}",
        source,
        re.DOTALL,
    )
    assert match is not None, "LiveEvent enum attribute/shape changed; update this test"
    body = match.group("body")
    variant_names = re.findall(r"^    ([A-Z]\w*)\b", body, re.MULTILINE)
    has_catch_all = re.search(r"#\[serde\(other\)\]\s*([A-Z]\w*)", body) is not None
    return match.group("tag"), match.group("rename"), variant_names, has_catch_all


def _frontend_track_fields() -> dict[str, dict]:
    """Field name -> {type, aliases, has_default} parsed from `pub struct Track`."""
    source = TRACK_STRUCT_SOURCE.read_text()
    match = re.search(r"pub struct Track \{(?P<body>.*?)\n\}", source, re.DOTALL)
    assert match is not None, "frontend Track struct not found"
    fields: dict[str, dict] = {}
    pending_aliases: list[str] = []
    pending_default = False
    for raw_line in match.group("body").splitlines():
        line = raw_line.strip()
        if line.startswith("#[serde("):
            pending_aliases.extend(re.findall(r'alias\s*=\s*"(\w+)"', line))
            pending_default = pending_default or "default" in line
            continue
        field_match = re.match(r"pub (\w+):\s*(.+),$", line)
        if field_match:
            fields[field_match.group(1)] = {
                "type": field_match.group(2).strip(),
                "aliases": pending_aliases,
                "has_default": pending_default,
            }
            pending_aliases, pending_default = [], False
    assert "track_id" in fields
    return fields


def _json_value_fits_rust_type(value: object, rust_type: str) -> bool:
    if rust_type.startswith("Option<"):
        return value is None or _json_value_fits_rust_type(value, rust_type[len("Option<") : -1])
    if rust_type == "String":
        return isinstance(value, str)
    if rust_type in {"f64", "f32"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if rust_type in {"i64", "u32", "u64", "i32"}:
        return isinstance(value, int) and not isinstance(value, bool) and (not rust_type.startswith("u") or value >= 0)
    if rust_type == "bool":
        return isinstance(value, bool)
    if rust_type.startswith("Vec<"):
        return isinstance(value, list) and all(
            _json_value_fits_rust_type(item, rust_type[len("Vec<") : -1]) for item in value
        )
    # Nested structs (GeoPoint, ContributorSummary): an object is the most a
    # string-level check can assert.
    return isinstance(value, dict)


def _track(**overrides) -> TrackState:
    values = dict(
        id="trk-1",
        first_seen_ns=1_000,
        last_seen_ns=2_000,
        position_m=(10.0, -4.0, 30.0),
        position_geo=GeoPoint(lat=45.0, lon=-122.0, alt_m=120.0),
        position_covariance_m2=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]],
        velocity_mps=(25.0, 0.0, 0.0),
        label="Drone",
        label_category="vehicle",
        confidence=0.7,
        update_count=5,
        status="confirmed",
        tqi=0.6,
        contributor_count=1,
        contributors=[
            ContributorSummary(node_id="node-a", roles=["solve"], sensor_ids=["s1"], contribution_count=5)
        ],
    )
    values.update(overrides)
    return TrackState(**values)


def test_track_update_type_is_a_frontend_live_event_variant() -> None:
    tag_field, rename_all, variant_names, _ = _live_event_enum()
    assert tag_field == "type"
    assert rename_all == "snake_case"
    payload = build_track_update_event(_track(), provisional=False, server_time_ns=1)
    assert payload[tag_field] == TRACK_UPDATE_EVENT_TYPE
    assert TRACK_UPDATE_EVENT_TYPE in {_snake_case(name) for name in variant_names}
    # The historical backend tag matches nothing; this is the bug the builder fixes.
    assert "track_updated" not in {_snake_case(name) for name in variant_names}


def test_track_removed_is_a_variant_or_tolerated_as_unknown() -> None:
    _, _, variant_names, has_catch_all = _live_event_enum()
    known_tags = {_snake_case(name) for name in variant_names}
    # Plan 3C adds `TrackRemoved`; until then the catch-all must absorb it.
    assert TRACK_REMOVED_EVENT_TYPE in known_tags or has_catch_all


def test_track_update_is_flat_and_carries_every_required_frontend_field() -> None:
    payload = build_track_update_event(_track(), provisional=False, server_time_ns=1)
    assert "track" not in payload, "the nested shape is what the internally tagged enum cannot read"

    for field_name, spec in _frontend_track_fields().items():
        accepted_names = [field_name, *spec["aliases"]]
        present = [name for name in accepted_names if name in payload]
        assert len(present) <= 1, f"serde rejects {present} together as a duplicate field"
        required = not spec["type"].startswith("Option<") and not spec["has_default"]
        if required:
            assert present, f"frontend Track requires {field_name}"
        if present:
            value = payload[present[0]]
            assert _json_value_fits_rust_type(value, spec["type"]), (field_name, spec["type"], value)


def test_track_update_carries_values_and_provisional_contract() -> None:
    payload = build_track_update_event(_track(), provisional=True, server_time_ns=42)
    assert payload["event_type"] == TRACK_UPDATE_EVENT_TYPE
    assert payload["track_id"] == "trk-1"
    assert payload["provisional"] is True
    assert payload["label_category"] == "vehicle"
    assert payload["position_m"] == [10.0, -4.0, 30.0]
    assert payload["velocity_mps"] == [25.0, 0.0, 0.0]
    assert payload["position_geo"] == {"lat": 45.0, "lon": -122.0, "alt_m": 120.0}
    assert payload["last_update_ns"] == 2_000
    assert payload["sensor_count"] == 5
    assert payload["contributors"][0]["node_id"] == "node-a"
    assert payload["server_time_ns"] == 42
    json.dumps(payload)  # websocket hub serializes with json.dumps


@pytest.mark.parametrize("label_category", ["unknown", "", "  Unknown "])
def test_unclassified_category_is_published_as_null(label_category: str) -> None:
    payload = build_track_update_event(
        _track(label="unknown", label_category=label_category, position_geo=None), provisional=True
    )
    assert payload["label_category"] is None
    assert payload["position_geo"] is None
    assert isinstance(payload["server_time_ns"], int) and payload["server_time_ns"] > 0


def test_track_update_accepts_a_storage_row_mapping() -> None:
    row = _track().model_dump(mode="json")
    from_row = build_track_update_event(row, provisional=False, server_time_ns=1)
    from_model = build_track_update_event(_track(), provisional=False, server_time_ns=1)
    assert from_row == from_model


@pytest.mark.parametrize("reason", list(TrackRemovalReason))
def test_track_removed_shape(reason: TrackRemovalReason) -> None:
    payload = build_track_removed_event("trk-1", reason=reason, last_update_ns=2_000, server_time_ns=7)
    assert payload == {
        "type": TRACK_REMOVED_EVENT_TYPE,
        "event_type": TRACK_REMOVED_EVENT_TYPE,
        "track_id": "trk-1",
        "reason": reason.value,
        "last_update_ns": 2_000,
        "server_time_ns": 7,
    }


def test_track_removed_reasons_are_the_contract_set() -> None:
    assert {reason.value for reason in TrackRemovalReason} == {"retracted", "dropped", "stale"}
    assert build_track_removed_event("trk-1", reason="dropped")["reason"] == "dropped"
    with pytest.raises(ValueError):
        build_track_removed_event("trk-1", reason="vanished")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_track_removed_event("", reason=TrackRemovalReason.STALE)
