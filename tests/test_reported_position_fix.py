"""Plan 4I: placement from the firmware's 0x0080 position_fix section.

The shared fixture ``tests/fixtures/reported_position_fix_policy_cases.json``
is also run by the sidecar (``reported_position_fix_tests.rs``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.ingest_reported_position_fix import IngestReportedPositionFixStage
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.reported_position_fix import (
    POSITION_FIX_METADATA_KEY,
    LegacyHeaderPosition,
    NodePositionAuthority,
    ReportedPositionFix,
    ReportedPositionFixPolicy,
    derotate_sensor_offsets_by_baked_heading,
    effective_reported_fix,
    floored_stationary_position_std_m,
    node_spec_is_unplaced,
    resolve_node_position_authority,
    solve_sensor_positions_excluding_unplaced,
)
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import GeoPoint, NodeOrientation, NodeSpec, NodeType

pytestmark = pytest.mark.parity

FIXTURES = Path(__file__).resolve().parent / "fixtures"
POLICY_CASES = json.loads((FIXTURES / "reported_position_fix_policy_cases.json").read_text())
FRAME_SECTION_CASES = json.loads((FIXTURES / "mmb3_frame_section_parity_cases.json").read_text())
ENABLED = ReportedPositionFixPolicy(enabled=True)
SECTION_WITH_FIX = {
    "latitude_deg": 47.620512345678911,
    "longitude_deg": -122.3493123456789,
    "altitude_msl_m": 56.25,
    "hdop": 0.875,
    "horizontal_accuracy_m": None,
    "satellites_used": 11,
    "gga_fix_quality": 2,
    "baked_heading_deg": None,
}
SECTION_NO_FIX = {**SECTION_WITH_FIX, "latitude_deg": None, "longitude_deg": None, "altitude_msl_m": None, "hdop": 25.5}
FALLBACK_GEO = GeoPoint(lat=47.6, lon=-122.3, alt_m=0.0)


def _policy_from_case(policy: dict) -> ReportedPositionFixPolicy:
    return ReportedPositionFixPolicy(
        enabled=policy["reported_position_fix_enabled"],
        gps_uere_m=policy["position_fix_gps_uere_m"],
        stationary_position_std_floor_m=policy["position_fix_stationary_std_floor_m"],
        kde_admission_max_sigma_m=policy["position_fix_kde_admission_max_sigma_m"],
    )


def _approx_or_none(actual: float | None, expected: float | None) -> None:
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("case", POLICY_CASES["policy_cases"], ids=lambda case: case["name"])
def test_shared_policy_fixture(case: dict) -> None:
    policy = _policy_from_case(case["policy"])
    header = case["header"]
    header_position = LegacyHeaderPosition(header["lat"], header["lon"], header["alt_m"], header["position_source"])
    section = (
        ReportedPositionFix.from_section_mapping(case["position_fix"]) if case["position_fix"] is not None else None
    )
    effective = effective_reported_fix(header_position, section, policy)
    expected = case["expected"]

    expected_reported = expected["reported_fix"]
    assert effective.trusted == (expected_reported is not None)
    if expected_reported is not None:
        _approx_or_none(effective.lat_deg, expected_reported["lat_deg"])
        _approx_or_none(effective.lon_deg, expected_reported["lon_deg"])
        _approx_or_none(effective.alt_m, expected_reported["alt_m"])
        _approx_or_none(effective.reported_accuracy_m, expected_reported["reported_accuracy_m"])
    assert effective.kde_admitted == expected["kde_admitted"]

    operator = case.get("operator_override")
    stationary = case.get("stationary_estimate")
    authority = resolve_node_position_authority(
        has_operator_position_override=operator is not None,
        has_stationary_estimate=stationary is not None,
        reported_fix_trusted=effective.trusted,
    )
    assert authority.value == expected["authority"]
    if authority is NodePositionAuthority.OPERATOR_OVERRIDE:
        position_std_m = operator["position_std_m"]
    elif authority is NodePositionAuthority.STATIONARY_ESTIMATE:
        position_std_m = floored_stationary_position_std_m(stationary["position_std_m"], policy)
    elif authority is NodePositionAuthority.REPORTED_GPS:
        position_std_m = effective.reported_accuracy_m
    else:
        position_std_m = None
    _approx_or_none(position_std_m, expected["position_std_m"])


@pytest.mark.parametrize("case", POLICY_CASES["derotation_cases"], ids=lambda case: case["name"])
def test_derotation_undoes_the_firmware_baked_heading(case: dict) -> None:
    derotated = derotate_sensor_offsets_by_baked_heading(
        [tuple(offset) for offset in case["baked_offsets_m"]], case["baked_heading_deg"]
    )
    np.testing.assert_allclose(np.asarray(derotated), np.asarray(case["expected_body_offsets_m"]), atol=1e-12)


def test_decoder_field_names_of_the_frame_section_fixture_parse() -> None:
    parsed = 0
    for case in FRAME_SECTION_CASES["cases"]:
        for frame in case["frames"]:
            raw_section = frame["position_fix"]
            if raw_section is None:
                continue
            section = ReportedPositionFix.from_section_mapping(raw_section)
            assert section.has_fix == (raw_section["latitude_deg"] is not None)
            assert section.latitude_deg == raw_section["latitude_deg"]
            assert section.hdop == raw_section["hdop"]
            assert section.horizontal_accuracy_m == raw_section["horizontal_accuracy_m"]
            assert section.satellites_used == raw_section["satellites_used"]
            assert section.gga_fix_quality == raw_section["gga_fix_quality"]
            assert section.baked_heading_deg == raw_section["baked_heading_deg"]
            parsed += 1
    assert parsed >= 4


def test_a_stated_has_fix_that_contradicts_lat_lon_is_rejected() -> None:
    with pytest.raises(ValueError):
        ReportedPositionFix.from_section_mapping({**SECTION_NO_FIX, "has_fix": True})
    assert ReportedPositionFix.from_section_mapping(SimpleNamespace(**SECTION_WITH_FIX, has_fix=True)).has_fix


def test_a_corrupt_fix_is_no_fix_and_never_fails_the_frame() -> None:
    # Mirrors the sidecar: its decoder JSON nulls non-finite floats, and its
    # placement drops an out-of-range fix (`is_valid_geodetic_point`).
    out_of_range = ReportedPositionFix.from_section_mapping({**SECTION_WITH_FIX, "latitude_deg": 91.5})
    assert not out_of_range.has_fix and out_of_range.latitude_deg is None and out_of_range.longitude_deg is None
    non_finite = ReportedPositionFix.from_section_mapping(
        {**SECTION_WITH_FIX, "longitude_deg": float("nan"), "hdop": float("inf")}
    )
    assert not non_finite.has_fix and non_finite.hdop is None
    assert non_finite.satellites_used == SECTION_WITH_FIX["satellites_used"]


def test_policy_reads_the_registered_settings() -> None:
    assert ReportedPositionFixPolicy.from_settings(Settings()) == ReportedPositionFixPolicy()
    policy = ReportedPositionFixPolicy.from_settings(
        Settings(
            reported_position_fix_enabled=True,
            position_fix_gps_uere_m=3.0,
            position_fix_stationary_std_floor_m=0.75,
            position_fix_kde_admission_max_sigma_m=12.0,
        )
    )
    assert policy == ReportedPositionFixPolicy(
        enabled=True, gps_uere_m=3.0, stationary_position_std_floor_m=0.75, kde_admission_max_sigma_m=12.0
    )


def test_unplaced_nodes_are_kept_out_of_solves() -> None:
    positions = {"a:ch0": 0, "a:ch1": 1, "b:ch0": 2, "c:ch0": 3}
    node_ids = {"a:ch0": "a", "a:ch1": "a", "b:ch0": "b", "c:ch0": "c"}
    assert solve_sensor_positions_excluding_unplaced(positions, node_ids, {"b"}, "a") == {
        "a:ch0": 0,
        "a:ch1": 1,
        "c:ch0": 3,
    }
    assert solve_sensor_positions_excluding_unplaced(positions, node_ids, {"b"}, "b") == {"b:ch0": 2}


# --- Python direct ingest: prepare -> _normalize_node_spec -> resolve, as process_frame runs them.


def _node(node_id: str, *, geo: GeoPoint, position_source: str, section: dict | None, offsets=None) -> NodeSpec:
    metadata: dict = {"gps": {"signal": "fix_3d", "position_source": position_source}}
    if section is not None:
        metadata[POSITION_FIX_METADATA_KEY] = section
    return NodeSpec(
        id=node_id,
        node_type=NodeType.SIRITH_TETRA,
        position_geo=geo,
        sensor_offsets_m=offsets or [(0.0, 0.0, 0.0)],
        capabilities=["audio"],
        metadata=metadata,
    )


def _processor(registry: NodeRegistry, policy: ReportedPositionFixPolicy) -> IngestProcessor:
    settings = Settings()
    return IngestProcessor(
        localization_config=settings.localization_config(),
        fusion_config=settings.fusion_config(),
        registry=registry,
        buffer=SimpleNamespace(),
        storage=SimpleNamespace(),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=47.62, lon=-122.35, alt_m=40.0)),
        preprocessor_factory=SimpleNamespace(),
        node_position_kde_warmup_fixes=1,
        reported_position_fix_policy=policy,
    )


async def _ingest_node(processor: IngestProcessor, registry: NodeRegistry, spec: NodeSpec) -> NodeSpec:
    stage = processor._reported_position_fix
    prepared, section = stage.prepare_node_spec(spec)
    normalized, _geo = processor._normalize_node_spec(prepared, position_filter="raw")
    normalized = await stage.resolve_placement(
        normalized, section, has_retained_estimate=processor._has_retained_position_estimate(normalized.id)
    )
    await registry.upsert(
        normalized, 1, baked_heading_deg=section.baked_heading_deg if section is not None else None
    )
    return normalized


async def test_section_double_lat_lon_and_sigma_reach_the_registry() -> None:
    registry = NodeRegistry()
    processor = _processor(registry, ENABLED)
    header_geo = GeoPoint(lat=47.62051, lon=-122.34931, alt_m=50.0)
    normalized = await _ingest_node(
        processor, registry, _node("n1", geo=header_geo, position_source="gps_nmea_uart", section=SECTION_WITH_FIX)
    )
    assert normalized.position_geo.lat == pytest.approx(SECTION_WITH_FIX["latitude_deg"], abs=1e-9)
    assert normalized.position_geo.lon == pytest.approx(SECTION_WITH_FIX["longitude_deg"], abs=1e-9)
    assert normalized.metadata["gps"]["reported_accuracy_m"] == pytest.approx(0.875 * 5.0)
    assert await registry.node_position_std_m("n1") == pytest.approx(4.375)
    assert not node_spec_is_unplaced(normalized)


async def test_policy_off_or_section_absent_leaves_ingest_unchanged() -> None:
    header_geo = GeoPoint(lat=47.62051, lon=-122.34931, alt_m=50.0)
    for policy, section in ((ReportedPositionFixPolicy(), SECTION_NO_FIX), (ENABLED, None)):
        registry = NodeRegistry()
        processor = _processor(registry, policy)
        spec = _node("n1", geo=header_geo, position_source="gps_nmea_uart", section=section)
        normalized = await _ingest_node(processor, registry, spec)
        legacy, _ = _processor(NodeRegistry(), ReportedPositionFixPolicy())._normalize_node_spec(
            spec, position_filter="raw"
        )
        assert normalized.position_m == legacy.position_m
        assert normalized.metadata == spec.metadata
        assert await registry.node_position_std_m("n1") is None


async def test_no_fix_nodes_are_unplaced_and_not_paired_cross_node() -> None:
    registry = NodeRegistry()
    processor = _processor(registry, ENABLED)
    placed = await _ingest_node(
        processor,
        registry,
        _node("placed", geo=GeoPoint(lat=47.62, lon=-122.35), position_source="gps_nmea_uart", section=SECTION_WITH_FIX),
    )
    # Two no-fix nodes reporting the same shared fallback coordinate.
    for node_id in ("lost-1", "lost-2"):
        unplaced = await _ingest_node(
            processor,
            registry,
            _node(node_id, geo=FALLBACK_GEO, position_source="gps_nmea_uart", section=SECTION_NO_FIX),
        )
        assert node_spec_is_unplaced(unplaced)
        assert unplaced.metadata["gps"]["position_source"] == "fallback_static"
    assert not node_spec_is_unplaced(placed)
    assert set(await registry.solve_sensor_positions("placed")) == {"placed:ch0"}
    assert set(await registry.solve_sensor_positions("lost-1")) == {"lost-1:ch0"}

    # A fix returning re-admits the node.
    await _ingest_node(
        processor,
        registry,
        _node("lost-1", geo=FALLBACK_GEO, position_source="gps_nmea_uart", section=SECTION_WITH_FIX),
    )
    assert set(await registry.solve_sensor_positions("placed")) == {"placed:ch0", "lost-1:ch0"}


async def test_operator_position_override_places_a_no_fix_node() -> None:
    registry = NodeRegistry()
    await registry.set_overrides("lost", {"position_m": (5.0, 6.0, 1.0)})
    processor = _processor(registry, ENABLED)
    normalized = await _ingest_node(
        processor, registry, _node("lost", geo=FALLBACK_GEO, position_source="fallback_static", section=SECTION_NO_FIX)
    )
    assert not node_spec_is_unplaced(normalized)
    np.testing.assert_allclose((await registry.sensor_positions())["lost:ch0"], [5.0, 6.0, 1.0])


async def test_baked_heading_is_undone_only_under_an_orientation_override() -> None:
    body_offset = (0.05, 0.0, 0.02)
    heading_deg = 120.5
    theta = math.radians(heading_deg)
    baked_offset = (
        body_offset[0] * math.cos(theta) - body_offset[1] * math.sin(theta),
        body_offset[0] * math.sin(theta) + body_offset[1] * math.cos(theta),
        body_offset[2],
    )
    section = {**SECTION_WITH_FIX, "baked_heading_deg": heading_deg}
    override_orientation = NodeOrientation(yaw_deg=30.0, pitch_deg=5.0, roll_deg=-2.0)
    spec = _node("n1", geo=GeoPoint(lat=47.62, lon=-122.35), position_source="gps_nmea_uart", section=section,
                 offsets=[baked_offset])

    with_override = NodeRegistry()
    await with_override.set_overrides("n1", {"orientation": override_orientation.model_dump()})
    normalized = await _ingest_node(_processor(with_override, ENABLED), with_override, spec)
    node_position = np.asarray(normalized.position_m)
    expected = sensor_world_position_m(node_position, override_orientation, body_offset)
    np.testing.assert_allclose((await with_override.sensor_positions())["n1:ch0"], expected, atol=1e-12)

    # No override: the firmware's baked offsets already are the world-frame offsets.
    without_override = NodeRegistry()
    normalized = await _ingest_node(_processor(without_override, ENABLED), without_override, spec)
    np.testing.assert_allclose(
        (await without_override.sensor_positions())["n1:ch0"],
        np.asarray(normalized.position_m) + np.asarray(baked_offset),
        atol=1e-12,
    )


def test_poor_geometry_fix_stays_out_of_the_stationary_estimate() -> None:
    registry = NodeRegistry()
    processor = _processor(registry, ENABLED)
    stage = IngestReportedPositionFixStage(ENABLED, registry)
    good = _node("n1", geo=GeoPoint(lat=47.62, lon=-122.35), position_source="gps_nmea_uart", section=SECTION_WITH_FIX)
    prepared, _ = stage.prepare_node_spec(good)
    processor._normalize_node_spec(prepared, position_filter="kde")
    seen_after_good_fix = processor._position_kde["n1"].seen_count

    poor = _node(
        "n1",
        geo=GeoPoint(lat=47.62, lon=-122.35),
        position_source="gps_nmea_uart",
        section={**SECTION_WITH_FIX, "hdop": 6.0, "latitude_deg": 47.621},
    )
    prepared, _ = stage.prepare_node_spec(poor)
    assert prepared.metadata["gps"]["kde_admitted"] is False
    normalized, _ = processor._normalize_node_spec(prepared, position_filter="kde")
    assert processor._position_kde["n1"].seen_count == seen_after_good_fix
    assert normalized.position_m == processor._position_kde["n1"].estimate


def test_stationary_std_floor_applies_only_with_the_policy_on() -> None:
    assert floored_stationary_position_std_m(0.01, ENABLED) == ENABLED.stationary_position_std_floor_m
    assert floored_stationary_position_std_m(2.0, ENABLED) == 2.0
    assert floored_stationary_position_std_m(0.01, ReportedPositionFixPolicy()) == 0.01


async def _heartbeat_node(processor: IngestProcessor, registry: NodeRegistry, spec: NodeSpec) -> NodeSpec:
    """``FusionNode.refresh_live_node`` on a stand-in host: the real method, no full pipeline."""
    from minimappr.core.fusion_node import FusionNode

    async def _no_persist(*_args, **_kwargs) -> None:
        return None

    host = SimpleNamespace(
        _ingest_processor=processor, registry=registry, _persist_node_registration_if_changed=_no_persist
    )
    return await FusionNode.refresh_live_node(host, spec, last_seen_ns=1)


async def test_heartbeat_applies_the_same_position_fix_rewrite_as_the_frame_path() -> None:
    """A JSON heartbeat carrying the 0x0080 section is placed exactly like a frame."""
    raw_filter = {"position_filter": "raw"}
    header_geo = GeoPoint(lat=47.62051, lon=-122.34931, alt_m=50.0)
    spec = _node("n1", geo=header_geo, position_source="gps_nmea_uart", section=SECTION_WITH_FIX)

    frame_registry = NodeRegistry()
    await frame_registry.set_overrides("n1", raw_filter)
    from_frame = await _ingest_node(_processor(frame_registry, ENABLED), frame_registry, spec)
    heartbeat_registry = NodeRegistry()
    await heartbeat_registry.set_overrides("n1", raw_filter)
    from_heartbeat = await _heartbeat_node(_processor(heartbeat_registry, ENABLED), heartbeat_registry, spec)

    assert from_heartbeat.position_geo == from_frame.position_geo
    assert from_heartbeat.position_m == from_frame.position_m
    assert from_heartbeat.metadata == from_frame.metadata
    assert await heartbeat_registry.node_position_std_m("n1") == pytest.approx(4.375)


async def test_a_no_fix_heartbeat_is_unplaced_and_kept_out_of_cross_node_solves() -> None:
    registry = NodeRegistry()
    await registry.set_overrides("lost", {"position_filter": "raw"})
    processor = _processor(registry, ENABLED)
    await _ingest_node(
        processor,
        registry,
        _node("placed", geo=GeoPoint(lat=47.62, lon=-122.35), position_source="gps_nmea_uart", section=SECTION_WITH_FIX),
    )

    heartbeat = await _heartbeat_node(
        processor, registry, _node("lost", geo=FALLBACK_GEO, position_source="gps_nmea_uart", section=SECTION_NO_FIX)
    )

    assert node_spec_is_unplaced(heartbeat)
    assert set(await registry.solve_sensor_positions("placed")) == {"placed:ch0"}


async def test_heartbeat_honours_the_operator_mobility_override() -> None:
    registry = NodeRegistry()
    await registry.set_overrides("n1", {"mobility": "mobile", "position_filter": "raw"})
    spec = _node("n1", geo=GeoPoint(lat=47.62, lon=-122.35), position_source="gps_nmea_uart", section=None)

    heartbeat = await _heartbeat_node(_processor(registry, ENABLED), registry, spec)

    assert heartbeat.mobility == "mobile"
