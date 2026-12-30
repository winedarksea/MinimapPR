"""Plan 4I end to end, Python direct ingest: firmware fixture frame -> 4A decode
-> NodeSpec metadata -> 4I placement policy.

The decoder (``binary_ingest.py``) and the consumer (``reported_position_fix.py``)
must agree on one metadata key; this drives real firmware bytes through both.
The sidecar mirror is ``reported_position_fix_tests.rs``
(``firmware_fixture_frames_reach_the_placement_policy``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.api.binary_ingest_sections import REPORTED_POSITION_FIX_METADATA_KEY
from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.reported_position_fix import (
    POSITION_FIX_METADATA_KEY,
    ReportedPositionFixPolicy,
    node_spec_is_unplaced,
)
from minimappr.models import GeoPoint

pytestmark = pytest.mark.parity

FRAME_SECTION_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "mmb3_frame_section_parity_cases.json").read_text()
)["cases"]
ENABLED = ReportedPositionFixPolicy(enabled=True)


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


def test_decoder_and_policy_share_one_metadata_key() -> None:
    assert POSITION_FIX_METADATA_KEY == REPORTED_POSITION_FIX_METADATA_KEY


def _first_fix(case: dict) -> dict | None:
    return next((frame["position_fix"] for frame in case["frames"] if frame["position_fix"]), None)


@pytest.mark.parametrize(
    "case", [case for case in FRAME_SECTION_CASES if _first_fix(case)], ids=lambda case: case["name"]
)
async def test_firmware_fixture_frames_reach_the_placement_policy(case: dict) -> None:
    payload = parse_binary_ingest_payload(bytes.fromhex(case["payload_hex"]))
    expected_fix = _first_fix(case)
    registry = NodeRegistry()
    processor = _processor(registry, ENABLED)
    stage = processor._reported_position_fix
    prepared, section = stage.prepare_node_spec(payload.node)
    assert section is not None, "the policy did not see the decoder's section"
    normalized, _geo = processor._normalize_node_spec(prepared, position_filter="raw")
    normalized = await stage.resolve_placement(
        normalized, section, has_retained_estimate=processor._has_retained_position_estimate(normalized.id)
    )
    if expected_fix["latitude_deg"] is None:
        assert node_spec_is_unplaced(normalized)
        return
    assert not node_spec_is_unplaced(normalized)
    assert normalized.position_geo.lat == pytest.approx(expected_fix["latitude_deg"], abs=1e-12)
    assert normalized.position_geo.lon == pytest.approx(expected_fix["longitude_deg"], abs=1e-12)
    expected_sigma_m = max(
        expected_fix["horizontal_accuracy_m"] or 0.0, expected_fix["hdop"] * ENABLED.gps_uere_m
    )
    assert normalized.metadata["gps"]["reported_accuracy_m"] == pytest.approx(expected_sigma_m)
