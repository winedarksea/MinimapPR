"""Which detections say where to point a camera, and which only look as if they do."""

from __future__ import annotations

import time

import pytest

from minimappr.core.effector_aim_target import AimTarget, aim_target_for
from minimappr.core.effectors.automatic_aim import AutomaticAimConfig
from minimappr.core.entity_rule_evidence import call_located_by_report
from tests.effector_test_helpers import heard_detection, heard_track

_CONFIG = AutomaticAimConfig(max_target_age_seconds=20.0, bearing_only_max_node_distance_m=3.0)
_NODE_M = (10.0, 0.0, 1.0)
_BEARING_ONLY = {"localization_range_projection_mode": "range_asymptotic"}


def _seconds_ago(seconds: float) -> int:
    return time.time_ns() - int(seconds * 1e9)


async def _target(detection=None, track=None, *, camera_m=(0.0, 0.0, 2.0)):
    async def _node_position(node_id: str):
        return _NODE_M if node_id == "mic-1" else None

    return await aim_target_for(
        detection=detection,
        track=track,
        camera_position_m=camera_m,
        node_position=_node_position,
        config=_CONFIG,
        now_ns=time.time_ns(),
    )


@pytest.mark.asyncio
async def test_a_located_detection_is_aimed_at_and_its_track_is_preferred() -> None:
    detection = heard_detection()
    assert await _target(detection) == AimTarget(position_m=(1.0, 2.0, 0.0), heard_ns=detection.timestamp_ns)
    assert (await _target(detection, heard_track())).position_m == (3.0, 4.0, 0.0)
    unlocated = heard_track(capability_tier="classification_only")
    assert (await _target(detection, unlocated)).position_m == (1.0, 2.0, 0.0)


@pytest.mark.asyncio
async def test_a_detection_placed_at_its_node_is_ignored_even_with_a_track() -> None:
    omni = heard_detection(reporting_modality="omni", position_m=_NODE_M)
    assert await _target(omni) == "placed_at_node"
    # The track is real, but nothing says when it was last located rather than just heard.
    assert await _target(omni, heard_track()) == "placed_at_node"
    assert await _target(track=heard_track(capability_tier="classification_only")) == "placed_at_node"
    assert (await _target(track=heard_track())).position_m == (3.0, 4.0, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("range_mode", ["range_asymptotic", "range_boundary", "range_bearing_projected"])
async def test_a_bearing_is_used_only_beside_the_node_that_heard_it(range_mode: str) -> None:
    detection = heard_detection(
        position_m=(60.0, 0.0, 1.0), feature_summary={"localization_range_projection_mode": range_mode}
    )
    assert await _target(detection) == "bearing_only_camera_far"
    assert (await _target(detection, camera_m=(12.0, 0.0, 1.0))).position_m == (60.0, 0.0, 1.0)
    assert await _target(detection, camera_m=None) == "camera_position_unknown"
    unknown_node = detection.model_copy(update={"source_node_id": "gone"})
    assert await _target(unknown_node, camera_m=(12.0, 0.0, 1.0)) == "bearing_origin_unknown"


@pytest.mark.asyncio
async def test_a_bearing_starts_where_the_solve_says_not_at_the_reporting_node() -> None:
    detection = heard_detection(
        feature_summary={**_BEARING_ONLY, "localization_solve_bearing": {"origin_position_m": [50.0, 0.0, 0.0]}}
    )
    assert await _target(detection, camera_m=_NODE_M) == "bearing_only_camera_far"
    assert isinstance(await _target(detection, camera_m=(49.0, 0.0, 0.0)), AimTarget)


@pytest.mark.asyncio
async def test_a_bearing_aims_along_itself_and_not_at_the_stored_track_position() -> None:
    features = {**_BEARING_ONLY, "raw_fix_position_m": [60.0, 0.0, 1.0]}
    fused = heard_detection(position_m=(30.0, 30.0, 0.0), feature_summary=features, track_id="trk-1")
    assert (await _target(fused, heard_track(), camera_m=_NODE_M)).position_m == (60.0, 0.0, 1.0)
    # Without a track the raw fix is a leftover of the replaced row.
    leftover = fused.model_copy(update={"track_id": None})
    assert (await _target(leftover, camera_m=_NODE_M)).position_m == (30.0, 30.0, 0.0)


@pytest.mark.asyncio
async def test_old_targets_and_ones_from_a_wrong_clock_are_ignored() -> None:
    assert isinstance(await _target(heard_detection(timestamp_ns=_seconds_ago(15.0))), AimTarget)
    assert await _target(heard_detection(timestamp_ns=_seconds_ago(25.0))) == "target_too_old"
    assert await _target(heard_detection(timestamp_ns=_seconds_ago(-3600.0))) == "target_time_in_future"
    assert await _target(track=heard_track(last_seen_ns=_seconds_ago(25.0))) == "target_too_old"


@pytest.mark.asyncio
async def test_a_new_call_placed_at_an_old_report_is_as_old_as_the_report() -> None:
    report = heard_detection(timestamp_ns=_seconds_ago(60.0))
    call = heard_detection(reporting_modality="omni", position_m=_NODE_M)
    assert await _target(call_located_by_report(call=call, report=report)) == "target_too_old"


@pytest.mark.asyncio
async def test_a_transcript_has_no_target() -> None:
    assert await _target() == "no_target_position"
