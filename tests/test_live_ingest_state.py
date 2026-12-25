from __future__ import annotations

import asyncio

import pytest

from minimappr.core.live_ingest_state import FrameIdentity, FrameRetransmitInFlightError, LiveIngestState
from minimappr.models import NodeSpec, NodeType


def _node(
    *,
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    capabilities: list[str] | None = None,
) -> NodeSpec:
    return NodeSpec(
        id="node-1",
        node_type=NodeType.POINT,
        position_m=position_m,
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=capabilities or ["audio"],
    )


def _identity() -> FrameIdentity:
    return FrameIdentity.from_frame(
        node_id="node-1",
        boot_session="boot-1",
        source_type="raw_sensor",
        start_sample_index=0,
        end_sample_index=512,
        start_time_ns=1_000_000_000,
        frame_sequence=1,
    )


@pytest.mark.asyncio
async def test_live_frame_claim_is_atomic_and_process_local() -> None:
    state = LiveIngestState()

    claims = await asyncio.gather(
        state.claim_processed_frame(_identity()),
        state.claim_processed_frame(_identity()),
    )

    assert sorted(claims) == [False, True]
    assert await LiveIngestState().claim_processed_frame(_identity()) is True


@pytest.mark.asyncio
async def test_resent_frame_is_a_duplicate_even_when_its_timestamp_moved() -> None:
    """Firmware re-stamps a held or retried batch from its current clock, so the
    copy the server may already have differs by clock corrections. Sequence and
    sample range stay fixed and must decide."""
    state = LiveIngestState()
    resent = FrameIdentity.from_frame(
        node_id="node-1",
        boot_session="boot-1",
        source_type="raw_sensor",
        start_sample_index=0,
        end_sample_index=512,
        start_time_ns=1_000_250_000,
        frame_sequence=1,
    )

    assert await state.claim_processed_frame(_identity()) is True
    assert await state.claim_processed_frame(resent) is False


@pytest.mark.asyncio
async def test_reserved_frame_is_retryable_until_buffer_insertion_commits() -> None:
    state = LiveIngestState(retransmit_in_flight_wait_seconds=0.05)
    identity = _identity()

    assert await state.reserve_frame(identity)
    # In flight: never acked as a duplicate while the original may still fail.
    with pytest.raises(FrameRetransmitInFlightError):
        await state.reserve_frame(identity)

    await state.release_reserved_frame(identity)
    assert await state.reserve_frame(identity)
    await state.commit_reserved_frame(identity)
    assert not await state.reserve_frame(identity)


@pytest.mark.asyncio
async def test_retransmit_waits_for_in_flight_original_then_follows_its_outcome() -> None:
    state = LiveIngestState(retransmit_in_flight_wait_seconds=5.0)
    identity = _identity()
    assert await state.reserve_frame(identity)

    # The original fails: the waiting retransmit takes over the insertion.
    retransmit = asyncio.create_task(state.reserve_frame(identity))
    await asyncio.sleep(0)
    assert not retransmit.done()
    await state.release_reserved_frame(identity)
    assert await retransmit is True

    # The original (now the retransmit) commits: a second retransmit is a duplicate.
    second_retransmit = asyncio.create_task(state.reserve_frame(identity))
    await asyncio.sleep(0)
    assert not second_retransmit.done()
    await state.commit_reserved_frame(identity)
    assert await second_retransmit is False
    assert state.retransmits_waited_on_in_flight_original == 2


@pytest.mark.asyncio
async def test_environment_persistence_is_limited_to_one_sample_per_minute() -> None:
    state = LiveIngestState(environment_persistence_interval_seconds=60.0)

    assert await state.should_persist_environment_sample(node_id="node-1", timestamp_ns=1_000_000_000)
    assert not await state.should_persist_environment_sample(node_id="node-1", timestamp_ns=59_999_999_999)
    assert await state.should_persist_environment_sample(node_id="node-1", timestamp_ns=60_000_000_000)


@pytest.mark.asyncio
async def test_unchanged_registration_still_refreshes_the_persisted_heartbeat() -> None:
    """A frozen last_seen_ns reads as "offline" wherever the live registry is absent."""
    state = LiveIngestState(node_liveness_persistence_interval_seconds=5.0)
    node = _node()

    assert await state.should_persist_node_row(node, now_ns=1_000_000_000)
    # Same registration inside the interval: no write, the row is still fresh.
    assert not await state.should_persist_node_row(node, now_ns=3_000_000_000)
    assert not await state.should_persist_node_row(node, now_ns=5_999_999_999)
    # Past the interval the heartbeat is written even though nothing changed.
    assert await state.should_persist_node_row(node, now_ns=6_000_000_000)
    assert not await state.should_persist_node_row(node, now_ns=7_000_000_000)


@pytest.mark.asyncio
async def test_position_churn_alone_does_not_trigger_a_write() -> None:
    """Per-frame position is excluded from the fingerprint and must stay excluded."""
    state = LiveIngestState(node_liveness_persistence_interval_seconds=5.0)

    assert await state.should_persist_node_row(_node(position_m=(0.0, 0.0, 0.0)), now_ns=1_000_000_000)
    assert not await state.should_persist_node_row(
        _node(position_m=(1.0, 2.0, 3.0)), now_ns=1_500_000_000
    )


@pytest.mark.asyncio
async def test_reconfiguration_persists_immediately_and_restarts_the_interval() -> None:
    state = LiveIngestState(node_liveness_persistence_interval_seconds=5.0)
    node = _node()
    reconfigured = _node(capabilities=["audio", "temperature"])

    assert await state.should_persist_node_row(node, now_ns=1_000_000_000)
    assert await state.should_persist_node_row(reconfigured, now_ns=1_100_000_000)
    assert not await state.should_persist_node_row(reconfigured, now_ns=2_000_000_000)


def test_retransmit_wait_must_end_before_the_ingest_route_times_out() -> None:
    from minimappr.config import Settings

    with pytest.raises(ValueError, match="RETRANSMIT_IN_FLIGHT_WAIT"):
        Settings(ingest_request_timeout_seconds=2.0, ingest_retransmit_in_flight_wait_seconds=2.0)
    with pytest.raises(ValueError, match="RETRANSMIT_IN_FLIGHT_WAIT"):
        Settings(ingest_retransmit_in_flight_wait_seconds=0.0)
    settings = Settings(ingest_request_timeout_seconds=3.0, ingest_retransmit_in_flight_wait_seconds=1.5)
    assert settings.ingest_retransmit_in_flight_wait_seconds == 1.5


def test_fusion_node_plumbs_the_retransmit_wait_from_settings(tmp_path) -> None:
    from minimappr.classifiers.heuristic import HeuristicClassifier
    from minimappr.config import Settings
    from minimappr.core.audio_buffer import MultiSensorBuffer
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.geo import LocalCoordinateFrame
    from minimappr.core.localization import LocalizationEngine
    from minimappr.core.node_registry import NodeRegistry
    from minimappr.core.tracking import TrackManager
    from minimappr.models import GeoPoint

    settings = Settings(db_path=tmp_path / "unused.db", ingest_retransmit_in_flight_wait_seconds=0.75)
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=None,
        live_callback=lambda payload: asyncio.sleep(0),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=None,
    )
    assert fusion._live_ingest_state._retransmit_in_flight_wait_seconds == 0.75
