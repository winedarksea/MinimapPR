"""M8 live trajectory recorder: every applied solve persisted, a blocked DB never stalls the drain."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from minimappr.config import Settings
from minimappr.core.fusion_node import FusionMetrics
from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_PYTHON_INGEST
from minimappr.core.position_observation_config import position_observation_config_from_settings
from minimappr.core.position_observation_pipeline import PositionObservationPipeline, SolveLedgerState
from minimappr.core.tracking import TrackManager
from minimappr.core.tracking_position_observation_methods import (
    PositionObservationTrackOutcome,
    TrackManagerPositionObservationMethods,
)
from minimappr.storage.db import Storage
from tests.test_position_observation_pipeline import T0_NS, _classified_kwargs, _localized_product, _observe
from tests.trajectory_recorder_fakes import (
    SECOND_NS,
    BlockedForeverStorage,
    FailingStorage,
    RecordingFakeStorage,
    position_observation,
    recorder,
)

# Drain latency allowed for 2000 fixes behind a wedged DB (measured ~0.1 s):
# generous for a loaded box, yet nowhere near "stalled forever".
MAX_DRAIN_SECONDS_WITH_BLOCKED_DB = 5.0


def _pipeline(tracker, metrics, trajectory_recorder, **setting_overrides) -> PositionObservationPipeline:
    return PositionObservationPipeline(
        config=position_observation_config_from_settings(Settings(**setting_overrides)),
        tracker_provider=lambda: tracker,
        metrics_provider=lambda: metrics,
        trajectory_recorder=trajectory_recorder,
    )


async def test_every_applied_solve_through_the_pipeline_is_one_stored_row(tmp_path) -> None:
    solve_count = 40
    storage = Storage(tmp_path / "db.sqlite")
    await storage.initialize()
    try:
        tracker, metrics = TrackManager(Settings()), FusionMetrics()
        live_recorder = recorder(storage)
        pipeline = _pipeline(tracker, metrics, live_recorder, position_observation_queue_max_items=solve_count)
        for index in range(solve_count):
            # 30 m apart: each event-triggered fix starts its own hidden track (an applied solve).
            await _observe(
                pipeline,
                _localized_product(
                    candidate_id=f"evt-{index}",
                    position_m=(30.0 * index, 0.0, 2.0),
                    event_time_ns=T0_NS + index * SECOND_NS // 10,
                ),
                SOLVE_ORIGIN_PYTHON_INGEST,
            )
        await pipeline.drain()
        rows = await storage.query_source_trajectory_points(start_ns=0, end_ns=2**62)
        intervals = await storage.query_track_activity_intervals(start_ns=0, end_ns=2**62)
        pipeline.close()
    finally:
        await storage.close()
    assert metrics.position_observations_applied == solve_count
    assert len(rows) == solve_count
    assert sorted(row.solve_id for row in rows) == sorted(f"evt-{index}" for index in range(solve_count))
    assert {row.range_projection_mode for row in rows} == {"range_refined"}
    assert len(intervals) == solve_count  # one track each, one activity interval each
    assert live_recorder.stats()["points_written"] == solve_count


class _OneTrackPerFixTracker(TrackManagerPositionObservationMethods):
    """Instant tracker: the drain's own cost is then just the pipeline + recorder."""

    def __init__(self) -> None:
        self._init_position_observation_state()

    async def apply_position_observation(self, observation, *, may_start_track, hold_for_label):
        return PositionObservationTrackOutcome(track_id=f"trk-{observation.solve_id}", started_track=True)


async def test_blocked_db_never_stalls_the_drain_and_counts_drops() -> None:
    solve_count, buffer_size = 2_000, 16
    storage = BlockedForeverStorage()
    tracker, metrics = _OneTrackPerFixTracker(), FusionMetrics()
    live_recorder = recorder(
        storage, trajectory_recording_max_buffered_points=buffer_size, trajectory_recording_flush_interval_seconds=0.001
    )
    pipeline = _pipeline(tracker, metrics, live_recorder, position_observation_queue_max_items=solve_count)
    for index in range(solve_count):
        if index == 1:
            started = time.perf_counter()
        await _observe(
            pipeline,
            _localized_product(
                candidate_id=f"evt-{index}",
                position_m=(30.0 * index, 0.0, 2.0),
                event_time_ns=T0_NS + index * SECOND_NS // 10,
            ),
            SOLVE_ORIGIN_PYTHON_INGEST,
        )
        if index == 0:
            # Let the first point reach the (wedged) DB before the rest arrive.
            await asyncio.sleep(0.05)
    # Wait for the drain task only; ``pipeline.drain()`` would also await the blocked flush.
    await asyncio.wait_for(pipeline._drain_task, timeout=MAX_DRAIN_SECONDS_WITH_BLOCKED_DB)
    drain_seconds = time.perf_counter() - started
    stats = live_recorder.stats()
    pipeline.close()
    assert pipeline.queued_count() == 0
    assert metrics.position_observations_applied == solve_count
    assert drain_seconds < MAX_DRAIN_SECONDS_WITH_BLOCKED_DB
    assert storage.insert_calls == 1
    assert stats["points_in_flight"] == 1
    assert stats["points_buffered"] == buffer_size
    assert stats["points_dropped_buffer_full"] == solve_count - 1 - buffer_size
    assert stats["points_written"] == 0


async def test_failed_batch_is_dropped_and_counted_then_recording_continues() -> None:
    storage = FailingStorage()
    live_recorder = recorder(storage)
    live_recorder.record_applied_solve(observation=position_observation(solve_id="s-1"), track_id="trk-1")
    await live_recorder.flush()
    storage.fail = False
    live_recorder.record_applied_solve(observation=position_observation(solve_id="s-2"), track_id="trk-1")
    await live_recorder.flush()
    stats = live_recorder.stats()
    live_recorder.close()
    assert stats["points_dropped_write_failed"] == 1
    assert [point.solve_id for point in storage.points] == ["s-2"]
    # The failed interval write is retried whole on the next flush.
    assert stats["activity_interval_write_failures"] == 1
    assert len(storage.intervals) == 1


async def test_close_drops_unflushed_points_and_counts_them() -> None:
    storage = RecordingFakeStorage()
    live_recorder = recorder(storage, trajectory_recording_flush_interval_seconds=60.0)
    for index in range(3):
        live_recorder.record_applied_solve(observation=position_observation(solve_id=f"s-{index}"), track_id="trk")
    live_recorder.close()
    live_recorder.record_applied_solve(observation=position_observation(solve_id="late"), track_id="trk")
    await asyncio.sleep(0)
    assert live_recorder.stats()["points_dropped_on_close"] == 4
    assert storage.points == []


async def test_periodic_flush_writes_without_an_explicit_flush() -> None:
    storage = RecordingFakeStorage()
    live_recorder = recorder(storage, trajectory_recording_flush_interval_seconds=0.01)
    live_recorder.record_applied_solve(observation=position_observation(), track_id="trk")
    for _ in range(100):
        if storage.points:
            break
        await asyncio.sleep(0.01)
    live_recorder.close()
    assert len(storage.points) == 1 and storage.point_batches == 1


class _HeldFixTracker(TrackManagerPositionObservationMethods):
    """Holds every fix for its label, then applies it with the label onto the gating track."""

    def __init__(self) -> None:
        self._init_position_observation_state()

    async def apply_position_observation(self, observation, *, may_start_track, hold_for_label):
        if hold_for_label:
            return PositionObservationTrackOutcome(track_id="perch", started_track=False, held_for_label=True)
        return PositionObservationTrackOutcome(track_id="perch", started_track=False)

    async def apply_held_position_with_label(self, observation, *, gating_track_id, classified_update_kwargs):
        return SimpleNamespace(id=gating_track_id)


async def test_held_fix_applied_with_its_label_is_recorded_with_labelled_activity() -> None:
    storage, metrics = RecordingFakeStorage(), FusionMetrics()
    live_recorder = recorder(storage)
    pipeline = _pipeline(_HeldFixTracker(), metrics, live_recorder)
    await _observe(pipeline, _localized_product(candidate_id="evt-held", position_m=(1.0, 0.0, 2.0)), SOLVE_ORIGIN_PYTHON_INGEST)
    await pipeline.drain()
    assert pipeline._ledger["evt-held"].state is SolveLedgerState.HELD_FOR_LABEL
    assert storage.points == []

    track = await pipeline.track_for_classified_solve(
        solve_id="evt-held",
        classified_update_kwargs=_classified_kwargs((1.0, 0.0, 2.0), label="robin", label_category="wildlife"),
    )
    await pipeline.drain()
    pipeline.close()
    assert track.id == "perch"
    assert [(point.solve_id, point.track_id) for point in storage.points] == [("evt-held", "perch")]
    [interval] = storage.intervals.values()
    assert (interval.track_id, interval.label, interval.label_category) == ("perch", "robin", "wildlife")
    assert interval.start_ns == T0_NS


async def test_classification_of_a_dropped_solve_records_its_label_aware_update(tmp_path) -> None:
    storage = RecordingFakeStorage()
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, recorder(storage), position_observation_queue_max_items=1)
    for index in range(2):
        await _observe(
            pipeline,
            _localized_product(candidate_id=f"evt-{index}", position_m=(30.0 * index, 0.0, 2.0)),
            SOLVE_ORIGIN_PYTHON_INGEST,
        )
    await pipeline.drain()
    assert pipeline._ledger["evt-0"].state is SolveLedgerState.DROPPED_QUEUE_FULL
    track = await pipeline.track_for_classified_solve(
        solve_id="evt-0", classified_update_kwargs=_classified_kwargs((0.0, 0.0, 2.0))
    )
    await pipeline.drain()
    pipeline.close()
    assert sorted(point.solve_id for point in storage.points) == ["evt-0", "evt-1"]
    assert any(i.track_id == track.id and i.label == "drone" for i in storage.intervals.values())
