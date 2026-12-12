"""Event-only Rust solves wait for their covering render under the hold rule.

``core/position_observation_event_solve_hold.py``: a neighbour's event-only fix
that gates only a labelled perched robin is held until the render repeating its
solve id is classified, a fuller re-solve of the same window supersedes it
(dropped: the re-solve reaches the tracker itself), or the held-fix deadline
applies it geometry-only. A later window's render never releases it: renders
complete out of window order with more than one fusion worker.
"""

from __future__ import annotations

import asyncio

from minimappr.config import Settings
from minimappr.core.fusion_node import FusionMetrics
from minimappr.core.localized_render_handoff_hooks import (
    SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER,
    SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION,
)
from minimappr.core.position_observation_pipeline import SolveLedgerState
from minimappr.core.tracking import TrackManager
from tests.test_position_observation_pipeline import T0_NS, _localized_product, _observe, _pipeline
from tests.test_position_observation_review_fixes import ROBIN, THRUSH, _bird_kwargs, _perched_robin

SECOND_NS = 1_000_000_000
CLUSTER = "cluster-1"
NEIGHBOUR_FIX_M = (0.3, 0.0, 3.0)
# The hold ships off (position_observation_config.py); these tests exercise it on.
HOLD_ON = {"position_observation_event_solve_hold_enabled": True}


async def _observe_rust(pipeline, solve_id: str, origin: str, *, event_time_ns: int = T0_NS, position_m=NEIGHBOUR_FIX_M):
    product = _localized_product(
        candidate_id=f"cand-{solve_id}-{origin}", position_m=position_m, solve_id=solve_id,
        cluster_id=CLUSTER, event_time_ns=event_time_ns,
    )
    await _observe(pipeline, product, origin)
    await pipeline.drain()


async def _held_event_fix():
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, **HOLD_ON)
    await _perched_robin(tracker)
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION)
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL
    assert (await tracker.snapshot())[0].update_count == 1
    return tracker, metrics, pipeline


async def test_covering_render_label_resolves_the_held_event_fix_once() -> None:
    tracker, metrics, pipeline = await _held_event_fix()
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    assert metrics.position_observations_duplicate_solve == 1
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL
    track = await pipeline.track_for_classified_solve(
        solve_id="evt-1", classified_update_kwargs=_bird_kwargs(NEIGHBOUR_FIX_M, ROBIN, T0_NS)
    )
    assert track is not None and track.update_count == 2
    assert metrics.position_observations_held_applied_with_label == 1


async def test_covering_render_with_a_contradicting_label_keeps_the_fix_off_the_perch() -> None:
    """The case the hold exists for: a neighbour's event fix must not move the perched robin."""
    settings = {"tracking_species_log_odds_enabled": True}
    tracker, metrics = TrackManager(Settings(**settings)), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, **settings, **HOLD_ON)
    await tracker.update_with_classification(**_bird_kwargs((0.0, 0.0, 3.0), ROBIN, T0_NS - 4 * SECOND_NS))
    robin = await tracker.update_with_classification(**_bird_kwargs((0.2, 0.0, 3.0), ROBIN, T0_NS - 2 * SECOND_NS))
    robin_position = robin.position_m
    neighbour_m = (3.0, 0.0, 3.0)
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION, position_m=neighbour_m)
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER, position_m=neighbour_m)
    thrush = await pipeline.track_for_classified_solve(
        solve_id="evt-1", classified_update_kwargs=_bird_kwargs(neighbour_m, THRUSH, T0_NS)
    )
    tracks = {track.id: track for track in await tracker.snapshot()}
    assert thrush.id != robin.id and thrush.label == THRUSH
    assert tracks[robin.id].label == ROBIN and tracks[robin.id].position_m == robin_position


async def test_an_out_of_order_later_render_leaves_it_held_for_its_own_render() -> None:
    """fusion_worker_count=2: render W2 completes before W1's covering render."""
    tracker, metrics, pipeline = await _held_event_fix()
    await _observe_rust(
        pipeline, "evt-2", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER, event_time_ns=T0_NS + 3 * SECOND_NS, position_m=(9.0, 9.0, 3.0)
    )
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL
    assert metrics.position_observations_held_applied_geometry_only == 0
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    track = await pipeline.track_for_classified_solve(
        solve_id="evt-1", classified_update_kwargs=_bird_kwargs(NEIGHBOUR_FIX_M, ROBIN, T0_NS)
    )
    assert track is not None and track.update_count == 2
    assert metrics.position_observations_held_applied_with_label == 1


async def test_with_no_covering_render_the_deadline_applies_it_geometry_only() -> None:
    settings = {"position_observation_held_fix_max_wait_seconds": 0.05, **HOLD_ON}
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics, **settings)
    await _perched_robin(tracker)
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION)
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL
    await asyncio.sleep(0.2)
    await pipeline.drain()
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.APPLIED
    assert metrics.position_observations_held_applied_geometry_only == 1


async def test_a_fuller_resolve_of_the_same_window_supersedes_the_held_fix() -> None:
    tracker, metrics, pipeline = await _held_event_fix()
    await _observe_rust(pipeline, "evt-1-fuller", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_DROPPED
    assert metrics.position_observations_held_dropped == 1
    assert metrics.position_observations_held_applied_geometry_only == 0


async def test_another_streams_render_and_an_older_render_leave_it_held() -> None:
    tracker, metrics, pipeline = await _held_event_fix()
    other = _localized_product(
        candidate_id="other", position_m=(9.0, 9.0, 3.0), solve_id="evt-other", cluster_id=CLUSTER,
        reporting_node_id="node-b", event_time_ns=T0_NS + 3 * SECOND_NS,
    )
    await _observe(pipeline, other, SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER)
    await _observe_rust(pipeline, "evt-0", SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER, event_time_ns=T0_NS - SECOND_NS)
    await pipeline.drain()
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.HELD_FOR_LABEL


async def test_the_shipped_default_applies_event_fixes_at_once() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics)
    await _perched_robin(tracker)
    await _observe_rust(pipeline, "evt-1", SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION)
    assert pipeline._ledger["evt-1"].state is SolveLedgerState.APPLIED
    assert metrics.position_observations_held_for_label == 0
