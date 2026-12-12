"""Plan 3A: live ``track_update`` / ``track_removed`` from the position-observation drain.

Runs a real TrackManager behind the P5 pipeline; the hub broadcast is a list sink
(or a never-returning coroutine, to prove the drain never waits on delivery).
"""

from __future__ import annotations

import asyncio

import pytest

from minimappr.config import Settings
from minimappr.core.fusion_node import FusionMetrics
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.live_track_publisher import (
    LiveTrackPublisher,
    LiveTrackPublisherConfig,
    live_track_publisher_config_from_settings,
)
from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_PYTHON_INGEST
from minimappr.core.position_observation_config import position_observation_config_from_settings
from minimappr.core.position_observation_pipeline import PositionObservationPipeline
from minimappr.core.tracking import TrackManager
from minimappr.models import GeoPoint, TrackStatus
from tests.test_position_observation_pipeline import T0_NS, _classified_kwargs, _localized_product

RATE_LIMIT_SECONDS = 0.25
SITE_FRAME = LocalCoordinateFrame(origin=GeoPoint(lat=40.0, lon=-105.0, alt_m=1600.0), mode="flat")


class _ManualClock:
    def __init__(self) -> None:
        self.now_s = 1000.0

    def __call__(self) -> float:
        return self.now_s


class _Harness:
    def __init__(self, *, provisional_visible: bool = False, enabled: bool = True, broadcast=None, **config) -> None:
        self.tracker = TrackManager(Settings())
        self.metrics = FusionMetrics()
        self.events: list[dict] = []
        self.clock = _ManualClock()

        async def record(payload: dict) -> None:
            self.events.append(payload)

        self.publisher = LiveTrackPublisher(
            config=LiveTrackPublisherConfig(
                publishing_enabled=enabled,
                provisional_tracks_visible=provisional_visible,
                publish_min_interval_seconds=RATE_LIMIT_SECONDS,
                **config,
            ),
            tracker_provider=lambda: self.tracker,
            local_to_geo=SITE_FRAME.local_to_geo,
            broadcast=broadcast or record,
            monotonic_clock=self.clock,
        )
        self.pipeline = PositionObservationPipeline(
            config=position_observation_config_from_settings(Settings()),
            tracker_provider=lambda: self.tracker,
            metrics_provider=lambda: self.metrics,
            live_track_publisher=self.publisher,
        )

    async def observe(self, candidate_id: str, position_m, *, event_time_ns: int = T0_NS) -> None:
        await self.pipeline.observe_localized_solve(
            localized_product=_localized_product(
                candidate_id=candidate_id, position_m=position_m, event_time_ns=event_time_ns
            ),
            reporting_modality="localized",
            solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
        )
        await self.pipeline.drain()
        await self.publisher.flush()

    async def classify(self, solve_id: str, position_m, **kwargs):
        track = await self.pipeline.track_for_classified_solve(
            solve_id=solve_id, classified_update_kwargs=_classified_kwargs(position_m, **kwargs)
        )
        await self.publisher.flush()
        return track

    def of_type(self, event_type: str) -> list[dict]:
        return [event for event in self.events if event["type"] == event_type]

    def close(self) -> None:
        self.pipeline.close()


async def test_disabled_publisher_emits_nothing() -> None:
    harness = _Harness(enabled=False, provisional_visible=True)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    await harness.classify("evt-1", (10.0, 0.0, 2.0))
    assert harness.events == []
    harness.close()


async def test_unclassified_track_waits_for_its_label_when_provisional_tracks_are_hidden() -> None:
    harness = _Harness(provisional_visible=False)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    assert harness.events == []  # hidden track: nothing to show yet

    track = await harness.classify("evt-1", (10.0, 0.0, 2.0))
    [update] = harness.of_type("track_update")
    assert update["track_id"] == track.id
    assert update["provisional"] is False
    assert update["label"] == "drone" and update["label_category"] == "aircraft"
    assert "track" not in update and "id" not in update  # flat shape, canonical names only
    harness.close()


async def test_provisional_track_is_published_flagged_then_confirmed_by_its_label() -> None:
    harness = _Harness(provisional_visible=True)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    [provisional_update] = harness.of_type("track_update")
    assert provisional_update["provisional"] is True
    assert provisional_update["label_category"] is None

    # Same instant: the label transition bypasses the per-track rate limit.
    await harness.classify("evt-1", (10.0, 0.0, 2.0))
    first, labelled = harness.of_type("track_update")
    assert labelled["track_id"] == first["track_id"]
    assert labelled["provisional"] is False
    harness.close()


async def test_live_updates_carry_the_fresh_geo_position_of_each_fix() -> None:
    # The tracker only fills position_geo in the 15 s housekeeping pass (and
    # never for hidden tracks), so the publisher converts position_m itself.
    harness = _Harness(provisional_visible=True)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    harness.clock.now_s += 1.0
    await harness.observe("evt-2", (12.0, 0.0, 2.0), event_time_ns=T0_NS + 1_000_000_000)
    first, moved = harness.of_type("track_update")
    assert first["track_id"] == moved["track_id"]
    for update in (first, moved):
        expected = SITE_FRAME.local_to_geo(tuple(update["position_m"])).model_dump(mode="json")
        assert update["position_geo"] == expected
    assert moved["position_geo"]["lon"] > first["position_geo"]["lon"]
    harness.close()


async def test_updates_for_one_track_are_rate_limited_by_config() -> None:
    harness = _Harness(provisional_visible=True)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    # Second fix confirms the track: a status change is published at once.
    await harness.observe("evt-2", (10.1, 0.0, 2.0), event_time_ns=T0_NS + 100_000_000)
    assert [event["status"] for event in harness.of_type("track_update")] == ["tentative", "confirmed"]

    harness.clock.now_s += RATE_LIMIT_SECONDS / 2
    await harness.observe("evt-3", (10.2, 0.0, 2.0), event_time_ns=T0_NS + 200_000_000)
    assert len(harness.of_type("track_update")) == 2
    assert harness.publisher.counters.track_updates_rate_limited == 1

    harness.clock.now_s += RATE_LIMIT_SECONDS
    await harness.observe("evt-4", (10.3, 0.0, 2.0), event_time_ns=T0_NS + 300_000_000)
    updates = harness.of_type("track_update")
    assert len(updates) == 3
    assert updates[-1]["sensor_count"] == 4  # carries the latest state, not the suppressed one
    harness.close()


async def test_the_sweep_publishes_the_last_rate_limited_update_of_a_burst() -> None:
    harness = _Harness(provisional_visible=True)
    await harness.observe("evt-1", (10.0, 0.0, 2.0))
    await harness.observe("evt-2", (10.1, 0.0, 2.0), event_time_ns=T0_NS + 100_000_000)
    harness.clock.now_s += RATE_LIMIT_SECONDS / 2
    await harness.observe("evt-3", (10.2, 0.0, 2.0), event_time_ns=T0_NS + 200_000_000)
    assert len(harness.of_type("track_update")) == 2  # evt-3 held back

    harness.publisher.sweep_published_tracks()  # still inside the interval: nothing
    await harness.publisher.flush()
    assert len(harness.of_type("track_update")) == 2

    harness.clock.now_s += RATE_LIMIT_SECONDS
    harness.publisher.sweep_published_tracks()
    await harness.publisher.flush()
    updates = harness.of_type("track_update")
    assert len(updates) == 3
    assert updates[-1]["last_update_ns"] == T0_NS + 200_000_000  # the held-back fix reached the map
    harness.publisher.sweep_published_tracks()  # sent once only
    await harness.publisher.flush()
    assert len(harness.of_type("track_update")) == 3
    harness.close()


async def test_retracted_provisional_track_is_removed_from_the_live_map() -> None:
    harness = _Harness(provisional_visible=True)
    await harness.observe("evt-noise", (5.0, 5.0, 1.0))
    [update] = harness.of_type("track_update")
    await harness.pipeline.classification_found_nothing_trackable("evt-noise")
    await harness.publisher.flush()
    [removed] = harness.of_type("track_removed")
    assert removed["track_id"] == update["track_id"]
    assert removed["reason"] == "retracted"
    assert harness.publisher.published_track_ids() == []
    harness.close()


async def test_retracting_a_never_published_track_emits_nothing() -> None:
    harness = _Harness(provisional_visible=False)
    await harness.observe("evt-noise", (5.0, 5.0, 1.0))
    await harness.pipeline.classification_found_nothing_trackable("evt-noise")
    await harness.publisher.flush()
    assert harness.events == []
    harness.close()


async def test_sweep_removes_stale_and_dropped_tracks() -> None:
    harness = _Harness(provisional_visible=True, stale_after_seconds=5.0)
    await harness.observe("evt-a", (10.0, 0.0, 2.0))
    await harness.observe("evt-b", (300.0, 0.0, 2.0))
    track_a_id, track_b_id = (event["track_id"] for event in harness.of_type("track_update"))

    harness.tracker.observed_track(track_b_id).status = TrackStatus.DROPPED.value
    harness.publisher.sweep_published_tracks()
    harness.clock.now_s += 6.0
    harness.publisher.sweep_published_tracks()
    await harness.publisher.flush()
    reasons = {event["track_id"]: event["reason"] for event in harness.of_type("track_removed")}
    assert reasons == {track_b_id: "dropped", track_a_id: "stale"}
    harness.close()


async def test_failed_track_removed_broadcast_is_resent() -> None:
    delivered: list[dict] = []
    removal_attempts = 0

    async def flaky_broadcast(payload: dict) -> None:
        nonlocal removal_attempts
        if payload["type"] == "track_removed":
            removal_attempts += 1
            if removal_attempts == 1:
                raise ConnectionError("hub fan-out failed")
        delivered.append(payload)

    harness = _Harness(provisional_visible=True, broadcast=flaky_broadcast)
    await harness.observe("evt-noise", (5.0, 5.0, 1.0))
    await harness.pipeline.classification_found_nothing_trackable("evt-noise")
    await harness.publisher.flush()
    assert [event["type"] for event in delivered] == ["track_update"]
    assert harness.publisher.counters.broadcasts_failed == 1

    await harness.publisher.flush()
    assert [event["type"] for event in delivered] == ["track_update", "track_removed"]
    assert harness.publisher.counters.track_removals_retried == 1
    await harness.publisher.flush()
    assert len(delivered) == 2  # delivered once, not again
    harness.close()


async def test_failed_removal_superseded_by_a_new_update_is_forgotten() -> None:
    removals_fail = True
    delivered: list[dict] = []

    async def broadcast(payload: dict) -> None:
        if payload["type"] == "track_removed" and removals_fail:
            raise ConnectionError("hub fan-out failed")
        delivered.append(payload)

    harness = _Harness(provisional_visible=True, broadcast=broadcast, stale_after_seconds=5.0)
    await harness.observe("evt-a", (10.0, 0.0, 2.0))
    [update] = [event for event in delivered if event["type"] == "track_update"]
    harness.clock.now_s += 6.0
    harness.publisher.sweep_published_tracks()  # stale removal
    await harness.publisher.flush()
    assert harness.publisher.counters.broadcasts_failed == 1

    # The track is touched again before the retry: the update replaces the removal.
    harness.publisher.publish_track(update["track_id"])
    removals_fail = False
    await harness.publisher.flush()
    assert [event["type"] for event in delivered] == ["track_update", "track_update"]
    assert harness.publisher._pending_removals == {}
    assert harness.publisher.counters.track_removals_retried == 0
    harness.close()


async def test_removal_is_not_lost_to_the_drop_oldest_update_buffer() -> None:
    harness = _Harness(provisional_visible=True, publish_queue_max_items=1)
    await harness.observe("evt-noise", (5.0, 5.0, 1.0))
    await harness.pipeline.classification_found_nothing_trackable("evt-noise")
    # Updates of an unrelated track overflow the one-slot update buffer before any flush.
    for index in range(3):
        harness.clock.now_s += RATE_LIMIT_SECONDS * 2
        await _observe_without_flush(harness, f"evt-far-{index}", (300.0 + index * 0.1, 0.0, 2.0), T0_NS + index * 10**8)
    await harness.publisher.flush()
    [removed] = harness.of_type("track_removed")
    assert removed["reason"] == "retracted"
    harness.close()


async def test_drain_never_waits_on_a_stalled_broadcast() -> None:
    never_set = asyncio.Event()

    async def stalled_broadcast(payload: dict) -> None:
        await never_set.wait()

    harness = _Harness(provisional_visible=True, broadcast=stalled_broadcast, publish_queue_max_items=2)
    for index in range(4):
        harness.clock.now_s += RATE_LIMIT_SECONDS * 2
        await asyncio.wait_for(
            _observe_without_flush(harness, f"evt-{index}", (10.0 + index * 0.1, 0.0, 2.0), T0_NS + index * 10**8),
            timeout=1.0,
        )
    assert harness.metrics.position_observations_applied == 4
    assert harness.publisher.counters.track_updates_published == 4
    # The sender is stuck on the first payload; the bounded buffer drops the oldest of the rest.
    await asyncio.sleep(0)
    assert harness.publisher.counters.broadcasts_dropped_queue_full >= 1
    harness.close()


async def _observe_without_flush(harness: _Harness, candidate_id: str, position_m, event_time_ns: int) -> None:
    await harness.pipeline.observe_localized_solve(
        localized_product=_localized_product(candidate_id=candidate_id, position_m=position_m, event_time_ns=event_time_ns),
        reporting_modality="localized",
        solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
    )
    await harness.pipeline.drain()


async def test_background_sender_delivers_without_explicit_flush() -> None:
    harness = _Harness(provisional_visible=True)
    await _observe_without_flush(harness, "evt-1", (10.0, 0.0, 2.0), T0_NS)
    for _ in range(10):
        if harness.events:
            break
        await asyncio.sleep(0)
    assert [event["type"] for event in harness.events] == ["track_update"]
    harness.close()


def test_config_reads_the_0b_flags_and_rejects_bad_tuning() -> None:
    config = live_track_publisher_config_from_settings(
        Settings(live_track_publishing_enabled=True, live_track_provisional_tracks_visible_enabled=True)
    )
    assert config.publishing_enabled and config.provisional_tracks_visible
    assert not live_track_publisher_config_from_settings(Settings()).publishing_enabled
    with pytest.raises(ValueError):
        LiveTrackPublisherConfig(publish_queue_max_items=0)
    with pytest.raises(ValueError):
        LiveTrackPublisherConfig(stale_after_seconds=0.0)
