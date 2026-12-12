"""Live track publisher (use-case plan 3A): flat ``track_update`` / ``track_removed``
events on the live channel at solve rate.

The position-observation drain calls ``publish_track`` each time a solve moves
or labels a track, and ``track_retracted`` when it retracts a provisional
track. Storage, rules and federation are untouched: they keep reading the
tracker snapshot on their own cadence.

Provisional: a track the tracker reports hidden (``is_track_hidden``), i.e.
one ``snapshot`` leaves out of storage, rules and federation because it has no
label the reporting policy trusts yet (an unclassified track started by a bare
fix, or a species belief still below the display threshold). It is published,
flagged ``provisional``, only when ``live_track_provisional_tracks_visible_enabled``.
A published track that becomes unpublishable (hidden while provisional tracks
are not shown) is announced ``retracted``.

Removal: ``track_removed`` goes out only for track ids this publisher sent, on
retract, on the tracker dropping or reaping the track, or after
``stale_after_seconds`` with no update (the tracker only ages tracks when a new
fix arrives, so a target that flew out of range would otherwise linger).

Rate limit: an update inside ``publish_min_interval_seconds`` of the last one
is held back, and the removal sweep publishes the track's latest state once
the interval has passed, so the last fix of a burst still reaches the map.

Never blocks the caller: ``publish_track`` builds the payload (the tracker
mutates ``TrackState`` in place, so it must be captured now) and appends it to
a bounded drop-oldest buffer; one background task awaits the hub broadcast,
whose per-client send timeout would otherwise stall the drain.

Removals are kept apart from that buffer, one per track id, until a broadcast
of them succeeds: the publisher forgets a track when it removes it, so a
removal lost to the drop-oldest buffer or a failed broadcast would otherwise
leave a ghost on every map. Updates flush before removals, so a removal never
overtakes the track's own last update. Pending removals are bounded by
``publish_queue_max_items``: past it the oldest pending removal is dropped and
counted (``track_removals_dropped_queue_full``), so a ghost is still possible
under a sustained broadcast outage, but never silent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from minimappr.api.live_track_event_shapes import (
    TrackRemovalReason,
    build_track_removed_event,
    build_track_update_event,
)
from minimappr.core.fast_target_tracking_settings import (
    DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS,
    DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS,
    DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS,
    DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS,
)
from minimappr.models import GeoPoint, TrackStatus

logger = logging.getLogger(__name__)

LiveBroadcast = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class LiveTrackPublisherConfig:
    publishing_enabled: bool = False
    provisional_tracks_visible: bool = False
    publish_min_interval_seconds: float = DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS
    stale_after_seconds: float = DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS
    removal_sweep_interval_seconds: float = DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS
    publish_queue_max_items: int = DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS

    def __post_init__(self) -> None:
        if self.publish_min_interval_seconds < 0.0:
            raise ValueError("live_track_publish_min_interval_seconds must be >= 0")
        if self.stale_after_seconds <= 0.0:
            raise ValueError("live_track_stale_after_seconds must be > 0")
        if self.removal_sweep_interval_seconds <= 0.0:
            raise ValueError("live_track_removal_sweep_interval_seconds must be > 0")
        if self.publish_queue_max_items < 1:
            raise ValueError("live_track_publish_queue_max_items must be >= 1")


def live_track_publisher_config_from_settings(settings: Any) -> LiveTrackPublisherConfig:
    return LiveTrackPublisherConfig(
        publishing_enabled=bool(settings.live_track_publishing_enabled),
        provisional_tracks_visible=bool(settings.live_track_provisional_tracks_visible_enabled),
        publish_min_interval_seconds=float(settings.live_track_publish_min_interval_seconds),
        stale_after_seconds=float(settings.live_track_stale_after_seconds),
        removal_sweep_interval_seconds=float(settings.live_track_removal_sweep_interval_seconds),
        publish_queue_max_items=int(settings.live_track_publish_queue_max_items),
    )


@dataclass(slots=True)
class _PublishedTrackRecord:
    # (provisional, label, status) last sent: a change bypasses the rate limit.
    published_signature: tuple[bool, str, str]
    last_published_monotonic_s: float
    # Last time a solve touched the track (published or rate-limited): the stale clock.
    last_touched_monotonic_s: float
    last_update_ns: int
    # A rate-limited update not yet sent: the sweep publishes the latest state.
    has_unsent_update: bool = False


@dataclass(slots=True)
class _PendingRemoval:
    payload: dict[str, Any]
    # A broadcast of this removal already failed once: the next attempt is a retry.
    failed_before: bool = False


@dataclass(slots=True)
class LiveTrackPublisherCounters:
    track_updates_published: int = 0
    track_updates_rate_limited: int = 0
    track_removals_published: int = 0
    broadcasts_dropped_queue_full: int = 0
    broadcasts_failed: int = 0
    # Removals retried after a failed broadcast, and removals discarded because
    # more tracks awaited removal than ``publish_queue_max_items``.
    track_removals_retried: int = 0
    track_removals_dropped_queue_full: int = 0


class LiveTrackPublisher:
    """Turns tracker changes into live events; see the module docstring."""

    def __init__(
        self,
        *,
        config: LiveTrackPublisherConfig,
        tracker_provider: Callable[[], Any],
        local_to_geo: Callable[[tuple[float, float, float]], GeoPoint],
        broadcast: LiveBroadcast,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        # Read per call: tests and runtime rebinding may replace the tracker.
        self._tracker_provider = tracker_provider
        # The tracker fills TrackState.position_geo only in the periodic
        # housekeeping pass (never for hidden tracks), so each live update
        # converts its own fresh position_m.
        self._local_to_geo = local_to_geo
        self._broadcast = broadcast
        self._monotonic_clock = monotonic_clock
        self._published_tracks: dict[str, _PublishedTrackRecord] = {}
        self._pending_broadcasts: deque[dict[str, Any]] = deque()
        # track id -> its track_removed payload, until a broadcast of it succeeds.
        self._pending_removals: dict[str, _PendingRemoval] = {}
        self._pending_broadcast_signal: asyncio.Event | None = None
        self._sender_task: asyncio.Task | None = None
        self.counters = LiveTrackPublisherCounters()

    @property
    def enabled(self) -> bool:
        return self._config.publishing_enabled

    def published_track_ids(self) -> list[str]:
        return sorted(self._published_tracks)

    # -- hooks (sync, cheap, never raise into the drain) -------------------------

    def publish_track(self, track_id: str | None) -> None:
        """A solve moved or labelled ``track_id``: publish its current state."""
        if not self._config.publishing_enabled or track_id is None:
            return
        try:
            self._publish_track_state(track_id)
        except Exception:  # noqa: BLE001 - a publisher bug must not stop the tracker drain
            logger.exception("live track publish failed", extra={"track_id": track_id})

    def track_retracted(self, track_id: str | None) -> None:
        """The tracker ended a provisional track that should never have been shown."""
        if not self._config.publishing_enabled or track_id is None:
            return
        self._publish_removal(track_id, TrackRemovalReason.RETRACTED)

    # -- state ----------------------------------------------------------------------

    def _publish_track_state(self, track_id: str) -> None:
        tracker = self._tracker_provider()
        track = tracker.observed_track(track_id)
        if track is None or track.status == TrackStatus.DROPPED.value:
            self._publish_removal(track_id, TrackRemovalReason.DROPPED)
            return
        provisional = bool(tracker.is_track_hidden(track_id))
        if provisional and not self._config.provisional_tracks_visible:
            self._publish_removal(track_id, TrackRemovalReason.RETRACTED)
            return
        now_s = self._monotonic_clock()
        signature = (provisional, str(track.label), str(track.status))
        record = self._published_tracks.get(track_id)
        # A fresh state supersedes a removal not yet delivered for this id.
        self._pending_removals.pop(track_id, None)
        if record is not None:
            record.last_touched_monotonic_s = now_s
            record.last_update_ns = int(track.last_seen_ns)
            within_interval = now_s - record.last_published_monotonic_s < self._config.publish_min_interval_seconds
            if within_interval and record.published_signature == signature:
                record.has_unsent_update = True
                self.counters.track_updates_rate_limited += 1
                return
        self._published_tracks[track_id] = _PublishedTrackRecord(
            published_signature=signature,
            last_published_monotonic_s=now_s,
            last_touched_monotonic_s=now_s,
            last_update_ns=int(track.last_seen_ns),
        )
        x_m, y_m, z_m = (float(axis_m) for axis_m in track.position_m)
        track_with_fresh_geo = track.model_copy(update={"position_geo": self._local_to_geo((x_m, y_m, z_m))})
        self._enqueue_broadcast(build_track_update_event(track_with_fresh_geo, provisional=provisional))
        self.counters.track_updates_published += 1

    def _publish_removal(self, track_id: str, reason: TrackRemovalReason) -> None:
        record = self._published_tracks.pop(track_id, None)
        if record is None:
            # Never sent: the map has nothing to delete.
            return
        self._pending_removals.pop(track_id, None)
        if len(self._pending_removals) >= self._config.publish_queue_max_items:
            del self._pending_removals[next(iter(self._pending_removals))]
            self.counters.track_removals_dropped_queue_full += 1
        self._pending_removals[track_id] = _PendingRemoval(
            build_track_removed_event(track_id, reason=reason, last_update_ns=record.last_update_ns)
        )
        self.counters.track_removals_published += 1
        self._signal_sender()

    def sweep_published_tracks(self) -> None:
        """Remove published tracks the tracker dropped/reaped or no solve touched
        lately; publish the held-back latest state of rate-limited ones."""
        if not self._published_tracks:
            return
        tracker = self._tracker_provider()
        now_s = self._monotonic_clock()
        for track_id, record in list(self._published_tracks.items()):
            track = tracker.observed_track(track_id)
            if track is None or track.status == TrackStatus.DROPPED.value:
                self._publish_removal(track_id, TrackRemovalReason.DROPPED)
            elif now_s - record.last_touched_monotonic_s > self._config.stale_after_seconds:
                self._publish_removal(track_id, TrackRemovalReason.STALE)
            elif (
                record.has_unsent_update
                and now_s - record.last_published_monotonic_s >= self._config.publish_min_interval_seconds
            ):
                self._publish_track_state(track_id)

    # -- delivery -------------------------------------------------------------------

    def _enqueue_broadcast(self, payload: dict[str, Any]) -> None:
        if len(self._pending_broadcasts) >= self._config.publish_queue_max_items:
            self._pending_broadcasts.popleft()
            self.counters.broadcasts_dropped_queue_full += 1
        self._pending_broadcasts.append(payload)
        self._signal_sender()

    def _signal_sender(self) -> None:
        self._ensure_sender_running()
        assert self._pending_broadcast_signal is not None
        self._pending_broadcast_signal.set()

    def _ensure_sender_running(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            return
        # Created lazily: the publisher is built before the event loop runs.
        self._pending_broadcast_signal = asyncio.Event()
        self._sender_task = asyncio.get_running_loop().create_task(
            self._run_sender(), name="live-track-publisher"
        )

    async def _run_sender(self) -> None:
        signal = self._pending_broadcast_signal
        assert signal is not None
        next_sweep_s = self._monotonic_clock() + self._config.removal_sweep_interval_seconds
        while True:
            try:
                await asyncio.wait_for(signal.wait(), timeout=self._config.removal_sweep_interval_seconds)
            except asyncio.TimeoutError:
                pass
            signal.clear()
            if self._monotonic_clock() >= next_sweep_s:
                try:
                    self.sweep_published_tracks()
                except Exception:  # noqa: BLE001 - keep delivering updates even if a sweep fails
                    logger.exception("live track removal sweep failed")
                next_sweep_s = self._monotonic_clock() + self._config.removal_sweep_interval_seconds
            await self._flush_pending_broadcasts()
            if not self._published_tracks and not self._pending_broadcasts and not self._pending_removals:
                # Nothing left to sweep: stop; the next publish restarts the task.
                return

    async def _flush_pending_broadcasts(self) -> None:
        while self._pending_broadcasts:
            payload = self._pending_broadcasts.popleft()
            try:
                await self._broadcast(payload)
            except Exception:  # noqa: BLE001 - one failed broadcast must not end delivery
                self.counters.broadcasts_failed += 1
                logger.warning("live track broadcast failed", exc_info=True)
        await self._flush_pending_removals()

    async def _flush_pending_removals(self) -> None:
        """One attempt per pending removal; a failed one stays for the next flush."""
        for track_id, pending in list(self._pending_removals.items()):
            if pending.failed_before:
                self.counters.track_removals_retried += 1
            try:
                await self._broadcast(pending.payload)
            except Exception:  # noqa: BLE001 - retried on the next flush or sweep
                self.counters.broadcasts_failed += 1
                pending.failed_before = True
                logger.warning("live track removal broadcast failed; will retry", exc_info=True)
                continue
            # Identity check: a newer removal of this id queued during the await stays.
            if self._pending_removals.get(track_id) is pending:
                del self._pending_removals[track_id]

    async def flush(self) -> None:
        """Deliver everything pending now (tests, shutdown)."""
        await self._flush_pending_broadcasts()

    def close(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            self._sender_task.cancel()
        self._pending_broadcasts.clear()
        self._pending_removals.clear()
