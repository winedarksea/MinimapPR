"""HassBridge: the outbound Home Assistant MQTT publisher.

Structural template is ``EffectorManager`` (core/effectors/registry.py): an
optional subsystem that is fully dormant when unconfigured, a single named
background task whose per-iteration exceptions never kill the loop, and a
module-level ``_build_transport`` factory as the monkeypatch seam for tests.

The one deliberate divergence from ``EffectorManager._poll_loop``: this loop
publishes a full snapshot immediately after connecting rather than sleeping
first, because a freshly-connected HA needs state now, not one interval from now.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from minimappr.core.hass.discovery import PAYLOAD_NOT_AVAILABLE
from minimappr.core.hass.ledger import HassDiscoveryLedger
from minimappr.core.hass.models import HassBridgeConfig, HassBridgeMetrics
from minimappr.core.hass.outbound import OutboundQueue
from minimappr.core.hass.reconcile import PurgeResult, purge_discovery, reconcile_discovery
from minimappr.core.hass.state_mapper import HassStateMapper, HassStateSnapshot
from minimappr.core.hass.transport import (
    MqttPublish,
    MqttTransport,
    MqttTransportConfig,
    MqttWill,
    with_reconnect_jitter as _with_jitter,
)

logger = logging.getLogger(__name__)

LiveCallback = Callable[[dict], Awaitable[None]]
LiveEventSubscribe = Callable[[Callable[[dict], None]], Callable[[], None]]
"""Attaches a live-event sink and returns the matching unsubscribe."""
StateSnapshotProvider = Callable[[], Awaitable[HassStateSnapshot]]

ConnectionState = str  # disabled | disconnected | connecting | connected | error

_DROP_LOG_EVERY = 100


def _build_transport(config: HassBridgeConfig) -> MqttTransport | None:
    """Construct the MQTT client for this config, or None if unavailable.

    Module-level factory, mirroring ``effectors/registry.py:_build_driver`` — it
    is the monkeypatch seam every bridge test substitutes, which is what lets
    phases 1-7 be fully testable with no MQTT client installed at all.
    """
    from minimappr.core.hass.aiomqtt_transport import AiomqttTransport, aiomqtt_available

    if not aiomqtt_available():
        logger.warning(
            "hass bridge enabled but the aiomqtt package is not installed; "
            "install the 'hass' extra to enable MQTT publishing"
        )
        return None
    return AiomqttTransport(
        MqttTransportConfig(
            host=config.mqtt_host,
            port=config.mqtt_port,
            username=config.mqtt_username,
            password=config.mqtt_password,
            client_id=config.mqtt_client_id,
            keepalive_seconds=config.mqtt_keepalive_seconds,
            tls_enabled=config.mqtt_tls_enabled,
            tls_insecure=config.mqtt_tls_insecure,
            will=MqttWill(
                topic=f"{config.base_topic.strip('/')}/status",
                payload=PAYLOAD_NOT_AVAILABLE,
                retain=True,
            ),
        )
    )


class HassBridge:
    def __init__(
        self,
        *,
        config: HassBridgeConfig,
        live_callback: LiveCallback | None = None,
        subscribe_to_live_events: LiveEventSubscribe | None = None,
    ) -> None:
        self._config = config
        self._subscribe_to_live_events = subscribe_to_live_events
        self._unsubscribe_from_live_events: Callable[[], None] | None = None
        self._live_callback = live_callback
        self._mapper = HassStateMapper(config)
        self._ledger = HassDiscoveryLedger(config.discovery_ledger_path)
        self._inbound: asyncio.Queue[dict] = asyncio.Queue(maxsize=config.queue_size)
        self._outbound = OutboundQueue(
            maxsize=config.queue_size,
            min_interval_seconds=config.publish_min_interval_seconds,
        )
        self._metrics = HassBridgeMetrics()
        self._transport: MqttTransport | None = None
        self._task: asyncio.Task[None] | None = None
        self._snapshot_provider: StateSnapshotProvider | None = None
        self._connection_state: ConnectionState = "disabled" if not config.enabled else "disconnected"
        self._connected_since_ns: int | None = None
        self._last_connect_error: str | None = None
        self._last_publish_ns: int | None = None
        self._last_reconcile_ns: int | None = None
        self._reconcile_requested = True

    # -- accessors ----------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def config(self) -> HassBridgeConfig:
        return self._config

    @property
    def metrics(self) -> HassBridgeMetrics:
        return self._sync_metrics()

    @property
    def discovery_purged(self) -> bool:
        return self._ledger.discovery_purged

    @property
    def connection_state(self) -> ConnectionState:
        return self._connection_state

    @property
    def transport_name(self) -> str | None:
        return self._transport.name if self._transport is not None else None

    @property
    def mapper(self) -> HassStateMapper:
        """Exposed for the rules handler's topic guard, which needs the same
        ``base_topic`` normalization the bridge publishes under."""
        return self._mapper

    def status(self) -> dict[str, object]:
        from minimappr.core.hass.aiomqtt_transport import aiomqtt_available

        return {
            "enabled": self._config.enabled,
            "connection_state": self._connection_state,
            "transport": self.transport_name,
            "transport_available": aiomqtt_available(),
            "mqtt_host": self._config.mqtt_host,
            "mqtt_port": self._config.mqtt_port,
            "mqtt_tls_enabled": self._config.mqtt_tls_enabled,
            "discovery_prefix": self._config.discovery_prefix,
            "base_topic": self._config.base_topic,
            "device_id": self._config.device_id,
            "connected_since_ns": self._connected_since_ns,
            "last_connect_error": self._last_connect_error,
            "last_publish_ns": self._last_publish_ns,
            "last_reconcile_ns": self._last_reconcile_ns,
            "queue_depth": self._outbound.depth,
            "queue_capacity": self._outbound.capacity,
            "discovery_entity_count": len(self._ledger.entries()),
            "discovery_purged": self._ledger.discovery_purged,
            "published_state_topic_count": self._outbound.published_state_topic_count,
            "metrics": self._sync_metrics().as_dict(),
        }

    def set_state_snapshot_provider(self, provider: StateSnapshotProvider | None) -> None:
        """Late-bound, mirroring ``EffectorManager.set_target_zone_resolver``:
        the provider needs runtime state that does not exist at build time."""
        self._snapshot_provider = provider

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if not self._config.enabled:
            # Fully dormant: no task, no queues drained, no ledger touched.
            self._set_connection_state("disabled")
            return
        self._ledger.load()
        if self._task is not None and not self._task.done():
            return
        # Subscribed exactly as long as the publisher task that drains the queue
        # exists; otherwise the queue fills up and counts every event as a drop.
        if self._subscribe_to_live_events is not None and self._unsubscribe_from_live_events is None:
            self._unsubscribe_from_live_events = self._subscribe_to_live_events(self.handle_live_event)
        self._task = asyncio.create_task(self._publish_loop(), name="hass-publisher")

    def _detach_from_live_events(self) -> None:
        unsubscribe, self._unsubscribe_from_live_events = self._unsubscribe_from_live_events, None
        if unsubscribe is not None:
            unsubscribe()

    def _discard_inbound(self) -> None:
        while not self._inbound.empty():
            self._inbound.get_nowait()

    async def stop(self, *, flush_timeout_seconds: float | None = None) -> None:
        """``flush_timeout_seconds``: first send what is already queued, for at
        most this long. Server shutdown needs it: the alerts of calls the fusion
        node releases then are queued after the publisher's last cycle."""
        self._detach_from_live_events()
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if flush_timeout_seconds is not None:
            await self._send_queued(flush_timeout_seconds)
        self._discard_inbound()
        transport = self._transport
        if transport is not None:
            # Graceful shutdown: say offline explicitly rather than relying on the
            # LWT, which only fires on an *ungraceful* disconnect. Skipped after a
            # purge, which must leave the broker holding nothing of ours.
            if not self._ledger.discovery_purged:
                with contextlib.suppress(Exception):
                    await transport.publish(self._mapper.availability(online=False))
            with contextlib.suppress(Exception):
                await transport.disconnect()
        self._transport = None
        self._set_connection_state("disabled" if not self._config.enabled else "disconnected")

    async def _send_queued(self, timeout_seconds: float) -> None:
        self._drain_inbound()
        try:
            async with asyncio.timeout(timeout_seconds):
                await self._flush_outbound()
        except TimeoutError:
            logger.warning("hass bridge could not send everything queued within %.1f s", timeout_seconds)
        if self._outbound.depth and self._config.enabled:
            logger.warning("hass bridge stops with %d messages unsent", self._outbound.depth)

    # -- ingest -------------------------------------------------------------

    def handle_live_event(self, payload: dict) -> None:
        """The ``LiveEventHub`` tee sink. Synchronous, non-blocking, non-raising."""
        try:
            self._inbound.put_nowait(payload)
        except asyncio.QueueFull:
            self._count_live_event_drop()

    def enqueue(self, message: MqttPublish) -> bool:
        """Queue one message. False means dropped: queue full, or a non-blank
        while purged — refused here so no path can coalesce over a pending blank."""
        return not self._suppressed_by_purge(message) and self._outbound.enqueue(message)

    def enqueue_rule_action(self, message: MqttPublish) -> bool:
        """Queue a rule-authored publish. Synchronous: the caller is on the
        fusion hot path (see ``core/hass/rules_handler.py``)."""
        accepted = self.enqueue(message)
        if accepted:
            self._metrics.rule_actions_queued += 1
        else:
            self._metrics.rule_actions_rejected += 1
        return accepted

    def request_reconcile(self) -> None:
        """Synchronous so zone/node CRUD routes can call it without awaiting."""
        self._reconcile_requested = True

    def forget_published_state(self) -> None:
        """Drop the dedupe cache and the ledger's digests so the next reconcile
        republishes everything. Needed after retained messages are cleared on the
        broker out-of-band, which we have no way to observe."""
        self._outbound.forget_published()
        self._ledger.invalidate_digests()

    def resume_discovery(self) -> None:
        """Explicitly undo a purge: the only way discovery publishing resumes.

        Also forces a full republish, so it doubles as the recovery path after
        retained messages were cleared on the broker by hand.
        """
        self._ledger.discovery_purged = False
        self._ledger.save()
        self.forget_published_state()
        self.request_reconcile()
        self._outbound.set_priority(self._mapper.availability(online=True))

    async def purge_discovery(self) -> PurgeResult:
        """Blank every retained topic we ever published (pre-uninstall, or HA
        keeps the entities forever). Persisted, and sticks (no reconcile, state,
        rule-action or birth publishes) until ``resume_discovery``. Entries whose
        blanks could not be queued stay in the ledger for a re-run."""
        result = purge_discovery(mapper=self._mapper, ledger=self._ledger, enqueue=self.enqueue)
        self._outbound.clear_published_state_topics()
        self._outbound.forget_published()
        return result

    def _suppressed_by_purge(self, message: MqttPublish) -> bool:
        """While purged only blanks (retained deletes) may reach the broker."""
        if not self._ledger.discovery_purged or (message.retain and not message.payload):
            return False
        self._metrics.messages_suppressed_purged += 1
        return True

    # -- publish loop -------------------------------------------------------

    async def _publish_loop(self) -> None:
        backoff = self._config.reconnect_backoff_initial_seconds
        while True:
            if self._transport is None:
                try:
                    connected = await self._connect_once()
                except Exception as exc:
                    # Losing this task would leave the inbound queue unread.
                    logger.warning("hass connect or first publish cycle failed", exc_info=True)
                    connected = self._transport is not None
                    if not connected:
                        self._last_connect_error = f"{type(exc).__name__}: {exc}"
                        self._set_connection_state("error")
                if not connected:
                    # Keep draining and polling into _outbound while offline;
                    # coalescing means an hour down costs one message per topic.
                    with contextlib.suppress(Exception):
                        await self._collect_pending()
                    await asyncio.sleep(_with_jitter(backoff))
                    backoff = min(backoff * 2.0, self._config.reconnect_backoff_max_seconds)
                    continue
                # _connect_once() already published a full snapshot, so fall
                # through to the sleep rather than running a second cycle now.
                backoff = self._config.reconnect_backoff_initial_seconds
                await asyncio.sleep(self._config.publish_interval_seconds)
                continue

            try:
                await self._publish_cycle_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                # One bad cycle must never kill the publisher.
                logger.warning("hass publish cycle failed", exc_info=True)
            await asyncio.sleep(self._config.publish_interval_seconds)

    async def _connect_once(self) -> bool:
        self._set_connection_state("connecting")
        transport = _build_transport(self._config)
        if transport is None:
            self._last_connect_error = "no MQTT transport available (install the 'hass' extra)"
            self._set_connection_state("error")
            return False
        try:
            await transport.connect()
        except Exception as exc:
            self._last_connect_error = f"{type(exc).__name__}: {exc}"
            self._metrics.reconnect_count += 1
            self._set_connection_state("error")
            return False

        self._transport = transport
        self._last_connect_error = None
        self._connected_since_ns = time.time_ns()
        self._metrics.reconnect_count += 1
        # A broker restart may have lost every retained message, so nothing about
        # what we sent before this connection can be assumed to still be there.
        # Ledger digests too, or discovery would never be republished.
        self.forget_published_state()
        self._set_connection_state("connected")

        if not self._ledger.discovery_purged:
            # Priority slot, not the bounded queue: an offline backlog must never
            # leave HA showing every entity unavailable.
            self._outbound.set_priority(self._mapper.availability(online=True))
        self._reconcile_requested = True
        await self._publish_cycle_once()
        return True

    async def _publish_cycle_once(self) -> None:
        """One full cycle: drain the tee, poll state, reconcile, flush.

        Exposed (underscore-private but stable) so tests can drive cycles
        deterministically instead of waiting on ``publish_interval_seconds``.
        """
        await self._collect_pending()
        await self._flush_outbound()

    async def _collect_pending(self) -> None:
        self._drain_inbound()
        if self._ledger.discovery_purged:
            return  # state/discovery would re-create deliberately purged topics
        # Taken before the poll: a request that lands during it is about an edit
        # this snapshot may not contain, so it must stay set for the next cycle.
        requested, self._reconcile_requested = self._reconcile_requested, False
        reconciled = False
        try:
            snapshot = await self._poll_snapshot()
            if snapshot is None or self._ledger.discovery_purged:  # purge may land mid-poll
                return
            if requested or self._reconcile_is_due():
                await self._reconcile(snapshot)
                reconciled = True
            for message in self._mapper.snapshot_publishes(snapshot, now_ns=time.time_ns()):
                self.enqueue(message)
        finally:
            if requested and not reconciled:
                self._reconcile_requested = True

    def _drain_inbound(self) -> None:
        """Interpret tee'd live events off the hot path."""
        while True:
            try:
                payload = self._inbound.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                self._handle_inbound_payload(payload)
            except Exception:
                logger.debug("hass bridge could not map live event", exc_info=True)

    def _handle_inbound_payload(self, payload: dict) -> None:
        event_type = str(payload.get("type") or payload.get("event_type") or "")
        if event_type == "detection":
            detection = payload.get("detection")
            if isinstance(detection, dict):
                for message in self._mapper.observe_detection(detection, now_ns=time.time_ns()):
                    self.enqueue(message)
        elif event_type == "alert":
            # Alerts arrive either flattened or nested depending on the emitter.
            alert = payload.get("alert") if isinstance(payload.get("alert"), dict) else payload
            for message in self._mapper.alert_publish(alert):
                self.enqueue(message)
        elif event_type in ("zone_updated", "zone_deleted", "node_updated", "node_deleted"):
            self._reconcile_requested = True

    async def _poll_snapshot(self) -> "HassStateSnapshot | None":
        """Zone occupancy, node health and metrics are never broadcast, so they
        are polled rather than tee'd."""
        provider = self._snapshot_provider
        if provider is None:
            return None
        try:
            return await provider()
        except Exception:
            logger.warning("hass state snapshot provider failed", exc_info=True)
            return None

    def _reconcile_is_due(self) -> bool:
        if self._last_reconcile_ns is None:
            return True
        elapsed_s = (time.time_ns() - self._last_reconcile_ns) / 1e9
        return elapsed_s >= self._config.reconcile_interval_seconds

    async def _reconcile(self, snapshot: HassStateSnapshot) -> None:
        reconcile_discovery(
            mapper=self._mapper,
            ledger=self._ledger,
            enqueue=self.enqueue,
            zones=snapshot.zones,
            nodes=snapshot.nodes,
        )
        self._last_reconcile_ns = time.time_ns()
        self._metrics.reconcile_count += 1
        await self._broadcast_status()

    async def _flush_outbound(self) -> None:
        """Publish everything ``OutboundQueue`` says is ready this cycle.

        Stops at the first failure: ``_publish_one`` has already torn the session
        down by then, so the failed message and the rest of the batch (already
        drained from the queue) are requeued, in order, for the next connection.
        """
        ready = self._outbound.collect_ready(now_ns=time.time_ns())
        for index, message in enumerate(ready):
            # Re-checked per message: a purge can land during an earlier await,
            # and the rest of this batch predates it.
            if self._suppressed_by_purge(message):
                continue
            try:
                is_sent = await self._publish_one(message)
            except asyncio.CancelledError:
                # stop() cancels the publisher mid-batch and then flushes; a
                # repeat of the one in flight beats losing the batch.
                self._outbound.requeue_unsent(ready[index:])
                raise
            if not is_sent:
                self._outbound.requeue_unsent(ready[index:])
                return

    async def _publish_one(self, message: MqttPublish) -> bool:
        transport = self._transport
        if transport is None:
            return False
        try:
            await transport.publish(message)
        except Exception as exc:
            self._metrics.messages_failed += 1
            self._last_connect_error = f"publish failed: {type(exc).__name__}: {exc}"
            # Treat a publish failure as a lost session: the loop reconnects and
            # republishes from a cleared dedupe cache rather than assuming the
            # broker still holds what we thought we sent.
            with contextlib.suppress(Exception):
                await transport.disconnect()
            self._transport = None
            self._connected_since_ns = None
            self._set_connection_state("error")
            return False

        self._metrics.messages_published += 1
        self._last_publish_ns = time.time_ns()
        self._outbound.record_published(message, now_ns=self._last_publish_ns)
        return True

    # -- status -------------------------------------------------------------

    def _set_connection_state(self, state: ConnectionState) -> None:
        if state == self._connection_state:
            return
        self._connection_state = state
        if state != "connected":
            self._connected_since_ns = None
        # Broadcast on transition only; a per-cycle status event would be noise.
        if self._live_callback is not None:
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(
                    self._broadcast_status(), name="hass-status-broadcast"
                )

    async def _broadcast_status(self) -> None:
        if self._live_callback is None:
            return
        payload = {
            # Both keys: the frontend LiveEvent enum is tagged on "type", while
            # older consumers and the REST-shaped paths read "event_type".
            "type": "hass_status",
            "event_type": "hass_status",
            "status": self.status(),
        }
        try:
            await self._live_callback(payload)
        except Exception:
            logger.debug("hass status broadcast failed", exc_info=True)

    def _count_live_event_drop(self) -> None:
        """Drop-newest on a full inbound queue.

        A dropped detection is a lost impulse, not self-healing state, so the
        counter is surfaced in the status endpoint rather than only logged.
        """
        self._metrics.live_events_dropped += 1
        total = self._metrics.live_events_dropped
        if total == 1 or total % _DROP_LOG_EVERY == 0:
            logger.warning("hass bridge dropped a live event (queue full, %d total)", total)

    def _sync_metrics(self) -> HassBridgeMetrics:
        """Fold the queue's own counters into the reported metrics.

        ``OutboundQueue`` owns coalescing/dedupe/drop accounting because it is
        where those decisions are made; the bridge is just the reporting surface.
        """
        self._metrics.messages_dropped_queue_full = self._outbound.dropped_count
        self._metrics.messages_coalesced = self._outbound.coalesced_count
        self._metrics.messages_suppressed_unchanged = self._outbound.suppressed_unchanged_count
        return self._metrics
