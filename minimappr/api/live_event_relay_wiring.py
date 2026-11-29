"""Single-call lifespan hooks for the ingest→API live event relay.

``main.py`` is a hot file, so the integrator's change is one call per role:

- ingest process (``lifespan``, after ``_bind_runtime_state``):
  ``detach = attach_ingest_side_live_event_relay(app.state, settings, live_hub=...)``
  and ``if detach is not None: detach()`` on shutdown.
- API process (``_api_only_lifespan``):
  ``client = start_api_side_live_event_relay(settings, live_hub=...)`` and
  ``if client is not None: await client.stop()`` on shutdown.
- module level: ``app.include_router(live_event_relay_router)``.

Both hooks return None (no-op) in combined mode or with
``live_track_publishing_enabled`` off.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from minimappr.api.live_event_relay import (
    LiveEventRelayConfig,
    LiveEventRelayOutbox,
    api_process_should_run_live_event_relay,
    ingest_process_should_run_live_event_relay,
)
from minimappr.api.live_event_relay_client import LiveEventRelayClient
from minimappr.api.live_event_relay_stream import LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE

logger = logging.getLogger(__name__)


def attach_ingest_side_live_event_relay(
    app_state: Any,
    settings: Any,
    *,
    live_hub: Any,
    config: LiveEventRelayConfig | None = None,
) -> Callable[[], None] | None:
    """Bind an outbox teed off the ingest hub; returns a detach callable or None.

    The tee captures every hub broadcast (3A's track_update/track_removed when
    its publisher broadcasts through the hub, FusionNode detections, alerts,
    entity events). A producer that does not broadcast through the hub can call
    ``app_state.live_event_relay_outbox.publish(event)`` directly instead — never
    both, or the API side sees each event twice.
    """
    if not ingest_process_should_run_live_event_relay(settings):
        return None
    outbox = LiveEventRelayOutbox(config)
    setattr(app_state, LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE, outbox)
    unsubscribe_from_live_hub = outbox.attach_to_live_hub(live_hub)
    logger.info("Live event relay outbox attached (instance %s)", outbox.instance_id)

    def detach() -> None:
        unsubscribe_from_live_hub()
        if getattr(app_state, LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE, None) is outbox:
            delattr(app_state, LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE)

    return detach


def start_api_side_live_event_relay(
    settings: Any,
    *,
    live_hub: Any,
    config: LiveEventRelayConfig | None = None,
) -> LiveEventRelayClient | None:
    """Start the API-process relay client (must run inside the event loop)."""
    if not api_process_should_run_live_event_relay(settings):
        return None
    client = LiveEventRelayClient(
        ingest_base_url=settings.ingest_base_url,
        republish=live_hub.broadcast,
        config=config,
    )
    client.start()
    logger.info("Live event relay client started against %s", settings.ingest_base_url)
    return client
