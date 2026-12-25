"""Home Assistant bridge HTTP surface: status, republish, purge, reconcile.

Which process owns the MQTT client:

- combined role (Python ingest or Rust sidecar): this process;
- split api + ingest (Python ingest): the ingest process only. The API process
  has no bridge and forwards these routes to it;
- api role without a Python ingest worker (Rust backend): nobody. There is no
  tracker to publish from, and the status says so.

The ingest process listens on every interface for nodes, and MinimapPR has no
login of its own: what protects a route is the address its process is bound to.
An API process bound to loopback (behind an authenticating reverse proxy, say)
must not be bypassed through the ingest port, so the ingest process then answers
these routes for loopback callers only.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from minimappr.api.ingest_worker_proxy import proxy_json_to_python_worker, should_proxy_ingest_to_python_worker
from minimappr.models import HassBridgeStatusResponse

logger = logging.getLogger(__name__)

HASS_ROUTE_PREFIX = "/api/v1/integrations/hass"
_RECONCILE_FORWARDER_STATE_ATTRIBUTE = "hass_reconcile_forwarder"


@dataclass(frozen=True, slots=True)
class HassForwardingConfig:
    """How long the API process waits for the ingest process, per request kind."""

    # The Settings page polls every 5 s; a slower answer would pile up requests.
    status_timeout_seconds: float = 4.0
    action_timeout_seconds: float = 10.0
    reconcile_timeout_seconds: float = 3.0


HASS_FORWARDING_CONFIG = HassForwardingConfig()


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse_callers_the_api_address_would_exclude(request: Request) -> None:
    settings = getattr(request.app.state, "settings", None)
    if settings is None or settings.process_role != "ingest" or not _is_loopback_host(settings.host):
        return
    if request.client is None or not _is_loopback_host(request.client.host):
        raise HTTPException(status_code=403, detail="Home Assistant control is limited to this host")


hass_router = APIRouter(
    prefix=HASS_ROUTE_PREFIX,
    dependencies=[Depends(_refuse_callers_the_api_address_would_exclude)],
)


def _require_state(request: Request) -> Any:
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state


def _bridge_lives_in_ingest_process(state: Any) -> bool:
    return getattr(state, "hass_bridge", None) is None and should_proxy_ingest_to_python_worker(state)


async def _forward(state: Any, *, method: str, action: str, timeout_seconds: float) -> dict | list:
    return await proxy_json_to_python_worker(
        state,
        method=method,
        endpoint_path=f"{HASS_ROUTE_PREFIX}/{action}",
        timeout_seconds=timeout_seconds,
    )


@hass_router.get("/status", response_model=HassBridgeStatusResponse)
async def hass_status(request: Request) -> Any:
    """Live bridge state; ``connection_state="disabled"`` (not a 404) when no
    bridge exists, so the Settings page always has something to render.

    In split mode an unreachable ingest process is a 503: this process cannot
    know the state, and "disabled" would be a wrong answer.
    """
    state = _require_state(request)
    bridge = getattr(state, "hass_bridge", None)
    if bridge is not None:
        return bridge.status()
    if _bridge_lives_in_ingest_process(state):
        return await _forward(
            state,
            method="GET",
            action="status",
            timeout_seconds=HASS_FORWARDING_CONFIG.status_timeout_seconds,
        )
    from minimappr.core.hass.aiomqtt_transport import aiomqtt_available

    settings = state.settings
    return {
        "enabled": False,
        "connection_state": "disabled",
        "transport": None,
        "transport_available": aiomqtt_available(),
        "mqtt_host": settings.hass_mqtt_host,
        "mqtt_port": settings.hass_mqtt_port,
        "mqtt_tls_enabled": settings.hass_mqtt_tls_enabled,
        "discovery_prefix": settings.hass_discovery_prefix,
        "base_topic": settings.hass_base_topic,
        "device_id": settings.hass_device_id,
        "last_connect_error": (
            "Home Assistant is enabled, but no process in this deployment runs the bridge"
            if settings.hass_enabled
            else None
        ),
    }


def _require_hass_bridge(state: Any) -> Any:
    """503 rather than a silent success: an operator clicking "purge" needs to
    know nothing happened."""
    bridge = getattr(state, "hass_bridge", None)
    if bridge is None or not bridge.enabled:
        raise HTTPException(status_code=503, detail="The Home Assistant bridge is not enabled")
    return bridge


@hass_router.post("/republish-discovery")
async def hass_republish_discovery(request: Request) -> Any:
    """Force a full reconcile + snapshot next cycle.

    Recovery path after purging retained messages on the broker by hand: the
    ledger would otherwise consider every entity already-published and skip it.
    """
    state = _require_state(request)
    if _bridge_lives_in_ingest_process(state):
        return await _forward(
            state,
            method="POST",
            action="republish-discovery",
            timeout_seconds=HASS_FORWARDING_CONFIG.action_timeout_seconds,
        )
    bridge = _require_hass_bridge(state)
    # Also the explicit re-enable after a purge, which otherwise sticks.
    bridge.resume_discovery()
    return {"ok": True, "connection_state": bridge.connection_state}


@hass_router.post("/purge-discovery")
async def hass_purge_discovery(request: Request) -> Any:
    """Blank every retained topic we published and clear the ledger.

    Run this before uninstalling, or HA keeps the entities forever as
    permanently-unavailable rows in its registry.
    """
    state = _require_state(request)
    if _bridge_lives_in_ingest_process(state):
        return await _forward(
            state,
            method="POST",
            action="purge-discovery",
            timeout_seconds=HASS_FORWARDING_CONFIG.action_timeout_seconds,
        )
    result = await _require_hass_bridge(state).purge_discovery()
    # Not ok while any blank failed to queue (queue full): re-run to retry them.
    return {
        "ok": result.failed == 0,
        "queued_removals": result.queued,
        "failed_removals": result.failed,
    }


@hass_router.post("/reconcile")
async def hass_reconcile(request: Request) -> dict:
    """Compare the published entities with the stored nodes and zones next cycle.

    Not an error while disabled: the API process sends this after every node or
    zone edit without knowing whether the ingest process runs a bridge.
    """
    state = _require_state(request)
    request_hass_reconcile(state)
    bridge = getattr(state, "hass_bridge", None)
    return {"ok": True, "bridge_enabled": bool(bridge is not None and bridge.enabled)}


class HassReconcileForwarder:
    """Sends reconcile requests to the ingest process, off the request path.

    A burst of edits costs one request in flight plus one more afterwards, which
    is enough because a reconcile always reads the whole current state. A failed
    request is logged and not retried: the bridge reconciles when it connects
    and every ``hass_reconcile_interval_seconds``.
    """

    def __init__(self, state: Any) -> None:
        self._state = state
        self._requested = False
        self._task: asyncio.Task[None] | None = None

    def request(self) -> None:
        self._requested = True
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._send_until_settled(), name="hass-reconcile-forward")

    async def _send_until_settled(self) -> None:
        while self._requested:
            self._requested = False
            try:
                await _forward(
                    self._state,
                    method="POST",
                    action="reconcile",
                    timeout_seconds=HASS_FORWARDING_CONFIG.reconcile_timeout_seconds,
                )
            except Exception as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else f"{type(exc).__name__}: {exc}"
                # Without Home Assistant nobody misses the request.
                level = logging.WARNING if self._state.settings.hass_enabled else logging.DEBUG
                logger.log(level, "Home Assistant reconcile was not forwarded to the ingest process: %s", detail)

    async def stop(self) -> None:
        self._requested = False
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def request_hass_reconcile(state: Any) -> None:
    """Nudge the bridge after zone/node CRUD so entities appear/vanish now.

    Never blocks and never raises: a user's edit must not depend on the bridge
    or on the ingest process being up. The periodic reconcile is the safety net.
    """
    bridge = getattr(state, "hass_bridge", None)
    if bridge is not None:
        zone_matcher = getattr(state, "zone_matcher", None)
        if zone_matcher is not None:
            # Its cached zone list may predate the edit, and the reconcile that
            # read it would clear the request without seeing the new zone.
            zone_matcher.request_refresh()
        bridge.request_reconcile()
    elif _bridge_lives_in_ingest_process(state):
        forwarder = getattr(state, _RECONCILE_FORWARDER_STATE_ATTRIBUTE, None)
        if forwarder is None:
            forwarder = HassReconcileForwarder(state)
            setattr(state, _RECONCILE_FORWARDER_STATE_ATTRIBUTE, forwarder)
        forwarder.request()


async def stop_hass_reconcile_forwarding(state: Any) -> None:
    forwarder = getattr(state, _RECONCILE_FORWARDER_STATE_ATTRIBUTE, None)
    if forwarder is not None:
        delattr(state, _RECONCILE_FORWARDER_STATE_ATTRIBUTE)
        await forwarder.stop()
