"""Close HTTP connections whose peer has vanished or stalls a shutdown, and count the open ones.

uvicorn only times a connection out after its first response. A node that opens
a connection, gives up and loses the reset packet therefore leaves a socket that
stays open until the server runs out of file descriptors. TCP keepalive makes
the kernel probe quiet peers. A live peer's TCP stack answers however slowly its
application sends, so this never limits slow clients.

Probes only run on a quiet connection. If the peer vanishes while response data is
unacknowledged, the kernel's retransmission limit closes it instead (about 15
minutes by default on Linux).

At shutdown uvicorn waits for every request, also for one whose client stopped
sending in the middle of its body. Such a connection is closed after a while; to the
handler the client has left before its request was complete.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import socket
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from uvicorn.protocols.http.auto import AutoHTTPProtocol

from minimappr.core.server_stopping import ServerStopping

if TYPE_CHECKING:
    from uvicorn.server import ServerState

    from minimappr.config import Settings

logger = logging.getLogger(__name__)

# macOS names the idle-time option TCP_KEEPALIVE.
_IDLE_TIME_OPTION_NAMES = ("TCP_KEEPIDLE", "TCP_KEEPALIVE")

_reported_option_failures: set[str] = set()
_observed_server_states: "weakref.WeakSet[ServerState]" = weakref.WeakSet()


@dataclass(frozen=True, slots=True)
class TcpKeepaliveOptions:
    idle_seconds: int
    probe_interval_seconds: int
    probe_count: int

    @classmethod
    def from_settings(cls, settings: Settings) -> TcpKeepaliveOptions:
        return cls(
            idle_seconds=settings.tcp_keepalive_idle_seconds,
            probe_interval_seconds=settings.tcp_keepalive_probe_interval_seconds,
            probe_count=settings.tcp_keepalive_probe_count,
        )

    @property
    def dead_peer_timeout_seconds(self) -> int:
        """Longest a quiet connection outlives a peer that answers nothing at all."""
        return self.idle_seconds + self.probe_interval_seconds * self.probe_count


def enable_tcp_keepalive(accepted_socket: Any, options: TcpKeepaliveOptions) -> None:
    """Set every option this platform has; a refused one never costs the connection."""
    _set_option(accepted_socket, socket.SOL_SOCKET, "SO_KEEPALIVE", 1)
    idle_option_name = next((name for name in _IDLE_TIME_OPTION_NAMES if hasattr(socket, name)), None)
    for option_name, value in (
        (idle_option_name, options.idle_seconds),
        ("TCP_KEEPINTVL", options.probe_interval_seconds),
        ("TCP_KEEPCNT", options.probe_count),
    ):
        if option_name is not None and hasattr(socket, option_name):
            _set_option(accepted_socket, socket.IPPROTO_TCP, option_name, value)


def _set_option(accepted_socket: Any, level: int, option_name: str, value: int) -> None:
    try:
        accepted_socket.setsockopt(level, getattr(socket, option_name), value)
    except OSError as error:
        # Once per option: the cause is the platform, so every connection would repeat it.
        if option_name not in _reported_option_failures:
            _reported_option_failures.add(option_name)
            logger.warning("Could not set %s=%d on a client connection: %s", option_name, value, error)


class KeepaliveConnectionMixin:
    """Adds keepalive and connection counting to a uvicorn HTTP protocol class."""

    server_state: ServerState

    app_state: dict[str, Any]
    transport: asyncio.Transport
    cycle: Any

    def __init__(
        self,
        *args: Any,
        tcp_keepalive_options: TcpKeepaliveOptions,
        stalled_upload_wait_seconds: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._tcp_keepalive_options = tcp_keepalive_options
        self._stalled_upload_wait_seconds = stalled_upload_wait_seconds
        self._server_stopping = ServerStopping.of(self.app_state)

    def connection_made(self, transport: asyncio.Transport) -> None:
        super().connection_made(transport)  # type: ignore[misc]
        # Not counted here: a websocket upgrade hands the connection to another
        # protocol object, so this one would never see it close. uvicorn's own
        # set follows the connection through the upgrade.
        _observed_server_states.add(self.server_state)
        accepted_socket = transport.get_extra_info("socket")
        if accepted_socket is not None:
            enable_tcp_keepalive(accepted_socket, self._tcp_keepalive_options)

    def shutdown(self) -> None:
        """uvicorn calls it on every open connection when the server begins to stop."""
        super().shutdown()  # type: ignore[misc]
        self._server_stopping.begin()
        if self._request_is_incomplete():
            asyncio.get_running_loop().call_later(self._stalled_upload_wait_seconds, self._give_up_incomplete_request)

    def _request_is_incomplete(self) -> bool:
        return self.cycle is not None and self.cycle.more_body and not self.cycle.response_complete

    def _give_up_incomplete_request(self) -> None:
        if self._request_is_incomplete() and not self.transport.is_closing():
            logger.warning("Closed a connection whose request did not arrive completely before the shutdown")
            self.transport.close()


class KeepaliveHttpProtocol(KeepaliveConnectionMixin, AutoHTTPProtocol):  # type: ignore[misc, valid-type]
    """The HTTP implementation uvicorn's ``http="auto"`` picks, plus keepalive."""


def uvicorn_http_protocol(
    options: TcpKeepaliveOptions,
    protocol_class: type[KeepaliveConnectionMixin] = KeepaliveHttpProtocol,
    *,
    stalled_upload_wait_seconds: float = 8.0,
) -> Callable[..., asyncio.Protocol]:
    """Value for uvicorn's ``http=``. A partial, so uvicorn can pickle it for worker processes."""
    return functools.partial(
        protocol_class,
        tcp_keepalive_options=options,
        stalled_upload_wait_seconds=stalled_upload_wait_seconds,
    )


def open_connection_count() -> int | None:
    """Open HTTP and websocket connections in this process.

    None when no connection came through a server using this module (for example
    an app started with the plain ``uvicorn`` command), so that is not read as 0.
    """
    if not _observed_server_states:
        return None
    return sum(len(server_state.connections) for server_state in _observed_server_states)
