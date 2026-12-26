"""Tells the parts of a server that it is stopping, before it waits for its open requests.

uvicorn waits for every open request and only then starts the shutdown of the app.
That must not be cut short, because a cancelled write stays half done. Instead what
nobody needs any more ends by itself at the first sign: reads end
(``api/client_disconnect.py``), uploads that do not go on are given up
(``core/tcp_keepalive.py``), and the cameras are let go (``do_first``).

One per server. The app's lifespan puts it into the state that uvicorn hands to
every connection and request.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

logger = logging.getLogger(__name__)

SERVER_STOPPING_STATE_KEY = "server_stopping"


class ServerStopping:
    def __init__(self) -> None:
        self._began = asyncio.Event()
        self._first_steps: list[Callable[[], Awaitable[None]]] = []
        self._running_first_steps: list[asyncio.Task[None]] = []

    @classmethod
    def of(cls, server_state: MutableMapping[str, Any]) -> ServerStopping:
        """The one of this server; made here when the app has no lifespan."""
        return server_state.setdefault(SERVER_STOPPING_STATE_KEY, cls())

    def do_first(self, step: Callable[[], Awaitable[None]]) -> None:
        """Run `step` as soon as the server begins to stop, beside its open requests."""
        self._first_steps.append(step)

    def begin(self) -> None:
        if self._began.is_set():
            return
        self._began.set()
        self._running_first_steps = [asyncio.ensure_future(step()) for step in self._first_steps]

    async def wait(self) -> None:
        await self._began.wait()

    async def first_steps_done(self) -> None:
        for outcome in await asyncio.gather(*self._running_first_steps, return_exceptions=True):
            if isinstance(outcome, Exception):
                logger.error("A first step of the shutdown failed", exc_info=outcome)
