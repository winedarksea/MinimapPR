"""A real uvicorn server in the event loop of the test, and a client that only asks."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import uvicorn

START_DEADLINE_S = 5.0


@contextlib.asynccontextmanager
async def listening_server(
    served_app, *, start_deadline_s: float = START_DEADLINE_S, **config
) -> AsyncIterator[tuple[uvicorn.Server, asyncio.Task, int]]:
    options = {"lifespan": "off", "log_level": "warning", **config}
    server = uvicorn.Server(uvicorn.Config(served_app, host="127.0.0.1", port=0, **options))
    serving = asyncio.create_task(server.serve())
    async with asyncio.timeout(start_deadline_s):
        while not server.started:
            await asyncio.sleep(0.01)
    try:
        yield server, serving, server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = server.force_exit = True
        await serving


async def ask(port: int, path: str) -> asyncio.StreamWriter:
    _, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: test\r\n\r\n".encode())
    await writer.drain()
    return writer
