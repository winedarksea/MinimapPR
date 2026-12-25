"""Run a real uvicorn server on its own thread, for tests about accepted sockets."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Callable

import uvicorn

WAIT_TIMEOUT_SECONDS = 10.0


def wait_until(condition: Callable[[], bool], timeout_seconds: float = WAIT_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


async def echo_length_asgi_app(scope, receive, send) -> None:
    """Answer HTTP with the received body length; accept and hold websockets."""
    if scope["type"] == "websocket":
        await receive()
        await send({"type": "websocket.accept"})
        while (message := await receive())["type"] != "websocket.disconnect":
            await send({"type": "websocket.send", "text": message.get("text") or ""})
        return
    body_length = 0
    while True:
        message = await receive()
        body_length += len(message.get("body", b""))
        if not message.get("more_body"):
            break
    payload = str(body_length).encode()
    await send(
        {"type": "http.response.start", "status": 200, "headers": [(b"content-length", str(len(payload)).encode())]}
    )
    await send({"type": "http.response.body", "body": payload})


class UvicornThreadServer:
    def __init__(self, app: Any = echo_length_asgi_app, **config_kwargs: Any) -> None:
        config_kwargs = {"lifespan": "off", "log_level": "warning", **config_kwargs, "host": "127.0.0.1", "port": 0}
        self.server = uvicorn.Server(uvicorn.Config(app, **config_kwargs))
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "UvicornThreadServer":
        self._thread.start()
        assert wait_until(lambda: self.server.started), "uvicorn did not start"
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.server.should_exit = True
        self.server.force_exit = True
        self._thread.join(WAIT_TIMEOUT_SECONDS)

    def connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=WAIT_TIMEOUT_SECONDS)

    def accepted_sockets(self) -> list[Any]:
        """The server's side of each open connection."""
        return [
            connection.transport.get_extra_info("socket")
            for connection in list(self.server.server_state.connections)
        ]
