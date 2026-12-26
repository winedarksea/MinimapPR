"""The running server's state, as a route handler reaches it."""

from __future__ import annotations

from typing import Any

from fastapi import Request


def require_state(request: Request) -> Any:
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state
