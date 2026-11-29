"""Seam between ``POST /api/v1/recordings/{id}/rerender`` and the render pipeline.

The route builds a ``RecordingRenderRequest`` (``is_rerender=True``) from the
session row + stored raw audio and hands it to a registered handler; R13
registers the real pipeline. Lookup order: ``app.state.recording_rerender_handler``
(per app, what tests and the lifespan set) then the module-level registry. No
handler means the route answers 503: re-render is never silently a no-op.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from minimappr.object_render.types import RecordingRenderer, RecordingRenderRequest, RecordingRenderResult

RecordingRerenderHandler = Callable[[RecordingRenderRequest], Awaitable[RecordingRenderResult]]

APP_STATE_RERENDER_HANDLER_ATTRIBUTE = "recording_rerender_handler"

_module_rerender_handler: RecordingRerenderHandler | None = None


def register_recording_rerender_handler(handler: RecordingRerenderHandler | None, *, app_state: Any = None) -> None:
    """Register on ``app_state`` when given, else module-wide; None unregisters."""
    global _module_rerender_handler
    if app_state is not None:
        setattr(app_state, APP_STATE_RERENDER_HANDLER_ATTRIBUTE, handler)
        return
    _module_rerender_handler = handler


def resolve_recording_rerender_handler(app_state: Any) -> RecordingRerenderHandler | None:
    handler = getattr(app_state, APP_STATE_RERENDER_HANDLER_ATTRIBUTE, None)
    return handler if handler is not None else _module_rerender_handler


def rerender_handler_from_renderer(renderer: RecordingRenderer) -> RecordingRerenderHandler:
    """Adapt a blocking ``RecordingRenderer`` (C1 protocol): render runs in a worker thread."""

    async def _handler(request: RecordingRenderRequest) -> RecordingRenderResult:
        return await asyncio.to_thread(renderer.render, request)

    return _handler
