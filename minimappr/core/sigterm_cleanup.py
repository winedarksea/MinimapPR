"""Lets ``finally`` blocks run when the process is told to stop with SIGTERM.

uvicorn shuts the app down on SIGTERM, then restores the previous handler and
raises the signal again. With the default handler that ends the process inside
``uvicorn.run``, so nothing after it runs.
"""

from __future__ import annotations

import contextlib
import signal
import threading
from typing import Iterator


class _SigtermReceived(SystemExit):
    """A SystemExit because asyncio passes that on instead of treating it as a task's error."""


class SigtermCleanup:
    def __init__(self) -> None:
        self._deferring = False
        self._received_while_deferring = False

    def _handle(self, _signal_number: int, _frame: object) -> None:
        if self._deferring:
            self._received_while_deferring = True
            return
        raise _SigtermReceived

    @contextlib.contextmanager
    def deferred(self) -> Iterator[None]:
        """Hold SIGTERM back, so a child is never started without its handle being kept."""
        self._deferring = True
        try:
            yield
        finally:
            self._deferring = False
        if self._received_while_deferring:
            raise _SigtermReceived


@contextlib.contextmanager
def cleanup_on_sigterm() -> Iterator[SigtermCleanup]:
    """Unwind the block on SIGTERM, then end the process by that signal as before."""
    cleanup = SigtermCleanup()
    if threading.current_thread() is not threading.main_thread():
        yield cleanup  # Python only allows signal handlers in the main thread
        return
    previous_handler = signal.signal(signal.SIGTERM, cleanup._handle)
    try:
        yield cleanup
    except _SigtermReceived:
        # Not an exit code of our own: service managers count only the signal as a clean stop.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.raise_signal(signal.SIGTERM)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler if previous_handler is not None else signal.SIG_DFL)
