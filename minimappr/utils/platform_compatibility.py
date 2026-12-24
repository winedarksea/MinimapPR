"""Names and signals that differ between Windows and POSIX.

One place, so callers do not each guess the platform.
"""

from __future__ import annotations

import os
import signal

# Windows has no SIGKILL; there SIGTERM already is the uncatchable TerminateProcess.
FORCE_KILL_SIGNAL: signal.Signals = getattr(signal, "SIGKILL", signal.SIGTERM)


def executable_file_name(base_name: str) -> str:
    """The on-disk name of a compiled executable (Cargo appends ``.exe`` on Windows)."""
    return f"{base_name}.exe" if os.name == "nt" else base_name
