"""The one place that loads ONNX Runtime, with its usage reports to Microsoft off.

``minimappr/__init__.py`` sets ``ORT_DISABLE_TELEMETRY``, which the Linux and macOS builds read on
import. The Windows builds ignore it: they write Windows trace events until told not to by a call.
"""

from __future__ import annotations

import os
from types import ModuleType

# The values ONNX Runtime itself accepts (telemetry_environment.h); any other one allows the reports.
_REPORTS_OFF_VALUES = frozenset({"1", "true", "yes", "on", "y"})


def import_onnxruntime() -> ModuleType:
    """``import onnxruntime``, late because it is heavy; raises ImportError where it is not installed."""
    import onnxruntime  # noqa: PLC0415

    if os.environ.get("ORT_DISABLE_TELEMETRY", "").strip().lower() in _REPORTS_OFF_VALUES:
        # On every call: a Windows trace session that starts later turns the events on again.
        onnxruntime.disable_telemetry_events()
    return onnxruntime
