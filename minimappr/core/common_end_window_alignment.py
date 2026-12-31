"""Put windows that end at the same timestamp on one common sample grid."""

from __future__ import annotations

import numpy as np


def zero_fill_missing_window_starts(windows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extend every window at its *start* to the longest window's length.

    Only for windows read to the same packet-timeline end time: a shorter one
    is missing its oldest audio (a rebooted or re-anchored node, or history
    already pruned), so filling there keeps every sample at its own time. The
    fill is zeros, which is also ``False`` in a coverage mask.
    """
    if not windows:
        return {}
    common_size = max(window.size for window in windows.values())
    return {
        sensor_id: window if window.size == common_size else np.pad(window, (common_size - window.size, 0))
        for sensor_id, window in windows.items()
    }


__all__ = ["zero_fill_missing_window_starts"]
