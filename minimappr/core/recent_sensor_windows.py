"""A node's most recent buffered audio, with its place in the sample stream."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SampleStreamPosition:
    """Where a window starts in its sensor's stream. Sample indices compare only
    within one ``stream_epoch``; a buffer that re-anchors starts a new one."""

    stream_epoch: int
    start_sample_index: int


@dataclass(frozen=True, slots=True)
class RecentSensorWindows:
    """Each sensor's buffer tail, its coverage mask and position, all from one
    snapshot and trimmed to a common length."""

    windows: dict[str, np.ndarray]
    coverage: dict[str, np.ndarray]
    positions: dict[str, SampleStreamPosition]
    sample_rate_hz: int
    latest_end_ns: int


__all__ = ["RecentSensorWindows", "SampleStreamPosition"]
