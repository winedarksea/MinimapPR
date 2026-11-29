"""Places stored frames on a listener sample timeline by their packet timestamps.

Sample ``k`` of the timeline is at ``start_time_ns + k / sample_rate_hz``. A
frame lands at its timestamp's sample index unless it is within the snap
tolerance of the previous frame's end, where it continues contiguously (the
rule ``ChunkedCaptureSessionBuffer`` uses), so timestamp jitter never opens
1-sample gaps while a lost packet still leaves a real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from minimappr.recording_store.raw_store_config import NANOSECONDS_PER_SECOND, ListenerTimelinePlacementConfig


def _round_divide(numerator: int, denominator: int) -> int:
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


@dataclass(frozen=True, slots=True)
class ListenerTimeline:
    start_time_ns: int
    sample_rate_hz: int

    def sample_index_for_time_ns(self, time_ns: int) -> int:
        return _round_divide((time_ns - self.start_time_ns) * self.sample_rate_hz, NANOSECONDS_PER_SECOND)

    def time_ns_for_sample_index(self, sample_index: int) -> int:
        return self.start_time_ns + _round_divide(sample_index * NANOSECONDS_PER_SECOND, self.sample_rate_hz)


@dataclass(slots=True)
class FrameTimelinePlacer:
    timeline: ListenerTimeline
    config: ListenerTimelinePlacementConfig
    _previous_frame_end_index: int | None = field(init=False, default=None)

    def place(self, start_time_ns: int, sample_count: int) -> int:
        """Timeline index of the frame's first sample (frames must be placed in file order)."""
        placed_start_index = self.timeline.sample_index_for_time_ns(start_time_ns)
        if self._previous_frame_end_index is not None:
            drift_samples = placed_start_index - self._previous_frame_end_index
            snap_tolerance_samples = max(1, int(sample_count * self.config.snap_tolerance_frame_fraction))
            if -snap_tolerance_samples < drift_samples < snap_tolerance_samples:
                placed_start_index = self._previous_frame_end_index
        self._previous_frame_end_index = placed_start_index + sample_count
        return placed_start_index
