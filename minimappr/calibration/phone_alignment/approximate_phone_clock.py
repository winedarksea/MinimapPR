"""Millisecond-level phone time from AudioRecord timestamps: where to look, never a result."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.capture_breaks import CaptureBreak, CaptureTimestamp, segment_sample_ranges

_NANOSECONDS_PER_SECOND = 1e9
# Timestamps closer together than this give a rate worse than the nominal one.
_MINIMUM_RATE_FIT_SPAN_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class _SegmentLine:
    first_sample: int
    end_sample: int
    reference_sample: float
    nano_at_reference: float
    nano_per_sample: float

    def nano_at(self, sample: float) -> float:
        return self.nano_at_reference + (sample - self.reference_sample) * self.nano_per_sample

    def sample_at(self, nano_time: float) -> float:
        return self.reference_sample + (nano_time - self.nano_at_reference) / self.nano_per_sample


def _median_slope(x: NDArray[np.float64], y: NDArray[np.float64], nominal: float) -> float:
    """Medians, because ``breaks_from_timestamps`` leaves a stray timestamp in the
    stretch: least squares would turn it into milliseconds of clock error."""
    half = x.shape[0] // 2
    run = x[half:] - x[: x.shape[0] - half]
    rise = y[half:] - y[: x.shape[0] - half]
    moved = run > 0
    return float(np.median(rise[moved] / run[moved])) if np.any(moved) else nominal


class ApproximatePhoneClock:
    """capture sample <-> System.nanoTime, one line per continuous capture stretch."""

    def __init__(
        self,
        timestamps: Sequence[CaptureTimestamp],
        breaks: Sequence[CaptureBreak],
        sample_rate_hz: int,
        total_samples: int,
    ) -> None:
        nominal = _NANOSECONDS_PER_SECOND / sample_rate_hz
        frames = np.asarray([stamp.frame_position for stamp in timestamps], dtype=np.float64)
        origin_nano = timestamps[0].nano_time
        nanos = np.asarray([stamp.nano_time - origin_nano for stamp in timestamps], dtype=np.float64)
        self._origin_nano = origin_nano
        self._lines: list[_SegmentLine] = []
        for first, end in segment_sample_ranges(breaks, total_samples):
            inside = (frames >= first) & (frames <= end)
            if not np.any(inside):
                # No timestamp in this stretch: the nearest one is off by at most the lost time.
                inside = np.zeros(frames.shape[0], dtype=bool)
                inside[int(np.argmin(np.abs(frames - 0.5 * (first + end))))] = True
            x, y = frames[inside], nanos[inside]
            slope = nominal
            if np.ptp(x) >= _MINIMUM_RATE_FIT_SPAN_SECONDS * sample_rate_hz:
                slope = _median_slope(x, y, nominal)
            centre = float(x.mean())
            self._lines.append(_SegmentLine(first, end, centre, float(np.median(y - (x - centre) * slope)), slope))

    def nano_time_at_sample(self, sample: float) -> float:
        line = min(self._lines, key=lambda item: max(item.first_sample - sample, sample - item.end_sample, 0.0))
        return self._origin_nano + line.nano_at(sample)

    def sample_at_nano_time(self, nano_time: float) -> float:
        relative = nano_time - self._origin_nano
        candidates = [(line.sample_at(relative), line) for line in self._lines]
        return min(
            candidates, key=lambda item: max(item[1].first_sample - item[0], item[0] - item[1].end_sample, 0.0)
        )[0]
