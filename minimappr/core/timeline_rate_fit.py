"""Fitted sample rate of one buffer timeline (use-case plan 4F).

Mirror of ``minimappr-core/src/timeline_rate_fit.rs``; both are pinned by
``tests/fixtures/timeline_rate_fit_parity_cases.json``.

The nominal-rate timeline drifts off the packet clock at the crystal's rate
error, so without a fit a 5 ms drift slew saws it back every few minutes. The
fitter regresses packet time on sample index: frames grouped in 1 s buckets of
the node's own sample clock, each bucket kept as its lower-median frame (one
late-stamped frame never moves the fit), then an exact integer least squares
fit over the buckets of the last 60 s. The result is a line anchored at the
newest bucket: slope = ``rate_offset_ppb``, intercept = the packet clock's best
estimate there. A rate beyond ±200 ppm is a timeline break, not a crystal: it
is reported and the fitter starts over. The caller resets the fitter on a
confirmed step, a reboot, or receipt-time audio.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field

from minimappr.core.sample_timeline_mapping import (
    NANOSECONDS_PER_SECOND,
    SampleTimelineMapping,
    elapsed_ns_for_sample_delta,
    round_divide_half_away_from_zero,
)

DEFAULT_BUCKET_DURATION_NS = NANOSECONDS_PER_SECOND
DEFAULT_FIT_SPAN_NS = 60 * NANOSECONDS_PER_SECOND
DEFAULT_MINIMUM_FIT_SPAN_NS = 30 * NANOSECONDS_PER_SECOND
DEFAULT_MINIMUM_BUCKET_COUNT = 20
# ±200 ppm: well past any audio crystal (typically ±20-50 ppm).
DEFAULT_MAX_ABS_RATE_OFFSET_PPB = 200_000


@dataclass(frozen=True, slots=True)
class TimelineRateFitPolicy:
    bucket_duration_ns: int = DEFAULT_BUCKET_DURATION_NS
    fit_span_ns: int = DEFAULT_FIT_SPAN_NS
    minimum_fit_span_ns: int = DEFAULT_MINIMUM_FIT_SPAN_NS
    minimum_bucket_count: int = DEFAULT_MINIMUM_BUCKET_COUNT
    max_abs_rate_offset_ppb: int = DEFAULT_MAX_ABS_RATE_OFFSET_PPB


class TimelineRateFitOutcomeKind(str, enum.Enum):
    INSUFFICIENT_SPAN = "insufficient"
    FITTED = "fitted"
    REJECTED_RATE_OFFSET = "rejected"


@dataclass(frozen=True, slots=True)
class TimelineRateFitOutcome:
    kind: TimelineRateFitOutcomeKind
    # FITTED: the fitted timeline anchored at the newest bucket's median frame.
    mapping: SampleTimelineMapping | None = None
    # REJECTED_RATE_OFFSET: the implausible rate that was refused.
    rejected_rate_offset_ppb: int | None = None


_INSUFFICIENT = TimelineRateFitOutcome(TimelineRateFitOutcomeKind.INSUFFICIENT_SPAN)


def _samples_in_duration(duration_ns: int, sample_rate_hz: int) -> int:
    return max(1, round_divide_half_away_from_zero(duration_ns * sample_rate_hz, NANOSECONDS_PER_SECOND))


def _nominal_residual_ns(point: tuple[int, int], reference: tuple[int, int], sample_rate_hz: int) -> int:
    return point[1] - reference[1] - elapsed_ns_for_sample_delta(point[0] - reference[0], sample_rate_hz, 0)


def _bucket_median_point(points: list[tuple[int, int]], sample_rate_hz: int) -> tuple[int, int]:
    """Lower median by residual against the bucket's first frame; ties to the
    lower sample index, as the Rust sort key."""
    reference = points[0]
    ranked = sorted(points, key=lambda point: (_nominal_residual_ns(point, reference, sample_rate_hz), point[0]))
    return ranked[(len(ranked) - 1) // 2]


@dataclass(slots=True)
class TimelineRateFitter:
    policy: TimelineRateFitPolicy
    sample_rate_hz: int
    _bucket_samples: int = field(init=False)
    _fit_span_samples: int = field(init=False)
    _minimum_fit_span_samples: int = field(init=False)
    _bucket_anchor_sample_index: int | None = None
    _open_bucket_index: int | None = None
    _open_bucket_points: list[tuple[int, int]] = field(default_factory=list)
    _closed_bucket_medians: deque[tuple[int, int]] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.sample_rate_hz = max(1, int(self.sample_rate_hz))
        self._bucket_samples = _samples_in_duration(self.policy.bucket_duration_ns, self.sample_rate_hz)
        self._fit_span_samples = _samples_in_duration(self.policy.fit_span_ns, self.sample_rate_hz)
        self._minimum_fit_span_samples = _samples_in_duration(self.policy.minimum_fit_span_ns, self.sample_rate_hz)

    def reset(self) -> None:
        self._bucket_anchor_sample_index = None
        self._open_bucket_index = None
        self._open_bucket_points = []
        self._closed_bucket_medians.clear()

    def observe_frame(self, sample_index: int, packet_timestamp_ns: int) -> TimelineRateFitOutcome | None:
        """The fit attempted when this frame closed the previous bucket, else
        ``None``. A frame late for an already closed bucket is ignored."""
        point = (int(sample_index), int(packet_timestamp_ns))
        if self._bucket_anchor_sample_index is None:
            self._bucket_anchor_sample_index = point[0]
        bucket_index = (point[0] - self._bucket_anchor_sample_index) // self._bucket_samples
        if self._open_bucket_index is None:
            self._open_bucket_index = bucket_index
            self._open_bucket_points = [point]
            return None
        if bucket_index == self._open_bucket_index:
            self._open_bucket_points.append(point)
            return None
        if bucket_index < self._open_bucket_index:
            return None
        self._closed_bucket_medians.append(_bucket_median_point(self._open_bucket_points, self.sample_rate_hz))
        self._open_bucket_index = bucket_index
        self._open_bucket_points = [point]
        newest_sample_index = self._closed_bucket_medians[-1][0]
        while newest_sample_index - self._closed_bucket_medians[0][0] > self._fit_span_samples:
            self._closed_bucket_medians.popleft()
        return self._fit()

    def _fit(self) -> TimelineRateFitOutcome:
        medians = self._closed_bucket_medians
        count = len(medians)
        first, newest = medians[0], medians[-1]
        if count < max(2, self.policy.minimum_bucket_count) or newest[0] - first[0] < self._minimum_fit_span_samples:
            return _INSUFFICIENT
        sum_x = sum_r = sum_xx = sum_xr = 0
        for point in medians:
            x = point[0] - first[0]
            r = _nominal_residual_ns(point, first, self.sample_rate_hz)
            sum_x += x
            sum_r += r
            sum_xx += x * x
            sum_xr += x * r
        denominator = count * sum_xx - sum_x * sum_x
        if denominator <= 0:
            return _INSUFFICIENT
        slope_numerator = count * sum_xr - sum_x * sum_r
        # ns of residual per sample, times the rate, is exactly ppb.
        rate_offset_ppb = round_divide_half_away_from_zero(slope_numerator * self.sample_rate_hz, denominator)
        if abs(rate_offset_ppb) > self.policy.max_abs_rate_offset_ppb:
            self.reset()
            return TimelineRateFitOutcome(
                TimelineRateFitOutcomeKind.REJECTED_RATE_OFFSET, rejected_rate_offset_ppb=rate_offset_ppb
            )
        pivot_x = newest[0] - first[0]
        fitted_residual_at_pivot_ns = round_divide_half_away_from_zero(
            sum_r * denominator + slope_numerator * (count * pivot_x - sum_x),
            count * denominator,
        )
        return TimelineRateFitOutcome(
            TimelineRateFitOutcomeKind.FITTED,
            mapping=SampleTimelineMapping(
                origin_time_ns=first[1]
                + elapsed_ns_for_sample_delta(pivot_x, self.sample_rate_hz, 0)
                + fitted_residual_at_pivot_ns,
                origin_sample_index=newest[0],
                sample_rate_hz=self.sample_rate_hz,
                rate_offset_ppb=rate_offset_ppb,
            ),
        )
