"""Sample index <-> packet time of one buffer (mirror of
``minimappr-core/src/sample_timeline_mapping.rs``).

One straight line through an origin (packet time at a sample index) with a
fitted rate offset: ``rate_offset_ppb`` is how much longer (positive) than
nominal one of the node's samples lasts on the packet clock
(``core/timeline_rate_fit.py``). Integer arithmetic, rounded half away from
zero. At ``rate_offset_ppb == 0`` both directions reduce exactly to the
nominal-rate arithmetic the buffers used before the fit existed (numerator and
denominator carry the same even factor, so no rounding boundary moves). Both
languages are pinned by ``tests/fixtures/timeline_rate_fit_parity_cases.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

NANOSECONDS_PER_SECOND = 1_000_000_000
PARTS_PER_BILLION = 1_000_000_000


def round_divide_half_away_from_zero(numerator: int, denominator: int) -> int:
    half = denominator // 2
    if numerator >= 0:
        return (numerator + half) // denominator
    return -((-numerator + half) // denominator)


def elapsed_ns_for_sample_delta(sample_index_delta: int, sample_rate_hz: int, rate_offset_ppb: int) -> int:
    """Packet-clock duration of ``sample_index_delta`` samples."""
    return round_divide_half_away_from_zero(
        sample_index_delta * NANOSECONDS_PER_SECOND * (PARTS_PER_BILLION + rate_offset_ppb),
        max(1, sample_rate_hz) * PARTS_PER_BILLION,
    )


def sample_delta_for_elapsed_ns(elapsed_ns: int, sample_rate_hz: int, rate_offset_ppb: int) -> int:
    """Samples the node counts over ``elapsed_ns`` of packet time."""
    return round_divide_half_away_from_zero(
        elapsed_ns * max(1, sample_rate_hz) * PARTS_PER_BILLION,
        NANOSECONDS_PER_SECOND * (PARTS_PER_BILLION + rate_offset_ppb),
    )


@dataclass(frozen=True, slots=True)
class SampleTimelineMapping:
    origin_time_ns: int
    origin_sample_index: int
    sample_rate_hz: int
    rate_offset_ppb: int = 0

    def time_at_sample_index_ns(self, sample_index: int) -> int:
        return self.origin_time_ns + elapsed_ns_for_sample_delta(
            sample_index - self.origin_sample_index, self.sample_rate_hz, self.rate_offset_ppb
        )

    def sample_index_at_time_ns(self, time_ns: int) -> int:
        return self.origin_sample_index + sample_delta_for_elapsed_ns(
            time_ns - self.origin_time_ns, self.sample_rate_hz, self.rate_offset_ppb
        )

    def repivoted(self, origin_sample_index: int) -> "SampleTimelineMapping":
        """Same line anchored at another index (a rate change pivots there)."""
        return replace(
            self,
            origin_time_ns=self.time_at_sample_index_ns(origin_sample_index),
            origin_sample_index=origin_sample_index,
        )
