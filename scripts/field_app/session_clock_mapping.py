"""Map phone session time onto the Mac wall clock.

Why not ``adb shell date``: detections carry *session* time, the host
phone's CLOCK_MONOTONIC (no epoch, pauses in deep sleep), not phone wall
time, so the phone's wall-clock offset to the Mac would not help.

Method (NTP-style, one-sided): every pull records the Mac wall time just
before and just after the ``adb shell dumpsys`` call, and the picture carries
the session time at which the phone built it (top-level ``session_time_ns``).
The snapshot happened somewhere inside that bracket, so

    offset = (mac_before + mac_after) / 2 − session_time_at_snapshot
    |error| ≤ (mac_after − mac_before) / 2

Across many pulls the narrowest bracket wins (adb queueing only ever widens
it), the same lowest-RTT rule SessionClockAlignment uses on the phones.
Drift between the host crystal and the Mac (tens of ppm, i.e. ~10 ms over a
10-minute run) is far below the matching tolerance, so one offset serves the
whole session; the spread across pulls is reported so a stepped or
re-anchored session clock is visible.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PullClockSample:
    mac_before_s: float
    mac_after_s: float
    session_time_s: float

    @property
    def half_width_s(self) -> float:
        return (self.mac_after_s - self.mac_before_s) / 2.0

    @property
    def offset_s(self) -> float:
        return (self.mac_before_s + self.mac_after_s) / 2.0 - self.session_time_s


@dataclass(frozen=True)
class ClockOffsetEstimate:
    """``mac_time_s = session_time_s + offset_s``, good to ± ``half_width_s``."""

    offset_s: float
    half_width_s: float
    sample_count: int
    offset_spread_s: float
    method: str

    def mac_time_s(self, session_time_s: float) -> float:
        return session_time_s + self.offset_s


METHOD_PULL_BRACKET = "pull_bracket"
METHOD_MANUAL = "manual"


def estimate_session_to_mac_offset(samples: list[PullClockSample]) -> ClockOffsetEstimate | None:
    usable = [sample for sample in samples if sample.mac_after_s >= sample.mac_before_s]
    if not usable:
        return None
    best = min(usable, key=lambda sample: sample.half_width_s)
    offsets = [sample.offset_s for sample in usable]
    return ClockOffsetEstimate(
        offset_s=best.offset_s,
        half_width_s=best.half_width_s,
        sample_count=len(usable),
        offset_spread_s=max(offsets) - min(offsets),
        method=METHOD_PULL_BRACKET,
    )


def manual_offset(offset_s: float, half_width_s: float) -> ClockOffsetEstimate:
    return ClockOffsetEstimate(offset_s=offset_s, half_width_s=half_width_s, sample_count=0, offset_spread_s=0.0, method=METHOD_MANUAL)
