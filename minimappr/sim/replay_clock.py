"""Packet time, clock class and receipt time for each re-cut replay frame.

A replay must reach the clock-trust decision the live capture reached
(``core/cross_node_timing_trust.py``): a FREE_RUNNING node is untrusted across
nodes when its packet time is more than the trust limit from server receipt.
Replay runs hours or months after the capture, so the server wall clock cannot
be the receipt time. The bundle's WAV timeline can: a capture extracts audio
by the buffer timeline over the server-side capture window, so the WAV time of
a sample is what the server saw it as. Each replay frame therefore carries the
node's recorded packet time (from the bundle's frame timing table) and is
judged against its WAV time as receipt.

A bundle with no recorded clock class: a simulator bundle's world clocks are
disciplined (``minimappr-sim`` ``DISCIPLINED_TIME_QUALITY``), so it replays as
GPS_LOCKED. A real capture written before the frame timing table existed
(``calibration/bundle.py`` ``node_frame_timing``) says nothing about its
clocks; replaying it needs an explicit ``unreported_time_quality`` rather than
a silent guess.
"""

from __future__ import annotations

import bisect
from typing import NamedTuple

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.models import TimeQuality

NANOSECONDS_PER_SECOND = 1_000_000_000
# Clock class the simulator stamps on every frame (minimappr-sim bundle/packet_timing.rs).
SIMULATOR_TIME_QUALITY = TimeQuality.GPS_LOCKED


class UnreportedBundleClockError(ValueError):
    """A real capture records no clock class and the caller named none."""


class ReplayFrameClock(NamedTuple):
    packet_start_time_ns: int
    time_quality: str
    receipt_time_ns: int


def is_simulator_bundle(bundle: CalibrationBundle) -> bool:
    return "simulator" in bundle.manifest


def unreported_clock_class(bundle: CalibrationBundle, explicit: TimeQuality | None) -> TimeQuality | None:
    """Class for frames that record none: the caller's, else a simulator's, else unknown (None)."""
    if explicit is not None:
        return explicit
    return SIMULATOR_TIME_QUALITY if is_simulator_bundle(bundle) else None


def replay_frame_clock(
    *,
    table: NodeFrameTimingTable | None,
    sample_offset: int,
    sample_rate_hz: int,
    wav_time_ns: int,
    unreported_time_quality: TimeQuality | None,
    node_id: str,
) -> ReplayFrameClock:
    """Clock of the replay frame whose first sample is WAV sample ``sample_offset``."""
    packet_start_time_ns = wav_time_ns
    recorded_time_quality: str | None = None
    if table is not None and table.frames:
        offsets = [frame.sample_offset for frame in table.frames]
        recorded = table.frames[max(0, bisect.bisect_right(offsets, sample_offset) - 1)]
        elapsed_ns = round((sample_offset - recorded.sample_offset) * NANOSECONDS_PER_SECOND / sample_rate_hz)
        packet_start_time_ns = recorded.start_time_ns + elapsed_ns
        recorded_time_quality = recorded.time_quality
    if recorded_time_quality is None:
        if unreported_time_quality is None:
            raise UnreportedBundleClockError(
                f"node {node_id}: the bundle records no clock class; pass unreported_time_quality"
            )
        recorded_time_quality = unreported_time_quality.value
    return ReplayFrameClock(packet_start_time_ns, recorded_time_quality, wav_time_ns)
