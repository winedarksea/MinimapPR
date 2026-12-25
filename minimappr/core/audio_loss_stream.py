"""What the audio loss tracker remembers per node, and how a frame's position is read."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossWindow,
    ObservedFrame,
    PositionSource,
)

# Counters a sender may wrap at, smallest first. Firmware sends 64-bit ones.
WRAP_MODULI: dict[PositionSource, tuple[int, ...]] = {
    PositionSource.SAMPLE_INDEX: (1 << 32,),
    PositionSource.SEQUENCE: (1 << 16, 1 << 32),
    PositionSource.CAPTURE_TIME: (),
}


@dataclass(slots=True)
class ReportedSilence:
    outage_id: str
    resumed_monotonic_seconds: float | None = None
    # The silence itself, once it ended.
    silence: LossWindow | None = None


@dataclass(slots=True)
class MissingAudio:
    outage_id: str
    window: LossWindow
    opened_monotonic_seconds: float
    missing: list[tuple[int, int]]
    missing_frames: int | None
    units_per_second: float
    reported_as_ongoing: bool

    def fill(self, start: int, end: int) -> None:
        remaining: list[tuple[int, int]] = []
        filled = False
        for missing_start, missing_end in self.missing:
            if end <= missing_start or start >= missing_end:
                remaining.append((missing_start, missing_end))
                continue
            filled = True
            if missing_start < start:
                remaining.append((missing_start, start))
            if end < missing_end:
                remaining.append((end, missing_end))
        if filled:
            self.missing = remaining
            if self.missing_frames:
                self.missing_frames -= 1

    def lost_seconds(self) -> float:
        return sum(end - start for start, end in self.missing) / self.units_per_second


@dataclass(slots=True)
class NodeStream:
    source: PositionSource
    next_position: int
    units_per_second: float
    wrap_modulus: int | None
    last_sequence: int | None
    boot_session: str
    boot_id: int | None
    started_monotonic_seconds: float
    # The newest arrival, whatever its position.
    last_arrival_ns: int
    last_arrival_monotonic_seconds: float
    # The frame with the newest position.
    capture_end_ns: int
    diagnostics: dict[str, Any] | None
    previous_boot: tuple[str, int | None] | None = None
    # The last break in uploads, and the position live audio had when it ended.
    # A node sends what it still holds first, however long that takes, so until
    # the stream reaches that position any gap belongs to this break. Infinite
    # after a server restart: only the wall clock says how long that took, and it
    # may have been changed. There the lag below shows when the backlog is through.
    pause: LossWindow | None = None
    pause_start_position: int = 0
    pause_end_position: float = 0.0
    # Since a server restart: the least that arrivals trailed the positions (offset
    # unknown), since when, and what it would be had the break lasted as long as
    # the wall clock says.
    least_lag_seconds: float = math.inf
    least_lag_since_seconds: float = 0.0
    wall_clock_lag_seconds: float | None = None
    # Since when only positions far behind the newest have arrived.
    far_behind_since_seconds: float | None = None
    gaps: list[MissingAudio] | None = None
    reported_silence: ReportedSilence | None = None
    # For a stream carried over from an earlier process, until its next audio.
    server_stopped_ns: int | None = None
    start_uncertain_seconds: float = 0.0
    times_uncertain: bool = False


def frame_position(frame: ObservedFrame) -> tuple[PositionSource, int, int, float]:
    """(source, start, end, units per second) of the frame in the node's stream."""
    if frame.start_sample_index is not None and frame.end_sample_index is not None:
        return PositionSource.SAMPLE_INDEX, frame.start_sample_index, frame.end_sample_index, frame.sample_rate_hz
    if frame.sequence is not None:
        frames_per_second = frame.sample_rate_hz / max(1, frame.sample_count)
        return PositionSource.SEQUENCE, frame.sequence, frame.sequence + 1, frames_per_second
    return PositionSource.CAPTURE_TIME, frame.capture_start_ns, frame.capture_end_ns, NANOSECONDS_PER_SECOND


def boot_id_of(timing_diagnostics: dict[str, Any] | None) -> int | None:
    transport_health = timing_diagnostics.get("transport_health") if timing_diagnostics else None
    return transport_health.get("boot_id") if isinstance(transport_health, dict) else None


def is_same_boot(session: str, boot_id: int | None, other_session: str, other_boot_id: int | None) -> bool:
    # The boot count alone repeats after a power cut; the random id tells those
    # apart, but not every packet carries it.
    return session == other_session and (boot_id is None or other_boot_id is None or boot_id == other_boot_id)


def new_stream(
    frame: ObservedFrame, source: PositionSource, end: int, units_per_second: float, boot_id: int | None, now: float
) -> NodeStream:
    return NodeStream(
        source=source,
        next_position=end,
        units_per_second=units_per_second,
        wrap_modulus=None,
        last_sequence=frame.sequence,
        boot_session=frame.boot_session,
        boot_id=boot_id,
        started_monotonic_seconds=now,
        last_arrival_ns=frame.received_ns,
        last_arrival_monotonic_seconds=now,
        capture_end_ns=frame.capture_end_ns,
        diagnostics=frame.timing_diagnostics,
    )


def window_since_last_arrival(stream: NodeStream) -> LossWindow:
    return LossWindow(
        server_start_ns=stream.last_arrival_ns,
        monotonic_start_seconds=stream.last_arrival_monotonic_seconds,
        capture_start_ns=stream.capture_end_ns,
        before_diagnostics=stream.diagnostics,
        server_stopped_ns=stream.server_stopped_ns,
        start_uncertain_seconds=stream.start_uncertain_seconds,
        times_uncertain=stream.times_uncertain,
    )


def end_window(window: LossWindow, frame: ObservedFrame, now: float) -> None:
    window.server_end_ns = frame.received_ns
    window.monotonic_end_seconds = now
    window.capture_end_ns = frame.capture_start_ns
    window.after_diagnostics = frame.timing_diagnostics


def missing_frame_count(stream: NodeStream, frame: ObservedFrame, start: int) -> int | None:
    """Zero with audio missing means the node never captured it."""
    if stream.source is PositionSource.SEQUENCE:
        return start - stream.next_position
    if frame.sequence is None or stream.last_sequence is None or frame.sequence <= stream.last_sequence:
        return None
    return frame.sequence - stream.last_sequence - 1
