"""What the audio loss tracker remembers per node, and how a frame's position is read."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from types import NoneType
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
class UploadPause:
    """Uploads stopped for a while."""

    window: LossWindow
    # The newest position when it began. A gap from here on shows as soon as it is over.
    position: int
    # The outage already reported while it lasted.
    outage_id: str | None = None
    # The host was restarted: how long this lasted comes from a wall clock that may be wrong.
    length_unproven: bool = False


@dataclass(slots=True)
class MissingAudio:
    outage_id: str
    window: LossWindow
    opened_monotonic_seconds: float
    missing: list[tuple[int, int]]
    missing_frames: int | None
    units_per_second: float
    reported_as_ongoing: bool
    server_was_stopped: bool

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
    # Audio per upload, if a node sends so much at once that it makes uploads pause.
    batch_seconds: float = 0.0
    # Pauses whose part of the stream has not all been passed yet, oldest first.
    pauses: list[UploadPause] = field(default_factory=list)
    # The most that positions were ahead of the clock, both in seconds, in this period
    # and the one before: how live audio arrives. Renewed, as a node's clock drifts.
    live_lead_seconds: float = 0.0
    previous_live_lead_seconds: float = 0.0
    live_lead_until_seconds: float = 0.0
    # Since when only positions far behind the newest have arrived.
    far_behind_since_seconds: float | None = None
    gaps: list[MissingAudio] = field(default_factory=list)
    # The outage reported for the silence going on now.
    silence_outage_id: str | None = None
    # For a stream carried over from an earlier process, until its next audio.
    server_stopped_ns: int | None = None
    start_uncertain_seconds: float = 0.0
    host_restarted: bool = False

    def measure_live_lead_anew(self, position: int, now: float) -> None:
        self.live_lead_seconds = self.previous_live_lead_seconds = position / self.units_per_second - now

    def note_live_lead(self, position: int, now: float, *, period_seconds: float) -> None:
        lead_seconds = position / self.units_per_second - now
        if now >= self.live_lead_until_seconds:
            self.live_lead_until_seconds = now + period_seconds
            self.previous_live_lead_seconds, self.live_lead_seconds = self.live_lead_seconds, lead_seconds
        elif lead_seconds > self.live_lead_seconds:
            self.live_lead_seconds = lead_seconds

    def correct_clock_at(self, pause: UploadPause, position: int, now: float) -> None:
        """The clock was wrong since ``pause``; all known is that ``position`` is not
        ahead of live audio. What came before keeps its place in the stream."""
        earlier_lead_seconds = max(self.live_lead_seconds, self.previous_live_lead_seconds)
        self.measure_live_lead_anew(position, now)
        moved_seconds = self.live_lead_seconds - earlier_lead_seconds
        for earlier in self.pauses:
            earlier.window.monotonic_start_seconds -= moved_seconds
            if earlier is pause:
                return
            earlier.window.monotonic_end_seconds -= moved_seconds

    def captured_during(self, pause: UploadPause) -> tuple[float, float]:
        """The part of the node's stream, from and to which position.

        The position of live audio advances with time, so this is known however late,
        slowly or unevenly the node sends what it held.
        """
        lead_seconds = max(self.live_lead_seconds, self.previous_live_lead_seconds)
        start = (pause.window.monotonic_start_seconds + lead_seconds) * self.units_per_second
        end = (pause.window.monotonic_end_seconds + lead_seconds) * self.units_per_second
        return start, end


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
    stream = NodeStream(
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
    stream.measure_live_lead_anew(end, now)
    return stream


def window_since_last_arrival(stream: NodeStream) -> LossWindow:
    return LossWindow(
        server_start_ns=stream.last_arrival_ns,
        monotonic_start_seconds=stream.last_arrival_monotonic_seconds,
        capture_start_ns=stream.capture_end_ns,
        before_diagnostics=stream.diagnostics,
        server_stopped_ns=stream.server_stopped_ns,
        start_uncertain_seconds=stream.start_uncertain_seconds,
        times_uncertain=stream.host_restarted,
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


def joined_window(windows: list[LossWindow]) -> LossWindow:
    """From where the first begins to where the last ends."""
    first, last = windows[0], windows[-1]
    return replace(
        first,
        server_end_ns=last.server_end_ns,
        monotonic_end_seconds=last.monotonic_end_seconds,
        capture_end_ns=last.capture_end_ns,
        after_diagnostics=last.after_diagnostics,
        server_stopped_ns=next((w.server_stopped_ns for w in windows if w.server_stopped_ns is not None), None),
        times_uncertain=any(window.times_uncertain for window in windows),
    )


# What a later process needs to carry on with a stream, as JSON values. The types are
# checked on reading: a wrong one would only show while audio is received.
_SAVED_FIELDS: dict[str, tuple[type, ...]] = {
    "next_position": (int,),
    "units_per_second": (int, float),
    "wrap_modulus": (int, NoneType),
    "last_sequence": (int, NoneType),
    "boot_session": (str,),
    "boot_id": (int, str, NoneType),
    "started_monotonic_seconds": (int, float),
    "last_arrival_ns": (int,),
    "last_arrival_monotonic_seconds": (int, float),
    "capture_end_ns": (int,),
    "batch_seconds": (int, float),
    "live_lead_seconds": (int, float),
    "previous_live_lead_seconds": (int, float),
    "live_lead_until_seconds": (int, float),
    "server_stopped_ns": (int, NoneType),
    "start_uncertain_seconds": (int, float),
    "host_restarted": (bool,),
}


def saved_stream(stream: NodeStream, summarize: Callable[[dict[str, Any] | None], Any]) -> dict[str, Any]:
    """``summarize`` reduces the node's diagnostics to what the records keep."""
    pauses = [asdict(replace(pause, window=_summarized(pause.window, summarize))) for pause in stream.pauses]
    return {
        **{name: getattr(stream, name) for name in _SAVED_FIELDS},
        "source": stream.source.value,
        "diagnostics": summarize(stream.diagnostics),
        "pauses": pauses,
    }


def restored_stream(saved: dict[str, Any], *, clock_offset_seconds: float) -> NodeStream:
    """``clock_offset_seconds`` turns the saved process's clock readings into this one's.

    Raises KeyError, TypeError or ValueError if ``saved`` is damaged or of another version.
    """
    for name, types in _SAVED_FIELDS.items():
        if not isinstance(saved[name], types):
            raise TypeError(f"{name} is {saved[name]!r}")
    if saved["units_per_second"] <= 0:
        raise ValueError("units_per_second is not positive")
    stream = NodeStream(
        **{
            **saved,
            "source": PositionSource(saved["source"]),
            "pauses": [
                UploadPause(**{**pause, "window": LossWindow(**pause["window"])}) for pause in saved["pauses"]
            ],
        }
    )
    stream.started_monotonic_seconds += clock_offset_seconds
    stream.last_arrival_monotonic_seconds += clock_offset_seconds
    stream.live_lead_seconds -= clock_offset_seconds
    stream.previous_live_lead_seconds -= clock_offset_seconds
    stream.live_lead_until_seconds += clock_offset_seconds
    for pause in stream.pauses:
        pause.window.monotonic_start_seconds += clock_offset_seconds
        pause.window.monotonic_end_seconds += clock_offset_seconds
    return stream


def _summarized(window: LossWindow, summarize: Callable[[dict[str, Any] | None], Any]) -> LossWindow:
    return replace(
        window,
        before_diagnostics=summarize(window.before_diagnostics),
        after_diagnostics=summarize(window.after_diagnostics),
    )
