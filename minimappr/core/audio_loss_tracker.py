"""Works out which audio never arrived, from the positions the node puts on its frames.

A frame says where its samples sit in the node's stream (sample index, else frame
sequence, else capture time). Whatever lies between the newest position and a
frame that starts after it is missing. It counts as lost only if nothing fills it
within the late-audio window, since a concurrent upload or a retransmission can
still bring it.

Server time decides nothing about how much was lost. It is kept beside the
capture time because the server log and the access point's log use it, and to
reject jumps that no real outage could cause (a clock step, an unannounced
reboot).

``observe`` runs once per frame on the event loop: no lock, no await, about a
microsecond.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossEvent,
    LossSettled,
    LossWindow,
    ObservedFrame,
    OutageStarted,
    OutageWithdrawn,
    PositionSource,
    StreamPosition,
)


@dataclass(frozen=True, slots=True)
class AudioLossTrackerConfig:
    # A gap losing more than this gets its own record.
    outage_min_seconds: float = 2.0
    # Missing audio may still arrive this long after the gap shows. A node silent
    # for longer is reported as an ongoing outage.
    late_audio_window_seconds: float = 10.0
    # Pause between uploads that marks a break in the connection.
    arrival_pause_seconds: float = 0.5
    # Node buffers release audio from before a break first, so the gap can show
    # this long after uploads resume. It still belongs to that break.
    backlog_after_pause_seconds: float = 2.0
    # With only capture times to go by, how much more than the server waited can be
    # missing (what a node buffers). Anything above it is a clock step.
    clock_step_slack_seconds: float = 1.0


# Counters a sender may wrap at, smallest first. Firmware sends 64-bit ones.
_WRAP_MODULI: dict[PositionSource, tuple[int, ...]] = {
    PositionSource.SAMPLE_INDEX: (1 << 32,),
    PositionSource.SEQUENCE: (1 << 16, 1 << 32),
    PositionSource.CAPTURE_TIME: (),
}


@dataclass(slots=True)
class _ReportedSilence:
    outage_id: str
    server_was_stopped: bool = False
    resumed_monotonic_seconds: float | None = None


@dataclass(slots=True)
class _MissingAudio:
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
class _NodeStream:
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
    # State at the last pause between uploads, and when uploads resumed.
    pause: LossWindow | None = None
    # Since when only positions far behind the newest have arrived.
    far_behind_since_seconds: float | None = None
    gaps: list[_MissingAudio] | None = None
    reported_silence: _ReportedSilence | None = None


class AudioLossTracker:
    def __init__(
        self,
        config: AudioLossTrackerConfig | None = None,
        *,
        monotonic_seconds: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or AudioLossTrackerConfig()
        self._monotonic_seconds = monotonic_seconds
        self._streams: dict[str, _NodeStream] = {}
        self._events: list[LossEvent] = []

    # -- frame path ---------------------------------------------------------

    def observe(self, frame: ObservedFrame) -> None:
        """Account for one frame whose audio is in the buffer (duplicates never get here)."""
        now = self._monotonic_seconds()
        source, start, end, units_per_second = _frame_position(frame)
        boot_id = _boot_id(frame.timing_diagnostics)
        stream = self._streams.get(frame.node_id)
        if stream is None:
            self._streams[frame.node_id] = _new_stream(frame, source, end, units_per_second, boot_id, now)
            return

        if not _is_same_boot(stream.boot_session, stream.boot_id, frame.boot_session, boot_id):
            if (
                stream.previous_boot is not None
                and _is_same_boot(*stream.previous_boot, frame.boot_session, boot_id)
                and now - stream.started_monotonic_seconds < self._config.late_audio_window_seconds
            ):
                return  # A straggler from before the reboot, not another reboot.
            self._restart_stream(stream, frame, source, end, units_per_second, boot_id, now, node_restarted=True)
            return
        if stream.boot_id is None:
            stream.boot_id = boot_id
        if source is not stream.source or (
            source is PositionSource.SAMPLE_INDEX and units_per_second != stream.units_per_second
        ):
            self._restart_stream(stream, frame, source, end, units_per_second, boot_id, now, node_restarted=False)
            return

        self._note_arrival(stream, frame, now)
        stream.units_per_second = units_per_second
        if stream.wrap_modulus is not None or start < stream.next_position:
            unwrapped_start = self._unwrap(stream, frame, start, now)
            end += unwrapped_start - start
            start = unwrapped_start

        missing = start - stream.next_position
        if missing > 0 and not (source is PositionSource.CAPTURE_TIME and missing * 2 <= end - start):
            # (Capture times jitter by less than half a frame; that is no gap.)
            if not self._could_be_lost(stream, frame, missing / units_per_second, now):
                self._restart_stream(stream, frame, source, end, units_per_second, boot_id, now, node_restarted=False)
                return
            self._open_gap(stream, frame, start, now)
        if end <= stream.next_position:
            self._place_late_frame(stream, frame, start, end, source, units_per_second, boot_id, now)
            return
        stream.next_position = end
        stream.last_sequence = frame.sequence
        stream.capture_end_ns = frame.capture_end_ns
        stream.diagnostics = frame.timing_diagnostics
        stream.far_behind_since_seconds = None

    def _note_arrival(self, stream: _NodeStream, frame: ObservedFrame, now: float) -> None:
        if now - stream.last_arrival_monotonic_seconds >= self._config.arrival_pause_seconds:
            stream.pause = _window_since_last_arrival(stream)
            _end_window(stream.pause, frame, now)
        if stream.reported_silence is not None and stream.reported_silence.resumed_monotonic_seconds is None:
            stream.reported_silence.resumed_monotonic_seconds = now
        stream.last_arrival_ns = frame.received_ns
        stream.last_arrival_monotonic_seconds = now

    def _unwrap(self, stream: _NodeStream, frame: ObservedFrame, raw_start: int, now: float) -> int:
        """Position nearest the newest one, once the sender's counter has wrapped."""
        newest = stream.next_position
        if stream.wrap_modulus is None:
            for modulus in _WRAP_MODULI[stream.source]:
                if newest > modulus:
                    continue
                ahead = (raw_start - newest) % modulus
                if ahead < modulus // 4 and self._could_be_lost(stream, frame, ahead / stream.units_per_second, now):
                    stream.wrap_modulus = modulus
                break
        modulus = stream.wrap_modulus
        if modulus is None:
            return raw_start
        return newest + (raw_start - newest + modulus // 2) % modulus - modulus // 2

    def _could_be_lost(self, stream: _NodeStream, frame: ObservedFrame, missing_seconds: float, now: float) -> bool:
        """No more audio can be missing than the time that passed, on either clock."""
        config = self._config
        pause = self._recent_pause(stream, now)
        waited = now - pause.monotonic_start_seconds if pause is not None else 0.0
        if stream.source is PositionSource.CAPTURE_TIME:
            return missing_seconds <= waited + config.clock_step_slack_seconds
        captured = (frame.capture_start_ns - stream.capture_end_ns) / NANOSECONDS_PER_SECOND
        return missing_seconds <= max(waited, captured) + config.late_audio_window_seconds

    def _recent_pause(self, stream: _NodeStream, at_seconds: float) -> LossWindow | None:
        pause = stream.pause
        if pause is None or at_seconds - pause.monotonic_end_seconds > self._config.backlog_after_pause_seconds:
            return None
        return pause

    def _silence_before_restart(self, stream: _NodeStream, frame: ObservedFrame, now: float) -> LossWindow | None:
        if stream.last_arrival_monotonic_seconds != now:  # This arrival is not noted yet.
            silence = _window_since_last_arrival(stream)
            _end_window(silence, frame, now)
            if stream.pause is None or silence.duration_seconds() >= self._config.arrival_pause_seconds:
                return silence
        if stream.reported_silence is not None:
            return stream.pause
        # A count that restarted unannounced is noticed a while after the pause.
        restarted_at = now if stream.far_behind_since_seconds is None else stream.far_behind_since_seconds
        return self._recent_pause(stream, restarted_at)

    def _open_gap(self, stream: _NodeStream, frame: ObservedFrame, start: int, now: float) -> None:
        pause = self._recent_pause(stream, now)
        if pause is not None:
            window = LossWindow(
                server_start_ns=pause.server_start_ns,
                monotonic_start_seconds=pause.monotonic_start_seconds,
                capture_start_ns=stream.capture_end_ns,
                before_diagnostics=pause.before_diagnostics,
                server_end_ns=pause.server_end_ns,
                monotonic_end_seconds=pause.monotonic_end_seconds,
                capture_end_ns=frame.capture_start_ns,
                after_diagnostics=frame.timing_diagnostics,
            )
        else:
            # The node kept sending, so it lost this before sending.
            window = LossWindow(
                frame.received_ns, now, stream.capture_end_ns, stream.diagnostics,
                frame.received_ns, now, frame.capture_start_ns, frame.timing_diagnostics,
            )
        reported, stream.reported_silence = stream.reported_silence, None
        if stream.gaps is None:
            stream.gaps = []
        stream.gaps.append(
            _MissingAudio(
                outage_id=reported.outage_id if reported is not None else uuid.uuid4().hex,
                window=window,
                opened_monotonic_seconds=now,
                missing=[(stream.next_position, start)],
                missing_frames=_missing_frame_count(stream, frame, start),
                units_per_second=stream.units_per_second,
                reported_as_ongoing=reported is not None,
                server_was_stopped=reported is not None and reported.server_was_stopped,
            )
        )

    def _place_late_frame(
        self,
        stream: _NodeStream,
        frame: ObservedFrame,
        start: int,
        end: int,
        source: PositionSource,
        units_per_second: float,
        boot_id: int | None,
        now: float,
    ) -> None:
        for gap in stream.gaps or ():
            gap.fill(start, end)
        window = self._config.late_audio_window_seconds
        if (stream.next_position - end) / units_per_second <= window:
            return
        # Too old to be late audio. If nothing newer turns up either, the node
        # started its count again without saying so.
        if stream.far_behind_since_seconds is None:
            stream.far_behind_since_seconds = now
        elif now - stream.far_behind_since_seconds > window:
            self._restart_stream(stream, frame, source, end, units_per_second, boot_id, now, node_restarted=False)

    def _restart_stream(
        self,
        stream: _NodeStream,
        frame: ObservedFrame,
        source: PositionSource,
        end: int,
        units_per_second: float,
        boot_id: int | None,
        now: float,
        *,
        node_restarted: bool,
    ) -> None:
        """Positions before and after cannot be compared: only the silence is known."""
        silence = self._silence_before_restart(stream, frame, now)
        self._settle_gaps(frame.node_id, stream, opened_before_seconds=now)
        reported = stream.reported_silence
        if silence is not None and (
            reported is not None or silence.duration_seconds() > self._config.outage_min_seconds
        ):
            self._events.append(
                LossSettled(
                    node_id=frame.node_id,
                    outage_id=reported.outage_id if reported is not None else uuid.uuid4().hex,
                    window=silence,
                    lost_seconds=None,
                    lost_frames=None,
                    is_outage=True,
                    node_restarted=node_restarted,
                    server_was_stopped=reported is not None and reported.server_was_stopped,
                )
            )
        restarted = _new_stream(frame, source, end, units_per_second, boot_id, now)
        if node_restarted:
            restarted.previous_boot = (stream.boot_session, stream.boot_id)
        self._streams[frame.node_id] = restarted

    # -- background task ----------------------------------------------------

    def collect(self) -> list[LossEvent]:
        """What became certain since the last call."""
        now = self._monotonic_seconds()
        window = self._config.late_audio_window_seconds
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now - window)
            reported = stream.reported_silence
            if (
                reported is not None
                and reported.resumed_monotonic_seconds is not None
                and now - reported.resumed_monotonic_seconds >= window
            ):
                stream.reported_silence = None
                self._events.append(OutageWithdrawn(node_id, reported.outage_id))
            if stream.reported_silence is None and now - stream.last_arrival_monotonic_seconds >= window:
                self._report_silence(node_id, stream, server_was_stopped=False)
        events, self._events = self._events, []
        return events

    def collect_at_shutdown(self) -> list[LossEvent]:
        """Settle everything, and leave each live stream as an outage caused by this server.

        The next process resumes from it, so the audio lost to a restart is counted.
        """
        now = self._monotonic_seconds()
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now)
            reported = stream.reported_silence
            if reported is not None and reported.resumed_monotonic_seconds is not None:
                stream.reported_silence = None
                self._events.append(OutageWithdrawn(node_id, reported.outage_id))
            if stream.reported_silence is None:
                self._report_silence(node_id, stream, server_was_stopped=True)
        events, self._events = self._events, []
        return events

    def resume_outage(self, started: OutageStarted) -> None:
        """Continue an outage that an earlier process saw start."""
        position, window = started.position, started.window
        self._streams[started.node_id] = _NodeStream(
            source=position.source,
            next_position=position.next_position,
            units_per_second=position.units_per_second,
            wrap_modulus=position.wrap_modulus,
            last_sequence=position.last_sequence,
            boot_session=position.boot_session,
            boot_id=position.boot_id,
            started_monotonic_seconds=window.monotonic_start_seconds,
            last_arrival_ns=window.server_start_ns,
            last_arrival_monotonic_seconds=window.monotonic_start_seconds,
            capture_end_ns=window.capture_start_ns,
            diagnostics=window.before_diagnostics,
            reported_silence=_ReportedSilence(started.outage_id, started.server_was_stopped),
        )

    def forget_node(self, node_id: str) -> None:
        self._streams.pop(node_id, None)
        self._events = [event for event in self._events if event.node_id != node_id]

    def _report_silence(self, node_id: str, stream: _NodeStream, *, server_was_stopped: bool) -> None:
        stream.reported_silence = _ReportedSilence(uuid.uuid4().hex, server_was_stopped)
        self._events.append(
            OutageStarted(
                node_id=node_id,
                outage_id=stream.reported_silence.outage_id,
                window=_window_since_last_arrival(stream),
                position=StreamPosition(
                    source=stream.source,
                    next_position=stream.next_position,
                    units_per_second=stream.units_per_second,
                    wrap_modulus=stream.wrap_modulus,
                    last_sequence=stream.last_sequence,
                    boot_session=stream.boot_session,
                    boot_id=stream.boot_id,
                ),
                server_was_stopped=server_was_stopped,
            )
        )

    def _settle_gaps(self, node_id: str, stream: _NodeStream, *, opened_before_seconds: float) -> None:
        # Oldest first, so the usual "nothing due" costs one comparison.
        while stream.gaps and stream.gaps[0].opened_monotonic_seconds <= opened_before_seconds:
            gap = stream.gaps.pop(0)
            lost_seconds = gap.lost_seconds()
            is_outage = lost_seconds > self._config.outage_min_seconds
            if gap.reported_as_ongoing and not is_outage:
                self._events.append(OutageWithdrawn(node_id, gap.outage_id))
            if lost_seconds > 0:
                self._events.append(
                    LossSettled(
                        node_id=node_id,
                        outage_id=gap.outage_id,
                        window=gap.window,
                        lost_seconds=lost_seconds,
                        lost_frames=gap.missing_frames,
                        is_outage=is_outage,
                        node_restarted=False,
                        server_was_stopped=gap.server_was_stopped,
                    )
                )


def _frame_position(frame: ObservedFrame) -> tuple[PositionSource, int, int, float]:
    """(source, start, end, units per second) of the frame in the node's stream."""
    if frame.start_sample_index is not None and frame.end_sample_index is not None:
        return PositionSource.SAMPLE_INDEX, frame.start_sample_index, frame.end_sample_index, frame.sample_rate_hz
    if frame.sequence is not None:
        frames_per_second = frame.sample_rate_hz / max(1, frame.sample_count)
        return PositionSource.SEQUENCE, frame.sequence, frame.sequence + 1, frames_per_second
    return PositionSource.CAPTURE_TIME, frame.capture_start_ns, frame.capture_end_ns, NANOSECONDS_PER_SECOND


def _boot_id(timing_diagnostics: dict[str, Any] | None) -> int | None:
    transport_health = timing_diagnostics.get("transport_health") if timing_diagnostics else None
    return transport_health.get("boot_id") if isinstance(transport_health, dict) else None


def _is_same_boot(session: str, boot_id: int | None, other_session: str, other_boot_id: int | None) -> bool:
    # The boot count alone repeats after a power cut; the random id tells those
    # apart, but not every packet carries it.
    return session == other_session and (boot_id is None or other_boot_id is None or boot_id == other_boot_id)


def _new_stream(
    frame: ObservedFrame, source: PositionSource, end: int, units_per_second: float, boot_id: int | None, now: float
) -> _NodeStream:
    return _NodeStream(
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


def _window_since_last_arrival(stream: _NodeStream) -> LossWindow:
    return LossWindow(
        server_start_ns=stream.last_arrival_ns,
        monotonic_start_seconds=stream.last_arrival_monotonic_seconds,
        capture_start_ns=stream.capture_end_ns,
        before_diagnostics=stream.diagnostics,
    )


def _end_window(window: LossWindow, frame: ObservedFrame, now: float) -> None:
    window.server_end_ns = frame.received_ns
    window.monotonic_end_seconds = now
    window.capture_end_ns = frame.capture_start_ns
    window.after_diagnostics = frame.timing_diagnostics


def _missing_frame_count(stream: _NodeStream, frame: ObservedFrame, start: int) -> int | None:
    """Zero with audio missing means the node never captured it."""
    if stream.source is PositionSource.SEQUENCE:
        return start - stream.next_position
    if frame.sequence is None or stream.last_sequence is None or frame.sequence <= stream.last_sequence:
        return None
    return frame.sequence - stream.last_sequence - 1
