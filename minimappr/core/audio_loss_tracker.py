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

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossEvent,
    LossSettled,
    LossWindow,
    ObservedFrame,
    OutageStarted,
    OutageWithdrawn,
    PositionSource,
)
from minimappr.core.audio_loss_stream import (
    WRAP_MODULI,
    MissingAudio,
    NodeStream,
    UploadPause,
    boot_id_of,
    end_window,
    frame_position,
    is_same_boot,
    joined_window,
    missing_frame_count,
    new_stream,
    window_since_last_arrival,
)


@dataclass(frozen=True, slots=True)
class AudioLossTrackerConfig:
    # A gap losing more than this gets its own record.
    outage_min_seconds: float = 2.0
    # Missing audio may still arrive this long after the gap shows. A node silent
    # for longer is reported as an ongoing outage.
    late_audio_window_seconds: float = 10.0
    # Uploads this irregular, or this far behind, are normal.
    jitter_seconds: float = 0.5
    # A backlog takes less than this, so in this time a node was live at least once.
    live_lead_period_seconds: float = 300.0
    # With only capture times to go by, how much more than the server waited can be
    # missing (what a node buffers). Anything above it is a clock step.
    clock_step_slack_seconds: float = 1.0


class AudioLossTracker:
    def __init__(
        self,
        config: AudioLossTrackerConfig | None = None,
        *,
        monotonic_seconds: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or AudioLossTrackerConfig()
        self._monotonic_seconds = monotonic_seconds
        self._streams: dict[str, NodeStream] = {}
        self._events: list[LossEvent] = []

    # -- frame path ---------------------------------------------------------

    def observe(self, frame: ObservedFrame) -> None:
        """Account for one frame whose audio is in the buffer (duplicates never get here)."""
        now = self._monotonic_seconds()
        source, start, end, units_per_second = frame_position(frame)
        boot_id = boot_id_of(frame.timing_diagnostics)
        stream = self._streams.get(frame.node_id)
        if stream is None:
            self._streams[frame.node_id] = new_stream(frame, source, end, units_per_second, boot_id, now)
            return

        if not is_same_boot(stream.boot_session, stream.boot_id, frame.boot_session, boot_id):
            if (
                stream.previous_boot is not None
                and is_same_boot(*stream.previous_boot, frame.boot_session, boot_id)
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
        if units_per_second != stream.units_per_second:
            stream.units_per_second = units_per_second
            stream.measure_live_lead_anew(stream.next_position, now)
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
        stream.note_live_lead(end, now, period_seconds=self._config.live_lead_period_seconds)
        if stream.pauses:
            self._drop_passed_pauses(frame.node_id, stream, now)

    def _note_arrival(self, stream: NodeStream, frame: ObservedFrame, now: float) -> None:
        paused_seconds = now - stream.last_arrival_monotonic_seconds
        if paused_seconds >= self._config.jitter_seconds or stream.server_stopped_ns is not None:
            self._note_pause(stream, frame, now)
        stream.last_arrival_ns = frame.received_ns
        stream.last_arrival_monotonic_seconds = now
        stream.server_stopped_ns = None
        stream.start_uncertain_seconds = 0.0
        stream.host_restarted = False

    def _note_pause(self, stream: NodeStream, frame: ObservedFrame, now: float) -> None:
        window = window_since_last_arrival(stream)
        end_window(window, frame, now)
        if not stream.pauses:
            stream.batch_seconds = 0.0
        elif not self._can_lose_audio(window):
            # One such pause right after another is a node that uploads in batches.
            previous = stream.pauses[-1].window
            sending_seconds = window.monotonic_start_seconds - previous.monotonic_end_seconds
            difference_seconds = window.duration_seconds() - previous.duration_seconds()
            if max(sending_seconds, abs(difference_seconds)) < self._config.jitter_seconds:
                stream.batch_seconds = window.duration_seconds()
        stream.pauses.append(
            UploadPause(
                window,
                position=stream.next_position,
                outage_id=stream.silence_outage_id,
                length_unproven=stream.host_restarted,
            )
        )
        stream.silence_outage_id = None

    def _can_lose_audio(self, window: LossWindow) -> bool:
        """Shorter pauses are how a node uploads in batches."""
        return window.server_stopped_ns is not None or window.duration_seconds() > self._config.outage_min_seconds

    def _drop_passed_pauses(self, node_id: str, stream: NodeStream, now: float) -> None:
        """Kept a while even so: a node may turn out to have been further behind."""
        while stream.pauses:
            pause = stream.pauses[0]
            if now - pause.window.monotonic_end_seconds < self._config.late_audio_window_seconds:
                return
            if stream.captured_during(pause)[1] > stream.next_position:
                return
            del stream.pauses[0]
            self._withdraw(node_id, [pause])

    def _withdraw(self, node_id: str, pauses: list[UploadPause]) -> None:
        """What was reported while they lasted has lost nothing more."""
        for pause in pauses:
            if pause.outage_id is not None:
                self._events.append(OutageWithdrawn(node_id, pause.outage_id))
                pause.outage_id = None

    def _take_outage_id(self, node_id: str, pauses: list[UploadPause]) -> str | None:
        """The one of these pauses' reported outages that stands for them all."""
        reported = [pause for pause in pauses if pause.outage_id is not None]
        if not reported:
            return None
        outage_id, reported[0].outage_id = reported[0].outage_id, None
        self._withdraw(node_id, reported[1:])
        return outage_id

    def _unwrap(self, stream: NodeStream, frame: ObservedFrame, raw_start: int, now: float) -> int:
        """Position nearest the newest one, once the sender's counter has wrapped."""
        newest = stream.next_position
        if stream.wrap_modulus is None:
            for modulus in WRAP_MODULI[stream.source]:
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

    def _could_be_lost(self, stream: NodeStream, frame: ObservedFrame, missing_seconds: float, now: float) -> bool:
        """No more audio can be missing than the time that passed, on either clock."""
        config = self._config
        waited = now - stream.pauses[0].window.monotonic_start_seconds if stream.pauses else 0.0
        if stream.source is PositionSource.CAPTURE_TIME:
            return missing_seconds <= waited + config.clock_step_slack_seconds
        captured = (frame.capture_start_ns - stream.capture_end_ns) / NANOSECONDS_PER_SECOND
        return missing_seconds <= max(waited, captured) + config.late_audio_window_seconds

    def _open_gap(self, stream: NodeStream, frame: ObservedFrame, start: int, now: float) -> None:
        for pause in stream.pauses:
            if pause.length_unproven:
                self._check_length(stream, pause, start, now)
        stream.note_live_lead(start, now, period_seconds=self._config.live_lead_period_seconds)
        causes = self._pauses_that_lost(stream, start)
        if causes:
            window = joined_window([pause.window for pause in causes])
            window.capture_start_ns = stream.capture_end_ns
            window.capture_end_ns = frame.capture_start_ns
            window.after_diagnostics = frame.timing_diagnostics
        else:
            # The node kept sending, so it lost this before sending.
            window = LossWindow(
                frame.received_ns, now, stream.capture_end_ns, stream.diagnostics,
                frame.received_ns, now, frame.capture_start_ns, frame.timing_diagnostics,
            )
        outage_id = self._take_outage_id(frame.node_id, causes)
        stream.gaps.append(
            MissingAudio(
                outage_id=outage_id or uuid.uuid4().hex,
                window=window,
                opened_monotonic_seconds=now,
                missing=[(stream.next_position, start)],
                missing_frames=missing_frame_count(stream, frame, start),
                units_per_second=stream.units_per_second,
                reported_as_ongoing=outage_id is not None,
                server_was_stopped=bool(causes) and self._began_with_server_stop(causes[0].window),
            )
        )

    def _pauses_that_lost(self, stream: NodeStream, gap_end: int) -> list[UploadPause]:
        """The missing audio belongs to the pauses during which it was captured, or else
        to the one it shows after: a full node drops older audio too, and a killed
        server loses what it did not save."""
        pauses = [pause for pause in stream.pauses if self._can_lose_audio(pause.window)]
        overlaps = []
        for pause in pauses:
            captured_from, captured_to = stream.captured_during(pause)
            overlaps.append(min(captured_to, gap_end) - max(captured_from, stream.next_position))
        # Where live audio was is only known this well, so less may be no overlap at all.
        uncertain = (stream.batch_seconds + self._config.jitter_seconds) * stream.units_per_second
        causes = [pause for pause, overlap in zip(pauses, overlaps) if overlap > uncertain]
        if not causes:
            causes = [pause for pause in pauses if pause.position == stream.next_position][-1:]
        if not causes and overlaps and max(overlaps) > 0:
            causes = [pauses[overlaps.index(max(overlaps))]]
        return causes

    def _check_length(self, stream: NodeStream, pause: UploadPause, gap_end: int, now: float) -> None:
        """After a host restart the first long gap is that restart's: a node cannot hold
        audio for that long. If it ends when the wall clock says, the clock was right."""
        # What a killed server received but did not save makes a shorter gap.
        long_seconds = self._config.outage_min_seconds + pause.window.start_uncertain_seconds
        if (gap_end - stream.next_position) / stream.units_per_second <= long_seconds:
            return
        pause.length_unproven = False
        _, captured_to = stream.captured_during(pause)
        if abs(captured_to - gap_end) / stream.units_per_second <= self._config.outage_min_seconds:
            pause.window.times_uncertain = False
        else:
            stream.correct_clock_at(pause, gap_end, now)

    def _place_late_frame(
        self,
        stream: NodeStream,
        frame: ObservedFrame,
        start: int,
        end: int,
        source: PositionSource,
        units_per_second: float,
        boot_id: int | None,
        now: float,
    ) -> None:
        for gap in stream.gaps:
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
        stream: NodeStream,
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
        self._settle_gaps(frame.node_id, stream, opened_before_seconds=now)
        # Audio still unsent went unseen, and so did what was lost beyond it.
        unsent_position = stream.next_position + self._config.jitter_seconds * stream.units_per_second
        unsent = [
            pause
            for pause in stream.pauses
            if self._can_lose_audio(pause.window)
            and stream.captured_during(pause)[1] > unsent_position
            and (
                # A pause after the count began anew is not part of the old one.
                stream.far_behind_since_seconds is None
                or pause.window.monotonic_start_seconds < stream.far_behind_since_seconds
                or pause.outage_id is not None
            )
        ]
        if unsent:
            self._settle_unknown_loss(
                frame.node_id,
                joined_window([pause.window for pause in unsent]),
                self._take_outage_id(frame.node_id, unsent),
                node_restarted=False,
                server_was_stopped=self._began_with_server_stop(unsent[0].window),
            )
        self._withdraw(frame.node_id, stream.pauses)
        # Zero length if this arrival is already noted.
        silence = window_since_last_arrival(stream)
        end_window(silence, frame, now)
        self._settle_unknown_loss(
            frame.node_id,
            silence,
            stream.silence_outage_id,
            node_restarted=node_restarted,
            server_was_stopped=self._began_with_server_stop(silence),
        )
        restarted = new_stream(frame, source, end, units_per_second, boot_id, now)
        if node_restarted:
            restarted.previous_boot = (stream.boot_session, stream.boot_id)
        self._streams[frame.node_id] = restarted

    def _settle_unknown_loss(
        self,
        node_id: str,
        silence: LossWindow,
        outage_id: str | None,
        *,
        node_restarted: bool,
        server_was_stopped: bool,
    ) -> None:
        if (
            outage_id is None
            and not silence.times_uncertain
            and silence.duration_seconds() <= self._config.outage_min_seconds
        ):
            return
        self._events.append(
            LossSettled(
                node_id=node_id,
                outage_id=outage_id or uuid.uuid4().hex,
                window=silence,
                lost_seconds=None,
                lost_frames=None,
                is_outage=True,
                node_restarted=node_restarted,
                server_was_stopped=server_was_stopped,
            )
        )

    # -- background task ----------------------------------------------------

    def collect(self) -> list[LossEvent]:
        """What became certain since the last call."""
        now = self._monotonic_seconds()
        window = self._config.late_audio_window_seconds
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now - window)
            if stream.silence_outage_id is None and now - stream.last_arrival_monotonic_seconds >= window:
                self._report_silence(node_id, stream)
        events, self._events = self._events, []
        return events

    def collect_at_shutdown(self) -> list[LossEvent]:
        """Settle what this process saw; the saved streams carry the rest over."""
        now = self._monotonic_seconds()
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now)
        events, self._events = self._events, []
        return events

    def streams(self) -> dict[str, NodeStream]:
        return self._streams

    def resume_stream(self, node_id: str, stream: NodeStream) -> None:
        """Carry on from an earlier process, with ``stream`` on this one's clock."""
        self._streams[node_id] = stream

    def forget_node(self, node_id: str) -> None:
        self._streams.pop(node_id, None)
        self._events = [event for event in self._events if event.node_id != node_id]

    def _report_silence(self, node_id: str, stream: NodeStream) -> None:
        stream.silence_outage_id = uuid.uuid4().hex
        window = window_since_last_arrival(stream)
        self._events.append(
            OutageStarted(
                node_id=node_id,
                outage_id=stream.silence_outage_id,
                window=window,
                server_was_stopped=self._began_with_server_stop(window),
            )
        )

    def _began_with_server_stop(self, window: LossWindow) -> bool:
        """The node was still being heard when the server went away."""
        if window.server_stopped_ns is None:
            return False
        silent_seconds = (window.server_stopped_ns - window.server_start_ns) / NANOSECONDS_PER_SECOND
        return silent_seconds < self._config.late_audio_window_seconds

    def _settle_gaps(self, node_id: str, stream: NodeStream, *, opened_before_seconds: float) -> None:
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
