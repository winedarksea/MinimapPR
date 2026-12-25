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

import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossEvent,
    LossSettled,
    LossWindow,
    ObservedFrame,
    OutageStarted,
    OutageWithdrawn,
    PositionSource,
    SavedStream,
    StreamPosition,
)
from minimappr.core.audio_loss_stream import (
    WRAP_MODULI,
    MissingAudio,
    NodeStream,
    ReportedSilence,
    boot_id_of,
    end_window,
    frame_position,
    is_same_boot,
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
    # Pause between uploads that marks a break in the connection.
    arrival_pause_seconds: float = 0.5
    # After a server restart, this long without gaining on live audio means live.
    steady_uploads_seconds: float = 2.0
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
        if stream.pause_end_position == math.inf:
            self._note_lag_after_server_restart(stream, now)

    def _note_arrival(self, stream: NodeStream, frame: ObservedFrame, now: float) -> None:
        paused_seconds = now - stream.last_arrival_monotonic_seconds
        # A server restart is a break however short the wall clock makes it look.
        if paused_seconds >= self._config.arrival_pause_seconds or stream.server_stopped_ns is not None:
            self._note_pause(stream, frame, now)
        reported = stream.reported_silence
        if reported is not None and reported.resumed_monotonic_seconds is None:
            reported.resumed_monotonic_seconds = now
            reported.silence = stream.pause
        stream.last_arrival_ns = frame.received_ns
        stream.last_arrival_monotonic_seconds = now
        stream.server_stopped_ns = None
        stream.start_uncertain_seconds = 0.0
        stream.times_uncertain = False

    def _note_pause(self, stream: NodeStream, frame: ObservedFrame, now: float) -> None:
        # Uploads that stop again before the backlog is through are the same break.
        # Less than one pause's worth of backlog is only jitter.
        same_break = self._pause_behind_backlog(stream, jitter=self._jitter(stream)) is not None
        if same_break:
            if stream.far_behind_since_seconds is not None:
                return  # Frames that move nothing forward say nothing about the backlog.
            if now - stream.last_arrival_monotonic_seconds <= self._config.outage_min_seconds:
                return  # Uploads in batches pause all the time; that must not add up.
        else:
            stream.pause = window_since_last_arrival(stream)
            stream.pause_start_position = stream.next_position
            stream.pause_end_position = 0.0 if stream.server_stopped_ns is None else math.inf
            if stream.server_stopped_ns is not None:
                stream.least_lag_seconds = math.inf
                stream.wall_clock_lag_seconds = (
                    stream.last_arrival_monotonic_seconds - stream.next_position / stream.units_per_second
                )
        end_window(stream.pause, frame, now)
        if stream.pause_end_position != math.inf:
            stream.pause_end_position = (
                stream.pause_start_position + stream.pause.duration_seconds() * stream.units_per_second
            )

    def _note_lag_after_server_restart(self, stream: NodeStream, now: float) -> None:
        """A backlog is sent faster than live audio. Two frames some time apart that
        arrived equally late show that it is through, whatever stalled in between."""
        lag_seconds = now - stream.next_position / stream.units_per_second
        jitter_seconds = self._config.arrival_pause_seconds
        if lag_seconds < stream.least_lag_seconds - jitter_seconds:
            stream.least_lag_seconds = lag_seconds
            stream.least_lag_since_seconds = now
        elif (
            lag_seconds <= stream.least_lag_seconds + jitter_seconds
            and now - stream.least_lag_since_seconds >= self._config.steady_uploads_seconds
        ):
            stream.pause_end_position = stream.next_position

    def _jitter(self, stream: NodeStream) -> float:
        return self._config.arrival_pause_seconds * stream.units_per_second

    @staticmethod
    def _pause_behind_backlog(stream: NodeStream, *, jitter: float = 0.0) -> LossWindow | None:
        """The last break, while the stream has not caught up with the moment it ended."""
        return stream.pause if stream.next_position + jitter < stream.pause_end_position else None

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
        pause = self._pause_behind_backlog(stream)
        waited = now - pause.monotonic_start_seconds if pause is not None else 0.0
        if stream.source is PositionSource.CAPTURE_TIME:
            return missing_seconds <= waited + config.clock_step_slack_seconds
        captured = (frame.capture_start_ns - stream.capture_end_ns) / NANOSECONDS_PER_SECOND
        return missing_seconds <= max(waited, captured) + config.late_audio_window_seconds

    def _open_gap(self, stream: NodeStream, frame: ObservedFrame, start: int, now: float) -> None:
        pause = self._pause_behind_backlog(stream)
        if pause is not None:
            window = replace(
                pause,
                capture_start_ns=stream.capture_end_ns,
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
            MissingAudio(
                outage_id=reported.outage_id if reported is not None else uuid.uuid4().hex,
                window=window,
                opened_monotonic_seconds=now,
                missing=[(stream.next_position, start)],
                missing_frames=missing_frame_count(stream, frame, start),
                units_per_second=stream.units_per_second,
                reported_as_ongoing=reported is not None,
            )
        )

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
        reported = stream.reported_silence
        # An earlier break whose backlog never got through is an outage of its own:
        # what it lost beyond that backlog went unseen.
        pause = self._pause_behind_backlog(stream, jitter=self._jitter(stream))
        if reported is not None and reported.silence is not None:
            if pause is None:
                self._events.append(OutageWithdrawn(frame.node_id, reported.outage_id))
            else:
                self._settle_unknown_loss(frame.node_id, pause, reported, node_restarted=False)
            reported = None
        elif pause is not None:
            self._settle_unknown_loss(frame.node_id, pause, None, node_restarted=False)
        # Zero length if this arrival is already noted.
        silence = window_since_last_arrival(stream)
        end_window(silence, frame, now)
        self._settle_unknown_loss(frame.node_id, silence, reported, node_restarted=node_restarted)
        restarted = new_stream(frame, source, end, units_per_second, boot_id, now)
        if node_restarted:
            restarted.previous_boot = (stream.boot_session, stream.boot_id)
        self._streams[frame.node_id] = restarted

    def _settle_unknown_loss(
        self, node_id: str, silence: LossWindow, reported: ReportedSilence | None, *, node_restarted: bool
    ) -> None:
        if (
            reported is None
            and not silence.times_uncertain
            and silence.duration_seconds() <= self._config.outage_min_seconds
        ):
            return
        self._events.append(
            LossSettled(
                node_id=node_id,
                outage_id=reported.outage_id if reported is not None else uuid.uuid4().hex,
                window=silence,
                lost_seconds=None,
                lost_frames=None,
                is_outage=True,
                node_restarted=node_restarted,
                server_was_stopped=self._began_with_server_stop(silence),
            )
        )

    # -- background task ----------------------------------------------------

    def collect(self) -> list[LossEvent]:
        """What became certain since the last call."""
        now = self._monotonic_seconds()
        window = self._config.late_audio_window_seconds
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now - window)
            self._withdraw_resumed_silence(node_id, stream, resumed_before_seconds=now - window)
            if stream.reported_silence is None and now - stream.last_arrival_monotonic_seconds >= window:
                self._report_silence(node_id, stream)
        events, self._events = self._events, []
        return events

    def collect_at_shutdown(self) -> list[LossEvent]:
        """Settle what this process saw; ``streams_to_save`` carries the rest over."""
        now = self._monotonic_seconds()
        for node_id, stream in self._streams.items():
            self._settle_gaps(node_id, stream, opened_before_seconds=now)
            self._withdraw_resumed_silence(node_id, stream)
        events, self._events = self._events, []
        return events

    def streams_to_save(self) -> list[SavedStream]:
        return [
            SavedStream(
                node_id=node_id,
                last_audio_ns=stream.last_arrival_ns,
                capture_end_ns=stream.capture_end_ns,
                diagnostics=stream.diagnostics,
                position=StreamPosition(
                    source=stream.source,
                    next_position=stream.next_position,
                    units_per_second=stream.units_per_second,
                    wrap_modulus=stream.wrap_modulus,
                    last_sequence=stream.last_sequence,
                    boot_session=stream.boot_session,
                    boot_id=stream.boot_id,
                ),
                server_stopped_ns=stream.server_stopped_ns,
                start_uncertain_seconds=stream.start_uncertain_seconds,
            )
            for node_id, stream in self._streams.items()
        ]

    def resume_stream(
        self, saved: SavedStream, *, silent_seconds: float, times_uncertain: bool, open_outage_id: str | None
    ) -> None:
        """Carry on from an earlier process. ``open_outage_id``: the outage it already reported.

        ``silent_seconds`` comes from the wall clock, so it only times the reports;
        how much was lost, and what ends the break, is read from the positions.
        """
        position = saved.position
        last_arrival_seconds = self._monotonic_seconds() - silent_seconds
        self._streams[saved.node_id] = NodeStream(
            source=position.source,
            next_position=position.next_position,
            units_per_second=position.units_per_second,
            wrap_modulus=position.wrap_modulus,
            last_sequence=position.last_sequence,
            boot_session=position.boot_session,
            boot_id=position.boot_id,
            started_monotonic_seconds=last_arrival_seconds,
            last_arrival_ns=saved.last_audio_ns,
            last_arrival_monotonic_seconds=last_arrival_seconds,
            capture_end_ns=saved.capture_end_ns,
            diagnostics=saved.diagnostics,
            reported_silence=None if open_outage_id is None else ReportedSilence(open_outage_id),
            server_stopped_ns=saved.server_stopped_ns,
            start_uncertain_seconds=saved.start_uncertain_seconds,
            times_uncertain=times_uncertain,
        )

    def forget_node(self, node_id: str) -> None:
        self._streams.pop(node_id, None)
        self._events = [event for event in self._events if event.node_id != node_id]

    def _report_silence(self, node_id: str, stream: NodeStream) -> None:
        stream.reported_silence = ReportedSilence(uuid.uuid4().hex)
        window = window_since_last_arrival(stream)
        self._events.append(
            OutageStarted(
                node_id=node_id,
                outage_id=stream.reported_silence.outage_id,
                window=window,
                server_was_stopped=self._began_with_server_stop(window),
            )
        )

    def _withdraw_resumed_silence(
        self, node_id: str, stream: NodeStream, *, resumed_before_seconds: float = math.inf
    ) -> None:
        reported = stream.reported_silence
        if reported is None or reported.resumed_monotonic_seconds is None:
            return
        if reported.resumed_monotonic_seconds <= resumed_before_seconds:
            stream.reported_silence = None
            self._events.append(OutageWithdrawn(node_id, reported.outage_id))

    def _check_wall_clock(self, stream: NodeStream, window: LossWindow) -> None:
        """Live again, the stream shows how long the server was really gone."""
        clock_error_seconds = stream.least_lag_seconds - stream.wall_clock_lag_seconds
        window.times_uncertain = abs(clock_error_seconds) > self._config.outage_min_seconds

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
            if gap.window.server_stopped_ns is not None:
                self._check_wall_clock(stream, gap.window)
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
                        server_was_stopped=self._began_with_server_stop(gap.window),
                    )
                )
