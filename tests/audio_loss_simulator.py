"""A node, its link and a server's outage recorder in simulated time, with known truth.

The truth is the recorder's rule on the simulation's own clock: lost audio belongs
to the interruptions during which it was captured, else to the one it shows after,
and those make one outage.
Some situations cannot be told apart from what the server sees:

* An interruption whose overlap with a loss is short (twice ``Simulation.edge_seconds``)
  may be left out of it: the server does not see how far behind live audio the node was.
  One that has no overlap must be.
* A node that has been behind since it, or the host, was restarted is taken for less
  behind than it is, or for live. Then a loss may count for later interruptions, and one
  that ended more than 10 s ago may be left out.
* Audio a killed server received after its last save counts as lost.
* A server that stops less than 10 s after the link failed began the outage: the
  node was not yet reported silent.
* Buffered audio lost in a reboot is gone unseen: its outage has unknown loss.
* After a host restart the first long gap is that restart's. If it is not as long as the
  wall clock says, the times are uncertain, though the clock may have been right.
  A clock wrong by no more than the node's backlog plus 2 s looks right, and for up
  to 10 minutes losses may be matched to interruptions with that error.

Scenarios stay out of these, which it can get wrong:

* The wall clock is wrong after a host restart and the node's backlog takes more
  than 10 s: the loss behind it may look like the node's own.
* A loss not yet settled when the server is killed (about 11 s) goes unrecorded.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND, ObservedFrame
from minimappr.core.audio_loss_tracker import AudioLossTrackerConfig
from minimappr.core.audio_outage_recorder import AudioOutageRecorder, AudioOutageRecorderConfig
from minimappr.storage.audio_outage_store import AudioLossTotals
from tests.audio_outage_fixtures import FRAME_SECONDS, ManualClock, SimulatedNode
from tests.audio_outage_truth import (
    OUTAGE_MIN_SECONDS,
    ROUNDING,
    SILENT_SECONDS,
    Cause,
    ExpectedRecord,
    MemoryStorage,
    differences,
)

MAX_UNSAVED_SECONDS = 6.0  # Saved every 5 s, by a sweep that runs each second.
SETTLE_SECONDS = 12.0
_JITTER_SECONDS = 0.5


@dataclass(frozen=True)
class Interruption:
    """No audio reached the server, for longer than batches explain or because it was stopped."""

    start_ns: int
    start_seconds: float
    end_seconds: float
    # When the newest audio before it was captured.
    newest_captured_seconds: float
    server_stopped_seconds: float | None
    server_was_killed: bool
    host_restarted: bool
    clock_step_seconds: int


@dataclass
class _HeldFrame:
    frame: ObservedFrame
    captured_seconds: float
    lost_before: int


@dataclass
class Simulation:
    seed: int
    clock: ManualClock = field(default_factory=ManualClock)
    storage: MemoryStorage = field(default_factory=MemoryStorage)
    expected: list[ExpectedRecord] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    lost_frames: int = 0
    # Counted by a killed server but never saved.
    forgotten: AudioLossTotals = field(default_factory=AudioLossTotals)

    def __post_init__(self) -> None:
        self.random = random.Random(self.seed)
        self.node = SimulatedNode(self.clock)
        self.batch_frames = self.random.choice((1, 10))
        self.keeps_newest = self.random.random() < 0.5
        self.capacity_frames = self.random.choice((10, 40, 120))
        self.uploads_per_frame = self.random.choice((1.05, 1.2, 1.5, 2, 3, 8, 1_000))
        self.reorders = self.random.random() < 0.3
        self.log.append(
            f"batch={self.batch_frames} keeps_newest={self.keeps_newest} capacity={self.capacity_frames} "
            f"uploads_per_frame={self.uploads_per_frame} reorders={self.reorders}"
        )
        self.held: deque[_HeldFrame] = deque()
        self.lost_before_next = 0
        self.upload_credit = 0.0
        # A batch overtaken by the ones after it, and when it arrives.
        self.overtaken: tuple[float, list[_HeldFrame]] | None = None
        self.node_is_capturing = True
        self.link_is_up = True
        self.recorder: AudioOutageRecorder | None = None
        self.host_boots = 0
        self.host_booted_seconds = -500.0
        self.interruptions: list[Interruption] = []
        self.last_arrival: tuple[int, float] | None = None
        self.newest: ObservedFrame | None = None
        self.newest_captured_seconds = 0.0
        # How far behind live audio the node was at best, since that could last be known.
        self.least_lag_seconds = 0.0
        self.unseen_clock_error_seconds = 0
        # Since the last audio.
        self.server_stopped_seconds: float | None = None
        self.server_was_killed = False
        self.clock_step_seconds = 0
        self.host_restarted = False
        self.node_rebooted = False
        # Received since the server last saved where the stream stands, and what it saved.
        self.unsaved_frames = 0
        self.saved: tuple | None = None
        self.saves_seen = 0
        self.ticks = 0

    # -- the world, a frame at a time -----------------------------------------

    async def advance(self, seconds: float) -> None:
        for _ in range(round(seconds / FRAME_SECONDS)):
            self.ticks += 1
            frame = self.node.capture()
            if self.node_is_capturing:
                self._hold(frame)
            else:
                self.lost_before_next += 1
            if self.link_is_up and self.recorder is not None:
                self._upload()
            if self.recorder is not None and self.ticks % 10 == 0:
                await self.recorder.sweep()
                self._note_save()

    def _note_save(self) -> None:
        if self.storage.stream_saves != self.saves_seen:
            self.saves_seen = self.storage.stream_saves
            self.unsaved_frames = 0
            self.saved = (self.last_arrival, self.newest, self.newest_captured_seconds)

    def _hold(self, frame: ObservedFrame) -> None:
        if len(self.held) >= self.capacity_frames:
            if not self.keeps_newest:
                self.lost_before_next += 1
                return
            dropped = self.held.popleft()
            self._pass_on_lost(dropped.lost_before + 1)
        self.held.append(_HeldFrame(frame, self.clock.seconds, self.lost_before_next))
        self.lost_before_next = 0

    def _upload(self) -> None:
        self.upload_credit = min(self.upload_credit + self.uploads_per_frame, max(self.uploads_per_frame, 12))
        while len(self.held) >= self.batch_frames and self.upload_credit >= self.batch_frames:
            self.upload_credit -= self.batch_frames
            batch = [self.held.popleft() for _ in range(self.batch_frames)]
            if (
                self.reorders
                and self.overtaken is None
                and len(self.held) >= self.batch_frames
                and self.random.random() < 0.2
            ):
                self._pass_on_lost(sum(held.lost_before for held in batch))
                self.overtaken = (self.clock.seconds + self.random.uniform(0.0, 3.0), batch)
                continue
            for held in batch:
                self._deliver(held)
        if self.overtaken is not None and self.clock.seconds >= self.overtaken[0]:
            self._deliver_overtaken()

    def _deliver_overtaken(self) -> None:
        if self.overtaken is None:
            return
        batch, self.overtaken = self.overtaken[1], None
        if self.newest_captured_seconds < batch[0].captured_seconds:
            # Nothing overtook it after all.
            self._pass_on_lost(-sum(held.lost_before for held in batch))
            for held in batch:
                self._deliver(held)
            return
        self._note_interruption()
        for held in batch:
            self._receive(held)

    def _pass_on_lost(self, frames: int) -> None:
        if self.held:
            self.held[0].lost_before += frames
        else:
            self.lost_before_next += frames

    def _deliver(self, held: _HeldFrame) -> None:
        self._note_interruption()
        if self.node_rebooted:
            self._expect_reboot()
        elif held.lost_before:
            self._expect_loss(held)
        if self.node_rebooted or self.host_restarted:
            self.least_lag_seconds = math.inf
            self.unseen_clock_error_seconds = 0
        if self.host_restarted and abs(self.clock_step_seconds) <= self.host_restart_slack_seconds:
            self.unseen_clock_error_seconds = self.clock_step_seconds
        self.node_rebooted = False
        self.newest, self.newest_captured_seconds = held.frame, held.captured_seconds
        self.least_lag_seconds = min(self.least_lag_seconds, self.clock.seconds - held.captured_seconds)
        self._receive(held)

    def _receive(self, held: _HeldFrame) -> None:
        self.last_arrival = (self.clock.wall_ns(), self.clock.seconds)
        self.server_stopped_seconds, self.server_was_killed = None, False
        self.clock_step_seconds, self.host_restarted = 0, False
        self.unsaved_frames += 1
        held.frame.received_ns = self.clock.wall_ns()
        self.recorder.observe(held.frame)

    # -- the truth --------------------------------------------------------------

    def _note_interruption(self) -> None:
        if self.last_arrival is None:
            return
        start_ns, start_seconds = self.last_arrival
        seconds = self.clock.seconds - start_seconds
        if seconds > OUTAGE_MIN_SECONDS + ROUNDING or self.server_stopped_seconds is not None:
            self.interruptions.append(
                Interruption(
                    start_ns,
                    start_seconds,
                    self.clock.seconds,
                    self.newest_captured_seconds,
                    self.server_stopped_seconds,
                    self.server_was_killed,
                    self.host_restarted,
                    self.clock_step_seconds,
                )
            )

    def _causes(self, captured_from: float, captured_to: float, *, seen: bool = True) -> list[Cause]:
        """Of audio captured in this period: one, unless the server cannot tell."""
        readings = self._readings(captured_from, captured_to)
        if self.unseen_clock_error_seconds:
            error = self.unseen_clock_error_seconds
            # Audio a reboot hides has no end to compare.
            readings += self._readings(captured_from - error, captured_to - error * seen)
        if self.least_lag_seconds > self.edge_seconds:
            # It takes the node for live, so all it lost for that much later.
            lag = self.least_lag_seconds
            readings += self._readings(captured_from + lag, captured_to + lag)
            readings += self._readings(captured_from, captured_to + lag)
            readings += [
                [i for i in during if self.clock.seconds - i.end_seconds < SILENT_SECONDS] for during in readings
            ]
        if seen and [] in readings and self._took_too_long(captured_to - captured_from) and any(readings):
            readings = [during for during in readings if during]
        return list(dict.fromkeys(map(self._joined, readings)))

    def _readings(self, captured_from: float, captured_to: float) -> list[list[Interruption]]:
        """What the loss belongs to. An overlap on the edge of what the server can see
        may be left out; an interruption without any overlap may never be counted in."""
        overlapping = []
        sure = []
        for interruption in self.interruptions:
            overlap = min(interruption.end_seconds, captured_to) - max(interruption.start_seconds, captured_from)
            if overlap > ROUNDING:
                sure += [len(overlapping)] * (overlap > 2 * self.edge_seconds)
                overlapping.append(interruption)
        if sure:
            firsts, lasts = range(sure[0] + 1), range(sure[-1], len(overlapping))
        else:
            firsts = lasts = range(len(overlapping))
        readings = [overlapping[first : last + 1] for first in firsts for last in lasts if first <= last]
        if not sure:
            shows_after = [i for i in self.interruptions if i.newest_captured_seconds == self.newest_captured_seconds]
            readings.append(shows_after[-1:])
        return readings

    def _took_too_long(self, lost_seconds: float) -> bool:
        """For the node to have lost it while uploads went on."""
        if not self.interruptions:
            return False
        resumed_seconds = self.clock.seconds - self.interruptions[-1].end_seconds
        return resumed_seconds < SILENT_SECONDS and lost_seconds > resumed_seconds + self.edge_seconds

    @property
    def host_restart_slack_seconds(self) -> float:
        """A clock wrong by no more than this after a host restart looks right."""
        return OUTAGE_MIN_SECONDS + self.capacity_frames * FRAME_SECONDS + 0.1

    @property
    def edge_seconds(self) -> float:
        """How well the server knows where live audio was: a batch and the jitter."""
        return self.batch_frames * FRAME_SECONDS + _JITTER_SECONDS

    def _joined(self, during: list[Interruption]) -> Cause:
        if not during:
            return Cause(self.clock.wall_ns(), 0.0, False, False, 0)
        first, last = during[0], during[-1]
        silent_seconds = None
        if first.server_stopped_seconds is not None:
            silent_seconds = first.server_stopped_seconds - first.start_seconds
        server_was_stopped = silent_seconds is not None and silent_seconds < SILENT_SECONDS
        if first.server_was_killed and 0.0 <= silent_seconds - SILENT_SECONDS <= MAX_UNSAVED_SECONDS:
            server_was_stopped = None
        return Cause(
            first.start_ns,
            last.end_seconds - first.start_seconds,
            server_was_stopped,
            any(interruption.host_restarted for interruption in during),
            sum(abs(interruption.clock_step_seconds) for interruption in during if interruption.host_restarted),
        )

    def _expect_loss(self, held: _HeldFrame) -> None:
        self.lost_frames += held.lost_before
        if held.lost_before * FRAME_SECONDS > OUTAGE_MIN_SECONDS + ROUNDING:
            self.expected.append(
                ExpectedRecord(
                    held.lost_before,
                    self._causes(self.newest_captured_seconds, held.captured_seconds - FRAME_SECONDS),
                    captured=(self.newest.capture_end_ns, held.frame.capture_start_ns),
                )
            )

    def _expect_reboot(self) -> None:
        _, silent_since_seconds = self.last_arrival
        silence = None
        if self.interruptions and self.interruptions[-1].end_seconds == self.clock.seconds:
            silence = self.interruptions.pop()
        # Whatever was still to come from before; under half a second is jitter.
        causes = [
            cause if cause.seconds > OUTAGE_MIN_SECONDS + ROUNDING else None
            for cause in self._causes(self.newest_captured_seconds + _JITTER_SECONDS, silent_since_seconds, seen=False)
        ]
        if self.interruptions:
            unsent_seconds = self.interruptions[-1].end_seconds - self.newest_captured_seconds
            if abs(unsent_seconds - _JITTER_SECONDS) < ROUNDING:
                causes += [None, self._joined(self.interruptions[-1:])]
        if any(causes):
            self.expected.append(ExpectedRecord(None, causes))
        if silence is not None:
            cause = self._joined([silence])
            if cause.seconds > OUTAGE_MIN_SECONDS + ROUNDING or cause.host_restarted:
                self.expected.append(ExpectedRecord(None, [cause], node_restarted=True))
        self.interruptions.clear()

    # -- the server ---------------------------------------------------------------

    async def _start_server(self) -> None:
        booted_seconds, boot_id = self.host_booted_seconds, f"host-boot-{self.host_boots}"
        self.recorder = AudioOutageRecorder(
            self.storage,
            monotonic_seconds=lambda: self.clock.seconds - booted_seconds,
            wall_clock_ns=self.clock.wall_ns,
            config=AudioOutageRecorderConfig(tracker=AudioLossTrackerConfig(
                outage_min_seconds=OUTAGE_MIN_SECONDS, late_audio_window_seconds=SILENT_SECONDS
            )),
            boot_id=lambda: boot_id,
        )
        await self.recorder._resume_streams()

    async def _stop_server(self, *, killed: bool) -> None:
        self.log.append(f"{self.clock.seconds:.1f} server {'killed' if killed else 'stopped'}")
        self._deliver_overtaken()
        if killed:
            for changes in self.recorder._pending_by_node.values():
                for totals in changes.totals_by_day.values():
                    self.forgotten.add(totals)
            self._lose_unsaved_frames()
        else:
            recorder = self.recorder
            for event in recorder._tracker.collect_at_shutdown():
                recorder._apply(event)
            await recorder._write_pending(include_totals=True)
            await recorder._save_streams(stopping=True)
            self._note_save()
        self.recorder = None
        if self.server_stopped_seconds is None:
            self.server_stopped_seconds, self.server_was_killed = self.clock.seconds, killed

    def _lose_unsaved_frames(self) -> None:
        if not self.unsaved_frames:
            return
        assert self.unsaved_frames * FRAME_SECONDS <= MAX_UNSAVED_SECONDS
        self._pass_on_lost(self.unsaved_frames)
        self.unsaved_frames = 0
        self.last_arrival, self.newest, self.newest_captured_seconds = self.saved

    def differences(self) -> list[str]:
        """How the records differ from the truth; empty if they agree."""
        return differences(
            self.expected,
            list(self.storage.outages.values()),
            # The batch next to a gap may have come late.
            capture_tolerance_seconds=self.reorders * self.batch_frames * FRAME_SECONDS,
            host_restart_slack_seconds=self.host_restart_slack_seconds,
        ) + self._wrong_totals()

    def _wrong_totals(self) -> list[str]:
        outage_count = sum(not row.is_open for row in self.storage.outages.values())
        found = []
        for name, truth in (("lost_seconds", self.lost_frames * FRAME_SECONDS), ("outage_count", outage_count)):
            total = getattr(self.storage.totals, name) + getattr(self.forgotten, name)
            if abs(total - truth) > 0.01:
                found.append(f"total {name}: expected {truth}, found {total}")
        return found
