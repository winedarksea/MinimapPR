"""Random link, server, node and clock trouble with known truth, for the outage records.

``run_scenario(seed)`` plays minutes of trouble against a real ``AudioOutageRecorder``
(on storage kept in memory) and returns what the records must say and what they say.

Some situations cannot be told apart from what the server sees. The truth here
follows the recorder's documented choice for each, and the scenarios stay out of
the last three, which it gets wrong:

* Audio a killed server received after its last save counts as lost: at most
  ``MAX_UNSAVED_SECONDS``, with ``start_uncertain_seconds`` on the record.
* A server that stops less than 10 s after the link failed is taken to have begun
  the outage: the node was not yet reported silent.
* Audio lost inside the node while the link is down belongs to the link outage.
* Buffered audio lost in a reboot is gone unseen: its outage has unknown loss.
  Less than 0.5 s of it is taken for jitter.
* Trouble within ``PROOF_SECONDS`` after a restart: that uploads are back to live
  audio takes that long to show, so it would join the restart.
* A backlog drained at exactly the speed of live audio looks like live audio.
* Short gaps of the last minute are missing from a killed server's daily totals.
* A loss not yet settled when the server is killed (about 11 s) goes unrecorded.
"""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass, field
from itertools import zip_longest

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND, ObservedFrame
from minimappr.core.audio_outage_recorder import AudioOutageRecorder
from minimappr.storage.audio_outage_store import AudioLossTotals, AudioOutageRow, AudioServerRun
from tests.audio_outage_fixtures import FRAME_SECONDS, ManualClock, SimulatedNode

MAX_UNSAVED_SECONDS = 6.0  # Saved every 5 s, by a sweep that runs each second.
PROOF_SECONDS = 4.0
_OUTAGE_MIN_SECONDS = 2.0
_SILENT_SECONDS = 10.0
_JITTER_SECONDS = 0.5
_STEPS_SECONDS = (3, -3, 30, -30, 3_600, -3_600)


class MemoryStorage:
    """The part of the storage the recorder uses."""

    def __init__(self) -> None:
        self.outages: dict[str, AudioOutageRow] = {}
        self.totals = AudioLossTotals()
        self._streams: dict = {}
        self._run: AudioServerRun | None = None
        self.stream_saves = 0

    async def save_audio_loss_changes(self, node_id, changes) -> None:
        for outage_id, row in changes.outages.items():
            if row is None:
                self.outages.pop(outage_id, None)
            else:
                self.outages[outage_id] = copy.copy(row)
        for totals in changes.totals_by_day.values():
            self.totals.lost_seconds += totals.lost_seconds
            self.totals.outage_count += totals.outage_count

    async def save_audio_streams(self, streams, *, ended_node_ids, server_alive_ns, stopped_cleanly) -> None:
        self._streams.update((stream.node_id, stream) for stream in streams)
        self._run = AudioServerRun(server_alive_ns, stopped_cleanly)
        self.stream_saves += 1

    async def last_audio_server_run(self):
        return self._run

    async def list_audio_streams(self):
        return [copy.copy(stream) for stream in self._streams.values()]

    async def list_open_audio_outages(self):
        return [copy.copy(row) for row in self.outages.values() if row.is_open]

    async def count_audio_outages_by_day(self, *, since_ns):
        return {}


@dataclass
class ExpectedRecord:
    lost_seconds: float | None
    start_ns: int
    # None: the clock was changed meanwhile.
    seconds: float | None
    server_was_stopped: bool
    node_restarted: bool = False


@dataclass
class _Break:
    """Uploads stopped, until all audio from before they resumed is through."""

    start_ns: int
    start_seconds: float
    end_seconds: float
    server_was_stopped: bool
    clock_stepped: bool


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
    forgotten_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.random = random.Random(self.seed)
        self.node = SimulatedNode(self.clock)
        self.batch_frames = self.random.choice((1, 10))
        self.keeps_newest = self.random.random() < 0.5
        self.capacity_frames = self.random.choice((10, 40, 120))
        self.frames_per_tick = self.random.choice((3, 8, 1_000))
        self.log.append(
            f"batch={self.batch_frames} keeps_newest={self.keeps_newest} "
            f"capacity={self.capacity_frames} frames_per_tick={self.frames_per_tick}"
        )
        self.held: deque[_HeldFrame] = deque()
        self.lost_before_next = 0
        self.node_is_capturing = True
        self.link_is_up = True
        self.recorder: AudioOutageRecorder | None = None
        self.last_arrival: tuple[int, float] | None = None
        self.open_break: _Break | None = None
        # The first server stop since the last audio.
        self.server_stop_seconds: float | None = None
        # Received since the server last saved where the stream stands, and that arrival.
        self.unsaved_frames = 0
        self.saved_arrival: tuple[int, float] | None = None
        self.saves_seen = 0
        self.clock_step_seconds = 0  # Since the last audio.
        self.rebooted = False
        self.newest_captured_seconds = 0.0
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
            self.unsaved_frames, self.saved_arrival = 0, self.last_arrival

    def _hold(self, frame: ObservedFrame) -> None:
        if len(self.held) >= self.capacity_frames:
            if not self.keeps_newest:
                self.lost_before_next += 1
                return
            dropped = self.held.popleft()
            if self.held:
                self.held[0].lost_before += dropped.lost_before + 1
            else:
                self.lost_before_next += dropped.lost_before + 1
        self.held.append(_HeldFrame(frame, self.clock.seconds, self.lost_before_next))
        self.lost_before_next = 0

    def _upload(self) -> None:
        budget = max(self.frames_per_tick, self.batch_frames)
        while len(self.held) >= self.batch_frames and budget >= self.batch_frames:
            budget -= self.batch_frames
            for _ in range(self.batch_frames):
                self._deliver(self.held.popleft())

    def _deliver(self, held: _HeldFrame) -> None:
        now = self.clock.seconds
        if self.rebooted:
            self._expect_reboot(now)
        elif self.last_arrival is not None:
            self._note_break(now)
            if held.lost_before:
                self._expect_loss(held.lost_before, now)
        self.last_arrival = (self.clock.wall_ns(), now)
        self.unsaved_frames += 1
        self.server_stop_seconds, self.clock_step_seconds, self.rebooted = None, 0, False
        if self.open_break is not None and held.captured_seconds >= self.open_break.end_seconds - FRAME_SECONDS / 2:
            self.open_break = None
        self.newest_captured_seconds = held.captured_seconds
        held.frame.received_ns = self.clock.wall_ns()
        self.recorder.observe(held.frame)

    # -- the truth --------------------------------------------------------------

    def _silence(self, now: float) -> _Break:
        start_ns, start_seconds = self.last_arrival
        stopped_seconds = self.server_stop_seconds
        return _Break(
            start_ns,
            start_seconds,
            now,
            server_was_stopped=stopped_seconds is not None and stopped_seconds - start_seconds < _SILENT_SECONDS,
            clock_stepped=self.clock_step_seconds != 0,
        )

    def _note_break(self, now: float) -> None:
        silence = self._silence(now)
        paused_seconds = now - silence.start_seconds
        if self.server_stop_seconds is not None:
            self.open_break = silence
        elif self.open_break is None:
            if paused_seconds > self.batch_frames * FRAME_SECONDS + 0.5:
                self.open_break = silence
        elif paused_seconds > _OUTAGE_MIN_SECONDS:
            self.open_break.end_seconds = now

    def _unsent_seconds(self) -> float:
        return self.open_break.end_seconds - self.newest_captured_seconds

    def _expect_loss(self, lost_frames: int, now: float) -> None:
        self.lost_frames += lost_frames
        lost_seconds = lost_frames * FRAME_SECONDS
        during = self.open_break or _Break(self.clock.wall_ns(), now, now, False, False)
        if lost_seconds > _OUTAGE_MIN_SECONDS + 1e-6:
            self._expect(during, lost_seconds)

    def _expect_reboot(self, now: float) -> None:
        if self.open_break is not None:
            if self._unsent_seconds() > _JITTER_SECONDS and self.open_break.end_seconds - self.open_break.start_seconds > _OUTAGE_MIN_SECONDS + 1e-6:
                self._expect(self.open_break, None)
            self.open_break = None
        silence = self._silence(now)
        if now - silence.start_seconds > _OUTAGE_MIN_SECONDS + 1e-6:
            self._expect(silence, None, node_restarted=True)

    def _expect(self, during: _Break, lost_seconds: float | None, **values) -> None:
        self.expected.append(
            ExpectedRecord(
                lost_seconds,
                during.start_ns,
                None if during.clock_stepped else during.end_seconds - during.start_seconds,
                during.server_was_stopped,
                **values,
            )
        )

    # -- trouble ------------------------------------------------------------------

    async def play(self) -> None:
        await self._start_server()
        await self.advance(20.0)
        for _ in range(self.random.randint(3, 7)):
            trouble = self.random.choice(
                (
                    self._link_outage,
                    self._recurring_stalls,
                    self._loss_inside_the_node,
                    self._reboot,
                    self._reboot_during_backlog,
                    self._server_restart,
                    self._server_restart,
                    self._server_restart_during_link_outage,
                )
            )
            self.log.append(f"{self.clock.seconds:.1f} {trouble.__name__}")
            await trouble()
            await self._catch_up()
            # Short enough for trouble to follow a restart closely.
            await self.advance(self.random.choice((PROOF_SECONDS, 8.0, 15.0, 40.0)))
        await self.advance(15.0)
        await self._stop_server(killed=False)

    async def _catch_up(self) -> None:
        while len(self.held) >= self.batch_frames or self.open_break is not None:
            await self.advance(FRAME_SECONDS)

    async def _link_outage(self) -> None:
        self.link_is_up = False
        await self.advance(self.random.uniform(0.6, 40.0))
        self.link_is_up = True

    async def _recurring_stalls(self) -> None:
        for _ in range(self.random.randint(3, 20)):
            self.link_is_up = False
            await self.advance(self.random.uniform(0.6, 4.0))
            self.link_is_up = True
            await self.advance(self.random.uniform(3.0, 8.0))

    async def _loss_inside_the_node(self) -> None:
        self.node_is_capturing = False
        await self.advance(self.random.uniform(0.3, 6.0))
        self.node_is_capturing = True

    async def _reboot(self) -> None:
        self.held.clear()
        self.clock.seconds += self.random.uniform(0.5, 8.0)
        self.node.reboot(boot_session=f"boot-{self.ticks}", boot_id=self.ticks)
        self.lost_before_next, self.rebooted = 0, True

    async def _reboot_during_backlog(self) -> None:
        await self._link_outage()
        await self.advance(self.random.choice((0.1, 0.5, 1.0)))
        if self.open_break is not None:
            lasted_seconds = self.open_break.end_seconds - self.open_break.start_seconds
            over_limits = (self._unsent_seconds() - _JITTER_SECONDS, lasted_seconds - _OUTAGE_MIN_SECONDS)
            if any(abs(over_limit) < 1e-3 for over_limit in over_limits):
                await self._catch_up()  # On a limit, rounding would decide.
        await self._reboot()

    async def _server_restart(self) -> None:
        killed = self.random.random() < 0.5
        if killed:
            await self.advance(12.0)  # See the module's last ambiguity.
        await self._stop_server(killed=killed)
        await self.advance(self.random.choice((0.5, 4.0, self.random.uniform(4.0, 60.0))))
        if self.clock.seconds - self.server_stop_seconds >= 4.0 and self.random.random() < 0.5:
            self._step_clock()
        await self._start_server()

    async def _server_restart_during_link_outage(self) -> None:
        self.link_is_up = False
        await self.advance(self.random.uniform(12.0, 30.0))
        for _ in range(self.random.randint(1, 2)):
            await self._server_restart()
            await self.advance(self.random.uniform(1.0, 15.0))
        self.link_is_up = True

    def _step_clock(self) -> None:
        seconds = self.random.choice(_STEPS_SECONDS)
        self.log.append(f"{self.clock.seconds:.1f} clock step {seconds}")
        self.clock.wall_offset_ns += seconds * NANOSECONDS_PER_SECOND
        self.node.clock_error_ns -= seconds * NANOSECONDS_PER_SECOND
        self.clock_step_seconds += seconds

    async def _start_server(self) -> None:
        self.recorder = AudioOutageRecorder(
            self.storage, monotonic_seconds=self.clock.monotonic, wall_clock_ns=self.clock.wall_ns
        )
        await self.recorder._resume_streams()

    async def _stop_server(self, *, killed: bool) -> None:
        self.log.append(f"{self.clock.seconds:.1f} server {'killed' if killed else 'stopped'}")
        if not killed:
            recorder = self.recorder
            for event in recorder._tracker.collect_at_shutdown():
                recorder._apply(event)
            await recorder._write_pending(include_totals=True)
            await recorder._save_streams(stopping=True)
            self._note_save()
        else:
            self.forgotten_seconds += sum(
                totals.lost_seconds
                for changes in self.recorder._pending_by_node.values()
                for totals in changes.totals_by_day.values()
            )
        self.recorder = None
        if self.server_stop_seconds is None:
            self.server_stop_seconds = self.clock.seconds
        if self.unsaved_frames:
            assert self.unsaved_frames * FRAME_SECONDS <= MAX_UNSAVED_SECONDS
            first = self.held[0] if self.held else None
            if first is None:
                self.lost_before_next += self.unsaved_frames
            else:
                first.lost_before += self.unsaved_frames
            self.unsaved_frames, self.last_arrival = 0, self.saved_arrival

    # -- the verdict --------------------------------------------------------------

    def differences(self) -> list[str]:
        """How the records differ from the truth; empty if they agree."""
        rows = list(self.storage.outages.values())
        found = []
        for expected, row in zip_longest(self.expected, rows):
            if expected is None:
                found.append(f"not expected: {row}")
                continue
            wrong = ["missing"] if row is None else self._wrong(expected, row)
            if wrong:
                found.append(f"{', '.join(wrong)}\n  expected {expected}\n  found    {row}")
        lost_seconds = self.lost_frames * FRAME_SECONDS - self.forgotten_seconds
        if abs(self.storage.totals.lost_seconds - lost_seconds) > 0.01:
            found.append(f"total lost: expected {lost_seconds}, found {self.storage.totals.lost_seconds}")
        return found

    def _wrong(self, expected: ExpectedRecord, row: AudioOutageRow) -> list[str]:
        # A batch arrives at once: its frames cannot be timed more finely.
        tolerance = self.batch_frames * FRAME_SECONDS + 0.25
        wrong = []
        if row.is_open:
            wrong.append("still open")
        if (row.lost_seconds is None) != (expected.lost_seconds is None):
            wrong.append("lost known")
        elif row.lost_seconds is not None and abs(row.lost_seconds - expected.lost_seconds) > 0.01:
            wrong.append("lost")
        if abs(expected.start_ns - row.server_start_ns) / NANOSECONDS_PER_SECOND > tolerance:
            wrong.append("start")
        if row.times_uncertain != (expected.seconds is None):
            wrong.append("times_uncertain")
        elif expected.seconds is not None and row.server_end_ns is not None:
            seconds = (row.server_end_ns - row.server_start_ns) / NANOSECONDS_PER_SECOND
            if abs(seconds - expected.seconds) > tolerance:
                wrong.append("length")
        if row.server_was_stopped != expected.server_was_stopped:
            wrong.append("server_was_stopped")
        if row.node_restarted != expected.node_restarted:
            wrong.append("node_restarted")
        return wrong


async def run_scenario(seed: int) -> Simulation:
    simulation = Simulation(seed)
    await simulation.play()
    return simulation
