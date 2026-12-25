"""What the outage records of a simulation should say, and how they differ from it."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND
from minimappr.storage.audio_outage_store import AudioLossTotals, AudioOutageRow, AudioServerRun
from tests.audio_outage_fixtures import FRAME_SECONDS

# Off the simulation's step, or rounding would decide ties.
OUTAGE_MIN_SECONDS = 2.05
SILENT_SECONDS = 10.05
ROUNDING = 1e-6


class MemoryStorage:
    """The part of the storage the recorder uses. ``is_failing``: another process blocks it."""

    def __init__(self) -> None:
        self.outages: dict[str, AudioOutageRow] = {}
        self.totals = AudioLossTotals()
        self.is_failing = False
        self.stream_saves = 0
        self._streams: dict = {}
        self._server: AudioServerRun | None = None

    def _write(self) -> None:
        if self.is_failing:
            raise TimeoutError("database is locked")

    async def save_audio_loss_changes(self, node_id, changes) -> None:
        self._write()
        for outage_id, row in changes.outages.items():
            if row is None:
                self.outages.pop(outage_id, None)
            else:
                self.outages[outage_id] = copy.copy(row)
        for totals in changes.totals_by_day.values():
            self.totals.add(totals)

    async def save_audio_streams(self, streams, *, ended_node_ids, server) -> None:
        self._write()
        self._streams.update((stream.node_id, copy.deepcopy(stream)) for stream in streams)
        self._server = server
        self.stream_saves += 1

    async def last_audio_server_run(self):
        return self._server

    async def list_audio_streams(self):
        return [copy.deepcopy(stream) for stream in self._streams.values()]

    async def list_open_audio_outages(self):
        return [copy.copy(row) for row in self.outages.values() if row.is_open]

    async def count_audio_outages_by_day(self, *, since_ns):
        return {}


@dataclass(frozen=True)
class Cause:
    """What a record may say about when and why."""

    start_ns: int
    # Of the interruptions, or 0 for a loss inside the node.
    seconds: float
    # None: too close to call, as a killed server's last sign of life is up to 6 s old.
    server_was_stopped: bool | None
    host_restarted: bool
    # After a host restart.
    clock_error_seconds: int


@dataclass
class ExpectedRecord:
    lost_frames: int | None
    # More than one where only the edge rule decides; None: no record.
    causes: list[Cause | None]
    node_restarted: bool = False
    # When the audio on either side was captured.
    captured: tuple[int, int] | None = None


def differences(
    expected_records: list[ExpectedRecord],
    rows: list[AudioOutageRow],
    *,
    capture_tolerance_seconds: float,
    host_restart_slack_seconds: float,
) -> list[str]:
    """``host_restart_slack_seconds``: how far the wall clock's length of a host restart
    may be off and still count as confirmed."""

    def wrong(expected: ExpectedRecord, row: AudioOutageRow) -> list[str]:
        causes = [cause for cause in expected.causes if cause is not None]
        by_cause = [_wrong_cause(cause, row, host_restart_slack_seconds) for cause in causes]
        return _wrong_loss(expected, row, capture_tolerance_seconds) + min(by_cause, key=len)

    rows = list(rows)
    unmatched = []
    for expected in expected_records:
        # In any order: a row is as old as the first report of its outage.
        match = next((row for row in rows if not wrong(expected, row)), None)
        if match is not None:
            rows.remove(match)
        elif None not in expected.causes:
            unmatched.append(expected)
    found = []
    for expected in unmatched:
        row = rows.pop(0) if rows else None
        what = ", ".join(wrong(expected, row)) if row else "missing"
        found.append(f"{what}\n  expected {expected}\n  found    {row}")
    return found + [f"not expected: {row}" for row in rows]


def _wrong_loss(expected: ExpectedRecord, row: AudioOutageRow, capture_tolerance_seconds: float) -> list[str]:
    wrong = []
    if row.is_open:
        wrong.append("still open")
    if row.lost_frames != expected.lost_frames:
        wrong.append("lost_frames")
    if (row.lost_seconds is None) != (expected.lost_frames is None):
        wrong.append("lost known")
    elif row.lost_seconds is not None and abs(row.lost_seconds - expected.lost_frames * FRAME_SECONDS) > 0.01:
        wrong.append("lost_seconds")
    tolerance_ns = 1_000 + round(capture_tolerance_seconds * NANOSECONDS_PER_SECOND)
    if expected.captured is not None and any(
        abs(found - truth) > tolerance_ns
        for found, truth in zip((row.capture_start_ns, row.capture_end_ns), expected.captured)
    ):
        wrong.append("captured")
    if row.node_restarted != expected.node_restarted:
        wrong.append("node_restarted")
    return wrong


def _wrong_cause(cause: Cause, row: AudioOutageRow, host_restart_slack_seconds: float) -> list[str]:
    wrong = []
    if abs(row.server_start_ns - cause.start_ns) > 1_000:
        wrong.append("start")
    if cause.server_was_stopped not in (None, row.server_was_stopped):
        wrong.append("server_was_stopped")
    clock_was_wrong = cause.clock_error_seconds > host_restart_slack_seconds
    if row.times_uncertain and not cause.host_restarted or clock_was_wrong and not row.times_uncertain:
        wrong.append("times_uncertain")
    elif (row.silent_seconds is None) != row.times_uncertain:
        wrong.append("silent known")
    elif row.silent_seconds is not None:
        tolerance = host_restart_slack_seconds if cause.clock_error_seconds else 0.001
        if abs(row.silent_seconds - cause.seconds) > tolerance:
            wrong.append("length")
    return wrong
