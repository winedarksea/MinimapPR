from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND
from minimappr.core.audio_outage_recorder import AudioOutageRecorder, AudioOutageRecorderConfig
from minimappr.core.event_loop_stall_monitor import EventLoopStallMonitor
from minimappr.models import NodeSpec, NodeType
from minimappr.storage.audio_outage_store import NANOSECONDS_PER_DAY
from minimappr.storage.db import Storage
from tests.audio_outage_fixtures import NOON_NS, ManualClock, SimulatedNode, sent_now

DAY_START_NS = NOON_NS - NOON_NS % NANOSECONDS_PER_DAY


@pytest.fixture
async def open_storage(tmp_path: Path):
    """Opens databases and closes them whatever happens: an open one keeps pytest from exiting."""
    opened: list[Storage] = []

    async def _open(name: str, *node_ids: str, last_seen_ns: int = 1) -> Storage:
        storage = Storage(tmp_path / name)
        opened.append(storage)
        await _prepare(storage, *node_ids, last_seen_ns=last_seen_ns)
        return storage

    yield _open
    for storage in opened:
        await storage.close()


async def _open_storage(path: Path, *node_ids: str, last_seen_ns: int = 1) -> Storage:
    storage = Storage(path)
    await _prepare(storage, *node_ids, last_seen_ns=last_seen_ns)
    return storage


async def _prepare(storage: Storage, *node_ids: str, last_seen_ns: int) -> None:
    await storage.initialize()
    for node_id in node_ids:
        await _save_node(storage, node_id, last_seen_ns=last_seen_ns)


async def _save_node(storage: Storage, node_id: str, *, last_seen_ns: int) -> None:
    await storage.upsert_node(
        spec=NodeSpec(
            id=node_id,
            node_type=NodeType.POINT,
            position_m=(0.0, 0.0, 0.0),
            sensor_offsets_m=[(0.0, 0.0, 0.0)],
            capabilities=["audio"],
        ),
        last_seen_ns=last_seen_ns,
    )


def _recorder(
    storage, clock: ManualClock, *, host_restarted: bool = False, knows_boot: bool = True, **config
) -> AudioOutageRecorder:
    booted_seconds = 950.0 if host_restarted else 0.0
    return AudioOutageRecorder(
        storage,
        AudioOutageRecorderConfig(**config),
        monotonic_seconds=lambda: clock.seconds - booted_seconds,
        wall_clock_ns=clock.wall_ns,
        boot_id=lambda: f"booted-at-{booted_seconds}" if knows_boot else None,
    )


async def _run_on(node: SimulatedNode, recorder: AudioOutageRecorder, seconds: int = 12) -> None:
    for _ in range(seconds):
        node.stream(recorder.observe, 1.0)
        await recorder.sweep()


async def _outages(storage: Storage):
    return await storage.list_audio_outages(node_id=None, since_ns=0, limit=1000)


async def _daily(storage: Storage):
    return await storage.list_daily_audio_loss(node_id=None, since_ns=0)


async def test_outages_get_a_record_and_short_gaps_only_count(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    monitor = EventLoopStallMonitor(monotonic_seconds=clock.monotonic)
    recorder.set_event_loop_stall_monitor(monitor)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(0.5)
    node.stream(recorder.observe, 3.0)
    node.capture_seconds(1.0)
    monitor.record_stall(0.7)
    node.capture_seconds(3.0)
    node.counters, node.wifi_rssi_dbm = {"runner_publish_timeout_failures": 9}, -80
    await _run_on(node, recorder, seconds=75)

    (outage,) = await _outages(storage)
    assert outage.lost_seconds == pytest.approx(4.0)
    assert (outage.is_open, outage.lost_frames) == (False, 40)
    assert outage.server_longest_stall_seconds == pytest.approx(0.7)
    assert outage.node_state_before == {
        "runner_publish_timeout_failures": 4, "transport_health": {"wifi_rssi_dbm": -61, "boot_id": 77},
    }
    assert outage.node_state_after["runner_publish_timeout_failures"] == 9
    assert outage.node_state_after["transport_health"]["wifi_rssi_dbm"] == -80
    ((node_id, day_start_ns, totals),) = await _daily(storage)
    assert (node_id, day_start_ns) == ("node-a", DAY_START_NS)
    assert totals.lost_seconds == pytest.approx(4.5)
    assert (totals.outage_count, totals.short_gap_count) == (1, 1)
    assert totals.short_gap_lost_seconds == pytest.approx(0.5)


async def test_an_ongoing_outage_is_visible_and_becomes_one_record(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(30.0)
    await recorder.sweep()
    (ongoing,) = await _outages(storage)
    assert ongoing.is_open and ongoing.server_end_ns is None and ongoing.lost_seconds is None
    # Still listed when it began long before the period asked for.
    assert await storage.list_audio_outages(node_id="node-a", since_ns=NOON_NS * 2, limit=1)
    await _run_on(node, recorder)
    (ended,) = await _outages(storage)
    assert (ended.id, ended.is_open) == (ongoing.id, False)
    assert ended.lost_seconds == pytest.approx(30.0)


@pytest.mark.parametrize("reboots", [False, True])
async def test_a_server_restart_is_one_record_that_blames_the_server(open_storage, reboots: bool) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    node.stream(first.observe, 5.0)
    assert await first.stop(5.0)

    node.capture_seconds(40.0)
    if reboots:
        node.reboot(boot_session="boot-2", boot_id=78)
    second = _recorder(storage, clock)
    second.set_event_loop_stall_monitor(EventLoopStallMonitor(monotonic_seconds=clock.monotonic))
    await second.start()
    await _run_on(node, second)

    (outage,) = await _outages(storage)
    assert outage.server_was_stopped and not outage.is_open
    assert outage.node_restarted is reboots
    assert outage.lost_seconds == (None if reboots else pytest.approx(40.0))
    assert outage.server_longest_stall_seconds is None  # Nobody was watching.
    await second.stop(5.0)


async def test_a_server_stop_during_an_outage_is_marked_on_its_record(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    node.stream(first.observe, 1.0)
    node.capture_seconds(20.0)
    await first.sweep()
    (ongoing,) = await _outages(storage)
    assert not ongoing.server_was_stopped
    await first.stop(5.0)
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(node, second)
    (ended,) = await _outages(storage)
    # The node was gone first: the stop is on record, but not as what began it.
    assert (ended.id, ended.server_was_stopped, ended.is_open) == (ongoing.id, False, False)
    assert ended.server_stopped_ns == pytest.approx(ongoing.server_start_ns + 20 * NANOSECONDS_PER_SECOND, abs=1000)
    await second.stop(5.0)


async def test_an_outage_left_open_by_a_killed_server_is_not_stretched_to_now(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(first.observe, 1.0)
    node.capture_seconds(11.0)
    await first.sweep()
    # Heard for a day by a server that did not close the outage.
    clock.seconds += 86_400
    node.samples += 86_400 * 16_000
    await _save_node(storage, "node-a", last_seen_ns=clock.wall_ns())
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(node, second)
    (outage,) = await _outages(storage)
    assert (outage.is_open, outage.lost_seconds, outage.server_end_ns) == (False, None, None)
    await second.stop(5.0)


async def test_a_flapping_link_cannot_fill_the_table(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock, records_per_node_per_day=3), SimulatedNode(clock)
    for _ in range(8):
        node.stream(recorder.observe, 1.0)
        node.capture_seconds(3.0)
        await recorder.sweep()
    node.capture_seconds(20.0)  # Long enough to be ongoing, also over the limit.
    await recorder.sweep()
    await _run_on(node, recorder, seconds=75)
    assert len(await _outages(storage)) == 3
    ((_, _, totals),) = await _daily(storage)
    assert (totals.outage_count, totals.outages_without_record) == (8, 5)
    assert totals.lost_seconds == pytest.approx(8 * 3.0 + 20.0)


async def test_an_outage_over_midnight_is_divided_between_the_days(open_storage) -> None:
    clock = ManualClock()
    clock.wall_offset_ns += 43_200 * NANOSECONDS_PER_SECOND - 101 * NANOSECONDS_PER_SECOND
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(400.0)
    await _run_on(node, recorder, seconds=75)
    newest, oldest = await _daily(storage)
    assert newest[1] - oldest[1] == NANOSECONDS_PER_DAY
    assert oldest[2].lost_seconds == pytest.approx(100.0, abs=0.1)
    assert newest[2].lost_seconds == pytest.approx(300.0, abs=0.1)
    assert (oldest[2].outage_count, newest[2].outage_count) == (1, 0)


async def test_a_failed_write_is_retried_and_counted_once(open_storage, tmp_path: Path) -> None:
    clock = ManualClock()
    path = tmp_path / "a.db"
    storage = await open_storage(path.name, "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    other_process = sqlite3.connect(path, isolation_level=None)
    other_process.execute("BEGIN IMMEDIATE")
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(3.0)
    await _run_on(node, recorder, seconds=14)
    assert recorder.snapshot()["failed_writes"] >= 1
    other_process.execute("COMMIT")
    await _run_on(node, recorder, seconds=2)
    assert len(await _outages(storage)) == 1
    ((_, _, totals),) = await _daily(storage)
    assert (totals.outage_count, totals.lost_seconds) == (1, pytest.approx(3.0))
    assert recorder.snapshot()["nodes_with_unsaved_changes"] == 0
    other_process.close()


async def test_a_deleted_node_takes_its_records_and_blocks_nobody(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", "node-b")
    recorder = _recorder(storage, clock)
    gone, kept = SimulatedNode(clock), SimulatedNode(clock, node_id="node-b")
    for node in (gone, kept):
        node.stream(recorder.observe, 1.0)
        node.capture_seconds(3.0)
        node.stream(recorder.observe, 1.0)
    await storage.delete_node("node-a")
    await _run_on(kept, recorder)
    assert {row.node_id for row in await _outages(storage)} == {"node-b"}
    await storage.delete_node("node-b")
    assert await _outages(storage) == [] and await _daily(storage) == []


async def test_housekeeping_expires_all_records(open_storage, tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", "node-b")
    recorder = _recorder(storage, clock)
    ended, away = SimulatedNode(clock), SimulatedNode(clock, node_id="node-b")
    away.stream(recorder.observe, 1.0)
    ended.stream(recorder.observe, 1.0)
    ended.capture_seconds(3.0)
    await _run_on(ended, recorder, seconds=75)
    settings = Settings(
        db_path=tmp_path / "a.db",
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "cleanup-policy.json",
    )
    assert settings.retention_audio_outages_seconds == 90 * 86_400
    service = CleanupService(settings=settings, storage=storage)

    early = await service.run_housekeeping_cycle(now_ns=clock.wall_ns() + 89 * NANOSECONDS_PER_DAY)
    assert early["retention_cleanup"]["audio_outages"] == early["retention_cleanup"]["audio_loss_daily"] == 0
    assert len(await _outages(storage)) == 2
    late = await service.run_housekeeping_cycle(now_ns=clock.wall_ns() + 92 * NANOSECONDS_PER_DAY)
    # The one still open as well: a node away that long is not coming back.
    assert late["retention_cleanup"]["audio_outages"] == 2
    assert late["retention_cleanup"]["audio_loss_daily"] == 1
    assert await _outages(storage) == [] and await _daily(storage) == []
    assert not list(await storage._db.execute_fetchall("SELECT * FROM audio_streams"))
    # If it does come back, the record is complete.
    away.capture_seconds(3.0)
    await _run_on(away, recorder)
    (returned,) = [row for row in await _outages(storage) if row.node_id == "node-b"]
    assert returned.lost_seconds is not None and not returned.is_open


async def test_an_existing_database_gains_the_tables_and_keeps_its_rows(open_storage, tmp_path: Path) -> None:
    storage = await open_storage("old.db", "node-a")
    await storage.close()
    with sqlite3.connect(tmp_path / "old.db") as connection:
        connection.execute("DROP TABLE audio_outages")
        connection.execute("DROP TABLE audio_loss_daily")
    storage = await open_storage("old.db")
    assert await _outages(storage) == []
    assert (await storage.count_nodes_by_status(now_ns=2, degraded_after_seconds=1, offline_after_seconds=2))


async def _kill(recorder: AudioOutageRecorder) -> None:
    """The process dies: nothing more is settled or saved."""
    task, recorder._sweep_task = recorder._sweep_task, None
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_a_killed_server_leaves_its_restart_on_record(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=18)
    last_heard_ns = clock.wall_ns()
    await _save_node(storage, "node-a", last_seen_ns=last_heard_ns)
    await _kill(first)

    node.capture_seconds(40.0)
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(node, second, seconds=75)

    (outage,) = await _outages(storage)
    assert outage.server_was_stopped and not outage.is_open
    # What came after the last save is counted as lost; the record says how much that can be.
    assert outage.start_uncertain_seconds == 5.0
    assert 40.0 <= outage.lost_seconds <= 45.1
    assert 0 <= last_heard_ns - outage.server_start_ns <= 5.1 * NANOSECONDS_PER_SECOND
    ((_, _, totals),) = await _daily(storage)
    assert (totals.outage_count, totals.lost_seconds) == (1, pytest.approx(outage.lost_seconds))
    await second.stop(5.0)


@pytest.mark.parametrize("killed", [False, True])
async def test_a_node_gone_for_days_is_not_blamed_on_a_later_server_stop(open_storage, killed: bool) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    node = SimulatedNode(clock)
    first = _recorder(storage, clock)
    await first.start()
    node.stream(first.observe, 5.0)
    left_ns = clock.wall_ns()
    clock.seconds += 3 * 86_400
    node.samples += 3 * 86_400 * 16_000
    await first.sweep()
    stopped_ns = clock.wall_ns()
    await (_kill(first) if killed else first.stop(5.0))
    for _ in range(2):  # A second stop does not replace the first.
        node.capture_seconds(60.0)
        server = _recorder(storage, clock)
        await server.start()
        await server.sweep()
        (outage,) = await _outages(storage)
        assert outage.is_open and not outage.server_was_stopped
        assert (outage.server_start_ns, outage.server_stopped_ns) == (left_ns, stopped_ns)
        await server.stop(5.0)
    server = _recorder(storage, clock)
    await server.start()
    await _run_on(node, server)
    (outage,) = await _outages(storage)
    assert (outage.server_was_stopped, outage.server_stopped_ns) == (False, stopped_ns)
    assert outage.lost_seconds == pytest.approx(3 * 86_400 + 120.0)
    assert outage.start_uncertain_seconds == 0.0
    await server.stop(5.0)


async def test_another_server_in_between_is_not_counted_as_loss(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    node.stream(first.observe, 5.0)
    await first.stop(5.0)
    node.capture_seconds(86_400.0 / 100)  # Received by a version that keeps no such records.
    await _save_node(storage, "node-a", last_seen_ns=clock.wall_ns())
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(node, second)
    assert await _outages(storage) == []
    await second.stop(5.0)


async def test_the_record_limit_survives_restarts_and_restart_losses_still_count(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    node = SimulatedNode(clock)
    for _ in range(3):
        recorder = _recorder(storage, clock, records_per_node_per_day=2)
        await recorder.start()
        for _ in range(3):
            node.stream(recorder.observe, 1.0)
            node.capture_seconds(3.0)
            await recorder.sweep()
        await _run_on(node, recorder)
        await recorder.stop(5.0)
        node.capture_seconds(20.0)
    recorder = _recorder(storage, clock, records_per_node_per_day=2)
    await recorder.start()
    await _run_on(node, recorder)
    await recorder.stop(5.0)
    assert len(await _outages(storage)) == 2
    ((_, _, totals),) = await _daily(storage)
    assert (totals.outage_count, totals.outages_without_record) == (12, 10)
    assert totals.lost_seconds == pytest.approx(9 * 3.0 + 3 * 20.0)


async def test_a_forgotten_node_is_not_reported_as_silent(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    recorder.forget_node("node-a")
    clock.seconds += 60.0
    await recorder.sweep()
    assert await _outages(storage) == []


async def test_saving_gives_way_at_once_while_another_process_writes(open_storage, tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    clock.seconds += 11.0
    with contextlib.closing(sqlite3.connect(tmp_path / "a.db", isolation_level=None)) as other_process:
        other_process.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        await recorder.sweep()
        # Ingest writes queue behind this one; SQLite's own wait would be 5 s.
        assert time.monotonic() - started < 2.0
        assert recorder.snapshot()["failed_writes"] >= 1


def _step_server_clock(clock: ManualClock, node: SimulatedNode, seconds: int) -> None:
    clock.wall_offset_ns += seconds * NANOSECONDS_PER_SECOND
    node.clock_error_ns -= seconds * NANOSECONDS_PER_SECOND


@pytest.mark.parametrize("host_restarted", [False, True])
@pytest.mark.parametrize("held_seconds", [0.0, 3.0])
@pytest.mark.parametrize("step_seconds", [0, 3_600, -3_600, 40 * 86_400])
async def test_a_clock_step_over_a_restart_distorts_no_record(
    open_storage, step_seconds, held_seconds, host_restarted
) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=16)
    last_heard_ns = clock.wall_ns()
    await _kill(first)
    held = node.capture_seconds(held_seconds)
    node.capture_seconds(40.0)
    _step_server_clock(clock, node, step_seconds)
    second = _recorder(storage, clock, host_restarted=host_restarted)
    second.set_event_loop_stall_monitor(EventLoopStallMonitor(monotonic_seconds=clock.monotonic))
    await second.start()
    for frame in held:
        frame.received_ns = clock.wall_ns()
        second.observe(frame)
    await _run_on(node, second, seconds=30)
    node.capture_seconds(5.0)
    await _run_on(node, second, seconds=75)

    link, restart = sorted(await _outages(storage), key=lambda row: row.lost_seconds)
    # Within one boot of the host nothing depends on the wall clock.
    assert restart.server_was_stopped and restart.times_uncertain is (host_restarted and step_seconds != 0)
    if restart.times_uncertain:
        assert restart.silent_seconds is None
    else:
        assert restart.silent_seconds == pytest.approx(40.1 + held_seconds, abs=5.1)
    assert restart.server_longest_stall_seconds is None
    assert 40.0 <= restart.lost_seconds <= 45.1
    assert 0 <= last_heard_ns - restart.server_start_ns <= 5.1 * NANOSECONDS_PER_SECOND
    assert link.lost_seconds == pytest.approx(5.0)
    assert not link.server_was_stopped and not link.times_uncertain
    assert link.silent_seconds == pytest.approx(5.1)
    daily = await _daily(storage)
    assert len(daily) == (2 if step_seconds > 86_400 else 1)
    assert sum(totals.lost_seconds for _, _, totals in daily) == pytest.approx(restart.lost_seconds + 5.0)
    await second.stop(5.0)


@pytest.mark.parametrize("host_restarted", [False, True])
async def test_nothing_lost_over_a_restart_with_a_clock_step_leaves_no_trace(open_storage, host_restarted) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=16)
    await first.stop(5.0)
    held = node.capture_seconds(5.0)
    _step_server_clock(clock, node, 3_600)
    second = _recorder(storage, clock, host_restarted=host_restarted)
    await second.start()
    for frame in held:
        frame.received_ns = clock.wall_ns()
        second.observe(frame)
    await _run_on(node, second, seconds=30)
    assert await _outages(storage) == []
    node.samples += 3 * 16_000  # Lost inside the node.
    await _run_on(node, second)
    (loss,) = await _outages(storage)
    assert (loss.server_was_stopped, loss.server_end_ns - loss.server_start_ns) == (False, 0)
    await second.stop(5.0)


@pytest.mark.parametrize("host_restarted", [False, True])
async def test_a_node_reboot_over_a_restart_is_recorded_even_if_the_clock_went_back(
    open_storage, host_restarted
) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=16)
    await first.stop(5.0)
    clock.seconds += 40.0
    _step_server_clock(clock, node, -3_600)
    node.reboot(boot_session="boot-2", boot_id=78)
    second = _recorder(storage, clock, host_restarted=host_restarted)
    await second.start()
    await _run_on(node, second)
    (outage,) = await _outages(storage)
    assert outage.node_restarted and outage.server_was_stopped and outage.times_uncertain is host_restarted
    assert outage.silent_seconds == (None if host_restarted else pytest.approx(40.1))
    assert outage.lost_seconds is None
    await second.stop(5.0)


async def test_waiting_records_are_limited_overall_but_every_loss_counts(open_storage, tmp_path: Path, caplog) -> None:
    clock = ManualClock()
    node_ids = [f"node-{index}" for index in range(4)]
    storage = await open_storage("a.db", *node_ids)
    recorder = _recorder(storage, clock, waiting_records_limit=3)
    nodes = [SimulatedNode(clock, node_id=node_id) for node_id in node_ids]
    with contextlib.closing(sqlite3.connect(tmp_path / "a.db", isolation_level=None)) as other_process:
        other_process.execute("BEGIN IMMEDIATE")
        for node in nodes:
            for _ in range(2):
                node.stream(recorder.observe, 1.0)
                node.capture_seconds(3.0)
            node.stream(recorder.observe, 1.0)
        clock.seconds += 9.0
        await recorder.sweep()
        assert recorder.snapshot()["waiting_records"] == 3
        other_process.execute("COMMIT")
    clock.seconds += 61.0
    await recorder.sweep()
    assert recorder.snapshot()["waiting_records"] == 0
    recorded = len([row for row in await _outages(storage) if not row.is_open])
    assert 1 <= recorded <= 3
    daily = await _daily(storage)
    assert sum(totals.lost_seconds for _, _, totals in daily) == pytest.approx(4 * 2 * 3.0)
    assert sum(totals.outages_without_record for _, _, totals in daily) == 4 * 2 - recorded
    assert len([record for record in caplog.records if "records are waiting" in record.message]) == 1


async def test_a_deleted_node_does_not_keep_the_other_streams_from_being_saved(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", "node-b")
    recorder = _recorder(storage, clock)
    for node_id in ("node-a", "node-b"):
        SimulatedNode(clock, node_id=node_id).stream(recorder.observe, 1.0)
    await storage.delete_node("node-a")  # By another process: the recorder is not told.
    await recorder.sweep()
    assert [row.node_id for row in await storage.list_audio_streams()] == ["node-b"]
    assert recorder.snapshot()["failed_writes"] == 0


@pytest.mark.parametrize("batch_seconds", [0.1, 1.0])
async def test_trouble_after_a_restart_without_loss_is_not_the_restarts(open_storage, batch_seconds) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    node = SimulatedNode(clock)

    async def stream(recorder: AudioOutageRecorder, seconds: float, batch: float = batch_seconds) -> None:
        for _ in range(round(seconds / batch)):
            for frame in node.capture_seconds(batch):
                frame.received_ns = clock.wall_ns()
                recorder.observe(frame)
            await recorder.sweep()

    first = _recorder(storage, clock)
    await first.start()
    await stream(first, 18.0)
    await first.stop(5.0)
    second = _recorder(storage, clock)
    await second.start()
    await stream(second, 5.0)
    node.capture_seconds(30.0)
    await stream(second, 12.0)
    await second.stop(5.0)
    third = _recorder(storage, clock)
    await third.start()
    await stream(third, 3.0)
    for _ in range(20):  # The link stalls again and again, but everything arrives.
        await stream(third, 3.0, batch=3.0)
        await stream(third, 5.0)
    node.samples += 3 * 16_000  # Lost inside the node.
    await stream(third, 75.0)

    inside, link = await _outages(storage)
    for outage, lost_seconds, seconds in ((link, 30.0, 30.0 + batch_seconds), (inside, 3.0, 0.0)):
        assert outage.lost_seconds == pytest.approx(lost_seconds)
        lasted_seconds = (outage.server_end_ns - outage.server_start_ns) / NANOSECONDS_PER_SECOND
        assert lasted_seconds == pytest.approx(seconds, abs=batch_seconds + 0.01)
        assert not outage.server_was_stopped
    await third.stop(5.0)


async def test_a_backlog_that_trickles_in_after_a_restart_is_not_live_audio(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=18)
    await first.stop(5.0)
    held = node.capture_seconds(4.0)
    node.capture_seconds(20.0)
    second = _recorder(storage, clock)
    await second.start()
    for frame in held:  # A quarter as fast as it was captured, while live audio is dropped.
        node.capture_seconds(0.4)
        frame.received_ns = clock.wall_ns()
        second.observe(frame)
    await _run_on(node, second)
    (outage,) = await _outages(storage)
    assert outage.lost_seconds == pytest.approx(20.0 + 16.0)
    assert outage.server_was_stopped and not outage.times_uncertain
    await second.stop(5.0)


@pytest.mark.parametrize("uploads_per_frame", [1.2, 1.5, 3.0])
@pytest.mark.parametrize("stall_seconds", [0.0, 2.5])
async def test_a_loss_behind_a_slow_backlog_belongs_to_the_restart(
    open_storage, uploads_per_frame, stall_seconds
) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=18)
    await first.stop(5.0)
    # The node keeps the oldest 12 s, and drops live audio until there is room again.
    held = node.capture_seconds(12.0)
    node.capture_seconds(30.0)
    second = _recorder(storage, clock)
    await second.start()
    credit = 0.0
    lost_frames = 300
    while held:
        node.capture()
        lost_frames += 1
        credit += uploads_per_frame
        if len(held) == 90:
            lost_frames += len(node.capture_seconds(stall_seconds))
        while held and credit >= 1.0:
            credit -= 1.0
            frame = held.pop(0)
            frame.received_ns = clock.wall_ns()
            second.observe(frame)
    await _run_on(node, second)

    (outage,) = await _outages(storage)
    assert outage.lost_frames == lost_frames
    assert outage.server_was_stopped and not outage.times_uncertain
    if not stall_seconds:  # Which else may be part of it.
        assert outage.silent_seconds == pytest.approx(42.1)
    await second.stop(5.0)


async def test_what_a_killed_server_did_not_save_says_nothing_about_the_clock(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first, seconds=20)
    await _kill(first)
    held = node.capture_seconds(3.0)
    node.capture_seconds(40.0)
    second = _recorder(storage, clock, host_restarted=True)
    await second.start()
    for frame in held:
        frame.received_ns = clock.wall_ns()
        second.observe(frame)
    await _run_on(node, second)
    unsaved, restart = sorted(await _outages(storage), key=lambda row: row.lost_seconds)
    assert 2.0 < unsaved.lost_seconds < 5.1
    assert restart.lost_seconds == pytest.approx(40.0)
    assert unsaved.server_was_stopped and restart.server_was_stopped and not restart.times_uncertain
    await second.stop(5.0)


async def test_a_wrong_clock_after_a_host_restart_does_not_touch_the_outage_before(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first)
    node.capture_seconds(4.0)
    node.stream(first.observe, 3.0)
    stopped_ns = clock.wall_ns()
    await first.stop(5.0)
    node.capture_seconds(28.0)
    _step_server_clock(clock, node, -30)
    second = _recorder(storage, clock, host_restarted=True)
    await second.start()
    await _run_on(node, second)
    link, restart = sorted(await _outages(storage), key=lambda row: row.lost_seconds)
    assert (link.server_was_stopped, link.silent_seconds) == (False, pytest.approx(4.1))
    assert restart.server_was_stopped and restart.times_uncertain
    assert restart.server_start_ns == stopped_ns
    await second.stop(5.0)


async def test_without_a_boot_id_the_wall_clock_needs_confirming(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock, knows_boot=False), SimulatedNode(clock)
    await first.start()
    await _run_on(node, first)
    await first.stop(5.0)
    node.capture_seconds(40.0)
    _step_server_clock(clock, node, 3_600)
    second = _recorder(storage, clock, host_restarted=True, knows_boot=False)
    await second.start()
    await _run_on(node, second)
    (outage,) = await _outages(storage)
    assert outage.server_was_stopped and outage.times_uncertain
    await second.stop(5.0)


@pytest.mark.parametrize(
    "bad_state",
    ["{cut off", "[1, 2]", '{"next_position": 5}', "drop live_lead_seconds", "next_position is text", "no rate"],
)
async def test_an_unreadable_stream_costs_no_other_node_its_restart_record(open_storage, caplog, bad_state) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", "node-b", last_seen_ns=clock.wall_ns())
    first = _recorder(storage, clock)
    bad, good = SimulatedNode(clock), SimulatedNode(clock, node_id="node-b")
    await first.start()
    bad.stream(first.observe, 1.0)
    good.stream(first.observe, 1.0)
    await first.stop(5.0)
    ((state_text,),) = map(
        tuple, await storage._db.execute_fetchall("SELECT state FROM audio_streams WHERE node_id = 'node-a'")
    )
    state = json.loads(state_text)
    if bad_state == "drop live_lead_seconds":
        del state["live_lead_seconds"]
    elif bad_state == "next_position is text":
        state["next_position"] = "5"
    elif bad_state == "no rate":
        state["units_per_second"] = 0
    bad_text = bad_state if bad_state[0] in "{[" else json.dumps(state)
    await storage._db.execute("UPDATE audio_streams SET state = ? WHERE node_id = 'node-a'", (bad_text,))
    await storage._db.commit()

    good.capture_seconds(40.0)
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(good, second)
    (outage,) = await _outages(storage)
    assert (outage.node_id, outage.server_was_stopped) == ("node-b", True)
    assert outage.lost_seconds == pytest.approx(40.0)
    assert [record for record in caplog.records if "node-a" in record.getMessage()]
    assert [row.node_id for row in await storage.list_audio_streams()] == ["node-b"]
    # The node starts afresh when it is heard again.
    bad.stream(second.observe, 1.0)
    await second.stop(5.0)
    assert len(await storage.list_audio_streams()) == 2


async def test_audio_received_in_the_moment_of_a_save_is_not_lost_to_the_restart(open_storage) -> None:
    clock = ManualClock()
    storage = await open_storage("a.db", "node-a", last_seen_ns=clock.wall_ns())
    first, node = _recorder(storage, clock), SimulatedNode(clock)
    await first.start()
    node.stream(first.observe, 5.0)
    *batch, last = sent_now(clock, node.capture_seconds(1.0))
    for frame in batch:
        first.observe(frame)
    await first._save_streams(stopping=False)
    first.observe(last)
    await first.stop(5.0)
    second = _recorder(storage, clock)
    await second.start()
    await _run_on(node, second, seconds=75)
    assert await _daily(storage) == []
    await second.stop(5.0)
