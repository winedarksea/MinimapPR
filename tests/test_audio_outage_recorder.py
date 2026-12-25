from __future__ import annotations

import sqlite3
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
from tests.audio_outage_fixtures import NOON_NS, ManualClock, SimulatedNode

DAY_START_NS = NOON_NS - NOON_NS % NANOSECONDS_PER_DAY


async def _open_storage(path: Path, *node_ids: str, last_seen_ns: int = 1) -> Storage:
    storage = Storage(path)
    await storage.initialize()
    for node_id in node_ids:
        await _save_node(storage, node_id, last_seen_ns=last_seen_ns)
    return storage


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


def _recorder(storage, clock: ManualClock, **config) -> AudioOutageRecorder:
    return AudioOutageRecorder(
        storage, AudioOutageRecorderConfig(**config), monotonic_seconds=clock.monotonic, wall_clock_ns=clock.wall_ns
    )


async def _run_on(node: SimulatedNode, recorder: AudioOutageRecorder, seconds: int = 12) -> None:
    for _ in range(seconds):
        node.stream(recorder.observe, 1.0)
        await recorder.sweep()


async def _outages(storage: Storage):
    return await storage.list_audio_outages(node_id=None, since_ns=0, limit=1000)


async def _daily(storage: Storage):
    return await storage.list_daily_audio_loss(node_id=None, since_ns=0)


@pytest.mark.asyncio
async def test_outages_get_a_record_and_short_gaps_only_count(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a")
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
    assert (outage.is_open, outage.resume, outage.lost_frames) == (False, None, 40)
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
    await storage.close()


@pytest.mark.asyncio
async def test_an_ongoing_outage_is_visible_and_becomes_one_record(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a")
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
    await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reboots", [False, True])
async def test_a_server_restart_is_one_record_that_blames_the_server(tmp_path: Path, reboots: bool) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a", last_seen_ns=clock.wall_ns())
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
    await storage.close()


@pytest.mark.asyncio
async def test_a_server_stop_during_an_outage_is_marked_on_its_record(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a")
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
    assert (ended.id, ended.server_was_stopped, ended.is_open) == (ongoing.id, True, False)
    await second.stop(5.0)
    await storage.close()


@pytest.mark.asyncio
async def test_an_outage_left_open_by_a_killed_server_is_not_stretched_to_now(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a")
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
    await storage.close()


@pytest.mark.asyncio
async def test_a_flapping_link_cannot_fill_the_table(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a")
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
    await storage.close()


@pytest.mark.asyncio
async def test_an_outage_over_midnight_is_divided_between_the_days(tmp_path: Path) -> None:
    clock = ManualClock()
    clock.wall_offset_ns += 43_200 * NANOSECONDS_PER_SECOND - 101 * NANOSECONDS_PER_SECOND
    storage = await _open_storage(tmp_path / "a.db", "node-a")
    recorder, node = _recorder(storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(400.0)
    await _run_on(node, recorder, seconds=75)
    newest, oldest = await _daily(storage)
    assert newest[1] - oldest[1] == NANOSECONDS_PER_DAY
    assert oldest[2].lost_seconds == pytest.approx(100.0, abs=0.1)
    assert newest[2].lost_seconds == pytest.approx(300.0, abs=0.1)
    assert (oldest[2].outage_count, newest[2].outage_count) == (1, 0)
    await storage.close()


@pytest.mark.asyncio
async def test_a_failed_write_is_retried_and_counted_once(tmp_path: Path) -> None:
    clock = ManualClock()
    path = tmp_path / "a.db"
    storage = await _open_storage(path, "node-a")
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
    await storage.close()


@pytest.mark.asyncio
async def test_a_deleted_node_takes_its_records_and_blocks_nobody(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a", "node-b")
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
    await storage.close()


@pytest.mark.asyncio
async def test_housekeeping_expires_records_but_keeps_an_ongoing_outage(tmp_path: Path) -> None:
    clock = ManualClock()
    storage = await _open_storage(tmp_path / "a.db", "node-a", "node-b")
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
    late = await service.run_housekeeping_cycle(now_ns=clock.wall_ns() + 92 * NANOSECONDS_PER_DAY)
    assert late["retention_cleanup"]["audio_outages"] == late["retention_cleanup"]["audio_loss_daily"] == 1
    assert [(row.node_id, row.is_open) for row in await _outages(storage)] == [("node-b", True)]
    await storage.close()


@pytest.mark.asyncio
async def test_an_existing_database_gains_the_tables_and_keeps_its_rows(tmp_path: Path) -> None:
    storage = await _open_storage(tmp_path / "old.db", "node-a")
    await storage.close()
    with sqlite3.connect(tmp_path / "old.db") as connection:
        connection.execute("DROP TABLE audio_outages")
        connection.execute("DROP TABLE audio_loss_daily")
    storage = await _open_storage(tmp_path / "old.db")
    assert await _outages(storage) == []
    assert (await storage.count_nodes_by_status(now_ns=2, degraded_after_seconds=1, offline_after_seconds=2))
    await storage.close()
