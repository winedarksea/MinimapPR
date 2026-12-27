"""A record the database refuses costs only itself, and the log says so once."""

from __future__ import annotations

import logging
import sqlite3

import pytest

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND
from tests.audio_outage_fixtures import ManualClock, SimulatedNode
from tests.audio_outage_truth import MemoryStorage
from tests.test_audio_outage_recorder import _daily, _outages, _recorder, _run_on, _save_node

# What sirith-tetra-6b9b's clock was ahead by from 2026-12-26 20:39 to 22:39: its
# packet times, a date before 1970 sent as unsigned, did not fit 63 bits.
CLOCK_ERROR_NS = 16_586_916_125_638_746_679


def _lose_seconds(node: SimulatedNode, recorder, seconds: float) -> None:
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(seconds)
    node.stream(recorder.observe, 1.0)


async def test_one_unsavable_record_blocks_neither_the_others_nor_other_nodes(temp_storage, caplog) -> None:
    clock = ManualClock()
    for node_id in ("node-a", "node-b"):
        await _save_node(temp_storage, node_id, last_seen_ns=1)
    recorder = _recorder(temp_storage, clock)
    node, other_node = SimulatedNode(clock), SimulatedNode(clock, node_id="node-b")
    _lose_seconds(node, recorder, 3.0)
    node.clock_error_ns = CLOCK_ERROR_NS
    _lose_seconds(node, recorder, 4.0)
    node.clock_error_ns = 0
    _lose_seconds(node, recorder, 5.0)
    _lose_seconds(other_node, recorder, 6.0)
    clock.seconds += 9.0
    with caplog.at_level(logging.WARNING):
        for _ in range(30):
            clock.seconds += 1.0
            await recorder.sweep()

    settled = [row for row in await _outages(temp_storage) if not row.is_open]
    assert sorted((row.node_id, round(row.lost_seconds)) for row in settled) == [
        ("node-a", 3), ("node-a", 5), ("node-b", 6),
    ]
    totals_by_node = {node_id: totals for node_id, _, totals in await _daily(temp_storage)}
    totals = totals_by_node["node-a"]
    assert (totals.outage_count, totals.outages_without_record) == (3, 1)
    assert totals.lost_seconds == pytest.approx(12.0)
    assert totals_by_node["node-b"].outages_without_record == 0
    assert recorder.snapshot()["waiting_records"] == 0
    (refusal,) = [record.getMessage() for record in caplog.records if "cannot be saved" in record.getMessage()]
    assert "node-a" in refusal and "capture_start_ns" in refusal

    await _run_on(node, recorder)
    _lose_seconds(node, recorder, 7.0)
    await _run_on(node, recorder)
    assert 7 in [round(row.lost_seconds) for row in await _outages(temp_storage) if row.lost_seconds]


async def test_an_ongoing_outage_that_cannot_be_saved_still_counts_when_it_ends(temp_storage) -> None:
    clock = ManualClock()
    await _save_node(temp_storage, "node-a", last_seen_ns=1)
    recorder, node = _recorder(temp_storage, clock), SimulatedNode(clock, clock_error_ns=CLOCK_ERROR_NS)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(30.0)
    await recorder.sweep()
    assert recorder.snapshot()["waiting_records"] == 0
    await _run_on(node, recorder, seconds=75)
    assert await _outages(temp_storage) == []
    ((_, _, totals),) = await _daily(temp_storage)
    assert (totals.outage_count, totals.outages_without_record) == (1, 1)
    assert totals.lost_seconds == pytest.approx(30.0)


class _RefusesLossRecords(MemoryStorage):
    async def save_audio_loss_changes(self, node_id, changes) -> None:
        raise sqlite3.OperationalError("disk I/O error")


async def test_a_lasting_failure_is_logged_now_and_then_though_streams_are_saved(caplog) -> None:
    clock, storage = ManualClock(), _RefusesLossRecords()
    recorder, node = _recorder(storage, clock, failed_write_log_interval_seconds=100.0), SimulatedNode(clock)
    _lose_seconds(node, recorder, 3.0)
    with caplog.at_level(logging.WARNING):
        await _run_on(node, recorder, seconds=250)
    assert storage.stream_saves > 40
    failures = [record.getMessage() for record in caplog.records if "disk I/O error" in record.getMessage()]
    assert 2 <= len(failures) <= 3
    assert recorder.snapshot()["waiting_records"] == 1


async def test_an_outage_saved_as_ongoing_does_not_stay_so_if_its_end_cannot_be_saved(temp_storage) -> None:
    clock = ManualClock()
    await _save_node(temp_storage, "node-a", last_seen_ns=1)
    recorder, node = _recorder(temp_storage, clock), SimulatedNode(clock)
    node.stream(recorder.observe, 1.0)
    node.capture_seconds(30.0)
    await recorder.sweep()
    assert [row.is_open for row in await _outages(temp_storage)] == [True]
    node.clock_error_ns = CLOCK_ERROR_NS
    await _run_on(node, recorder, seconds=75)
    assert await _outages(temp_storage) == []
    ((_, _, totals),) = await _daily(temp_storage)
    assert (totals.outage_count, totals.outages_without_record) == (1, 1)
