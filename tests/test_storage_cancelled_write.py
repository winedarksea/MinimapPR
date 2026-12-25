"""Cancelling a write must not cost the next writer its own.

A statement already handed to SQLite's thread still runs after the task waiting
for it is cancelled. The write lock was released before that happened, so the
next batch found a transaction it had not opened and failed. Seen at shutdown:
the cancelled cleanup task made the first waiting report disappear.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from minimappr.models import NodeSpec, NodeType

SQLITE_THREAD_BUSY_SECONDS = 0.2


def _node(node_id: str) -> NodeSpec:
    return NodeSpec(id=node_id, node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0))


async def _batch_write(storage) -> None:
    async with storage.begin_batch():
        await storage.upsert_node(_node("cancelled"), 1)


async def _single_write(storage) -> None:
    await storage.upsert_node(_node("cancelled"), 1)


@pytest.mark.parametrize("cancelled_write", [_batch_write, _single_write])
async def test_write_cancelled_in_flight_does_not_fail_the_next_batch(temp_storage, cancelled_write) -> None:
    busy = asyncio.create_task(
        temp_storage._db._execute(time.sleep, SQLITE_THREAD_BUSY_SECONDS)  # its first statement queues behind this
    )
    await asyncio.sleep(0)
    cancelled = asyncio.create_task(cancelled_write(temp_storage))
    await asyncio.sleep(SQLITE_THREAD_BUSY_SECONDS / 4)
    cancelled.cancel()

    async with temp_storage.begin_batch():
        await temp_storage.upsert_node(_node("next"), 1)
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    await busy
    assert [row["id"] for row in await temp_storage.list_nodes()] == ["next"]
