"""Analytics reads that overlap: each sees what was committed before it, and agrees with itself."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
from collections.abc import AsyncIterator
from zoneinfo import ZoneInfo

import pytest

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from tests.analytics_route_test_helpers import NOW_NS, store_call

EVERY_CALL = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1)
READERS = 4


@pytest.fixture
async def storage(tmp_path) -> AsyncIterator[Storage]:
    opened = Storage(tmp_path / "overlap.db")
    await opened.initialize()
    async with opened.begin_batch():
        for index in range(300):
            await store_call(opened, f"Species {index}", minutes_ago=60 + index)
    yield opened
    await opened.close()


@contextlib.asynccontextmanager
async def _steady_readers(storage: Storage) -> AsyncIterator[None]:
    """At every moment some other analytics request is under way."""

    async def read_for_ever() -> None:
        while True:
            await storage.label_summaries(EVERY_CALL)
            await storage.list_classifiers()

    readers = [asyncio.create_task(read_for_ever()) for _ in range(READERS)]
    try:
        await asyncio.sleep(0.05)
        yield
    finally:
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)


async def test_a_committed_call_is_in_every_later_answer_while_other_reads_overlap(storage) -> None:
    missed = []
    async with _steady_readers(storage):
        for index in range(40):
            call = await store_call(storage, f"New {index}", minutes_ago=1)
            of_label = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1, label=f"New {index}")
            rows, total, _ = await storage.analytics_detection_page(of_label, limit=10)
            if ([row["id"] for row in rows], total) != ([call], 1):
                missed.append((index, total))
    assert not missed


async def test_the_statements_of_one_answer_agree_while_calls_arrive(storage) -> None:
    of_label = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1, label="Killdeer")
    async def store_for_ever() -> None:
        for index in itertools.count():
            # Newest last, so the first of the recent calls tells how many there were.
            await store_call(storage, "Killdeer", minutes_ago=50 - index / 100)

    writer = asyncio.create_task(store_for_ever())
    answers = []
    async with _steady_readers(storage):
        for _ in range(60):
            answers.append(await storage.label_detail(of_label, time_zone=ZoneInfo("UTC"), recent_limit=1))
    writer.cancel()
    await asyncio.gather(writer, return_exceptions=True)
    assert answers[-1]["total"] > 1
    newest_first, _, _ = await storage.analytics_detection_page(of_label, limit=1_000_000)
    stored = [row["id"] for row in reversed(newest_first)]
    for answer in answers:
        newest = [row["id"] for row in answer["recent"]]
        assert newest == stored[max(0, answer["total"] - 1) : answer["total"]]
