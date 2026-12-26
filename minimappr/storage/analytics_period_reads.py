"""Tells a request over a period with few calls from one over many, by counting them.

The length of a period says little: a day at a busy site holds more calls than a
year at a quiet one. Counting up to the limit reads only the index on the time.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

from minimappr.storage.analytics_read_pool import AnalyticsReadPool


@contextlib.asynccontextmanager
async def snapshot_for_period(
    pool: AnalyticsReadPool, start_ns: int, end_ns: int, *, light_request_calls: int
) -> AsyncIterator[Any]:
    """A snapshot for a query that reads every call heard in `[start_ns, end_ns)`."""
    async with pool.snapshot() as db:
        if not await _has_more_calls(db, start_ns, end_ns, light_request_calls):
            yield db
            return
    async with pool.snapshot(reads_many_calls=True) as db:
        yield db


async def _has_more_calls(db: Any, start_ns: int, end_ns: int, calls: int) -> bool:
    found = await db.execute_fetchall(
        "SELECT 1 FROM detections INDEXED BY idx_detections_ts"
        " WHERE timestamp_ns >= ? AND timestamp_ns < ? LIMIT 1 OFFSET ?",
        (int(start_ns), int(end_ns), calls),
    )
    return bool(list(found))
