"""The spool TTL cleanup sweeps run on their own interval, not every claim poll."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from minimappr.api.spool_consumer import IngestSpoolConsumer
from minimappr.api.spool_consumer_types import IngestSpoolConfig

_NS_PER_SECOND = 1_000_000_000
_TMP_TTL_SECONDS = 1.0
_CLEANUP_INTERVAL_SECONDS = 5.0


class _NeverDeliveredIngestTransport:
    """ready/ stays empty in these tests, so delivery must never happen."""

    async def deliver_binary(self, payload: object) -> None:
        raise AssertionError(f"unexpected delivery: {payload!r}")

    async def deliver_store_forward(self, payload: object) -> None:
        raise AssertionError(f"unexpected delivery: {payload!r}")

    async def deliver_localized_render(self, payload: object) -> None:
        raise AssertionError(f"unexpected delivery: {payload!r}")

    async def deliver_node_heartbeat(self, node: object, **_kwargs: object) -> None:
        raise AssertionError(f"unexpected delivery: {node!r}")


def _spool_consumer(spool_dir: Path, *, cleanup_interval_seconds: float) -> IngestSpoolConsumer:
    consumer = IngestSpoolConsumer(
        config=IngestSpoolConfig(
            spool_dir=spool_dir,
            ready_ttl_seconds=60.0,
            failed_ttl_seconds=86_400.0,
            tmp_ttl_seconds=_TMP_TTL_SECONDS,
            poll_interval_seconds=0.05,
            worker_count=1,
            storage_mode="spool",
            cleanup_interval_seconds=cleanup_interval_seconds,
        ),
        ingest_transport=_NeverDeliveredIngestTransport(),
    )
    consumer.ensure_directories()
    return consumer


def _write_expired_tmp_file(spool_dir: Path, name: str, *, now_ns: int) -> Path:
    path = spool_dir / "tmp" / name
    path.write_bytes(b"partial")
    expired_mtime_seconds = now_ns / _NS_PER_SECOND - _TMP_TTL_SECONDS * 10
    os.utime(path, (expired_mtime_seconds, expired_mtime_seconds))
    return path


@pytest.mark.asyncio
async def test_cleanup_policy_skipped_until_interval_elapses(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    consumer = _spool_consumer(spool_dir, cleanup_interval_seconds=_CLEANUP_INTERVAL_SECONDS)
    now_ns = 1_800_000_000 * _NS_PER_SECOND

    _write_expired_tmp_file(spool_dir, "first.part", now_ns=now_ns)
    first_summary = await consumer.run_once(now_ns=now_ns)
    assert first_summary.cleaned_tmp == 1

    second_tmp_path = _write_expired_tmp_file(spool_dir, "second.part", now_ns=now_ns)
    throttled_summary = await consumer.run_once(now_ns=now_ns + 1 * _NS_PER_SECOND)
    assert throttled_summary.cleaned_tmp == 0
    assert second_tmp_path.exists()

    due_summary = await consumer.run_once(now_ns=now_ns + int(_CLEANUP_INTERVAL_SECONDS * _NS_PER_SECOND))
    assert due_summary.cleaned_tmp == 1
    assert not second_tmp_path.exists()


@pytest.mark.asyncio
async def test_zero_cleanup_interval_cleans_every_poll(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    consumer = _spool_consumer(spool_dir, cleanup_interval_seconds=0.0)
    now_ns = 1_800_000_000 * _NS_PER_SECOND

    for poll_index in range(3):
        _write_expired_tmp_file(spool_dir, f"item-{poll_index}.part", now_ns=now_ns)
        summary = await consumer.run_once(now_ns=now_ns + poll_index)
        assert summary.cleaned_tmp == 1
