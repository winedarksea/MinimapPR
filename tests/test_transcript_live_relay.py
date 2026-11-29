"""S4 split-process relay: ingest-written transcripts reach api-role live clients exactly once."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from minimappr.api.transcript_live_relay import (
    TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE,
    TranscriptLiveRelay,
    TranscriptLiveRelayConfig,
    start_transcript_live_relay,
    stop_transcript_live_relay,
)
from minimappr.storage.db import Storage
from tests.speech_transcript_helpers import make_transcript_record

BASE_AUDIO_TIME_NS = 1_800_000_000_000_000_000


class FakeLiveHub:
    def __init__(self) -> None:
        self.payloads: list[dict] = []

    async def broadcast(self, payload: dict) -> None:
        self.payloads.append(payload)

    def transcript_ids(self) -> list[str]:
        return [payload["transcript"]["id"] for payload in self.payloads]


async def _open_storages(db_path: Path) -> tuple[Storage, Storage]:
    """Separate ingest-writer and api-reader connections, as in the split deployment."""
    ingest_storage = Storage(db_path)
    await ingest_storage.initialize()
    api_storage = Storage(db_path)
    await api_storage.initialize()
    return ingest_storage, api_storage


def test_relay_broadcasts_each_transcript_once_across_polls(tmp_path: Path) -> None:
    async def _run() -> tuple[list[dict], dict]:
        ingest_storage, api_storage = await _open_storages(tmp_path / "split.db")
        hub = FakeLiveHub()
        # Small query page forces the multi-query drain inside one tick.
        relay = TranscriptLiveRelay(
            storage=api_storage, broadcast=hub.broadcast, config=TranscriptLiveRelayConfig(max_rows_per_query=3)
        )
        try:
            await ingest_storage.insert_transcript_record(
                make_transcript_record("history", utterance_start_ns=BASE_AUDIO_TIME_NS)
            )
            assert await relay.poll_once() == 0, "history is not replayed"
            expected_ids = []
            for poll_index, batch_size in enumerate([1, 0, 7, 3]):
                for row_index in range(batch_size):
                    transcript_id = f"txt-{poll_index}-{row_index}"
                    # Audio time deliberately out of insert order: the relay follows commit order.
                    await ingest_storage.insert_transcript_record(
                        make_transcript_record(
                            transcript_id,
                            utterance_start_ns=BASE_AUDIO_TIME_NS - row_index,
                            zone_ids=("zone-a",),
                            track_id="trk-1",
                            attribution_tier="track_position",
                        )
                    )
                    expected_ids.append(transcript_id)
                assert await relay.poll_once() == batch_size
                assert await relay.poll_once() == 0
            assert hub.transcript_ids() == expected_ids
            return hub.payloads, relay.stats()
        finally:
            await ingest_storage.close()
            await api_storage.close()

    payloads, stats = asyncio.run(_run())
    first = payloads[0]
    assert first["type"] == "transcript" and first["event_type"] == "transcript"
    # Same shape FusionNode._on_transcript emits in the combined role (TranscriptRecord.model_dump).
    assert first["transcript"]["zone_ids"] == ["zone-a"]
    assert first["transcript"]["track_id"] == "trk-1"
    assert "zone_ids_json" not in first["transcript"]
    assert stats["broadcast_count"] == 11 and stats["poll_error_count"] == 0


def test_relay_rescans_after_rowid_regression_without_duplicates(tmp_path: Path) -> None:
    async def _run() -> tuple[list[str], dict]:
        ingest_storage, api_storage = await _open_storages(tmp_path / "regress.db")
        hub = FakeLiveHub()
        relay = TranscriptLiveRelay(storage=api_storage, broadcast=hub.broadcast)
        try:
            await relay.initialize_cursor()
            for index in range(5):
                await ingest_storage.insert_transcript_record(
                    make_transcript_record(f"old-{index}", utterance_start_ns=BASE_AUDIO_TIME_NS, created_ns=index + 1)
                )
            await relay.poll_once()
            # Retention expires every row; SQLite then reuses rowids from 1.
            await ingest_storage.delete_transcripts_older_than(cutoff_ns=1_000)
            for index in range(2):
                await ingest_storage.insert_transcript_record(
                    make_transcript_record(f"new-{index}", utterance_start_ns=BASE_AUDIO_TIME_NS)
                )
            await relay.poll_once()
            await relay.poll_once()
            return hub.transcript_ids(), relay.stats()
        finally:
            await ingest_storage.close()
            await api_storage.close()

    broadcast_ids, stats = asyncio.run(_run())
    assert broadcast_ids == [f"old-{index}" for index in range(5)] + ["new-0", "new-1"]
    assert stats["rowid_regression_count"] == 1


def test_relay_task_lifecycle_through_app_state_hooks(tmp_path: Path) -> None:
    async def _run() -> tuple[list[str], dict, object]:
        ingest_storage, api_storage = await _open_storages(tmp_path / "hooks.db")
        hub = FakeLiveHub()
        app = SimpleNamespace(state=SimpleNamespace(storage=api_storage, live_hub=hub))
        try:
            relay = start_transcript_live_relay(app, TranscriptLiveRelayConfig(poll_interval_seconds=0.01))
            # Let the first tick pin the cursor before the ingest side writes.
            for _ in range(100):
                if relay.stats()["cursor_rowid"] is not None:
                    break
                await asyncio.sleep(0.01)
            await ingest_storage.insert_transcript_record(
                make_transcript_record("live-1", utterance_start_ns=BASE_AUDIO_TIME_NS)
            )
            for _ in range(200):
                if hub.payloads:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)  # several more ticks: still exactly one broadcast
            stats = relay.stats()
            await stop_transcript_live_relay(app)
            return hub.transcript_ids(), stats, getattr(app.state, TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE)
        finally:
            await ingest_storage.close()
            await api_storage.close()

    broadcast_ids, stats, relay_after_stop = asyncio.run(_run())
    assert broadcast_ids == ["live-1"]
    assert stats["running"] is True
    assert relay_after_stop is None


def test_relay_survives_poll_errors_and_counts_them(tmp_path: Path) -> None:
    class FailingOnceStorage:
        def __init__(self, inner: Storage) -> None:
            self._inner = inner
            self.failures_left = 1

        def _require_db(self):
            if self.failures_left:
                self.failures_left -= 1
                raise RuntimeError("database is locked")
            return self._inner._require_db()

    async def _run() -> tuple[list[str], dict]:
        ingest_storage, api_storage = await _open_storages(tmp_path / "errors.db")
        hub = FakeLiveHub()
        app = SimpleNamespace(state=SimpleNamespace(storage=FailingOnceStorage(api_storage), live_hub=hub))
        try:
            await ingest_storage.insert_transcript_record(
                make_transcript_record("before-start", utterance_start_ns=BASE_AUDIO_TIME_NS)
            )
            relay = start_transcript_live_relay(app, TranscriptLiveRelayConfig(poll_interval_seconds=0.01))
            for _ in range(100):
                if relay.stats()["cursor_rowid"] is not None:
                    break
                await asyncio.sleep(0.01)
            await ingest_storage.insert_transcript_record(
                make_transcript_record("after-error", utterance_start_ns=BASE_AUDIO_TIME_NS)
            )
            for _ in range(200):
                if hub.payloads:
                    break
                await asyncio.sleep(0.01)
            stats = relay.stats()
            await stop_transcript_live_relay(app)
            return hub.transcript_ids(), stats
        finally:
            await ingest_storage.close()
            await api_storage.close()

    broadcast_ids, stats = asyncio.run(_run())
    assert broadcast_ids == ["after-error"]
    assert stats["poll_error_count"] == 1
