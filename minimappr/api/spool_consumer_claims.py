"""Claim management for filesystem ingest spool consumption."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

from minimappr.api.journal_state import JournalConsumerCursor, JournalConsumerStateStore
from minimappr.api.spool_consumer_types import ClaimedIngestItem, ClaimedLocalizedNodeHeartbeatItem, ClaimedLocalizedRenderItem


def _localized_manifest_item_is_cursor_covered(
    item: ClaimedLocalizedRenderItem | ClaimedLocalizedNodeHeartbeatItem,
    journal_consumer_state_path: Path,
    consumer_name: str,
) -> bool:
    if not item.cursor_updates:
        return False
    state_store = JournalConsumerStateStore(journal_consumer_state_path)
    cursor_by_stream = state_store.load_cursors(consumer_name)
    return all(
        _cursor_covers_entry(
            cursor_by_stream.get(cursor_update.stream_key),
            cursor_update.journal_epoch,
            cursor_update.journal_sequence,
        )
        for cursor_update in item.cursor_updates
    )


def _list_ready_manifests_oldest_first(ready_dir: Path) -> list[Path]:
    manifests = [path for path in ready_dir.glob("*.json") if path.is_file()]

    def _sort_key(path: Path) -> str:
        stem = path.stem
        if stem and stem[0].isdigit():
            return stem
        try:
            return str(path.stat().st_mtime_ns)
        except Exception:  # noqa: BLE001
            return stem

    return sorted(manifests, key=_sort_key)


def _claim_manifest(manifest_path: Path, processing_dir: Path) -> Path | None:
    processing_dir.mkdir(parents=True, exist_ok=True)
    destination = processing_dir / manifest_path.name
    try:
        manifest_path.replace(destination)
    except FileNotFoundError:
        return None
    return destination


def _load_claimed_spool_item(manifest_path: Path) -> ClaimedIngestItem:
    with manifest_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    body_filename = str(metadata["body_filename"])
    if Path(body_filename).name != body_filename:
        raise ValueError(f"Invalid spool body filename {body_filename!r}")
    body_path = manifest_path.parent / body_filename
    ready_body_path = manifest_path.parent.parent / "ready" / body_filename
    if not body_path.exists() and ready_body_path.exists():
        ready_body_path.replace(body_path)
    if not body_path.is_file():
        raise FileNotFoundError(f"Spool body file missing for {manifest_path.name}: {body_filename}")
    return ClaimedIngestItem(
        ingest_id=str(metadata.get("spool_id") or manifest_path.stem),
        source_kind="spool",
        endpoint=str(metadata["endpoint"]),
        received_ns=int(metadata["received_ns"]),
        body_path=body_path,
        cleanup_paths=(body_path, manifest_path),
    )


def _load_claimed_journal_item(claim_path: Path, journal_streams_dir: Path) -> ClaimedIngestItem:
    with claim_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if str(metadata.get("source_kind", "")).strip().lower() != "journal":
        raise ValueError(f"Invalid journal claim file {claim_path.name}: missing source_kind=journal")

    journal_id = str(metadata.get("journal_id") or _journal_id_from_claim_path(claim_path))
    stream_key = str(metadata["stream_key"])
    if Path(stream_key).name != stream_key:
        raise ValueError(f"Invalid journal stream key {stream_key!r}")

    segment_id = str(metadata["segment_id"])
    if Path(segment_id).name != segment_id:
        raise ValueError(f"Invalid journal segment id {segment_id!r}")

    journal_epoch = int(metadata["journal_epoch"])
    journal_sequence = int(metadata["journal_sequence"])
    body_offset_bytes = int(metadata["body_offset_bytes"])
    body_length_bytes = int(metadata["body_length_bytes"])
    if body_offset_bytes < 0 or body_length_bytes < 0:
        raise ValueError(f"Journal entry {journal_id} has invalid byte range")

    segment_path = journal_streams_dir / stream_key / "segments" / f"{segment_id}.bin"
    if not segment_path.is_file():
        raise FileNotFoundError(
            f"Journal segment file missing for {claim_path.name}: {segment_path.name}"
        )

    return ClaimedIngestItem(
        ingest_id=journal_id,
        source_kind="journal",
        endpoint=str(metadata["endpoint"]),
        received_ns=int(metadata.get("ingest_received_ns") or metadata["received_ns"]),
        cleanup_paths=(claim_path,),
        stream_key=stream_key,
        journal_epoch=journal_epoch,
        journal_sequence=journal_sequence,
        segment_path=segment_path,
        body_offset_bytes=body_offset_bytes,
        body_length_bytes=body_length_bytes,
        integrity_hash=str(metadata.get("integrity_hash") or ""),
        sample_index_start=_optional_int(metadata.get("sample_index_start")),
        sample_count=_optional_int(metadata.get("sample_count")),
    )


def _delete_item_files(paths: tuple[Path, ...]) -> None:
    for path in paths:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def _complete_claimed_item(
    item: ClaimedIngestItem | ClaimedLocalizedRenderItem | ClaimedLocalizedNodeHeartbeatItem,
    journal_consumer_state_path: Path,
    consumer_name: str,
    status: str,
) -> None:
    if isinstance(item, (ClaimedLocalizedRenderItem, ClaimedLocalizedNodeHeartbeatItem)):
        state_store = JournalConsumerStateStore(journal_consumer_state_path)
        handled_ns = time.time_ns()
        for cursor_update in item.cursor_updates:
            state_store.mark_handled(
                consumer_name=consumer_name,
                stream_key=cursor_update.stream_key,
                journal_epoch=cursor_update.journal_epoch,
                journal_sequence=cursor_update.journal_sequence,
                journal_id=cursor_update.journal_id,
                status=status,
                handled_ns=handled_ns,
            )
        _delete_item_files(item.cleanup_paths)
        return
    if item.source_kind == "journal":
        if item.stream_key is None or item.journal_epoch is None or item.journal_sequence is None:
            raise ValueError(f"Journal item {item.ingest_id} is missing durable cursor metadata")
        JournalConsumerStateStore(journal_consumer_state_path).mark_handled(
            consumer_name=consumer_name,
            stream_key=item.stream_key,
            journal_epoch=item.journal_epoch,
            journal_sequence=item.journal_sequence,
            journal_id=item.ingest_id,
            status=status,
            handled_ns=time.time_ns(),
        )
    _delete_item_files(item.cleanup_paths)


def _move_claimed_item_to_failed(
    manifest_path: Path,
    failed_dir: Path,
    journal_consumer_state_path: Path,
    consumer_name: str,
    detail: str,
) -> None:
    failed_dir.mkdir(parents=True, exist_ok=True)
    body_path: Path | None = None
    with contextlib.suppress(Exception):
        with manifest_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if str(metadata.get("source_kind", "")).strip().lower() == "journal_localized_render_manifest":
            state_store = JournalConsumerStateStore(journal_consumer_state_path)
            handled_ns = time.time_ns()
            for payload in metadata.get("cursor_updates", []):
                state_store.mark_handled(
                    consumer_name=consumer_name,
                    stream_key=str(payload["stream_key"]),
                    journal_epoch=int(payload["journal_epoch"]),
                    journal_sequence=int(payload["journal_sequence"]),
                    journal_id=str(payload["journal_id"]),
                    status="failed",
                    handled_ns=handled_ns,
                    detail=detail,
                )
            for filename in metadata.get("cleanup_filenames", []):
                path = manifest_path.parent / str(filename)
                if path.exists():
                    path.replace(failed_dir / path.name)
            if manifest_path.exists():
                manifest_path.replace(failed_dir / manifest_path.name)
            return
        if str(metadata.get("source_kind", "")).strip().lower() == "journal":
            JournalConsumerStateStore(journal_consumer_state_path).mark_handled(
                consumer_name=consumer_name,
                stream_key=str(metadata["stream_key"]),
                journal_epoch=int(metadata["journal_epoch"]),
                journal_sequence=int(metadata["journal_sequence"]),
                journal_id=str(metadata.get("journal_id") or _journal_id_from_claim_path(manifest_path)),
                status="failed",
                handled_ns=time.time_ns(),
                detail=detail,
            )
            if manifest_path.exists():
                manifest_path.replace(failed_dir / manifest_path.name)
            return
        body_filename = str(metadata["body_filename"])
        if Path(body_filename).name == body_filename:
            body_path = manifest_path.parent / body_filename
    if body_path is not None and body_path.exists():
        body_path.replace(failed_dir / body_path.name)
    if manifest_path.exists():
        manifest_path.replace(failed_dir / manifest_path.name)


def _claim_journal_entries_oldest_first(
    journal_streams_dir: Path,
    processing_dir: Path,
    journal_consumer_state_path: Path,
    consumer_name: str,
) -> list[Path]:
    if not journal_streams_dir.exists():
        return []

    processing_dir.mkdir(parents=True, exist_ok=True)
    state_store = JournalConsumerStateStore(journal_consumer_state_path)
    state_store.ensure_initialized()

    cursor_by_stream = state_store.load_cursors(consumer_name)
    exception_ids = state_store.load_exception_ids(consumer_name)
    active_stream_keys = _processing_stream_keys(processing_dir)

    entries: list[tuple[tuple[int, str, int, int], dict[str, Any]]] = []
    for index_path in sorted(journal_streams_dir.glob("*/segments/*.index.jsonl")):
        default_stream_key = index_path.parent.parent.name
        with index_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                raw_entry = json.loads(line)
                stream_key = str(raw_entry.get("stream_key") or default_stream_key)
                journal_sequence = int(raw_entry["journal_sequence"])
                journal_epoch = int(raw_entry.get("journal_epoch") or 0)
                journal_id = str(raw_entry["journal_id"])
                if _cursor_covers_entry(cursor_by_stream.get(stream_key), journal_epoch, journal_sequence):
                    continue
                if journal_id in exception_ids:
                    continue
                entry = {
                    "source_kind": "journal",
                    "journal_id": journal_id,
                    "journal_epoch": journal_epoch,
                    "journal_sequence": journal_sequence,
                    "stream_key": stream_key,
                    "segment_id": str(raw_entry["segment_id"]),
                    "endpoint": str(raw_entry["endpoint"]),
                    "received_ns": int(raw_entry.get("ingest_received_ns") or raw_entry["received_ns"]),
                    "body_offset_bytes": int(raw_entry.get("payload_offset_bytes") or raw_entry["body_offset_bytes"]),
                    "body_length_bytes": int(raw_entry.get("payload_length_bytes") or raw_entry["body_length_bytes"]),
                    "integrity_hash": str(raw_entry.get("integrity_hash") or ""),
                    "sample_index_start": raw_entry.get("sample_index_start"),
                    "sample_count": raw_entry.get("sample_count"),
                }
                entries.append(((entry["received_ns"], stream_key, journal_epoch, journal_sequence), entry))

    claimed_paths: list[Path] = []
    claimed_stream_keys = set(active_stream_keys)
    for _, entry in sorted(entries, key=lambda item: item[0]):
        stream_key = str(entry["stream_key"])
        if stream_key in claimed_stream_keys:
            continue

        journal_id = str(entry["journal_id"])
        claim_path = processing_dir / f"{journal_id}.journal.json"
        try:
            with claim_path.open("x", encoding="utf-8") as handle:
                json.dump(entry, handle)
                handle.write("\n")
        except FileExistsError:
            claimed_stream_keys.add(stream_key)
            continue

        if _cursor_covers_entry(
            state_store.get_cursor(consumer_name, stream_key),
            int(entry["journal_epoch"]),
            int(entry["journal_sequence"]),
        ):
            with contextlib.suppress(FileNotFoundError):
                claim_path.unlink()
            continue

        claimed_paths.append(claim_path)
        claimed_stream_keys.add(stream_key)

    return claimed_paths


def _processing_stream_keys(processing_dir: Path) -> set[str]:
    if not processing_dir.exists():
        return set()
    stream_keys: set[str] = set()
    for claim_path in processing_dir.glob("*.journal.json"):
        with contextlib.suppress(Exception):
            metadata = json.loads(claim_path.read_text(encoding="utf-8"))
            stream_key = str(metadata.get("stream_key") or "")
            if stream_key:
                stream_keys.add(stream_key)
    return stream_keys


def _lease_existing_processing_claims_oldest_first(
    processing_dir: Path,
    lease_owner: str,
) -> list[Path]:
    if not processing_dir.exists():
        return []

    candidates: list[Path] = []
    candidates.extend(processing_dir.glob("*.journal.json"))

    leased: list[Path] = []
    for claim_path in sorted(candidates, key=lambda path: path.stat().st_mtime_ns):
        lease_path = claim_path.with_name(f"lease-{lease_owner}-{claim_path.name}")
        try:
            claim_path.replace(lease_path)
        except FileNotFoundError:
            continue
        leased.append(lease_path)
    return leased


def _cursor_covers_entry(
    cursor: JournalConsumerCursor | None,
    journal_epoch: int,
    journal_sequence: int,
) -> bool:
    if cursor is None:
        return False
    if cursor.journal_epoch != journal_epoch:
        return cursor.journal_epoch > journal_epoch
    return cursor.last_fully_processed_journal_sequence >= journal_sequence


def _journal_id_from_claim_path(claim_path: Path) -> str:
    return claim_path.name.removesuffix(".journal.json")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)
