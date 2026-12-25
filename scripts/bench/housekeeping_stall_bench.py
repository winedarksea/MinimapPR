"""Does housekeeping make a node lose audio? Measures it on a large database.

Seeds a throwaway database (default 60,000 detections, each with a snippet
file, some of them expired), then runs the real housekeeping cycle while a
simulated node sends 62.5 frames/s from its own thread into a queue holding
0.9 s. Frames are stored the way ingest stores them, one write batch per frame,
so anything that stalls the event loop or holds the write lock overflows the
node's queue exactly as it does in the field.

    python scripts/bench/housekeeping_stall_bench.py --rows 60000

``--second-writer`` adds a process that commits to the same database, like the
API process of a split deployment.

Exits 1 if a loop stall or write-lock hold exceeds the limit, a frame is lost,
an expired file survives, or audio that must be kept (fresh, alerted, in a
protected tier, or with a longer retention) loses its file or its row. Only long-lived public APIs are used, so the same
file runs against older revisions for comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.models import NodeSpec, NodeType
from minimappr.storage.db import Storage

SECOND_NS = 1_000_000_000
DAY_SECONDS = 86_400
NODE_ID = "bench-node"


@dataclass(frozen=True, slots=True)
class BenchConfig:
    rows: int = 60_000
    # Snippets past their retention, spread evenly over the table.
    expired_every_nth_row: int = 40
    # Rows past the metadata age, deleted whole together with their files.
    aged_out_rows: int = 600
    orphan_files: int = 300
    # Old rows no pass may touch: a protected tier, and a label kept for 30 days.
    permanent_every_nth_row: int = 400
    long_retention_every_nth_row: int = 50
    second_writer: bool = False
    frame_rate_hz: float = 62.5
    node_queue_seconds: float = 0.9
    max_stall_ms: float = 50.0
    max_cycles: int = 400
    pause_between_cycles_seconds: float = 0.02
    loop_probe_interval_seconds: float = 0.002
    # Lets the node run undisturbed first, to report the bench's own noise.
    quiet_seconds: float = 3.0


@dataclass(slots=True)
class BenchResult:
    rows: int
    load_average: float
    initialize_seconds: float = 0.0
    quiet_loop_stall_ms: float = 0.0
    quiet_write_lock_hold_ms: float = 0.0
    cycles: int = 0
    longest_cycle_ms: float = 0.0
    max_loop_stall_ms: float = 0.0
    max_write_lock_hold_ms: float = 0.0
    max_frame_store_ms: float = 0.0
    frames_sent: int = 0
    frames_lost: int = 0
    frames_not_stored: int = 0
    expired_files_left: int = 0
    kept_files: int = 0
    kept_files_lost: int = 0
    kept_rows_lost: int = 0
    second_writer_commits: int = 0
    failures: list[str] = field(default_factory=list)


class SimulatedNode:
    """Sends on its own clock: a stalled server does not slow a real node down."""

    def __init__(self, config: BenchConfig, on_frame_queued) -> None:
        self._interval_seconds = 1.0 / config.frame_rate_hz
        self._capacity = int(config.node_queue_seconds * config.frame_rate_hz)
        self._on_frame_queued = on_frame_queued
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.queue: deque[int] = deque()
        self.sent = 0
        self.lost = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        next_frame_at = time.perf_counter()
        while not self._stop.is_set():
            if len(self.queue) >= self._capacity:
                self.lost += 1
            else:
                self.queue.append(self.sent)
                self._on_frame_queued()
            self.sent += 1
            next_frame_at += self._interval_seconds
            self._stop.wait(max(0.0, next_frame_at - time.perf_counter()))


class _TimedWriteGuard:
    """Times each outermost hold of ``Storage._write_guard``."""

    def __init__(self, storage: Storage) -> None:
        self.max_hold_ms = 0.0
        self._storage = storage
        self._guard = storage._write_guard
        storage._write_guard = self._timed

    @contextlib.asynccontextmanager
    async def _timed(self):
        nested = self._storage._write_owner is asyncio.current_task()
        async with self._guard():
            started = time.perf_counter()
            try:
                yield
            finally:
                if not nested:
                    self.max_hold_ms = max(self.max_hold_ms, (time.perf_counter() - started) * 1000.0)


def _create_schema(db_path: Path) -> None:
    async def create() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        await storage.upsert_node(_node(), last_seen_ns=time.time_ns())
        await storage.close()

    asyncio.run(create())


def _node() -> NodeSpec:
    return NodeSpec(
        id=NODE_ID,
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
    )


def _insert_many(connection: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    columns = list(rows[0])
    connection.executemany(
        f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
        [tuple(row[column] for column in columns) for row in rows],
    )


def seed_database(
    db_path: Path, snippet_dir: Path, config: BenchConfig, now_ns: int
) -> tuple[list[Path], list[Path]]:
    """Fill the database and snippet directory; returns the files that must go and stay."""
    _create_schema(db_path)
    snippet_dir.mkdir(parents=True, exist_ok=True)
    must_be_deleted: list[Path] = []
    fresh_ns = now_ns - 3600 * SECOND_NS
    expired_ns = now_ns - 20 * DAY_SECONDS * SECOND_NS
    aged_out_ns = now_ns - 4000 * DAY_SECONDS * SECOND_NS
    old_mtime = (now_ns / SECOND_NS - 2 * DAY_SECONDS,) * 2
    # About the size of the live rows: they spill onto overflow pages.
    padding = {f"feature_{index:03d}": index * 0.123456789 for index in range(120)}
    scores = json.dumps({f"class {index:03d}": index / 521 for index in range(60)})
    labels = [("wind", "yamnet"), ("house sparrow", "birdnet"), ("coyote", "drone_head"), ("vehicle", "yamnet")]

    detections, embeddings, pings, observations, track_updates = [], [], [], [], []
    for index in range(config.rows):
        detection_id = f"det-{(index * 0x9E3779B97F4A7C15) % (1 << 48):012x}"
        label, winner = labels[index % len(labels)]
        aged_out = index < config.aged_out_rows
        permanent = index % config.permanent_every_nth_row == 0
        expired = index % config.expired_every_nth_row == 0
        long_retention = not expired and index % config.long_retention_every_nth_row == 1
        timestamp_ns = (aged_out_ns if aged_out else expired_ns if expired or long_retention else fresh_ns)
        timestamp_ns += index * 1000
        if expired:
            label, winner = "wind", "yamnet"  # the shortest-lived audio
        elif long_retention:
            label, winner = "coyote", "drone_head"
        snippet = snippet_dir / f"{detection_id}.wav"
        snippet.write_bytes(b"RIFF")
        os.utime(snippet, old_mtime)
        if (aged_out or expired) and not permanent:
            must_be_deleted.append(snippet)
        detections.append(
            {
                "id": detection_id, "event_id": f"evt-{index}", "source_type": "raw_sensor", "source_node_id": NODE_ID,
                "timestamp_ns": timestamp_ns, "toa_ns": timestamp_ns, "tor_ns": timestamp_ns, "time_quality": "gps",
                "x": 0.0, "y": 0.0, "z": 0.0, "confidence": 0.5, "gdop": 1.0, "label": label,
                "label_confidence": 0.3 + (index % 60) / 100.0, "reference_sensor": f"{NODE_ID}:ch0",
                "source_sensors_json": "[]", "tdoa_json": "{}", "classifier_scores_json": scores,
                "feature_summary_json": json.dumps({"winner_member": winner, "label_source": winner, **padding}),
                "snippet_path": str(snippet), "track_id": f"trk-{index % 3000}",
                "retention_tier": "permanent" if permanent else "short",
            }
        )
        embeddings.append(
            {"detection_id": detection_id, "model": "yamnet", "prep_version": "1", "dim": 1024, "scale": 1.0,
             "vec": bytes(1024), "created_ns": timestamp_ns}
        )
        observations.append(
            {"id": f"obs-{index}", "event_id": f"evt-{index}", "node_id": NODE_ID, "sensor_id": f"{NODE_ID}:ch0",
             "sensor_type": "audio", "source_type": "raw_sensor", "toa_ns": timestamp_ns, "tor_ns": timestamp_ns,
             "time_quality": "gps", "retention_tier": "short", "metadata_json": json.dumps(padding),
             "created_ns": timestamp_ns}
        )
        pings.append(
            {"id": f"png-{index}", "timestamp_ns": timestamp_ns, "ping_type": "acoustic", "retention_tier": "short",
             "source_detection_id": detection_id, "source_observation_id": f"obs-{index}",
             "source_track_id": f"trk-{index % 3000}", "metadata_json": "{}"}
        )
        track_updates.append(
            {"id": f"tup-{index}", "track_id": f"trk-{index % 3000}", "timestamp_ns": timestamp_ns,
             "update_type": "detection", "status": "confirmed", "x": 0, "y": 0, "z": 0, "vx": 0, "vy": 0, "vz": 0,
             "tqi": 0.5, "confidence": 0.5, "label": label, "label_category": "unknown", "detection_id": detection_id,
             "observation_ids_json": "[]", "metadata_json": "{}"}
        )
    tracks = [
        {"id": f"trk-{index}", "first_seen_ns": 1, "last_seen_ns": aged_out_ns if index < 200 else fresh_ns,
         "x": 0, "y": 0, "z": 0, "vx": 0, "vy": 0, "vz": 0, "label": "wind", "confidence": 0.5, "update_count": 1,
         "status": "dropped"}
        for index in range(3000)
    ]
    alerts = [
        {"id": f"alr-{index}", "timestamp_ns": fresh_ns, "rule_id": "r", "detection_id": detections[index]["id"],
         "destination": "ws", "priority": "info", "status": "new", "updated_ns": fresh_ns, "payload_json": "{}"}
        # A step coprime to the expired spacing, so some alerted audio is old too.
        for index in range(config.aged_out_rows, config.rows, 37)
    ]
    # Alert evidence outlives its label's retention: those files stay.
    alerted = {row["detection_id"] for row in alerts}
    must_be_deleted = [path for path in must_be_deleted if path.stem not in alerted]
    going = set(must_be_deleted)
    must_be_kept = [path for path in (Path(row["snippet_path"]) for row in detections) if path not in going]
    bit_reports = [
        {"id": f"bit-{index}", "node_id": NODE_ID, "report_type": "pbit", "overall_status": "ok",
         "timestamp_ns": aged_out_ns if index % 20 == 0 else fresh_ns, "received_ns": 1, "results_json": "{}"}
        for index in range(config.rows // 3)
    ]
    for index in range(config.orphan_files):
        orphan = snippet_dir / f"det-orphan{index:06d}.wav"
        orphan.write_bytes(b"RIFF")
        os.utime(orphan, old_mtime)
        must_be_deleted.append(orphan)

    with contextlib.closing(sqlite3.connect(db_path)) as connection, connection:
        for table, rows in (
            ("tracks", tracks), ("detections", detections), ("detection_embeddings", embeddings),
            ("observations", observations), ("pings", pings), ("track_updates", track_updates),
            ("alerts", alerts), ("bit_reports", bit_reports),
        ):
            _insert_many(connection, table, rows)
    return must_be_deleted, must_be_kept


_SECOND_WRITER_SCRIPT = """
import sqlite3, sys, time
connection = sqlite3.connect(sys.argv[1], timeout=5.0)
print("ready", flush=True)
while True:
    connection.execute("UPDATE nodes SET last_seen_ns = last_seen_ns + 1")
    connection.commit()
    print("commit", flush=True)
    time.sleep(0.02)
"""


@contextlib.contextmanager
def _second_writer(db_path: Path, result: BenchResult, enabled: bool):
    if not enabled:
        yield
        return
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen([sys.executable, "-c", _SECOND_WRITER_SCRIPT, str(db_path)], stdout=log)
        try:
            yield
            if process.poll() is not None:
                result.failures.append("the second writer stopped early")
        finally:
            process.kill()
            process.wait()
            log.seek(0)
            result.second_writer_commits = log.read().count("commit")


def _count_lost_kept_audio(db_path: Path, must_be_kept: list[Path], result: BenchResult) -> None:
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        with_audio = {row[0] for row in connection.execute(
            "SELECT snippet_path FROM detections JOIN detection_embeddings ON detection_id = id"
        )}
    result.kept_files = len(must_be_kept)
    result.kept_files_lost = sum(not path.exists() for path in must_be_kept)
    result.kept_rows_lost = sum(str(path) not in with_audio for path in must_be_kept)


async def _run_against_seeded_database(
    work_dir: Path, must_be_deleted: list[Path], config: BenchConfig, now_ns: int, result: BenchResult
) -> None:
    settings = Settings(
        db_path=work_dir / "bench.db",
        snippet_dir=work_dir / "snippets",
        large_artifact_dir=work_dir / "artifacts",
        retention_policy_path=work_dir / "retention_policy.json",
        object_recording_raw_root_dir=work_dir / "raw",
        speech_audio_dir=work_dir / "speech",
        effector_snapshot_dir=work_dir / "effector",
    )
    storage = Storage(settings.db_path)
    started = time.perf_counter()
    await storage.initialize()
    result.initialize_seconds = round(time.perf_counter() - started, 3)
    guard = _TimedWriteGuard(storage)
    service = CleanupService(settings=settings, storage=storage)
    loop = asyncio.get_running_loop()
    frame_queued = asyncio.Event()
    node = SimulatedNode(config, lambda: loop.call_soon_threadsafe(frame_queued.set))

    async def store_frames() -> None:
        spec = _node()
        while True:
            await frame_queued.wait()
            frame_queued.clear()
            while node.queue:
                node.queue.popleft()
                frame_started = time.perf_counter()
                try:
                    async with storage.begin_batch():
                        await storage.upsert_node(spec, last_seen_ns=time.time_ns())
                except sqlite3.OperationalError:
                    result.frames_not_stored += 1
                result.max_frame_store_ms = max(
                    result.max_frame_store_ms, (time.perf_counter() - frame_started) * 1000.0
                )

    async def probe_loop() -> None:
        interval = config.loop_probe_interval_seconds
        while True:
            before = time.perf_counter()
            await asyncio.sleep(interval)
            late_ms = (time.perf_counter() - before - interval) * 1000.0
            result.max_loop_stall_ms = max(result.max_loop_stall_ms, late_ms)

    background = [asyncio.create_task(store_frames()), asyncio.create_task(probe_loop())]
    node.start()
    try:
        await asyncio.sleep(config.quiet_seconds)
        result.quiet_loop_stall_ms, result.quiet_write_lock_hold_ms = result.max_loop_stall_ms, guard.max_hold_ms
        result.max_loop_stall_ms = guard.max_hold_ms = result.max_frame_store_ms = 0.0
        remaining = must_be_deleted
        while remaining and result.cycles < config.max_cycles:
            cycle_started = time.perf_counter()
            await service.run_housekeeping_cycle(now_ns=now_ns)
            result.longest_cycle_ms = max(result.longest_cycle_ms, (time.perf_counter() - cycle_started) * 1000.0)
            result.cycles += 1
            remaining = await asyncio.to_thread(lambda paths: [path for path in paths if path.exists()], remaining)
            await asyncio.sleep(config.pause_between_cycles_seconds)
        # An hour later the hourly steps come due once more.
        await service.run_housekeeping_cycle(now_ns=now_ns + 3601 * SECOND_NS)
        result.cycles += 1
        result.expired_files_left = len(remaining)
        await asyncio.sleep(config.node_queue_seconds)
    finally:
        await asyncio.to_thread(node.stop)
        for task in background:
            task.cancel()
        outcomes = await asyncio.gather(*background, return_exceptions=True)
        await storage.close()
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    result.max_write_lock_hold_ms = guard.max_hold_ms
    result.frames_sent, result.frames_lost = node.sent, node.lost


def run_bench(config: BenchConfig, work_dir: Path) -> BenchResult:
    now_ns = time.time_ns()
    must_be_deleted, must_be_kept = seed_database(work_dir / "bench.db", work_dir / "snippets", config, now_ns)
    gc.collect()  # the seeding garbage is the bench's, not the server's
    result = BenchResult(rows=config.rows, load_average=os.getloadavg()[0] if hasattr(os, "getloadavg") else -1.0)
    with _second_writer(work_dir / "bench.db", result, config.second_writer):
        asyncio.run(_run_against_seeded_database(work_dir, must_be_deleted, config, now_ns, result))
    _count_lost_kept_audio(work_dir / "bench.db", must_be_kept, result)
    if result.max_loop_stall_ms > config.max_stall_ms:
        result.failures.append(f"event loop stalled {result.max_loop_stall_ms:.0f} ms")
    if result.max_write_lock_hold_ms > config.max_stall_ms:
        result.failures.append(f"write lock held {result.max_write_lock_hold_ms:.0f} ms")
    if result.frames_lost:
        result.failures.append(f"{result.frames_lost} of {result.frames_sent} frames lost")
    if result.frames_not_stored:
        result.failures.append(f"{result.frames_not_stored} frames refused by the database")
    if result.expired_files_left:
        result.failures.append(f"{result.expired_files_left} expired files not deleted")
    if result.kept_files_lost or result.kept_rows_lost:
        result.failures.append(f"kept audio lost: {result.kept_files_lost} files, {result.kept_rows_lost} rows")
    return result


def main() -> int:
    defaults = BenchConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=defaults.rows)
    parser.add_argument("--max-cycles", type=int, default=defaults.max_cycles)
    parser.add_argument("--second-writer", action="store_true", help="another process commits every 20 ms")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="housekeeping-bench-") as work_dir:
        result = run_bench(BenchConfig(rows=args.rows, max_cycles=args.max_cycles, second_writer=args.second_writer), Path(work_dir))
    print(json.dumps(asdict(result), indent=2))
    return 1 if result.failures else 0


if __name__ == "__main__":
    sys.exit(main())
