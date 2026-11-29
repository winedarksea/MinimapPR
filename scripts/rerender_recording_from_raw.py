#!/usr/bin/env python3
"""Re-render an object recording from its raw store, without a running server.

    python scripts/rerender_recording_from_raw.py RAW_STORE_DIR --output-dir OUT
        [--config-override overrides.json] [--db minimappr.sqlite | --node-geometry nodes.json]
        [--listener-node-id NODE] [--session-id ID] [--start-ns NS --end-ns NS] [--formats adm,ambix,...]

Runs ``IamfPipeline.rerender`` (R13) on the raw store (R6 layout: manifest + per-node RF64 +
frame timing) and writes the exports to ``OUT/object_exports``; prints a JSON summary.

* Time window: ``--start-ns/--end-ns``, else the listener node's first frame start to last frame end.
* Geometry: with ``--db`` the registered node rows (and the session's previous manifest, so formats
  not re-rendered are carried over); with ``--node-geometry`` a JSON ``{node_id: {position_m,
  orientation, sensor_offsets_m}}``; with neither the pipeline uses the documented Sirith default
  and records ``sirith_default:node_not_registered`` in the manifest.
* ``--config-override``: JSON object of flat Settings keys (as ``GET /api/v1/config`` lists them),
  applied over the defaults (env vars are not read). Unknown keys are an error.
* The ``live_track`` trajectory sources read stored live tracks and therefore need ``--db``;
  ``object_render_backend=rust_sidecar`` needs ``--sidecar-url`` (it raises without one, never falls back).

Exit status 0 when at least one requested format completed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from minimappr.config import Settings  # noqa: E402
from minimappr.core.object_recording_config import OBJECT_RECORDING_EXPORT_FORMATS  # noqa: E402
from minimappr.object_render.types import RecordingRenderRequest, RecordingRenderResult  # noqa: E402
from minimappr.recording_render.raw_store_audio_source import resolve_raw_store_node_id  # noqa: E402
from minimappr.core.object_recording_config import RecordingTrajectorySourcePolicy  # noqa: E402
from minimappr.recording_store.raw_store_reader import RawRecordingStoreReader  # noqa: E402

NANOSECONDS_PER_SECOND = 1_000_000_000
OBJECT_EXPORTS_DIRECTORY = "object_exports"


class RawStoreOnlyRenderStorage:
    """The storage surface a re-render touches, served from an optional node-geometry document."""

    def __init__(self, node_rows: dict[str, dict]) -> None:
        self._node_rows = node_rows

    async def get_node_by_id(self, node_id: str):
        return self._node_rows.get(node_id)

    async def get_capture_session(self, session_id: str):
        return None  # no previous manifest: only the requested formats are written


def settings_with_overrides(override_path: Path | None) -> Settings:
    overrides = json.loads(Path(override_path).read_text()) if override_path else {}
    if not isinstance(overrides, dict):
        raise SystemExit(f"{override_path}: config override must be a JSON object of Settings keys")
    known = {field.name for field in dataclasses.fields(Settings)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise SystemExit(f"{override_path}: unknown Settings keys {unknown}")
    return Settings(**overrides)


def listener_frame_extent_ns(raw_store_path: Path, node_id: str) -> tuple[int, int]:
    """First frame start and last frame end (packet time) of one node in the raw store."""
    stream = RawRecordingStoreReader(raw_store_path).open_node(node_id)
    first_start_ns, last_end_ns = None, None
    for record in stream.iter_frame_records():
        end_ns = record.start_time_ns + record.sample_count * NANOSECONDS_PER_SECOND // stream.sample_rate_hz
        first_start_ns = record.start_time_ns if first_start_ns is None else min(first_start_ns, record.start_time_ns)
        last_end_ns = end_ns if last_end_ns is None else max(last_end_ns, end_ns)
    if first_start_ns is None:
        raise SystemExit(f"{raw_store_path}: node {node_id!r} has no frames")
    return first_start_ns, last_end_ns


def build_render_request(arguments, settings: Settings) -> RecordingRenderRequest:
    raw_store_path = Path(arguments.raw_store_dir).resolve()
    reader = RawRecordingStoreReader(raw_store_path)
    manifest = reader.manifest()
    node_ids = tuple(reader.node_ids())
    listener_node_id = resolve_raw_store_node_id(raw_store_path, arguments.listener_node_id or node_ids[0])
    if (arguments.start_ns is None) != (arguments.end_ns is None):
        raise SystemExit("--start-ns and --end-ns go together")
    if arguments.start_ns is None:
        start_ns, end_ns = listener_frame_extent_ns(raw_store_path, listener_node_id)
    else:
        start_ns, end_ns = arguments.start_ns, arguments.end_ns
    config = settings.object_recording_config()
    formats = tuple(arguments.formats.split(",")) if arguments.formats else config.export_formats
    unknown_formats = sorted(set(formats) - set(OBJECT_RECORDING_EXPORT_FORMATS))
    if unknown_formats:
        raise SystemExit(f"unknown export formats {unknown_formats}; use {list(OBJECT_RECORDING_EXPORT_FORMATS)}")
    return RecordingRenderRequest(
        session_id=arguments.session_id or manifest.get("session_id") or raw_store_path.name,
        listener_node_id=listener_node_id, node_ids=node_ids, start_time_ns=start_ns, end_time_ns=end_ns,
        raw_store_path=raw_store_path, work_dir=Path(arguments.output_dir).resolve(), export_formats=formats,
        render_backend=config.render_backend, config=config, is_rerender=True,
    )


async def rerender(arguments, settings: Settings, request: RecordingRenderRequest) -> RecordingRenderResult:
    from minimappr.recording_render.pipeline import IamfPipeline
    from minimappr.storage.db import Storage

    policy = settings.object_recording_config().trajectory_source
    storage = None
    if arguments.db:
        storage = Storage(Path(arguments.db))
        await storage.initialize()
    elif policy is not RecordingTrajectorySourcePolicy.OFFLINE_ONSET_LOCALIZER:
        raise SystemExit(f"trajectory source {policy.value!r} reads stored live tracks: pass --db")
    else:
        node_rows = json.loads(Path(arguments.node_geometry).read_text()) if arguments.node_geometry else {}
        storage = RawStoreOnlyRenderStorage(node_rows)
    try:
        pipeline = IamfPipeline(
            sidecar_url=arguments.sidecar_url,
            db_storage=storage,
            object_recording_config=settings.object_recording_config(),
            trajectory_policy=policy,
            onset_clustering_config=settings.onset_srp_clustering_config(),
        )
        return await pipeline.rerender(request)
    finally:
        if arguments.db:
            await storage.close()


def render_summary(result: RecordingRenderResult, request: RecordingRenderRequest) -> dict:
    return {
        "session_id": result.session_id,
        "listener_node_id": request.listener_node_id,
        "start_time_ns": request.start_time_ns,
        "end_time_ns": request.end_time_ns,
        "render_backend": result.render_backend,
        "object_count": result.object_count,
        "manifest_path": str(result.manifest_path) if result.manifest_path else None,
        "artifacts": {
            artifact.export_format: {"status": artifact.status.value, "path": str(artifact.path) if artifact.path else None,
                                     "error": artifact.error}
            for artifact in result.artifacts
        },
        "errors": dict(result.errors),
    }


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_store_dir", help="raw store session directory (contains manifest.json)")
    parser.add_argument("--output-dir", required=True, help="work dir; exports land in <output-dir>/object_exports")
    parser.add_argument("--config-override", help="JSON object of flat Settings keys")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--db", help="MinimapPR SQLite database (node geometry, live tracks, previous manifest)")
    geometry.add_argument("--node-geometry", help="JSON {node_id: {position_m, orientation, sensor_offsets_m}}")
    parser.add_argument("--listener-node-id", help="node whose frame the render uses (default: first raw-store node)")
    parser.add_argument("--session-id", help="default: the raw store manifest's session_id")
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument("--sidecar-url", help="ingest sidecar base URL (object_render_backend=rust_sidecar only)")
    parser.add_argument("--formats", help=f"comma list from {','.join(OBJECT_RECORDING_EXPORT_FORMATS)}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    settings = settings_with_overrides(Path(arguments.config_override) if arguments.config_override else None)
    request = build_render_request(arguments, settings)
    result = asyncio.run(rerender(arguments, settings, request))
    summary = render_summary(result, request)
    print(json.dumps(summary, indent=2))
    completed = [name for name, artifact in summary["artifacts"].items() if artifact["status"] == "completed"]
    return 0 if set(completed) & set(request.export_formats) else 1


if __name__ == "__main__":
    raise SystemExit(main())
