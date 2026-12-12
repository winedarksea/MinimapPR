"""Capture-route helpers: pipeline availability and ``CaptureStartRequest`` assembly.

Moved out of ``main.py`` unchanged (C1 contract) so the recording/capture routes
in ``api/recording_routes.py`` do not import the app module.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

from minimappr.api.ingest_worker_proxy import should_proxy_ingest_to_python_worker
from minimappr.config import Settings
from minimappr.core.capture_session import CaptureStartRequest
from minimappr.storage.db import Storage


def sensor_ids_from_node_row(node: dict) -> list[str]:
    offsets = node.get("sensor_offsets_m")
    if not isinstance(offsets, list):
        return []
    return [f"{node['id']}:ch{index}" for index in range(len(offsets))]


def capture_pipeline_status(state) -> tuple[bool, str | None]:
    settings: Settings | None = getattr(state, "settings", None)
    if settings is None:
        return False, "Capture is unavailable because runtime settings are not initialized"

    if settings.ingest_backend == "python":
        if should_proxy_ingest_to_python_worker(state):
            return True, None
        if getattr(state, "audio_buffer", None) is not None:
            return True, None
        return False, "Python ingest capture requires the combined process role or a configured ingest worker proxy"

    if settings.ingest_backend != "rust":
        return False, f"Unsupported ingest backend for capture: {settings.ingest_backend}"

    if getattr(state, "audio_buffer", None) is not None:
        return True, None

    return (
        False,
        "Rust ingest capture currently requires the combined process role so raw audio can be mirrored into the in-memory live buffer before IAMF post-processing",
    )


def capture_pipeline_available(state) -> bool:
    return capture_pipeline_status(state)[0]


def capture_pipeline_unavailable_reason(state) -> str:
    return capture_pipeline_status(state)[1] or "Capture pipeline is unavailable"


async def capture_channel_sensor_ids(storage: Storage, stream_key: str) -> list[str]:
    """Channel sensor ids of the registered node named by ``stream_key``.

    Refuses (404 / 409) rather than inventing channels: guessed ids match no
    buffered audio, so the session would record silence and report success.
    """
    node_row = await storage.get_node_by_id(stream_key)
    if node_row is None:
        raise HTTPException(status_code=404, detail=f"Capture stream key {stream_key!r} is not a registered node")
    channel_sensor_ids = sensor_ids_from_node_row(node_row)
    if not channel_sensor_ids:
        raise HTTPException(
            status_code=409,
            detail=f"Node {stream_key!r} has no sensor offsets, so its capture channels are unknown",
        )
    return channel_sensor_ids


async def build_capture_start_request(
    state,
    *,
    stream_key: str,
    work_dir_path: Path,
    max_duration_s: float,
    video_source: str | None,
    libcamera_mode: bool = False,
    deployment_profile: str = "auto",
    record_video: bool = True,
    include_iamf: bool = True,
    capture_kind: str = "recording",
) -> CaptureStartRequest:
    settings: Settings = state.settings
    storage: Storage = state.storage
    audio_buffer = getattr(state, "audio_buffer", None)

    if audio_buffer is not None:
        if capture_kind == "calibration":
            # Capture every registered audio-capable node through one session
            # buffer; extraction is per node because sample rates may differ.
            node_channel_map: dict[str, list[str]] = {}
            for node in await storage.list_nodes(limit=4096):
                sensor_ids = sensor_ids_from_node_row(node)
                if sensor_ids:
                    node_channel_map[str(node["id"])] = sensor_ids
            if not node_channel_map:
                raise HTTPException(
                    status_code=409,
                    detail="Calibration capture requires at least one registered node with sensor offsets",
                )
            return CaptureStartRequest(
                stream_key="calibration",
                work_dir=work_dir_path,
                sidecar_url=None,
                multi_sensor_buffer=audio_buffer,
                max_duration_s=min(max_duration_s, settings.calibration_max_duration_s),
                record_video=False,
                include_iamf=False,
                capture_kind="calibration",
                node_channel_map=node_channel_map,
            )
        return CaptureStartRequest(
            stream_key=stream_key,
            work_dir=work_dir_path,
            sidecar_url=None,
            multi_sensor_buffer=audio_buffer,
            channel_sensor_ids=await capture_channel_sensor_ids(storage, stream_key),
            max_duration_s=max_duration_s,
            video_source=video_source,
            libcamera_mode=libcamera_mode,
            deployment_profile=deployment_profile,
            record_video=record_video,
            include_iamf=include_iamf,
        )

    if settings.ingest_backend == "python":
        raise HTTPException(
            status_code=503,
            detail="Python ingest capture requires the combined process role or a configured ingest worker proxy",
        )

    raise HTTPException(
        status_code=503,
        detail=capture_pipeline_unavailable_reason(state),
    )
