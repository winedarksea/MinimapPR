"""Frontend RecordingSession shape + live broadcast for capture sessions.

Moved out of ``main.py`` unchanged with the recording routes (C1). Note
``runtime_bootstrap`` keeps its own variant for post-processing broadcasts
(it maps RECORDING to "recording", these routes map it to "active").
"""

from __future__ import annotations

from minimappr.core.capture_session import CaptureSessionRecord, CaptureState


def capture_state_to_recording_status(state: CaptureState) -> str:
    """Map CaptureState to the frontend's RecordingStatus snake_case string."""
    mapping = {
        CaptureState.PENDING: "starting",
        CaptureState.RECORDING: "active",
        CaptureState.AWAITING_FINAL_TRACKS: "awaiting_final_tracks",
        CaptureState.PROCESSING: "stopping",
        CaptureState.COMPLETED: "completed",
        CaptureState.FAILED: "failed",
    }
    return mapping.get(state, "idle")


def session_record_to_recording_session(record: CaptureSessionRecord) -> dict:
    """Convert a CaptureSessionRecord to the frontend's RecordingSession shape."""
    started_at_ms = (record.start_time_ns / 1_000_000) if record.start_time_ns else None
    ended_at_ms = (record.end_time_ns / 1_000_000) if record.end_time_ns else None
    duration_seconds = None
    if record.start_time_ns and record.end_time_ns:
        duration_seconds = (record.end_time_ns - record.start_time_ns) / 1_000_000_000.0

    return {
        "session_id": record.session_id,
        "status": capture_state_to_recording_status(record.state),
        "listener_node_id": record.stream_key,
        "include_ambisonics": True,
        "include_iamf": record.include_iamf,
        "include_video": record.include_video,
        "camera_source": None,
        "started_at_ms": started_at_ms or 0.0,
        "ended_at_ms": ended_at_ms,
        "duration_seconds": duration_seconds,
        "ambisonics_ready": record.ambix_path is not None and record.ambix_path.exists() if record.ambix_path else False,
        "iamf_ready": record.iamf_path is not None and record.iamf_path.exists() if record.iamf_path else False,
        "object_ready": record.object_path is not None and record.object_path.exists() if record.object_path else False,
        "visual_ready": record.visual_path is not None and record.visual_path.exists() if record.visual_path else False,
        "video_ready": record.youtube_path is not None and record.youtube_path.exists() if record.youtube_path else False,
        "error_message": record.error,
        "stop_reason": record.stop_reason,
    }


async def broadcast_recording_status(state, record: CaptureSessionRecord) -> None:
    await state.live_hub.broadcast(
        {
            "type": "recording_status",
            "session": session_record_to_recording_session(record),
        }
    )
