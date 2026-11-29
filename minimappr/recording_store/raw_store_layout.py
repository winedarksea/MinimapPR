"""On-disk layout shared by calibration bundles and raw recording stores.

Both are one directory per session::

    <session dir>/
      manifest.json                       session manifest (kind + schema per producer)
      detections.json                     calibration only: live outputs (reference)
      audio/<node_id>.wav                 multichannel PCM; recordings write RF64
      frame_timing/<node_id>.json         calibration: finished packet timing table
      frame_timing/<node_id>.jsonl        recordings: streaming frame timing log

A recording's raw store directory is ``<object_recording_raw_root_dir>/<session_id>``;
``capture_sessions.raw_store_path`` names it and recording retention removes it
whole (``core/capture_session_rows.delete_capture_session_raw_store``), so every
file a raw store writes must stay inside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from minimappr.calibration.frame_timing import FRAME_TIMING_BUNDLE_DIRECTORY, frame_timing_bundle_path

SESSION_MANIFEST_FILE_NAME = "manifest.json"
SESSION_DETECTIONS_FILE_NAME = "detections.json"
NODE_AUDIO_DIRECTORY = "audio"
NODE_FRAME_TIMING_DIRECTORY = FRAME_TIMING_BUNDLE_DIRECTORY
NODE_AUDIO_FILE_SUFFIX = ".wav"
NODE_FRAME_TIMING_LOG_SUFFIX = ".jsonl"


class RawStoreLayoutError(ValueError):
    """A node id or session id cannot be used as a file name inside the session directory."""


def _validated_path_component(component: str, *, what: str) -> str:
    # Ids become file names; a separator or dot-dir would escape the session
    # directory that retention deletes.
    if not component or component in {".", ".."} or "/" in component or "\\" in component or "\0" in component:
        raise RawStoreLayoutError(f"{what} {component!r} is not usable as a file name")
    return component


def node_audio_relative_path(node_id: str) -> str:
    node_id = _validated_path_component(node_id, what="node id")
    return f"{NODE_AUDIO_DIRECTORY}/{node_id}{NODE_AUDIO_FILE_SUFFIX}"


def node_frame_timing_log_relative_path(node_id: str) -> str:
    node_id = _validated_path_component(node_id, what="node id")
    return f"{NODE_FRAME_TIMING_DIRECTORY}/{node_id}{NODE_FRAME_TIMING_LOG_SUFFIX}"


def raw_store_session_directory(raw_root_dir: Path, session_id: str) -> Path:
    """``<object_recording_raw_root_dir>/<session_id>`` (the C1 ``raw_store_path``)."""
    return Path(raw_root_dir) / _validated_path_component(session_id, what="session id")


@dataclass(frozen=True, slots=True)
class SessionDirectoryLayout:
    """Absolute paths of one session directory (calibration bundle or raw store)."""

    session_directory: Path

    @property
    def manifest_path(self) -> Path:
        return self.session_directory / SESSION_MANIFEST_FILE_NAME

    @property
    def detections_path(self) -> Path:
        return self.session_directory / SESSION_DETECTIONS_FILE_NAME

    @property
    def audio_directory(self) -> Path:
        return self.session_directory / NODE_AUDIO_DIRECTORY

    @property
    def frame_timing_directory(self) -> Path:
        return self.session_directory / NODE_FRAME_TIMING_DIRECTORY

    def node_audio_path(self, node_id: str) -> Path:
        return self.session_directory / node_audio_relative_path(node_id)

    def node_frame_timing_table_path(self, node_id: str) -> Path:
        return self.session_directory / frame_timing_bundle_path(_validated_path_component(node_id, what="node id"))

    def node_frame_timing_log_path(self, node_id: str) -> Path:
        return self.session_directory / node_frame_timing_log_relative_path(node_id)

    def create_directories(self) -> None:
        self.audio_directory.mkdir(parents=True, exist_ok=True)
        self.frame_timing_directory.mkdir(parents=True, exist_ok=True)
