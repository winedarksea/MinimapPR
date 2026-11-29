"""Record what an operator's browser would receive during a replay.

``LiveFeedRecorder`` is a ``ReplayObserver`` (the replay bridge does not
record ``/ws/live``). While the replay runs it

* holds a ``/ws/live`` subscription (with the frontend's own filter message)
  and timestamps every message on arrival;
* polls ``GET /api/v1/tracks?limit=100`` every 3 s, as the frontend does
  (``minimappr-frontend/src/api.rs`` ``start_polling``);
* notes each posted upload's packet span and wall time, so a moment of audio
  can be mapped to the wall instant it reached ingest.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from minimappr.sim.drone_flyby_gate_config import LiveFeedObservationConfig
from minimappr.sim.replay_app_session import HTTP_OK, UploadReceipt
from minimappr.sim.replay_frames import ReplayUpload
from minimappr.sim.use_case_replay_bridge import ReplayObserver

LIVE_WEBSOCKET_PATH = "/ws/live"
TRACKS_PATH = "/api/v1/tracks"
# What minimappr-frontend/src/ws.rs sends on open.
FRONTEND_SUBSCRIPTION_MESSAGE = {"action": "set_filter", "tracks": True, "detections": True, "alerts": True}
ASGI_WEBSOCKET_SEND = "websocket.send"
ASGI_WEBSOCKET_CLOSE = "websocket.close"


@dataclass(frozen=True, slots=True)
class LiveMessage:
    received_wall_ns: int
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class StoragePollSnapshot:
    polled_wall_ns: int
    tracks: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class PostedUpload:
    node_id: str
    first_packet_time_ns: int
    frame_count: int
    posted_wall_ns: int


@dataclass(slots=True)
class LiveFeedRecording:
    messages: list[LiveMessage] = field(default_factory=list)
    storage_snapshots: list[StoragePollSnapshot] = field(default_factory=list)
    uploads: list[PostedUpload] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def message_type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for message in self.messages:
            message_type = str(message.payload.get("type"))
            counts[message_type] = counts.get(message_type, 0) + 1
        return counts


class LiveFeedRecorder(ReplayObserver):
    def __init__(self, config: LiveFeedObservationConfig) -> None:
        self._config = config
        self._recording = LiveFeedRecording()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._websocket_context: Any = None
        self._threads: list[threading.Thread] = []

    @property
    def recording(self) -> LiveFeedRecording:
        return self._recording

    def on_app_started(self, client: Any, request: Any) -> None:
        self._websocket_context = client.websocket_connect(LIVE_WEBSOCKET_PATH)
        session = self._websocket_context.__enter__()
        session.send_json(FRONTEND_SUBSCRIPTION_MESSAGE)
        self._threads = [
            threading.Thread(target=self._read_websocket, args=(session,), name="flyby-ws-live", daemon=True),
            threading.Thread(target=self._poll_storage, args=(client,), name="flyby-track-poll", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def on_upload_posted(self, upload: ReplayUpload, receipt: UploadReceipt) -> None:
        posted_wall_ns = receipt.posted_wall_time_ns if receipt.posted_wall_time_ns is not None else time.time_ns()
        with self._lock:
            self._recording.uploads.append(
                PostedUpload(upload.node_id, int(upload.first_packet_time_ns), int(upload.frame_count), int(posted_wall_ns))
            )

    def on_replay_finished(self, client: Any) -> None:
        self._stop.set()
        if self._websocket_context is not None:
            # Disconnects and cancels the session task; the blocked reader then sees a closed stream.
            self._websocket_context.__exit__(None, None, None)
            self._websocket_context = None
        for thread in self._threads:
            thread.join(self._config.websocket_reader_join_timeout_seconds)
            if thread.is_alive():
                self._record_error(f"{thread.name} did not stop within the join timeout")

    def _record_error(self, text: str) -> None:
        with self._lock:
            self._recording.errors.append(text)

    def _read_websocket(self, session: Any) -> None:
        while not self._stop.is_set():
            try:
                message = session.receive()
            except Exception as error:  # noqa: BLE001 - closing the session ends the reader this way
                if not self._stop.is_set():
                    self._record_error(f"/ws/live reader failed: {error!r}")
                return
            if message.get("type") == ASGI_WEBSOCKET_CLOSE:
                return
            if message.get("type") != ASGI_WEBSOCKET_SEND or message.get("text") is None:
                continue
            received_wall_ns = time.time_ns()
            try:
                payload = json.loads(message["text"])
            except json.JSONDecodeError as error:
                self._record_error(f"/ws/live sent non-JSON text: {error}")
                continue
            if isinstance(payload, dict):
                with self._lock:
                    self._recording.messages.append(LiveMessage(received_wall_ns, payload))

    def _poll_storage(self, client: Any) -> None:
        while not self._stop.is_set():
            polled_wall_ns = time.time_ns()
            try:
                response = client.get(TRACKS_PATH, params={"limit": self._config.storage_poll_track_limit})
            except Exception as error:  # noqa: BLE001 - a poll failure is recorded, the run goes on
                self._record_error(f"track poll failed: {error!r}")
            else:
                if response.status_code == HTTP_OK:
                    with self._lock:
                        self._recording.storage_snapshots.append(
                            StoragePollSnapshot(polled_wall_ns, tuple(response.json()))
                        )
                else:
                    self._record_error(f"track poll answered {response.status_code}")
            self._stop.wait(self._config.storage_poll_interval_seconds)
