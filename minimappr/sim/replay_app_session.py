"""Reading a running full app (and its sidecar) during a replay.

Small helpers shared by the use-case bridge and the e2e test harnesses:
per-upload ingest receipts, stored detections / tracks, the sidecar's site
frame wait, and the bounded "wait until complete, then settle" poll.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any

SIDECAR_HTTP_TIMEOUT_SECONDS = 5.0
POLL_INTERVAL_SECONDS = 0.05
# Upper bounds of the app's list endpoints (``limit`` query maxima).
DETECTIONS_QUERY_LIMIT = 1000
TRACKS_QUERY_LIMIT = 1000
HTTP_OK = 200


@dataclass(frozen=True, slots=True)
class UploadReceipt:
    """What ingest answered for one upload. The sidecar only acknowledges the
    enqueue; direct ingest also counts frames and carries per-frame
    ``triggered`` flags in ``frame_results``. ``posted_wall_time_ns`` is the
    receipt instant on this host (``time.time_ns``), for latency metrics."""

    node_id: str
    upload_index: int
    accepted: bool
    total_frames: int | None = None
    accepted_frames: int | None = None
    frame_results: tuple[dict, ...] = ()
    first_packet_time_ns: int | None = None
    posted_wall_time_ns: int | None = None

    @classmethod
    def from_response(
        cls,
        node_id: str,
        upload_index: int,
        response: dict,
        *,
        first_packet_time_ns: int | None = None,
        posted_wall_time_ns: int | None = None,
    ) -> "UploadReceipt":
        return cls(
            node_id=node_id,
            upload_index=upload_index,
            accepted=bool(response.get("accepted")),
            total_frames=response.get("total_frames"),
            accepted_frames=response.get("accepted_frames"),
            frame_results=tuple(response.get("results") or ()),
            first_packet_time_ns=first_packet_time_ns,
            posted_wall_time_ns=posted_wall_time_ns,
        )

    @property
    def fully_received(self) -> bool:
        return self.accepted and (self.total_frames is None or self.accepted_frames == self.total_frames)


def sidecar_get_json(port: int, path: str) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=SIDECAR_HTTP_TIMEOUT_SECONDS) as response:
        payload = response.read().decode("utf-8")
    return json.loads(payload) if payload else {}


def wait_for_sidecar_site_frame(sidecar_port: int, timeout_seconds: float) -> None:
    """Python pushes the site frame at launch; streaming before it lands would
    give solves no frame id, which the handoff rightly refuses."""
    deadline = time.monotonic() + timeout_seconds
    applied: Any = {}
    while time.monotonic() < deadline:
        applied = sidecar_get_json(sidecar_port, "/api/v1/dsp/geometry")
        if isinstance(applied, dict) and (applied.get("coordinate_frame") or {}).get("frame_id"):
            return
        time.sleep(POLL_INTERVAL_SECONDS)
    raise TimeoutError(f"sidecar never applied the site frame push: {applied}")


def fetch_stored_detections(client: Any, node_ids: Collection[str], *, rust_handoff_only: bool) -> list[dict]:
    """Detections stored for ``node_ids``; ``rust_handoff_only`` keeps those from a sidecar manifest."""
    response = client.get("/api/v1/detections", params={"limit": DETECTIONS_QUERY_LIMIT})
    if response.status_code != HTTP_OK:
        raise RuntimeError(f"GET /api/v1/detections answered {response.status_code}: {response.text}")
    return [
        detection
        for detection in response.json()
        if detection.get("source_node_id") in node_ids
        and (not rust_handoff_only or (detection.get("feature_summary") or {}).get("rust_manifest_id"))
    ]


def fetch_stored_tracks(client: Any, *, include_dropped: bool = True) -> list[dict]:
    response = client.get(
        "/api/v1/tracks", params={"limit": TRACKS_QUERY_LIMIT, "include_standby": True, "include_dropped": include_dropped}
    )
    if response.status_code != HTTP_OK:
        raise RuntimeError(f"GET /api/v1/tracks answered {response.status_code}: {response.text}")
    return list(response.json())


def poll_until_complete_then_settle(
    fetch: Callable[[], list[dict]],
    is_complete: Callable[[list[dict]], bool] | None,
    *,
    wait_seconds: float,
    settle_seconds: float,
) -> list[dict]:
    """Poll ``fetch`` until ``is_complete`` (None: the whole ``wait_seconds``),
    then wait ``settle_seconds`` so later renders and merges still land."""
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if is_complete is not None and is_complete(fetch()):
            break
        time.sleep(POLL_INTERVAL_SECONDS)
    time.sleep(settle_seconds)
    return fetch()
