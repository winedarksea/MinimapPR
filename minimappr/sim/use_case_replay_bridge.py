"""Replay a calibration / ``minimappr-sim`` bundle through the full app, on
either ingest backend, with real or stub classifiers. The use-case gates
(bird chorus, drone flyby, long-range ladder) all score its result.

Usage::

    bundle_path = render_scenario_bundle(Path("minimappr-sim/scenarios/x.toml"), work / "x.zip")
    result = replay_bundle_through_full_app(BundleReplayRequest(
        bundle_path=bundle_path,
        work_directory=work / "rust_sidecar",
        backend=IngestBackend.RUST_SIDECAR,        # or IngestBackend.PYTHON_DIRECT
        classifier_mode=ClassifierMode.REAL,       # or ClassifierMode.STUB
        app_environment={"MINIMAPPR_TRIGGER_RMS": "0.003"},
        detections_complete=lambda detections, packet_time_shift_ns: len(detections) >= 2,
    ))
    result.detections / result.tracks / result.manifests / result.effective_settings
    result.replay_time_ns(ground_truth_start_ns)  # bundle clock -> replay clock

What happens:
- the app is started in-process (``TestClient``) with a fresh DB under
  ``work_directory``, the bundle's site origin / coordinate mode / air state,
  the backend's base environment (``replay_app_environment.py``), the
  classifier mode's entries (``use_case_classifier_mode.py``) and finally
  ``app_environment`` (wins over everything else);
- ``RUST_SIDECAR``: the app launches the sidecar binary from
  ``rust_build_artifacts.locate_or_build_sidecar_binary`` (env
  ``MINIMAPPR_USE_CASE_GATE_SIDECAR_BINARY``, else ``cargo build``;
  ``RustBinaryUnavailable`` when neither is possible: callers skip) and the
  bridge waits for its site frame, then posts to the sidecar's port;
  ``PYTHON_DIRECT``: posts to the app's own ``/api/v1/ingest/binary``;
- each node's audio becomes firmware-shaped binary uploads
  (``replay_frames.py``): ``frames_per_upload`` frames each, frame timing from
  the bundle's timing table or, for a simulator bundle (which has none),
  ``legacy_frame_samples`` cuts sent as ``unreported_time_quality``. A node
  without ``node_type`` takes it from the simulator's ``device_kind``;
- packet times are shifted so the bundle's first packet lands
  ``packet_time_behind_receipt_ns`` before now (``packet_time_shift_ns``
  overrides); the arrival order is live order (packet time, then node order),
  paced at ``pacing.speedup`` x real time (None = as fast as accepted);
- after the last upload: optionally wait for the sidecar to solve up to the
  capture end, poll stored detections until ``detections_complete(detections,
  packet_time_shift_ns)`` (bounded by ``detection_wait_seconds``; None waits it
  all) and settle; then read tracks, sidecar solve manifests
  (``localization_result`` / ``classifier_render``) and the app's effective
  ``Settings``.
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from minimappr.calibration.bundle import CalibrationBundle, load_bundle
from minimappr.models import NodeType, TimeQuality
from minimappr.sim.replay_app_environment import (
    DIRECT_INGEST_BASE_ENVIRONMENT,
    FULL_APP_BASE_ENVIRONMENT,
    app_storage_environment,
    bundle_site_environment,
    scoped_environment,
)
from minimappr.sim.replay_app_recorded_nodes import store_recorded_node_state, write_recorded_audio_config
from minimappr.sim.replay_app_session import (
    HTTP_OK,
    UploadReceipt,
    fetch_stored_detections,
    fetch_stored_tracks,
    poll_until_complete_then_settle,
    wait_for_sidecar_site_frame,
)
from minimappr.sim.replay_clock import unreported_clock_class
from minimappr.sim.replay_node_geometry import apply_recorded_position_accuracy
from minimappr.sim.replay_frames import BundleReplayError, ReplayUpload, ReplayUploadFraming, earliest_packet_time_ns
from minimappr.sim.replay_sidecar import (
    ReplayPacing,
    ReplayUploadRejected,
    SidecarReplaySummary,
    post_binary_upload,
    replay_bundle_uploads,
)
from minimappr.sim.rust_build_artifacts import locate_or_build_sidecar_binary, locate_or_build_sim_binary
from minimappr.sim.sidecar_manifest_collector import LiveSidecarManifestCollector
from minimappr.sim.use_case_classifier_mode import (
    ClassifierMode,
    classifier_mode_environment,
    app_runtime_classifier_patch,
)
from minimappr.sim.use_case_gate_results import settings_snapshot

# 100 ms uploads of 20 ms frames at 48 kHz, as the firmware sends: the live
# trigger inspects the window ending at each upload, so one large upload would hide the onset.
DEFAULT_FRAMES_PER_UPLOAD = 5
DEFAULT_LEGACY_FRAME_SAMPLES = 960
# Packet clock deliberately behind receipt, so a receipt-time fallback is visible.
DEFAULT_PACKET_TIME_BEHIND_RECEIPT_NS = 4_321_987_654
# Twice real time: near-live arrival without doubling the run.
DEFAULT_REPLAY_SPEEDUP = 2.0
DEFAULT_DETECTION_WAIT_SECONDS = 30.0
DEFAULT_DETECTION_SETTLE_SECONDS = 3.0
SIDECAR_SITE_FRAME_WAIT_SECONDS = 10.0
# Wait until the sidecar has solved a window this close to the capture end.
SIDECAR_CAUGHT_UP_MARGIN_SECONDS = 1.0
SIDECAR_DRAIN_TIMEOUT_SECONDS = 180.0
SIDECAR_DRAIN_POLL_SECONDS = 0.05
SSE_REPLAY_RING_IDLE_SECONDS = 1.0
SOLVE_MANIFEST_TYPES = frozenset({"localization_result", "classifier_render"})
SIM_RENDER_TIMEOUT_SECONDS = 600
NANOSECONDS_PER_SECOND = 1_000_000_000
RECORDED_AUDIO_CONFIG_FILE_NAME = "recorded_audio_config.yml"
DIRECT_INGEST_PATH = "/api/v1/ingest/binary"

# ``device_kind`` of simulator bundle nodes -> the node type their uploads declare.
SIM_DEVICE_KIND_NODE_TYPES: dict[str, NodeType] = {
    "sirith_tetra": NodeType.SIRITH_TETRA,
    "phone": NodeType.POINT,
}


class IngestBackend(str, Enum):
    RUST_SIDECAR = "rust_sidecar"
    PYTHON_DIRECT = "python_direct"


class ManifestCollection(str, Enum):
    """How sidecar manifests are gathered (ignored for Python direct ingest)."""

    NONE = "none"
    # Follow the SSE stream during the run: complete for runs of any length.
    LIVE_STREAM = "live_stream"
    # Read the 512-event SSE replay ring once at the end (short runs).
    SSE_REPLAY_RING = "sse_replay_ring"


class ReplayObserver:
    """Hooks into a running replay (e.g. a live-feed recorder). Override what you need."""

    def on_app_started(self, client: Any, request: "BundleReplayRequest") -> None:
        """App (and sidecar) up, before the first upload."""

    def on_upload_posted(self, upload: ReplayUpload, receipt: UploadReceipt) -> None:
        """After each upload was answered."""

    def on_replay_finished(self, client: Any) -> None:
        """After the detection wait and settle, before the app stops."""


@dataclass(frozen=True)
class BundleReplayRequest:
    bundle_path: Path
    work_directory: Path
    backend: IngestBackend = IngestBackend.RUST_SIDECAR
    classifier_mode: ClassifierMode = ClassifierMode.STUB
    app_environment: Mapping[str, str] = field(default_factory=dict)
    node_order: Sequence[str] | None = None
    node_type_by_node_id: Mapping[str, NodeType] | None = None
    frames_per_upload: int = DEFAULT_FRAMES_PER_UPLOAD
    legacy_frame_samples: int = DEFAULT_LEGACY_FRAME_SAMPLES
    # Clock class for frames that record none. None: the one in the bundle's
    # expectations, else a simulator's; any other bundle is refused (replay_clock.py).
    unreported_time_quality: TimeQuality | None = None
    packet_time_shift_ns: int | None = None
    packet_time_behind_receipt_ns: int = DEFAULT_PACKET_TIME_BEHIND_RECEIPT_NS
    pacing: ReplayPacing | None = field(default_factory=lambda: ReplayPacing(speedup=DEFAULT_REPLAY_SPEEDUP))
    detection_wait_seconds: float = DEFAULT_DETECTION_WAIT_SECONDS
    detection_settle_seconds: float = DEFAULT_DETECTION_SETTLE_SECONDS
    # (stored detections, packet_time_shift_ns) -> done waiting.
    detections_complete: Callable[[list[dict], int], bool] | None = None
    rust_handoff_detections_only: bool = False
    manifest_collection: ManifestCollection = ManifestCollection.LIVE_STREAM
    wait_for_sidecar_to_reach_capture_end: bool = False
    observers: Sequence[ReplayObserver] = ()


@dataclass(slots=True)
class BundleReplayResult:
    backend: IngestBackend
    classifier_mode: ClassifierMode
    bundle_path: Path
    node_ids: tuple[str, ...]
    packet_time_shift_ns: int
    replay_summary: SidecarReplaySummary
    upload_receipts: list[UploadReceipt]
    detections: list[dict]
    tracks: list[dict]
    manifests: list[dict]
    effective_settings: dict[str, Any]
    replay_wall_seconds: float
    total_wall_seconds: float
    manifest_replay_gap_count: int = 0
    sidecar_caught_up: bool | None = None

    def replay_time_ns(self, bundle_time_ns: int) -> int:
        """A bundle-clock instant (ground truth, manifest time window) on the replay clock."""
        return int(bundle_time_ns) + self.packet_time_shift_ns

    def bundle_time_ns(self, replay_time_ns: int) -> int:
        return int(replay_time_ns) - self.packet_time_shift_ns


def render_scenario_bundle(scenario_path: Path, out_path: Path, *, seed: int | None = None) -> Path:
    """Render a ``minimappr-sim/scenarios/*.toml`` scene to a bundle zip (builds the simulator if needed)."""
    command = [str(locate_or_build_sim_binary()), "render-bundle", "--scenario", str(scenario_path), "--out", str(out_path)]
    if seed is not None:
        command += ["--seed", str(seed)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, capture_output=True, timeout=SIM_RENDER_TIMEOUT_SECONDS)
    return out_path


def resolve_bundle_node_types(
    bundle: CalibrationBundle, overrides: Mapping[str, NodeType] | None = None
) -> dict[str, NodeType]:
    """Node type per node: explicit override, else the manifest's ``node_type``,
    else the simulator ``device_kind``. A node with none of them is an error."""
    resolved: dict[str, NodeType] = {}
    for node in bundle.manifest["nodes"]:
        node_id = node["node_id"]
        if overrides and node_id in overrides:
            resolved[node_id] = overrides[node_id]
        elif node.get("node_type"):
            resolved[node_id] = NodeType(node["node_type"])
        elif node.get("device_kind") in SIM_DEVICE_KIND_NODE_TYPES:
            resolved[node_id] = SIM_DEVICE_KIND_NODE_TYPES[node["device_kind"]]
        else:
            raise BundleReplayError(
                f"node {node_id}: no node_type, unknown device_kind {node.get('device_kind')!r}; pass node_type_by_node_id"
            )
    return resolved


def bundle_capture_end_packet_time_ns(bundle: CalibrationBundle, node_ids: Sequence[str]) -> int:
    """Latest recorded audio end over ``node_ids`` on the bundle clock."""
    ends = []
    for node_id in node_ids:
        channels_first, sample_rate_hz = bundle.node_audio(node_id)
        start_ns = int(bundle.node_manifest(node_id).get("audio_start_time_ns") or 0)
        ends.append(start_ns + int(round(channels_first.shape[1] / sample_rate_hz * NANOSECONDS_PER_SECOND)))
    return max(ends)


def _app_environment(request: BundleReplayRequest, bundle: CalibrationBundle) -> dict[str, str]:
    uses_sidecar = request.backend is IngestBackend.RUST_SIDECAR
    environment = {
        **(FULL_APP_BASE_ENVIRONMENT if uses_sidecar else DIRECT_INGEST_BASE_ENVIRONMENT),
        **app_storage_environment(request.work_directory),
        **bundle_site_environment(bundle),
        **classifier_mode_environment(
            request.classifier_mode, uses_sidecar=uses_sidecar, work_directory=request.work_directory
        ),
    }
    if uses_sidecar:
        environment["MINIMAPPR_INGEST_SIDECAR_BINARY_PATH"] = str(locate_or_build_sidecar_binary())
        environment["MINIMAPPR_SIDECAR_PORT"] = str(_pick_free_tcp_port())
    environment.update(request.app_environment)
    recorded_audio_config_path = request.work_directory / RECORDED_AUDIO_CONFIG_FILE_NAME
    if write_recorded_audio_config(
        bundle.manifest["nodes"],
        base_config_path=Path(environment["MINIMAPPR_CONFIG_PATH"]),
        output_path=recorded_audio_config_path,
    ):
        environment["MINIMAPPR_CONFIG_PATH"] = str(recorded_audio_config_path)
    return environment


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _direct_ingest_poster(client: Any) -> Callable[[bytes], dict]:
    def post(payload: bytes) -> dict:
        response = client.post(DIRECT_INGEST_PATH, content=payload, headers={"content-type": "application/octet-stream"})
        if response.status_code != HTTP_OK:
            raise ReplayUploadRejected(f"direct ingest answered {response.status_code}: {response.text}")
        return response.json()

    return post


def _wait_for_sidecar_to_reach(collector: LiveSidecarManifestCollector, capture_end_ns: int) -> bool:
    """A loaded machine can leave the sidecar tens of seconds behind the
    uploads; scoring before it reaches the end would drop the last calls."""
    target_ns = capture_end_ns - int(SIDECAR_CAUGHT_UP_MARGIN_SECONDS * NANOSECONDS_PER_SECOND)
    deadline = time.monotonic() + SIDECAR_DRAIN_TIMEOUT_SECONDS
    while time.monotonic() < deadline and collector.latest_window_center_time_ns < target_ns:
        time.sleep(SIDECAR_DRAIN_POLL_SECONDS)
    return collector.latest_window_center_time_ns >= target_ns


def replay_bundle_through_full_app(request: BundleReplayRequest) -> BundleReplayResult:
    """Run the replay described by ``request`` (see the module docstring) and collect its outputs."""
    from fastapi.testclient import TestClient  # noqa: PLC0415 - heavy imports only when replaying
    from minimappr.main import app  # noqa: PLC0415

    run_started = time.monotonic()
    request.work_directory.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(request.bundle_path)
    node_types = resolve_bundle_node_types(bundle, request.node_type_by_node_id)
    node_ids = tuple(request.node_order) if request.node_order is not None else tuple(node_types)
    uses_sidecar = request.backend is IngestBackend.RUST_SIDECAR
    environment = _app_environment(request, bundle)
    sidecar_port = int(environment["MINIMAPPR_SIDECAR_PORT"]) if uses_sidecar else None
    unshifted_framing = ReplayUploadFraming(
        frames_per_upload=request.frames_per_upload,
        legacy_frame_samples=request.legacy_frame_samples,
        unreported_time_quality=unreported_clock_class(bundle, request.unreported_time_quality),
    )
    asyncio.run(
        store_recorded_node_state(
            bundle, Path(environment["MINIMAPPR_DB_PATH"]), {node_id: node_types[node_id] for node_id in node_ids}
        )
    )
    receipts: list[UploadReceipt] = []

    def record_receipt(upload: ReplayUpload, response: dict) -> None:
        receipt = UploadReceipt.from_response(
            upload.node_id,
            len(receipts),
            response,
            first_packet_time_ns=upload.first_packet_time_ns,
            posted_wall_time_ns=time.time_ns(),
        )
        receipts.append(receipt)
        for observer in request.observers:
            observer.on_upload_posted(upload, receipt)

    with (
        scoped_environment(environment),
        app_runtime_classifier_patch(request.classifier_mode),
        TestClient(app) as client,
    ):
        if sidecar_port is not None:
            wait_for_sidecar_site_frame(sidecar_port, SIDECAR_SITE_FRAME_WAIT_SECONDS)
        # A restored estimate has no accuracy in the registry until live fixes re-evaluate it.
        client.portal.call(
            apply_recorded_position_accuracy,
            app.state.registry,
            [node for node in bundle.manifest["nodes"] if node["node_id"] in node_ids],
        )
        effective_settings = settings_snapshot(app.state.settings)
        for observer in request.observers:
            observer.on_app_started(client, request)
        packet_time_shift_ns = request.packet_time_shift_ns
        if packet_time_shift_ns is None:
            packet_time_shift_ns = (
                time.time_ns() - request.packet_time_behind_receipt_ns - earliest_packet_time_ns(bundle, unshifted_framing)
            )
        collector = None
        if sidecar_port is not None and (
            request.manifest_collection is ManifestCollection.LIVE_STREAM or request.wait_for_sidecar_to_reach_capture_end
        ):
            collector = LiveSidecarManifestCollector(sidecar_port)
            collector.start()
        post_payload = (
            (lambda payload: post_binary_upload(sidecar_port, payload))
            if sidecar_port is not None
            else _direct_ingest_poster(client)
        )
        replay_started = time.monotonic()
        summary = replay_bundle_uploads(
            bundle,
            replace(unshifted_framing, packet_time_shift_ns=packet_time_shift_ns),
            post_payload,
            node_order=node_ids,
            node_type_by_node_id=node_types,
            pacing=request.pacing,
            on_upload_posted=record_receipt,
        )
        replay_wall_seconds = time.monotonic() - replay_started
        sidecar_caught_up = None
        if collector is not None and request.wait_for_sidecar_to_reach_capture_end:
            capture_end_ns = bundle_capture_end_packet_time_ns(bundle, node_ids) + packet_time_shift_ns
            sidecar_caught_up = _wait_for_sidecar_to_reach(collector, capture_end_ns)
        detections = poll_until_complete_then_settle(
            lambda: fetch_stored_detections(
                client, node_ids, rust_handoff_only=uses_sidecar and request.rust_handoff_detections_only
            ),
            None
            if request.detections_complete is None
            else (lambda stored: request.detections_complete(stored, packet_time_shift_ns)),
            wait_seconds=request.detection_wait_seconds,
            settle_seconds=request.detection_settle_seconds,
        )
        tracks = fetch_stored_tracks(client)
        for observer in request.observers:
            observer.on_replay_finished(client)
        manifests: list[dict] = []
        gap_count = 0
        if collector is not None:
            manifests = collector.stop()
            gap_count = collector.replay_gap_count
        elif sidecar_port is not None and request.manifest_collection is ManifestCollection.SSE_REPLAY_RING:
            manifests = LiveSidecarManifestCollector(sidecar_port).read_replay_ring(SSE_REPLAY_RING_IDLE_SECONDS)
    return BundleReplayResult(
        backend=request.backend,
        classifier_mode=request.classifier_mode,
        bundle_path=request.bundle_path,
        node_ids=node_ids,
        packet_time_shift_ns=packet_time_shift_ns,
        replay_summary=summary,
        upload_receipts=receipts,
        detections=detections,
        tracks=tracks,
        manifests=[manifest for manifest in manifests if manifest.get("manifest_type") in SOLVE_MANIFEST_TYPES],
        effective_settings=effective_settings,
        replay_wall_seconds=replay_wall_seconds,
        total_wall_seconds=time.monotonic() - run_started,
        manifest_replay_gap_count=gap_count,
        sidecar_caught_up=sidecar_caught_up,
    )
