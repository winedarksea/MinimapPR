"""Smoke: one tiny simulator bundle through the use-case bridge on both backends.

Renders ``minimappr-sim/scenarios/roundtrip_small.toml`` (4 s, two tetras and a
phone, two bird calls) and replays it with stub classifiers through the full
app, first with the real Rust sidecar, then with Python direct ingest. Checks
the plumbing every gate relies on: all uploads accepted, the bundle's site
frame and backend flags in the effective Settings, at least one stored
detection per backend, and the packet clock shifted next to now. Skips when
the simulator or the sidecar cannot be built (no cargo).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode
from minimappr.sim.use_case_replay_bridge import (
    BundleReplayRequest,
    BundleReplayResult,
    IngestBackend,
    render_scenario_bundle,
    replay_bundle_through_full_app,
)

SCENARIO_PATH = Path(__file__).resolve().parents[1] / "minimappr-sim" / "scenarios" / "roundtrip_small.toml"
SCENE_NODE_IDS = {"tetra-a", "tetra-b", "phone-1"}
# Above the scene's 30 dB SPL ambient, below the calls; short windows so a 4 s scene
# renders and reports before the run ends.
SMOKE_APP_ENVIRONMENT = {
    "MINIMAPPR_TRIGGER_RMS": "0.003",
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "0.5",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "3.0",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS": "0.25",
    "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M": "0.25",
    "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M": "1.0",
}
SMOKE_DETECTION_WAIT_SECONDS = 20.0
SMOKE_SETTLE_SECONDS = 1.0
# The bridge puts the bundle's first packet this far behind "now" (default 4.3 s).
PACKET_CLOCK_TOLERANCE_NS = 120 * 1_000_000_000


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    try:
        return render_scenario_bundle(SCENARIO_PATH, tmp_path_factory.mktemp("bridge_smoke") / "roundtrip_small.zip")
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))


def _any_detection(detections: list[dict], packet_time_shift_ns: int) -> bool:
    del packet_time_shift_ns
    return bool(detections)


def _replay(bundle_path: Path, work_directory: Path, backend: IngestBackend) -> BundleReplayResult:
    request = BundleReplayRequest(
        bundle_path=bundle_path,
        work_directory=work_directory,
        backend=backend,
        classifier_mode=ClassifierMode.STUB,
        app_environment=SMOKE_APP_ENVIRONMENT,
        detection_wait_seconds=SMOKE_DETECTION_WAIT_SECONDS,
        detection_settle_seconds=SMOKE_SETTLE_SECONDS,
        detections_complete=_any_detection,
    )
    try:
        return replay_bundle_through_full_app(request)
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))


def _assert_common_plumbing(result: BundleReplayResult) -> None:
    assert set(result.node_ids) == SCENE_NODE_IDS
    assert result.upload_receipts and all(receipt.accepted for receipt in result.upload_receipts)
    assert set(result.replay_summary.frames_by_node) == SCENE_NODE_IDS
    assert result.effective_settings["site_origin_lat"] == pytest.approx(45.0)
    assert result.effective_settings["trigger_rms"] == pytest.approx(0.003)
    assert abs(result.replay_summary.first_packet_time_ns - time.time_ns()) < PACKET_CLOCK_TOLERANCE_NS
    assert result.detections, "no detection stored from the tiny bundle"
    assert {detection["source_node_id"] for detection in result.detections} <= SCENE_NODE_IDS


def test_tiny_bundle_replays_through_the_rust_sidecar(tiny_bundle: Path, tmp_path: Path) -> None:
    result = _replay(tiny_bundle, tmp_path, IngestBackend.RUST_SIDECAR)
    _assert_common_plumbing(result)
    assert result.effective_settings["ingest_sidecar_enabled"] is True
    assert any((detection.get("feature_summary") or {}).get("rust_manifest_id") for detection in result.detections)
    assert result.manifests, "no sidecar solve manifest collected"


def test_tiny_bundle_replays_through_python_direct_ingest(tiny_bundle: Path, tmp_path: Path) -> None:
    result = _replay(tiny_bundle, tmp_path, IngestBackend.PYTHON_DIRECT)
    _assert_common_plumbing(result)
    assert result.effective_settings["direct_ingest_enabled"] is True
    assert result.manifests == []
    assert any(receipt.total_frames for receipt in result.upload_receipts)
