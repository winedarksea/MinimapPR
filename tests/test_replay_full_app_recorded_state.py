"""A full-app replay solves with the geometry the live server had, and filters nothing twice.

``roundtrip_small.toml`` is rewritten so that each node's packets and its
recorded solve position differ the way they do live: an operator pinned one
tetra 40 m from where its GPS says it is, the other stands on a settled
estimate with an entered heading. Only the app's own overrides, estimates and
site geometry push can put them right.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.api.rust_localization_solve_contract import SensorPositionSource, parse_rust_localization_solve
from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.ground_truth_events import site_frame_from_manifest
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.main import app
from minimappr.models import NodeOrientation
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_replay_bridge import (
    BundleReplayRequest,
    IngestBackend,
    ReplayObserver,
    render_scenario_bundle,
    replay_bundle_through_full_app,
)
from tests.replay_recorded_state_bundles import rewrite_bundle
from tests.test_use_case_replay_bridge_smoke import SCENARIO_PATH, SMOKE_APP_ENVIRONMENT

PINNED_NODE_ID, SETTLED_NODE_ID, PHONE_NODE_ID = "tetra-a", "tetra-b", "phone-1"
ENTERED_STD_M, SETTLED_STD_M, PHONE_STD_M = 0.07, 1.7, 3.1
GPS_ERROR_M = 40.0
YAW_DEG = 90.0
NANOSECONDS_PER_SECOND = 1_000_000_000
CAPTURE_SECONDS = 30.0


def _recorded_facts(source_path: Path) -> dict[str, dict]:
    bundle = load_bundle(source_path)
    frame = site_frame_from_manifest(bundle.manifest)

    def reported_beside(node_id: str) -> dict:
        x, y, z = bundle.node_manifest(node_id)["position_m"]
        geo = frame.local_to_geo((x, y + GPS_ERROR_M, z))
        return {"lat": geo.lat, "lon": geo.lon, "alt_m": geo.alt_m}

    applied = {"audio_processing": {"ingest_path": "rust_sidecar", "stages": [], "inverted_channel_indices": [2]}}
    return {
        PINNED_NODE_ID: {
            **applied,
            "position_geo": reported_beside(PINNED_NODE_ID),
            "position_source": "operator_override",
            "position_std_m": ENTERED_STD_M,
        },
        SETTLED_NODE_ID: {
            **applied,
            "position_geo": reported_beside(SETTLED_NODE_ID),
            "position_source": "stationary_estimate",
            "position_std_m": SETTLED_STD_M,
            "orientation": {"yaw_deg": YAW_DEG, "pitch_deg": 0.0, "roll_deg": 0.0},
            "orientation_source": "operator_override",
        },
        PHONE_NODE_ID: {**applied, "position_source": "reported_gps", "position_std_m": PHONE_STD_M},
    }


@pytest.fixture(scope="module")
def recorded_bundle_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("recorded_state")
    try:
        source = render_scenario_bundle(SCENARIO_PATH, directory / "source.zip")
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))
    return rewrite_bundle(source, directory / "recorded.zip", node_facts=_recorded_facts(source))


class _BufferedStateObserver(ReplayObserver):
    """What the app's registry and audio buffer held at the end of the replay."""

    def __init__(self, bundle) -> None:
        self._sensor_ids = [sensor for node in bundle.manifest["nodes"] for sensor in node["channel_sensor_ids"]]
        self.capture = None
        self.position_std_m: dict[str, float | None] = {}
        self.sensor_positions: dict[str, np.ndarray] = {}

    def on_app_started(self, client, request) -> None:
        self.capture = client.portal.call(
            lambda: app.state.audio_buffer.start_capture("observe", self._sensor_ids, max_duration_seconds=CAPTURE_SECONDS)
        )

    def on_replay_finished(self, client) -> None:
        for node_id in (PINNED_NODE_ID, SETTLED_NODE_ID, PHONE_NODE_ID):
            self.position_std_m[node_id] = client.portal.call(app.state.registry.node_position_std_m, node_id)
        self.sensor_positions = client.portal.call(app.state.registry.sensor_positions)


def _replay(bundle_path: Path, work_directory: Path, backend: IngestBackend):
    observer = _BufferedStateObserver(load_bundle(bundle_path))
    try:
        result = replay_bundle_through_full_app(
            BundleReplayRequest(
                bundle_path=bundle_path,
                work_directory=work_directory,
                backend=backend,
                app_environment={**SMOKE_APP_ENVIRONMENT, "MINIMAPPR_REPORTED_POSITION_FIX_ENABLED": "true"},
                detection_wait_seconds=8.0,
                detection_settle_seconds=1.0,
                observers=[observer],
            )
        )
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))
    return result, observer


def _expected_sensor_positions(bundle) -> dict[str, np.ndarray]:
    expected = {}
    for node_id, yaw_deg in ((PINNED_NODE_ID, 0.0), (SETTLED_NODE_ID, YAW_DEG), (PHONE_NODE_ID, 0.0)):
        node = bundle.node_manifest(node_id)
        for sensor_id, offset in zip(node["channel_sensor_ids"], node["sensor_offsets_m"], strict=True):
            expected[sensor_id] = np.asarray(
                sensor_world_position_m(node["position_m"], NodeOrientation(yaw_deg=yaw_deg), offset)
            )
    return expected


def _assert_audio_is_buffered_as_recorded(result, observer, bundle) -> None:
    for node_id in (PINNED_NODE_ID, SETTLED_NODE_ID, PHONE_NODE_ID):
        node = bundle.node_manifest(node_id)
        recorded, sample_rate_hz = bundle.node_audio(node_id)
        start_ns = result.replay_time_ns(int(node["audio_start_time_ns"]))
        # Three seconds: the last frames may still be on their way through the sidecar.
        buffered, _, _ = observer.capture.extract_range(
            node["channel_sensor_ids"], start_ns, start_ns + 3 * NANOSECONDS_PER_SECOND
        )
        count = min(buffered.shape[1], 3 * sample_rate_hz)
        difference_rms = float(np.sqrt(np.mean((buffered[:, :count] - recorded[:, :count]) ** 2)))
        assert difference_rms < 2 / 32767, node_id


def test_the_real_sidecar_solves_with_the_recorded_geometry(recorded_bundle_path: Path, tmp_path: Path) -> None:
    result, observer = _replay(recorded_bundle_path, tmp_path, IngestBackend.RUST_SIDECAR)
    bundle = load_bundle(recorded_bundle_path)
    expected_positions = _expected_sensor_positions(bundle)
    solved: dict[str, set] = {}
    for manifest in result.manifests:
        solve = parse_rust_localization_solve(manifest.get("localization"))
        for sensor in solve.provenance.sensors if solve is not None else ():
            np.testing.assert_allclose(sensor.position_m, expected_positions[sensor.sensor_id], atol=0.02)
            solved.setdefault(sensor.node_id, set()).add((sensor.position_source, round(sensor.position_std_m or 0.0, 2)))
    assert solved == {
        PINNED_NODE_ID: {(SensorPositionSource.OPERATOR_OVERRIDE, ENTERED_STD_M)},
        SETTLED_NODE_ID: {(SensorPositionSource.STATIONARY_ESTIMATE, SETTLED_STD_M)},
        PHONE_NODE_ID: {(SensorPositionSource.REPORTED_GPS, PHONE_STD_M)},
    }
    _assert_audio_is_buffered_as_recorded(result, observer, bundle)


def test_python_direct_ingest_replays_with_the_recorded_geometry(recorded_bundle_path: Path, tmp_path: Path) -> None:
    result, observer = _replay(recorded_bundle_path, tmp_path, IngestBackend.PYTHON_DIRECT)
    bundle = load_bundle(recorded_bundle_path)
    assert observer.position_std_m == pytest.approx(
        {PINNED_NODE_ID: ENTERED_STD_M, SETTLED_NODE_ID: SETTLED_STD_M, PHONE_NODE_ID: PHONE_STD_M}, abs=1e-3
    )
    for sensor_id, position in _expected_sensor_positions(bundle).items():
        np.testing.assert_allclose(observer.sensor_positions[sensor_id], position, atol=0.02, err_msg=sensor_id)
    _assert_audio_is_buffered_as_recorded(result, observer, bundle)
