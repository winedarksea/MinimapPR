"""Use-case replay bridge pieces that need no running app."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.models import NodeType
from minimappr.sim.replay_app_environment import bundle_site_environment, scoped_environment
from minimappr.sim.replay_frames import BundleReplayError, ReplayUpload
from minimappr.sim.replay_sidecar import drive_uploads
from minimappr.sim.use_case_classifier_mode import (
    BIRDNET_V3_LABELS_RELATIVE_PATH,
    BIRDNET_V3_MODEL_RELATIVE_PATH,
    MODELS_DIRECTORY_ENVIRONMENT_VARIABLE,
    ClassifierMode,
    classifier_mode_environment,
    real_classifier_unavailable_reason,
)
from minimappr.sim.use_case_replay_bridge import resolve_bundle_node_types


def _bundle(nodes: list[dict]) -> CalibrationBundle:
    return CalibrationBundle(
        zip_path=Path("unused.zip"),
        manifest={
            "site": {"origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}, "coordinate_mode": "flat"},
            "environment": {"temperature_c": 18.0, "humidity_fraction": 0.6},
            "nodes": nodes,
        },
        events=[],
        detections=[],
        expectations=None,
    )


def test_node_types_from_override_manifest_and_sim_device_kind() -> None:
    bundle = _bundle(
        [
            {"node_id": "tetra-a", "device_kind": "sirith_tetra"},
            {"node_id": "phone-1", "device_kind": "phone"},
            {"node_id": "planar", "node_type": "sirith_planar", "device_kind": "phone"},
            {"node_id": "forced", "device_kind": "phone"},
        ]
    )
    assert resolve_bundle_node_types(bundle, {"forced": NodeType.ARRAY}) == {
        "tetra-a": NodeType.SIRITH_TETRA,
        "phone-1": NodeType.POINT,
        "planar": NodeType.SIRITH_PLANAR,
        "forced": NodeType.ARRAY,
    }
    with pytest.raises(BundleReplayError, match="device_kind"):
        resolve_bundle_node_types(_bundle([{"node_id": "mystery"}]))


def test_site_environment_follows_the_bundle() -> None:
    environment = bundle_site_environment(_bundle([]))
    assert environment["MINIMAPPR_SITE_ORIGIN_SOURCE"] == "manual"
    assert float(environment["MINIMAPPR_SITE_ORIGIN_LAT"]) == 45.0
    assert float(environment["MINIMAPPR_SITE_ORIGIN_ALT_M"]) == 250.0
    assert environment["MINIMAPPR_COORDINATE_MODE"] == "flat"
    assert float(environment["MINIMAPPR_DEFAULT_HUMIDITY"]) == 0.6


def test_scoped_environment_restores_previous_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAPPR_BRIDGE_TEST_EXISTING", "before")
    monkeypatch.delenv("MINIMAPPR_BRIDGE_TEST_NEW", raising=False)
    with scoped_environment({"MINIMAPPR_BRIDGE_TEST_EXISTING": "during", "MINIMAPPR_BRIDGE_TEST_NEW": "x"}):
        assert os.environ["MINIMAPPR_BRIDGE_TEST_EXISTING"] == "during"
        assert os.environ["MINIMAPPR_BRIDGE_TEST_NEW"] == "x"
    assert os.environ["MINIMAPPR_BRIDGE_TEST_EXISTING"] == "before"
    assert "MINIMAPPR_BRIDGE_TEST_NEW" not in os.environ


def test_stub_mode_uses_the_constant_helper_for_the_sidecar_only(tmp_path: Path) -> None:
    assert classifier_mode_environment(ClassifierMode.STUB, uses_sidecar=False, work_directory=tmp_path) == {}
    sidecar = classifier_mode_environment(ClassifierMode.STUB, uses_sidecar=True, work_directory=tmp_path)
    command = json.loads(sidecar["MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON"])
    assert command[0] == sys.executable
    assert Path(command[1]).is_file()


def test_real_mode_reports_a_missing_models_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MODELS_DIRECTORY_ENVIRONMENT_VARIABLE, str(tmp_path / "absent"))
    assert "absent" in (real_classifier_unavailable_reason() or "")
    with pytest.raises(RuntimeError, match="unavailable"):
        classifier_mode_environment(ClassifierMode.REAL, uses_sidecar=True, work_directory=tmp_path)


def test_real_mode_points_at_the_models_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    for model_file in ("drone_head.onnx", BIRDNET_V3_MODEL_RELATIVE_PATH, BIRDNET_V3_LABELS_RELATIVE_PATH):
        (models / model_file).parent.mkdir(parents=True, exist_ok=True)
        (models / model_file).write_bytes(b"stand-in")
    monkeypatch.setenv(MODELS_DIRECTORY_ENVIRONMENT_VARIABLE, str(models))
    reason = real_classifier_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    sidecar = classifier_mode_environment(ClassifierMode.REAL, uses_sidecar=True, work_directory=tmp_path)
    assert sidecar["MINIMAPPR_DRONE_HEAD_MODEL_PATH"] == str(models / "drone_head.onnx")
    assert not Path(sidecar["MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH"]).exists()
    assert json.loads(sidecar["MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON"])[1:] == ["-m", "minimappr.sidecar_classifier_helper"]
    direct = classifier_mode_environment(ClassifierMode.REAL, uses_sidecar=False, work_directory=tmp_path)
    assert "MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON" not in direct


def test_drive_uploads_reports_each_posted_upload() -> None:
    schedule = [ReplayUpload("a", 100, 5, b"a1"), ReplayUpload("b", 100, 5, b"b1"), ReplayUpload("a", 200, 5, b"a2")]
    seen: list[tuple[str, int, dict]] = []
    summary = drive_uploads(
        schedule,
        lambda payload: {"accepted": True, "echo": payload.decode()},
        on_upload_posted=lambda upload, response: seen.append((upload.node_id, upload.first_packet_time_ns, response)),
    )
    assert [(node, time_ns, response["echo"]) for node, time_ns, response in seen] == [
        ("a", 100, "a1"),
        ("b", 100, "b1"),
        ("a", 200, "a2"),
    ]
    assert summary.frames_by_node == {"a": 10, "b": 5}


def test_replays_and_gate_settings_ignore_a_persisted_overrides_file(tmp_path, monkeypatch) -> None:
    """data/config.yml beats env vars in Settings.from_env(); a gate run must
    not inherit the checkout's file (nor let it mask an --app-env override)."""
    from minimappr.config import Settings
    from minimappr.sim.replay_app_environment import app_storage_environment, without_persisted_config_overrides

    environment = app_storage_environment(tmp_path)
    assert Path(environment["MINIMAPPR_CONFIG_PATH"]).parent == tmp_path
    assert not Path(environment["MINIMAPPR_CONFIG_PATH"]).exists()

    persisted = tmp_path / "persisted.yml"
    persisted.write_text("detection_min_confidence: 0.987\n", encoding="utf-8")
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(persisted))
    assert Settings.from_env().detection_min_confidence == 0.987
    with without_persisted_config_overrides():
        assert Settings.from_env().detection_min_confidence == Settings().detection_min_confidence
