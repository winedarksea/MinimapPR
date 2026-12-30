"""In-process replay and re-encoded uploads use the geometry and filters the bundle recorded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.calibration.bundle import load_bundle
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.reported_position_fix import POSITION_FIX_METADATA_KEY
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import NodeOrientation, NodeType, TimeQuality
from minimappr.sim.replay import build_fusion_for_bundle, replay_bundle
from minimappr.sim.replay_frames import ReplayUploadFraming, bundle_node_uploads
from minimappr.sim.replay_node_geometry import recorded_position_fix_section
from tests.replay_recorded_state_bundles import rewrite_bundle
from tests.test_calibration_harness_synthetic import NODE_ORIGINS_M, _build_synthetic_bundle, _StubToneClassifier

PINNED_NODE_ID, GPS_NODE_ID = "node-a", "node-b"
ENTERED_STD_M = 0.07
GPS_STD_M = 2.3
TEMPERATURE_OVERRIDE_C = 31.0
OPERATOR_YAW_DEG = 90.0
# The live solves used corrected offsets, not those the firmware reported.
EFFECTIVE_OFFSETS_M = [[0.0, 0.0, 0.06], [0.06, 0.0, 0.0], [-0.04, 0.05, 0.0], [-0.04, -0.05, 0.0]]
RECORDED_HIGHPASS = {"type": "highpass", "cutoff_hz": 800.0, "order": 4}
FRAMING = ReplayUploadFraming(
    frames_per_upload=5, legacy_frame_samples=480, unreported_time_quality=TimeQuality.GPS_LOCKED
)


async def _recorded_bundle(tmp_path: Path, node_facts: dict[str, dict]):
    source = await _build_synthetic_bundle(tmp_path)
    return load_bundle(rewrite_bundle(source, tmp_path / "recorded.zip", node_facts=node_facts))


async def _replayed(tmp_path: Path, bundle, inspect):
    """``inspect(fusion)`` after the bundle was replayed; a capture session records what was buffered."""
    fusion, storage, _ = await build_fusion_for_bundle(
        bundle, tmp_path / "replay", overrides={"trigger_rms": 0.9}, classifier=_StubToneClassifier()
    )
    try:
        sensor_ids = [sensor for node in bundle.manifest["nodes"] for sensor in node["channel_sensor_ids"]]
        capture = await fusion.buffer.start_capture("observe", sensor_ids, max_duration_seconds=8.0)
        assert await replay_bundle(fusion, bundle, unreported_time_quality=TimeQuality.GPS_LOCKED) > 0
        return await inspect(fusion, capture)
    finally:
        await fusion.stop()
        await storage.close()


async def test_the_registry_gets_the_recorded_accuracy_overrides_and_offsets(tmp_path: Path) -> None:
    bundle = await _recorded_bundle(
        tmp_path,
        {
            PINNED_NODE_ID: {
                "position_source": "operator_override",
                "position_std_m": ENTERED_STD_M,
                "orientation": {"yaw_deg": OPERATOR_YAW_DEG, "pitch_deg": 0.0, "roll_deg": 0.0},
                "orientation_source": "operator_override",
                "temperature_override_c": TEMPERATURE_OVERRIDE_C,
            },
            GPS_NODE_ID: {
                "position_source": "reported_gps",
                "position_std_m": GPS_STD_M,
                "effective_sensor_offsets_m": EFFECTIVE_OFFSETS_M,
                "cluster_id": "barn",
            },
        },
    )

    async def inspect(fusion, _capture):
        registry: NodeRegistry = fusion.registry
        assert await registry.node_position_std_m(PINNED_NODE_ID) == pytest.approx(ENTERED_STD_M)
        assert await registry.node_position_std_m(GPS_NODE_ID) == pytest.approx(GPS_STD_M)
        assert registry.has_operator_position_override(PINNED_NODE_ID)
        assert not registry.has_operator_position_override(GPS_NODE_ID)
        assert registry.operator_overrides_for(PINNED_NODE_ID).temperature_c == TEMPERATURE_OVERRIDE_C
        runtimes = {runtime.spec.id: runtime.spec for runtime in await registry.list_nodes()}
        assert runtimes[GPS_NODE_ID].cluster_id == "barn"
        positions = await registry.sensor_positions()
        for index, offset in enumerate(EFFECTIVE_OFFSETS_M):
            np.testing.assert_allclose(
                positions[f"{GPS_NODE_ID}:ch{index}"], np.add(NODE_ORIGINS_M[GPS_NODE_ID], offset), atol=1e-3
            )
        yaw = NodeOrientation(yaw_deg=OPERATOR_YAW_DEG)
        for index, offset in enumerate(bundle.node_manifest(PINNED_NODE_ID)["sensor_offsets_m"]):
            np.testing.assert_allclose(
                positions[f"{PINNED_NODE_ID}:ch{index}"],
                sensor_world_position_m(NODE_ORIGINS_M[PINNED_NODE_ID], yaw, offset),
                atol=1e-3,
            )

    await _replayed(tmp_path, bundle, inspect)


@pytest.mark.parametrize(("ingest_path", "local_only"), [("rust_sidecar", True), ("python", False)])
async def test_a_node_the_sidecar_kept_local_stays_out_of_other_nodes_solves(
    tmp_path: Path, ingest_path: str, local_only: bool
) -> None:
    bundle = await _recorded_bundle(
        tmp_path,
        {
            GPS_NODE_ID: {
                "position_source": "fallback_static",
                "audio_processing": {"ingest_path": ingest_path, "stages": []},
            }
        },
    )

    async def inspect(fusion, _capture):
        others_solve = await fusion.registry.solve_sensor_positions(PINNED_NODE_ID)
        assert (f"{GPS_NODE_ID}:ch0" not in others_solve) is local_only

    await _replayed(tmp_path, bundle, inspect)


async def _buffered_minus_recorded(tmp_path: Path, bundle, node_id: str) -> tuple[float, float]:
    """RMS of (buffered - WAV) and of the WAV."""
    recorded, sample_rate_hz = bundle.node_audio(node_id)
    node = bundle.node_manifest(node_id)
    start_ns = int(node["audio_start_time_ns"])
    end_ns = start_ns + recorded.shape[1] * 1_000_000_000 // sample_rate_hz

    async def inspect(_fusion, capture):
        buffered, _, _ = capture.extract_range(node["channel_sensor_ids"], start_ns, end_ns)
        return buffered

    buffered = await _replayed(tmp_path, bundle, inspect)
    count = min(buffered.shape[1], recorded.shape[1])
    difference = buffered[:, :count] - recorded[:, :count]
    return float(np.sqrt(np.mean(difference**2))), float(np.sqrt(np.mean(recorded**2)))


async def test_audio_with_recorded_filters_is_not_filtered_or_flipped_again(tmp_path: Path) -> None:
    bundle = await _recorded_bundle(
        tmp_path,
        {
            PINNED_NODE_ID: {
                "audio_processing": {
                    "ingest_path": "python",
                    "stages": [RECORDED_HIGHPASS],
                    "inverted_channel_indices": [1, 3],
                }
            }
        },
    )
    difference_rms, recorded_rms = await _buffered_minus_recorded(tmp_path, bundle, PINNED_NODE_ID)
    assert difference_rms < 1e-3 * recorded_rms + 2 / 32767


async def test_audio_without_recorded_filters_goes_through_the_default_chain_as_before(tmp_path: Path) -> None:
    bundle = await _recorded_bundle(tmp_path, {PINNED_NODE_ID: {"audio_processing": None}})
    difference_rms, recorded_rms = await _buffered_minus_recorded(tmp_path, bundle, PINNED_NODE_ID)
    assert difference_rms > 5e-3 * recorded_rms


def _first_decoded(bundle, node_id: str):
    uploads = bundle_node_uploads(bundle, node_id, FRAMING, node_type=NodeType.SIRITH_TETRA)
    return parse_binary_ingest_payload(uploads[0].payload)


@pytest.mark.parametrize("source", ["operator_override", "stationary_estimate", "fallback_static"])
async def test_only_a_gps_placed_node_claims_a_gps_fix_on_the_wire(tmp_path: Path, source: str) -> None:
    bundle = await _recorded_bundle(
        tmp_path,
        {
            PINNED_NODE_ID: {"position_source": source, "position_std_m": None if source == "fallback_static" else 0.4},
            GPS_NODE_ID: {
                "position_source": "reported_gps",
                "position_std_m": GPS_STD_M,
                "effective_sensor_offsets_m": EFFECTIVE_OFFSETS_M,
            },
        },
    )
    placed_otherwise = _first_decoded(bundle, PINNED_NODE_ID).node
    assert placed_otherwise.metadata["gps"]["position_source"] == "fallback_static"
    assert POSITION_FIX_METADATA_KEY not in placed_otherwise.metadata

    by_gps = _first_decoded(bundle, GPS_NODE_ID).node
    assert by_gps.metadata["gps"]["position_source"].startswith("gps")
    np.testing.assert_allclose(by_gps.sensor_offsets_m, EFFECTIVE_OFFSETS_M, atol=1e-6)
    section = by_gps.metadata[POSITION_FIX_METADATA_KEY]
    assert section["horizontal_accuracy_m"] == pytest.approx(GPS_STD_M, abs=1e-3)


async def test_a_bundle_without_a_recorded_source_is_sent_as_before(tmp_path: Path) -> None:
    bundle = load_bundle(await _build_synthetic_bundle(tmp_path))
    for node in bundle.manifest["nodes"]:
        for key in ("position_source", "position_std_m", "effective_sensor_offsets_m", "audio_processing"):
            node.pop(key, None)
    node = _first_decoded(bundle, PINNED_NODE_ID).node
    assert node.metadata["gps"]["position_source"].startswith("gps")


async def test_a_position_recorded_without_accuracy_stays_without_one(tmp_path: Path) -> None:
    """Unknown must not become exact: a solve trusts 0 m completely."""
    bundle = await _recorded_bundle(tmp_path, {GPS_NODE_ID: {"position_source": "reported_gps", "position_std_m": None}})
    assert recorded_position_fix_section(bundle.node_manifest(GPS_NODE_ID)) is None

    async def inspect(fusion, _capture):
        return await fusion.registry.node_position_std_m(GPS_NODE_ID)

    assert await _replayed(tmp_path, bundle, inspect) is None


def test_recorded_filters_win_over_a_leftover_config_entry(tmp_path) -> None:
    from minimappr.settings_store import load_overrides, save_overrides
    from minimappr.sim.replay_app_recorded_nodes import write_recorded_audio_config
    from minimappr.sim.replay_recorded_audio_processing import UNFILTERED_NODE_AUDIO_OVERRIDE

    leftover = {"stages": [{"type": "highpass", "cutoff_hz": 150.0, "order": 4}]}
    save_overrides(tmp_path / "base.yml", {"node_audio_overrides": {"recorded": leftover, "unrecorded": leftover}})
    nodes = [
        {"node_id": "recorded", "audio_processing": {"stages": [{"type": "highpass", "cutoff_hz": 300.0, "order": 4}]}},
        {"node_id": "unrecorded"},
    ]
    assert write_recorded_audio_config(nodes, base_config_path=tmp_path / "base.yml", output_path=tmp_path / "out.yml")
    # The recorded node's WAV is already filtered; a second filter would change it.
    assert load_overrides(tmp_path / "out.yml")["node_audio_overrides"] == {
        "recorded": UNFILTERED_NODE_AUDIO_OVERRIDE,
        "unrecorded": leftover,
    }
