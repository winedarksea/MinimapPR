"""Sidecar backend, three point nodes: a ``localization_result`` carrying the
sidecar's height-constrained solve (``height_constrained_tdoa`` + its
``height_constraint`` record, rendered omni as ``single_point_node``) is
stored placed, with the height band as an assumption; a heard outcome (no
position) is stored at its node with the record saying why. A payload
without the record (flag off) stores exactly what it stored before.

The six-sensor mixed-cluster fixture provides the solve geometry; what is
under test is the handoff's treatment of the sidecar's payload.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.rust_dsp_manifests import load_localized_render_manifest_bundle
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.height_constrained_horizontal_geometry import HeightConstrainedSolverConfig
from minimappr.core.height_constrained_localization import (
    HEIGHT_CONSTRAINED_ALGORITHM,
    HEIGHT_CONSTRAINED_FEATURE_KEY,
    HeightConstrainedSolveRequest,
    height_constrained_feature_record,
    solve_height_constrained_localization,
)
from minimappr.core.localization import LocalizationEngine
from minimappr.core.localization_provenance import site_frame_id_for_coordinate_frame
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from tests.localization_solve_manifest_fixtures import (
    PLANAR_NODE_ID,
    POINT_NODE_ID,
    classifier_render_manifest,
    mixed_cluster_sensor_positions_m,
    mixed_cluster_solve_localization_payload,
    planar_node_payload,
)

SOURCE_POSITION_M = (44.0, 37.0, 1.5)
PACKET_TOA_NS = 1_764_000_000_016_000_000 - 3_000_000_000
TRIANGLE_M = ((0.0, 0.0, 1.5), (100.0, 0.0, 1.0), (40.0, 85.0, 2.0))


def _record(*, heard: bool) -> dict:
    """A real outcome record (shape as the sidecar's ``height_constraint``)."""
    sensor_ids = [f"n{index}:ch0" for index in range(3)]
    source_m = (45.0, 30.0, 1.5)
    arrival_s = [float(np.linalg.norm(np.subtract(source_m, node_m))) / 343.0 for node_m in TRIANGLE_M]
    if heard:
        arrival_s = [arrival_s[0], arrival_s[1] + 0.5, arrival_s[2] - 0.4]
    result, outcome = solve_height_constrained_localization(
        ordered_sensor_ids=sensor_ids,
        sensor_positions={sensor_id: np.asarray(node_m) for sensor_id, node_m in zip(sensor_ids, TRIANGLE_M)},
        pair_tdoas=[
            {"ch_a": a, "ch_b": b, "lag_seconds": arrival_s[a] - arrival_s[b], "confidence": 0.6}
            for a, b in ((0, 1), (0, 2), (1, 2))
        ],
        request=HeightConstrainedSolveRequest(
            config=HeightConstrainedSolverConfig(
                source_z_min_m=0.0, source_z_max_m=3.0, max_radial_std_fraction=0.25,
                max_bearing_std_rad=np.radians(10.0), max_range_m=5_000.0, bearing_projection_range_m=50.0,
            ),
            sensor_node_ids={sensor_id: sensor_id.split(":")[0] for sensor_id in sensor_ids},
            sensor_position_std_m=dict.fromkeys(sensor_ids, 0.05),
            sensor_clock_offset_std_s=dict.fromkeys(sensor_ids, 1.0e-6),
        ),
        sound_speed_mps=343.0,
        reference_time_std_s=1.0 / 64_000,
    )
    assert (result is None) == heard
    return height_constrained_feature_record(outcome, gdop=None if result is None else result.gdop)


async def _stored_detection(tmp_path: Path, *, record: dict | None, placed: bool) -> tuple[dict, FusionNode]:
    settings = Settings(
        db_path=tmp_path / "height_constrained_handoff.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        fusion_event_queue_size=8,
        localization_single_node_solver="rust",
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=lambda payload: asyncio.sleep(0, result=None),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await fusion.start()
    try:
        localization = mixed_cluster_solve_localization_payload(
            arrival_order=(PLANAR_NODE_ID, POINT_NODE_ID),
            source_position_m=SOURCE_POSITION_M,
            frame_id=site_frame_id_for_coordinate_frame(fusion.coordinate_frame),
            reporting_node_id=PLANAR_NODE_ID,
            solve_id="solve-height-constrained-1",
        )
        centroid = np.mean(np.asarray(list(mixed_cluster_sensor_positions_m().values())), axis=0)
        offset = np.asarray(SOURCE_POSITION_M) - centroid
        if placed:
            localization.update(
                attempted_algorithm=HEIGHT_CONSTRAINED_ALGORITHM,
                resolved_algorithm=HEIGHT_CONSTRAINED_ALGORITHM,
                position_m=list(SOURCE_POSITION_M),
                position_covariance_m2=[[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.75]],
                range_projection_mode="range_refined",
                range_observability=0.9,
                confidence=0.6,
                steering_direction=(offset / np.linalg.norm(offset)).tolist(),
            )
        else:
            localization.update(
                attempted_algorithm=HEIGHT_CONSTRAINED_ALGORITHM,
                resolved_algorithm="height_constrained_tdoa_heard",
                position_m=None,
                position_covariance_m2=None,
                confidence=0.0,
                steering_direction=None,
            )
        if record is not None:
            localization["height_constraint"] = record
        manifest = classifier_render_manifest(
            node_payload=planar_node_payload(), localization=localization, toa_ns=PACKET_TOA_NS,
            manifest_id="render-height-constrained-1",
        )
        manifest["classifier_render"]["render_kind"] = "birdnet_omni_fallback"
        manifest["classifier_render"]["fallback_reason"] = "single_point_node"
        await fusion.ingest_localized_render(load_localized_render_manifest_bundle(manifest_payload=manifest).request)
        detections = await storage.list_detections(limit=10)
        assert len(detections) == 1
        return detections[0], fusion
    finally:
        await fusion.stop()
        await storage.close()


async def test_sidecar_height_constrained_fix_is_stored_placed_with_its_assumption(tmp_path: Path) -> None:
    detection, _ = await _stored_detection(tmp_path, record=_record(heard=False), placed=True)
    assert detection["reporting_modality"] == "localized"
    assert detection["position_m"] == pytest.approx(SOURCE_POSITION_M, abs=1e-6)
    assert detection["height_assumption"] == {
        "reference": "site_frame_z", "source_z_min_m": 0.0, "source_z_max_m": 3.0, "plane_z_m": 1.5,
    }
    assert detection["horizontal_outcome"] == "horizontal_position"
    assert detection["feature_summary"][HEIGHT_CONSTRAINED_FEATURE_KEY]["reason"] == "bounded"


async def test_sidecar_heard_outcome_is_stored_at_its_node_with_the_record(tmp_path: Path) -> None:
    detection, _ = await _stored_detection(tmp_path, record=_record(heard=True), placed=False)
    assert detection["reporting_modality"] == "omni"
    assert detection["spatial_display_mode"] == "node_only"
    assert detection["horizontal_outcome"] == "heard"
    assert detection["feature_summary"][HEIGHT_CONSTRAINED_FEATURE_KEY]["reason"] == "no_near_field_solution"


async def test_flag_off_payload_stores_no_height_fields(tmp_path: Path) -> None:
    # The sidecar with the flag off: a three-channel solve degrades, no record.
    detection, _ = await _stored_detection(tmp_path, record=None, placed=False)
    assert detection["reporting_modality"] == "omni"
    assert detection["height_assumption"] is None and detection["horizontal_outcome"] is None
    assert HEIGHT_CONSTRAINED_FEATURE_KEY not in detection["feature_summary"]


def test_every_forwarded_setting_has_a_sidecar_argument() -> None:
    """The spawn env names must match the clap env names of
    ``height_constrained_solve_config.rs``, or the sidecar silently keeps its
    defaults while Python believes the flag is on."""
    from minimappr.core.height_constrained_localization_settings import sidecar_height_constrained_environment

    rust_source = (
        Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src" / "height_constrained_solve_config.rs"
    ).read_text()
    environment = sidecar_height_constrained_environment(Settings(localization_height_constrained_enabled=True))
    assert environment["MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED"] == "true"
    for variable_name in environment:
        assert f'env = "{variable_name}"' in rust_source, variable_name
