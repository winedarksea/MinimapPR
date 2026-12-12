"""Far-fix reporting and tracking (C7).

* One array's 3D far-field solve is ``range_asymptotic`` (bearing_only), not
  ``range_bearing_projected``; a network's unobservable range still promotes.
* ``range_lower_bound_m`` reaches the detection model and its JSON.
* A bearing fusion that lowers confidence is not hidden by ``max(branch, fused)``.
* ``association_gate_scales_with_covariance_enabled`` keeps a wide far fix on its track.
* ``localization_bearing_cone_far_field_envelope_enabled`` lets the radial std reach the envelope.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.bearing_cone_radial_envelope import covariance_with_radial_std_at_least
from minimappr.core.cartesian_tdoa import solve_cartesian_tdoa
from minimappr.core.far_field_bearing_cone import solve_spans_single_array
from minimappr.core.position_observation import TRACKER_ELIGIBLE_SPATIAL_DISPLAY_MODE
from minimappr.core.range_projection import (
    RANGE_ASYMPTOTIC,
    RANGE_BEARING_PROJECTED,
    UNOBSERVABLE_CONFIDENCE_CAP,
)
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from minimappr.core.track_associators import NearestNeighborAssociator
from minimappr.models import DetectionEvent, TrackState, spatial_display_mode_for_detection
from minimappr.storage.db import Storage
from tests.test_fusion_node import _cone_branch, _make_fusion_node

SOUND_SPEED_MPS = 343.0
SAMPLE_RATE_HZ = 48_000
INTERPOLATION_FACTOR = 4
TETRA_OFFSETS_M = (
    (-0.016238, 0.025000, -0.010205),
    (0.027063, 0.000000, -0.010205),
    (-0.016238, -0.025000, -0.010205),
    (0.005413, 0.000000, 0.030615),
)


def _tetra(node: str, origin) -> dict[str, np.ndarray]:
    return {
        f"{node}:ch{index}": np.asarray(origin, dtype=np.float64) + np.asarray(offset)
        for index, offset in enumerate(TETRA_OFFSETS_M)
    }


def _noise_free_solve(sensor_positions: dict[str, np.ndarray], source_m, sensor_node_ids=None):
    source = np.asarray(source_m, dtype=np.float64)
    sensor_ids = sorted(sensor_positions)
    measurements = [
        PairTdoaMeasurement(
            sensor_a=a,
            sensor_b=b,
            tdoa_seconds=(np.linalg.norm(source - sensor_positions[a]) - np.linalg.norm(source - sensor_positions[b]))
            / SOUND_SPEED_MPS,
            correlation_peak=0.9,
            weight=1.0,
        )
        for a, b in itertools.combinations(sensor_ids, 2)
    ]
    reference = sensor_ids[0]
    return solve_cartesian_tdoa(
        sensor_positions=sensor_positions,
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
        reference_sensor=reference,
        reference_tdoa_s=solve_reference_tdoas(measurements=measurements, sensor_ids=sensor_ids, reference_sensor=reference),
        sensor_node_ids=sensor_node_ids,
    )


def test_single_array_far_field_is_bearing_only_with_cone_covariance() -> None:
    sensors = _tetra("t", (0.0, 0.0, 1.5))
    source = np.array([400.0, 100.0, 30.0])
    for node_ids in (None, {sensor_id: "t" for sensor_id in sensors}):
        solve = _noise_free_solve(sensors, source, node_ids)
        assert solve.range_projection_mode == RANGE_ASYMPTOTIC
        assert solve.confidence <= UNOBSERVABLE_CONFIDENCE_CAP
        centroid = np.mean(np.vstack(list(sensors.values())), axis=0)
        ray = (solve.position_m - centroid) / np.linalg.norm(solve.position_m - centroid)
        truth = (source - centroid) / np.linalg.norm(source - centroid)
        assert float(ray @ truth) > np.cos(np.radians(2.0))
        radial_variance = float(ray @ solve.covariance_m2 @ ray)
        lateral_variance = (float(np.trace(solve.covariance_m2)) - radial_variance) / 2.0
        # The cone survives the demotion: the bearing is still well observed.
        assert radial_variance > 100.0 * lateral_variance
        assert radial_variance >= 200.0**2 * 0.99
    feature_summary = {"localization_range_projection_mode": solve.range_projection_mode}
    mode = spatial_display_mode_for_detection(reporting_modality="localized", feature_summary=feature_summary)
    assert mode == "bearing_only"
    assert mode != TRACKER_ELIGIBLE_SPATIAL_DISPLAY_MODE


def test_membership_decides_single_array() -> None:
    assert solve_spans_single_array(["a:ch0", "a:ch1"], None)
    assert solve_spans_single_array(["a:ch0", "a:ch1"], {"a:ch0": "a", "a:ch1": "a"})
    assert not solve_spans_single_array(["a:ch0", "b:ch0"], {"a:ch0": "a", "b:ch0": "b"})
    # A sensor missing from the map is its own node.
    assert not solve_spans_single_array(["a:ch0", "x"], {"a:ch0": "a"})


def test_network_unobservable_range_still_promotes() -> None:
    # Two tetras 10 m apart hear a 3 km source: range is unobservable, the bearing is not.
    sensors = dict(_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (10.0, 3.0, 1.5)))
    source = np.array([900.0, 3000.0, 20.0])
    as_network = _noise_free_solve(sensors, source, {sensor_id: sensor_id.split(":")[0] for sensor_id in sensors})
    as_one_array = _noise_free_solve(sensors, source, None)
    assert as_network.range_projection_mode == RANGE_BEARING_PROJECTED
    assert as_one_array.range_projection_mode == RANGE_ASYMPTOTIC
    np.testing.assert_allclose(as_network.position_m, as_one_array.position_m)
    np.testing.assert_allclose(as_network.covariance_m2, as_one_array.covariance_m2)


def _detection(feature_summary: dict) -> DetectionEvent:
    return DetectionEvent(
        id="d1",
        timestamp_ns=1,
        position_m=(0.0, 0.0, 0.0),
        confidence=0.5,
        gdop=1.0,
        label="bird",
        label_confidence=0.5,
        reference_sensor="a:ch0",
        feature_summary=feature_summary,
    )


def test_range_lower_bound_reaches_the_detection_and_its_json() -> None:
    detection = _detection({"localization_range_lower_bound_m": 412.5})
    assert detection.range_lower_bound_m == pytest.approx(412.5)
    payload = detection.model_dump(mode="json")
    assert payload["range_lower_bound_m"] == pytest.approx(412.5)
    assert DetectionEvent.model_validate(payload).range_lower_bound_m == pytest.approx(412.5)
    for absent in ({}, {"localization_range_lower_bound_m": None}, {"localization_range_lower_bound_m": -1.0},
                   {"localization_range_lower_bound_m": True}, {"localization_range_lower_bound_m": float("nan")}):
        assert _detection(absent).range_lower_bound_m is None


def _fusion_settings(tmp_path, **overrides) -> Settings:
    settings = Settings(
        db_path=tmp_path / "c7.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        multi_node_bearing_fusion_enabled=True,
        **overrides,
    )
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    return settings


@pytest.mark.asyncio
async def test_fusion_that_lowers_confidence_is_not_hidden_by_the_branch_value(tmp_path) -> None:
    settings = _fusion_settings(tmp_path)
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = _make_fusion_node(settings, storage)
    ca, cb = np.array([0.0, 0.0, 0.0]), np.array([30.0, 0.0, 0.0])
    event_ns = 1_739_950_000_000_000_000
    # Two confident cones (0.9) on skew rays 8 m apart vertically at 200 m:
    # the fused confidence is noisy-OR x exp(-mean z^2 / 2) ~ 0.6, under 0.9.
    await fusion._maybe_fuse_multi_node_bearing(
        _cone_branch(np.array([15.0, 200.0, 0.0]), ca, lateral_std_m=4.0, confidence=0.9),
        node_id="node-a", contributing_centroid_m=ca, event_time_ns=event_ns, sound_speed_mps=343.0,
    )
    fused = await fusion._maybe_fuse_multi_node_bearing(
        _cone_branch(np.array([15.0, 200.0, 8.0]), cb, lateral_std_m=4.0, confidence=0.9),
        node_id="node-b", contributing_centroid_m=cb, event_time_ns=event_ns + 100_000_000, sound_speed_mps=343.0,
    )
    assert fused.localization_method == "multi_node_bearing_triangulation"
    assert fused.localization_confidence < 0.9
    await storage.close()


@pytest.mark.asyncio
async def test_single_array_asymptotic_cone_is_eligible_for_bearing_fusion(tmp_path) -> None:
    settings = _fusion_settings(tmp_path)
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = _make_fusion_node(settings, storage)
    source = np.array([15.0, 200.0, 0.0])
    ca, cb = np.array([0.0, 0.0, 0.0]), np.array([30.0, 0.0, 0.0])
    event_ns = 1_739_950_000_000_000_000
    for node_id, centroid, offset_ns in (("node-a", ca, 0), ("node-b", cb, 100_000_000)):
        cone = _cone_branch(source, centroid, confidence=UNOBSERVABLE_CONFIDENCE_CAP)
        cone.localization_range_projection_mode = RANGE_ASYMPTOTIC
        branch = await fusion._maybe_fuse_multi_node_bearing(
            cone, node_id=node_id, contributing_centroid_m=centroid,
            event_time_ns=event_ns + offset_ns, sound_speed_mps=343.0,
        )
    assert branch.localization_method == "multi_node_bearing_triangulation"
    assert float(np.linalg.norm(np.asarray(branch.localization_position_m) - source)) / 200.0 < 0.15
    # Fusion cannot lift capped cones past what their agreement earns: noisy-OR of
    # two 0.20 cones is 0.36 (reaching 0.95 would take ~14 agreeing arrays).
    two_cone_ceiling = 1.0 - (1.0 - UNOBSERVABLE_CONFIDENCE_CAP) ** 2
    assert UNOBSERVABLE_CONFIDENCE_CAP < branch.localization_confidence <= two_cone_ceiling + 1e-9
    await storage.close()


@pytest.mark.asyncio
async def test_disagreeing_asymptotic_cones_fuse_below_agreeing_ones(tmp_path) -> None:
    """Fused confidence of bearing-only cones tracks their geometric agreement."""
    ca, cb = np.array([0.0, 0.0, 0.0]), np.array([30.0, 0.0, 0.0])
    event_ns = 1_739_950_000_000_000_000
    confidences = {}
    for label, z_offset_m in (("agree", 0.0), ("skew", 8.0)):
        settings = _fusion_settings(tmp_path / label)
        storage = Storage(settings.db_path)
        await storage.initialize()
        fusion = _make_fusion_node(settings, storage)
        branch = None
        for node_id, centroid, target, offset_ns in (
            ("node-a", ca, np.array([15.0, 200.0, 0.0]), 0),
            ("node-b", cb, np.array([15.0, 200.0, z_offset_m]), 100_000_000),
        ):
            cone = _cone_branch(target, centroid, confidence=UNOBSERVABLE_CONFIDENCE_CAP)
            cone.localization_range_projection_mode = RANGE_ASYMPTOTIC
            branch = await fusion._maybe_fuse_multi_node_bearing(
                cone, node_id=node_id, contributing_centroid_m=centroid,
                event_time_ns=event_ns + offset_ns, sound_speed_mps=343.0,
            )
        await storage.close()
        assert branch.localization_method == "multi_node_bearing_triangulation"
        confidences[label] = branch.localization_confidence
    assert confidences["skew"] < confidences["agree"]


def _track(position, variance_m2: float) -> TrackState:
    return TrackState(
        id="track-1",
        first_seen_ns=0,
        last_seen_ns=0,
        position_m=tuple(position),
        position_covariance_m2=(np.eye(3) * variance_m2).tolist(),
        confidence=0.5,
    )


def _far_fix_covariance(radial_axis, *, radial_std_m: float, lateral_std_m: float) -> list[list[float]]:
    axis = np.asarray(radial_axis, dtype=np.float64) / np.linalg.norm(radial_axis)
    return (lateral_std_m**2 * (np.eye(3) - np.outer(axis, axis)) + radial_std_m**2 * np.outer(axis, axis)).tolist()


def test_wide_far_fix_associates_only_with_covariance_scaled_gate() -> None:
    track = _track((1000.0, 0.0, 0.0), 25.0)
    covariance = _far_fix_covariance((1.0, 0.0, 0.0), radial_std_m=400.0, lateral_std_m=5.0)
    along_ray = (1300.0, 0.0, 0.0)
    across_ray = (1000.0, 60.0, 0.0)
    fixed = NearestNeighborAssociator(8.0, max_gate_m=32.0)
    scaled = NearestNeighborAssociator(8.0, max_gate_m=32.0, gate_scales_with_covariance=True)
    # Default: the 32 m physical cut fragments a fix 300 m along its own 400 m-sigma ray.
    assert fixed.associate(1, along_ray, [track], covariance) is None
    assert scaled.associate(1, along_ray, [track], covariance) == "track-1"
    # A miss across the narrow axis is still rejected by the chi-squared test.
    assert scaled.associate(1, across_ray, [track], covariance) is None


def test_settings_flags_reach_the_associator_and_default_off() -> None:
    from minimappr.core.tracking import TrackManager

    assert Settings().association_gate_scales_with_covariance_enabled is False
    assert Settings().localization_bearing_cone_far_field_envelope_enabled is False
    manager = TrackManager(Settings(association_gate_scales_with_covariance_enabled=True))
    assert manager._associator._gate_scales_with_covariance is True


def test_radial_std_widened_to_envelope_only_along_the_ray() -> None:
    centroid = np.zeros(3)
    position = np.array([50.0, 0.0, 0.0])
    cone = _far_fix_covariance((1.0, 0.0, 0.0), radial_std_m=200.0, lateral_std_m=2.0)
    widened = np.asarray(
        covariance_with_radial_std_at_least(cone, position_m=position, centroid_m=centroid, radial_std_m=5000.0)
    )
    assert widened[0, 0] == pytest.approx(5000.0**2)
    assert widened[1, 1] == pytest.approx(4.0)
    assert widened[2, 2] == pytest.approx(4.0)
    # Never narrows, and a fix on the centroid has no ray to widen.
    assert covariance_with_radial_std_at_least(cone, position_m=position, centroid_m=centroid, radial_std_m=10.0) == cone
    assert covariance_with_radial_std_at_least(cone, position_m=centroid, centroid_m=centroid, radial_std_m=5000.0) == cone


@pytest.mark.asyncio
async def test_envelope_flag_widens_unobservable_fix_at_the_covariance_seam(tmp_path) -> None:
    cone = _far_fix_covariance((1.0, 0.0, 0.0), radial_std_m=200.0, lateral_std_m=2.0)
    radial_stds = {}
    for enabled in (False, True):
        settings = _fusion_settings(
            tmp_path / str(enabled),
            localization_bearing_cone_far_field_envelope_enabled=enabled,
            localization_far_field_max_range_m=2000.0,
            localization_max_position_std_m=5000.0,
        )
        storage = Storage(settings.db_path)
        await storage.initialize()
        fusion = _make_fusion_node(settings, storage)
        clamped = fusion._clamp_localization_covariance(
            cone,
            position_m=(50.0, 0.0, 0.0),
            contributing_centroid_m=np.zeros(3),
            capability_tier="full_3d",
            range_projection_mode=RANGE_ASYMPTOTIC,
        )
        radial_stds[enabled] = float(np.sqrt(np.asarray(clamped)[0, 0]))
        await storage.close()
    assert radial_stds[False] == pytest.approx(200.0, rel=1e-6)
    assert radial_stds[True] == pytest.approx(2000.0, rel=1e-6)


@pytest.mark.parametrize(
    ("spans_single_array", "expected_mode", "expected_confidence"),
    [(True, RANGE_ASYMPTOTIC, UNOBSERVABLE_CONFIDENCE_CAP), (False, RANGE_BEARING_PROJECTED, 0.9)],
)
def test_onset_seed_fallback_follows_far_field_bearing_mode(spans_single_array, expected_mode, expected_confidence):
    """The onset refinement's seed-only fallback obeys the single-array demotion."""
    from minimappr.core.onset_cluster_refinement import _seed_only_result
    from minimappr.core.onset_srp_types import FramePeak, OnsetCluster

    direction = np.array([0.6, 0.8, 0.0])
    peak = FramePeak(
        frame_index=0, position_m=direction * 50.0, direction=direction, range_m=50.0,
        value=0.9, weight=1.0, is_frame_primary=True,
    )
    result = _seed_only_result(
        direction * 50.0, OnsetCluster(peaks=[peak]), np.zeros(3), True, spans_single_array, "a:ch0", 0.01
    )
    assert result.range_projection_mode == expected_mode
    assert result.confidence == pytest.approx(expected_confidence)
    assert result.range_observability == pytest.approx(0.05)
    refined = _seed_only_result(direction * 50.0, OnsetCluster(peaks=[peak]), np.zeros(3), False, True, "a:ch0", 0.01)
    assert refined.range_projection_mode == "range_refined"
    assert refined.range_observability is None


@pytest.mark.parametrize(("wire_value", "expected"), [(1234.5, 1234.5), (None, None), (-3.0, None)])
def test_sidecar_range_lower_bound_reaches_detection_features(wire_value, expected):
    """Sidecar onset-cluster manifest -> render request -> stored feature."""
    from types import SimpleNamespace

    from minimappr.api.rust_dsp_manifests import sidecar_localization_request_fields
    from minimappr.core.localized_render_handoff_solve_features import rust_render_features
    from minimappr.models import RANGE_LOWER_BOUND_FEATURE_KEY

    payload = {"position_m": [1.0, 2.0, 3.0], "confidence": 0.5, "resolved_algorithm": "onset_cluster"}
    if wire_value is not None:
        payload["range_lower_bound_m"] = wire_value
    fields = sidecar_localization_request_fields(payload)
    assert fields["localization_range_lower_bound_m"] == expected
    request = SimpleNamespace(
        manifest_id="m-1", render_kind=None, render_start_ns=None, render_end_ns=None, fallback_reason=None,
        localization_range_lower_bound_m=fields["localization_range_lower_bound_m"],
    )
    gating = SimpleNamespace(rejected_out_of_range=False, rejected_low_quality_reason=None)
    features = rust_render_features(request, gating, SimpleNamespace(rejected_reason=None))
    assert features.get(RANGE_LOWER_BOUND_FEATURE_KEY) == expected


def test_render_resolve_from_rust_tdoas_keeps_network_membership():
    """Default render re-solve (python_cartesian): two tetras 0.3 m apart, 400 m source.

    With the provenance membership the far fix is the network's bearing_projected
    point; without it the same solve reads as one array (bearing_only)."""
    from minimappr.core.rust_tdoa_solve import solve_localization_from_rust_tdoas

    positions = {**_tetra("a", (0.0, 0.0, 1.0)), **_tetra("b", (0.3, 0.0, 1.0))}
    ordered = sorted(positions)
    source = np.array([240.0, 320.0, 5.0])
    pair_tdoas = [
        {
            "ch_a": index_a,
            "ch_b": index_b,
            "lag_seconds": float(
                (np.linalg.norm(source - positions[ordered[index_b]]) - np.linalg.norm(source - positions[ordered[index_a]]))
                / SOUND_SPEED_MPS
            ),
            "confidence": 0.9,
        }
        for index_a, index_b in itertools.combinations(range(len(ordered)), 2)
    ]
    common = dict(
        sensor_positions=positions, ordered_sensor_ids=ordered, pair_tdoas=pair_tdoas, steering_direction=None,
        sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ, interpolation_factor=INTERPOLATION_FACTOR,
        far_field_default_range_m=50.0,
    )
    network = solve_localization_from_rust_tdoas(
        **common, sensor_node_ids={sensor_id: sensor_id.split(":")[0] for sensor_id in ordered}
    )
    lone = solve_localization_from_rust_tdoas(**common)
    assert network is not None and lone is not None
    assert lone.range_projection_mode == RANGE_ASYMPTOTIC
    assert lone.confidence <= UNOBSERVABLE_CONFIDENCE_CAP
    assert network.range_projection_mode == RANGE_BEARING_PROJECTED
    assert network.confidence > UNOBSERVABLE_CONFIDENCE_CAP


def test_snapshot_resolver_passes_provenance_membership(monkeypatch):
    from minimappr.core import localized_handoff_solution
    from tests.test_localized_handoff_geometry_and_solve import (
        ARRIVAL_ORDERS,
        SITE_FRAME_ID,
        SOURCE_POSITION_M,
        _request,
        _resolve,
        _solution_host,
    )
    from tests.localization_solve_manifest_fixtures import (
        mixed_cluster_solve_localization_payload,
        planar_node_payload,
    )

    reporter = planar_node_payload()
    localization = mixed_cluster_solve_localization_payload(
        arrival_order=ARRIVAL_ORDERS["planar_first"], source_position_m=SOURCE_POSITION_M, frame_id=SITE_FRAME_ID,
        reporting_node_id=reporter["id"], sidecar_position_m=(0.0, 0.0, 0.0),
    )
    request = _request(localization, reporter_payload=reporter)
    captured = {}

    def _capture(host, payload, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(localized_handoff_solution, "python_cartesian_estimate_from_rust_tdoas", _capture)
    localized_handoff_solution.SnapshotGeometrySolutionResolver(_solution_host("python_cartesian")).resolve_handoff_solution(
        payload=request, geometry=_resolve(request), reporting_modality="localized"
    )
    expected = {sensor.sensor_id: sensor.node_id for sensor in request.localization_solve.provenance.sensors}
    assert captured["sensor_node_ids"] == expected
    assert len(set(expected.values())) == 2
