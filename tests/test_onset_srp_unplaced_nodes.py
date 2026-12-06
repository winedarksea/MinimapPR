"""Onset-SRP solves must not use unplaced (no-fix) nodes' placeholder sensor positions.

The onset stage bypasses FusionNode._localize_candidate, so it has to route its
solve-position lookup through the same registry filter as the non-onset path.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import minimappr.core.onset_srp_localization_stage as stage_module
from minimappr.config import Settings
from minimappr.core.fusion_stage_carriers import EventCandidate
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.onset_srp_localization_stage import OnsetSrpLocalizationStage
from minimappr.core.onset_srp_types import OnsetClusteringResult
from minimappr.models import NodeSpec, NodeType, TimeQuality

NS = 1_000_000_000
SAMPLE_RATE_HZ = 16_000


async def _registry_with_unplaced_neighbour() -> NodeRegistry:
    registry = NodeRegistry()
    offsets = [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0)]
    await registry.upsert(
        NodeSpec(id="placed", node_type=NodeType.SIRITH_TETRA, position_m=(0.0, 0.0, 1.0),
                 sensor_offsets_m=offsets, capabilities=["audio"]),
        1,
    )
    await registry.upsert(
        NodeSpec(id="lost", node_type=NodeType.SIRITH_TETRA, position_m=(30.0, 0.0, 1.0),
                 sensor_offsets_m=offsets, capabilities=["audio"]),
        1,
    )
    await registry.set_node_unplaced("lost", True)
    return registry


def _fake_fusion(registry: NodeRegistry) -> SimpleNamespace:
    settings = Settings()
    return SimpleNamespace(
        settings=settings,
        registry=registry,
        buffer=SimpleNamespace(
            get_synchronized_window=_zeros_window,
        ),
        environment_provider=SimpleNamespace(
            get_conditions=lambda _p: SimpleNamespace(
                temperature_c=20.0, humidity_fraction=0.5, pressure_pa=101_325.0,
                wind_speed_mps=0.0, wind_dir_deg=0.0, metadata={},
            )
        ),
        classifier_config=SimpleNamespace(stage_timeout_seconds=30.0),
        localization_config=SimpleNamespace(
            gcc_phat_interp_factor=4,
            localization_far_field_default_range_m=50.0,
            beamformed_classification_min_sensor_count=4,
            classification_window_seconds=30.0,
        ),
        _metrics=SimpleNamespace(
            onset_clustering_window_count=0, onset_clustering_accepted_cluster_count=0,
            onset_clustering_tentative_cluster_count=0, onset_clustering_echo_cluster_count=0,
            onset_attribution_promoted_tentative_count=0,
        ),
        _record_silent_drop=lambda **_kwargs: None,
    )


async def _zeros_window(*, sensor_ids, center_time_ns, window_seconds, sample_rate_hz):
    return {sid: np.zeros(int(window_seconds * sample_rate_hz)) for sid in sensor_ids}


@pytest.mark.parametrize(
    ("source_node_id", "expected_sensor_ids"),
    [
        # Placed source: the unplaced node's placeholder sensors are dropped.
        ("placed", {"placed:ch0", "placed:ch1"}),
        # Unplaced source: it solves on its own array only.
        ("lost", {"lost:ch0", "lost:ch1"}),
    ],
)
async def test_onset_solve_excludes_unplaced_node_sensors(
    monkeypatch, source_node_id: str, expected_sensor_ids: set[str]
) -> None:
    registry = await _registry_with_unplaced_neighbour()
    fusion = _fake_fusion(registry)
    solved_sensor_ids: list[set[str]] = []
    covered_sensor_ids: list[set[str]] = []

    def record_solve(**kwargs):
        solved_sensor_ids.append(set(kwargs["sensor_positions"]))
        return OnsetClusteringResult((), 0, 0, {})

    monkeypatch.setattr(stage_module, "localize_onset_clusters", record_solve)
    stage = OnsetSrpLocalizationStage(Settings().onset_srp_clustering_config(), None, None)

    async def record_coverage(_fusion, sensor_ids, _start_ns, _end_ns):
        covered_sensor_ids.append(set(sensor_ids))
        return list(sensor_ids)

    stage._await_span = record_coverage
    candidate = EventCandidate(
        id="cand", source_node_id=source_node_id, event_time_ns=1_000 * NS, sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="audio", time_quality=TimeQuality.GPS_LOCKED, source_observation_ids=[],
    )

    await stage.localize_candidate(fusion, candidate)

    assert covered_sensor_ids == [expected_sensor_ids]
    assert solved_sensor_ids == [expected_sensor_ids]
