"""Settings' compact-array collapse guard knobs reach every solver caller.

`localization_curvature_evidence_timing_floor_seconds` and
`localization_compact_array_minimum_near_field_range_apertures` must reach the
SRP/MUSIC/ESPRIT localizers, onset-cluster refinement and the Rust sidecar
(spawn env), not only the GCC engine and the Rust-TDOA re-solve.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import advanced_localization, cartesian_tdoa, onset_cluster_refinement
from minimappr.core.far_field_model_selection import (
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
    CompactArrayGuardSettings,
)
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.offline_multi_source_localization import OfflineMultiSourceLocalizationConfig
from minimappr.core.tdoa_measurements import PairTdoaMeasurement
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment
from minimappr.sim.geometry import regular_tetrahedron_offsets_m

CUSTOM_GUARD = CompactArrayGuardSettings(
    curvature_evidence_timing_floor_seconds=33e-6,
    minimum_near_field_range_apertures=4.5,
)


def _custom_settings() -> Settings:
    return dataclasses.replace(
        Settings(),
        localization_curvature_evidence_timing_floor_seconds=CUSTOM_GUARD.curvature_evidence_timing_floor_seconds,
        localization_compact_array_minimum_near_field_range_apertures=CUSTOM_GUARD.minimum_near_field_range_apertures,
    )


class _CapturedSolve(Exception):
    pass


def _capturing_solver(captured: dict):
    def solve(**kwargs):
        captured.update(kwargs)
        raise _CapturedSolve

    return solve


def test_defaults_are_the_settings_defaults() -> None:
    settings = Settings()
    assert CompactArrayGuardSettings() == CompactArrayGuardSettings.from_config(settings)
    assert CompactArrayGuardSettings() == CompactArrayGuardSettings(
        DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS, DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    )
    assert OfflineMultiSourceLocalizationConfig().compact_array_guard == CompactArrayGuardSettings()


def test_settings_reach_every_cartesian_localizer() -> None:
    dispatcher = build_localizer_from_settings(_custom_settings())
    gcc = dispatcher.algorithms["gcc_phat"]
    assert gcc.curvature_evidence_timing_floor_seconds == CUSTOM_GUARD.curvature_evidence_timing_floor_seconds
    assert gcc.compact_array_minimum_near_field_range_apertures == CUSTOM_GUARD.minimum_near_field_range_apertures
    for name in ("srp_phat", "music", "esprit"):
        assert dispatcher.algorithms[name].compact_array_guard == CUSTOM_GUARD, name


def test_srp_localizer_passes_its_guard_to_the_solver(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(cartesian_tdoa, "solve_cartesian_tdoa", _capturing_solver(captured))
    rng = np.random.default_rng(1)
    positions = {f"t:ch{index}": np.asarray(offset) for index, offset in enumerate(regular_tetrahedron_offsets_m(0.05))}
    signal = rng.normal(0.0, 0.3, size=4800)
    windows = {sensor_id: np.roll(signal, index) for index, sensor_id in enumerate(sorted(positions))}
    localizer = advanced_localization.SRPPhatLocalizer(compact_array_guard=CUSTOM_GUARD)
    with pytest.raises(_CapturedSolve):
        localizer.localize(positions, windows, 48_000, 20.0, 0.5)
    assert captured["curvature_evidence_timing_floor_seconds"] == CUSTOM_GUARD.curvature_evidence_timing_floor_seconds
    assert captured["minimum_near_field_range_apertures"] == CUSTOM_GUARD.minimum_near_field_range_apertures


def test_onset_cluster_refinement_passes_its_guard_to_the_solver(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(onset_cluster_refinement, "solve_cartesian_tdoa", _capturing_solver(captured))
    with pytest.raises(_CapturedSolve):
        onset_cluster_refinement._refine_bearing_with_cartesian_solver(
            measurements=[PairTdoaMeasurement(sensor_a="a", sensor_b="b", tdoa_seconds=0.0, correlation_peak=0.5, weight=1.0)],
            involved=["a", "b"],
            sensor_positions={"a": np.zeros(3), "b": np.asarray([0.05, 0.0, 0.0])},
            centroid_m=np.zeros(3),
            reference_sensor="a",
            reference_tdoa_s={"b": 0.0},
            sound_speed_mps=343.0,
            sample_rate_hz=48_000,
            interpolation_factor=4,
            far_field_default_range_m=50.0,
            compact_array_guard=CUSTOM_GUARD,
            sensor_node_ids={"a": "n", "b": "n"},
        )
    assert captured["curvature_evidence_timing_floor_seconds"] == CUSTOM_GUARD.curvature_evidence_timing_floor_seconds
    assert captured["minimum_near_field_range_apertures"] == CUSTOM_GUARD.minimum_near_field_range_apertures


def test_sidecar_spawn_env_carries_the_guard() -> None:
    environment = build_ingest_sidecar_environment(
        _custom_settings(), default_classifier_command_json_builder=lambda _settings: None
    )
    assert float(environment["MINIMAPPR_LOCALIZATION_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS"]) == 33e-6
    assert float(environment["MINIMAPPR_LOCALIZATION_COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_APERTURES"]) == 4.5
