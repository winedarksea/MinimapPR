"""Level conversion and pass rule of the source-level ladder (no rendering)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.sim.long_range_ladder_config import SOURCE_KINDS_BY_NAME, SyntheticSourceConfig
from minimappr.sim.long_range_ladder_levels_config import LevelLadderConfig
from minimappr.sim.long_range_ladder_levels_scenes import level_ladder_scenario, source_cells, source_samples
from minimappr.sim.long_range_ladder_levels_scoring import EmissionConditions, judge_emission
from minimappr.sim.long_range_ladder_published_levels import (
    LEVEL_TYPE_PEAK,
    LEVEL_TYPE_SOUNDING_RMS,
    LEVEL_TYPE_WINDOW_RMS,
    WEIGHTING_A,
    WEIGHTING_NONE,
    PublishedSourceLevel,
    a_weighted,
    sounding_rms_level_db_spl_at_1m,
)
from minimappr.sim.long_range_ladder_scenes import LadderBundle, LadderEmission
from minimappr.sim.long_range_ladder_scoring import (
    RANGE_MODE_BEARING_ONLY,
    RANGE_MODE_POSITION,
    LadderScoringConfig,
    ReplayObservations,
    SolveObservation,
    direct_observations,
)

SAMPLE_RATE_HZ = 48_000


def _level(level_type: str, **overrides) -> PublishedSourceLevel:
    fields = {
        "value_db_spl": 100.0,
        "level_type": level_type,
        "reference_distance_m": 1.0,
        "weighting": WEIGHTING_NONE,
        "citation": "test",
        "url": None,
        **overrides,
    }
    return PublishedSourceLevel(**fields)


def _sine(frequency_hz: float = 1000.0, seconds: float = 1.0) -> np.ndarray:
    return np.sin(2.0 * np.pi * frequency_hz * np.arange(int(seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ)


def test_peak_figure_of_a_sine_is_three_decibels_above_its_rms():
    level = sounding_rms_level_db_spl_at_1m(_level(LEVEL_TYPE_PEAK), _sine(), SAMPLE_RATE_HZ)
    assert level == pytest.approx(100.0 - 10.0 * math.log10(2.0), abs=0.01)


def test_reference_distance_is_moved_to_one_metre_by_spherical_spreading():
    near = sounding_rms_level_db_spl_at_1m(_level(LEVEL_TYPE_PEAK), _sine(), SAMPLE_RATE_HZ)
    far = sounding_rms_level_db_spl_at_1m(
        _level(LEVEL_TYPE_PEAK, reference_distance_m=10.0), _sine(), SAMPLE_RATE_HZ
    )
    assert far - near == pytest.approx(20.0)


def test_window_rms_figure_uses_the_loudest_window():
    # Half the clip 20 dB down: the loudest 9 ms is about 3 dB above the whole-clip RMS.
    samples = _sine()
    samples[samples.size // 2 :] *= 0.1
    level = sounding_rms_level_db_spl_at_1m(
        _level(LEVEL_TYPE_WINDOW_RMS, window_seconds=0.009), samples, SAMPLE_RATE_HZ
    )
    assert level == pytest.approx(100.0 - 10.0 * math.log10(2.0 / 1.01), abs=0.05)


def test_a_weighting_matches_the_standard_table():
    for frequency_hz, expected_db in ((100.0, -19.1), (1000.0, 0.0), (8000.0, -1.1)):
        weighted = a_weighted(_sine(frequency_hz), SAMPLE_RATE_HZ)
        middle = slice(SAMPLE_RATE_HZ // 4, 3 * SAMPLE_RATE_HZ // 4)
        gain_db = 20.0 * math.log10(np.std(weighted[middle]) / np.std(_sine(frequency_hz)[middle]))
        assert gain_db == pytest.approx(expected_db, abs=0.2)


def test_an_a_weighted_figure_needs_a_louder_unweighted_source_for_a_low_tone():
    # An RMS figure: the filter's onset transient would move a peak figure.
    a_figure = _level(LEVEL_TYPE_SOUNDING_RMS, weighting=WEIGHTING_A)
    low = sounding_rms_level_db_spl_at_1m(a_figure, _sine(100.0), SAMPLE_RATE_HZ)
    mid = sounding_rms_level_db_spl_at_1m(a_figure, _sine(1000.0), SAMPLE_RATE_HZ)
    assert low - mid == pytest.approx(19.1, abs=0.3)


def test_every_source_has_a_kind_a_clip_and_a_finite_level():
    config = LevelLadderConfig()
    for source in config.sources:
        assert source.kind_name in SOURCE_KINDS_BY_NAME
        assert source.level.citation
        samples, sample_rate_hz, _recording = source_samples(source.kind_name, config, SyntheticSourceConfig())
        assert math.isfinite(sounding_rms_level_db_spl_at_1m(source.level, samples, sample_rate_hz))


def test_loud_kinds_reach_one_kilometre_in_five_directions():
    config = LevelLadderConfig()
    for source in config.sources:
        cells = source_cells(source, config)
        if source.loud:
            assert len([azimuth for distance, azimuth in cells if distance == 1000.0]) == 5
        else:
            assert max(distance for distance, _azimuth in cells) < 1000.0
        near = {distance for distance, _azimuth in cells if distance < 1000.0}
        assert all(sum(1 for distance, _ in cells if distance == near_m) == 2 for near_m in near)
    spread = max(layout.node_triangle_side_m for layout in config.layouts)
    assert spread >= 300.0 and not config.layouts[-1].quiet_kinds
    scenario, cells = level_ladder_scenario(config.sources[0], config.layouts[-1], config, "clip.wav", 1.0, 100.0)
    starts = [source["calls"][0]["start_s"] for source in scenario["sources"]]
    assert len(cells) == len(starts)
    # Calls are far enough apart for the farthest node to hear one before the next.
    assert min(np.diff(starts)) > (1000.0 + spread) / 345.0


def _bundle() -> tuple[LadderBundle, LadderEmission]:
    emission = LadderEmission(
        event_id="event",
        kind_name="impulse",
        individual_id="impulse-100m-az0",
        distance_m=100.0,
        target_snr_db=math.nan,
        measured_snr_db=20.0,
        source_level_db_spl_at_1m=150.0,
        position_m=(100.0, 0.0, 1.5),
        emission_start_seconds=1.0,
        duration_seconds=0.03,
        arrival_start_seconds_by_node={"tetra-a": 1.3},
        nearest_node_id="tetra-a",
    )
    bundle = LadderBundle("impulse", None, {"tetra-a": (0.0, 0.0, 1.5)}, 0, 10.0, (emission,))
    return bundle, emission


def _judge(range_required: bool, position_m: tuple[float, float, float], range_mode: str):
    bundle, emission = _bundle()
    conditions = EmissionConditions({}, "", "", range_required, 25.0, 1.0, 1.0)
    solve = SolveObservation(1.35, position_m, "tetra-a", cross_node=False, range_mode=range_mode)
    return judge_emission(bundle, emission, conditions, ReplayObservations((), (solve,), (), ()), LadderScoringConfig())


def test_a_bearing_alone_passes_only_where_range_is_not_required():
    assert _judge(False, (50.0, 1.0, 1.5), RANGE_MODE_BEARING_ONLY).rule_passed
    assert not _judge(True, (100.0, 0.0, 1.5), RANGE_MODE_BEARING_ONLY).rule_passed
    assert _judge(True, (110.0, 0.0, 1.5), RANGE_MODE_POSITION).rule_passed


def test_a_wrong_position_claim_fails_where_range_is_required_and_is_counted():
    verdict = _judge(True, (50.0, 0.0, 1.5), RANGE_MODE_POSITION)
    assert not verdict.rule_passed
    assert verdict.wrong_range_claims == 1


@pytest.mark.parametrize(
    ("projection_mode", "expected"),
    [(None, RANGE_MODE_POSITION), ("range_bearing_projected", RANGE_MODE_BEARING_ONLY)],
)
def test_observations_record_whether_a_detection_claims_range(projection_mode, expected):
    detection = {
        "timestamp_ns": 0,
        "position_m": [1.0, 2.0, 3.0],
        "reporting_modality": "localized",
        "feature_summary": {"localization_range_projection_mode": projection_mode},
    }
    observations = direct_observations([], [detection], ["tetra-a"], float)
    assert [solve.range_mode for solve in observations.solves] == [expected]
