"""Three-point-node scenes and scoring for the height-constrained solve.

The review doc's cases (TODO.md "3-node point networks"): a surveyed speaker
on a known plane, a bird above that plane, collinear nodes, a biased clock and
a source outside the triangle. Each trial draws node survey errors, node clock
offsets and correlation noise, synthesizes the pair TDOAs the sidecar would
publish, and scores what each localizer claims:

- ``range_claims``: a placed fix (``range_refined``);
- ``covered``: a range claim whose 95 % horizontal ellipse holds the truth;
- ``false_range_claims``: a range claim whose truth lies outside its 99 %
  horizontal ellipse (an over-confident placement);
- ``false_height_claims``: a result that presents its height as measured (no
  published height assumption) while the truth lies beyond 3 sigma of it;
- ``bearing_correct``: any directed result within the tier tolerance of the
  true azimuth from the node centroid;
- ``false_bearing_claims``: a bearing-only result outside that tolerance.

"Before" is today's 3-sensor Python solve (``solve_planar_tdoa`` at the mean
node height, as ``FusionNode``'s 2d tier calls ``localize_2d``); the Rust
handoff path produced nothing at all for three point nodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from minimappr.core.height_constrained_horizontal_geometry import HeightConstrainedSolverConfig
from minimappr.core.height_constrained_localization import HeightConstrainedSolveRequest
from minimappr.core.pair_timing_uncertainty import inverse_variance_pair_weight
from minimappr.core.planar_tdoa_solve import PlanarTdoaMeasurements, PlanarTdoaSolveError, solve_planar_tdoa
from minimappr.core.range_projection import RANGE_REFINED
from minimappr.core.rust_tdoa_solve import solve_height_constrained_from_rust_tdoas
from minimappr.models import LocalizationResult

SOUND_SPEED_MPS = 343.0
SAMPLE_RATE_HZ = 48_000
INTERPOLATION_FACTOR = 4
PAIR_CONFIDENCE = 0.6
COVERAGE_CHI2_95 = 5.991
OVERCONFIDENT_CHI2_99 = 9.210
VERTICAL_SIGMA_MULTIPLIER = 3.0
BEARING_CORRECT_MAX_ERROR_DEG = 10.0
SENSOR_IDS = ("node-a:0", "node-b:0", "node-c:0")
NODE_IDS = ("node-a", "node-b", "node-c")
TRIANGLE_NODES_M = ((0.0, 0.0, 1.5), (100.0, 0.0, 1.0), (40.0, 85.0, 2.0))


@dataclass(frozen=True)
class PointNodeScene:
    name: str
    nodes_m: tuple[tuple[float, float, float], ...]
    source_m: tuple[float, float, float]
    source_z_band_m: tuple[float, float]
    position_std_m: float = 0.3
    declared_clock_std_s: float = 2.0e-5
    # Actual offset of each node's clock beyond the declared random draw.
    clock_bias_s: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class SceneScore:
    trials: int = 0
    range_claims: int = 0
    covered: int = 0
    false_range_claims: int = 0
    false_height_claims: int = 0
    bearing_claims: int = 0
    bearing_correct: int = 0
    false_bearing_claims: int = 0
    horizontal_errors_m: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        return {
            "trials": self.trials,
            "range_claim_rate": self.range_claims / self.trials,
            "horizontal_coverage": self.covered / self.trials,
            "coverage_among_claims": self.covered / self.range_claims if self.range_claims else float("nan"),
            "false_range_claim_rate": self.false_range_claims / self.trials,
            "false_height_claim_rate": self.false_height_claims / self.trials,
            "bearing_claim_rate": self.bearing_claims / self.trials,
            "bearing_correct_rate": self.bearing_correct / self.trials,
            "false_bearing_claim_rate": self.false_bearing_claims / self.trials,
            "median_claim_error_m": float(np.median(self.horizontal_errors_m)) if self.horizontal_errors_m else float("nan"),
        }


SCENES: tuple[PointNodeScene, ...] = (
    PointNodeScene("speaker_on_known_plane", TRIANGLE_NODES_M, (45.0, 30.0, 1.2), (1.2, 1.2)),
    PointNodeScene("bird_inside_band", TRIANGLE_NODES_M, (55.0, 35.0, 7.0), (0.0, 10.0)),
    PointNodeScene("bird_above_speaker_plane", TRIANGLE_NODES_M, (45.0, 30.0, 18.0), (1.2, 1.2)),
    PointNodeScene("bird_above_plane_outside", TRIANGLE_NODES_M, (180.0, 120.0, 25.0), (0.0, 3.0)),
    PointNodeScene("collinear_nodes", ((0.0, 0.0, 1.5), (60.0, 0.5, 1.2), (130.0, -0.5, 1.8)), (55.0, 40.0, 2.0), (0.0, 5.0)),
    PointNodeScene(
        "biased_clock_declared", TRIANGLE_NODES_M, (45.0, 30.0, 2.0), (0.0, 5.0),
        declared_clock_std_s=2.0e-3, clock_bias_s=(0.0, 0.0, 4.0e-3),
    ),
    PointNodeScene(
        "biased_clock_undeclared", TRIANGLE_NODES_M, (45.0, 30.0, 2.0), (0.0, 5.0),
        declared_clock_std_s=2.0e-5, clock_bias_s=(0.0, 0.0, 4.0e-3),
    ),
    PointNodeScene("outside_triangle_near", TRIANGLE_NODES_M, (230.0, 140.0, 3.0), (0.0, 10.0)),
    PointNodeScene("outside_triangle_far", TRIANGLE_NODES_M, (1400.0, 900.0, 3.0), (0.0, 10.0)),
)


def solver_config(scene: PointNodeScene) -> HeightConstrainedSolverConfig:
    return HeightConstrainedSolverConfig(
        source_z_min_m=scene.source_z_band_m[0],
        source_z_max_m=scene.source_z_band_m[1],
        max_radial_std_fraction=0.25,
        max_bearing_std_rad=math.radians(10.0),
        max_range_m=5000.0,
        bearing_projection_range_m=50.0,
    )


@dataclass(frozen=True)
class TrialInputs:
    surveyed_positions_m: dict[str, np.ndarray]
    pair_tdoas: list[dict]


def draw_trial(scene: PointNodeScene, rng: np.random.Generator) -> TrialInputs:
    true_m = np.asarray(scene.nodes_m, dtype=np.float64)
    surveyed_m = true_m + rng.normal(0.0, scene.position_std_m, true_m.shape)
    clock_offset_s = np.asarray(scene.clock_bias_s) + rng.normal(0.0, scene.declared_clock_std_s, 3)
    arrival_s = np.linalg.norm(np.asarray(scene.source_m) - true_m, axis=1) / SOUND_SPEED_MPS + clock_offset_s
    reference_std_s = 1.0 / (SAMPLE_RATE_HZ * INTERPOLATION_FACTOR)
    measurement_std_s = reference_std_s / math.sqrt(PAIR_CONFIDENCE)
    pair_tdoas = [
        {
            "ch_a": a,
            "ch_b": b,
            "lag_seconds": float(arrival_s[a] - arrival_s[b] + rng.normal(0.0, measurement_std_s)),
            "confidence": PAIR_CONFIDENCE,
            "timing_uncertainty_seconds": math.hypot(scene.declared_clock_std_s, scene.declared_clock_std_s),
        }
        for a, b in ((0, 1), (0, 2), (1, 2))
    ]
    return TrialInputs({sensor_id: surveyed_m[index] for index, sensor_id in enumerate(SENSOR_IDS)}, pair_tdoas)


def height_constrained_result(scene: PointNodeScene, trial: TrialInputs) -> LocalizationResult | None:
    result, _outcome = solve_height_constrained_from_rust_tdoas(
        sensor_positions=trial.surveyed_positions_m,
        ordered_sensor_ids=list(SENSOR_IDS),
        pair_tdoas=trial.pair_tdoas,
        request=HeightConstrainedSolveRequest(
            config=solver_config(scene),
            sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
            sensor_position_std_m={sensor_id: scene.position_std_m for sensor_id in SENSOR_IDS},
            sensor_clock_offset_std_s={sensor_id: scene.declared_clock_std_s for sensor_id in SENSOR_IDS},
        ),
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
    )
    return result


def legacy_planar_result(scene: PointNodeScene, trial: TrialInputs) -> LocalizationResult | None:
    """Today's 3-sensor Python solve: mean node height, reference = sensor 0."""
    reference_std_s = 1.0 / (SAMPLE_RATE_HZ * INTERPOLATION_FACTOR)
    measurements = PlanarTdoaMeasurements(reference_sensor=SENSOR_IDS[0])
    for pair in trial.pair_tdoas:
        if pair["ch_a"] != 0:
            continue
        sensor_id = SENSOR_IDS[pair["ch_b"]]
        measurements.tdoa_seconds[sensor_id] = -pair["lag_seconds"]
        measurements.pair_timing_uncertainty_seconds[sensor_id] = pair["timing_uncertainty_seconds"]
        measurements.pair_weights[sensor_id] = math.sqrt(
            inverse_variance_pair_weight(
                measurement_quality=1.0,
                timing_uncertainty_seconds=pair["timing_uncertainty_seconds"],
                reference_time_std_seconds=reference_std_s,
            )
        )
        measurements.pair_qualities.append(pair["confidence"])
    mean_z_m = float(np.mean([position[2] for position in trial.surveyed_positions_m.values()]))
    try:
        return solve_planar_tdoa(
            sensor_positions=trial.surveyed_positions_m,
            sensor_ids=list(SENSOR_IDS),
            measurements=measurements,
            sound_speed_mps=SOUND_SPEED_MPS,
            sample_rate_hz=SAMPLE_RATE_HZ,
            interpolation_factor=INTERPOLATION_FACTOR,
            fixed_z_m=mean_z_m,
        )
    except PlanarTdoaSolveError:
        return None


def score_result(scene: PointNodeScene, result: LocalizationResult | None, score: SceneScore) -> None:
    score.trials += 1
    if result is None:
        return
    truth_m = np.asarray(scene.source_m)
    centroid_xy_m = np.mean(np.asarray(scene.nodes_m)[:, :2], axis=0)
    position_m = np.asarray(result.position_m)
    covariance = np.asarray(result.position_covariance_m2) if result.position_covariance_m2 is not None else None
    true_azimuth = math.atan2(*(truth_m[:2] - centroid_xy_m)[::-1])
    estimate_azimuth = math.atan2(*(position_m[:2] - centroid_xy_m)[::-1])
    azimuth_error_deg = math.degrees(abs(math.atan2(math.sin(true_azimuth - estimate_azimuth), math.cos(true_azimuth - estimate_azimuth))))
    if azimuth_error_deg <= BEARING_CORRECT_MAX_ERROR_DEG:
        score.bearing_correct += 1
    if result.height_assumption is None and covariance is not None:
        vertical_std_m = math.sqrt(max(covariance[2, 2], 0.0))
        if abs(truth_m[2] - position_m[2]) > VERTICAL_SIGMA_MULTIPLIER * vertical_std_m:
            score.false_height_claims += 1
    if result.range_projection_mode != RANGE_REFINED:
        score.bearing_claims += 1
        if azimuth_error_deg > BEARING_CORRECT_MAX_ERROR_DEG:
            score.false_bearing_claims += 1
        return
    score.range_claims += 1
    offset_m = truth_m[:2] - position_m[:2]
    score.horizontal_errors_m.append(float(np.hypot(*offset_m)))
    if covariance is None:
        score.false_range_claims += 1
        return
    try:
        mahalanobis_squared = float(offset_m @ np.linalg.solve(covariance[:2, :2], offset_m))
    except np.linalg.LinAlgError:
        mahalanobis_squared = math.inf
    if mahalanobis_squared <= COVERAGE_CHI2_95:
        score.covered += 1
    if mahalanobis_squared > OVERCONFIDENT_CHI2_99:
        score.false_range_claims += 1


def score_scene(scene: PointNodeScene, trial_count: int, seed: int) -> dict[str, SceneScore]:
    rng = np.random.default_rng(seed)
    scores = {"height_constrained": SceneScore(), "legacy_planar": SceneScore(), "rust_handoff_before": SceneScore()}
    for _trial in range(trial_count):
        trial = draw_trial(scene, rng)
        score_result(scene, height_constrained_result(scene, trial), scores["height_constrained"])
        score_result(scene, legacy_planar_result(scene, trial), scores["legacy_planar"])
        # The sidecar degraded every 3-channel solve: no position ever reached the server.
        score_result(scene, None, scores["rust_handoff_before"])
    return scores
