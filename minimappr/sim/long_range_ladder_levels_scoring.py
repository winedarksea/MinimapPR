"""What the source-level ladder knows about each call before the replay (per-node
SNR and clipping, and the observability oracle's verdict) and how the replay is
judged against it.

Rule for loud sounds: where the oracle says range can be resolved (its
guaranteed class), a range-claiming solve within the range tolerance; otherwise
a solve (position or bearing) within the bearing tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimappr.calibration.bundle import CalibrationBundle, load_bundle
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.localization_overhaul_config import default_localization_clock_class_uncertainty_seconds
from minimappr.sim.fixture_audio_scenarios import SIM_ENVIRONMENT
from minimappr.sim.long_range_ladder_config import SOURCE_KINDS_BY_NAME, LadderScoringConfig
from minimappr.sim.long_range_ladder_levels_config import LevelLadderConfig
from minimappr.sim.long_range_ladder_scenes import LadderBundle, LadderEmission, measured_in_band_snr_db
from minimappr.sim.long_range_ladder_scoring import (
    RANGE_MODE_POSITION,
    ReplayObservations,
    solve_errors,
    solves_for_emission,
)
from minimappr.sim.replay_gate_config import TierScoringConfig

# The oracle lives with the range matrix tests; this ladder runs from a repository checkout.
from tests.range_observability_oracle import (
    ObservabilityOracleConfig,
    ObservabilityVerdict,
    OracleNode,
    PassClass,
    assess_observability,
)


@dataclass(frozen=True)
class NodeReception:
    in_band_snr_db: float
    peak_dbfs: float
    clipped_sample_fraction: float


@dataclass(frozen=True)
class EmissionConditions:
    """Computed from the rendered audio and geometry, never from the pipeline."""

    reception_by_node: dict[str, NodeReception]
    guaranteed_class: str
    max_honest_class: str
    range_required: bool
    range_tolerance_m: float
    bearing_std_deg: float
    range_std_m: float


@dataclass(frozen=True)
class LevelVerdict:
    """The rule applied to one call."""

    range_claimed: bool
    best_range_claim_error_m: float | None
    wrong_range_claims: int
    best_bearing_error_deg: float | None
    rule_passed: bool


def tier_config(config: LevelLadderConfig, scoring: LadderScoringConfig) -> TierScoringConfig:
    return TierScoringConfig(
        bearing_correct_max_error_deg=scoring.bearing_correct_max_error_deg,
        range_resolved_max_absolute_error_m=config.oracle.range_tolerance_absolute_m,
        range_resolved_max_relative_error=config.oracle.range_tolerance_relative,
        # Ground-level tetras barely constrain height; the ladder scores horizontal errors.
        horizontal_only=True,
    )


def _reception_by_node(
    rendered: CalibrationBundle,
    emission: LadderEmission,
    noise_span: tuple[float, float],
    config: LevelLadderConfig,
) -> dict[str, NodeReception]:
    band_hz = SOURCE_KINDS_BY_NAME[emission.kind_name].analysis_band_hz
    receptions = {}
    for node_id, arrival_seconds in emission.arrival_start_seconds_by_node.items():
        audio, sample_rate_hz = rendered.node_audio(node_id)
        span = (arrival_seconds, arrival_seconds + emission.duration_seconds)
        call = np.abs(audio[:, int(span[0] * sample_rate_hz) : int(span[1] * sample_rate_hz)])
        snr_db = measured_in_band_snr_db(rendered, node_id, span, noise_span, band_hz)
        receptions[node_id] = NodeReception(
            in_band_snr_db=max(snr_db, config.oracle.minimum_in_band_snr_db),
            peak_dbfs=float(20.0 * np.log10(max(float(call.max()), 1e-9))),
            clipped_sample_fraction=float(np.mean(call >= config.clipping_full_scale_fraction)),
        )
    return receptions


def _oracle_verdict(
    rendered: CalibrationBundle,
    emission: LadderEmission,
    receptions: dict[str, NodeReception],
    config: LevelLadderConfig,
    scoring: LadderScoringConfig,
) -> ObservabilityVerdict:
    sample_rate_hz = int(rendered.manifest["nodes"][0]["sample_rate_hz"])
    clock_std_seconds = default_localization_clock_class_uncertainty_seconds()[config.oracle.clock_time_quality]
    nodes = []
    for node in rendered.manifest["nodes"]:
        sensors = tuple(
            tuple(float(position) + float(offset) for position, offset in zip(node["position_m"], sensor_offset))
            for sensor_offset in node["sensor_offsets_m"]
        )
        nodes.append(
            OracleNode(
                node_id=node["node_id"],
                sensor_positions_m=sensors,
                sensor_in_band_snr_db=(receptions[node["node_id"]].in_band_snr_db,) * len(sensors),
                clock_offset_std_seconds=clock_std_seconds,
                position_std_m=config.oracle.node_position_std_m,
            )
        )
    oracle_config = ObservabilityOracleConfig(
        sound_speed_mps=speed_of_sound_mps(SIM_ENVIRONMENT["temperature_c"], SIM_ENVIRONMENT["humidity_fraction"]),
        lag_quantum_seconds=1.0 / (sample_rate_hz * config.oracle.gcc_interpolation_factor),
        correlation_window_seconds=config.oracle.correlation_window_seconds,
        band_hz=SOURCE_KINDS_BY_NAME[emission.kind_name].analysis_band_hz,
        heard_min_in_band_snr_db=config.oracle.heard_min_in_band_snr_db,
        tiers=tier_config(config, scoring),
    )
    return assess_observability(
        nodes,
        [np.asarray(node["position_m"], dtype=np.float64) for node in rendered.manifest["nodes"]],
        emission.position_m,
        oracle_config,
    )


def emission_conditions(
    bundle: LadderBundle, config: LevelLadderConfig, scoring: LadderScoringConfig
) -> dict[str, EmissionConditions]:
    """Per event id; run after rendering and before replay."""
    noise_span = (bundle.noise_tail_start_seconds(scoring.noise_tail_exclusion_seconds), bundle.capture_seconds)
    # Loaded once: the bundle object caches each node's audio.
    rendered = load_bundle(bundle.bundle_path)
    conditions = {}
    for emission in bundle.emissions:
        receptions = _reception_by_node(rendered, emission, noise_span, config)
        verdict = _oracle_verdict(rendered, emission, receptions, config, scoring)
        conditions[emission.event_id] = EmissionConditions(
            reception_by_node=receptions,
            guaranteed_class=verdict.guaranteed_class.name,
            max_honest_class=verdict.max_honest_class.name,
            range_required=verdict.guaranteed_class >= PassClass.RANGE_RESOLVED,
            range_tolerance_m=verdict.range_tolerance_m,
            bearing_std_deg=verdict.bearing_std_deg,
            range_std_m=verdict.range_std_m,
        )
    return conditions


def judge_emission(
    bundle: LadderBundle,
    emission: LadderEmission,
    conditions: EmissionConditions,
    observations: ReplayObservations,
    scoring: LadderScoringConfig,
) -> LevelVerdict:
    solves = solves_for_emission(observations, emission, scoring)
    bearing_errors = [solve_errors(bundle, emission, solve)[0] for solve in solves]
    claim_errors = [
        solve_errors(bundle, emission, solve)[1] for solve in solves if solve.range_mode == RANGE_MODE_POSITION
    ]
    best_bearing = min(bearing_errors, default=None)
    best_claim = min(claim_errors, default=None)
    if conditions.range_required:
        passed = best_claim is not None and best_claim <= conditions.range_tolerance_m
    else:
        passed = best_bearing is not None and best_bearing <= scoring.bearing_correct_max_error_deg
    return LevelVerdict(
        range_claimed=bool(claim_errors),
        best_range_claim_error_m=best_claim,
        wrong_range_claims=sum(error > conditions.range_tolerance_m for error in claim_errors),
        best_bearing_error_deg=best_bearing,
        rule_passed=passed,
    )
