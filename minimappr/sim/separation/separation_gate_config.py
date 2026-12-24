"""Thresholds, tolerances and evaluation choices for the separation scoreboard and ratchet gate.

Every operational number used by ``separation_scoreboard`` and
``tests/test_separation_scoring_gate.py`` lives here (AGENTS.md: no magic numbers).
Single-node acceptance values are provisional (plan: frozen after the first scoreboard run).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from minimappr.sim.separation.separation_metrics import BandLimitConfig, SeparationMetricConfig
from minimappr.utils.platform_compatibility import executable_file_name

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SEPARATION_SCENARIO_DIRECTORY = REPOSITORY_ROOT / "minimappr-sim" / "scenarios" / "separation"
COMMITTED_SCOREBOARD_BASELINE_PATH = REPOSITORY_ROOT / "tests" / "data" / "separation_scoreboard_baseline.json"
# Git-ignored (``data/*``): rendered bundles keyed by scenario hash.
DEFAULT_RENDER_CACHE_DIRECTORY = REPOSITORY_ROOT / "data" / "sim_cache" / "separation_scenes"
SIM_BINARY_ENVIRONMENT_VARIABLE = "MINIMAPPR_SIM_BINARY"
DEFAULT_SIM_BINARY_PATH = REPOSITORY_ROOT / "target" / "release" / executable_file_name("minimappr-sim")


@dataclass(frozen=True)
class ScoreboardEvaluationConfig:
    """How estimates are scored.

    - ``reference_channel``: mic whose stem image is the target (separators return estimates
      aligned to this channel).
    - ``metric_bands``: ``None`` = full band; the 2-8 kHz band is where songbird energy sits and
      where the plan's acceptance is defined.
    - ``metric_config``: gain-only BSS projection (strict; no distortion filter credit).
    - ``count_background_noise_as_interference``: the sensor/ambient noise stem is an interferer
      reference, so noise leakage lowers SIR (not SAR).
    """

    reference_channel: int = 0
    metric_bands: tuple[BandLimitConfig | None, ...] = (None, BandLimitConfig(2000.0, 8000.0))
    metric_config: SeparationMetricConfig = SeparationMetricConfig()
    count_background_noise_as_interference: bool = True
    render_timeout_seconds: float = 120.0


@dataclass(frozen=True)
class SceneConditionPins:
    """Wave-0 probe C scene conditions, verified on every rendered gated scene.

    - Per-mic SNR = target stem power over its active frames / background-noise stem power over
      the same frames, worst mic.
    - A frame is *active* for a stem when its power is within ``activity_threshold_below_peak_db``
      of that stem's loudest frame (reference channel, ``activity_frame_seconds`` frames).
    - Partial overlap, per scored target: the target overlaps an interferer for at least
      ``minimum_overlap_seconds``; an interferer sounds while the target is silent for at least
      ``minimum_interferer_only_seconds`` (the noise covariance needs those frames); and the target
      has ``minimum_target_solo_seconds`` free of every other *scored* source (ambience ignored).
      0.25 s is ~47 STFT frames at a 5.3 ms hop, > 10x the 4 mic channels, enough for a
      well-conditioned per-bin spatial covariance.
    """

    minimum_per_mic_snr_db: float = 20.0
    activity_frame_seconds: float = 0.02
    activity_threshold_below_peak_db: float = 30.0
    minimum_overlap_seconds: float = 0.3
    minimum_interferer_only_seconds: float = 0.25
    minimum_target_solo_seconds: float = 0.25


@dataclass(frozen=True)
class OracleBaselineAcceptance:
    """Absolute acceptance of the oracle baselines (plan M5 row).

    - Pass-through: its SIR equals the scene's *input SIR* (the same BSS-Eval SIR measured on the
      pre-limiter stem sum at the reference channel) to within ``passthrough_sir_tolerance_db``.
      This is the exact form of "pass-through SIR = 0 dB": on an equal-level scene the absolute
      SIR wanders by about +-2 dB with the clips' duty cycles and by a few tenths of a dB with
      source correlation (same song type), the improvement over the input does not.
    - Oracle mask: SIR at least ``oracle_mask_minimum_sir_db`` on gated scenes, in
      ``oracle_mask_band`` (the band the acceptance is stated in).
    """

    passthrough_separator_name: str = "passthrough_reference_mic"
    passthrough_sir_tolerance_db: float = 0.1
    # Sanity bound on the absolute pass-through SIR of the equal-level two-bird scenes (duty cycle).
    equal_level_passthrough_absolute_sir_bound_db: float = 3.0
    oracle_mask_separator_names: tuple[str, ...] = ("ideal_ratio_mask", "ideal_binary_mask")
    oracle_mask_minimum_sir_db: float = 10.0
    oracle_mask_band: BandLimitConfig | None = BandLimitConfig(2000.0, 8000.0)


@dataclass(frozen=True)
class RatchetTolerances:
    """Regression tolerance per metric against the committed baseline.

    Renders are seeded and the oracle separators are deterministic, so drift beyond a few
    hundredths of a dB means the simulator, the scenes or a separator changed. A metric that
    improves by more than ``improvement_report_threshold_db`` is listed so the baseline can be
    re-committed (``scripts/run_separation_scoreboard.py --write-baseline``).
    """

    allowed_regression_db: dict[str, float] = field(
        default_factory=lambda: {"si_sdr_db": 0.25, "sdr_db": 0.25, "sir_db": 0.25, "sar_db": 0.5}
    )
    improvement_report_threshold_db: float = 0.5


@dataclass(frozen=True)
class SeparationGateConfig:
    """Everything the pytest ratchet gate runs, sized to stay under ``runtime_budget_seconds``."""

    evaluation: ScoreboardEvaluationConfig = ScoreboardEvaluationConfig()
    scene_pins: SceneConditionPins = SceneConditionPins()
    oracle_acceptance: OracleBaselineAcceptance = OracleBaselineAcceptance()
    ratchet: RatchetTolerances = RatchetTolerances()
    # None = every non-pending catalog scene (renders are ~0.1-0.5 s each, scoring ~1 s).
    gate_scene_ids: tuple[str, ...] | None = None
    # Built-in oracle baselines only; external extractors are scored by the script.
    gate_separator_names: tuple[str, ...] = (
        "passthrough_reference_mic",
        "ideal_ratio_mask",
        "ideal_binary_mask",
        "delay_and_sum_true_direction",
    )
    runtime_budget_seconds: float = 90.0


DEFAULT_SEPARATION_GATE_CONFIG = SeparationGateConfig()
