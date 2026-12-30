"""Configuration of the long-range ladder gate (use-case plan 0F): the ladder
dimensions, the source kinds, the scoring windows and the Wave 2 flip
criteria. Every threshold is a field here, so a gate run can be re-scored with
other values without touching the scoring code.

Where the criteria numbers come from (``docs/faint_call_admission_results.md``,
2026-11-26 faint-call admission sweep):
- 69 %: direct ingest with ``trigger_noise_floor_relative_enabled``, quiet
  site, calls admitted (``direct_relative`` / quiet, admitted column);
- 77/h: offline 20-minute replay of the trigger decision on the rain
  background (steady false triggers per hour, ``sidecar_relative`` and
  ``direct_relative``);
- chips 6/8: sidecar with short-block excess, quiet site, 12 ms chips admitted;
- 6 startup false triggers in 30 s: the same offline replay's first 30 s in
  rain without short-block excess (19 with it, before the warm-up fix).
The sustained-narrowband numbers (3-6 dB howl, rain baseline) are new to this
gate; the rain baselines are the Wave 0 measurements of this gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

SOURCE_KIND_IMPULSE = "impulse"
SOURCE_KIND_COYOTE = "coyote"
SOURCE_KIND_HOWL = "howl"
# Source-level ladder only.
SOURCE_KIND_VEHICLE = "vehicle"
SOURCE_KIND_JUNCO = "junco"
SOURCE_KIND_CROW = "crow"


@dataclass(frozen=True)
class LadderSourceKind:
    """One kind of long-range source and how its label is scored."""

    name: str
    # Band of the in-band SNR (at the nearest node, mean over its microphones).
    analysis_band_hz: tuple[float, float]
    # Classifier labels scored as a correct label for this kind (exact match).
    accepted_labels: frozenset[str]
    label_category: str


# Gunshot labels as the default ``gunshot_alert`` rule spells them (YAMNet classes).
IMPULSE_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_IMPULSE,
    analysis_band_hz=(100.0, 4000.0),
    accepted_labels=frozenset({"gunshot", "gunshot, gunfire", "machine gun"}),
    label_category="weapon",
)
# BirdNET's "coyote" class (the ``coyote_alert`` rule) plus YAMNet's canid classes.
CANID_ACCEPTED_LABELS = frozenset({"coyote", "howl", "canidae, dogs, wolves", "yip"})
COYOTE_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_COYOTE,
    analysis_band_hz=(300.0, 3000.0),
    accepted_labels=CANID_ACCEPTED_LABELS,
    label_category="wildlife",
)
HOWL_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_HOWL,
    analysis_band_hz=(300.0, 3000.0),
    accepted_labels=CANID_ACCEPTED_LABELS,
    label_category="wildlife",
)
VEHICLE_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_VEHICLE,
    analysis_band_hz=(100.0, 3000.0),
    accepted_labels=frozenset(
        {"vehicle", "motor vehicle (road)", "car", "car passing by", "traffic noise, roadway noise", "engine"}
    ),
    label_category="vehicle",
)
JUNCO_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_JUNCO,
    analysis_band_hz=(2500.0, 7000.0),
    accepted_labels=frozenset({"dark-eyed junco"}),
    label_category="wildlife",
)
CROW_SOURCE_KIND = LadderSourceKind(
    name=SOURCE_KIND_CROW,
    analysis_band_hz=(500.0, 4000.0),
    accepted_labels=frozenset({"american crow", "crow"}),
    label_category="wildlife",
)
SOURCE_KINDS_BY_NAME = {
    kind.name: kind
    for kind in (
        IMPULSE_SOURCE_KIND,
        COYOTE_SOURCE_KIND,
        HOWL_SOURCE_KIND,
        VEHICLE_SOURCE_KIND,
        JUNCO_SOURCE_KIND,
        CROW_SOURCE_KIND,
    )
}


@dataclass(frozen=True)
class SyntheticSourceConfig:
    """Shapes of the synthetic sources (no real gunshot audio exists in the repo)."""

    impulse_duration_seconds: float = 0.030
    # Friedlander positive phase and decay: the muzzle-blast shape.
    impulse_positive_phase_seconds: float = 0.0025
    impulse_friedlander_decay: float = 1.5
    # Broadband reverberant tail after the blast, filling the 30 ms.
    impulse_tail_decay_seconds: float = 0.006
    impulse_tail_relative_amplitude: float = 0.25
    howl_duration_seconds: float = 2.5
    howl_rise_seconds: float = 0.6
    howl_fall_seconds: float = 0.7
    howl_start_hz: float = 450.0
    howl_peak_hz: float = 850.0
    howl_end_hz: float = 600.0
    howl_vibrato_hz: float = 5.0
    howl_vibrato_depth_hz: float = 25.0
    # Harmonic amplitudes relative to the fundamental (2nd, 3rd).
    howl_harmonic_amplitudes: tuple[float, ...] = (0.4, 0.16)
    edge_ramp_seconds: float = 0.02
    # Loudest window cut from each coyote recording.
    coyote_clip_seconds: float = 4.0
    # Envelope resolution used to find that window.
    coyote_envelope_hop_seconds: float = 0.05
    wav_sample_rate_hz: int = 48_000
    random_seed: int = 7


@dataclass(frozen=True)
class LadderSceneConfig:
    distances_m: tuple[float, ...] = (100.0, 250.0, 500.0, 1000.0)
    snr_steps_db: tuple[float, ...] = (3.0, 6.0, 10.0, 20.0)
    # Equilateral triangle of tetra nodes centred on the site origin.
    node_triangle_side_m: float = 80.0
    node_device_kind: str = "sirith_tetra"
    # Pass-1 level: loud enough that every distance is far above the floor,
    # so the measured attenuation is noise-free; pass 2 rescales to the target SNR.
    calibration_source_level_db_spl_at_1m: float = 140.0
    # Below this pass-1 SNR the attenuation measurement would be noise-biased.
    calibration_minimum_snr_db: float = 15.0
    # Added to the largest propagation delay between consecutive calls.
    silence_margin_seconds: float = 2.5
    noise_tail_seconds: float = 20.0
    rain_scene_seconds: float = 60.0
    seed: int = 11
    # A rendered sample this close to full scale means the receiver clipped.
    clipping_full_scale_fraction: float = 0.999


@dataclass(frozen=True)
class LadderScoringConfig:
    # A trigger/solve belongs to an emission from this long before its first
    # arrival at any node until this long after its last arrival ends.
    association_before_seconds: float = 0.5
    association_after_seconds: float = 1.0
    # The noise tail starts this long after the last arrival ends.
    noise_tail_exclusion_seconds: float = 2.0
    # Triggers of several nodes this close together are one event.
    false_trigger_merge_seconds: float = 0.8
    # A classifier clip at most this long that contains the arrival is an
    # event clip (the scheduled survey render is 30 s).
    impulse_clip_max_span_seconds: float = 5.0
    bearing_correct_max_error_deg: float = 10.0
    label_association_slop_seconds: float = 2.0
    # The sustained-narrowband criterion looks at howls at or below this SNR.
    low_snr_max_db: float = 6.0


@dataclass(frozen=True)
class AdmissionCriteriaRunConfig:
    """Re-runs of the faint-call admission sweep harness for the 69 % / chips /
    77/h / startup criteria (``tests/faint_admission_sweep.py``)."""

    # None = the sweep's own steps (16-28 dB, 8 chips).
    snr_steps_db: tuple[float, ...] | None = None
    noise_only_tail_seconds: float | None = None
    include_rain_cell: bool = True
    # 20 min of noise per background: one false trigger is 3/h.
    noise_replay_seconds: float = 1200.0


@dataclass(frozen=True)
class LongRangeLadderCriteriaConfig:
    python_relative_trigger_quiet_admission_min_fraction: float = 0.69
    relative_trigger_rain_steady_false_triggers_per_hour_max: float = 77.0
    # 6 of 8 chips.
    impulse_chip_admitted_min_fraction: float = 0.75
    impulse_startup_false_triggers_max: int = 6
    impulse_localized_and_clipped_min_count: int = 1
    howl_low_snr_cross_node_solve_min_fraction: float = 0.75
    # "False triggers/hour not above baseline in rain": this gate's Wave 0
    # baseline on its 60 s rain scene (2026-11-28, base f164d9e): sidecar 0
    # triggers, direct 1 (its absolute 0.001 gate on a raindrop burst). One
    # trigger is 60/h at this exposure.
    rain_scene_false_triggers_per_hour_baseline_by_backend: dict[str, float] = field(
        default_factory=lambda: {"rust_sidecar": 0.0, "python_direct": 60.0}
    )


@dataclass(frozen=True)
class LongRangeLadderGateConfig:
    scene: LadderSceneConfig = field(default_factory=LadderSceneConfig)
    sources: SyntheticSourceConfig = field(default_factory=SyntheticSourceConfig)
    scoring: LadderScoringConfig = field(default_factory=LadderScoringConfig)
    admission: AdmissionCriteriaRunConfig = field(default_factory=AdmissionCriteriaRunConfig)
    criteria: LongRangeLadderCriteriaConfig = field(default_factory=LongRangeLadderCriteriaConfig)
    source_kind_names: tuple[str, ...] = (SOURCE_KIND_IMPULSE, SOURCE_KIND_HOWL, SOURCE_KIND_COYOTE)
    replay_speedup: float = 2.0
    detection_wait_seconds: float = 10.0
    detection_settle_seconds: float = 3.0
    scenario_name: str = "ladder_full"


def quick_gate_config(config: LongRangeLadderGateConfig | None = None) -> LongRangeLadderGateConfig:
    """The iteration subset: 2 distances x 2 SNR steps, a short rain scene,
    one admission step (quiet only) and a 2-minute noise replay."""
    base = config or LongRangeLadderGateConfig()
    return replace(
        base,
        scene=replace(base.scene, distances_m=(250.0, 1000.0), snr_steps_db=(6.0, 20.0), rain_scene_seconds=30.0),
        admission=replace(
            base.admission,
            snr_steps_db=(20.0,),
            noise_only_tail_seconds=8.0,
            include_rain_cell=False,
            noise_replay_seconds=120.0,
        ),
        scenario_name="ladder_quick",
    )


def node_spacing_variant_config(config: LongRangeLadderGateConfig, node_triangle_side_m: float) -> LongRangeLadderGateConfig:
    """The same ladder on a wider node triangle (Wave 2: plan 2F's bearing-only
    fusion needs km-spaced nodes to matter); a new scenario name, so its
    results never mix with the 80 m ladder's."""
    if not node_triangle_side_m > 0.0:
        raise ValueError(f"node_triangle_side_m must be > 0, got {node_triangle_side_m}")
    return replace(
        config,
        scene=replace(config.scene, node_triangle_side_m=float(node_triangle_side_m)),
        scenario_name=f"{config.scenario_name}_triangle_{int(round(node_triangle_side_m))}m",
    )
