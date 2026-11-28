"""Every number the drone flyby gate (use-case plan 0E) uses, in one place.

Scenes live in ``minimappr-sim/scenarios/wav_asset_scenes/gate_drone_flyby*.toml``
(kept out of ``scenarios/``: their WAVs are prepared per run from the
git-ignored drone dataset, and the crate's ``every_example_scenario_parses``
test plans every top-level scenario without them); this
module names them and holds the audio-asset, audibility, live-feed, scoring
and pass-criteria constants, so a gate change is a reviewable config diff.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIRECTORY = REPOSITORY_ROOT / "minimappr-sim" / "scenarios" / "wav_asset_scenes"
GATE_NAME = "drone_flyby"
DRONE_DATASET_DIRECTORY_ENVIRONMENT_VARIABLE = "MINIMAPPR_DRONE_DATASET_DIR"
DEFAULT_DRONE_DATASET_DIRECTORY = Path("/Users/colincatlin/Documents-NoCloud/MinimapPR/drone_dataset/wav")
DRONE_CLIP_SUBDIRECTORY = "drone"
AMBIENT_CLIP_SUBDIRECTORY = "ambient"
# File names the scene TOMLs reference (written next to the materialised copy).
DRONE_SOURCE_WAV_NAME = "drone_flyby_source.wav"
AMBIENT_BED_WAV_NAME_TEMPLATE = "ambient_bed_{index}.wav"
DRONE_INDIVIDUAL_ID = "drone-1"
AMBIENT_LABEL_CATEGORY = "ambient"
# Substring that marks a track / detection label as a drone call.
DRONE_LABEL_TOKEN = "drone"


class FlybySceneKind(str, Enum):
    FLYBY = "flyby"
    AMBIENT_ONLY = "ambient_only"


@dataclass(frozen=True, slots=True)
class FlybyScene:
    name: str
    kind: FlybySceneKind

    @property
    def scenario_path(self) -> Path:
        return SCENARIO_DIRECTORY / f"{self.name}.toml"


FAST_CLOSE_SCENE = FlybyScene("gate_drone_flyby_fast_close", FlybySceneKind.FLYBY)
MEDIUM_MID_SCENE = FlybyScene("gate_drone_flyby_medium_mid", FlybySceneKind.FLYBY)
SLOW_FAR_SCENE = FlybyScene("gate_drone_flyby_slow_far", FlybySceneKind.FLYBY)
AMBIENT_ONLY_SCENE = FlybyScene("gate_drone_flyby_ambient_only", FlybySceneKind.AMBIENT_ONLY)
ALL_FLYBY_GATE_SCENES: tuple[FlybyScene, ...] = (FAST_CLOSE_SCENE, MEDIUM_MID_SCENE, SLOW_FAR_SCENE, AMBIENT_ONLY_SCENE)


def drone_dataset_directory() -> Path:
    return Path(os.environ.get(DRONE_DATASET_DIRECTORY_ENVIRONMENT_VARIABLE, str(DEFAULT_DRONE_DATASET_DIRECTORY)))


@dataclass(frozen=True)
class FlybyAudioAssetConfig:
    """How dataset clips become the scene's dry source WAVs.

    Drone clips are ~0.5 s; a flyby needs one continuous stream, so a small
    seeded pool of clips is cycled with equal-power crossfades (a small pool
    keeps the source sounding like one aircraft). Written at the scene rate so
    the simulator does not resample (its direct-form resampler is slow on
    long files)."""

    selection_seed: int = 20261128
    drone_clip_pool_size: int = 4
    ambient_clips_per_bed: int = 8
    ambient_bed_count: int = 4
    crossfade_seconds: float = 0.05
    output_sample_rate_hz: int = 48_000
    # Clips quieter than this (RMS, dB re full scale) are near-silent dataset rows.
    minimum_clip_rms_dbfs: float = -50.0
    minimum_drone_clip_seconds: float = 0.45
    minimum_ambient_clip_seconds: float = 2.0
    # The simulator takes one absorption filter per emission (at its midpoint
    # range); a 40 s flyby is split into emissions this long so absorption
    # follows the range.
    drone_emission_segment_seconds: float = 1.0
    # Self-noise floor of the drone-only companion render (audibility only):
    # far below any real mic so the render holds the drone alone.
    companion_mic_self_noise_db_spl: float = -100.0


@dataclass(frozen=True)
class AudibilityConfig:
    """"Audible" = the drone's in-band power at the loudest node is at least
    ``audible_snr_threshold_db`` above the ambient-only scene's in-band power,
    both measured on rendered audio (drone-only companion vs ambient scene)."""

    band_low_hz: float = 200.0
    band_high_hz: float = 6000.0
    band_filter_order: int = 4
    window_seconds: float = 0.5
    audible_snr_threshold_db: float = 0.0
    # Audible spans start and end on runs at least this long, so one lucky
    # window in fluctuating ambience does not move the onset.
    audible_minimum_run_seconds: float = 1.0


@dataclass(frozen=True)
class LiveFeedObservationConfig:
    """What the recorder reproduces of the frontend: the 3 s storage poll of
    ``/api/v1/tracks?limit=100`` (``minimappr-frontend/src/api.rs``) and the
    ``/ws/live`` message types it accepts."""

    storage_poll_interval_seconds: float = 3.0
    storage_poll_track_limit: int = 100
    websocket_reader_join_timeout_seconds: float = 5.0
    # Frontend ``LiveEvent`` tags (``state.rs``) that carry a track.
    frontend_track_event_types: tuple[str, ...] = ("track_update",)
    # Backend tag the frontend drops today (``main.py`` DB poll, BLE tracking).
    frontend_dropped_track_event_types: tuple[str, ...] = ("track_updated",)
    frontend_track_removed_event_types: tuple[str, ...] = ("track_removed",)


@dataclass(frozen=True)
class FlybyScoringConfig:
    """Attribution of track updates to the drone: active within the time slop and
    within ``max(minimum, fraction x closest-approach range)`` of the truth
    position (TDOA position error grows with range)."""

    association_radius_minimum_m: float = 20.0
    association_radius_fraction_of_closest_approach: float = 0.3
    association_time_slop_seconds: float = 1.0
    fragment_break_gap_seconds: float = 5.0
    horizontal_only: bool = True
    position_error_percentile: float = 90.0


@dataclass(frozen=True)
class FlybyCriteriaConfig:
    """Wave 3 bar (plan: "first visible track <= 2 s after a flyby becomes
    audible, median update interval <= cadence x 1.5, one track per flyby at
    25 m/s, no drone track on ambient-only audio")."""

    first_visible_track_max_latency_seconds: float = 2.0
    update_interval_cadence_multiplier: float = 1.5
    # Flybys at or above this speed must stay on one track.
    single_track_minimum_speed_mps: float = 25.0
    single_track_required_count: int = 1
    ambient_maximum_drone_track_count: int = 0


@dataclass(frozen=True)
class FlybyReplayConfig:
    """Real-time pacing: latencies are wall-clock, so faster pacing would
    compress audio time against processing time."""

    replay_speedup: float = 1.0
    detection_wait_seconds: float = 10.0
    detection_settle_seconds: float = 2.0


@dataclass(frozen=True)
class DroneFlybyGateConfig:
    assets: FlybyAudioAssetConfig = field(default_factory=FlybyAudioAssetConfig)
    audibility: AudibilityConfig = field(default_factory=AudibilityConfig)
    live_feed: LiveFeedObservationConfig = field(default_factory=LiveFeedObservationConfig)
    scoring: FlybyScoringConfig = field(default_factory=FlybyScoringConfig)
    criteria: FlybyCriteriaConfig = field(default_factory=FlybyCriteriaConfig)
    replay: FlybyReplayConfig = field(default_factory=FlybyReplayConfig)
