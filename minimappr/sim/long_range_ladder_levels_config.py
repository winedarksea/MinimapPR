"""Dimensions of the source-level ladder: the source level is the input and the
signal-to-noise ratio is a result (``long_range_ladder_published_levels``).
Reported only: none of this enters the Wave 2 criteria of the SNR ladder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from minimappr.sim.long_range_ladder_config import (
    CROW_SOURCE_KIND,
    HOWL_SOURCE_KIND,
    IMPULSE_SOURCE_KIND,
    JUNCO_SOURCE_KIND,
    VEHICLE_SOURCE_KIND,
)
from minimappr.sim.long_range_ladder_published_levels import (
    CROW_LEVEL,
    GUNSHOT_LEVEL,
    HOWL_LEVEL,
    JUNCO_LEVEL,
    VEHICLE_LEVEL,
    PublishedSourceLevel,
)


@dataclass(frozen=True)
class LevelLadderSource:
    kind_name: str
    level: PublishedSourceLevel
    distances_m: tuple[float, ...]
    source_height_m: float
    # Loud sounds are held to the pass rule (position or bearing); birds are only reported.
    loud: bool


LOUD_DISTANCES_M = (100.0, 250.0, 500.0, 1000.0)
# In run order: the last ones (the quiet kinds) are the first to cut when a run is over budget.
LEVEL_LADDER_SOURCES: tuple[LevelLadderSource, ...] = (
    LevelLadderSource(IMPULSE_SOURCE_KIND.name, GUNSHOT_LEVEL, LOUD_DISTANCES_M, 1.5, loud=True),
    LevelLadderSource(VEHICLE_SOURCE_KIND.name, VEHICLE_LEVEL, LOUD_DISTANCES_M, 1.0, loud=True),
    LevelLadderSource(HOWL_SOURCE_KIND.name, HOWL_LEVEL, LOUD_DISTANCES_M, 0.8, loud=True),
    LevelLadderSource(JUNCO_SOURCE_KIND.name, JUNCO_LEVEL, (30.0, 100.0, 200.0), 3.0, loud=False),
    LevelLadderSource(CROW_SOURCE_KIND.name, CROW_LEVEL, (50.0, 150.0, 400.0), 3.0, loud=False),
)


@dataclass(frozen=True)
class LevelLadderLayout:
    name: str
    node_triangle_side_m: float
    # Ranges count from the site centre: on a wide layout a "30 m" bird is far from every node.
    quiet_kinds: bool = True


@dataclass(frozen=True)
class VehicleSourceShapeConfig:
    """Synthetic passing car (assumption: no recording in the repository): road
    noise centred near 1 kHz plus engine firing harmonics."""

    duration_seconds: float = 4.0
    road_noise_centre_hz: float = 1000.0
    # Octaves from the centre to the -3 dB points.
    road_noise_half_width_octaves: float = 1.2
    engine_firing_hz: float = 70.0
    engine_harmonic_amplitudes: tuple[float, ...] = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18)
    # Engine RMS relative to road-noise RMS.
    engine_relative_rms: float = 0.4
    edge_ramp_seconds: float = 0.5
    random_seed: int = 23


@dataclass(frozen=True)
class LevelLadderOracleConfig:
    """Inputs of ``tests/range_observability_oracle`` for the simulator's GPS-disciplined tetras."""

    correlation_window_seconds: float = 0.08
    gcc_interpolation_factor: int = 4
    heard_min_in_band_snr_db: float = 8.0
    clock_time_quality: str = "gps_locked"
    node_position_std_m: float = 0.0
    range_tolerance_absolute_m: float = 3.0
    range_tolerance_relative: float = 0.25
    # Stands in for "not above the noise": the oracle needs a finite SNR.
    minimum_in_band_snr_db: float = -40.0


@dataclass(frozen=True)
class LevelLadderConfig:
    layouts: tuple[LevelLadderLayout, ...] = (
        LevelLadderLayout("triangle_80m", 80.0),
        LevelLadderLayout("triangle_400m", 400.0, quiet_kinds=False),
    )
    sources: tuple[LevelLadderSource, ...] = LEVEL_LADDER_SOURCES
    # Azimuths from east, counter-clockwise; chosen away from the node vertices (90, 210, 330).
    far_distance_m: float = 1000.0
    far_azimuths_deg: tuple[float, ...] = (13.0, 85.0, 157.0, 229.0, 301.0)
    near_azimuths_deg: tuple[float, ...] = (13.0, 157.0)
    bird_clip_seconds: float = 4.0
    silence_margin_seconds: float = 2.0
    noise_tail_seconds: float = 8.0
    # A sample at or above this fraction of full scale counts as clipped.
    clipping_full_scale_fraction: float = 0.999
    seed: int = 29
    vehicle: VehicleSourceShapeConfig = field(default_factory=VehicleSourceShapeConfig)
    oracle: LevelLadderOracleConfig = field(default_factory=LevelLadderOracleConfig)
    scenario_name: str = "ladder_source_levels"
