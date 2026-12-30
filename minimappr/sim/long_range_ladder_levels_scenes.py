"""Scenes of the source-level ladder: one bundle per (node layout, source kind),
each call at the published source level, several directions per distance.
Nothing is rescaled to reach a signal-to-noise ratio, and clipping is allowed
(it is recorded per node by ``long_range_ladder_levels_scoring``).
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile

from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.sim.fixture_audio_scenarios import (
    SIM_ENVIRONMENT,
    FixtureBirdClip,
    build_distance_ladder_scenario,
    load_fixture_bird_clips,
)
from minimappr.sim.long_range_ladder_config import (
    CROW_SOURCE_KIND,
    HOWL_SOURCE_KIND,
    IMPULSE_SOURCE_KIND,
    JUNCO_SOURCE_KIND,
    SOURCE_KINDS_BY_NAME,
    VEHICLE_SOURCE_KIND,
    LadderSceneConfig,
    SyntheticSourceConfig,
)
from minimappr.sim.long_range_ladder_levels_config import (
    LevelLadderConfig,
    LevelLadderLayout,
    LevelLadderSource,
    VehicleSourceShapeConfig,
)
from minimappr.sim.long_range_ladder_published_levels import sounding_rms_level_db_spl_at_1m
from minimappr.sim.long_range_ladder_scenes import (
    LadderBundle,
    bundle_capture_seconds,
    bundle_node_positions_m,
    emission_rows,
    render_scenario_dict,
    triangle_node_devices,
)
from minimappr.sim.long_range_ladder_sources import (
    WAV_PEAK_AMPLITUDE,
    LadderSourceClip,
    loudest_window,
    synthetic_howl,
    synthetic_impulse,
)

FIXTURE_SPECIES_BY_KIND_NAME = {JUNCO_SOURCE_KIND.name: "Dark-eyed Junco", CROW_SOURCE_KIND.name: "American Crow"}


def synthetic_vehicle(shape: VehicleSourceShapeConfig, sample_rate_hz: int) -> np.ndarray:
    sample_count = int(round(shape.duration_seconds * sample_rate_hz))
    times = np.arange(sample_count) / sample_rate_hz
    rng = np.random.default_rng(shape.random_seed)
    frequencies = np.fft.rfftfreq(sample_count, 1.0 / sample_rate_hz)
    octaves_from_centre = np.log2(np.maximum(frequencies, 1.0) / shape.road_noise_centre_hz)
    response = 1.0 / np.sqrt(1.0 + (octaves_from_centre / shape.road_noise_half_width_octaves) ** 4)
    road = np.fft.irfft(np.fft.rfft(rng.standard_normal(sample_count)) * response, sample_count)
    engine = sum(
        amplitude * np.sin(2.0 * np.pi * harmonic * shape.engine_firing_hz * times + rng.uniform(0.0, 2.0 * np.pi))
        for harmonic, amplitude in enumerate(shape.engine_harmonic_amplitudes, start=1)
    )
    signal = road / np.std(road) + shape.engine_relative_rms * engine / np.std(engine)
    ramp_samples = int(round(shape.edge_ramp_seconds * sample_rate_hz))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp_samples) / ramp_samples)
    signal[:ramp_samples] *= ramp
    signal[-ramp_samples:] *= ramp[::-1]
    return (WAV_PEAK_AMPLITUDE * signal / np.max(np.abs(signal))).astype(np.float32)


def _bird_samples(kind_name: str, clip_seconds: float, envelope_hop_seconds: float) -> tuple[np.ndarray, int, Path]:
    species = FIXTURE_SPECIES_BY_KIND_NAME[kind_name]
    recording = next((clip.file_path for clip in load_fixture_bird_clips() if clip.species == species), None)
    if recording is None:
        raise FileNotFoundError(f"no field-audio fixture for {species}")
    audio, sample_rate_hz = soundfile.read(str(recording), dtype="float32", always_2d=True)
    window = loudest_window(audio.mean(axis=1), int(sample_rate_hz), clip_seconds, envelope_hop_seconds)
    return window, int(sample_rate_hz), recording


def source_samples(
    kind_name: str, config: LevelLadderConfig, synthetic: SyntheticSourceConfig
) -> tuple[np.ndarray, int, Path | None]:
    if kind_name == IMPULSE_SOURCE_KIND.name:
        return synthetic_impulse(synthetic), synthetic.wav_sample_rate_hz, None
    if kind_name == HOWL_SOURCE_KIND.name:
        return synthetic_howl(synthetic), synthetic.wav_sample_rate_hz, None
    if kind_name == VEHICLE_SOURCE_KIND.name:
        return synthetic_vehicle(config.vehicle, synthetic.wav_sample_rate_hz), synthetic.wav_sample_rate_hz, None
    return _bird_samples(kind_name, config.bird_clip_seconds, synthetic.coyote_envelope_hop_seconds)


def source_cells(source: LevelLadderSource, config: LevelLadderConfig) -> list[tuple[float, float]]:
    """(distance, azimuth) of every call of one kind."""
    return [
        (distance_m, azimuth_deg)
        for distance_m in source.distances_m
        for azimuth_deg in (
            config.far_azimuths_deg if distance_m >= config.far_distance_m else config.near_azimuths_deg
        )
    ]


def level_ladder_scenario(
    source: LevelLadderSource,
    layout: LevelLadderLayout,
    config: LevelLadderConfig,
    clip_path: Path,
    clip_seconds: float,
    level_db_spl_at_1m: float,
) -> tuple[dict, dict[str, tuple[float, float]]]:
    """The scenario dict and, per individual id, its (distance, azimuth)."""
    kind = SOURCE_KINDS_BY_NAME[source.kind_name]
    speed_mps = speed_of_sound_mps(SIM_ENVIRONMENT["temperature_c"], SIM_ENVIRONMENT["humidity_fraction"])
    # A call must outlast the previous one's propagation to the farthest node.
    silence_seconds = (max(source.distances_m) + layout.node_triangle_side_m) / speed_mps + config.silence_margin_seconds
    cells: dict[str, tuple[float, float]] = {}
    sources = []
    cursor_seconds = config.silence_margin_seconds
    for distance_m, azimuth_deg in source_cells(source, config):
        individual_id = f"{source.kind_name}-{int(distance_m)}m-az{int(azimuth_deg)}"
        cells[individual_id] = (distance_m, azimuth_deg)
        azimuth_rad = math.radians(azimuth_deg)
        sources.append(
            {
                "individual_id": individual_id,
                "species": source.kind_name,
                "label": source.kind_name,
                "label_category": kind.label_category,
                "position_m": [
                    round(distance_m * math.cos(azimuth_rad), 3),
                    round(distance_m * math.sin(azimuth_rad), 3),
                    source.source_height_m,
                ],
                "calls": [
                    {
                        "start_s": round(cursor_seconds, 3),
                        "level_db_spl_at_1m": round(level_db_spl_at_1m, 3),
                        "generator": {"kind": "wav_file", "path": str(clip_path)},
                    }
                ],
            }
        )
        cursor_seconds += clip_seconds + silence_seconds
    scenario = build_distance_ladder_scenario([], seed=config.seed, noise_tail_seconds=config.noise_tail_seconds)
    scenario["name"] = f"long_range_ladder_levels_{source.kind_name}_{layout.name}_s{config.seed}"
    scenario["duration_s"] = round(cursor_seconds + config.noise_tail_seconds, 3)
    scenario["devices"] = triangle_node_devices(
        replace(LadderSceneConfig(), node_triangle_side_m=layout.node_triangle_side_m)
    )
    scenario["sources"] = sources
    return scenario, cells


def render_level_ladder_bundle(
    source: LevelLadderSource,
    layout: LevelLadderLayout,
    config: LevelLadderConfig,
    synthetic: SyntheticSourceConfig,
    work_directory: Path,
    noise_tail_exclusion_seconds: float,
) -> LadderBundle:
    samples, sample_rate_hz, recording = source_samples(source.kind_name, config, synthetic)
    clip_directory = work_directory / "clips"
    clip_directory.mkdir(parents=True, exist_ok=True)
    clip_path = (clip_directory / f"level_{source.kind_name}.wav").resolve()
    soundfile.write(str(clip_path), samples, sample_rate_hz, subtype="FLOAT")
    clip_seconds = samples.size / sample_rate_hz
    level_db = sounding_rms_level_db_spl_at_1m(source.level, samples, sample_rate_hz)
    scenario, cells = level_ladder_scenario(source, layout, config, clip_path, clip_seconds, level_db)
    rendered = render_scenario_dict(
        scenario, work_directory / f"{source.kind_name}_{layout.name}.zip", seed=config.seed
    )
    ladder_clip = LadderSourceClip(
        kind_name=source.kind_name,
        # The SNR is a result here, so there is no target.
        target_snr_db=math.nan,
        clip=FixtureBirdClip(
            file_path=clip_path, species=source.kind_name, scientific_name=source.kind_name, duration_s=clip_seconds
        ),
        source_recording=recording,
    )
    emissions = emission_rows(
        rendered,
        source.kind_name,
        {individual_id: (ladder_clip, distance_m) for individual_id, (distance_m, _azimuth) in cells.items()},
        noise_tail_exclusion_seconds,
    )
    return LadderBundle(
        kind_name=source.kind_name,
        bundle_path=rendered.zip_path,
        node_positions_m=bundle_node_positions_m(rendered),
        bundle_start_ns=int(rendered.manifest["time_window"]["start_ns"]),
        capture_seconds=bundle_capture_seconds(rendered),
        emissions=tuple(emissions),
    )
