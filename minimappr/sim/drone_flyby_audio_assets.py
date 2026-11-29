"""Dry source WAVs and work-directory scene copies for the drone flyby gate.

The committed ``wav_asset_scenes/gate_drone_flyby*.toml`` scenes reference WAVs by relative
name; the audio comes from the git-ignored drone dataset, so it is built here
into a work directory, next to a copy of each scene:

* ``drone_flyby_source.wav``: a seeded pool of ~0.5 s drone clips cycled with
  equal-power crossfades to the scene length, then levelled so every emission
  segment has unit RMS (the simulator normalises each emission to unit RMS, so
  equal segment RMS keeps the stream continuous across segment boundaries);
* ``ambient_bed_<i>.wav``: seeded ambient clips concatenated the same way.

The scene copy splits the long drone emission into short segments (absorption
per segment range, see ``FlybyAudioAssetConfig``). A drone-only companion of
each flyby scene (no ambient beds, no ambient noise, near-silent mics) is
rendered for the audibility SNR.
"""

from __future__ import annotations

import copy
import math
import tomllib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile
from scipy.signal import resample_poly

from minimappr.sim.drone_flyby_gate_config import (
    AMBIENT_BED_WAV_NAME_TEMPLATE,
    AMBIENT_CLIP_SUBDIRECTORY,
    AMBIENT_LABEL_CATEGORY,
    DRONE_CLIP_SUBDIRECTORY,
    DRONE_SOURCE_WAV_NAME,
    FlybyAudioAssetConfig,
    FlybyScene,
    FlybySceneKind,
)
from minimappr.sim.fixture_audio_scenarios import scenario_to_toml

WAV_SUFFIX = ".wav"
COMPANION_SUFFIX = "_drone_only"
# Tetra mic chain of minimappr-sim `MicResponseConfig::default_for(SirithTetra)`
# except the low-pass: TOML cannot spell its `None`, and omitting the key
# selects the phone default; a 20 kHz corner is far above the audibility band.
COMPANION_MIC_RESPONSE_WITHOUT_SELF_NOISE: dict[str, Any] = {
    "highpass_hz": 40.0,
    "highpass_order": 2,
    "lowpass_hz": 20_000.0,
    "lowpass_order": 2,
    "full_scale_db_spl": 120.0,
}


class FlybyDatasetUnavailable(RuntimeError):
    """The git-ignored drone dataset (or enough usable clips in it) is absent: callers skip."""


@dataclass(frozen=True, slots=True)
class MaterialisedFlybyScene:
    scene: FlybyScene
    scenario_path: Path
    # Drone-only render input for the audibility SNR (None for ambient-only).
    companion_scenario_path: Path | None


def load_scene_dictionary(scenario_path: Path) -> dict[str, Any]:
    return tomllib.loads(scenario_path.read_text(encoding="utf-8"))


def _clip_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FlybyDatasetUnavailable(f"dataset directory {directory} is absent")
    return sorted(path for path in directory.iterdir() if path.suffix.lower() == WAV_SUFFIX)


def _read_mono_at_rate(path: Path, output_rate_hz: int) -> np.ndarray:
    samples, rate_hz = soundfile.read(str(path), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    if rate_hz == output_rate_hz:
        return mono
    ratio = Fraction(output_rate_hz, int(rate_hz))
    return resample_poly(mono, ratio.numerator, ratio.denominator)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def select_usable_clips(
    candidates: list[Path], count: int, minimum_seconds: float, config: FlybyAudioAssetConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    """``count`` seeded clips that are long enough and not near-silent, each at unit RMS."""
    minimum_rms = 10.0 ** (config.minimum_clip_rms_dbfs / 20.0)
    selected: list[np.ndarray] = []
    for index in rng.permutation(len(candidates)):
        samples = _read_mono_at_rate(candidates[int(index)], config.output_sample_rate_hz)
        clip_rms = _rms(samples)
        if samples.size < minimum_seconds * config.output_sample_rate_hz or clip_rms < minimum_rms:
            continue
        selected.append(samples / clip_rms)
        if len(selected) == count:
            return selected
    raise FlybyDatasetUnavailable(f"only {len(selected)} usable clips of {count} needed among {len(candidates)}")


def crossfade_cycle(clips: list[np.ndarray], total_samples: int, crossfade_samples: int) -> np.ndarray:
    """Cycle ``clips`` with equal-power crossfades until ``total_samples`` long.

    Equal-power (sine/cosine) ramps keep the level of uncorrelated clips
    constant through each join."""
    if not clips:
        raise ValueError("crossfade_cycle needs at least one clip")
    if any(clip.size <= 2 * crossfade_samples for clip in clips):
        raise ValueError("every clip must be longer than two crossfades")
    phase = np.linspace(0.0, 0.5 * math.pi, crossfade_samples, endpoint=False) if crossfade_samples else np.zeros(0)
    fade_in, fade_out = np.sin(phase), np.cos(phase)
    output = clips[0].copy()
    index = 1
    while output.size < total_samples:
        clip = clips[index % len(clips)]
        index += 1
        if crossfade_samples:
            output[-crossfade_samples:] = output[-crossfade_samples:] * fade_out + clip[:crossfade_samples] * fade_in
        output = np.concatenate([output, clip[crossfade_samples:]])
    return output[:total_samples]


def level_segments_to_unit_rms(samples: np.ndarray, segment_samples: int) -> np.ndarray:
    """Scale each ``segment_samples`` block to unit RMS (the simulator's per-emission normalisation, done up front)."""
    levelled = samples.copy()
    for start in range(0, levelled.size, segment_samples):
        block = levelled[start : start + segment_samples]
        block_rms = _rms(block)
        if block_rms > 0.0:
            levelled[start : start + segment_samples] = block / block_rms
    return levelled


def _write_wav(path: Path, samples: np.ndarray, rate_hz: int) -> None:
    # Unit-RMS audio peaks above 1; float WAV keeps it unclipped (the simulator rescales).
    soundfile.write(str(path), samples.astype(np.float32), rate_hz, subtype="FLOAT")


def write_flyby_source_wavs(
    asset_directory: Path, dataset_directory: Path, duration_seconds: float, config: FlybyAudioAssetConfig
) -> None:
    """Write the drone stream and the ambient beds every gate scene references."""
    asset_directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.selection_seed)
    rate_hz = config.output_sample_rate_hz
    total_samples = int(round(duration_seconds * rate_hz))
    crossfade_samples = int(round(config.crossfade_seconds * rate_hz))
    drone_clips = select_usable_clips(
        _clip_paths(dataset_directory / DRONE_CLIP_SUBDIRECTORY),
        config.drone_clip_pool_size,
        config.minimum_drone_clip_seconds,
        config,
        rng,
    )
    drone_stream = crossfade_cycle(drone_clips, total_samples, crossfade_samples)
    segment_samples = int(round(config.drone_emission_segment_seconds * rate_hz))
    _write_wav(asset_directory / DRONE_SOURCE_WAV_NAME, level_segments_to_unit_rms(drone_stream, segment_samples), rate_hz)
    ambient_candidates = _clip_paths(dataset_directory / AMBIENT_CLIP_SUBDIRECTORY)
    for bed_index in range(config.ambient_bed_count):
        bed_clips = select_usable_clips(
            ambient_candidates, config.ambient_clips_per_bed, config.minimum_ambient_clip_seconds, config, rng
        )
        bed = crossfade_cycle(bed_clips, total_samples, crossfade_samples)
        _write_wav(asset_directory / AMBIENT_BED_WAV_NAME_TEMPLATE.format(index=bed_index), bed, rate_hz)


def split_moving_emissions_into_segments(scene: dict[str, Any], segment_seconds: float) -> dict[str, Any]:
    """Replace each moving source's WAV calls by back-to-back ``segment_seconds`` emissions.

    Segment k plays the same file from ``trim_start + k * segment`` for one
    segment, starting ``k * segment`` after the call, so the samples abut."""
    split = copy.deepcopy(scene)
    for source in split.get("sources", []):
        if not source.get("trajectory"):
            continue
        segmented_calls = []
        for call in source.get("calls", []):
            generator = call["generator"]
            if generator.get("kind") != "wav_file" or generator.get("max_duration_s") is None:
                raise ValueError(f"moving source {source['individual_id']}: only bounded wav_file calls can be segmented")
            call_seconds = float(generator["max_duration_s"])
            segment_count = math.ceil(call_seconds / segment_seconds - 1e-9)
            for segment_index in range(segment_count):
                offset_seconds = segment_index * segment_seconds
                segmented_calls.append(
                    {
                        **{key: value for key, value in call.items() if key not in ("generator", "start_s")},
                        "start_s": float(call["start_s"]) + offset_seconds,
                        "generator": {
                            **generator,
                            "trim_start_s": float(generator.get("trim_start_s", 0.0)) + offset_seconds,
                            "max_duration_s": min(segment_seconds, call_seconds - offset_seconds),
                        },
                    }
                )
        source["calls"] = segmented_calls
    return split


def drone_only_companion(scene: dict[str, Any], config: FlybyAudioAssetConfig) -> dict[str, Any]:
    """The scene with only its non-ambient sources and near-silent mics (drone power reference)."""
    companion = copy.deepcopy(scene)
    companion["name"] = f"{scene['name']}{COMPANION_SUFFIX}"
    companion["sources"] = [
        source for source in companion.get("sources", []) if source.get("label_category") != AMBIENT_LABEL_CATEGORY
    ]
    companion["ambient_noise"] = {**companion.get("ambient_noise", {}), "enabled": False}
    for device in companion["devices"]:
        device["mic_response"] = {
            **COMPANION_MIC_RESPONSE_WITHOUT_SELF_NOISE,
            "self_noise_db_spl": config.companion_mic_self_noise_db_spl,
        }
    return companion


def materialise_flyby_scene(
    scene: FlybyScene, asset_directory: Path, config: FlybyAudioAssetConfig
) -> MaterialisedFlybyScene:
    """Write the segmented scene (and, for a flyby, its companion) into ``asset_directory``."""
    dictionary = split_moving_emissions_into_segments(
        load_scene_dictionary(scene.scenario_path), config.drone_emission_segment_seconds
    )
    scenario_path = asset_directory / f"{scene.name}.toml"
    scenario_path.write_text(scenario_to_toml(dictionary), encoding="utf-8")
    companion_path = None
    if scene.kind is FlybySceneKind.FLYBY:
        companion_path = asset_directory / f"{scene.name}{COMPANION_SUFFIX}.toml"
        companion_path.write_text(scenario_to_toml(drone_only_companion(dictionary, config)), encoding="utf-8")
    return MaterialisedFlybyScene(scene=scene, scenario_path=scenario_path, companion_scenario_path=companion_path)
