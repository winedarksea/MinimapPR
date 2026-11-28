"""Source audio of the long-range ladder: a synthetic 30 ms impulse (gunshot
proxy: the repo holds no gunshot recording), a synthetic FM howl, and the
loudest window of each git-ignored coyote recording.

Each source becomes a mono float WAV in the gate's work directory and a
``FixtureBirdClip`` for ``fixture_audio_scenarios.build_distance_ladder_scenario``.
One clip per SNR step: its file name prefix (``short_code``) carries the step,
so the builder's individual ids (``<short_code>-<distance>m``) name the cell.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from minimappr.sim.fixture_audio_scenarios import FixtureBirdClip
from minimappr.sim.long_range_ladder_config import (
    SOURCE_KIND_COYOTE,
    SOURCE_KIND_HOWL,
    SOURCE_KIND_IMPULSE,
    SyntheticSourceConfig,
)

DRONE_DATASET_DIRECTORY_ENVIRONMENT_VARIABLE = "MINIMAPPR_DRONE_DATASET_DIR"
DEFAULT_DRONE_DATASET_DIRECTORY = Path("/Users/colincatlin/Documents-NoCloud/MinimapPR/drone_dataset/wav")
COYOTE_SUBDIRECTORY = "coyote"
# Peak of a written WAV; the simulator renormalises every call to unit active RMS anyway.
WAV_PEAK_AMPLITUDE = 0.9
SNR_STEP_CODE_PREFIX = "snr"


@dataclass(frozen=True)
class LadderSourceClip:
    """One SNR step of one source kind."""

    kind_name: str
    target_snr_db: float
    clip: FixtureBirdClip
    # The recording a coyote clip was cut from (None for synthetic sources).
    source_recording: Path | None = None


def coyote_recordings_directory() -> Path:
    base = Path(os.environ.get(DRONE_DATASET_DIRECTORY_ENVIRONMENT_VARIABLE, str(DEFAULT_DRONE_DATASET_DIRECTORY)))
    return base / COYOTE_SUBDIRECTORY


def available_coyote_recordings(directory: Path | None = None) -> list[Path]:
    """Sorted coyote WAVs; empty when the git-ignored dataset is absent (coyote cells are skipped)."""
    directory = directory or coyote_recordings_directory()
    return sorted(directory.glob("*.wav")) if directory.is_dir() else []


def _edge_ramp(sample_count: int, ramp_samples: int) -> np.ndarray:
    ramp_samples = max(1, min(ramp_samples, sample_count // 2))
    envelope = np.ones(sample_count)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp_samples) / ramp_samples)
    envelope[:ramp_samples] = ramp
    envelope[-ramp_samples:] = ramp[::-1]
    return envelope


def _peak_normalised(signal: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(signal)))
    if peak <= 0.0:
        raise ValueError("source waveform is silent")
    return (WAV_PEAK_AMPLITUDE * signal / peak).astype(np.float32)


def synthetic_impulse(config: SyntheticSourceConfig) -> np.ndarray:
    """Friedlander blast (sharp rise, positive then negative phase) plus a short
    broadband tail, 30 ms in all: a muzzle-blast proxy. Range filtering
    (absorption, ground) is left to the simulator."""
    sample_rate_hz = config.wav_sample_rate_hz
    times = np.arange(int(round(config.impulse_duration_seconds * sample_rate_hz))) / sample_rate_hz
    normalised_time = times / config.impulse_positive_phase_seconds
    blast = (1.0 - normalised_time) * np.exp(-config.impulse_friedlander_decay * normalised_time)
    rng = np.random.default_rng(config.random_seed)
    tail = config.impulse_tail_relative_amplitude * rng.standard_normal(times.size) * np.exp(-times / config.impulse_tail_decay_seconds)
    # Fade only the end: the blast's instantaneous rise is what makes it an impulse.
    fade_samples = max(1, int(config.edge_ramp_seconds * sample_rate_hz / 4))
    fade = np.ones(times.size)
    fade[-fade_samples:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade_samples) / fade_samples)
    return _peak_normalised((blast + tail) * fade)


def synthetic_howl_frequency_track_hz(config: SyntheticSourceConfig, times: np.ndarray) -> np.ndarray:
    """Rise to the peak, hold with vibrato, fall: a coyote-like narrowband howl."""
    rise_end = config.howl_rise_seconds
    fall_start = config.howl_duration_seconds - config.howl_fall_seconds
    frequency = np.where(
        times < rise_end,
        config.howl_start_hz + (config.howl_peak_hz - config.howl_start_hz) * times / rise_end,
        np.where(
            times < fall_start,
            config.howl_peak_hz,
            config.howl_peak_hz + (config.howl_end_hz - config.howl_peak_hz) * (times - fall_start) / config.howl_fall_seconds,
        ),
    )
    return frequency + config.howl_vibrato_depth_hz * np.sin(2.0 * np.pi * config.howl_vibrato_hz * times)


def synthetic_howl(config: SyntheticSourceConfig) -> np.ndarray:
    sample_rate_hz = config.wav_sample_rate_hz
    times = np.arange(int(round(config.howl_duration_seconds * sample_rate_hz))) / sample_rate_hz
    phase = 2.0 * np.pi * np.cumsum(synthetic_howl_frequency_track_hz(config, times)) / sample_rate_hz
    signal = np.sin(phase)
    for harmonic_index, amplitude in enumerate(config.howl_harmonic_amplitudes, start=2):
        signal = signal + amplitude * np.sin(harmonic_index * phase)
    return _peak_normalised(signal * _edge_ramp(times.size, int(config.edge_ramp_seconds * sample_rate_hz)))


def loudest_window(recording: np.ndarray, sample_rate_hz: int, window_seconds: float, hop_seconds: float) -> np.ndarray:
    """The ``window_seconds`` span of a mono recording with the highest energy
    (the call, not the silence around it). A recording shorter than the window is returned whole."""
    window_samples = int(round(window_seconds * sample_rate_hz))
    if recording.size <= window_samples:
        return recording
    hop_samples = max(1, int(round(hop_seconds * sample_rate_hz)))
    cumulative_energy = np.concatenate(([0.0], np.cumsum(recording.astype(np.float64) ** 2)))
    starts = np.arange(0, recording.size - window_samples + 1, hop_samples)
    energies = cumulative_energy[starts + window_samples] - cumulative_energy[starts]
    best_start = int(starts[int(np.argmax(energies))])
    return recording[best_start : best_start + window_samples]


def coyote_clip(recording_path: Path, config: SyntheticSourceConfig) -> tuple[np.ndarray, int]:
    audio, sample_rate_hz = soundfile.read(str(recording_path), dtype="float64", always_2d=True)
    mono = audio.mean(axis=1)
    window = loudest_window(mono, int(sample_rate_hz), config.coyote_clip_seconds, config.coyote_envelope_hop_seconds)
    ramp = _edge_ramp(window.size, int(config.edge_ramp_seconds * sample_rate_hz))
    return _peak_normalised(window * ramp), int(sample_rate_hz)


def snr_step_code(step_index: int) -> str:
    """File-name prefix (``FixtureBirdClip.short_code``) of one SNR step: no underscore inside."""
    return f"{SNR_STEP_CODE_PREFIX}{step_index}"


def _write_clip(directory: Path, step_index: int, kind_name: str, samples: np.ndarray, sample_rate_hz: int) -> FixtureBirdClip:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{snr_step_code(step_index)}_{kind_name}.wav"
    soundfile.write(str(path), samples, sample_rate_hz, subtype="FLOAT")
    return FixtureBirdClip(file_path=path, species=kind_name, scientific_name=kind_name, duration_s=samples.size / sample_rate_hz)


def prepare_source_clips(
    kind_name: str,
    snr_steps_db: tuple[float, ...],
    directory: Path,
    config: SyntheticSourceConfig,
    coyote_recordings: list[Path] | None = None,
) -> list[LadderSourceClip]:
    """One clip per SNR step. Coyote steps rotate through the recordings
    (the step and the recording are confounded; each row names its recording).
    Raises when coyote clips are asked for without recordings (callers skip first)."""
    clips: list[LadderSourceClip] = []
    for step_index, snr_db in enumerate(snr_steps_db):
        recording: Path | None = None
        if kind_name == SOURCE_KIND_IMPULSE:
            samples, sample_rate_hz = synthetic_impulse(config), config.wav_sample_rate_hz
        elif kind_name == SOURCE_KIND_HOWL:
            samples, sample_rate_hz = synthetic_howl(config), config.wav_sample_rate_hz
        elif kind_name == SOURCE_KIND_COYOTE:
            if not coyote_recordings:
                raise FileNotFoundError(f"no coyote recordings under {coyote_recordings_directory()}")
            recording = coyote_recordings[step_index % len(coyote_recordings)]
            samples, sample_rate_hz = coyote_clip(recording, config)
        else:
            raise ValueError(f"unknown ladder source kind {kind_name!r}")
        clip = _write_clip(directory, step_index, kind_name, samples, sample_rate_hz)
        clips.append(LadderSourceClip(kind_name=kind_name, target_snr_db=float(snr_db), clip=clip, source_recording=recording))
    return clips
