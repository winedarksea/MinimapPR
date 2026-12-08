"""Synthetic swept-sine calibration bundles of a tetra at a known yaw (heading-calibration tests)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from minimappr.calibration.sweep_direct_path_arrivals import exponential_sine_sweep
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import NodeOrientation
from tests.tetra_geometry_fixtures import TETRA_SENSOR_OFFSETS_M

SYNTHETIC_NODE_ID = "tetra-synthetic"
SYNTHETIC_TRUE_YAW_DEG = 104.0
SYNTHETIC_SPEED_OF_SOUND_MPS = 343.0
REFERENCE_SAMPLE_RATE_HZ = 48_000
BUNDLE_SAMPLE_RATE_HZ = 32_000
SWEEP_STARTS_SECONDS = (0.3, 0.9, 1.5)
RECORDING_SECONDS = 2.2
# A wall reflection louder than the direct path, from the image source behind a
# wall this far beyond the source along x: it arrives later and from another
# direction, so timing it instead of the first arrival gives a wrong bearing.
WALL_BEYOND_SOURCE_M = 1.0
REFLECTION_GAIN = 1.6
NOISE_STANDARD_DEVIATION = 1e-4
PEAK_AMPLITUDE = 0.25


def synthetic_reference_sweep() -> np.ndarray:
    return exponential_sine_sweep(
        sample_rate_hz=REFERENCE_SAMPLE_RATE_HZ,
        duration_seconds=0.25,
        start_frequency_hz=300.0,
        end_frequency_hz=12_000.0,
        fade_seconds=0.01,
        amplitude=0.7,
    )


def true_arrival_delays_s(source_position_m: tuple[float, float, float]) -> np.ndarray:
    orientation = NodeOrientation(yaw_deg=SYNTHETIC_TRUE_YAW_DEG)
    mics = [sensor_world_position_m((0.0, 0.0, 0.0), orientation, offset) for offset in TETRA_SENSOR_OFFSETS_M]
    return np.array([np.linalg.norm(np.asarray(source_position_m) - mic) for mic in mics]) / SYNTHETIC_SPEED_OF_SOUND_MPS


def write_synthetic_bundle(
    bundle_dir: Path,
    source_position_m: tuple[float, float, float],
    *,
    channel_timing_error_s: np.ndarray | None = None,
    seed: int = 0,
    reflection_gain: float = REFLECTION_GAIN,
    pitch_deg: float = 0.0,
    wall_beyond_source_m: float = WALL_BEYOND_SOURCE_M,
) -> Path:
    """A bundle directory whose one tetra hears the reference sweep from ``source_position_m``."""
    delays = true_arrival_delays_s(source_position_m)
    away_from_node = 1.0 if source_position_m[0] >= 0.0 else -1.0
    image_source_m = (
        source_position_m[0] + 2.0 * away_from_node * wall_beyond_source_m,
        source_position_m[1],
        source_position_m[2],
    )
    reflection_delays = true_arrival_delays_s(image_source_m)
    if channel_timing_error_s is not None:
        delays = delays + channel_timing_error_s
    sweep = resample_poly(synthetic_reference_sweep(), BUNDLE_SAMPLE_RATE_HZ, REFERENCE_SAMPLE_RATE_HZ)
    sample_count = int(RECORDING_SECONDS * BUNDLE_SAMPLE_RATE_HZ)
    fft_length = 1 << int(np.ceil(np.log2(sample_count + sweep.shape[0])))
    frequencies = np.fft.rfftfreq(fft_length, 1.0 / BUNDLE_SAMPLE_RATE_HZ)
    sweep_spectrum = np.fft.rfft(sweep, fft_length)
    channels = []
    for delay_s, reflection_delay_s in zip(delays, reflection_delays):
        arrivals = np.zeros(frequencies.shape[0], dtype=np.complex128)
        for start_s in SWEEP_STARTS_SECONDS:
            arrivals += np.exp(-2j * np.pi * frequencies * (start_s + delay_s))
            arrivals += reflection_gain * np.exp(-2j * np.pi * frequencies * (start_s + reflection_delay_s))
        channels.append(np.fft.irfft(sweep_spectrum * arrivals, fft_length)[:sample_count])
    audio = np.stack(channels, axis=1)
    audio *= PEAK_AMPLITUDE / np.abs(audio).max()
    audio += np.random.default_rng(seed).normal(0.0, NOISE_STANDARD_DEVIATION, audio.shape)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "audio").mkdir(exist_ok=True)
    audio_file = f"audio/{SYNTHETIC_NODE_ID}.wav"
    soundfile.write(bundle_dir / audio_file, audio, BUNDLE_SAMPLE_RATE_HZ, subtype="PCM_16")
    manifest = {
        "schema_version": 1,
        "kind": "minimappr_calibration_bundle",
        "nodes": [
            {
                "node_id": SYNTHETIC_NODE_ID,
                "node_type": "sirith_tetra",
                "audio_file": audio_file,
                "sample_rate_hz": BUNDLE_SAMPLE_RATE_HZ,
                "sensor_offsets_m": [list(offset) for offset in TETRA_SENSOR_OFFSETS_M],
                "orientation": {"yaw_deg": 0.0, "pitch_deg": pitch_deg, "roll_deg": 0.0},
            }
        ],
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir
