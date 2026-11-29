"""Shared helpers for the S1 speech VAD tests: a scripted probability model,
talker-clip ground truth, and the speech-in-noise scene builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.silero_vad import (
    SileroVadInferenceConfig,
    SileroVadModel,
    SileroVadModelUnavailableError,
    SpeechProbabilityWindows,
    resolve_silero_vad_model_path,
)

ROOM_AUDIO_DIRECTORY = Path(__file__).parent / "fixtures" / "room_audio"
TALKER_CLIP_FILE_NAMES = ("talker_a_coleman_i_died_for_beauty.wav", "talker_b_hynes_daffodils.wav")
# Realistic GPS-epoch packet time so ns arithmetic is exercised at full magnitude.
SCENE_BASE_TIME_NS = 1_764_000_000_000_000_000
# Ground truth: 20 ms frames within 35 dB of the clip's loudest frame, in runs of
# >= 3 frames (rejects isolated clicks/breaths at the trimmed clip edges).
GROUND_TRUTH_FRAME_SECONDS = 0.02
GROUND_TRUTH_RELATIVE_THRESHOLD_DB = 35.0
GROUND_TRUTH_MIN_RUN_FRAMES = 3


class ScriptedProbabilityStream:
    """Window = ``window_samples`` capture samples; probability = clipped window mean."""

    def __init__(self, capture_sample_rate_hz: int, window_samples: int) -> None:
        self.capture_sample_rate_hz = capture_sample_rate_hz
        self.window_samples = window_samples
        self.pending = np.zeros(0, dtype=np.float32)
        self.windows_processed = 0

    def window_start_capture_position(self, window_index: int) -> float:
        return float(window_index * self.window_samples)


class ScriptedProbabilityModel:
    """Fake :class:`SpeechProbabilityModel`: feed 1.0 for speech, 0.0 for silence."""

    def __init__(self, window_samples: int = 160, fail_next_call: bool = False) -> None:
        self.window_samples = window_samples
        self.fail_next_call = fail_next_call
        self.streams_created = 0

    def new_stream(self, capture_sample_rate_hz: int) -> ScriptedProbabilityStream:
        self.streams_created += 1
        return ScriptedProbabilityStream(capture_sample_rate_hz, self.window_samples)

    def speech_probabilities(self, stream, capture_samples) -> SpeechProbabilityWindows:
        if self.fail_next_call:
            self.fail_next_call = False
            raise RuntimeError("scripted inference failure")
        pending = np.concatenate([stream.pending, np.asarray(capture_samples, dtype=np.float32)])
        count = pending.size // stream.window_samples
        windows = pending[: count * stream.window_samples].reshape(count, stream.window_samples)
        probabilities = np.clip(windows.mean(axis=1), 0.0, 1.0).astype(np.float32)
        first = stream.windows_processed
        stream.pending = pending[count * stream.window_samples :]
        stream.windows_processed += count
        return SpeechProbabilityWindows(first_window_index=first, probabilities=probabilities)


def load_silero_model_or_skip() -> SileroVadModel:
    try:
        resolved = resolve_silero_vad_model_path()
    except SileroVadModelUnavailableError:
        pytest.skip("Silero VAD model absent (run scripts/fetch_silero_vad.py)")
    pytest.importorskip("onnxruntime")
    return SileroVadModel(resolved.path)


def load_talker_clip(file_name: str) -> tuple[np.ndarray, int]:
    import soundfile

    samples, sample_rate_hz = soundfile.read(ROOM_AUDIO_DIRECTORY / file_name, dtype="float32")
    return samples, int(sample_rate_hz)


def measured_speech_bounds_seconds(samples: np.ndarray, sample_rate_hz: int) -> tuple[float, float]:
    frame = int(GROUND_TRUTH_FRAME_SECONDS * sample_rate_hz)
    frame_count = samples.size // frame
    frame_rms = np.sqrt(np.mean(samples[: frame_count * frame].reshape(frame_count, frame) ** 2, axis=1))
    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    active = frame_db > frame_db.max() - GROUND_TRUTH_RELATIVE_THRESHOLD_DB
    run_starts = np.nonzero(
        np.convolve(active.astype(int), np.ones(GROUND_TRUTH_MIN_RUN_FRAMES, dtype=int), "valid") == GROUND_TRUTH_MIN_RUN_FRAMES
    )[0]
    return run_starts[0] * frame / sample_rate_hz, (run_starts[-1] + GROUND_TRUTH_MIN_RUN_FRAMES) * frame / sample_rate_hz


# The talker clips are studio level; a tetra captures speech ~30 dB lower, and the shipped VAD
# applies SileroVadInferenceConfig.input_gain_db to bring it back. Scenes are built at capture level.
CAPTURE_LEVEL_SCENE_GAIN_DB = -SileroVadInferenceConfig().input_gain_db


@dataclass(frozen=True)
class SpeechInNoiseScene:
    samples: np.ndarray
    sample_rate_hz: int
    # Packet-time (ns) ground-truth voiced spans, one per embedded clip.
    truth_spans_ns: tuple[tuple[int, int], ...]


def build_speech_in_noise_scene(
    *,
    signal_to_noise_db: float | None,
    lead_silence_seconds: float = 2.0,
    gap_seconds: float = 3.0,
    seed: int = 0,
    scene_gain_db: float = CAPTURE_LEVEL_SCENE_GAIN_DB,
) -> SpeechInNoiseScene:
    """Both talker clips (48 kHz) embedded in silence (``None``) or white noise
    at ``signal_to_noise_db`` relative to the speech RMS, scaled by ``scene_gain_db``."""
    clips = [load_talker_clip(name) for name in TALKER_CLIP_FILE_NAMES]
    sample_rate_hz = clips[0][1]
    placements: list[int] = []
    cursor = int(lead_silence_seconds * sample_rate_hz)
    for samples, _ in clips:
        placements.append(cursor)
        cursor += samples.size + int(gap_seconds * sample_rate_hz)
    scene = np.zeros(cursor, dtype=np.float32)
    truth: list[tuple[int, int]] = []
    for (samples, _), placement in zip(clips, placements):
        scene[placement : placement + samples.size] += samples
        onset_s, offset_s = measured_speech_bounds_seconds(samples, sample_rate_hz)
        placement_ns = SCENE_BASE_TIME_NS + round(placement * 1e9 / sample_rate_hz)
        truth.append((placement_ns + round(onset_s * 1e9), placement_ns + round(offset_s * 1e9)))
    if signal_to_noise_db is not None:
        speech_rms = float(np.sqrt(np.mean(np.concatenate([samples for samples, _ in clips]) ** 2)))
        noise = np.random.default_rng(seed).standard_normal(scene.size) * speech_rms * 10 ** (-signal_to_noise_db / 20)
        scene += noise.astype(np.float32)
    scene *= np.float32(10.0 ** (scene_gain_db / 20.0))
    return SpeechInNoiseScene(samples=scene, sample_rate_hz=sample_rate_hz, truth_spans_ns=tuple(truth))


def assert_first_and_last_bounds_within(segments, truth_spans_ns, tolerance_ns: int) -> list[tuple[int, int]]:
    """Each truth span's covering segments: first start / last end within tolerance.
    Returns signed (onset_error_ns, offset_error_ns) per span."""
    errors: list[tuple[int, int]] = []
    for truth_start_ns, truth_end_ns in truth_spans_ns:
        covering = [s for s in segments if s.end_ns > truth_start_ns - tolerance_ns and s.start_ns < truth_end_ns + tolerance_ns]
        assert covering, f"no segment covers truth span {truth_start_ns}..{truth_end_ns}"
        onset_error = covering[0].start_ns - truth_start_ns
        offset_error = covering[-1].end_ns - truth_end_ns
        errors.append((onset_error, offset_error))
        assert abs(onset_error) <= tolerance_ns, f"onset error {onset_error / 1e6:.1f} ms"
        assert abs(offset_error) <= tolerance_ns, f"offset error {offset_error / 1e6:.1f} ms"
    return errors
