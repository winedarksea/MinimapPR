"""Streaming Silero VAD (ONNX): per-stream state, resampling from the capture rate.

Silero v5/v6 runs on 512-sample windows at 16 kHz with a recurrent state and
64 samples of left context from the previous window (the official
``OnnxWrapper`` contract). Each stream (one per node) owns its state, context
and resampler, so streams never share recurrent state.

The resampler is a causal polyphase FIR; its group delay is reported through
:meth:`SileroVadStream.model_sample_to_capture_position`, so callers map a VAD
window back to capture-rate sample positions (and from there to packet time)
without a hidden timing offset.

Model lookup (first hit wins, the tier used is returned, never guessed):
1. ``MINIMAPPR_SPEECH_VAD_MODEL_PATH`` (the Settings env var for
   ``speech_vad_model_path``) - must exist;
2. the configured ``speech_vad_model_path`` (relative paths: cwd, then the
   repo root - the default is the repo's ``data/models/silero_vad.onnx``);
3. ``~/.cache/minimappr/models/silero_vad.onnx`` (``scripts/fetch_silero_vad.py``
   default destination) - only when the configured path is the default.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import firwin

from minimappr.classifiers.onnxruntime_loading import import_onnxruntime

SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE = "MINIMAPPR_SPEECH_VAD_MODEL_PATH"
SILERO_VAD_MODEL_FILE_NAME = "silero_vad.onnx"
SILERO_VAD_DEFAULT_CONFIGURED_PATH = Path("data/models") / SILERO_VAD_MODEL_FILE_NAME
SILERO_VAD_USER_CACHE_DIRECTORY = Path.home() / ".cache" / "minimappr" / "models"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

MODEL_LOOKUP_TIER_ENVIRONMENT = "environment_variable"
MODEL_LOOKUP_TIER_CONFIGURED = "configured_path"
MODEL_LOOKUP_TIER_USER_CACHE = "user_cache"


class SileroVadModelUnavailableError(FileNotFoundError):
    """No model file at any lookup tier (run ``scripts/fetch_silero_vad.py``)."""


@dataclass(frozen=True, slots=True)
class ResolvedSileroVadModelPath:
    path: Path
    lookup_tier: str


def resolve_silero_vad_model_path(
    configured_path: Path | str = SILERO_VAD_DEFAULT_CONFIGURED_PATH,
    *,
    user_cache_directory: Path = SILERO_VAD_USER_CACHE_DIRECTORY,
) -> ResolvedSileroVadModelPath:
    environment_value = os.getenv(SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE)
    configured = Path(configured_path)
    if environment_value:
        environment_path = Path(environment_value).expanduser()
        if not environment_path.is_file():
            raise SileroVadModelUnavailableError(
                f"{SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE}={environment_value} does not exist"
            )
        return ResolvedSileroVadModelPath(environment_path, MODEL_LOOKUP_TIER_ENVIRONMENT)
    searched: list[Path] = []
    configured = configured.expanduser()
    candidates = [configured] if configured.is_absolute() else [Path.cwd() / configured, _REPOSITORY_ROOT / configured]
    for candidate in candidates:
        searched.append(candidate)
        if candidate.is_file():
            return ResolvedSileroVadModelPath(candidate, MODEL_LOOKUP_TIER_CONFIGURED)
    # An explicitly configured non-default path is never silently swapped for the cache copy.
    if configured == SILERO_VAD_DEFAULT_CONFIGURED_PATH:
        cache_candidate = user_cache_directory / SILERO_VAD_MODEL_FILE_NAME
        searched.append(cache_candidate)
        if cache_candidate.is_file():
            return ResolvedSileroVadModelPath(cache_candidate, MODEL_LOOKUP_TIER_USER_CACHE)
    raise SileroVadModelUnavailableError(
        "Silero VAD model not found (run scripts/fetch_silero_vad.py); searched: "
        + ", ".join(str(path) for path in searched)
    )


@dataclass(frozen=True, slots=True)
class SileroVadInferenceConfig:
    """Model contract constants (Silero v5/v6 at 16 kHz) and resampler design."""

    model_sample_rate_hz: int = 16_000
    window_samples: int = 512
    # Left context prepended to every window (official wrapper: 64 at 16 kHz).
    context_samples: int = 64
    recurrent_state_width: int = 128
    # One ORT thread: many nodes share one worker thread; ORT's own pool would
    # oversubscribe the cores the ingest path needs.
    onnx_intra_op_threads: int = 1
    onnx_inter_op_threads: int = 1
    # Polyphase low-pass: taps per side per decimation/interpolation factor.
    resampler_half_length_per_factor: int = 16
    # Cutoff as a fraction of the lower Nyquist (transition band below it).
    resampler_cutoff_fraction_of_nyquist: float = 0.9
    resampler_kaiser_beta: float = 5.0
    # MEMS tetra full scale ~120 dB SPL: ~60 dB SPL speech -> ~-60 dBFS; Silero expects ~-30 dBFS.
    # Applied only to the VAD's copy (clipped to full scale); extraction and STT read the buffer.
    input_gain_db: float = 30.0


class StreamingRationalResampler:
    """Causal polyphase resampler by L/M with state across chunks.

    Output ``m`` sits at upsampled index ``m*M``; with a linear-phase filter of
    ``N`` taps it represents input position ``(m*M - (N-1)/2) / L``.
    Output m = sum_t h[p + t*L] * x[floor(m*M/L) - t] with phase p = m*M mod L.
    """

    def __init__(self, input_sample_rate_hz: int, output_sample_rate_hz: int, config: SileroVadInferenceConfig) -> None:
        if input_sample_rate_hz <= 0 or output_sample_rate_hz <= 0:
            raise ValueError("sample rates must be positive")
        common_divisor = math.gcd(int(input_sample_rate_hz), int(output_sample_rate_hz))
        self.upsample_factor = int(output_sample_rate_hz) // common_divisor
        self.downsample_factor = int(input_sample_rate_hz) // common_divisor
        self.is_passthrough = self.upsample_factor == 1 and self.downsample_factor == 1
        largest_factor = max(self.upsample_factor, self.downsample_factor)
        tap_count = 1 if self.is_passthrough else 2 * config.resampler_half_length_per_factor * largest_factor + 1
        if self.is_passthrough:
            taps = np.ones(1, dtype=np.float64)
        else:
            taps = firwin(
                tap_count,
                config.resampler_cutoff_fraction_of_nyquist / largest_factor,
                window=("kaiser", config.resampler_kaiser_beta),
            ) * self.upsample_factor
        self.group_delay_upsampled = (tap_count - 1) / 2.0
        self._taps_per_phase = int(math.ceil(tap_count / self.upsample_factor))
        padded = np.zeros(self._taps_per_phase * self.upsample_factor, dtype=np.float64)
        padded[:tap_count] = taps
        # phase p row t = h[p + t*L]; output = sum_t row[t] * x[i0 - t].
        polyphase_taps = padded.reshape(self._taps_per_phase, self.upsample_factor).T
        # Reversed so a window of inputs in time order dots straight onto it.
        self._reversed_polyphase_taps = np.ascontiguousarray(polyphase_taps[:, ::-1], dtype=np.float32)
        self._history = np.zeros(self._taps_per_phase - 1, dtype=np.float32)
        self._input_samples_seen = 0
        self._next_output_index = 0

    def output_index_to_input_position(self, output_index: float) -> float:
        return (output_index * self.downsample_factor - self.group_delay_upsampled) / self.upsample_factor

    def process(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        samples = np.asarray(samples, dtype=np.float32)
        if self.is_passthrough:
            self._input_samples_seen += samples.size
            self._next_output_index += samples.size
            return samples.copy()
        history_length = self._history.size
        joined = np.concatenate([self._history, samples])
        first_input_index_in_joined = self._input_samples_seen - history_length
        self._input_samples_seen += samples.size
        # Output m is ready once input floor(m*M/L) has arrived.
        last_ready_output = (self._input_samples_seen * self.upsample_factor - 1) // self.downsample_factor
        output_count = max(0, last_ready_output + 1 - self._next_output_index)
        output = np.empty(output_count, dtype=np.float32)
        # Sliding windows of T inputs: row k = joined[k : k+T]. The zero-filled
        # initial history stands for pre-stream silence, so rows never start
        # before the joined buffer.
        input_windows = np.lib.stride_tricks.sliding_window_view(joined, self._taps_per_phase)
        # Outputs m and m+L share a phase and sit M inputs apart, so each phase
        # class is one strided matrix-vector product.
        for class_offset in range(min(self.upsample_factor, output_count)):
            first_output_index = self._next_output_index + class_offset
            upsampled_position = first_output_index * self.downsample_factor
            phase = upsampled_position % self.upsample_factor
            newest_input_in_joined = upsampled_position // self.upsample_factor - first_input_index_in_joined
            first_row = newest_input_in_joined - (self._taps_per_phase - 1)
            class_count = len(range(class_offset, output_count, self.upsample_factor))
            rows = input_windows[first_row : first_row + (class_count - 1) * self.downsample_factor + 1 : self.downsample_factor]
            output[class_offset :: self.upsample_factor] = rows @ self._reversed_polyphase_taps[phase]
        self._next_output_index += output_count
        if history_length:
            self._history = joined[-history_length:].copy()
        return output


@dataclass(frozen=True, slots=True)
class SpeechProbabilityWindows:
    """Probabilities for consecutive model windows; ``first_window_index`` counts
    windows since the stream started."""

    first_window_index: int
    probabilities: NDArray[np.float32]


class SileroVadStream:
    """One audio stream's recurrent state, context, resampler and pending samples."""

    def __init__(self, capture_sample_rate_hz: int, config: SileroVadInferenceConfig) -> None:
        self.capture_sample_rate_hz = int(capture_sample_rate_hz)
        self.config = config
        self.resampler = StreamingRationalResampler(self.capture_sample_rate_hz, config.model_sample_rate_hz, config)
        self.recurrent_state = np.zeros((2, 1, config.recurrent_state_width), dtype=np.float32)
        self.context = np.zeros((1, config.context_samples), dtype=np.float32)
        self.pending_model_rate_samples = np.zeros(0, dtype=np.float32)
        self.windows_processed = 0

    def model_sample_to_capture_position(self, model_sample_index: float) -> float:
        """Capture-rate sample position (since the stream start) of a model-rate sample."""
        return self.resampler.output_index_to_input_position(model_sample_index)

    def window_start_capture_position(self, window_index: int) -> float:
        return self.model_sample_to_capture_position(window_index * self.config.window_samples)


class SileroVadModel:
    """Owns the ONNX session; streams carry all per-stream state. Not thread-safe
    per stream: feed one stream from one thread at a time."""

    def __init__(self, model_path: Path, config: SileroVadInferenceConfig | None = None) -> None:
        ort = import_onnxruntime()
        self.config = config or SileroVadInferenceConfig()
        self.model_path = Path(model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.config.onnx_intra_op_threads
        options.inter_op_num_threads = self.config.onnx_inter_op_threads
        self._session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"])
        input_names = {model_input.name for model_input in self._session.get_inputs()}
        if input_names != {"input", "state", "sr"}:
            raise ValueError(f"{self.model_path}: unexpected Silero VAD inputs {sorted(input_names)} (need v5/v6 model)")
        self._model_sample_rate = np.array(self.config.model_sample_rate_hz, dtype=np.int64)

    def new_stream(self, capture_sample_rate_hz: int) -> SileroVadStream:
        return SileroVadStream(capture_sample_rate_hz, self.config)

    def speech_probabilities(self, stream: SileroVadStream, capture_samples: NDArray[np.float32]) -> SpeechProbabilityWindows:
        """Gain, resample, then run every complete window; leftovers wait for the next call."""
        linear_gain = np.float32(10.0 ** (self.config.input_gain_db / 20.0))
        gained_samples = np.clip(np.asarray(capture_samples, dtype=np.float32) * linear_gain, -1.0, 1.0)
        model_rate = stream.resampler.process(gained_samples)
        pending = np.concatenate([stream.pending_model_rate_samples, model_rate]) if model_rate.size else stream.pending_model_rate_samples
        window_samples = self.config.window_samples
        window_count = pending.size // window_samples
        first_window_index = stream.windows_processed
        probabilities = np.empty(window_count, dtype=np.float32)
        for window_offset in range(window_count):
            window = pending[window_offset * window_samples : (window_offset + 1) * window_samples][None, :]
            model_input = np.concatenate([stream.context, window], axis=1)
            output, stream.recurrent_state = self._session.run(
                None, {"input": model_input, "state": stream.recurrent_state, "sr": self._model_sample_rate}
            )
            stream.context = model_input[:, -self.config.context_samples :]
            probabilities[window_offset] = float(output[0, 0])
        stream.pending_model_rate_samples = pending[window_count * window_samples :].copy()
        stream.windows_processed += window_count
        return SpeechProbabilityWindows(first_window_index=first_window_index, probabilities=probabilities)
