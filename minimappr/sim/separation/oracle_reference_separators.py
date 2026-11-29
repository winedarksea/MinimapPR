"""Oracle reference separators and the pluggable separator interface for the scoreboard.

Interface contract (``SceneSeparator``): ``separator(mixture, ground_truth) -> {source_id: estimate}``
- ``mixture``: the node's recorded multichannel audio, float ``(n_channels, n_frames)``, full scale.
- ``ground_truth``: ``SeparationSceneGroundTruth`` (stems, array geometry, trajectories). A blind
  separator may only read the array geometry and the trajectories (what the live system gets from
  localization); oracle separators also read the stems, and say so in their name.
- Returns one mono ``float`` estimate of length ``n_frames`` per ``scored_source_ids`` entry,
  time-aligned to the source's image at ``reference_channel`` (scoring is scale invariant but not
  delay invariant).

Adding a separator is one entry: a callable in ``BUILT_IN_SEPARATORS``, or a lazily imported
``"module:attribute"`` in ``EXTERNAL_SEPARATOR_ENTRY_POINTS`` (modules that may not exist yet are
reported as unavailable with the import error, never silently skipped).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import signal as scipy_signal

from minimappr.sim.separation.stem_bundle import StemBundle


@dataclass(frozen=True)
class SeparationSceneGroundTruth:
    """What a separator may know about one rendered scene at one node.

    ``sensor_positions_m`` are absolute site-ENU mic positions, row i = mixture channel i.
    Sample 0 of the mixture is session time ``audio_start_session_seconds`` (trajectory clock).
    """

    stem_bundle: StemBundle
    node_id: str
    scored_source_ids: tuple[str, ...]
    reference_channel: int
    sensor_positions_m: np.ndarray
    speed_of_sound_mps: float
    sample_rate_hz: int
    audio_start_session_seconds: float = 0.0


SceneSeparator = Callable[[np.ndarray, SeparationSceneGroundTruth], dict[str, np.ndarray]]


class SeparatorUnavailableError(RuntimeError):
    """A registered separator could not be loaded (module missing, attribute missing, ...)."""


@dataclass(frozen=True)
class OracleSeparatorConfig:
    """STFT and mask parameters of the oracle baselines.

    - 1024-point Hann frames with 75 % overlap at 48 kHz (21 ms / 5.3 ms): resolves song notes
      while keeping the narrowband steering approximation exact for a 5 cm array.
    - ``ratio_mask_power_exponent``: IRM = (|S_k|^2 / sum_j |S_j|^2) ** exponent; 0.5 is the
      common "square-root Wiener" IRM.
    - ``binary_mask_local_snr_threshold_db``: IBM keeps a bin when the target exceeds the sum of
      everything else by this much.
    """

    stft_frame_length: int = 1024
    stft_hop_length: int = 256
    stft_window: str = "hann"
    ratio_mask_power_exponent: float = 0.5
    binary_mask_local_snr_threshold_db: float = 0.0
    mask_denominator_floor: float = 1e-30


DEFAULT_ORACLE_SEPARATOR_CONFIG = OracleSeparatorConfig()


def _stft(audio: np.ndarray, sample_rate_hz: int, config: OracleSeparatorConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequencies_hz, frame_times_s, spectra = scipy_signal.stft(
        audio,
        fs=sample_rate_hz,
        window=config.stft_window,
        nperseg=config.stft_frame_length,
        noverlap=config.stft_frame_length - config.stft_hop_length,
        boundary="zeros",
        padded=True,
    )
    return frequencies_hz, frame_times_s, spectra


def _istft(spectra: np.ndarray, sample_rate_hz: int, frame_count: int, config: OracleSeparatorConfig) -> np.ndarray:
    _, audio = scipy_signal.istft(
        spectra,
        fs=sample_rate_hz,
        window=config.stft_window,
        nperseg=config.stft_frame_length,
        noverlap=config.stft_frame_length - config.stft_hop_length,
        boundary=True,
    )
    audio = np.asarray(audio, dtype=np.float64)
    if audio.shape[-1] < frame_count:
        audio = np.pad(audio, (0, frame_count - audio.shape[-1]))
    return audio[:frame_count]


def passthrough_reference_mic(mixture: np.ndarray, ground_truth: SeparationSceneGroundTruth) -> dict[str, np.ndarray]:
    """No separation: every source's estimate is the reference-mic mixture (the 0 dB anchor)."""
    reference = np.asarray(mixture[ground_truth.reference_channel], dtype=np.float64)
    return {source_id: reference.copy() for source_id in ground_truth.scored_source_ids}


def _reference_channel_stem_spectra(
    ground_truth: SeparationSceneGroundTruth, config: OracleSeparatorConfig
) -> dict[str, np.ndarray]:
    """STFT of every stem (sources + background noise) at the reference channel."""
    bundle, node_id, channel = ground_truth.stem_bundle, ground_truth.node_id, ground_truth.reference_channel
    stems = {source_id: bundle.source_stem(node_id, source_id)[channel] for source_id in bundle.node_source_ids(node_id)}
    residual = bundle.residual_stem(node_id)
    if residual is not None:
        stems[bundle.layout.background_noise_stem_id] = residual[channel]
    return {key: _stft(stem, ground_truth.sample_rate_hz, config)[2] for key, stem in stems.items()}


def _apply_oracle_masks(
    mixture: np.ndarray,
    ground_truth: SeparationSceneGroundTruth,
    config: OracleSeparatorConfig,
    mask_from_powers: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> dict[str, np.ndarray]:
    stem_spectra = _reference_channel_stem_spectra(ground_truth, config)
    stem_powers = {key: np.abs(spectrum) ** 2 for key, spectrum in stem_spectra.items()}
    total_power = np.sum(np.stack(list(stem_powers.values())), axis=0)
    reference = np.asarray(mixture[ground_truth.reference_channel], dtype=np.float64)
    mixture_spectrum = _stft(reference, ground_truth.sample_rate_hz, config)[2]
    frame_count = reference.shape[-1]
    return {
        source_id: _istft(
            mask_from_powers(stem_powers[source_id], total_power) * mixture_spectrum,
            ground_truth.sample_rate_hz,
            frame_count,
            config,
        )
        for source_id in ground_truth.scored_source_ids
    }


def make_ideal_ratio_mask_separator(config: OracleSeparatorConfig = DEFAULT_ORACLE_SEPARATOR_CONFIG) -> SceneSeparator:
    """Oracle IRM from the stems, applied to the reference-mic mixture (upper bound for masking)."""

    def ratio_mask(target_power: np.ndarray, total_power: np.ndarray) -> np.ndarray:
        return (target_power / np.maximum(total_power, config.mask_denominator_floor)) ** config.ratio_mask_power_exponent

    def ideal_ratio_mask(mixture: np.ndarray, ground_truth: SeparationSceneGroundTruth) -> dict[str, np.ndarray]:
        return _apply_oracle_masks(mixture, ground_truth, config, ratio_mask)

    return ideal_ratio_mask


def make_ideal_binary_mask_separator(config: OracleSeparatorConfig = DEFAULT_ORACLE_SEPARATOR_CONFIG) -> SceneSeparator:
    """Oracle IBM: keep a bin when the target beats everything else by the local-SNR threshold."""
    threshold_ratio = 10.0 ** (config.binary_mask_local_snr_threshold_db / 10.0)

    def binary_mask(target_power: np.ndarray, total_power: np.ndarray) -> np.ndarray:
        return (target_power > threshold_ratio * (total_power - target_power)).astype(np.float64)

    def ideal_binary_mask(mixture: np.ndarray, ground_truth: SeparationSceneGroundTruth) -> dict[str, np.ndarray]:
        return _apply_oracle_masks(mixture, ground_truth, config, binary_mask)

    return ideal_binary_mask


def source_positions_at_times(
    ground_truth: SeparationSceneGroundTruth, source_id: str, session_times_s: np.ndarray
) -> np.ndarray:
    """True ENU position ``(n_times, 3)`` of a source, linearly interpolated along its trajectory
    rows and held constant outside them (a stationary source has one row)."""
    rows = ground_truth.stem_bundle.source(source_id).trajectory_rows_seconds()
    return np.stack([np.interp(session_times_s, rows[:, 0], rows[:, axis]) for axis in (1, 2, 3)], axis=-1)


def make_true_direction_delay_and_sum_separator(
    config: OracleSeparatorConfig = DEFAULT_ORACLE_SEPARATOR_CONFIG,
) -> SceneSeparator:
    """Near-field delay-and-sum steered at each source's true (time-varying) position.

    Each channel is advanced by its extra propagation delay relative to the reference mic, so the
    output is aligned with the source's reference-channel image. Uses geometry and trajectories
    only (no stems): the classic non-adaptive beamformer baseline the plan compares against.
    """

    def delay_and_sum_true_direction(mixture: np.ndarray, ground_truth: SeparationSceneGroundTruth) -> dict[str, np.ndarray]:
        audio = np.asarray(mixture, dtype=np.float64)
        frequencies_hz, frame_times_s, spectra = _stft(audio, ground_truth.sample_rate_hz, config)
        session_times_s = frame_times_s + ground_truth.audio_start_session_seconds
        microphones = np.asarray(ground_truth.sensor_positions_m, dtype=np.float64)
        estimates: dict[str, np.ndarray] = {}
        for source_id in ground_truth.scored_source_ids:
            positions = source_positions_at_times(ground_truth, source_id, session_times_s)
            # (channels, frames) propagation delays relative to the reference mic.
            path_lengths_m = np.linalg.norm(positions[np.newaxis, :, :] - microphones[:, np.newaxis, :], axis=-1)
            relative_delays_s = (path_lengths_m - path_lengths_m[ground_truth.reference_channel]) / ground_truth.speed_of_sound_mps
            alignment = np.exp(
                2j * np.pi * frequencies_hz[np.newaxis, :, np.newaxis] * relative_delays_s[:, np.newaxis, :]
            )
            beam_spectrum = np.mean(alignment * spectra, axis=0)
            estimates[source_id] = _istft(beam_spectrum, ground_truth.sample_rate_hz, audio.shape[-1], config)
        return estimates

    return delay_and_sum_true_direction


BUILT_IN_SEPARATORS: dict[str, SceneSeparator] = {
    "passthrough_reference_mic": passthrough_reference_mic,
    "ideal_ratio_mask": make_ideal_ratio_mask_separator(),
    "ideal_binary_mask": make_ideal_binary_mask_separator(),
    "delay_and_sum_true_direction": make_true_direction_delay_and_sum_separator(),
}

# name -> "importable.module:attribute" resolving to a SceneSeparator. Imported only when used.
EXTERNAL_SEPARATOR_ENTRY_POINTS: dict[str, str] = {
    "lcmv_multi_source_extractor": "minimappr.object_render.multi_source_extractor:scoreboard_separator",
}


def registered_separator_names() -> list[str]:
    return [*BUILT_IN_SEPARATORS, *EXTERNAL_SEPARATOR_ENTRY_POINTS]


def resolve_separator(name: str) -> SceneSeparator:
    """The separator registered under ``name``; raises ``SeparatorUnavailableError`` with the cause."""
    if name in BUILT_IN_SEPARATORS:
        return BUILT_IN_SEPARATORS[name]
    if name not in EXTERNAL_SEPARATOR_ENTRY_POINTS:
        raise KeyError(f"unknown separator {name!r}; registered: {registered_separator_names()}")
    module_name, _, attribute_name = EXTERNAL_SEPARATOR_ENTRY_POINTS[name].partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as import_error:
        raise SeparatorUnavailableError(f"{name}: cannot import {module_name} ({import_error})") from import_error
    separator = getattr(module, attribute_name, None)
    if not callable(separator):
        raise SeparatorUnavailableError(f"{name}: {module_name} has no callable {attribute_name!r}")
    return separator
