"""Tone gate of the T3/T4 alarm detector: when is one steady tone sounding?

Turns a window into a per-frame on/off state that
``classifiers/temporal_alarm.py`` matches against the alarm cadences. It loses
most of the alarms the detector misses, so three choices matter here:

* The tone bins lie one frame bandwidth apart. Wider spacing leaves blind spots
  (at 175 Hz, a tone between two bins lost about 24 dB).
* One bin is followed for the whole window, not the loudest bin per frame: an
  alarm keeps its pitch, and noise in the other bins would fill its pauses.
* The threshold follows the pulse level as well as the noise floor. A threshold
  set by the floor alone keeps the gate on through the pauses whenever the
  background rises by a few dB, or while a loud alarm's echo dies away. Several
  thresholds are offered: echoes also weaken single pulses, which a high one drops.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

_EPSILON = 1e-9
# The pulses fill 37-40 % of a cadence, and still over 20 % of a scan window
# that holds only the three cycles needed: the 20th percentile is background
# and the 90th lies within the pulses.
_BACKGROUND_PERCENTILE = 20.0
_PULSE_PERCENTILE = 90.0
# Reference bins, in tone-band widths beyond each band edge. Close to the band,
# so low-frequency wind and traffic noise does not count against a tone.
_REFERENCE_BIN_OFFSETS_IN_BANDWIDTHS = (0.5, 1.0)
_HIGHEST_REFERENCE_SHARE_OF_SAMPLE_RATE = 0.45


@dataclass(frozen=True, slots=True)
class ToneGateConfig:
    band_low_hz: float
    band_high_hz: float
    frame_seconds: float
    # Turn on / off this far above the background level (energy ratios).
    hysteresis_hi_ratio: float
    hysteresis_lo_ratio: float
    # The highest turn-on level is at least this share of the pulse level (energy).
    # Each further level halves the share; the noise floor bounds them all.
    pulse_level_ratio: float
    level_count: int


@dataclass(frozen=True, slots=True)
class BandEnergy:
    tone_energy: np.ndarray  # frame x tone bin
    reference_energy: np.ndarray  # per frame, strongest reference bin
    tone_hz: np.ndarray  # per tone bin
    hop_seconds: float


@dataclass(frozen=True, slots=True)
class FollowedTone:
    tone_energy: np.ndarray  # per frame, in the followed bin
    reference_energy: np.ndarray  # per frame, strongest reference bin
    background_level: float
    pulse_level: float
    tone_hz: float
    hop_seconds: float


def tone_bin_frequencies_hz(band_low_hz: float, band_high_hz: float, frame_seconds: float) -> np.ndarray:
    """Bins covering the band no more than one frame bandwidth (1/frame) apart."""
    interval_count = max(1, int(np.ceil((band_high_hz - band_low_hz) * frame_seconds - 1e-6)))
    return np.linspace(band_low_hz, band_high_hz, interval_count + 1)


def _reference_frequencies_hz(band_low_hz: float, band_high_hz: float, sample_rate_hz: int) -> np.ndarray:
    """Frequencies beside the band whose energy says how tone-like a pulse is.

    A single bin's noise energy does not shrink with more bins, so tone energy
    against total frame energy would not tell a tone from noise. Against other
    single bins it does: a tone fills only its own.
    """
    bandwidth_hz = band_high_hz - band_low_hz
    offsets_hz = bandwidth_hz * np.array(_REFERENCE_BIN_OFFSETS_IN_BANDWIDTHS)
    candidates = np.concatenate([band_low_hz - offsets_hz, band_high_hz + offsets_hz])
    usable = (candidates > 0.0) & (candidates < _HIGHEST_REFERENCE_SHARE_OF_SAMPLE_RATE * sample_rate_hz)
    return candidates[usable]


def _energy_per_frame_and_bin(
    samples: np.ndarray, sample_rate_hz: int, frequencies_hz: np.ndarray, frame_len: int, hop_len: int
) -> np.ndarray:
    """Hann-windowed frames projected on a cos/sin basis: one matrix product,
    cheaper than an FFT for this few bins."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_len)[::hop_len]
    # Single precision halves the cost; its rounding is about 130 dB below the loudest sound.
    windowed = frames.astype(np.float32) * np.hanning(frame_len).astype(np.float32)
    sample_index = np.arange(frame_len, dtype=np.float64)
    angles = 2.0 * np.pi * frequencies_hz[:, None] * sample_index[None, :] / sample_rate_hz
    basis = np.concatenate([np.cos(angles), np.sin(angles)], axis=0).T.astype(np.float32)
    projection = (windowed @ basis).astype(np.float64)
    bin_count = frequencies_hz.size
    return projection[:, :bin_count] ** 2 + projection[:, bin_count:] ** 2


def _hysteresis_state(envelope: np.ndarray, turn_on_level: float, turn_off_level: float) -> np.ndarray:
    """On from ``turn_on_level``, off below ``turn_off_level``: no chatter at pulse edges."""
    may_turn_on = (envelope >= turn_on_level).tolist()
    may_stay_on = (envelope >= turn_off_level).tolist()
    state = np.zeros(envelope.size, dtype=bool)
    on = False
    for frame, (turns_on, stays_on) in enumerate(zip(may_turn_on, may_stay_on)):
        on = stays_on if on else turns_on
        state[frame] = on
    return state


def band_energy(samples: np.ndarray, sample_rate_hz: int, config: ToneGateConfig) -> BandEnergy | None:
    """Energy per frame in the tone and reference bins; None when shorter than one frame."""
    frame_len = max(8, int(round(config.frame_seconds * sample_rate_hz)))
    hop_len = max(1, frame_len // 2)
    if samples.size < frame_len:
        return None
    tone_hz = tone_bin_frequencies_hz(config.band_low_hz, config.band_high_hz, frame_len / sample_rate_hz)
    reference_hz = _reference_frequencies_hz(config.band_low_hz, config.band_high_hz, sample_rate_hz)
    energy = _energy_per_frame_and_bin(
        samples, sample_rate_hz, np.concatenate([tone_hz, reference_hz]), frame_len, hop_len
    )
    return BandEnergy(
        tone_energy=energy[:, : tone_hz.size],
        # The strongest, not the mean: broadband bursts then stay below 1.
        reference_energy=np.max(energy[:, tone_hz.size :], axis=1),
        tone_hz=tone_hz,
        hop_seconds=hop_len / sample_rate_hz,
    )


def follow_steady_tone(band: BandEnergy) -> FollowedTone:
    """Follow the band's clearest pulsing tone."""
    background_levels, pulse_levels = (
        np.percentile(band.tone_energy, [_BACKGROUND_PERCENTILE, _PULSE_PERCENTILE], axis=0) + _EPSILON
    )
    followed_bin = int(np.argmax(pulse_levels / background_levels))
    return FollowedTone(
        tone_energy=band.tone_energy[:, followed_bin],
        reference_energy=band.reference_energy,
        background_level=float(background_levels[followed_bin]),
        pulse_level=float(pulse_levels[followed_bin]),
        tone_hz=float(band.tone_hz[followed_bin]),
        hop_seconds=band.hop_seconds,
    )


def gate_states(tone: FollowedTone, config: ToneGateConfig) -> Iterator[np.ndarray]:
    """Per-frame on/off states, highest level first; at least one."""
    lowest_turn_on_level = tone.background_level * config.hysteresis_hi_ratio
    turn_off_share = config.hysteresis_lo_ratio / config.hysteresis_hi_ratio
    for level in range(config.level_count):
        turn_on_level = max(lowest_turn_on_level, tone.pulse_level * config.pulse_level_ratio / 2**level)
        yield _hysteresis_state(tone.tone_energy, turn_on_level, turn_on_level * turn_off_share)
        if turn_on_level == lowest_turn_on_level:
            return  # lower levels would repeat this state
