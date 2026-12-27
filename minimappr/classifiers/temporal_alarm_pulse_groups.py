"""Finds the carbon monoxide alarm signal: four quick beeps, about 5 s of silence.

NFPA 72 (18.4.3.2) and UL 2034: four times 0.1 s on / 0.1 s off, then 5 s off,
all +-10 %. After four minutes the pause may grow to 60 s; one group per scan
window is no evidence, so that later phase is not detected.

The run matcher of ``temporal_alarm.py`` cannot see it: the beeps are shorter
than its chatter filter, and echo fills the 0.1 s gaps. So each group is found by
its shape (correlation with the ideal group, which tolerates filled gaps), and an
alarm is several groups at one tone and one period. No silence is needed after
the last group, so three groups span 12.3 s and always fit a 21 s window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minimappr.classifiers.temporal_alarm_tone_gate import BandEnergy

_EPSILON = 1e-12
_TIE_BREAK_WEIGHT = 0.01


@dataclass(frozen=True, slots=True)
class PulseGroupConfig:
    pulses_per_group: int = 4
    pulse_seconds: float = 0.1  # and the gap between two pulses
    pulse_length_factors: tuple[float, ...] = (0.9, 1.0, 1.1)
    quiet_seconds: float = 0.5  # before and after a group
    # Group start to group start: pauses of 4.5-5.5 s, pulses and gaps +-10 %.
    shortest_period_seconds: float = 5.1
    longest_period_seconds: float = 6.4
    start_jitter_seconds: float = 0.03  # while searching
    # How far a found start may move to the group's best match. More than one pulse
    # and gap: a group also matches fairly well one beep off, and measured there an
    # uneven series can look even.
    start_refinement_seconds: float = 0.25
    # Electronics repeat evenly, birds do not: how much one period may differ
    # from the next, a few frames for the error of the measured starts.
    max_period_change_seconds: float = 0.03
    # Correlation with the ideal group. Real background seldom holds two groups
    # above 0.5 a period apart; alarms with echo reach 0.6-0.9.
    min_group_match: float = 0.55
    # A group in the pause that matches this well, relative to the alarm's own:
    # a timer or phone that repeats faster.
    max_match_within_pause: float = 0.75
    # Amplitude, averaged over the groups: every gap lies this far below both of
    # its pulses. One or two long beeps with an uneven echo do not dip like that.
    min_pulse_to_gap_ratio: float = 1.4
    min_tone_to_reference_ratio: float = 1.0


@dataclass(frozen=True, slots=True)
class PulseGroupAlarm:
    group_match: float  # of the weakest group
    tone_hz: float
    tone_to_reference_ratio: float
    period_seconds: float
    group_spans_seconds: list[tuple[float, float]]


# (start seconds, end seconds) of every group -> does the alarm count as news?
IsNewAlarm = Callable[[list[tuple[float, float]]], bool]


def _group_match(
    amplitude: np.ndarray, hop_seconds: float, config: PulseGroupConfig, pulses_per_group: int
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized correlation with an ideal group, per bin, for a group starting at each frame;
    and the pulse length (frames) that matched best.

    The ideal group is on or off, so sums over its pulses are differences of a
    running sum: no convolution needed.
    """
    frame_count = amplitude.shape[0]
    quiet = round(config.quiet_seconds / hop_seconds)
    zero = np.zeros((1, amplitude.shape[1]))
    running_sum = np.concatenate([zero, np.cumsum(amplitude, axis=0)])
    running_square = np.concatenate([zero, np.cumsum(amplitude**2, axis=0)])
    match = np.zeros_like(amplitude)
    best_pulse = np.ones(amplitude.shape, dtype=np.int64)
    for factor in config.pulse_length_factors:
        pulse = max(1, round(factor * config.pulse_seconds / hop_seconds))
        length = 2 * quiet + (2 * pulses_per_group - 1) * pulse
        start_count = frame_count - length + 1
        if start_count <= 0:
            continue

        def sum_of(running: np.ndarray, first: int, last: int) -> np.ndarray:
            return running[last : last + start_count] - running[first : first + start_count]

        pulse_sum = np.zeros((start_count, amplitude.shape[1]))
        for pulse_index in range(pulses_per_group):
            pulse_start = quiet + 2 * pulse_index * pulse
            pulse_sum += sum_of(running_sum, pulse_start, pulse_start + pulse)
        total = sum_of(running_sum, 0, length)
        spread = sum_of(running_square, 0, length) - total**2 / length
        on_share = pulses_per_group * pulse / length
        correlation = (pulse_sum - on_share * total) / np.sqrt(
            np.maximum(spread, _EPSILON) * on_share * (1.0 - on_share) * length
        )
        group_starts = slice(quiet, quiet + start_count)
        better = correlation > match[group_starts]
        match[group_starts][better] = correlation[better]
        best_pulse[group_starts][better] = pulse
    return match, best_pulse


def _maximum_nearby(values: np.ndarray, reach: int) -> np.ndarray:
    padded = np.pad(values, reach, mode="constant")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).max(axis=1)


class _BinSearch:
    """Looks for evenly spaced groups in one tone bin."""

    def __init__(
        self,
        band: BandEnergy,
        amplitude: np.ndarray,
        match: np.ndarray,
        best_pulse: np.ndarray,
        bin_index: int,
        config: PulseGroupConfig,
    ) -> None:
        self.config = config
        self.hop_seconds = band.hop_seconds
        self.tone_hz = float(band.tone_hz[bin_index])
        self.energy = band.tone_energy[:, bin_index]
        self.reference_energy = band.reference_energy
        self.amplitude = amplitude[:, bin_index]
        self.match = match[:, bin_index]
        self.best_pulse = best_pulse[:, bin_index]
        self._other_pulse_count_matches: list[np.ndarray] | None = None

    def best_alarm(self, group_count: int, is_new_alarm: IsNewAlarm | None) -> PulseGroupAlarm | None:
        config = self.config
        local_maximum = _maximum_nearby(self.match, round(config.pulse_seconds / self.hop_seconds))
        peaks = np.flatnonzero((self.match >= config.min_group_match) & (self.match == local_maximum))
        if peaks.size < group_count:
            return None
        near_match = _maximum_nearby(self.match, round(config.start_jitter_seconds / self.hop_seconds))
        periods = np.arange(
            round(config.shortest_period_seconds / self.hop_seconds),
            round(config.longest_period_seconds / self.hop_seconds) + 1,
        )
        best: PulseGroupAlarm | None = None
        for first_start in peaks:
            fitting = periods[first_start + (group_count - 1) * periods < self.match.size]
            if fitting.size == 0:
                break
            later_matches = near_match[first_start + np.arange(1, group_count)[:, None] * fitting]
            # The mean breaks ties between the periods the jitter allows.
            weakest_matches = np.minimum(later_matches.min(axis=0), self.match[first_start])
            choice = int(np.argmax(weakest_matches + _TIE_BREAK_WEIGHT * later_matches.mean(axis=0)))
            weakest_match = float(weakest_matches[choice])
            if weakest_match < config.min_group_match or (best is not None and weakest_match <= best.group_match):
                continue
            starts = self._refined_starts(first_start + fitting[choice] * np.arange(group_count))
            if np.ptp(np.diff(starts)) * self.hop_seconds > config.max_period_change_seconds + _EPSILON:
                continue
            ratio = self._tone_to_reference_ratio(starts)
            if ratio < config.min_tone_to_reference_ratio or not self._is_alarm_shaped(starts, weakest_match):
                continue
            spans_seconds = self._spans_seconds(starts)
            if is_new_alarm is not None and not is_new_alarm(spans_seconds):
                continue
            period_seconds = float(np.mean(np.diff(starts))) * self.hop_seconds
            best = PulseGroupAlarm(weakest_match, self.tone_hz, ratio, period_seconds, spans_seconds)
        return best

    def _refined_starts(self, starts: np.ndarray) -> np.ndarray:
        """Each group's best matching start nearby: a poor fit still counts as a match."""
        reach = round(self.config.start_refinement_seconds / self.hop_seconds)
        refined = []
        for start in starts:
            first = max(0, start - reach)
            refined.append(first + int(np.argmax(self.match[first : start + reach + 1])))
        return np.array(refined)

    def _slot_frames(self, starts: np.ndarray, slot: int) -> np.ndarray:
        """The middle of one pulse (even slot) or gap (odd slot) in every group."""
        pulse = int(self.best_pulse[starts[0]])
        margin = pulse // 5
        frames = starts[:, None] + slot * pulse + np.arange(margin, pulse - margin)
        return frames[frames < self.amplitude.size]

    def _tone_to_reference_ratio(self, starts: np.ndarray) -> float:
        frames = np.concatenate([self._slot_frames(starts, 2 * i) for i in range(self.config.pulses_per_group)])
        return float(np.median(self.energy[frames] / (self.reference_energy[frames] + _EPSILON)))

    def _is_alarm_shaped(self, starts: np.ndarray, weakest_match: float) -> bool:
        config = self.config
        if not self._has_the_right_pulse_count(starts) or not self._dips_in_every_gap(starts):
            return False
        margin = round((2 * config.pulses_per_group * config.pulse_seconds + config.quiet_seconds) / self.hop_seconds)
        loudest_between = max(
            float(self.match[start + margin : next_start - margin].max()) for start, next_start in zip(starts, starts[1:])
        )
        return loudest_between <= config.max_match_within_pause * weakest_match

    def _has_the_right_pulse_count(self, starts: np.ndarray) -> bool:
        """An ideal group with one pulse less or more, wherever it fits best, must match worse."""
        slot = 2 * round(self.config.pulse_seconds / self.hop_seconds)
        if self._other_pulse_count_matches is None:  # only few bins get this far
            own_count = self.config.pulses_per_group
            self._other_pulse_count_matches = [
                _maximum_nearby(
                    _group_match(self.amplitude[:, None], self.hop_seconds, self.config, count)[0][:, 0], 3 * slot // 2
                )
                for count in (own_count - 1, own_count + 1)
            ]
        own_match = np.mean(_maximum_nearby(self.match, slot // 4)[starts])
        return all(np.mean(other_match[starts]) < own_match for other_match in self._other_pulse_count_matches)

    def _dips_in_every_gap(self, starts: np.ndarray) -> bool:
        levels = [
            float(np.mean(self.amplitude[self._slot_frames(starts, slot)]))
            for slot in range(2 * self.config.pulses_per_group - 1)
        ]
        ratio = self.config.min_pulse_to_gap_ratio
        return all(
            min(before, after) >= ratio * gap for before, gap, after in zip(levels[::2], levels[1::2], levels[2::2])
        )

    def _spans_seconds(self, starts: np.ndarray) -> list[tuple[float, float]]:
        length = (2 * self.config.pulses_per_group - 1) * self.config.pulse_seconds
        return [(start * self.hop_seconds, start * self.hop_seconds + length) for start in starts]


def find_pulse_group_alarm(
    band: BandEnergy, group_count: int, config: PulseGroupConfig, is_new_alarm: IsNewAlarm | None = None
) -> PulseGroupAlarm | None:
    """The clearest run of ``group_count`` evenly spaced groups, over all tone bins."""
    amplitude = np.sqrt(band.tone_energy)
    match, best_pulse = _group_match(amplitude, band.hop_seconds, config, config.pulses_per_group)
    best: PulseGroupAlarm | None = None
    for bin_index in np.flatnonzero(match.max(axis=0, initial=0.0) >= config.min_group_match):
        alarm = _BinSearch(band, amplitude, match, best_pulse, int(bin_index), config).best_alarm(
            group_count, is_new_alarm
        )
        if alarm is not None and (best is None or alarm.group_match > best.group_match):
            best = alarm
    return best


class NewPulseGroupAlarmRule:
    """Whether a found alarm is news, given which samples were classified before.

    It is when a new pulse belongs to it, or when the old audio alone did not hold
    it yet: a group only counts once the quiet after it has been heard too.
    """

    def __init__(
        self,
        band: BandEnergy,
        group_count: int,
        config: PulseGroupConfig,
        sample_is_new: np.ndarray,
        sample_rate_hz: int,
    ) -> None:
        self._band = band
        self._group_count = group_count
        self._config = config
        self._sample_is_new = sample_is_new
        self._sample_rate_hz = sample_rate_hz
        self._alarm_before: dict[int, PulseGroupAlarm | None] = {}

    def __call__(self, group_spans_seconds: list[tuple[float, float]]) -> bool:
        spans = [
            (round(start * self._sample_rate_hz), round(end * self._sample_rate_hz))
            for start, end in group_spans_seconds
        ]
        min_new_samples = 0.5 * self._config.pulse_seconds * self._sample_rate_hz
        if any(np.count_nonzero(self._sample_is_new[start:end]) >= min_new_samples for start, end in spans):
            return True
        last_group_start = spans[-1][0]
        new_offsets = np.flatnonzero(self._sample_is_new[last_group_start:])
        if new_offsets.size == 0:
            return False
        old_alarm = self._alarm_in_samples_before(last_group_start + int(new_offsets[0]))
        return old_alarm is None or old_alarm.group_spans_seconds[-1][1] <= group_spans_seconds[0][0]

    def _alarm_in_samples_before(self, end_sample: int) -> PulseGroupAlarm | None:
        if end_sample not in self._alarm_before:
            hop_samples = round(self._band.hop_seconds * self._sample_rate_hz)
            # Frames are two hops long: only those that end in the old audio.
            frame_count = max(0, end_sample // hop_samples - 1)
            old_band = BandEnergy(
                tone_energy=self._band.tone_energy[:frame_count],
                reference_energy=self._band.reference_energy[:frame_count],
                tone_hz=self._band.tone_hz,
                hop_seconds=self._band.hop_seconds,
            )
            self._alarm_before[end_sample] = find_pulse_group_alarm(old_band, self._group_count, self._config)
        return self._alarm_before[end_sample]
