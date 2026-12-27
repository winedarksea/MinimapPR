"""Classic-DSP T3/T4 temporal alarm cadence detector.

Detects ISO 8201-1 "temporal-three" (T3, 3 pulses/cycle — fire evacuation
signal) and "temporal-four" (T4, 4 pulses/cycle — carbon monoxide) audible alarm
cadences. The T4 of the standards has 0.1 s pulses and is found by
``temporal_alarm_pulse_groups``; what follows here is about 0.5 s pulses. Unlike
the neural classifiers in this package, this is pure vectorized DSP:
``temporal_alarm_tone_gate`` follows one steady tone and says when it is on;
that is segmented into pulse runs and matched against the two cadence templates.

The primary discriminant is cadence, not tone — most piezo sounders share the
same ~3 kHz tone for both patterns. The tone-band gate exists only to reject
broadband/rhythmic noise (footsteps, door slams) that could otherwise mimic a
pulse train; it does not by itself distinguish T3 from T4.

Runs stateless per call (one window in, one result out) because the shared
``ContinuousOmniScanner`` reuses a single classifier instance across every
registered node with no node identity passed to ``classify()`` — see
``core/omni_scanner.py``. Reliability instead comes from requiring several
consecutive matching cycles *within* one sufficiently long window (see
``min_repeats`` and the ``omni_continuous`` context's window sizing).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minimappr.classifiers.base import AudioClassifier, NewAudioClip
from minimappr.classifiers.temporal_alarm_pulse_groups import (
    NewPulseGroupAlarmRule,
    PulseGroupConfig,
    find_pulse_group_alarm,
)
from minimappr.classifiers.temporal_alarm_tone_gate import (
    BandEnergy,
    FollowedTone,
    ToneGateConfig,
    band_energy,
    follow_steady_tones,
    gate_states,
    require_reference_below_band,
)
from minimappr.models import ClassificationResult

# (state, nominal_duration_seconds) runs for one full cadence cycle.
# state: 1 = tone on, 0 = tone off.
T3_TEMPLATE: tuple[tuple[int, float], ...] = (
    (1, 0.5), (0, 0.5),
    (1, 0.5), (0, 0.5),
    (1, 0.5), (0, 1.5),
)
# Not the CO signal of NFPA 72 / UL 2034 (see temporal_alarm_pulse_groups). Only
# a patent (US 9,087,447) describes this slow T4; no product with it is known.
T4_TEMPLATE: tuple[tuple[int, float], ...] = (
    (1, 0.5), (0, 0.5),
    (1, 0.5), (0, 0.5),
    (1, 0.5), (0, 0.5),
    (1, 0.5), (0, 1.5),
)

_EPSILON = 1e-9


def _despeckle_runs(
    runs: list[tuple[int, float]], min_event_seconds: float
) -> list[tuple[int, float]]:
    """Absorb runs shorter than any real T3/T4 event into their neighbours.

    Every genuine T3/T4 pulse and gap is >=0.4s (0.5s nominal, minus template
    tolerance), so any run shorter than ``min_event_seconds`` is chatter — a
    one-frame envelope blip during a long gap, or a momentary dropout mid-pulse.
    Left in place, a single such speck permanently desyncs the fixed-stride
    cycle matcher (each cycle consumes exactly ``len(template)`` runs), which is
    the dominant true-positive loss on real, noisy audio. Removing the shortest
    sub-threshold run merges its two same-state neighbours back together;
    repeating until none remain restores the clean on/off run structure. Total
    signal duration is preserved.
    """
    if not runs:
        return []
    # Runs alternate, so durations and the first state describe them. Noise can
    # give hundreds of specks: a plain list keeps each search cheap.
    first_state = runs[0][0]
    durations = [duration for _, duration in runs]
    while len(durations) > 1:
        shortest = min(durations)
        if shortest >= min_event_seconds:
            break
        idx = durations.index(shortest)
        if idx == 0:
            durations[1] += shortest
            del durations[0]
            first_state = 1 - first_state
        elif idx == len(durations) - 1:
            durations.pop()
            durations[-1] += shortest
        else:
            durations[idx - 1] = durations[idx - 1] + shortest + durations[idx + 1]
            del durations[idx : idx + 2]
    return [((first_state + i) % 2, duration) for i, duration in enumerate(durations)]


def _segment_runs(state: np.ndarray, hop_seconds: float) -> list[tuple[int, float]]:
    """Collapse a per-frame boolean state array into (state, duration_seconds) runs."""
    if state.size == 0:
        return []
    run_starts = np.concatenate([[0], np.flatnonzero(np.diff(state)) + 1])
    frame_counts = np.diff(np.append(run_starts, state.size))
    return [(int(state[start]), int(count) * hop_seconds) for start, count in zip(run_starts, frame_counts)]


def _match_from(
    runs: list[tuple[int, float]], start: int, template: tuple[tuple[int, float], ...], tolerance: float
) -> tuple[int, float]:
    """(cycles matched in a row from ``start``, mean relative timing error).

    The closing pause of the last cycle may be longer than the template's: an
    alarm that stops leaves silence, and its cycles were complete all the same.
    """
    count = 0
    errors: list[float] = []
    closing_pause = len(template) - 1
    idx = start
    while idx + len(template) <= len(runs):
        cycle_errors: list[float] = []
        alarm_stopped = False
        for position, (t_state, t_dur) in enumerate(template):
            r_state, r_dur = runs[idx + position]
            if r_state != t_state:
                return count, float(np.mean(errors)) if errors else 1.0
            rel_err = abs(r_dur - t_dur) / t_dur
            if rel_err <= tolerance:
                cycle_errors.append(rel_err)
            elif position == closing_pause and r_dur > t_dur:
                alarm_stopped = True
            else:
                return count, float(np.mean(errors)) if errors else 1.0
        count += 1
        errors.extend(cycle_errors)
        if alarm_stopped:
            break
        idx += len(template)
    return count, float(np.mean(errors)) if errors else 1.0


def _best_match(
    runs: list[tuple[int, float]],
    template: tuple[tuple[int, float], ...],
    tolerance: float,
    is_new_alarm: Callable[[int, int], bool] | None = None,
) -> tuple[int, float]:
    """Most cycles matched in a row. ``is_new_alarm(first run, end run)`` can
    reject a match, so a shorter new alarm is found beside a longer old one."""
    best_count, best_err = 0, 1.0
    template_start_state = template[0][0]
    for start in range(len(runs)):
        if runs[start][0] != template_start_state:
            continue
        count, err = _match_from(runs, start, template, tolerance)
        if count > best_count or (count == best_count and err < best_err):
            if is_new_alarm is not None and count > 0 and not is_new_alarm(start, start + count * len(template)):
                continue
            best_count, best_err = count, err
    return best_count, best_err


@dataclass(frozen=True, slots=True)
class _NewAlarmRule:
    """Whether a matched alarm is news, given which audio was classified before.

    It is when a new pulse belongs to it, or when the old audio alone did not
    hold an alarm there yet. An alarm whose last pause merely runs on into new
    audio was already reported.
    """

    runs: list[tuple[int, float]]
    template: tuple[tuple[int, float], ...]
    tolerance: float
    min_repeats: int
    min_pulse_samples: int
    sample_is_new: np.ndarray
    sample_rate_hz: int

    def __call__(self, first_run: int, end_run: int) -> bool:
        # Sample offsets of every run boundary.
        run_edges = np.rint(
            np.cumsum([0.0, *(duration for _, duration in self.runs)]) * self.sample_rate_hz
        ).astype(int)
        for run in range(first_run, end_run):
            new_samples = np.count_nonzero(self.sample_is_new[run_edges[run] : run_edges[run + 1]])
            if self.runs[run][0] == 1 and new_samples >= self.min_pulse_samples:
                return True
        match_start = run_edges[first_run]
        new_offsets = np.flatnonzero(self.sample_is_new[match_start : run_edges[end_run]])
        if new_offsets.size == 0:
            return False
        first_new_seconds = (match_start + int(new_offsets[0])) / self.sample_rate_hz
        old_runs = _runs_before(self.runs, first_new_seconds)
        for start in range(len(old_runs)):
            if old_runs[start][0] != self.template[0][0]:
                continue
            count, _ = _match_from(old_runs, start, self.template, self.tolerance)
            if count >= self.min_repeats and start + count * len(self.template) > first_run:
                return False
        return True


def _runs_before(runs: list[tuple[int, float]], end_seconds: float) -> list[tuple[int, float]]:
    cut: list[tuple[int, float]] = []
    remaining = end_seconds
    for state, duration in runs:
        if remaining <= 0.0:
            break
        cut.append((state, min(duration, remaining)))
        remaining -= duration
    return cut


class TemporalAlarmClassifier(AudioClassifier):
    """Detects T3/T4 temporal alarm cadences via narrowband envelope + template matching."""

    # Safety-critical labels the composite must surface even when a co-running
    # member (e.g. BirdNET) scores higher on the same window — see
    # ``CompositeClassifier`` priority-label promotion.
    PRIORITY_LABELS: frozenset[str] = frozenset({"alarm_t3", "alarm_t4"})

    def __init__(
        self,
        *,
        min_repeats: int = 3,
        min_confidence: float = 0.5,
        tone_band_low_hz: float = 2700.0,
        tone_band_high_hz: float = 4000.0,
        frame_seconds: float = 0.02,
        tolerance: float = 0.18,
        hysteresis_hi_ratio: float = 5.0,
        hysteresis_lo_ratio: float = 2.5,
        pulse_level_ratio: float = 0.4,
        gate_level_count: int = 3,
        followed_tone_count: int = 4,
        min_followed_tone_spacing_hz: float = 150.0,
        min_tone_to_reference_ratio: float = 1.0,
        min_event_seconds: float = 0.12,
        pulse_groups: PulseGroupConfig = PulseGroupConfig(),
    ) -> None:
        self.min_repeats = max(2, int(min_repeats))
        self.min_confidence = float(np.clip(min_confidence, 0.0, 1.0))
        require_reference_below_band(tone_band_low_hz, tone_band_high_hz)
        self.tone_band_low_hz = float(tone_band_low_hz)
        self.tone_band_high_hz = float(tone_band_high_hz)
        self.frame_seconds = float(frame_seconds)
        self.tolerance = float(tolerance)
        # Hysteresis gate: ``hi_ratio`` (turn-on) must exceed ``lo_ratio``
        # (turn-off) or the gate would chatter; clamp defensively.
        self.hysteresis_hi_ratio = max(1.0, float(hysteresis_hi_ratio))
        self.hysteresis_lo_ratio = float(
            np.clip(hysteresis_lo_ratio, 1.0, self.hysteresis_hi_ratio)
        )
        self.pulse_level_ratio = float(np.clip(pulse_level_ratio, 0.0, 1.0))
        self.gate_level_count = max(1, int(gate_level_count))
        self.followed_tone_count = max(1, int(followed_tone_count))
        self.min_followed_tone_spacing_hz = max(0.0, float(min_followed_tone_spacing_hz))
        self.min_tone_to_reference_ratio = max(0.0, float(min_tone_to_reference_ratio))
        self.min_event_seconds = max(0.0, float(min_event_seconds))
        self.pulse_groups = pulse_groups

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        return self._classify(samples, sample_rate_hz)

    def classify_new_audio(self, audio: NewAudioClip, sample_rate_hz: int) -> ClassificationResult:
        # The cadence takes 12-15 s, so the clip alone could never hold it.
        return self._classify(audio.window, sample_rate_hz, audio.window_sample_is_new)

    def _classify(
        self, samples: np.ndarray, sample_rate_hz: int, sample_is_new: np.ndarray | None = None
    ) -> ClassificationResult:
        samples = np.asarray(samples)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=0)
        samples = samples.astype(np.float64)

        empty_features = {"cycle_count": 0.0, "tone_hz": 0.0, "pattern_error": 1.0}
        if samples.size == 0:
            return ClassificationResult(label="unknown", confidence=0.0, scores={}, features=empty_features)

        gate_config = ToneGateConfig(
            band_low_hz=self.tone_band_low_hz,
            band_high_hz=self.tone_band_high_hz,
            frame_seconds=self.frame_seconds,
            hysteresis_hi_ratio=self.hysteresis_hi_ratio,
            hysteresis_lo_ratio=self.hysteresis_lo_ratio,
            pulse_level_ratio=self.pulse_level_ratio,
            level_count=self.gate_level_count,
            followed_tone_count=self.followed_tone_count,
            min_followed_tone_spacing_hz=self.min_followed_tone_spacing_hz,
        )
        band = band_energy(samples, sample_rate_hz, gate_config)
        if band is None:
            return ClassificationResult(label="unknown", confidence=0.0, scores={}, features=empty_features)
        # A cadence found in any tone at any gate level counts; the clearest one is reported.
        results = [
            self._classify_gated_tone(tone, is_on, sample_rate_hz, sample_is_new)
            for tone in follow_steady_tones(band, gate_config)
            for is_on in gate_states(tone, gate_config)
        ]
        carbon_monoxide_result = self._classify_pulse_groups(band, sample_rate_hz, sample_is_new)
        if carbon_monoxide_result is not None:
            results.append(carbon_monoxide_result)
        return max(
            results,
            key=lambda result: (result.confidence, result.features["cycle_count"]),
            # No tone can be followed through samples that are not numbers.
            default=ClassificationResult(label="unknown", confidence=0.0, scores={}, features=empty_features),
        )

    def _classify_pulse_groups(
        self, band: BandEnergy, sample_rate_hz: int, sample_is_new: np.ndarray | None
    ) -> ClassificationResult | None:
        new_alarm_rule = (
            None
            if sample_is_new is None
            else NewPulseGroupAlarmRule(band, self.min_repeats, self.pulse_groups, sample_is_new, sample_rate_hz)
        )
        alarm = find_pulse_group_alarm(band, self.min_repeats, self.pulse_groups, new_alarm_rule)
        if alarm is None:
            return None
        # From 0.5 at the weakest accepted match, so the alert rule sees them all.
        lowest_match = self.pulse_groups.min_group_match
        confidence = float(np.clip(0.5 + 0.5 * (alarm.group_match - lowest_match) / (1.0 - lowest_match), 0.0, 0.98))
        if confidence < self.min_confidence:
            return None
        return ClassificationResult(
            label="alarm_t4",
            confidence=confidence,
            scores={"alarm_t3": 0.0, "alarm_t4": confidence, "unknown": 1.0 - confidence},
            features={
                "cycle_count": float(self.min_repeats),
                "tone_hz": alarm.tone_hz,
                "pattern_error": 1.0 - alarm.group_match,
                "tone_snr": alarm.tone_to_reference_ratio,
                "cycle_seconds": alarm.period_seconds,
            },
        )

    def _classify_gated_tone(
        self, tone: FollowedTone, is_on: np.ndarray, sample_rate_hz: int, sample_is_new: np.ndarray | None
    ) -> ClassificationResult:
        runs = _despeckle_runs(_segment_runs(is_on, tone.hop_seconds), self.min_event_seconds)

        def best_match(template: tuple[tuple[int, float], ...]) -> tuple[int, float]:
            if sample_is_new is None:
                return _best_match(runs, template, self.tolerance)
            new_alarm_rule = _NewAlarmRule(
                runs=runs,
                template=template,
                tolerance=self.tolerance,
                min_repeats=self.min_repeats,
                min_pulse_samples=max(1, round(self.min_event_seconds * sample_rate_hz)),
                sample_is_new=sample_is_new,
                sample_rate_hz=sample_rate_hz,
            )
            return _best_match(runs, template, self.tolerance, new_alarm_rule)

        t3_count, t3_err = best_match(T3_TEMPLATE)
        t4_count, t4_err = best_match(T4_TEMPLATE)

        candidates = [
            ("alarm_t3", t3_count, t3_err),
            ("alarm_t4", t4_count, t4_err),
        ]
        # Prefer more matched cycles, then lower timing error.
        candidates.sort(key=lambda c: (-c[1], c[2]))
        label, count, err = candidates[0]

        scores = {
            "alarm_t3": 0.0,
            "alarm_t4": 0.0,
            "unknown": 1.0,
        }

        if count < self.min_repeats:
            features = {
                "cycle_count": float(max(t3_count, t4_count)),
                "tone_hz": 0.0,
                "pattern_error": float(min(t3_err, t4_err)),
            }
            return ClassificationResult(label="unknown", confidence=0.0, scores=scores, features=features)

        # How far the followed tone stands above the strongest reference bin
        # while on. A tone fills one bin; broadband rhythmic noise (e.g.
        # footsteps) fills all of them and measures about 0.5. The median,
        # because a mean of ratios is set by a few frames with a weak reference.
        # Matched cycles imply "on" frames.
        snr = float(np.median(tone.tone_energy[is_on] / (tone.reference_energy[is_on] + _EPSILON)))
        snr_score = float(np.clip((snr - 1.0) / 4.0, 0.0, 1.0))
        repeat_score = float(np.clip((count - self.min_repeats + 1) / 3.0, 0.0, 1.0))
        timing_score = float(np.clip(1.0 - err / max(self.tolerance, _EPSILON), 0.0, 1.0))
        confidence = float(np.clip(0.15 + 0.2 * repeat_score + 0.2 * timing_score + 0.45 * snr_score, 0.0, 0.98))

        scores[label] = confidence
        scores["unknown"] = 1.0 - confidence

        features = {
            "cycle_count": float(count),
            "tone_hz": tone.tone_hz,
            "pattern_error": float(err),
            "tone_snr": snr,
        }

        # Repeats and timing alone can reach the confidence bar, so noise bursts
        # in an exact cadence need a bar of their own.
        if snr < self.min_tone_to_reference_ratio or confidence < self.min_confidence:
            return ClassificationResult(label="unknown", confidence=0.0, scores=scores, features=features)

        return ClassificationResult(label=label, confidence=confidence, scores=scores, features=features)


__all__ = ["TemporalAlarmClassifier", "T3_TEMPLATE", "T4_TEMPLATE"]
