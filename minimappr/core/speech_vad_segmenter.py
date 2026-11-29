"""Streaming VAD segmenter per node (C3 ``VadSegmenter``, S1).

Cuts voiced runs in AUDIO time: a model window's position is mapped back to a
capture-rate sample position (resampler group delay included) and then to
packet time through the ``window_start_ns`` anchors of the feeds that carried
it. Server time never enters.

Hysteresis (Silero ``get_speech_timestamps`` semantics): a run opens at the
start of the first window with probability >= ``threshold``; once open, a
window below ``threshold - negative_threshold_offset`` marks a tentative end at
its start, confirmed after ``min_silence_ms`` of such windows and cancelled by
any window back above ``threshold``. Runs shorter than ``min_utterance_ms`` are
dropped; runs reaching ``max_utterance_ms`` are cut (at a tentative end if one
is pending, else at the current window) and a new run continues from the cut.

A feed whose ``window_start_ns`` does not continue the previous one (buffer
overrun, catch-up skip, re-anchor) or whose rate changed restarts the node's
stream: an open run is closed at its last voiced window first, so no run ever
spans a discontinuity.

``feed`` is CPU work (ONNX inference): call it off the event loop, one thread
per node at a time.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.classifiers.silero_vad import SileroVadStream, SpeechProbabilityWindows
from minimappr.core.speech_config import SpeechVadConfig
from minimappr.core.speech_contracts import VadSegment

NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_MILLISECOND = 1_000_000


class SpeechProbabilityModel(Protocol):
    """What the segmenter needs from :class:`~minimappr.classifiers.silero_vad.SileroVadModel`."""

    def new_stream(self, capture_sample_rate_hz: int) -> SileroVadStream: ...

    def speech_probabilities(self, stream: SileroVadStream, capture_samples: NDArray[np.float32]) -> SpeechProbabilityWindows: ...


@dataclass(frozen=True, slots=True)
class SpeechVadSegmenterTuning:
    """Module-local constants not exposed as Settings keys."""

    # Release threshold below ``threshold`` (Silero default 0.15).
    negative_threshold_offset: float = 0.15
    # Sustained low probability needed to end a run: bridges the short pauses
    # inside a sentence so STT gets whole phrases. Must exceed the post-roll
    # to make the clip end available by the time the run closes (the scanner
    # still waits for it explicitly).
    min_silence_ms: float = 400.0
    # A feed starting further than this from where the previous one ended is a
    # discontinuity (one capture sample of rounding is normal).
    contiguity_tolerance_ms: float = 5.0


@dataclass(frozen=True, slots=True)
class SpeechVadThresholds:
    threshold: float
    min_utterance_ns: int
    max_utterance_ns: int

    @classmethod
    def from_vad_config(cls, config: SpeechVadConfig) -> "SpeechVadThresholds":
        return cls(
            threshold=float(config.threshold),
            min_utterance_ns=int(round(config.min_utterance_ms * NANOSECONDS_PER_MILLISECOND)),
            max_utterance_ns=int(round(config.max_utterance_ms * NANOSECONDS_PER_MILLISECOND)),
        )


@dataclass(slots=True)
class SpeechVadSegmenterCounters:
    windows_processed: int = 0
    segments_emitted: int = 0
    segments_discarded_too_short: int = 0
    max_length_splits: int = 0
    stream_restarts_discontinuity: int = 0
    stream_restarts_sample_rate_change: int = 0

    def as_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in self.__slots__}


@dataclass(slots=True)
class _NodeVadStreamState:
    stream: SileroVadStream
    capture_sample_rate_hz: int
    capture_samples_fed: int = 0
    expected_next_window_start_ns: int | None = None
    # Parallel lists: capture sample position where a feed started -> its packet time.
    anchor_capture_positions: list[int] = field(default_factory=list)
    anchor_times_ns: list[int] = field(default_factory=list)
    segment_open: bool = False
    segment_start_ns: int = 0
    segment_peak_probability: float = 0.0
    last_voiced_window_end_ns: int = 0
    tentative_end_ns: int | None = None


class SileroSpeechVadSegmenter:
    """Implements :class:`~minimappr.core.speech_contracts.VadSegmenter`."""

    def __init__(
        self,
        model: SpeechProbabilityModel,
        thresholds: SpeechVadThresholds,
        tuning: SpeechVadSegmenterTuning | None = None,
    ) -> None:
        self._model = model
        self._thresholds = thresholds
        self._tuning = tuning or SpeechVadSegmenterTuning()
        self._nodes: dict[str, _NodeVadStreamState] = {}
        self.counters = SpeechVadSegmenterCounters()

    def apply_thresholds(self, thresholds: SpeechVadThresholds) -> None:
        """Patchable keys take effect from the next window."""
        self._thresholds = thresholds

    def open_segment_start_ns(self, node_id: str) -> int | None:
        state = self._nodes.get(node_id)
        if state is None or not state.segment_open:
            return None
        return state.segment_start_ns

    def reset(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)

    def feed(
        self, *, node_id: str, samples: NDArray[np.float32], sample_rate_hz: int, window_start_ns: int
    ) -> tuple[VadSegment, ...]:
        closed: list[VadSegment] = []
        state = self._nodes.get(node_id)
        if state is not None and state.capture_sample_rate_hz != int(sample_rate_hz):
            self.counters.stream_restarts_sample_rate_change += 1
            self._close_open_segment_at_last_voiced(state, closed)
            state = None
        elif state is not None and not self._continues_previous_feed(state, window_start_ns):
            self.counters.stream_restarts_discontinuity += 1
            self._close_open_segment_at_last_voiced(state, closed)
            state = None
        if state is None:
            state = _NodeVadStreamState(stream=self._model.new_stream(int(sample_rate_hz)), capture_sample_rate_hz=int(sample_rate_hz))
            self._nodes[node_id] = state
        samples = np.asarray(samples, dtype=np.float32)
        state.anchor_capture_positions.append(state.capture_samples_fed)
        state.anchor_times_ns.append(int(window_start_ns))
        state.capture_samples_fed += samples.size
        state.expected_next_window_start_ns = int(window_start_ns) + self._capture_samples_to_ns(state, samples.size)
        windows = self._model.speech_probabilities(state.stream, samples)
        self.counters.windows_processed += int(windows.probabilities.size)
        for window_offset, probability in enumerate(windows.probabilities):
            window_index = windows.first_window_index + window_offset
            window_start_time_ns = self._window_boundary_ns(state, window_index)
            window_end_time_ns = self._window_boundary_ns(state, window_index + 1)
            self._advance_hysteresis(state, float(probability), window_start_time_ns, window_end_time_ns, closed)
        self._trim_anchors(state)
        return tuple(closed)

    # ------------------------------------------------------------------ #
    # Hysteresis
    # ------------------------------------------------------------------ #
    def _advance_hysteresis(
        self, state: _NodeVadStreamState, probability: float, window_start_ns: int, window_end_ns: int, closed: list[VadSegment]
    ) -> None:
        thresholds = self._thresholds
        release_threshold = thresholds.threshold - self._tuning.negative_threshold_offset
        if not state.segment_open:
            if probability >= thresholds.threshold:
                self._open_segment(state, window_start_ns, window_end_ns, probability)
            return
        if probability >= thresholds.threshold:
            state.tentative_end_ns = None
        if probability >= release_threshold:
            state.last_voiced_window_end_ns = window_end_ns
            state.segment_peak_probability = max(state.segment_peak_probability, probability)
        elif state.tentative_end_ns is None:
            state.tentative_end_ns = window_start_ns
        if state.tentative_end_ns is not None:
            silence_ns = window_end_ns - state.tentative_end_ns
            if silence_ns >= self._tuning.min_silence_ms * NANOSECONDS_PER_MILLISECOND:
                self._close_segment(state, state.tentative_end_ns, closed)
                return
        if window_end_ns - state.segment_start_ns >= thresholds.max_utterance_ns:
            self.counters.max_length_splits += 1
            if state.tentative_end_ns is not None:
                self._close_segment(state, state.tentative_end_ns, closed)
                return
            self._close_segment(state, window_end_ns, closed)
            # The talker is still going: continue as a new run from the cut.
            self._open_segment(state, window_end_ns, window_end_ns, probability)

    @staticmethod
    def _open_segment(state: _NodeVadStreamState, start_ns: int, voiced_end_ns: int, probability: float) -> None:
        state.segment_open = True
        state.segment_start_ns = start_ns
        state.segment_peak_probability = probability
        state.last_voiced_window_end_ns = voiced_end_ns
        state.tentative_end_ns = None

    def _close_segment(self, state: _NodeVadStreamState, end_ns: int, closed: list[VadSegment]) -> None:
        start_ns = state.segment_start_ns
        state.segment_open = False
        state.tentative_end_ns = None
        if end_ns - start_ns < self._thresholds.min_utterance_ns:
            self.counters.segments_discarded_too_short += 1
            return
        self.counters.segments_emitted += 1
        closed.append(VadSegment(start_ns=start_ns, end_ns=end_ns, peak_speech_probability=state.segment_peak_probability))

    def _close_open_segment_at_last_voiced(self, state: _NodeVadStreamState, closed: list[VadSegment]) -> None:
        if state.segment_open:
            self._close_segment(state, state.last_voiced_window_end_ns, closed)

    # ------------------------------------------------------------------ #
    # Audio-time mapping
    # ------------------------------------------------------------------ #
    def _continues_previous_feed(self, state: _NodeVadStreamState, window_start_ns: int) -> bool:
        if state.expected_next_window_start_ns is None:
            return True
        tolerance_ns = self._tuning.contiguity_tolerance_ms * NANOSECONDS_PER_MILLISECOND
        return abs(int(window_start_ns) - state.expected_next_window_start_ns) <= tolerance_ns

    @staticmethod
    def _capture_samples_to_ns(state: _NodeVadStreamState, sample_count: float) -> int:
        return int(round(sample_count * NANOSECONDS_PER_SECOND / state.capture_sample_rate_hz))

    def _window_boundary_ns(self, state: _NodeVadStreamState, window_index: int) -> int:
        capture_position = state.stream.window_start_capture_position(window_index)
        # Latest feed anchor at or before this position (the first anchor also
        # covers the resampler's pre-stream delay, i.e. negative positions).
        anchor_slot = max(0, bisect.bisect_right(state.anchor_capture_positions, capture_position) - 1)
        anchor_position = state.anchor_capture_positions[anchor_slot]
        return state.anchor_times_ns[anchor_slot] + self._capture_samples_to_ns(state, capture_position - anchor_position)

    @staticmethod
    def _trim_anchors(state: _NodeVadStreamState) -> None:
        # Only windows not yet run (pending resampled samples) still need anchors.
        next_window_position = state.stream.window_start_capture_position(state.stream.windows_processed)
        keep_from = max(0, bisect.bisect_right(state.anchor_capture_positions, next_window_position) - 1)
        if keep_from:
            del state.anchor_capture_positions[:keep_from]
            del state.anchor_times_ns[:keep_from]
