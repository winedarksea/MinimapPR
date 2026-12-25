"""Holds back a direct-ingest broadband trigger until the node's microphones
agree they hear the same sound (``core/cross_channel_similarity.py``).

Runs after the level test and the same-event test, so the correlation is paid
only for frames that would open a solve, at most once per frame, and off the
event loop. A rejected frame is not committed, so it starts no cooldown.
Detector families read the raw level, not this decision. Nodes with one or two
microphones are not checked.

On a wide array a short call reaches the last microphone after the loud frame
has ended, so a loud frame stays a candidate for the array's crossing time and
a later frame, once every microphone has the call, opens the trigger. That
trigger is still the loud frame's own: the cooldown runs from it, and its
solve window reaches from the first possible arrival to the last. The sidecar twin is
``dsp_same_sound_gate.rs``.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.core.cross_channel_similarity import (
    MINIMUM_COMPARED_CHANNELS,
    SIMILARITY_WINDOW_SECONDS,
    SimilarityDecision,
    decide_same_sound,
    pair_max_lag_seconds,
    similarity_window_bounds,
)
from minimappr.core.ingest_same_event_gate import IngestTrigger
from minimappr.core.ingest_trigger_funnel_counters import TriggerRejectionReason
from minimappr.core.wide_array_solve_window import (
    WideArraySolveWindow,
    array_crossing_seconds,
    wide_array_solve_window,
)

# Far under the shortest packet, far over timestamp rounding and rate fits.
CONTIGUOUS_AUDIO_TOLERANCE_NS = 2_000_000
# Memory bound only, as the relative trigger's node floors.
MAX_TRACKED_NODES = 1024


@dataclass(frozen=True, slots=True, eq=False)
class LoudFrame:
    """A frame that cleared a level gate: the trigger it opens if its sound is shared."""

    kind: SolveAttemptKind
    trigger: IngestTrigger
    # Its place in the node's stream, in samples since tracking began.
    start_sample: int
    end_sample: int
    end_time_ns: int


@dataclass(slots=True)
class _NodeRecentAudio:
    sample_rate_hz: int
    channel_count: int
    frames: deque[np.ndarray] = field(default_factory=deque)
    first_sample: int = 0
    end_sample: int = 0
    end_time_ns: int | None = None
    # Loud frames whose sound may still be crossing the array, oldest first.
    candidates: list[LoudFrame] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SameSoundVerdict:
    # The loud frame a trigger opens for now, not always the newest; None opens nothing.
    opened: LoudFrame | None
    # Why this loud frame opened nothing, when it is the check's doing.
    rejection: TriggerRejectionReason | None = None
    # Set with ``opened`` on a wide array: replaces the window that ends with the frame.
    solve_window: WideArraySolveWindow | None = None


class SameSoundTriggerGate:
    def __init__(
        self,
        *,
        solve_window_seconds: float = SIMILARITY_WINDOW_SECONDS,
        on_decision: Callable[[str, SimilarityDecision], None] | None = None,
    ) -> None:
        self._audio_by_node: OrderedDict[str, _NodeRecentAudio] = OrderedDict()
        self._solve_window_seconds = solve_window_seconds
        self._on_decision = on_decision

    def forget_node(self, node_id: str) -> None:
        self._audio_by_node.pop(node_id, None)

    async def judge_frame(
        self,
        *,
        node_id: str,
        channels: np.ndarray,
        sample_rate_hz: int,
        sensor_offsets_m,
        level_kind: SolveAttemptKind | None,
        trigger: IngestTrigger,
        frame_end_ns: int,
        is_same_event: Callable[[IngestTrigger], bool],
    ) -> SameSoundVerdict:
        """Call for every frame (the window spans several). ``level_kind`` is
        the level gate the frame cleared, if any; ``trigger`` the trigger it
        would open; ``frame_end_ns`` its end on the buffer's timeline, which
        shows a packet gap."""
        frame_samples = channels.shape[1]
        if channels.shape[0] < MINIMUM_COMPARED_CHANNELS:
            if level_kind is None or is_same_event(trigger):
                return SameSoundVerdict(None)
            uncompared = LoudFrame(level_kind, trigger, 0, frame_samples, frame_end_ns)
            crossing_seconds = array_crossing_seconds(sensor_offsets_m)
            return SameSoundVerdict(
                uncompared, solve_window=self._solve_window(uncompared, sample_rate_hz, crossing_seconds, None, False)
            )
        audio = self._append(node_id, channels, sample_rate_hz, frame_end_ns)
        if level_kind is not None:
            audio.candidates.append(
                LoudFrame(level_kind, trigger, audio.end_sample - frame_samples, audio.end_sample, frame_end_ns)
            )
        audio.candidates = [candidate for candidate in audio.candidates if not is_same_event(candidate.trigger)]
        if not audio.candidates:
            return SameSoundVerdict(None)
        # One judgement per frame: noise gets no second try, a younger candidate waits its turn.
        candidate = audio.candidates[0]
        hold_seconds = array_crossing_seconds(sensor_offsets_m)
        heard_everywhere = audio.end_sample >= candidate.end_sample + hold_seconds * sample_rate_hz
        loud_end = candidate.end_sample - audio.first_sample
        decision, (compared_start, compared_end) = await asyncio.to_thread(
            _decide,
            tuple(audio.frames),
            sample_rate_hz,
            candidate.start_sample - audio.first_sample,
            loud_end,
            hold_seconds,
            pair_max_lag_seconds(sensor_offsets_m),
        )
        if self._on_decision is not None:
            self._on_decision(node_id, decision)
        if not decision.same_sound:
            if heard_everywhere and candidate in audio.candidates:
                audio.candidates.remove(candidate)
            if level_kind is None:
                return SameSoundVerdict(None)
            return SameSoundVerdict(
                None,
                TriggerRejectionReason.FEWER_THAN_TWO_LIVE_MICROPHONES
                if decision.live_channel_count < 2
                else TriggerRejectionReason.DIFFERENT_SOUNDS,
            )
        audio.candidates.clear()
        # Another node may have opened this event while the thread ran.
        if is_same_event(candidate.trigger):
            return SameSoundVerdict(None)
        compared_seconds = (compared_start - loud_end) / sample_rate_hz, (compared_end - loud_end) / sample_rate_hz
        return SameSoundVerdict(
            candidate,
            solve_window=self._solve_window(candidate, sample_rate_hz, hold_seconds, compared_seconds, heard_everywhere),
        )

    def _solve_window(
        self,
        opened: LoudFrame,
        sample_rate_hz: int,
        crossing_seconds: float,
        compared_seconds: tuple[float, float] | None,
        crossing_time_has_arrived: bool,
    ) -> WideArraySolveWindow | None:
        return wide_array_solve_window(
            frame_end_ns=opened.end_time_ns,
            frame_seconds=(opened.end_sample - opened.start_sample) / sample_rate_hz,
            crossing_seconds=crossing_seconds,
            window_seconds=self._solve_window_seconds,
            compared_seconds=compared_seconds,
            crossing_time_has_arrived=crossing_time_has_arrived,
        )

    def _append(
        self, node_id: str, channels: np.ndarray, sample_rate_hz: int, frame_end_ns: int
    ) -> _NodeRecentAudio:
        audio = self._audio_by_node.get(node_id)
        if audio is None or audio.sample_rate_hz != sample_rate_hz or audio.channel_count != channels.shape[0]:
            audio = _NodeRecentAudio(sample_rate_hz=sample_rate_hz, channel_count=channels.shape[0])
            self._audio_by_node[node_id] = audio
            if len(self._audio_by_node) > MAX_TRACKED_NODES:
                self._audio_by_node.popitem(last=False)
        self._audio_by_node.move_to_end(node_id)
        # Audio from after a packet gap or a clock step must not vouch for a
        # frame before it. The samples stay: joining them puts no sound that
        # was not there on two microphones.
        frame_ns = channels.shape[1] * 1_000_000_000 // sample_rate_hz
        previous_end_ns = audio.end_time_ns
        if previous_end_ns is None or abs(frame_end_ns - frame_ns - previous_end_ns) > CONTIGUOUS_AUDIO_TOLERANCE_NS:
            audio.candidates.clear()
        audio.end_time_ns = frame_end_ns
        # What the window of the oldest candidate, or of this frame, can still reach back to.
        oldest_needed = min([audio.end_sample, *(candidate.start_sample for candidate in audio.candidates)])
        oldest_needed -= SIMILARITY_WINDOW_SECONDS * sample_rate_hz
        while audio.frames and audio.first_sample + audio.frames[0].shape[1] <= oldest_needed:
            audio.first_sample += audio.frames.popleft().shape[1]
        audio.frames.append(channels)
        audio.end_sample += channels.shape[1]
        return audio


def _decide(
    frames: tuple[np.ndarray, ...],
    sample_rate_hz: int,
    loud_start: int,
    loud_end: int,
    hold_seconds: float,
    pair_lags_seconds: np.ndarray,
) -> tuple[SimilarityDecision, tuple[int, int]]:
    audio = np.concatenate(frames, axis=1)
    start, end = similarity_window_bounds(audio, sample_rate_hz, loud_start, loud_end, hold_seconds)
    return decide_same_sound(audio[:, start:end], sample_rate_hz, pair_lags_seconds), (start, end)
