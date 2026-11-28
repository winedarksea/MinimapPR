"""Sustained narrowband family on the Python direct-ingest path (plan 2C):
mirror of ``minimappr-ingest-sidecar/src/dsp_sustained_narrowband_family.rs``.

Each node runs its own ``SustainedNarrowbandDetector`` on its processed
frames, on the buffer timeline (the packet-time sample-count end of each
frame, never server receipt time). A closed call becomes a
``DetectorFamilyCandidate`` carrying the call span; the dispatcher
(``core/ingest_detector_families.py``) applies the per-family same-event
gate, and the localization stage reads ``sustained_narrowband_solve_window``
seconds around the call so cross-node correlation integrates the whole call.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicy, SolveSpanPolicy
from minimappr.core.ingest_detector_family_types import DetectorFamilyCandidate, IngestDetectorFamilyFrame
from minimappr.core.stage1_band_analysis import round_half_away_from_zero
from minimappr.core.sustained_narrowband_detector import (
    SustainedNarrowbandClosed,
    SustainedNarrowbandDetector,
    SustainedNarrowbandDetectorConfiguration,
)

_NANOSECONDS_PER_SECOND = 1_000_000_000


def sustained_narrowband_detector_configuration(
    policy: DetectorFamilyPolicy,
    base: SustainedNarrowbandDetectorConfiguration | None = None,
) -> SustainedNarrowbandDetectorConfiguration:
    """The call closes at the policy's ``max_solve_span_seconds`` (mirror of the Rust function)."""
    base = base or SustainedNarrowbandDetectorConfiguration()
    if policy.max_solve_span_seconds is None:
        return base
    return replace(base, max_open_seconds=float(policy.max_solve_span_seconds))


@dataclass(frozen=True, slots=True)
class SustainedNarrowbandSolveWindow:
    center_time_ns: int
    window_seconds: float


def sustained_narrowband_solve_window(
    *,
    span_start_ns: int,
    span_end_ns: int,
    policy: DetectorFamilyPolicy,
    event_span_seconds: float,
    node_local_window_seconds: float,
    max_buffer_seconds: float,
) -> SustainedNarrowbandSolveWindow:
    """Mirror of the sidecar's ``sustained_narrowband_solve_window``:
    ``trigger_open_to_close`` reads the call (its newest
    ``max_solve_span_seconds`` if longer) plus the layout's cross-node padding
    (``event_span - node_local_window``); other span policies read the
    family's fixed window plus that padding, centred on the call; never
    longer than the buffer holds. Shared fixture:
    ``tests/fixtures/sustained_narrowband_solve_window_cases.json``."""
    cross_node_padding_seconds = max(0.0, event_span_seconds - node_local_window_seconds)
    call_seconds = max(0, span_end_ns - span_start_ns) / _NANOSECONDS_PER_SECOND
    if policy.solve_span_policy is SolveSpanPolicy.TRIGGER_OPEN_TO_CLOSE:
        cap = policy.max_solve_span_seconds
        span_seconds = call_seconds if cap is None else min(call_seconds, cap)
        start_ns = span_end_ns - round_half_away_from_zero(span_seconds * _NANOSECONDS_PER_SECOND)
    else:
        span_seconds = policy.effective_solve_window_seconds(node_local_window_seconds)
        call_center_ns = span_start_ns + (span_end_ns - span_start_ns) // 2
        start_ns = call_center_ns - round_half_away_from_zero(span_seconds * _NANOSECONDS_PER_SECOND / 2.0)
    return SustainedNarrowbandSolveWindow(
        center_time_ns=start_ns + round_half_away_from_zero(span_seconds * _NANOSECONDS_PER_SECOND / 2.0),
        window_seconds=min(span_seconds + cross_node_padding_seconds, max_buffer_seconds),
    )


@dataclass(slots=True)
class _NodeDetectorFeed:
    detector: SustainedNarrowbandDetector
    fed_until_ns: int
    # Detector sample index of the sample at ``fed_until_ns``.
    next_sample_index: int

    def sample_time_ns(self, sample_index: int) -> int:
        """Anchored on the newest frame, so rounding never accumulates."""
        samples_before_end = self.next_sample_index - sample_index
        return self.fed_until_ns - round_half_away_from_zero(
            samples_before_end / self.detector.sample_rate_hz * _NANOSECONDS_PER_SECOND
        )


class SustainedNarrowbandIngestFamily:
    """Implements ``IngestDetectorFamily`` for ``sustained_narrowband``."""

    detector_family = DetectorFamily.SUSTAINED_NARROWBAND

    def __init__(self, detector_configuration: SustainedNarrowbandDetectorConfiguration) -> None:
        self._detector_configuration = detector_configuration
        self._feeds: dict[str, _NodeDetectorFeed] = {}

    def observe_frame(self, frame: IngestDetectorFamilyFrame) -> DetectorFamilyCandidate | None:
        """Feeds the frame; a frame that does not continue the node's last one
        (a gap, a re-anchor) restarts the detector's window rather than
        bridging it. Returns the call that closed on this frame, if any."""
        channels = np.atleast_2d(frame.channels)
        sample_count = channels.shape[1]
        if sample_count == 0:
            return None
        frame_start_ns = frame.frame_end_time_ns - round_half_away_from_zero(
            sample_count / frame.sample_rate_hz * _NANOSECONDS_PER_SECOND
        )
        feed = self._feeds.get(frame.node_id)
        if feed is None or feed.detector.sample_rate_hz != frame.sample_rate_hz:
            feed = _NodeDetectorFeed(
                detector=SustainedNarrowbandDetector(self._detector_configuration, frame.sample_rate_hz),
                fed_until_ns=frame_start_ns,
                next_sample_index=0,
            )
            self._feeds[frame.node_id] = feed
        if frame.frame_end_time_ns <= feed.fed_until_ns:
            return None
        # Jitter below one hop is the same stream; a larger jump is a gap.
        contiguity_tolerance_ns = round_half_away_from_zero(
            feed.detector.stage1.hop_length_samples / frame.sample_rate_hz * _NANOSECONDS_PER_SECOND
        )
        gap_ns = frame_start_ns - feed.fed_until_ns
        if abs(gap_ns) > contiguity_tolerance_ns:
            feed.next_sample_index += max(
                1, round_half_away_from_zero(gap_ns / _NANOSECONDS_PER_SECOND * frame.sample_rate_hz)
            )
        events = feed.detector.process_block(feed.next_sample_index, channels)
        feed.next_sample_index += sample_count
        feed.fed_until_ns = frame.frame_end_time_ns
        closed = [event for event in events if isinstance(event, SustainedNarrowbandClosed)]
        if not closed:
            return None
        call = closed[-1]
        span_start_ns = feed.sample_time_ns(call.call_start_sample_index)
        span_end_ns = feed.sample_time_ns(call.call_end_sample_index)
        return DetectorFamilyCandidate(
            detector_family=self.detector_family,
            event_time_ns=span_start_ns + (span_end_ns - span_start_ns) // 2,
            span_start_ns=span_start_ns,
            span_end_ns=span_end_ns,
            span_reached_max_solve_seconds=call.reached_max_open_seconds,
        )

    def call_is_open(self, node_id: str | None = None) -> bool:
        """A call is open on ``node_id`` (any node when None): plan 2D's cadence reads this."""
        feeds = self._feeds.values() if node_id is None else [self._feeds[node_id]] if node_id in self._feeds else []
        return any(feed.detector.is_open for feed in feeds)

    def commit(self, candidate: DetectorFamilyCandidate) -> None:
        """No family-own cooldown: the per-family same-event gate holds it."""
        del candidate

    def forget_node(self, node_id: str) -> None:
        self._feeds.pop(node_id, None)
