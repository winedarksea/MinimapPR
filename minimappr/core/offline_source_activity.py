"""Recording-wide sub-band SNR timeline and onset-anchored activity following.

The offline localizer (``offline_multi_source_localization``) analyses a
recording in overlapping spans; each span contributes the sub-band SNR rows of
the hops it owns to one :class:`BandSnrTimeline`, so activity can be followed
across span boundaries without re-reading audio. Rows are quantised to whole
dB in ``uint8`` (0..255): 32 bands at a 10 ms hop cost ~3.2 kB per second of
audio (~5.8 MB for 30 minutes) per node.

An activity interval starts at a detection's onset (onsets are what the
localizer observes) and runs while the track's band stays above the noise
floor, tolerating dips no longer than the hangover. Gaps (uncovered audio)
are stored as 0 dB, so activity never bridges a dropout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from minimappr.object_render.types import ActivityInterval

NANOSECONDS_PER_SECOND = 1_000_000_000
SNR_QUANTISATION_MAX_DB = 255


@dataclass(frozen=True, slots=True)
class SourceActivityFollowConfig:
    """``activity_snr_threshold_db``: band SNR over the tracked noise floor that counts as active
    (kept low so faint distant birds still produce activity).
    ``activity_decay_from_onset_db``: activity also ends once the band falls this far below its level
    at the onset, so a loud call's tail is not extended by a quieter bird sharing part of the band.
    ``activity_takeover_rise_db``: cells this far *above* the onset level belong to a louder source
    that started later (a weak blended onset must not inherit a loud neighbour's call).
    ``onset_level_seconds``: window after the onset whose peak band SNR is the onset level.
    ``activity_hangover_seconds``: inactive run tolerated inside one song (syllable gaps run
    50-300 ms); also carries a phrase whose own onset was masked by a louder bird.
    ``max_follow_seconds``: cap per onset: a band shared with another bird (or stationary noise) must
    not hold a track open; real songs re-anchor with new note onsets well within this.
    ``activity_merge_gap_seconds``: intervals of one track closer than this merge (phrase gaps)."""

    activity_snr_threshold_db: float = 6.0
    activity_decay_from_onset_db: float = 20.0
    activity_takeover_rise_db: float = 15.0
    onset_level_seconds: float = 0.08
    activity_hangover_seconds: float = 0.3
    max_follow_seconds: float = 1.0
    activity_merge_gap_seconds: float = 0.35

    def __post_init__(self) -> None:
        for name in ("activity_snr_threshold_db", "activity_decay_from_onset_db", "activity_takeover_rise_db", "onset_level_seconds",
                     "activity_hangover_seconds", "activity_merge_gap_seconds"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0")
        if not (math.isfinite(self.max_follow_seconds) and self.max_follow_seconds > 0.0):
            raise ValueError("max_follow_seconds must be finite and > 0")


@dataclass(frozen=True)
class BandSnrTimeline:
    """Row ``i`` is the analysis frame starting at ``first_hop_start_time_ns + i * hop``;
    its time is the frame centre."""

    first_hop_start_time_ns: int
    hop_duration_ns: float
    frame_duration_ns: float
    band_edges_hz: np.ndarray  # (bands + 1,)
    snr_db: np.ndarray  # uint8 (hops, bands)

    @property
    def hop_count(self) -> int:
        return int(self.snr_db.shape[0])

    def hop_index_at(self, time_ns: int) -> int:
        """Index of the first hop whose frame centre is at or after ``time_ns`` (clamped)."""
        offset = (time_ns - self.first_hop_start_time_ns - 0.5 * self.frame_duration_ns) / self.hop_duration_ns
        return int(np.clip(math.ceil(offset), 0, max(0, self.hop_count - 1)))

    def hop_centre_time_ns(self, hop_index: int) -> int:
        return int(round(self.first_hop_start_time_ns + hop_index * self.hop_duration_ns + 0.5 * self.frame_duration_ns))

    def band_indices_overlapping(self, band_min_hz: float, band_max_hz: float) -> np.ndarray:
        lower, upper = self.band_edges_hz[:-1], self.band_edges_hz[1:]
        indices = np.flatnonzero((upper > band_min_hz) & (lower < band_max_hz))
        if indices.size == 0:
            raise ValueError(f"band {band_min_hz:.0f}-{band_max_hz:.0f} Hz lies outside the analysed sub-bands")
        return indices


@dataclass
class BandSnrTimelineBuilder:
    """Accumulates owned hop rows in timeline order; rows never written stay 0 dB (inactive)."""

    hop_samples: int
    frame_samples: int
    sample_rate_hz: int
    timeline_start_time_ns: int
    band_edges_hz: np.ndarray | None = None
    _chunks: list[np.ndarray] = field(default_factory=list)
    _next_hop_index: int = 0

    def append_rows(self, first_hop_index: int, rows_snr_db: np.ndarray, band_edges_hz: np.ndarray) -> None:
        if self.band_edges_hz is None:
            self.band_edges_hz = np.asarray(band_edges_hz, dtype=np.float64)
        elif not np.array_equal(self.band_edges_hz, band_edges_hz):
            raise ValueError("sub-band edges changed between spans")
        if first_hop_index < self._next_hop_index:
            raise ValueError(f"hop rows out of order: {first_hop_index} < {self._next_hop_index}")
        band_count = self.band_edges_hz.size - 1
        if first_hop_index > self._next_hop_index:
            self._chunks.append(np.zeros((first_hop_index - self._next_hop_index, band_count), dtype=np.uint8))
        quantised = np.clip(np.rint(rows_snr_db), 0, SNR_QUANTISATION_MAX_DB).astype(np.uint8)
        self._chunks.append(quantised.reshape(-1, band_count))
        self._next_hop_index = first_hop_index + quantised.shape[0]

    def build(self) -> BandSnrTimeline:
        if self.band_edges_hz is None:
            raise ValueError("no span contributed sub-band rows")
        rows = np.concatenate(self._chunks, axis=0) if self._chunks else np.zeros((0, self.band_edges_hz.size - 1), np.uint8)
        hop_ns = self.hop_samples * NANOSECONDS_PER_SECOND / self.sample_rate_hz
        return BandSnrTimeline(
            first_hop_start_time_ns=self.timeline_start_time_ns,
            hop_duration_ns=hop_ns,
            frame_duration_ns=self.frame_samples * NANOSECONDS_PER_SECOND / self.sample_rate_hz,
            band_edges_hz=self.band_edges_hz,
            snr_db=rows,
        )


def _contiguous_runs_touching(above: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Every contiguous run of ``above`` bands that contains at least one ``seed`` band."""
    result = np.zeros_like(above)
    band = 0
    while band < above.size:
        if not above[band]:
            band += 1
            continue
        run_end = band
        while run_end < above.size and above[run_end]:
            run_end += 1
        if seed[band:run_end].any():
            result[band:run_end] = True
        band = run_end
    return result


def follow_activity_from_onset(
    timeline: BandSnrTimeline,
    *,
    onset_time_ns: int,
    band_min_hz: float,
    band_max_hz: float,
    config: SourceActivityFollowConfig,
) -> ActivityInterval:
    """``[onset, end)``: the call's time-frequency region grown from the onset's bands.

    Per hop, the active bands are the above-threshold runs within one sub-band of the previous
    hop's active bands, so a frequency sweep or a note change is followed out of the onset band.
    A cell counts when max(noise threshold, onset level - decay allowance) <= SNR <= onset level +
    takeover rise. Inactive runs up to the
    hangover are bridged. An onset whose own hop is already inactive yields one hop of activity:
    the detection itself proves the source was there at that instant.
    """
    onset_bands = np.zeros(timeline.band_edges_hz.size - 1, dtype=bool)
    onset_bands[timeline.band_indices_overlapping(band_min_hz, band_max_hz)] = True
    start_hop = timeline.hop_index_at(onset_time_ns)
    max_hops = max(1, int(round(config.max_follow_seconds * NANOSECONDS_PER_SECOND / timeline.hop_duration_ns)))
    snr_db = timeline.snr_db[start_hop : min(timeline.hop_count, start_hop + max_hops)].astype(np.float64)
    hangover_hops = int(round(config.activity_hangover_seconds * NANOSECONDS_PER_SECOND / timeline.hop_duration_ns))
    level_hops = max(1, int(round(config.onset_level_seconds * NANOSECONDS_PER_SECOND / timeline.hop_duration_ns)))
    onset_level_db = float(snr_db[:level_hops][:, onset_bands].max()) if snr_db.size else 0.0
    threshold_db = max(config.activity_snr_threshold_db, onset_level_db - config.activity_decay_from_onset_db)
    takeover_db = onset_level_db + config.activity_takeover_rise_db
    carried = onset_bands
    last_active = 0
    inactive_run = 0
    for offset, row in enumerate(snr_db):
        reach = carried.copy()
        reach[1:] |= carried[:-1]
        reach[:-1] |= carried[1:]
        own_level = (row >= threshold_db) & (row <= takeover_db)
        current = _contiguous_runs_touching(own_level, reach)
        if current.any():
            carried, last_active, inactive_run = current, offset, 0
        else:
            inactive_run += 1
            if inactive_run > hangover_hops:
                break
    end_ns = timeline.hop_centre_time_ns(start_hop + last_active) + int(round(0.5 * timeline.hop_duration_ns))
    return ActivityInterval(start_ns=int(onset_time_ns), end_ns=max(int(onset_time_ns) + 1, end_ns))


def merge_activity_intervals(intervals: Sequence[ActivityInterval], merge_gap_ns: int) -> tuple[ActivityInterval, ...]:
    """Sorted union, joining intervals separated by at most ``merge_gap_ns``."""
    merged: list[ActivityInterval] = []
    for interval in sorted(intervals, key=lambda item: item.start_ns):
        if merged and interval.start_ns <= merged[-1].end_ns + merge_gap_ns:
            merged[-1] = ActivityInterval(merged[-1].start_ns, max(merged[-1].end_ns, interval.end_ns))
        else:
            merged.append(interval)
    return tuple(merged)
