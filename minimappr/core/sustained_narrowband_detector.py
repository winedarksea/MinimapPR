"""Sustained narrowband detector (use-case plan 2B): Python mirror of
``minimappr-core/src/detector_families/sustained_narrowband_detector.rs``.

Why: a faint coyote howl or FM tone 3-6 dB over the in-band floor barely
moves a full-band frame RMS, so no broadband trigger opens on it, yet in its
own narrow band it stands well clear of the floor for seconds. The detector
runs the Stage 1 band analyzer and gated noise floor
(``core/stage1_band_analysis.py``) at the node's sample rate and integrates
narrowband contrast over time:

- contrast per frame = strongest band's excess over its floor minus the
  larger of the median band's excess and its flank bands' mean excess
  (never below 0), capped: a broadband burst (raindrop) lifting every band,
  or a smooth tilted thump (wind, footsteps) lifting the low bands together,
  scores ~0, and one loud click cannot open alone;
- evidence is a one-sided CUSUM of ``(contrast - reference) * hop``: it
  drains in noise and accumulates while a call stays above the reference;
- open when evidence reaches ``open_evidence_db_seconds`` after at least
  ``minimum_call_seconds_to_open``; close after ``close_release_seconds``
  below ``call_contrast_db`` or when the call reaches ``max_open_seconds``.

The closed event carries the call span (first to last call-level frame),
which the families wiring turns into an open-to-close solve span so
cross-node correlation covers the whole call. Sans-IO; parity with Rust via
the sidecar ``detector-family-oracle`` (``sustained_narrowband_detector`` case).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from minimappr.core.stage1_band_analysis import (
    STAGE1_BASE_SAMPLE_RATE_HZ,
    GatedNoiseFloorTracker,
    Stage1BandAnalysisConfiguration,
    SubBandEnergyAnalyzer,
    configuration_at_sample_rate,
    energy_ratio_db,
    round_half_away_from_zero,
)


@dataclass(frozen=True, slots=True)
class SustainedNarrowbandDetectorConfiguration:
    """Defaults equal Rust's `SustainedNarrowbandDetectorConfiguration::default()`
    (the parity test asserts it through the oracle)."""

    # 20 ms hop and an 85 ms window at 48 kHz (durations kept at every rate):
    # the long window resolves ~12 Hz bins, so a tone's energy lands in few bins.
    hop_samples_at_base_rate: int = 960
    analysis_window_samples_at_base_rate: int = 4096
    # 200 Hz-4 kHz: howl fundamentals (~300-1200 Hz) and their low harmonics,
    # most FM tones; below 200 Hz wind and traffic rumble dominate.
    band_count: int = 48
    lowest_band_edge_hz: float = 200.0
    highest_band_edge_hz: float = 4000.0
    minimum_band_width_bins: int = 3
    # 100 ms of band-energy averaging: steadies chi-square flicker of narrow
    # bands; a sustained call loses nothing.
    band_energy_smoothing_frames: int = 5
    # Gated floor (per 20 ms frame): 1 s fast warm-up, then a slow symmetric
    # EMA inside the gate and a near-frozen rise above it (a 4 s call lifts
    # its own floor by well under 1 dB).
    noise_floor_warmup_frames: int = 50
    noise_floor_warmup_smoothing: float = 0.1
    noise_floor_tracking_smoothing: float = 0.01
    noise_floor_rise_while_active_smoothing: float = 0.0005
    noise_floor_fall_smoothing: float = 0.05
    noise_floor_update_gate_db: float = 3.0
    # Flank reference: skip the peak's neighbour (a vibrato tone spreads into
    # it), then 3 bands each side; a tone's flank is noise, a tilt's is not.
    flank_guard_bands: int = 1
    flank_width_bands: int = 3
    # One frame's contrast counts at most this much evidence (a click cannot open).
    frame_contrast_ceiling_db: float = 15.0
    # CUSUM drift: noise contrast (max-over-bands flicker, ~1-2.5 dB) drains.
    evidence_reference_contrast_db: float = 3.0
    open_evidence_db_seconds: float = 3.0
    minimum_call_seconds_to_open: float = 0.5
    # A frame at or above this contrast is part of the call: it starts the
    # call span, extends it and holds it open. Well above noise flicker (p99
    # ~4 dB in rain) so the span ends with the call.
    call_contrast_db: float = 5.0
    close_release_seconds: float = 0.3
    # The family policy's max_solve_span_seconds; a longer call closes here
    # and re-accumulates for its next segment.
    max_open_seconds: float = 4.0

    def stage1_configuration(self, sample_rate_hz: int) -> Stage1BandAnalysisConfiguration:
        base = Stage1BandAnalysisConfiguration(
            input_sample_rate_hz=STAGE1_BASE_SAMPLE_RATE_HZ,
            hop_length_samples=self.hop_samples_at_base_rate,
            analysis_window_samples=self.analysis_window_samples_at_base_rate,
            band_count=self.band_count,
            history_lowest_band_edge_hz=self.lowest_band_edge_hz,
            history_highest_band_edge_hz=self.highest_band_edge_hz,
            minimum_band_width_bins=self.minimum_band_width_bins,
            noise_floor_warmup_frames=self.noise_floor_warmup_frames,
            noise_floor_warmup_smoothing=self.noise_floor_warmup_smoothing,
            noise_floor_tracking_smoothing=self.noise_floor_tracking_smoothing,
            noise_floor_rise_while_active_smoothing=self.noise_floor_rise_while_active_smoothing,
            noise_floor_fall_smoothing=self.noise_floor_fall_smoothing,
            noise_floor_update_gate_db=self.noise_floor_update_gate_db,
        )
        return configuration_at_sample_rate(base, sample_rate_hz)

    def to_wire(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SustainedNarrowbandOpened:
    frame_index: int
    decision_sample_index: int
    call_start_sample_index: int
    contrast_db: float
    evidence_db_seconds: float


@dataclass(frozen=True, slots=True)
class SustainedNarrowbandClosed:
    frame_index: int
    decision_sample_index: int
    call_start_sample_index: int
    # End of the last call-level frame (the cap frame when capped).
    call_end_sample_index: int
    band_low_hz: float
    band_high_hz: float
    peak_contrast_db: float
    reached_max_open_seconds: bool


SustainedNarrowbandEvent = SustainedNarrowbandOpened | SustainedNarrowbandClosed


@dataclass(frozen=True, slots=True)
class SustainedNarrowbandFrameDiagnostics:
    frame_index: int
    frame_end_sample_index: int
    contrast_db: float
    evidence_db_seconds: float
    peak_band_index: int


def frames_for_seconds(seconds: float, hop_seconds: float) -> int:
    """At least one frame; rounded as Rust rounds."""
    return max(1, round_half_away_from_zero(seconds / hop_seconds))


class SustainedNarrowbandDetector:
    """One node's detector at one sample rate. Feed contiguous blocks with
    `process_block`; a gap or overlap restarts the analysis window (floor kept)."""

    def __init__(self, configuration: SustainedNarrowbandDetectorConfiguration, sample_rate_hz: int) -> None:
        self.configuration = configuration
        self.sample_rate_hz = int(sample_rate_hz)
        self.stage1 = configuration.stage1_configuration(self.sample_rate_hz)
        self._analyzer = SubBandEnergyAnalyzer(self.stage1)
        self._floor = GatedNoiseFloorTracker(self.stage1)
        self._hop_seconds = self.stage1.hop_length_samples / self.sample_rate_hz
        self._minimum_call_frames = frames_for_seconds(configuration.minimum_call_seconds_to_open, self._hop_seconds)
        self._close_release_frames = frames_for_seconds(configuration.close_release_seconds, self._hop_seconds)
        self._analysis: np.ndarray | None = None
        self._next_expected_sample_index: int | None = None
        self._samples_since_last_frame = 0
        self._recent_band_energies: deque[np.ndarray] = deque(maxlen=max(1, configuration.band_energy_smoothing_frames))
        self._frame_index = 0
        self._evidence_db_seconds = 0.0
        self._call_start_frame_index: int | None = None
        self._call_start_sample_index = 0
        self._band_low_index = 0
        self._band_high_index = 0
        self._peak_contrast_db = 0.0
        self._is_open = False
        self._frames_below_close = 0
        self._last_active_end_sample_index = 0
        self.stream_discontinuities = 0
        self.frame_diagnostics: list[SustainedNarrowbandFrameDiagnostics] | None = None

    @property
    def band_layouts(self):
        return self._analyzer.band_layouts

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def open_call_start_sample_index(self) -> int | None:
        return self._call_start_sample_index if self._is_open else None

    def record_frame_diagnostics(self) -> None:
        self.frame_diagnostics = []

    def process_block(self, first_sample_index: int, channels: np.ndarray) -> list[SustainedNarrowbandEvent]:
        """`channels`: (channels, samples) float, full scale 1.0, device-clock contiguous."""
        block = np.atleast_2d(np.asarray(channels, dtype=np.float32))
        window = self.stage1.analysis_window_samples
        hop = self.stage1.hop_length_samples
        if self._next_expected_sample_index is None:
            self._next_expected_sample_index = int(first_sample_index)
        elif int(first_sample_index) != self._next_expected_sample_index:
            self.stream_discontinuities += 1
            self._analysis = None
            self._samples_since_last_frame = 0
            self._recent_band_energies.clear()
            self._next_expected_sample_index = int(first_sample_index)
        if self._analysis is None or self._analysis.shape[0] != block.shape[0]:
            self._analysis = np.zeros((block.shape[0], 0), dtype=np.float32)
            self._samples_since_last_frame = 0
        history = np.concatenate([self._analysis, block], axis=1)
        history_start_index = self._next_expected_sample_index - self._analysis.shape[1]
        events: list[SustainedNarrowbandEvent] = []
        # Frames fire where the window is full and a hop has elapsed (Rust's per-sample loop).
        samples_in_history_before_block = self._analysis.shape[1]
        position = samples_in_history_before_block + max(
            window - samples_in_history_before_block, hop - self._samples_since_last_frame
        )
        last_frame_end: int | None = None
        while position <= history.shape[1]:
            self._analyze_frame(history[:, position - window : position], history_start_index + position, events)
            last_frame_end = position
            position += hop
        if last_frame_end is not None:
            self._samples_since_last_frame = history.shape[1] - last_frame_end
        else:
            self._samples_since_last_frame += block.shape[1]
        self._analysis = history[:, -window:] if history.shape[1] > window else history
        self._next_expected_sample_index += block.shape[1]
        return events

    def _analyze_frame(self, frame: np.ndarray, frame_end_sample_index: int, events: list) -> None:
        band_energies = self._analyzer.band_energies(frame).mean(axis=0)
        self._recent_band_energies.append(band_energies)
        smoothed = np.mean(np.stack(self._recent_band_energies), axis=0)
        if self._floor.frames_observed >= self.stage1.noise_floor_warmup_frames:
            self._evaluate(smoothed, frame_end_sample_index, events)
        self._floor.update(smoothed)
        self._frame_index += 1

    def _flank_mean_excess_db(self, excess_db: np.ndarray, peak_band_index: int) -> float:
        """Mean excess of the bands guard+1..guard+width away from the peak (those that exist)."""
        nearest_offset = self.configuration.flank_guard_bands + 1
        farthest_offset = self.configuration.flank_guard_bands + self.configuration.flank_width_bands
        flank = [
            float(excess_db[band_index])
            for offset in range(nearest_offset, farthest_offset + 1)
            for band_index in (peak_band_index - offset, peak_band_index + offset)
            if 0 <= band_index < excess_db.size
        ]
        return sum(flank) / len(flank) if flank else float("-inf")

    def _evaluate(self, smoothed: np.ndarray, frame_end_sample_index: int, events: list) -> None:
        configuration = self.configuration
        excess_db = energy_ratio_db(smoothed, self._floor.band_floor_energies)
        peak_band_index = int(np.argmax(excess_db))
        median_excess_db = float(np.sort(excess_db)[excess_db.size // 2])
        reference_excess_db = max(median_excess_db, self._flank_mean_excess_db(excess_db, peak_band_index), 0.0)
        contrast_db = min(
            float(excess_db[peak_band_index]) - reference_excess_db, configuration.frame_contrast_ceiling_db
        )
        self._evidence_db_seconds = max(
            0.0,
            self._evidence_db_seconds + (contrast_db - configuration.evidence_reference_contrast_db) * self._hop_seconds,
        )
        is_call_frame = contrast_db >= configuration.call_contrast_db
        if not self._is_open and self._evidence_db_seconds == 0.0:
            self._call_start_frame_index = None
        elif not self._is_open and self._call_start_frame_index is None and is_call_frame:
            # The call starts at its first call-level frame, not where noise
            # flicker first lifted the evidence (the CUSUM change point).
            self._call_start_frame_index = self._frame_index
            self._call_start_sample_index = frame_end_sample_index - self.stage1.analysis_window_samples
            self._band_low_index = self._band_high_index = peak_band_index
            self._peak_contrast_db = contrast_db
        if self._call_start_frame_index is not None and is_call_frame:
            self._band_low_index = min(self._band_low_index, peak_band_index)
            self._band_high_index = max(self._band_high_index, peak_band_index)
            self._peak_contrast_db = max(self._peak_contrast_db, contrast_db)
        if self.frame_diagnostics is not None:
            self.frame_diagnostics.append(
                SustainedNarrowbandFrameDiagnostics(
                    self._frame_index, frame_end_sample_index, contrast_db, self._evidence_db_seconds, peak_band_index
                )
            )
        if not self._is_open:
            if (
                self._call_start_frame_index is not None
                and self._evidence_db_seconds >= configuration.open_evidence_db_seconds
                and self._frame_index - self._call_start_frame_index + 1 >= self._minimum_call_frames
            ):
                self._is_open = True
                self._frames_below_close = 0
                self._last_active_end_sample_index = frame_end_sample_index
                events.append(
                    SustainedNarrowbandOpened(
                        self._frame_index,
                        frame_end_sample_index,
                        self._call_start_sample_index,
                        contrast_db,
                        self._evidence_db_seconds,
                    )
                )
            return
        if is_call_frame:
            self._frames_below_close = 0
            self._last_active_end_sample_index = frame_end_sample_index
        else:
            self._frames_below_close += 1
        open_seconds = (frame_end_sample_index - self._call_start_sample_index) / self.sample_rate_hz
        reached_cap = open_seconds >= configuration.max_open_seconds
        if not reached_cap and self._frames_below_close < self._close_release_frames:
            return
        layouts = self._analyzer.band_layouts
        events.append(
            SustainedNarrowbandClosed(
                self._frame_index,
                frame_end_sample_index,
                self._call_start_sample_index,
                frame_end_sample_index if reached_cap else self._last_active_end_sample_index,
                layouts[self._band_low_index].low_edge_hz,
                layouts[self._band_high_index].high_edge_hz,
                self._peak_contrast_db,
                reached_cap,
            )
        )
        self._is_open = False
        self._evidence_db_seconds = 0.0
        self._call_start_frame_index = None
