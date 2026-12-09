"""Offline multi-source bearing detection over a whole retained recording (one node).

After a recording stops, the live onset localizer (``localize_onset_clusters``)
is re-run over the stored audio in overlapping spans. Settings follow Wave 0
probe D (single tetra):

* one SRP peak per onset frame -- at ~2 kHz the 5 cm tetra's lobe is broad and
  extra peaks of the same lobe fragment into duplicate clusters that then
  crowd a real, weaker source out of ``cluster_max_count``;
* within-span persistence of 1 onset -- a single-onset call (a sweep) is real;
  persistence is demanded across spans by ``offline_source_track_linking``;
* a lower spectral-flux threshold than live: in a span that is mostly silence
  the flux MAD collapses and the std fallback is dominated by the loudest note,
  hiding the other birds' note onsets. Spurious onsets are rejected by the
  band-SNR gate here and the cross-span support check in linking.

Spans overlap; each span *owns* the onsets in its centre so every onset has
analysis context on both sides and is reported exactly once. Audio arrives as
contiguous blocks (``recording_store.TimelineBlockReader`` or
:func:`in_memory_audio_blocks`); at most one span plus one block is held.

Bearings are node-local (microphone positions are given in the node body
frame); ``offline_source_track_linking`` turns them into R5 inputs.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from minimappr.config import OnsetSrpClusteringConfig
from minimappr.core.array_spatial_alias import ArraySpatialAliasModel
from minimappr.core.offline_source_activity import BandSnrTimeline, BandSnrTimelineBuilder
from minimappr.core.onset_detection import SubbandHistory, build_subband_history
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.onset_srp_clustering import localize_onset_clusters
from minimappr.core.onset_srp_types import CLUSTER_STATUS_ACCEPTED, CLUSTER_STATUS_TENTATIVE, LocalizedOnsetCluster
from minimappr.object_render.listener_frame_trajectories import polar_from_cartesian

NANOSECONDS_PER_SECOND = 1_000_000_000

REJECTION_CLUSTER_STATUS = "cluster_status_not_accepted"
REJECTION_ONSET_OWNED_BY_NEIGHBOUR_SPAN = "onset_owned_by_neighbour_span"
REJECTION_GAP_EDGE_ONSET = "gap_edge_onset"
REJECTION_BELOW_BAND_SNR = "below_band_snr"
REJECTION_SPATIAL_ALIAS_AMBIGUOUS = "spatial_alias_ambiguous"
SPAN_SKIP_MOSTLY_UNCOVERED = "span_mostly_uncovered"
SPAN_SKIP_TAIL_TOO_SHORT = "tail_too_short"


@dataclass(frozen=True, slots=True)
class OfflineMultiSourceLocalizationConfig:
    """``span_seconds`` / ``span_hop_seconds``: analysis span and its stride; the overlap is split
    evenly as onset-ownership margin on both sides (both rounded to the onset hop).
    ``srp_peaks_per_frame`` / ``within_span_persistence_min_independent_onsets`` /
    ``onset_flux_threshold_mad_multiplier``: overrides of the live onset config (module docstring).
    ``min_detection_band_snr_db``: onset band SNR over the recording's tracked noise floor
    (a few dB above the activity threshold; low enough for faint distant birds).
    ``noise_floor_percentile`` / ``noise_floor_max_rise_db_per_span``: per-band floor = this
    percentile of the span, never rising faster than this per span (a bird singing through a
    whole span must not become the floor).
    ``gap_edge_guard_seconds``: onsets this close to uncovered audio are dropout artefacts.
    ``max_span_uncovered_fraction``: spans with more missing audio than this are skipped.
    ``accepted_cluster_statuses``: echo clusters are reflections, never sources.
    ``reject_spatially_aliased_detections``: drop clusters whose whole band lies at or above the
    reported direction's grating-lobe frequency (``core.array_spatial_alias``, from geometry):
    their peak is indistinguishable from its alias twin (R13's narrowband 6-6.6 kHz frames on the
    5 cm tetra repeatedly reported a phantom at ~130 deg az, -36 deg el)."""

    span_seconds: float = 1.5
    span_hop_seconds: float = 1.25
    srp_peaks_per_frame: int = 1
    within_span_persistence_min_independent_onsets: int = 1
    onset_flux_threshold_mad_multiplier: float = 1.5
    far_field_default_range_m: float = 50.0
    compact_array_guard: CompactArrayGuardSettings = CompactArrayGuardSettings()
    correlation_interpolation_factor: int = 4
    min_detection_band_snr_db: float = 9.0
    noise_floor_percentile: float = 20.0
    noise_floor_max_rise_db_per_span: float = 3.0
    gap_edge_guard_seconds: float = 0.1
    max_span_uncovered_fraction: float = 0.5
    accepted_cluster_statuses: tuple[str, ...] = (CLUSTER_STATUS_ACCEPTED, CLUSTER_STATUS_TENTATIVE)
    reject_spatially_aliased_detections: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.span_hop_seconds <= self.span_seconds):
            raise ValueError("span_hop_seconds must be in (0, span_seconds]")
        if self.srp_peaks_per_frame < 1 or self.within_span_persistence_min_independent_onsets < 1:
            raise ValueError("srp_peaks_per_frame and within-span persistence must be >= 1")
        if not 0.0 <= self.noise_floor_percentile <= 100.0:
            raise ValueError("noise_floor_percentile must be in [0, 100]")
        if not 0.0 <= self.max_span_uncovered_fraction <= 1.0:
            raise ValueError("max_span_uncovered_fraction must be in [0, 1]")
        for name in ("far_field_default_range_m", "onset_flux_threshold_mad_multiplier"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0.0):
                raise ValueError(f"{name} must be finite and > 0")


def offline_onset_clustering_config(
    base: OnsetSrpClusteringConfig, config: OfflineMultiSourceLocalizationConfig
) -> OnsetSrpClusteringConfig:
    """The live onset config with the offline overrides applied (the live module is untouched)."""
    return dataclasses.replace(
        base,
        enabled=True,
        srp_peaks_per_frame=config.srp_peaks_per_frame,
        persistence_min_independent_onsets=config.within_span_persistence_min_independent_onsets,
        flux_threshold_mad_multiplier=config.onset_flux_threshold_mad_multiplier,
    )


class AudioBlock(Protocol):
    """``TimelineAudioBlock`` satisfies this: contiguous blocks on one listener timeline."""

    start_time_ns: int
    samples: np.ndarray  # (channels, n)
    coverage: np.ndarray  # bool (n,)


class InMemoryAudioBlock(NamedTuple):
    start_time_ns: int
    samples: np.ndarray
    coverage: np.ndarray


def in_memory_audio_blocks(
    samples: np.ndarray, *, start_time_ns: int, sample_rate_hz: int, block_sample_count: int
) -> Iterator[InMemoryAudioBlock]:
    """Fully covered blocks over a ``(channels, n)`` array (simulation, tests)."""
    samples = np.atleast_2d(samples)
    for first in range(0, samples.shape[1], block_sample_count):
        block = samples[:, first : first + block_sample_count]
        yield InMemoryAudioBlock(
            start_time_ns + int(round(first * NANOSECONDS_PER_SECOND / sample_rate_hz)),
            block,
            np.ones(block.shape[1], dtype=bool),
        )


@dataclass(frozen=True, slots=True)
class OfflineSourceDetection:
    """One accepted onset cluster: a node-local bearing observed at its owned onsets."""

    detection_id: str
    node_id: str
    span_index: int
    onset_times_ns: tuple[int, ...]  # sorted, owned onsets only
    # Centre of each onset's analysis frame: the instant the bearing describes.
    bearing_times_ns: tuple[int, ...]
    direction_node_local: tuple[float, float, float]  # unit vector
    azimuth_deg: float
    elevation_deg: float
    band_min_hz: float
    band_max_hz: float
    weight: float
    confidence: float
    onset_band_snr_db: float
    cluster_status: str
    cluster_status_reasons: tuple[str, ...]

    @property
    def first_onset_time_ns(self) -> int:
        return self.onset_times_ns[0]


@dataclass(frozen=True, slots=True)
class OfflineSpanReport:
    span_index: int
    start_time_ns: int
    sample_count: int
    uncovered_fraction: float
    skipped_reason: str | None
    onset_count: int
    frame_count: int
    cluster_count: int
    detection_count: int
    rejection_counts: dict[str, int]
    elapsed_seconds: float


@dataclass(frozen=True)
class OfflineNodeLocalizationResult:
    node_id: str
    sample_rate_hz: int
    detections: tuple[OfflineSourceDetection, ...]
    span_reports: tuple[OfflineSpanReport, ...]
    band_snr_timeline: BandSnrTimeline
    audio_duration_seconds: float
    processing_seconds: float  # wall clock
    processing_cpu_seconds: float  # process CPU time (less sensitive to a loaded machine)
    onset_clustering_config: OnsetSrpClusteringConfig

    @property
    def real_time_factor(self) -> float:
        return self.processing_seconds / self.audio_duration_seconds if self.audio_duration_seconds > 0 else math.nan

    @property
    def cpu_real_time_factor(self) -> float:
        return self.processing_cpu_seconds / self.audio_duration_seconds if self.audio_duration_seconds > 0 else math.nan


@dataclass(frozen=True, slots=True)
class _SpanWindow:
    index: int
    start_sample: int
    samples: np.ndarray
    coverage: np.ndarray
    owned_start_sample: int  # absolute
    owned_end_sample: int  # absolute, exclusive


@dataclass(frozen=True, slots=True)
class _SpanGeometry:
    span_samples: int
    hop_samples: int
    margin_samples: int


def _span_geometry(config: OfflineMultiSourceLocalizationConfig, sample_rate_hz: int, onset_hop_samples: int) -> _SpanGeometry:
    def round_to_hops(seconds: float) -> int:
        return max(1, int(round(seconds * sample_rate_hz / onset_hop_samples))) * onset_hop_samples

    span_samples = round_to_hops(config.span_seconds)
    hop_samples = min(span_samples, round_to_hops(config.span_hop_seconds))
    margin_samples = ((span_samples - hop_samples) // (2 * onset_hop_samples)) * onset_hop_samples
    return _SpanGeometry(span_samples, hop_samples, margin_samples)


def _iterate_span_windows(
    blocks: Iterable[AudioBlock], *, sample_rate_hz: int, geometry: _SpanGeometry
) -> Iterator[tuple[int, _SpanWindow]]:
    """Yields ``(timeline_start_time_ns, window)``; raises on non-contiguous blocks."""
    buffer: np.ndarray | None = None
    coverage = np.zeros(0, dtype=bool)
    buffer_start = 0
    received = 0
    timeline_start_ns: int | None = None
    index = 0
    for block in blocks:
        samples = np.atleast_2d(np.asarray(block.samples, dtype=np.float64))
        if timeline_start_ns is None:
            timeline_start_ns = int(block.start_time_ns)
            buffer = np.zeros((samples.shape[0], 0))
        expected_ns = timeline_start_ns + received * NANOSECONDS_PER_SECOND / sample_rate_hz
        if abs(block.start_time_ns - expected_ns) > NANOSECONDS_PER_SECOND / sample_rate_hz:
            raise ValueError(f"audio block at {block.start_time_ns} ns is not contiguous (expected {expected_ns:.0f} ns)")
        buffer = np.concatenate([buffer, samples], axis=1)
        coverage = np.concatenate([coverage, np.asarray(block.coverage, dtype=bool)])
        received += samples.shape[1]
        while buffer.shape[1] >= geometry.span_samples:
            owned_start = buffer_start + (geometry.margin_samples if index else 0)
            owned_end = buffer_start + geometry.margin_samples + geometry.hop_samples
            yield timeline_start_ns, _SpanWindow(
                index, buffer_start, buffer[:, : geometry.span_samples], coverage[: geometry.span_samples],
                owned_start, owned_end,
            )
            buffer, coverage = buffer[:, geometry.hop_samples :], coverage[geometry.hop_samples :]
            buffer_start += geometry.hop_samples
            index += 1
    if timeline_start_ns is None:
        return
    owned_start = buffer_start + (geometry.margin_samples if index else 0)
    if received > owned_start:
        yield timeline_start_ns, _SpanWindow(index, buffer_start, buffer, coverage, owned_start, received)


def _hop_coverage(history: SubbandHistory, coverage: np.ndarray) -> np.ndarray:
    """True where a hop's whole analysis frame is covered audio."""
    hop_count = history.energy_db.shape[0]
    uncovered_prefix = np.concatenate([[0], np.cumsum(~coverage)])
    starts = np.arange(hop_count) * history.hop_samples
    ends = np.minimum(starts + history.frame_samples, coverage.size)
    return (uncovered_prefix[ends] - uncovered_prefix[starts]) == 0


class _NoiseFloorTracker:
    def __init__(self, percentile: float, max_rise_db_per_span: float) -> None:
        self._percentile = percentile
        self._max_rise_db = max_rise_db_per_span
        self.floor_db: np.ndarray | None = None

    def update(self, energy_db: np.ndarray, covered_hops: np.ndarray) -> np.ndarray | None:
        if covered_hops.any():
            span_floor = np.percentile(energy_db[covered_hops], self._percentile, axis=0)
            self.floor_db = span_floor if self.floor_db is None else np.minimum(span_floor, self.floor_db + self._max_rise_db)
        return self.floor_db


def _onset_band_snr_db(history: SubbandHistory, floor_db: np.ndarray, onset_sample: int, band: tuple[float, float],
                       frame_hops: int) -> float:
    edges = history.band_edges_hz
    bands = np.flatnonzero((edges[1:] > band[0]) & (edges[:-1] < band[1]))
    first = min(onset_sample // history.hop_samples, history.energy_db.shape[0] - 1)
    rows = history.energy_db[first : first + max(1, frame_hops)]
    if bands.size == 0 or rows.size == 0:
        return -math.inf
    return float(np.max(np.mean(rows[:, bands], axis=0) - floor_db[bands]))


class _NodeSpanAnalyser:
    """Runs the onset localizer on one span and turns its clusters into detections."""

    def __init__(self, *, node_id: str, microphone_positions_node_local_m: np.ndarray, sample_rate_hz: int,
                 sound_speed_mps: float, onset_config: OnsetSrpClusteringConfig,
                 config: OfflineMultiSourceLocalizationConfig) -> None:
        self.node_id = node_id
        self.sample_rate_hz = sample_rate_hz
        self.sound_speed_mps = sound_speed_mps
        self.onset_config = onset_config
        self.config = config
        self.sensor_ids = [f"{node_id}:mic{channel}" for channel in range(microphone_positions_node_local_m.shape[0])]
        self.positions = {sid: microphone_positions_node_local_m[i] for i, sid in enumerate(self.sensor_ids)}
        self.centroid = microphone_positions_node_local_m.mean(axis=0)
        self.alias_model = ArraySpatialAliasModel(
            microphone_positions_node_local_m, sound_speed_mps=sound_speed_mps, max_frequency_hz=onset_config.band_max_hz
        )
        self.floor = _NoiseFloorTracker(config.noise_floor_percentile, config.noise_floor_max_rise_db_per_span)
        self.frame_hops = 1
        self.guard_samples = int(round(config.gap_edge_guard_seconds * sample_rate_hz))
        self.bearing_time_offset_ns = int(round(
            (0.5 * onset_config.frame_seconds - onset_config.frame_pre_roll_seconds) * NANOSECONDS_PER_SECOND
        ))

    def subband_history(self, window: _SpanWindow) -> SubbandHistory:
        history = build_subband_history(
            window.samples.mean(axis=0), sample_rate_hz=self.sample_rate_hz, hop_seconds=self.onset_config.hop_seconds,
            band_min_hz=self.onset_config.band_min_hz, band_max_hz=self.onset_config.band_max_hz,
            band_count=self.onset_config.subband_count,
        )
        self.frame_hops = max(1, int(round(self.onset_config.frame_seconds * self.sample_rate_hz / history.hop_samples)))
        return history

    def analyse(self, window: _SpanWindow, history: SubbandHistory, timeline_start_ns: int, rejections: Counter) -> tuple[list[OfflineSourceDetection], int, int, int]:
        floor_db = self.floor.floor_db
        result = localize_onset_clusters(
            sensor_signals={sid: window.samples[i] for i, sid in enumerate(self.sensor_ids)},
            sensor_positions=self.positions,
            sensor_node_ids={sid: self.node_id for sid in self.sensor_ids},
            sample_rate_hz=self.sample_rate_hz,
            sound_speed_mps=self.sound_speed_mps,
            config=self.onset_config,
            interpolation_factor=self.config.correlation_interpolation_factor,
            far_field_default_range_m=self.config.far_field_default_range_m,
            compact_array_guard=self.config.compact_array_guard,
        )
        detections = []
        for cluster in result.clusters:
            detection = self._detection(window, cluster, history, floor_db, timeline_start_ns, len(detections), rejections)
            if detection is not None:
                detections.append(detection)
        return detections, result.onset_count, result.frame_count, len(result.clusters)

    def _detection(self, window, cluster: LocalizedOnsetCluster, history, floor_db, timeline_start_ns, ordinal,
                   rejections: Counter) -> OfflineSourceDetection | None:
        if cluster.status not in self.config.accepted_cluster_statuses:
            rejections[REJECTION_CLUSTER_STATUS] += 1
            return None
        owned = sorted(
            sample for sample in set(cluster.onset_samples)
            if window.owned_start_sample <= window.start_sample + sample < window.owned_end_sample
        )
        if not owned:
            rejections[REJECTION_ONSET_OWNED_BY_NEIGHBOUR_SPAN] += 1
            return None
        uncovered = np.flatnonzero(~window.coverage)
        if uncovered.size and np.min(np.abs(uncovered[:, None] - np.asarray(owned)[None, :])) <= self.guard_samples:
            rejections[REJECTION_GAP_EDGE_ONSET] += 1
            return None
        band = (cluster.band_min_hz, cluster.band_max_hz)
        snr_db = max(_onset_band_snr_db(history, floor_db, sample, band, self.frame_hops) for sample in owned)
        if snr_db < self.config.min_detection_band_snr_db:
            rejections[REJECTION_BELOW_BAND_SNR] += 1
            return None
        direction = np.asarray(cluster.position_m, dtype=np.float64) - self.centroid
        direction /= np.linalg.norm(direction)
        if (self.config.reject_spatially_aliased_detections
                and band[0] >= self.alias_model.spatial_alias_onset_frequency_hz(direction)):
            rejections[REJECTION_SPATIAL_ALIAS_AMBIGUOUS] += 1
            return None
        azimuth_deg, elevation_deg, _ = polar_from_cartesian(direction)
        onset_times_ns = tuple(
            timeline_start_ns + int(round((window.start_sample + sample) * NANOSECONDS_PER_SECOND / self.sample_rate_hz))
            for sample in owned
        )
        return OfflineSourceDetection(
            detection_id=f"{self.node_id}:span{window.index}:det{ordinal}",
            node_id=self.node_id,
            span_index=window.index,
            onset_times_ns=onset_times_ns,
            bearing_times_ns=tuple(time_ns + self.bearing_time_offset_ns for time_ns in onset_times_ns),
            direction_node_local=(float(direction[0]), float(direction[1]), float(direction[2])),
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            band_min_hz=float(cluster.band_min_hz),
            band_max_hz=float(cluster.band_max_hz),
            weight=float(cluster.weight),
            confidence=float(cluster.confidence),
            onset_band_snr_db=snr_db,
            cluster_status=cluster.status,
            cluster_status_reasons=tuple(cluster.status_reasons),
        )


def localize_offline_node_sources(
    *,
    node_id: str,
    audio_blocks: Iterable[AudioBlock],
    microphone_positions_node_local_m: np.ndarray,
    sample_rate_hz: int,
    sound_speed_mps: float,
    base_onset_clustering_config: OnsetSrpClusteringConfig,
    config: OfflineMultiSourceLocalizationConfig = OfflineMultiSourceLocalizationConfig(),
) -> OfflineNodeLocalizationResult:
    """Detections for one node over the whole recording, plus its sub-band SNR timeline.

    CPU-bound (probe D: RTF ~0.06 per span); callers run it off the event loop.
    """
    positions = np.asarray(microphone_positions_node_local_m, dtype=np.float64)
    onset_config = offline_onset_clustering_config(base_onset_clustering_config, config)
    analyser = _NodeSpanAnalyser(
        node_id=node_id, microphone_positions_node_local_m=positions, sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed_mps, onset_config=onset_config, config=config,
    )
    onset_hop_samples = max(1, int(round(onset_config.hop_seconds * sample_rate_hz)))
    geometry = _span_geometry(config, sample_rate_hz, onset_hop_samples)
    builder: BandSnrTimelineBuilder | None = None
    detections: list[OfflineSourceDetection] = []
    reports: list[OfflineSpanReport] = []
    total_samples = 0
    started = time.perf_counter()
    cpu_started = time.process_time()
    for timeline_start_ns, window in _iterate_span_windows(audio_blocks, sample_rate_hz=sample_rate_hz, geometry=geometry):
        span_started = time.perf_counter()
        total_samples = max(total_samples, window.start_sample + window.samples.shape[1])
        uncovered_fraction = float(np.mean(~window.coverage)) if window.coverage.size else 1.0
        rejections: Counter = Counter()
        skipped_reason = None
        span_detections: list[OfflineSourceDetection] = []
        onset_count = frame_count = cluster_count = 0
        history = analyser.subband_history(window) if window.samples.shape[1] > 0 else None
        if history is None or history.energy_db.shape[0] < 2 * analyser.frame_hops:
            skipped_reason = SPAN_SKIP_TAIL_TOO_SHORT
        elif uncovered_fraction > config.max_span_uncovered_fraction:
            skipped_reason = SPAN_SKIP_MOSTLY_UNCOVERED
        if history is not None and history.energy_db.shape[0] > 0:
            covered_hops = _hop_coverage(history, window.coverage)
            floor_db = analyser.floor.update(history.energy_db, covered_hops)
            if builder is None:
                builder = BandSnrTimelineBuilder(history.hop_samples, history.frame_samples, sample_rate_hz, timeline_start_ns)
            if floor_db is not None:
                hop_starts = window.start_sample + np.arange(history.energy_db.shape[0]) * history.hop_samples
                owned_rows = (hop_starts >= window.owned_start_sample) & (hop_starts < window.owned_end_sample)
                snr = np.where(covered_hops[:, None], history.energy_db - floor_db[None, :], 0.0)[owned_rows]
                if owned_rows.any():
                    builder.append_rows(int(hop_starts[owned_rows][0] // history.hop_samples), snr, history.band_edges_hz)
            if skipped_reason is None and floor_db is not None:
                span_detections, onset_count, frame_count, cluster_count = analyser.analyse(
                    window, history, timeline_start_ns, rejections
                )
        detections.extend(span_detections)
        reports.append(OfflineSpanReport(
            span_index=window.index,
            start_time_ns=timeline_start_ns + int(round(window.start_sample * NANOSECONDS_PER_SECOND / sample_rate_hz)),
            sample_count=int(window.samples.shape[1]), uncovered_fraction=uncovered_fraction,
            skipped_reason=skipped_reason, onset_count=onset_count, frame_count=frame_count,
            cluster_count=cluster_count, detection_count=len(span_detections), rejection_counts=dict(rejections),
            elapsed_seconds=time.perf_counter() - span_started,
        ))
    if builder is None:
        raise ValueError(f"node {node_id!r}: no audio long enough to analyse")
    return OfflineNodeLocalizationResult(
        node_id=node_id,
        sample_rate_hz=sample_rate_hz,
        detections=tuple(detections),
        span_reports=tuple(reports),
        band_snr_timeline=builder.build(),
        audio_duration_seconds=total_samples / sample_rate_hz,
        processing_seconds=time.perf_counter() - started,
        processing_cpu_seconds=time.process_time() - cpu_started,
        onset_clustering_config=onset_config,
    )
