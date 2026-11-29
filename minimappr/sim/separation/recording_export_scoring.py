"""Score a rendered object recording's exports against the simulated scene's ground truth.

Inputs are what a user downloads (stem WAVs, trajectory JSON, third-order AmbiX, ADM BWF,
IAMF/MP4), never renderer internals, so the R15 qualification suite measures the product.

* Stems: per object SI-SDR / SIR (M3) after mapping exported objects to true sources by
  trajectory (M4 Hungarian match). Stems estimate the pressure at the capsule centroid; the
  scoring reference is the source image at a reference capsule, so each stem is re-projected
  there through the near-field steering model at the TRUE (time-averaged) source position:
  a scoring alignment only, identical for ground-truth and offline-localized renders.
* Directions: per object over its solo activity (no other scored source active), signed;
  objects from the full order-3 AmbiX (signed steered response), the bed from its first-order
  part in the A-to-B's valid band (R2: <= ~3 kHz on the 5 cm tetra).
* Bed energy drop in the bird band vs the plain A-to-B of the same capture.
* ADM: EBU reference render (R7); each object's energy should land in the speaker nearest
  its listener azimuth (only gated when that speaker is unambiguous).
* Layouts (soundfile + ffprobe) and download contents.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from scipy import signal as scipy_signal

from minimappr.models import NodeOrientation
from minimappr.object_render.steering_vectors import centroid_relative_microphone_positions, near_field_steering_vectors
from minimappr.sim.separation.oracle_reference_separators import SeparationSceneGroundTruth
from minimappr.sim.separation.separation_metrics import BandLimitConfig, SeparationMetricConfig
from minimappr.sim.separation.separation_report import SceneSeparationReport, evaluate_source_estimates
from minimappr.sim.separation.spatial_direction_metrics import (
    AmbisonicDirectionEstimatorConfig,
    AmbisonicDirectionEstimatorMethod,
    SignedDirectionErrorDegrees,
    azimuth_elevation_deg_from_direction_vectors,
    direction_unit_vectors_from_azimuth_elevation_deg,
    great_circle_angle_deg,
    score_ambisonic_direction_against_ground_truth,
)
from minimappr.sim.separation.trajectory_scoring import (
    MultiSourceTrajectoryScore,
    SourceDirectionTrajectory,
    interpolate_trajectory_unit_vectors,
    score_multi_source_trajectories,
)
from minimappr.spatial_audio.geometry import orientation_rotation_matrix
from minimappr.spatial_audio.linear_atob import atob_foa

NANOSECONDS_PER_SECOND = 1_000_000_000
FIRST_ORDER_CHANNEL_COUNT = 4
W_CHANNEL = 0
# BS.2051 speaker names: layer letter + signed 3-digit azimuth (e.g. "M+030", "U-110").
SPEAKER_NAME_PATTERN = re.compile(r"^(?P<layer>[MUB])(?P<azimuth>[+-]\d{3})$")
SPEAKER_LAYER_ELEVATION_DEG = {"M": 0.0, "U": 30.0, "B": -30.0}


@dataclass(frozen=True)
class RecordingExportScoringConfig:
    """Measurement constants (bands follow the plan's acceptance definitions)."""

    reference_channel: int = 0
    separation_band: BandLimitConfig = BandLimitConfig(2000.0, 8000.0)
    object_direction_band_hz: tuple[float, float] = (500.0, 8000.0)
    # Tetra A-to-B direction is only valid below the spatial-alias limit (R2, ~3.4 kHz).
    bed_direction_band_hz: tuple[float, float] = (500.0, 3000.0)
    bed_energy_band: BandLimitConfig = BandLimitConfig(2000.0, 8000.0)
    # Solo windows shrink by the guard at both ends (fades, arrival spread) and must stay this long.
    solo_window_edge_guard_seconds: float = 0.05
    minimum_solo_window_seconds: float = 0.25
    fidelity_low_hz: float = 1000.0
    fidelity_high_hz: float = 10000.0
    fidelity_bands_per_octave: int = 3
    fidelity_welch_segment_samples: int = 4096
    adm_target_layout: str = "0+5+0"
    # Strict mode rejects sub-nanosecond decimal rounding of frame-exact block times (see
    # ``adm_block_timing_max_gap_seconds``); scoring renders non-strict and reports the gap.
    adm_fail_on_block_timing_warnings: bool = False
    # The nearest speaker is gated only when the runner-up is this much farther away.
    adm_unambiguous_speaker_margin_deg: float = 10.0
    third_order_channel_count: int = 16
    third_order_iamf_layout: str = "ambisonic 3"


DEFAULT_RECORDING_EXPORT_SCORING_CONFIG = RecordingExportScoringConfig()


@dataclass(frozen=True)
class SceneSourceTruth:
    """One source seen from the node: times relative to the node's audio start (arrival time)."""

    source_id: str
    times_s: np.ndarray
    centroid_relative_positions_site_m: np.ndarray  # (n, 3) site ENU, from the capsule centroid
    listener_positions_m: np.ndarray  # (n, 3) node body (listener) frame
    activity_intervals_s: tuple[tuple[float, float], ...]

    @property
    def direction_trajectory(self) -> SourceDirectionTrajectory:
        azimuth, elevation = azimuth_elevation_deg_from_direction_vectors(self.listener_positions_m)
        return SourceDirectionTrajectory(self.times_s, azimuth, elevation, self.activity_intervals_s)

    def mean_listener_direction_deg(self, windows_s: Sequence[tuple[float, float]]) -> tuple[float, float]:
        query = np.concatenate([np.linspace(start, end, 16) for start, end in windows_s])
        vector = interpolate_trajectory_unit_vectors(self.direction_trajectory, query).mean(axis=0)
        azimuth, elevation = azimuth_elevation_deg_from_direction_vectors(vector[None, :])
        return float(azimuth[0]), float(elevation[0])


def build_scene_source_truths(
    ground_truth: SeparationSceneGroundTruth, node_orientation: NodeOrientation | None = None
) -> dict[str, SceneSourceTruth]:
    """Every scored source's arrival-time geometry at the node, in the (optionally rotated) listener frame."""
    centroid_site_m = np.asarray(ground_truth.sensor_positions_m, dtype=np.float64).mean(axis=0)
    rotation = orientation_rotation_matrix(node_orientation)
    speed = ground_truth.speed_of_sound_mps
    truths = {}
    for source_id in ground_truth.scored_source_ids:
        source = ground_truth.stem_bundle.source(source_id)
        rows = source.trajectory_rows_seconds()
        intervals = source.emission_intervals_seconds()
        emission_times = np.unique(np.concatenate([rows[:, 0], np.ravel(intervals)]))
        positions = np.stack([np.interp(emission_times, rows[:, 0], rows[:, axis]) for axis in (1, 2, 3)], axis=-1)
        relative = positions - centroid_site_m
        arrival_s = emission_times - ground_truth.audio_start_session_seconds + np.linalg.norm(relative, axis=1) / speed

        def arrival(emission_s: float) -> float:
            return float(np.interp(emission_s, emission_times, arrival_s))

        keep = np.concatenate([[True], np.diff(arrival_s) > 0.0])
        truths[source_id] = SceneSourceTruth(
            source_id=source_id,
            times_s=arrival_s[keep],
            centroid_relative_positions_site_m=relative[keep],
            listener_positions_m=relative[keep] @ rotation,  # rotation.T @ v for every row
            activity_intervals_s=tuple((arrival(start), arrival(end)) for start, end in intervals),
        )
    return truths


def solo_activity_windows_s(
    truths: Mapping[str, SceneSourceTruth],
    source_id: str,
    duration_s: float,
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> tuple[tuple[float, float], ...]:
    """Spans where ``source_id`` is active and no other scored source is (guarded, min length)."""
    windows = []
    others = [interval for other_id, truth in truths.items() if other_id != source_id for interval in truth.activity_intervals_s]
    for start, end in truths[source_id].activity_intervals_s:
        pieces = [(max(0.0, start), min(duration_s, end))]
        for other_start, other_end in others:
            pieces = [
                part
                for piece_start, piece_end in pieces
                for part in ((piece_start, min(piece_end, other_start)), (max(piece_start, other_end), piece_end))
                if part[1] > part[0]
            ]
        guard = config.solo_window_edge_guard_seconds
        windows += [(a + guard, b - guard) for a, b in pieces if b - a - 2 * guard >= config.minimum_solo_window_seconds]
    return tuple(windows)


def _window_samples(signals: np.ndarray, windows_s: Sequence[tuple[float, float]], sample_rate_hz: int) -> np.ndarray:
    if not windows_s:
        raise ValueError("no scoring window")
    return np.concatenate(
        [signals[:, int(round(a * sample_rate_hz)) : int(round(b * sample_rate_hz))] for a, b in windows_s], axis=1
    )


# ── Objects: matching and separation ─────────────────────────────────────────


def trajectory_document_direction_trajectory(document: Mapping, audio_start_ns: int) -> SourceDirectionTrajectory:
    """An exported object trajectory document (R12 JSON) as a listener-frame direction trajectory."""
    samples = sorted(document["direction_samples"], key=lambda sample: sample["time_ns"])
    times = np.array([(sample["time_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND for sample in samples])
    keep = np.concatenate([[True], np.diff(times) > 0.0])
    return SourceDirectionTrajectory(
        times[keep],
        np.array([sample["listener_azimuth_deg"] for sample in samples])[keep],
        np.array([sample["listener_elevation_deg"] for sample in samples])[keep],
        tuple(
            ((i["start_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND, (i["end_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND)
            for i in document["activity_intervals"]
        ),
    )


def match_exported_objects_to_truth(
    trajectory_documents: Sequence[Mapping], truths: Mapping[str, SceneSourceTruth], audio_start_ns: int
) -> MultiSourceTrajectoryScore:
    estimates = {
        document["source_id"]: trajectory_document_direction_trajectory(document, audio_start_ns)
        for document in trajectory_documents
        if document["direction_samples"]
    }
    return score_multi_source_trajectories(estimates, {source_id: truth.direction_trajectory for source_id, truth in truths.items()})


def stem_at_reference_microphone(
    stem: np.ndarray,
    truth: SceneSourceTruth,
    ground_truth: SeparationSceneGroundTruth,
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> np.ndarray:
    """Centroid-pressure stem -> its image at the reference capsule (true mean position, near field)."""
    sample_count = stem.size
    fft_size = 1 << int(np.ceil(np.log2(sample_count + ground_truth.sample_rate_hz)))
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / ground_truth.sample_rate_hz)
    steering = near_field_steering_vectors(
        truth.centroid_relative_positions_site_m.mean(axis=0)[None, :],
        frequencies,
        centroid_relative_microphone_positions(ground_truth.sensor_positions_m),
        ground_truth.speed_of_sound_mps,
    )[0][:, config.reference_channel]
    return np.fft.irfft(np.fft.rfft(stem.astype(np.float64), n=fft_size) * steering, n=fft_size)[:sample_count]


def score_exported_stems(
    stems_by_true_source: Mapping[str, np.ndarray],
    truths: Mapping[str, SceneSourceTruth],
    ground_truth: SeparationSceneGroundTruth,
    scene_id: str,
    separator_name: str,
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> SceneSeparationReport:
    """SI-SDR / SIR in the separation band; stems shorter than the scene (frame-truncated) are zero-padded."""
    scene_samples = ground_truth.stem_bundle.residual_stem(ground_truth.node_id).shape[1]
    estimates = {}
    for source_id, stem in stems_by_true_source.items():
        padded = np.zeros(scene_samples)
        usable = min(stem.size, scene_samples)
        padded[:usable] = stem[:usable]
        estimates[source_id] = stem_at_reference_microphone(padded, truths[source_id], ground_truth, config)
    return evaluate_source_estimates(
        ground_truth.stem_bundle, ground_truth.node_id, estimates, scene_id, separator_name,
        config.reference_channel, SeparationMetricConfig().with_band(config.separation_band),
    )


@dataclass(frozen=True)
class TransferBand:
    centre_hz: float
    transfer_db: float
    band_snr_db: float


def third_octave_transfer_db(
    true_reference: np.ndarray,
    estimate: np.ndarray,
    noise: np.ndarray,
    sample_rate_hz: int,
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> list[TransferBand]:
    """H1 transfer estimate (estimate / true image) per fractional-octave band over the fidelity range."""
    segment = config.fidelity_welch_segment_samples
    frequencies, cross = scipy_signal.csd(true_reference, estimate, fs=sample_rate_hz, nperseg=segment)
    _, true_power = scipy_signal.welch(true_reference, fs=sample_rate_hz, nperseg=segment)
    _, noise_power = scipy_signal.welch(noise, fs=sample_rate_hz, nperseg=segment)
    per_octave = config.fidelity_bands_per_octave
    band_count = int(round(np.log2(config.fidelity_high_hz / config.fidelity_low_hz) * per_octave)) + 1
    half_band = 2.0 ** (0.5 / per_octave)
    bands = []
    for index in range(band_count):
        centre = config.fidelity_low_hz * 2.0 ** (index / per_octave)
        in_band = (frequencies >= centre / half_band) & (frequencies < centre * half_band)
        transfer = np.sum(cross[in_band]) / np.sum(true_power[in_band])
        snr_db = 10.0 * np.log10(np.sum(true_power[in_band]) / np.sum(noise_power[in_band]))
        bands.append(TransferBand(float(centre), float(20.0 * np.log10(np.abs(transfer))), float(snr_db)))
    return bands


# ── Directions and bed ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DirectionScore:
    source_id: str
    true_azimuth_deg: float
    true_elevation_deg: float
    estimated_azimuth_deg: float
    estimated_elevation_deg: float
    error: SignedDirectionErrorDegrees
    window_seconds: float


def _score_direction(ambix, sample_rate_hz, truth, windows_s, method, band_hz) -> DirectionScore:
    true_azimuth, true_elevation = truth.mean_listener_direction_deg(windows_s)
    estimate, error = score_ambisonic_direction_against_ground_truth(
        _window_samples(ambix, windows_s, sample_rate_hz), sample_rate_hz, true_azimuth, true_elevation, method,
        AmbisonicDirectionEstimatorConfig(band_low_hz=band_hz[0], band_high_hz=band_hz[1]),
    )
    return DirectionScore(
        truth.source_id, true_azimuth, true_elevation, estimate.azimuth_deg, estimate.elevation_deg, error,
        float(sum(b - a for a, b in windows_s)),
    )


def score_third_order_object_direction(
    ambix_third_order: np.ndarray,
    sample_rate_hz: int,
    truth: SceneSourceTruth,
    windows_s: Sequence[tuple[float, float]],
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> DirectionScore:
    """Order-3 signed steered response of the full 16-channel mix over the object's solo windows."""
    return _score_direction(
        ambix_third_order, sample_rate_hz, truth, windows_s,
        AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE, config.object_direction_band_hz,
    )


def score_first_order_bed_direction(
    ambix: np.ndarray,
    sample_rate_hz: int,
    truth: SceneSourceTruth,
    windows_s: Sequence[tuple[float, float]],
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> DirectionScore:
    """First-order active intensity (ACN 0-3) in the bed's valid band."""
    return _score_direction(
        ambix[:FIRST_ORDER_CHANNEL_COUNT], sample_rate_hz, truth, windows_s,
        AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY, config.bed_direction_band_hz,
    )


def _band_energy(signal: np.ndarray, band: BandLimitConfig, sample_rate_hz: int) -> float:
    sos = scipy_signal.butter(band.butterworth_order, [band.low_hz, band.high_hz], btype="band", fs=sample_rate_hz, output="sos")
    return float(np.sum(scipy_signal.sosfiltfilt(sos, np.asarray(signal, dtype=np.float64)) ** 2))


def plain_first_order_bed(capture: np.ndarray, sample_rate_hz: int, microphone_positions_node_local_m: np.ndarray) -> np.ndarray:
    """What the bed was before objects: the A-to-B of the whole capture."""
    return atob_foa(np.asarray(capture, dtype=np.float32), sample_rate_hz, mic_positions_m=microphone_positions_node_local_m)


def bed_band_energy_drop_db(
    residual_bed_foa: np.ndarray,
    plain_bed_foa: np.ndarray,
    sample_rate_hz: int,
    windows_s: Sequence[tuple[float, float]],
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> float:
    """W-channel energy drop (dB, positive = quieter) in the bird band over the source's activity."""
    plain = _window_samples(plain_bed_foa[:1], windows_s, sample_rate_hz)[W_CHANNEL]
    residual = _window_samples(residual_bed_foa[:1], windows_s, sample_rate_hz)[W_CHANNEL]
    band = config.bed_energy_band
    return 10.0 * float(np.log10(_band_energy(plain, band, sample_rate_hz) / _band_energy(residual, band, sample_rate_hz)))


# ── ADM, layouts, downloads ───────────────────────────────────────────────────


@dataclass(frozen=True)
class AdmSpeakerScore:
    source_id: str
    expected_speaker: str
    loudest_speaker: str
    expected_speaker_share: float
    speaker_is_unambiguous: bool
    shares: dict[str, float]


def _speaker_directions(speaker_names: Sequence[str]) -> dict[str, tuple[float, float]]:
    directions = {}
    for name in speaker_names:
        match = SPEAKER_NAME_PATTERN.match(name)
        if match:
            directions[name] = (float(match["azimuth"]), SPEAKER_LAYER_ELEVATION_DEG[match["layer"]])
    return directions


def score_adm_object_speakers(
    adm_path: Path,
    truths: Mapping[str, SceneSourceTruth],
    windows_by_source: Mapping[str, Sequence[tuple[float, float]]],
    config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
) -> dict[str, AdmSpeakerScore]:
    """EBU reference render; per object, the speaker share over its solo windows (needs the ``ear`` extra)."""
    from minimappr.export.adm_reference_render import (
        AdmReferenceRenderConfig,
        loudspeaker_energy_shares,
        render_adm_bwf_to_loudspeakers,
    )

    render_config = AdmReferenceRenderConfig(
        target_layout=config.adm_target_layout, fail_on_block_timing_warnings=config.adm_fail_on_block_timing_warnings
    )
    render = render_adm_bwf_to_loudspeakers(adm_path, render_config)
    speakers = _speaker_directions(render.speaker_names)
    scores = {}
    for source_id, windows in windows_by_source.items():
        energies: dict[str, float] = {}
        for start, end in windows:
            window_seconds = end - start
            for name, share in loudspeaker_energy_shares(render, start, end, render_config).items():
                energies[name] = energies.get(name, 0.0) + share * window_seconds
        total = sum(energies.values())
        shares = {name: value / total for name, value in energies.items()}
        azimuth, elevation = truths[source_id].mean_listener_direction_deg(windows)
        source_vector = direction_unit_vectors_from_azimuth_elevation_deg(azimuth, elevation)
        distances = sorted(
            (float(great_circle_angle_deg(source_vector, direction_unit_vectors_from_azimuth_elevation_deg(*direction))), name)
            for name, direction in speakers.items()
        )
        expected = distances[0][1]
        scores[source_id] = AdmSpeakerScore(
            source_id, expected, max(shares, key=shares.get), shares.get(expected, 0.0),
            distances[1][0] - distances[0][0] >= config.adm_unambiguous_speaker_margin_deg, shares,
        )
    return scores


def adm_block_timing_max_gap_seconds(adm_path: Path) -> tuple[int, float]:
    """(block pairs checked, largest |rtime + duration - next rtime|) over every object channel format.

    The AXML stores times as decimals; a frame time k/48000 with k not divisible by 3 does not
    terminate, so ``ear`` would truncate it and its strict check would flag the (tiny) mismatch.
    The writer snaps interior boundaries to decimal-exact frames, so this should read 0.
    """
    from minimappr.export.adm_bwf_writer import import_ear_module

    fileio_module = import_ear_module("ear.fileio")
    pairs, largest_gap = 0, 0.0
    with fileio_module.openBw64Adm(str(adm_path)) as adm_reader:
        for channel_format in adm_reader.adm.audioChannelFormats:
            blocks = channel_format.audioBlockFormats
            for block, following in zip(blocks, blocks[1:]):
                if block.rtime is None or block.duration is None or following.rtime is None:
                    continue
                pairs += 1
                largest_gap = max(largest_gap, abs(float(block.rtime + block.duration - following.rtime)))
    return pairs, largest_gap


@dataclass(frozen=True)
class ThirdOrderLayoutReport:
    ambix_channel_count: int
    ambix_frame_count: int
    iamf_layouts: tuple[tuple[str, int], ...] | None
    mp4_layouts: tuple[tuple[str, int], ...] | None

    def is_third_order(self, config: RecordingExportScoringConfig = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG) -> bool:
        wanted = (config.third_order_iamf_layout, config.third_order_channel_count)
        return self.ambix_channel_count == config.third_order_channel_count and all(
            layouts is not None and wanted in layouts for layouts in (self.iamf_layouts, self.mp4_layouts)
        )


def probe_third_order_layouts(ambix_path: Path, iamf_path: Path | None, mp4_path: Path | None) -> ThirdOrderLayoutReport:
    """AmbiX channel count via soundfile; IAMF / MP4 audio-element layouts via ffprobe (None = file absent)."""
    from minimappr.recording_render.ffmpeg_third_order_iamf import probe_iamf_audio_element_layouts

    info = soundfile.info(str(ambix_path))

    def probe(path: Path | None):
        return None if path is None else asyncio.run(probe_iamf_audio_element_layouts(Path(path)))

    return ThirdOrderLayoutReport(info.channels, info.frames, probe(iamf_path), probe(mp4_path))


@dataclass(frozen=True)
class DownloadPresenceReport:
    missing_stem_source_ids: tuple[str, ...]
    has_residual_bed: bool
    missing_trajectory_source_ids: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.missing_stem_source_ids and self.has_residual_bed and not self.missing_trajectory_source_ids


def check_download_contents(
    stems_archive_names: Sequence[str], trajectories_payload: Mapping, object_source_ids: Sequence[str]
) -> DownloadPresenceReport:
    """Every manifest object has a stem in the stems zip and a trajectory in the trajectories download."""
    from minimappr.recording_render.artifacts import stem_file_name

    trajectory_ids = {document["source_id"] for document in trajectories_payload.get("objects", [])}
    archived_files = {Path(name).name for name in stems_archive_names}
    return DownloadPresenceReport(
        tuple(s for s in object_source_ids if stem_file_name(s) not in archived_files),
        any(name.endswith("_residual_bed_foa.wav") for name in stems_archive_names),
        tuple(s for s in object_source_ids if s not in trajectory_ids),
    )
