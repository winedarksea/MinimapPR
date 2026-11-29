"""Offline multi-source localizer: span iteration, ownership, gaps, raw-store input, settings."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.offline_multi_source_localization import (
    REJECTION_GAP_EDGE_ONSET,
    InMemoryAudioBlock,
    OfflineMultiSourceLocalizationConfig,
    _iterate_span_windows,
    _span_geometry,
    in_memory_audio_blocks,
    localize_offline_node_sources,
    offline_onset_clustering_config,
)
from minimappr.object_render.listener_frame_trajectories import cartesian_from_polar
from minimappr.recording_store import RawRecordingStoreReader, RawRecordingStoreWriter, RawStoreWriterConfig
from minimappr.recording_store import TimelineBlockReader, raw_store_session_directory
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from tests.recording_store_test_support import FRAME_DURATION_NS, FRAME_SAMPLES, append_node_frame, sensor_ids_for_node

SAMPLE_RATE_HZ = 48_000
SOUND_SPEED_MPS = 343.0
T0_NS = 1_764_000_000_000_000_000
MICROPHONES_M = SIRITH_MIC_POSITIONS_M - SIRITH_MIC_POSITIONS_M.mean(axis=0)
# (azimuth, elevation, band, call starts): two birds calling alternately.
SOURCES = {
    "east_high": (30.0, 10.0, (3000.0, 4200.0), (0.6, 2.4, 4.2)),
    "west_level": (-80.0, 0.0, (1800.0, 2600.0), (1.3, 3.1, 4.9)),
}
CALL_SECONDS = 0.3
DURATION_SECONDS = 6.0
NOISE_RMS = 3e-4
MATCH_DEG = 5.0


def _plane_wave_scene(gap_seconds: tuple[float, float] | None = None, seed: int = 1) -> np.ndarray:
    """Four tetra channels: far-field chirp calls (fractional delays in the FFT domain) + sensor noise."""
    rng = np.random.default_rng(seed)
    sample_count = int(DURATION_SECONDS * SAMPLE_RATE_HZ)
    frequencies = np.fft.rfftfreq(sample_count, 1.0 / SAMPLE_RATE_HZ)
    channels = rng.normal(0.0, NOISE_RMS, size=(4, sample_count))
    call_samples = int(CALL_SECONDS * SAMPLE_RATE_HZ)
    time_axis = np.arange(call_samples) / SAMPLE_RATE_HZ
    for azimuth_deg, elevation_deg, (low_hz, high_hz), starts in SOURCES.values():
        dry = np.zeros(sample_count)
        chirp = np.sin(2 * np.pi * (low_hz * time_axis + 0.5 * (high_hz - low_hz) / CALL_SECONDS * time_axis**2))
        envelope = np.minimum(1.0, np.minimum(time_axis, CALL_SECONDS - time_axis) / 0.01)
        for start_s in starts:
            first = int(start_s * SAMPLE_RATE_HZ)
            dry[first : first + call_samples] += 0.05 * chirp * envelope
        spectrum = np.fft.rfft(dry)
        direction = cartesian_from_polar(azimuth_deg, elevation_deg, 1.0)
        for channel, position in enumerate(MICROPHONES_M):
            lead_s = float(position @ direction) / SOUND_SPEED_MPS
            channels[channel] += np.fft.irfft(spectrum * np.exp(2j * np.pi * frequencies * lead_s), n=sample_count)
    if gap_seconds is not None:
        channels[:, int(gap_seconds[0] * SAMPLE_RATE_HZ) : int(gap_seconds[1] * SAMPLE_RATE_HZ)] = 0.0
    return channels


def _localize(blocks, config: OfflineMultiSourceLocalizationConfig = OfflineMultiSourceLocalizationConfig()):
    return localize_offline_node_sources(
        node_id="tetra-a",
        audio_blocks=blocks,
        microphone_positions_node_local_m=MICROPHONES_M,
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SOUND_SPEED_MPS,
        base_onset_clustering_config=Settings().onset_srp_clustering_config(),
        config=config,
    )


def _nearest_source(detection) -> tuple[str, float]:
    errors = {
        name: float(np.degrees(np.arccos(np.clip(np.dot(detection.direction_node_local,
                                                         cartesian_from_polar(azimuth, elevation, 1.0)), -1, 1))))
        for name, (azimuth, elevation, _, _) in SOURCES.items()
    }
    name = min(errors, key=errors.get)
    return name, errors[name]


@pytest.fixture(scope="module")
def clean_result():
    scene = _plane_wave_scene()
    return _localize(in_memory_audio_blocks(scene, start_time_ns=T0_NS, sample_rate_hz=SAMPLE_RATE_HZ, block_sample_count=4800))


def test_every_call_is_detected_once_at_its_true_bearing(clean_result):
    seen_calls: dict[str, set[float]] = {name: set() for name in SOURCES}
    for detection in clean_result.detections:
        name, error_deg = _nearest_source(detection)
        assert error_deg <= MATCH_DEG, (detection, error_deg)
        first_onset_s = (detection.first_onset_time_ns - T0_NS) / 1e9
        call = max((start for start in SOURCES[name][3] if start - 0.05 <= first_onset_s), default=None)
        assert call is not None and first_onset_s <= call + CALL_SECONDS, (name, first_onset_s)
        seen_calls[name].add(call)
    for name, (_, _, _, starts) in SOURCES.items():
        assert seen_calls[name] == set(starts), name
    onset_times = [time_ns for detection in clean_result.detections for time_ns in detection.onset_times_ns]
    assert len(onset_times) == len(set(onset_times)), "an onset was reported by two overlapping spans"


def test_bearing_times_sit_at_the_onset_frame_centre(clean_result):
    config = clean_result.onset_clustering_config
    offset_ns = round((0.5 * config.frame_seconds - config.frame_pre_roll_seconds) * 1e9)
    for detection in clean_result.detections:
        assert [b - o for b, o in zip(detection.bearing_times_ns, detection.onset_times_ns)] == [offset_ns] * len(
            detection.onset_times_ns
        )


def test_band_snr_timeline_covers_the_recording_contiguously(clean_result):
    timeline = clean_result.band_snr_timeline
    hop_seconds = timeline.hop_duration_ns / 1e9
    assert timeline.first_hop_start_time_ns == T0_NS
    assert abs(timeline.hop_count * hop_seconds - DURATION_SECONDS) < 0.1
    assert timeline.snr_db.dtype == np.uint8
    call_hop = timeline.hop_index_at(T0_NS + int(0.7 * 1e9))
    silent_hop = timeline.hop_index_at(T0_NS + int(0.3 * 1e9))
    assert timeline.snr_db[call_hop].max() >= 20
    assert timeline.snr_db[silent_hop].max() < 12


def test_reports_runtime_and_span_accounting(clean_result):
    assert clean_result.audio_duration_seconds == pytest.approx(DURATION_SECONDS)
    assert clean_result.real_time_factor > 0 and clean_result.cpu_real_time_factor > 0
    assert sum(report.detection_count for report in clean_result.span_reports) == len(clean_result.detections)
    assert all(report.skipped_reason is None for report in clean_result.span_reports[:-1])


def test_span_windows_own_the_timeline_exactly_once_with_bounded_buffers():
    config = OfflineMultiSourceLocalizationConfig()
    geometry = _span_geometry(config, SAMPLE_RATE_HZ, onset_hop_samples=480)
    total = int(5.3 * SAMPLE_RATE_HZ)
    blocks = in_memory_audio_blocks(np.zeros((4, total)), start_time_ns=T0_NS, sample_rate_hz=SAMPLE_RATE_HZ,
                                    block_sample_count=7000)
    windows = [window for _, window in _iterate_span_windows(blocks, sample_rate_hz=SAMPLE_RATE_HZ, geometry=geometry)]
    assert windows[0].owned_start_sample == 0 and windows[-1].owned_end_sample == total
    for previous, current in zip(windows, windows[1:]):
        assert current.owned_start_sample == previous.owned_end_sample
    for window in windows:
        assert window.samples.shape[1] <= geometry.span_samples
        assert window.start_sample <= window.owned_start_sample < window.owned_end_sample
        assert window.owned_end_sample <= window.start_sample + window.samples.shape[1]


def test_non_contiguous_blocks_are_refused():
    first = InMemoryAudioBlock(T0_NS, np.zeros((4, 4800)), np.ones(4800, bool))
    jumped = InMemoryAudioBlock(T0_NS + 10**9, np.zeros((4, 4800)), np.ones(4800, bool))
    with pytest.raises(ValueError, match="not contiguous"):
        _localize([first, jumped])


def test_onsets_at_dropout_edges_are_rejected_and_gap_rows_are_inactive():
    gap = (2.2, 2.5)
    scene = _plane_wave_scene(gap_seconds=gap)
    blocks = []
    for block in in_memory_audio_blocks(scene, start_time_ns=T0_NS, sample_rate_hz=SAMPLE_RATE_HZ, block_sample_count=4800):
        times = (np.arange(block.samples.shape[1]) * 1e9 / SAMPLE_RATE_HZ + block.start_time_ns - T0_NS) / 1e9
        blocks.append(block._replace(coverage=~((times >= gap[0]) & (times < gap[1]))))
    result = _localize(blocks)
    rejections = sum(report.rejection_counts.get(REJECTION_GAP_EDGE_ONSET, 0) for report in result.span_reports)
    assert rejections >= 1
    for detection in result.detections:
        for time_ns in detection.onset_times_ns:
            seconds = (time_ns - T0_NS) / 1e9
            assert not gap[0] - 0.1 <= seconds <= gap[1] + 0.1
    timeline = result.band_snr_timeline
    assert timeline.snr_db[timeline.hop_index_at(T0_NS + int(2.35e9))].max() == 0


def test_raw_store_timeline_blocks_feed_the_localizer(tmp_path):
    """R6 store -> TimelineBlockReader -> localizer, with one lost packet inside a silent stretch."""
    scene = _plane_wave_scene().astype(np.float32)
    sensors = sensor_ids_for_node("tetra-a", 4)
    directory = raw_store_session_directory(tmp_path / "raw", "sess-m7")
    writer = RawRecordingStoreWriter(session_id="sess-m7", session_directory=directory,
                                     node_channel_map={"tetra-a": sensors}, config=RawStoreWriterConfig())
    writer.start()
    lost_slot = int(1.0 * SAMPLE_RATE_HZ) // FRAME_SAMPLES
    for slot in range(scene.shape[1] // FRAME_SAMPLES):
        if slot == lost_slot:
            continue
        frame = np.clip(scene[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES], -1.0, 32767 / 32768)
        append_node_frame(writer, sensors, T0_NS + slot * FRAME_DURATION_NS, frame, sequence=slot,
                          start_sample_index=slot * FRAME_SAMPLES)
    writer.close(timeout_seconds=30)
    node = RawRecordingStoreReader(directory).open_node("tetra-a")
    result = _localize(TimelineBlockReader(node, timeline_start_time_ns=T0_NS, block_sample_count=4096).blocks())
    names = {_nearest_source(detection)[0] for detection in result.detections if _nearest_source(detection)[1] <= MATCH_DEG}
    assert names == set(SOURCES)
    assert all(_nearest_source(detection)[1] <= MATCH_DEG for detection in result.detections)


def test_offline_overrides_leave_the_live_config_untouched():
    base = Settings().onset_srp_clustering_config()
    original = dataclasses.asdict(base)
    config = OfflineMultiSourceLocalizationConfig()
    offline = offline_onset_clustering_config(base, config)
    assert offline.srp_peaks_per_frame == config.srp_peaks_per_frame == 1
    assert offline.persistence_min_independent_onsets == 1
    assert offline.flux_threshold_mad_multiplier == config.onset_flux_threshold_mad_multiplier
    assert offline.enabled is True
    assert dataclasses.asdict(base) == original


@pytest.mark.parametrize(
    "overrides",
    [
        {"span_hop_seconds": 2.0},
        {"srp_peaks_per_frame": 0},
        {"noise_floor_percentile": 120.0},
        {"max_span_uncovered_fraction": 1.5},
        {"far_field_default_range_m": 0.0},
    ],
)
def test_config_validation(overrides):
    with pytest.raises(ValueError):
        OfflineMultiSourceLocalizationConfig(**overrides)


def _peak_traced_bytes_for_noise_stream(duration_seconds: int) -> int:
    import tracemalloc

    block_samples = 4800
    rng = np.random.default_rng(3)

    def noise_blocks():
        for index in range(duration_seconds * SAMPLE_RATE_HZ // block_samples):
            yield InMemoryAudioBlock(
                T0_NS + index * block_samples * 10**9 // SAMPLE_RATE_HZ,
                rng.normal(0.0, NOISE_RMS, size=(4, block_samples)).astype(np.float32),
                np.ones(block_samples, dtype=bool),
            )

    tracemalloc.start()
    try:
        result = _localize(noise_blocks())
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.audio_duration_seconds == pytest.approx(duration_seconds)
    return peak_bytes


def test_memory_stays_bounded_by_the_span_not_the_recording():
    """Streaming 3x more audio does not scale the peak (measured ~11 MB at 10 s, ~13.4 MB at both
    30 s and 60 s: per-span localizer working set; only the ~3 kB/s uint8 SNR timeline grows),
    and the peak stays below what the whole long recording would take as float64."""
    short_peak = _peak_traced_bytes_for_noise_stream(15)
    long_peak = _peak_traced_bytes_for_noise_stream(45)
    whole_recording_bytes = 45 * SAMPLE_RATE_HZ * 4 * 8
    assert long_peak < 1.5 * short_peak, (short_peak, long_peak)
    assert long_peak < whole_recording_bytes / 2, long_peak
