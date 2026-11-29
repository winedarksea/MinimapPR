"""R13: the recording pipeline end to end from the raw store (plan acceptance 4-5).

One rotated node (yaw 40 deg), two sources at known site bearings with disjoint
activity, captured through the R6 raw store and rendered by ``IamfPipeline.run``
with site-positioned (live-track style) trajectories posed into the node frame.

* Direction (acceptance 4): expected listener-frame bearing = the site bearing
  rotated into the node body frame. Scored signed on the third-order AmbiX
  output: first-order part (ACN 0-3) with the active-intensity estimator in the
  bed's valid band (R2: the tetra A-to-B direction is limited above ~3.4 kHz),
  and the full order-3 signed steered response for the encoded objects; plus
  the zero-object bed (plain A-to-B of the capture).
* Files (acceptance 5): every export completed; AmbiX/IAMF/MP4 are 16-channel
  third order; the ADM renders in the EBU renderer; one failed export (ffmpeg
  missing) leaves the others completed.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile

from minimappr.config import Settings
from minimappr.core.object_recording_config import (
    EXPORT_FORMAT_ADM,
    EXPORT_FORMAT_AMBIX,
    EXPORT_FORMAT_IAMF,
    EXPORT_FORMAT_RAW,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
)
from minimappr.recording_render.chunked_first_order_bed import ChunkedFirstOrderBedConfig, chunked_first_order_bed
from minimappr.recording_render.ffmpeg_third_order_iamf import (
    ThirdOrderIamfEncodingConfig,
    probe_iamf_audio_element_layouts,
)
from minimappr.recording_render.object_trajectory_files import load_object_trajectory_document
from minimappr.recording_render.raw_store_audio_source import read_node_audio_from_raw_store
from minimappr.recording_render.session_manifest import load_session_manifest
from minimappr.recording_render.third_order_scene_export import ThirdOrderSceneExportConfig
from minimappr.sim.separation.spatial_direction_metrics import (
    AmbisonicDirectionEstimatorConfig,
    AmbisonicDirectionEstimatorMethod,
    score_ambisonic_direction_against_ground_truth,
)
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from minimappr.spatial_audio.linear_atob import atob_foa
from tests.recording_render_integration_support import (
    SAMPLE_RATE_HZ,
    FakeRecordingStorage,
    SyntheticNode,
    SyntheticSource,
    build_pipeline,
    deterministic_render_settings,
    dry_source_signals,
    raw_store_session_record,
    render_node_capture,
    site_positioned_trajectory,
    write_raw_store,
)

DURATION_S = 4.0
NODE = SyntheticNode("tetra-r", (0.0, 0.0, 1.5), yaw_deg=40.0)
SOURCE_DISTANCE_M = 10.0
SOURCES = (
    SyntheticSource("bird-a", (SOURCE_DISTANCE_M * np.cos(np.radians(70.0)), SOURCE_DISTANCE_M * np.sin(np.radians(70.0)), 1.5),
                    ((0.3, 1.8),), label="robin"),
    SyntheticSource("bird-b", (SOURCE_DISTANCE_M * np.cos(np.radians(-70.0)), SOURCE_DISTANCE_M * np.sin(np.radians(-70.0)), 1.5),
                    ((2.2, 3.7),), label="wren"),
)
# Scoring windows inside each source's activity (away from the fades).
SCORING_WINDOWS_S = {"bird-a": (0.5, 1.6), "bird-b": (2.4, 3.5)}
DIRECTION_TOLERANCE_DEG = 5.0
BED_VALID_BAND_HZ = (500.0, 3000.0)
OBJECT_BAND_HZ = (500.0, 6000.0)
EXPECTED_SPEAKERS = {"bird-a": "M+030", "bird-b": "M-110"}
MIN_EXPECTED_SPEAKER_ENERGY_SHARE = 0.5
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
BED_BLOCK_SIZE = ChunkedFirstOrderBedConfig().block_size


def _render(tmp_path: Path, session_id: str, *, trajectories, render_settings=None, raw_store_path=None):
    """Write the scene's raw store (once per directory) and render the session from it."""
    raw_store_path = raw_store_path or tmp_path / "raw" / session_id
    if not raw_store_path.exists():
        dry = dry_source_signals(SOURCES, DURATION_S, seed=7)
        write_raw_store(raw_store_path, {NODE.node_id: render_node_capture(NODE, SOURCES, dry, seed=7)})
    storage = FakeRecordingStorage(node_rows={NODE.node_id: NODE.node_row()})
    pipeline = build_pipeline(storage, trajectories=trajectories, render_settings=render_settings)
    record = raw_store_session_record(session_id, NODE.node_id, tmp_path / "captures" / session_id, raw_store_path, DURATION_S)
    outcome = asyncio.run(pipeline.run(record))
    return record, outcome, raw_store_path


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("r13_rotated_node")
    trajectories = [site_positioned_trajectory(NODE, source, DURATION_S) for source in SOURCES]
    record, outcome, raw_store_path = _render(tmp_path, "rec-rotated", trajectories=trajectories)
    return tmp_path, record, outcome, raw_store_path


def _window(signals: np.ndarray, source_id: str) -> np.ndarray:
    start_s, end_s = SCORING_WINDOWS_S[source_id]
    return signals[:, int(start_s * SAMPLE_RATE_HZ) : int(end_s * SAMPLE_RATE_HZ)]


def _score(signals, source_id, method, band):
    expected_azimuth, expected_elevation = NODE.listener_direction_deg(next(s for s in SOURCES if s.source_id == source_id).site_position_m)
    config = AmbisonicDirectionEstimatorConfig(band_low_hz=band[0], band_high_hz=band[1])
    estimate, error = score_ambisonic_direction_against_ground_truth(
        _window(signals, source_id), SAMPLE_RATE_HZ, expected_azimuth, expected_elevation, method, config
    )
    return estimate, error


def test_every_format_completes_and_the_manifest_records_it(rendered):
    _, record, outcome, raw_store_path = rendered
    expected = {EXPORT_FORMAT_ADM, EXPORT_FORMAT_AMBIX, EXPORT_FORMAT_STEMS, EXPORT_FORMAT_TRAJECTORIES, EXPORT_FORMAT_RAW}
    if HAS_FFMPEG:
        expected.add(EXPORT_FORMAT_IAMF)
    for export_format in expected:
        assert record.render_status[export_format] == "completed", (export_format, record.render_errors)
    assert record.object_count == 2
    assert record.render_backend == "python"
    manifest = load_session_manifest(record.manifest_path)
    assert manifest.render_status_by_format() == {name: record.render_status[name] for name in manifest.artifacts}
    assert manifest.listener_pose.yaw_deg == pytest.approx(40.0)
    assert manifest.config_snapshot["render"]["trajectory_provider"] == "injected"
    assert manifest.config_snapshot["render"]["audio_source"] == "raw_store"
    assert manifest.raw_store is not None and Path(manifest.raw_store.path) == raw_store_path
    assert [entry.source_id for entry in manifest.objects] == ["bird-a", "bird-b"]
    for entry in manifest.objects:
        assert entry.stem_file and entry.trajectory_file and entry.covariance_tier
        assert entry.distance_observed and entry.trajectory_origin == "live_track"
    assert manifest.bed.bed_file is not None and manifest.bed.mixdown_ambisonic_order == 3
    # Exports live under the session work dir (retention removes it); scratch memmaps are gone.
    assert record.manifest_path.parent == record.work_dir / "object_exports"
    assert not (record.work_dir / "render_scratch").exists()
    summary = json.loads(outcome.summary_path.read_text())
    assert summary["audio"][0]["audio_source"] == "raw_store"


def test_third_order_outputs_are_sixteen_channel(rendered):
    _, record, outcome, _ = rendered
    info = soundfile.info(str(record.ambix_path))
    assert (info.channels, info.samplerate) == (16, SAMPLE_RATE_HZ)
    assert info.frames == int(DURATION_S * SAMPLE_RATE_HZ)
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    for path in (record.iamf_path, record.youtube_path):
        layouts = asyncio.run(probe_iamf_audio_element_layouts(path))
        assert ("ambisonic 3", 16) in layouts, (path, layouts)


def test_bed_and_object_bearings_are_signed_within_five_degrees_on_a_rotated_node(rendered, capsys):
    _, record, _, _ = rendered
    ambix, rate = soundfile.read(str(record.ambix_path), always_2d=True)
    ambix = ambix.T
    assert rate == SAMPLE_RATE_HZ
    rows = []
    for source in SOURCES:
        _, bed_error = _score(ambix[:4], source.source_id, AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY, BED_VALID_BAND_HZ)
        _, object_error = _score(ambix, source.source_id, AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE, OBJECT_BAND_HZ)
        rows.append((source.source_id, bed_error, object_error))
        for error in (bed_error, object_error):
            assert abs(error.signed_azimuth_error_deg) <= DIRECTION_TOLERANCE_DEG, (source.source_id, error)
            assert abs(error.signed_elevation_error_deg) <= DIRECTION_TOLERANCE_DEG, (source.source_id, error)
    with capsys.disabled():
        for source_id, bed_error, object_error in rows:
            print(f"\nR13 direction [{source_id}] 3OA first-order (0.5-3 kHz) az {bed_error.signed_azimuth_error_deg:+.2f} "
                  f"el {bed_error.signed_elevation_error_deg:+.2f}; order-3 object az {object_error.signed_azimuth_error_deg:+.2f} "
                  f"el {object_error.signed_elevation_error_deg:+.2f} deg")


def test_trajectory_files_carry_the_rotated_listener_bearings(rendered):
    _, record, _, _ = rendered
    manifest = load_session_manifest(record.manifest_path)
    for entry, source in zip(manifest.objects, SOURCES, strict=True):
        document = load_object_trajectory_document(record.manifest_path.parent / entry.trajectory_file)
        expected_azimuth, expected_elevation = NODE.listener_direction_deg(source.site_position_m)
        for sample in document["direction_samples"]:
            assert sample["listener_azimuth_deg"] == pytest.approx(expected_azimuth, abs=1e-6)
            assert sample["listener_elevation_deg"] == pytest.approx(expected_elevation, abs=1e-6)


def test_zero_object_bed_is_the_plain_capture_and_points_right(rendered, capsys):
    tmp_path, _, _, raw_store_path = rendered
    record, outcome, _ = _render(tmp_path, "rec-rotated-bed-only", trajectories=[], raw_store_path=raw_store_path)
    assert record.object_count == 0
    manifest = load_session_manifest(record.manifest_path)
    bed, rate = soundfile.read(str(record.manifest_path.parent / manifest.bed.bed_file), always_2d=True)
    capture, _ = read_node_audio_from_raw_store(
        raw_store_path, NODE.node_id, start_time_ns=record.start_time_ns, end_time_ns=record.end_time_ns,
        scratch_dir=tmp_path / "scratch_compare",
    )
    plain = atob_foa(np.asarray(capture.samples), rate, mic_positions_m=SIRITH_MIC_POSITIONS_M)
    # Unchanged up to 24-bit quantisation (after the first block, where atob_foa has its start transient).
    assert np.max(np.abs(bed.T[:, BED_BLOCK_SIZE:] - plain[:, BED_BLOCK_SIZE:])) < 2.0**-22
    for source in SOURCES:
        _, error = _score(bed.T, source.source_id, AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY, BED_VALID_BAND_HZ)
        assert abs(error.signed_azimuth_error_deg) <= DIRECTION_TOLERANCE_DEG, (source.source_id, error)
        with capsys.disabled():
            print(f"\nR13 zero-object bed [{source.source_id}] az {error.signed_azimuth_error_deg:+.2f} "
                  f"el {error.signed_elevation_error_deg:+.2f} deg")


def test_adm_renders_in_the_ebu_renderer_with_objects_in_their_speakers(rendered, capsys):
    pytest.importorskip("ear")
    from minimappr.export.adm_reference_render import loudspeaker_energy_shares, render_adm_bwf_to_loudspeakers

    _, record, outcome, _ = rendered
    adm_path = next(a.path for a in outcome.result.artifacts if a.export_format == EXPORT_FORMAT_ADM)
    render = render_adm_bwf_to_loudspeakers(adm_path)
    for source_id, speaker in EXPECTED_SPEAKERS.items():
        shares = loudspeaker_energy_shares(render, *SCORING_WINDOWS_S[source_id])
        with capsys.disabled():
            print(f"\nR13 ADM EBU render [{source_id}] {speaker} share {shares[speaker]:.3f}: "
                  + ", ".join(f"{name} {share:.3f}" for name, share in sorted(shares.items())))
        assert max(shares, key=shares.get) == speaker
        assert shares[speaker] >= MIN_EXPECTED_SPEAKER_ENERGY_SHARE


def test_one_failed_export_leaves_the_others_completed(rendered):
    tmp_path, _, _, raw_store_path = rendered
    broken_ffmpeg = ThirdOrderSceneExportConfig(
        iamf_encoding=ThirdOrderIamfEncodingConfig(ffmpeg_binary=str(tmp_path / "missing" / "ffmpeg")), dither_seed=0
    )
    settings = deterministic_render_settings(third_order=broken_ffmpeg)
    trajectories = [site_positioned_trajectory(NODE, source, DURATION_S) for source in SOURCES]
    record, outcome, _ = _render(
        tmp_path, "rec-no-ffmpeg", trajectories=trajectories, render_settings=settings, raw_store_path=raw_store_path
    )
    assert record.render_status[EXPORT_FORMAT_IAMF] == "failed"
    assert "ffmpeg" in record.render_errors[EXPORT_FORMAT_IAMF]
    for export_format in (EXPORT_FORMAT_ADM, EXPORT_FORMAT_AMBIX, EXPORT_FORMAT_STEMS, EXPORT_FORMAT_TRAJECTORIES, EXPORT_FORMAT_RAW):
        assert record.render_status[export_format] == "completed", (export_format, record.render_errors)
    manifest = load_session_manifest(record.manifest_path)
    assert manifest.artifacts[EXPORT_FORMAT_IAMF].status == "failed"
    assert manifest.artifacts[EXPORT_FORMAT_IAMF].error
    assert record.iamf_path is None and record.ambix_path is not None


def test_offline_localizer_is_the_default_and_reports_finding_nothing(tmp_path):
    """Noise-only capture: the default provider runs, finds no source, and says so; zero objects."""
    raw_store_path = tmp_path / "raw" / "rec-noise"
    rng = np.random.default_rng(11)
    noise = (rng.standard_normal((4, int(DURATION_S * SAMPLE_RATE_HZ))) * 1e-3).astype(np.float32)
    write_raw_store(raw_store_path, {NODE.node_id: noise})
    storage = FakeRecordingStorage(node_rows={NODE.node_id: NODE.node_row()})
    record = raw_store_session_record("rec-noise", NODE.node_id, tmp_path / "captures" / "rec-noise", raw_store_path, DURATION_S)
    outcome = asyncio.run(build_pipeline(storage).run(record))
    assert outcome.result.object_count == 0
    manifest = load_session_manifest(record.manifest_path)
    assert manifest.config_snapshot["render"]["trajectory_provider"] == "offline_onset_localizer"
    assert any("trajectory policy offline_onset_localizer" in note for note in manifest.notes)
    assert any("offline localizer" in note and ("no source" in note or "confirmed no sources" in note) for note in manifest.notes)


def test_chunked_first_order_bed_equals_the_whole_signal_a_to_b(tmp_path):
    rng = np.random.default_rng(5)
    signals = (rng.standard_normal((4, 3 * SAMPLE_RATE_HZ + 1234)) * 0.05).astype(np.float32)
    whole = atob_foa(signals, SAMPLE_RATE_HZ, mic_positions_m=SIRITH_MIC_POSITIONS_M)
    chunked = chunked_first_order_bed(
        signals, SAMPLE_RATE_HZ, SIRITH_MIC_POSITIONS_M, output_path=tmp_path / "bed.npy",
        config=ChunkedFirstOrderBedConfig(chunk_samples=20_000),
    )
    assert isinstance(chunked, np.memmap)
    chunked = np.asarray(chunked)
    assert np.max(np.abs(chunked[:, BED_BLOCK_SIZE:] - whole[:, BED_BLOCK_SIZE:])) < 1e-6
    # atob_foa's first samples are normalised by a vanishing window sum; the chunked bed has no transient.
    interior_peak = np.max(np.abs(chunked[:, BED_BLOCK_SIZE:]))
    assert np.max(np.abs(chunked[:, :BED_BLOCK_SIZE])) <= interior_peak


def test_raw_store_read_places_frames_and_marks_lost_ones(tmp_path):
    rng = np.random.default_rng(9)
    capture = (rng.standard_normal((4, 50 * 960)) * 0.05).astype(np.float32)
    write_raw_store(tmp_path / "raw", {NODE.node_id: capture}, lost_frames={NODE.node_id: {10, 11}})
    from tests.recording_render_integration_support import SESSION_START_NS

    audio, quality = read_node_audio_from_raw_store(
        tmp_path / "raw", NODE.node_id, start_time_ns=SESSION_START_NS, end_time_ns=SESSION_START_NS + 1_000_000_000,
        scratch_dir=tmp_path / "scratch",
    )
    assert audio.sample_count == SAMPLE_RATE_HZ and audio.audio_source == "raw_store"
    assert not audio.coverage[10 * 960 : 12 * 960].any() and audio.coverage[: 10 * 960 - 300].all()
    assert audio.uncovered_sample_count == 2 * 960
    # R6 fades 5 ms (240 samples) into every uncovered edge, including the timeline start.
    fade = 240
    quantised = np.round(capture[:, fade : 10 * 960 - fade] * 32768.0) / 32768.0
    assert np.max(np.abs(np.asarray(audio.samples[:, fade : 10 * 960 - fade]) - quantised)) <= 1.0 / 32768.0 + 1e-7
    assert quality.all_frames_gps_pps


def test_time_chunked_extraction_matches_the_whole_signal_extractor(tmp_path, capsys):
    """Long-session path: chunked R4 with crossfades ~ whole-signal R4 (per-chunk covariance aside)."""
    from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
    from minimappr.recording_render.time_chunked_extraction import (
        TimeChunkedExtractionConfig,
        TimeChunkedMultiSourceExtractor,
    )
    from tests.recording_render_integration_support import SESSION_START_NS

    sources = (
        SyntheticSource("chunk-a", (6.0, 3.0, 2.0), ((0.4, 2.6), (4.2, 6.6))),  # spans chunk boundaries
        SyntheticSource("chunk-b", (-4.0, -7.0, 1.0), ((1.5, 5.0),)),
    )
    node = SyntheticNode("tetra-c", (0.0, 0.0, 1.5))
    duration_s = 7.3
    capture = render_node_capture(node, sources, dry_source_signals(sources, duration_s, seed=4), seed=4)
    trajectories = tuple(site_positioned_trajectory(node, source, duration_s) for source in sources)
    config = Settings().object_recording_config().extraction
    arguments = dict(node_id=node.node_id, microphone_signals=capture, sample_rate_hz=SAMPLE_RATE_HZ,
                     start_time_ns=SESSION_START_NS, microphone_positions_node_local_m=SIRITH_MIC_POSITIONS_M,
                     trajectories=trajectories)
    whole = LcmvMultiSourceExtractor(config).extract(**arguments)
    chunked = TimeChunkedMultiSourceExtractor(
        config, tmp_path, config=TimeChunkedExtractionConfig(chunk_seconds=2.0, overlap_seconds=0.25)
    ).extract(**arguments)
    assert isinstance(chunked.residual_microphone_signals, np.memmap)
    assert any("time-chunked extraction: 4 chunks" in note for note in chunked.report.notes)
    for whole_stem, chunked_stem in zip(whole.stems, chunked.stems, strict=True):
        error = np.asarray(chunked_stem.samples) - whole_stem.samples
        ratio_db = 10 * np.log10(np.sum(error**2) / np.sum(whole_stem.samples.astype(np.float64) ** 2))
        with capsys.disabled():
            print(f"\nR13 time-chunked vs whole extraction [{whole_stem.source_id}]: difference {ratio_db:.1f} dB")
        assert ratio_db < -20.0, (whole_stem.source_id, ratio_db)
    residual_error = np.asarray(chunked.residual_microphone_signals) - whole.residual_microphone_signals
    assert np.sqrt(np.mean(residual_error**2)) < 0.1 * np.sqrt(np.mean(capture.astype(np.float64) ** 2))
