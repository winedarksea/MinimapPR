"""ADM BWF writer: structure, re-parse and input validation."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.export.adm_bwf_writer import (
    DISTANCE_POLICY_OBSERVED_NORMALIZED,
    DISTANCE_POLICY_UNIT,
    AdmBwfWriterConfig,
    AdmObjectInput,
    AdmObjectTrajectoryBlock,
    acn_orders_and_degrees,
    ambisonic_order_from_channel_count,
    decimal_exact_frame_step,
    quantize_trajectory_to_contiguous_blocks,
    wrap_azimuth_to_adm_range,
    write_adm_bwf_file,
)

SAMPLE_RATE_HZ = 48000


def _tone(frequency_hz: float, duration_s: float, amplitude: float = 0.2) -> np.ndarray:
    t = np.arange(int(duration_s * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2 * np.pi * frequency_hz * t)).astype(np.float32)


def _first_order_bed(duration_s: float) -> np.ndarray:
    source = _tone(3000.0, duration_s)
    return np.stack([source, np.zeros_like(source), np.zeros_like(source), source])


def _reparse(path):
    ear_fileio = pytest.importorskip("ear.fileio")
    with ear_fileio.openBw64Adm(str(path)) as reader:
        adm = reader.adm
        programme = adm.audioProgrammes[0]
        objects = [o for content in programme.audioContents for o in content.audioObjects]
        return reader, adm, objects


def _objects_by_type(objects):
    by_type: dict[str, list] = {}
    for audio_object in objects:
        pack_type = audio_object.audioPackFormats[0].type.name
        by_type.setdefault(pack_type, []).append(audio_object)
    return by_type


# --- pure helpers (no ear needed) -------------------------------------------------


def test_acn_orders_and_degrees_first_and_third_order():
    assert acn_orders_and_degrees(1) == ([0, 1, 1, 1], [0, -1, 0, 1])
    orders, degrees = acn_orders_and_degrees(3)
    assert len(orders) == 16
    assert [n * n + n + m for n, m in zip(orders, degrees)] == list(range(16))


@pytest.mark.parametrize("channels,expected", [(4, 1), (9, 2), (16, 3)])
def test_ambisonic_order_from_channel_count(channels, expected):
    assert ambisonic_order_from_channel_count(channels) == expected


@pytest.mark.parametrize("channels", [1, 3, 5, 15])
def test_ambisonic_order_rejects_non_square_counts(channels):
    with pytest.raises(ValueError):
        ambisonic_order_from_channel_count(channels)


def test_wrap_azimuth_to_adm_range():
    assert wrap_azimuth_to_adm_range(190.0) == pytest.approx(-170.0)
    assert wrap_azimuth_to_adm_range(-190.0) == pytest.approx(170.0)
    assert wrap_azimuth_to_adm_range(180.0) == pytest.approx(-180.0)
    assert wrap_azimuth_to_adm_range(30.0) == pytest.approx(30.0)


def test_quantization_makes_blocks_contiguous_and_holds_through_gaps():
    blocks = [(0.5, 0.25, 10.0, 0.0, 1.0, False), (1.0, 0.5, 20.0, 5.0, 1.0, False)]
    quantized = quantize_trajectory_to_contiguous_blocks(
        "bird", blocks, SAMPLE_RATE_HZ, 2 * SAMPLE_RATE_HZ, AdmBwfWriterConfig()
    )
    assert [(b.start_frame, b.end_frame) for b in quantized] == [(0, 48000), (48000, 96000)]
    assert [b.azimuth_deg for b in quantized] == [10.0, 20.0]


@pytest.mark.parametrize("sample_rate_hz,expected_step", [(48000, 3), (44100, 441), (96000, 3), (16000, 1)])
def test_decimal_exact_frame_step_removes_factors_of_two_and_five(sample_rate_hz, expected_step):
    assert decimal_exact_frame_step(sample_rate_hz) == expected_step


@pytest.mark.parametrize("sample_rate_hz", [48000, 44100])
def test_interior_block_boundaries_are_decimal_exact_and_contiguous(sample_rate_hz):
    """Offline trajectories start blocks at arbitrary frames; every interior boundary must be a
    terminating decimal or `ear` truncates it and its renderer sees overlapping blocks."""
    from decimal import Decimal
    from fractions import Fraction

    total_frames = 3 * sample_rate_hz + 7
    # Block starts at frames that are not multiples of the decimal-exact step, plus two starts
    # one frame apart that snap onto the same boundary (the earlier one is then dropped).
    start_frames = [5, 1001, 20000, 40001, 40002, 90001]
    raw_blocks = []
    for index, start_frame in enumerate(start_frames):
        end_frame = start_frames[index + 1] if index + 1 < len(start_frames) else total_frames
        raw_blocks.append(
            (start_frame / sample_rate_hz, (end_frame - start_frame) / sample_rate_hz, float(index), 0.0, 1.0, False)
        )
    quantized = quantize_trajectory_to_contiguous_blocks(
        "bird", raw_blocks, sample_rate_hz, total_frames, AdmBwfWriterConfig()
    )
    step = decimal_exact_frame_step(sample_rate_hz)
    assert quantized[0].start_frame == 0 and quantized[-1].end_frame == total_frames
    for previous, block in zip(quantized, quantized[1:]):
        assert previous.end_frame == block.start_frame
        assert block.start_frame % step == 0
        rtime = Fraction(block.start_frame, sample_rate_hz)
        assert Decimal(rtime.numerator) / Decimal(rtime.denominator) == rtime
    assert all(block.end_frame > block.start_frame for block in quantized)
    # Azimuth carries the input block index. 40001 and 40002 snap to the same boundary at both
    # rates, so block 3 is dropped and block 4 owns that boundary.
    surviving_indices = [int(block.azimuth_deg) for block in quantized]
    assert surviving_indices == [0, 1, 2, 4, 5]
    for block, index in zip(quantized[1:], surviving_indices[1:]):
        assert abs(block.start_frame - start_frames[index]) <= step // 2


def test_quantization_rejects_overlap_and_out_of_range():
    config = AdmBwfWriterConfig()
    with pytest.raises(ValueError, match="overlaps"):
        quantize_trajectory_to_contiguous_blocks(
            "bird", [(0.0, 1.0, 0, 0, 1, False), (0.5, 1.0, 0, 0, 1, False)], SAMPLE_RATE_HZ, 96000, config
        )
    with pytest.raises(ValueError, match="beyond programme end"):
        quantize_trajectory_to_contiguous_blocks("bird", [(0.0, 3.0, 0, 0, 1, False)], SAMPLE_RATE_HZ, 96000, config)
    with pytest.raises(ValueError, match="elevation"):
        quantize_trajectory_to_contiguous_blocks("bird", [(0.0, 1.0, 0, 95, 1, False)], SAMPLE_RATE_HZ, 96000, config)
    with pytest.raises(ValueError, match="no trajectory blocks"):
        quantize_trajectory_to_contiguous_blocks("bird", [], SAMPLE_RATE_HZ, 96000, config)
    with pytest.raises(ValueError, match="samples"):
        quantize_trajectory_to_contiguous_blocks("bird", [(0.0, 1e-6, 0, 0, 1, False)], SAMPLE_RATE_HZ, 96000, config)


def test_distance_is_unit_unless_observed_distance_reference_is_set():
    blocks = [AdmObjectTrajectoryBlock(0.0, 1.0, 0.0, 0.0, 12.0, True), (1.0, 1.0, 0.0, 0.0, 3.0, False)]
    unit = quantize_trajectory_to_contiguous_blocks("b", blocks, SAMPLE_RATE_HZ, 96000, AdmBwfWriterConfig())
    assert [b.polar_distance for b in unit] == [1.0, 1.0]
    normalized = quantize_trajectory_to_contiguous_blocks(
        "b", blocks, SAMPLE_RATE_HZ, 96000, AdmBwfWriterConfig(observed_distance_reference_metres=24.0)
    )
    # Observed 12 m / 24 m reference -> 0.5; the unobserved block stays at 1.0.
    assert [b.polar_distance for b in normalized] == [0.5, 1.0]


# --- full writes (need ear) -------------------------------------------------------


def test_bed_plus_objects_reparses_with_hoa_pack_and_object_blocks(tmp_path):
    pytest.importorskip("ear")
    duration_s = 3.0
    objects = [
        AdmObjectInput("bird_1", _tone(500.0, duration_s), [(0.0, 1.0, 30.0, 0.0, 1.0, False), (1.0, 2.0, 40.0, 10.0, 1.0, False)]),
        AdmObjectInput(
            "bird_2",
            _tone(1500.0, duration_s),
            [AdmObjectTrajectoryBlock(s, 1.0, az, 0.0, 1.0, False) for s, az in [(0.0, -30.0), (1.0, 0.0), (2.0, 110.0)]],
        ),
    ]
    result = write_adm_bwf_file(tmp_path / "scene.wav", _first_order_bed(duration_s), objects, SAMPLE_RATE_HZ)

    assert result.channel_count == 6
    assert result.bed_track_indices == (0, 1, 2, 3)
    assert result.object_track_indices == {"bird_1": 4, "bird_2": 5}
    assert result.object_block_counts == {"bird_1": 2, "bird_2": 3}
    assert result.distance_policy == DISTANCE_POLICY_UNIT

    reader, adm, objects_in_programme = _reparse(result.output_path)
    assert reader.channels == 6 and reader.sampleRate == SAMPLE_RATE_HZ and reader.bitdepth == 24
    by_type = _objects_by_type(objects_in_programme)
    assert len(by_type["HOA"]) == 1
    hoa_channels = by_type["HOA"][0].audioPackFormats[0].audioChannelFormats
    assert len(hoa_channels) == 4
    assert by_type["HOA"][0].audioPackFormats[0].audioChannelFormats[1].audioBlockFormats[0].normalization == "SN3D"
    object_blocks = {
        o.audioObjectName: o.audioPackFormats[0].audioChannelFormats[0].audioBlockFormats for o in by_type["Objects"]
    }
    assert {name: len(b) for name, b in object_blocks.items()} == {"bird_1": 2, "bird_2": 3}
    bird_2_azimuths = [b.position.azimuth for b in object_blocks["bird_2"]]
    assert bird_2_azimuths == [-30.0, 0.0, 110.0]
    assert all(b.position.distance == 1.0 for b in object_blocks["bird_2"])
    assert all(b.jumpPosition.flag for b in object_blocks["bird_2"])


def test_third_order_bed_only_file(tmp_path):
    pytest.importorskip("ear")
    bed = np.zeros((16, SAMPLE_RATE_HZ), dtype=np.float32)
    bed[0] = _tone(1000.0, 1.0)
    result = write_adm_bwf_file(tmp_path / "bed.wav", bed, [], SAMPLE_RATE_HZ)
    assert result.bed_ambisonic_order == 3 and result.object_track_indices == {}
    _, _, objects = _reparse(result.output_path)
    by_type = _objects_by_type(objects)
    assert list(by_type) == ["HOA"]
    assert len(by_type["HOA"][0].audioPackFormats[0].audioChannelFormats) == 16


def test_objects_only_file_and_observed_distance_policy(tmp_path):
    pytest.importorskip("ear")
    obj = AdmObjectInput("bird", _tone(800.0, 1.0), [(0.0, 1.0, 45.0, 0.0, 5.0, True)])
    config = AdmBwfWriterConfig(observed_distance_reference_metres=10.0, bits_per_sample=16)
    result = write_adm_bwf_file(tmp_path / "obj.wav", None, [obj], SAMPLE_RATE_HZ, config)
    assert result.bed_track_indices == () and result.distance_policy == DISTANCE_POLICY_OBSERVED_NORMALIZED
    reader, _, objects = _reparse(result.output_path)
    assert reader.bitdepth == 16
    by_type = _objects_by_type(objects)
    assert list(by_type) == ["Objects"]
    block = by_type["Objects"][0].audioPackFormats[0].audioChannelFormats[0].audioBlockFormats[0]
    assert block.position.distance == pytest.approx(0.5)


def test_long_object_with_many_blocks_and_shorter_audio_is_zero_padded(tmp_path):
    pytest.importorskip("ear")
    duration_s = 60.0
    block_s = 0.1
    block_count = int(duration_s / block_s)
    trajectory = [
        (i * block_s, block_s, (i * 0.9) % 360.0 - 180.0, 10.0 * np.sin(i / 50.0), 1.0, False)
        for i in range(block_count)
    ]
    long_object = AdmObjectInput("sweeper", _tone(700.0, duration_s, 0.1), trajectory)
    short_object = AdmObjectInput("brief", _tone(900.0, 2.0), [(5.0, 1.0, 0.0, 0.0, 1.0, False)])
    result = write_adm_bwf_file(tmp_path / "long.wav", None, [long_object, short_object], SAMPLE_RATE_HZ)
    assert result.total_frames == int(duration_s * SAMPLE_RATE_HZ)
    assert result.object_block_counts == {"sweeper": block_count, "brief": 1}
    _, _, objects = _reparse(result.output_path)
    blocks = {
        o.audioObjectName: o.audioPackFormats[0].audioChannelFormats[0].audioBlockFormats
        for o in _objects_by_type(objects)["Objects"]
    }
    sweeper_blocks = blocks["sweeper"]
    assert len(sweeper_blocks) == block_count
    for previous, following in zip(sweeper_blocks[:-1], sweeper_blocks[1:]):
        assert previous.rtime + previous.duration == following.rtime
    assert sweeper_blocks[-1].rtime + sweeper_blocks[-1].duration == duration_s
    # The single late block is extended to cover the whole programme.
    assert blocks["brief"][0].rtime == 0 and blocks["brief"][0].duration == duration_s


def test_rejects_clipping_duplicate_names_and_empty_scene(tmp_path):
    pytest.importorskip("ear")
    loud = AdmObjectInput("loud", np.full(1000, 1.5, dtype=np.float32), [(0.0, 0.01, 0, 0, 1, False)])
    with pytest.raises(ValueError, match="clip"):
        write_adm_bwf_file(tmp_path / "a.wav", None, [loud], SAMPLE_RATE_HZ)
    quiet = AdmObjectInput("same", np.zeros(1000, dtype=np.float32), [(0.0, 0.01, 0, 0, 1, False)])
    with pytest.raises(ValueError, match="unique"):
        write_adm_bwf_file(tmp_path / "b.wav", None, [quiet, quiet], SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="bed"):
        write_adm_bwf_file(tmp_path / "c.wav", None, [], SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="bits_per_sample"):
        write_adm_bwf_file(tmp_path / "d.wav", None, [quiet], SAMPLE_RATE_HZ, AdmBwfWriterConfig(bits_per_sample=20))


def test_chunked_write_round_trips_samples_across_uneven_lengths(tmp_path):
    """Per-chunk interleaving (chunk not dividing any length) reproduces every sample."""
    ear_fileio = pytest.importorskip("ear.fileio")
    bed = _first_order_bed(0.5)
    longer_object = AdmObjectInput("longer", _tone(700.0, 0.7), [(0.0, 0.7, 30.0, 0.0, 1.0, False)])
    config = AdmBwfWriterConfig(bits_per_sample=32, write_chunk_frames=997)
    result = write_adm_bwf_file(tmp_path / "chunked.wav", bed, [longer_object], SAMPLE_RATE_HZ, config)
    with ear_fileio.openBw64(str(result.output_path)) as reader:
        frames = reader.read(result.total_frames)
    assert frames.shape == (len(longer_object.mono_samples), 5)
    np.testing.assert_allclose(frames[: bed.shape[1], :4], bed.T, atol=1e-6)
    np.testing.assert_array_equal(frames[bed.shape[1] :, :4], 0.0)
    np.testing.assert_allclose(frames[:, 4], longer_object.mono_samples, atol=1e-6)


def test_missing_ear_raises_actionable_error_without_ear_installed(monkeypatch, tmp_path):
    """The optional dependency fails loudly with the install hint, never silently."""
    import importlib

    from minimappr.export import adm_bwf_writer

    real_import_module = importlib.import_module

    def import_module_without_ear(name, *args, **kwargs):
        if name == "ear" or name.startswith("ear."):
            raise ImportError(f"No module named {name!r}")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(adm_bwf_writer.importlib, "import_module", import_module_without_ear)
    with pytest.raises(adm_bwf_writer.AdmExportDependencyMissingError, match="--no-deps ear==2.1.0"):
        write_adm_bwf_file(tmp_path / "x.wav", _first_order_bed(0.1), [], SAMPLE_RATE_HZ)
