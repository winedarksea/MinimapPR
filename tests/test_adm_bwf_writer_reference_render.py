"""ADM BWF writer through the EBU reference renderer: objects and bed land where
their metadata says (ADM azimuth anti-clockwise from front, +Y left)."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.export.adm_bwf_writer import AdmObjectInput, write_adm_bwf_file
from minimappr.export.adm_reference_render import (
    AdmReferenceRenderConfig,
    AdmTimingValidationError,
    loudspeaker_energy_shares,
    render_adm_bwf_to_loudspeakers,
)

pytest.importorskip("ear")

SAMPLE_RATE_HZ = 48000
MINIMUM_EXPECTED_SPEAKER_SHARE = 0.9
BLOCK_EDGE_GUARD_S = 0.05


def _tone(frequency_hz: float, duration_s: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(duration_s * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2 * np.pi * frequency_hz * t)).astype(np.float32)


def _first_order_plane_wave(azimuth_deg: float, duration_s: float) -> np.ndarray:
    source = _tone(2000.0, duration_s, 0.2)
    azimuth_rad = np.deg2rad(azimuth_deg)
    # AmbiX ACN/SN3D order 1 at elevation 0: W, Y, Z, X.
    return np.stack([source, source * np.sin(azimuth_rad), np.zeros_like(source), source * np.cos(azimuth_rad)])


@pytest.fixture(scope="module")
def rendered_jumping_object(tmp_path_factory):
    """One object jumping +30 -> -30 -> 0 -> +110 deg, one block per second."""
    block_azimuths = [30.0, -30.0, 0.0, 110.0]
    trajectory = [(i * 1.0, 1.0, az, 0.0, 1.0, False) for i, az in enumerate(block_azimuths)]
    obj = AdmObjectInput("bird", _tone(1000.0, len(block_azimuths)), trajectory)
    path = tmp_path_factory.mktemp("adm") / "jumping.wav"
    write_adm_bwf_file(path, None, [obj], SAMPLE_RATE_HZ)
    return render_adm_bwf_to_loudspeakers(path)


@pytest.mark.parametrize(
    "block_index,expected_speaker", [(0, "M+030"), (1, "M-030"), (2, "M+000"), (3, "M+110")]
)
def test_object_energy_lands_in_expected_loudspeaker(rendered_jumping_object, block_index, expected_speaker):
    shares = loudspeaker_energy_shares(
        rendered_jumping_object, block_index + BLOCK_EDGE_GUARD_S, block_index + 1 - BLOCK_EDGE_GUARD_S
    )
    assert max(shares, key=shares.get) == expected_speaker
    assert shares[expected_speaker] >= MINIMUM_EXPECTED_SPEAKER_SHARE, shares


def test_render_result_layout_and_length(rendered_jumping_object):
    assert rendered_jumping_object.speaker_names == ("M+030", "M-030", "M+000", "LFE1", "M+110", "M-110")
    assert rendered_jumping_object.speaker_signals.shape[1] >= rendered_jumping_object.input_frames
    assert rendered_jumping_object.input_frames == 4 * SAMPLE_RATE_HZ


def test_bed_only_plane_wave_from_left_renders_left(tmp_path):
    path = tmp_path / "bed_left.wav"
    write_adm_bwf_file(path, _first_order_plane_wave(90.0, 2.0), [], SAMPLE_RATE_HZ)
    shares = loudspeaker_energy_shares(render_adm_bwf_to_loudspeakers(path), 0.2, 1.8)
    left_share = shares["M+030"] + shares["M+110"]
    right_share = shares["M-030"] + shares["M-110"]
    assert left_share > 2.0 * right_share, shares


def test_bed_plus_objects_render_keeps_each_object_in_place(tmp_path):
    duration_s = 2.0
    objects = [
        AdmObjectInput("left", _tone(500.0, duration_s), [(0.0, duration_s, 30.0, 0.0, 1.0, False)]),
        AdmObjectInput("right_rear", _tone(1500.0, duration_s), [(0.0, duration_s, -110.0, 0.0, 1.0, False)]),
    ]
    path = tmp_path / "mixed.wav"
    write_adm_bwf_file(path, np.zeros((4, int(duration_s * SAMPLE_RATE_HZ)), np.float32), objects, SAMPLE_RATE_HZ)
    render = render_adm_bwf_to_loudspeakers(path)
    start, end = int(0.2 * SAMPLE_RATE_HZ), int(1.8 * SAMPLE_RATE_HZ)
    for frequency_hz, expected_speaker in [(500.0, "M+030"), (1500.0, "M-110")]:
        tone_energy = {}
        for index, name in enumerate(render.speaker_names):
            spectrum = np.abs(np.fft.rfft(render.speaker_signals[index, start:end]))
            bin_index = int(round(frequency_hz * (end - start) / SAMPLE_RATE_HZ))
            tone_energy[name] = float(np.sum(spectrum[bin_index - 3 : bin_index + 4] ** 2))
        total = sum(tone_energy.values())
        assert tone_energy[expected_speaker] / total >= MINIMUM_EXPECTED_SPEAKER_SHARE, tone_energy


def test_long_object_many_blocks_renders_without_timing_errors(tmp_path):
    duration_s = 20.0
    block_s = 0.05
    trajectory = [(i * block_s, block_s, 30.0, 0.0, 1.0, False) for i in range(int(duration_s / block_s))]
    path = tmp_path / "long.wav"
    write_adm_bwf_file(path, None, [AdmObjectInput("perched", _tone(1000.0, duration_s), trajectory)], SAMPLE_RATE_HZ)
    shares = loudspeaker_energy_shares(render_adm_bwf_to_loudspeakers(path), 1.0, duration_s - 1.0)
    assert shares["M+030"] >= MINIMUM_EXPECTED_SPEAKER_SHARE


def test_strict_mode_rejects_files_with_block_timing_gaps(tmp_path):
    """A hand-built file with a gap between blocks fails the strict render check."""
    from fractions import Fraction

    import lxml.etree
    from ear.fileio import openBw64
    from ear.fileio.adm.builder import ADMBuilder
    from ear.fileio.adm.chna import populate_chna_chunk
    from ear.fileio.adm.elements import AudioBlockFormatObjects, ObjectPolarPosition
    from ear.fileio.adm.generate_ids import generate_ids
    from ear.fileio.adm.xml import adm_to_xml
    from ear.fileio.bw64.chunks import ChnaChunk, FormatInfoChunk

    builder = ADMBuilder()
    builder.create_programme(audioProgrammeName="gap", start=Fraction(0), end=Fraction(2))
    builder.create_content(audioContentName="scene")
    blocks = [
        AudioBlockFormatObjects(
            rtime=Fraction(start), duration=Fraction(1, 2), position=ObjectPolarPosition(azimuth=0.0, elevation=0.0)
        )
        for start in (0, 1)
    ]
    builder.create_item_objects(track_index=0, name="gappy", block_formats=blocks)
    generate_ids(builder.adm)
    chna = ChnaChunk()
    populate_chna_chunk(chna, builder.adm)
    path = tmp_path / "gap.wav"
    with openBw64(
        str(path),
        "w",
        chna=chna,
        formatInfo=FormatInfoChunk(formatTag=1, channelCount=1, sampleRate=SAMPLE_RATE_HZ, bitsPerSample=24),
        axml=lxml.etree.tostring(adm_to_xml(builder.adm)),
    ) as writer:
        writer.write(np.zeros((2 * SAMPLE_RATE_HZ, 1), dtype=np.float32))
    with pytest.raises(AdmTimingValidationError):
        render_adm_bwf_to_loudspeakers(path)
    lenient = render_adm_bwf_to_loudspeakers(path, AdmReferenceRenderConfig(fail_on_block_timing_warnings=False))
    assert lenient.speaker_signals.shape[0] == 6


def test_offline_style_block_boundaries_render_without_timing_warnings(tmp_path):
    """Blocks starting at frames k % 3 != 0 at 48 kHz (as offline trajectories do) must render
    strictly: the writer snaps them to decimal-exact frames so `ear` sees no overlap."""
    start_frames = [0, 24001, 48002, 71999]
    total_frames = 96001
    trajectory = []
    for index, start_frame in enumerate(start_frames):
        end_frame = start_frames[index + 1] if index + 1 < len(start_frames) else total_frames
        trajectory.append(
            (start_frame / SAMPLE_RATE_HZ, (end_frame - start_frame) / SAMPLE_RATE_HZ, 30.0 - 20.0 * index, 0.0, 1.0, False)
        )
    tone = _tone(1000.0, 2.1)[:total_frames]
    path = tmp_path / "offline_blocks.wav"
    write_adm_bwf_file(path, None, [AdmObjectInput("bird", tone, trajectory)], SAMPLE_RATE_HZ)
    rendered = render_adm_bwf_to_loudspeakers(path, AdmReferenceRenderConfig(fail_on_block_timing_warnings=True))
    assert rendered.speaker_signals.shape[1] >= total_frames
