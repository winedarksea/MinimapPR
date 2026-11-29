"""R9 acceptance: 16-channel ``ambisonic 3`` IAMF + MP4; decoded objects within 5 deg.

Pipeline under test: ThirdOrderMixdown -> condition_mix_to_ambix_wav (one common
gain, PCM24 + TPDF dither) -> ffmpeg IAMF (opus / flac) -> MP4 remux -> ffprobe ->
amerge decode of the 16 substreams -> order-3 signed steered-response estimate.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import numpy as np
import pytest

from minimappr.export.output_conditioning import OutputConditioningConfig, condition_mix_to_ambix_wav
from minimappr.export.third_order_mixdown import (
    ArrayFirstOrderBedSource,
    ThirdOrderMixdown,
    ThirdOrderMixdownTimeline,
)
from minimappr.recording_render.ffmpeg_third_order_iamf import (
    IamfAudioCodec,
    ThirdOrderIamfEncodingConfig,
    build_iamf_to_mp4_mux_command,
    build_third_order_iamf_encode_command,
    decode_iamf_substreams_to_ambix_wav,
    encode_third_order_ambix_to_iamf,
    mux_third_order_iamf_to_mp4,
    probe_iamf_audio_element_layouts,
    require_third_order_iamf_layout,
)
from minimappr.sim.separation.spatial_direction_metrics import (
    compute_signed_direction_error,
    estimate_direction_signed_steered_response,
)
from tests.third_order_mixdown_test_support import (
    SAMPLE_RATE_HZ,
    TIMELINE_START_NS,
    band_limited_noise,
    object_stem_along_directions,
    sequential_static_objects_mixdown,
)

soundfile = pytest.importorskip("soundfile")
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed"
)

ACCEPTANCE_DIRECTIONS_DEG = [(30.0, 0.0), (-120.0, 25.0), (75.0, -40.0), (-10.0, -60.0), (170.0, 50.0)]
SEGMENT_SAMPLES = SAMPLE_RATE_HZ
# Skip the codec's edge transients and the encoder's first/last gain blocks.
SEGMENT_EDGE_GUARD_SAMPLES = 2400
MAX_DIRECTION_ERROR_DEG = 5.0


async def _encode_mux_decode(mixdown: ThirdOrderMixdown, work_dir: Path, codec: IamfAudioCodec) -> np.ndarray:
    config = ThirdOrderIamfEncodingConfig(codec=codec)
    wav_path = work_dir / "ambix.wav"
    conditioned = condition_mix_to_ambix_wav(mixdown, wav_path, OutputConditioningConfig(), dither_seed=0)
    iamf_path, mp4_path = work_dir / f"scene_{codec.value}.iamf", work_dir / f"scene_{codec.value}.mp4"
    await encode_third_order_ambix_to_iamf(
        wav_path, iamf_path,
        integrated_loudness_lufs=conditioned.gain_decision.predicted_output_loudness_lufs,
        digital_peak_dbfs=conditioned.gain_decision.predicted_output_true_peak_dbtp,
        source_sample_rate_hz=SAMPLE_RATE_HZ, config=config,
    )
    await mux_third_order_iamf_to_mp4(iamf_path, mp4_path, config=config)
    assert await probe_iamf_audio_element_layouts(iamf_path) == (("ambisonic 3", 16),)
    assert await probe_iamf_audio_element_layouts(mp4_path) == (("ambisonic 3", 16),)
    decoded_path = work_dir / f"decoded_{codec.value}.wav"
    await decode_iamf_substreams_to_ambix_wav(mp4_path, decoded_path)
    decoded, rate = soundfile.read(decoded_path, dtype="float64", always_2d=True)
    assert rate == SAMPLE_RATE_HZ
    return decoded.T


def _segment(decoded: np.ndarray, index: int) -> np.ndarray:
    start = index * SEGMENT_SAMPLES + SEGMENT_EDGE_GUARD_SAMPLES
    return decoded[:, start : (index + 1) * SEGMENT_SAMPLES - SEGMENT_EDGE_GUARD_SAMPLES]


@requires_ffmpeg
@pytest.mark.parametrize("codec", [IamfAudioCodec.OPUS, IamfAudioCodec.FLAC])
async def test_decoded_iamf_and_mp4_objects_land_within_five_degrees(codec: IamfAudioCodec, tmp_path: Path) -> None:
    mixdown = sequential_static_objects_mixdown(ACCEPTANCE_DIRECTIONS_DEG, segment_samples=SEGMENT_SAMPLES)
    decoded = await _encode_mux_decode(mixdown, tmp_path, codec)
    assert decoded.shape == (16, mixdown.sample_count)
    for index, (azimuth_deg, elevation_deg) in enumerate(ACCEPTANCE_DIRECTIONS_DEG):
        estimate = estimate_direction_signed_steered_response(_segment(decoded, index), SAMPLE_RATE_HZ)
        error = compute_signed_direction_error(estimate.azimuth_deg, estimate.elevation_deg, azimuth_deg, elevation_deg)
        assert estimate.ambisonic_order_used == 3
        assert error.great_circle_error_deg < MAX_DIRECTION_ERROR_DEG, (codec, azimuth_deg, elevation_deg, error)


@requires_ffmpeg
async def test_moving_object_over_a_bed_keeps_its_trajectory_through_opus(tmp_path: Path) -> None:
    duration = 4 * SEGMENT_SAMPLES
    waypoints = [(-90.0, 0.0), (-30.0, 10.0), (30.0, 20.0), (90.0, 30.0)]
    stem = object_stem_along_directions("moving", band_limited_noise(duration, seed=9), TIMELINE_START_NS, waypoints)
    # Weak diffuse first-order bed (independent noise per channel) under the object.
    bed = (np.random.default_rng(2).standard_normal((4, duration)) * 0.002).astype(np.float32)
    mixdown = ThirdOrderMixdown(
        ArrayFirstOrderBedSource(bed), [stem], ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ)
    )
    decoded = await _encode_mux_decode(mixdown, tmp_path, IamfAudioCodec.OPUS)
    for index in range(4):
        centre_time_ns = TIMELINE_START_NS + int((index + 0.5) * 1e9)
        nearest_block = int(np.argmin(np.abs(stem.trajectory.block_times_ns - centre_time_ns)))
        truth = stem.trajectory.direction_sample(nearest_block)
        window = decoded[:, int((index + 0.4) * SEGMENT_SAMPLES) : int((index + 0.6) * SEGMENT_SAMPLES)]
        estimate = estimate_direction_signed_steered_response(window, SAMPLE_RATE_HZ)
        error = compute_signed_direction_error(
            estimate.azimuth_deg, estimate.elevation_deg, truth.listener_azimuth_deg, truth.listener_elevation_deg
        )
        assert error.great_circle_error_deg < MAX_DIRECTION_ERROR_DEG, (index, error)


def test_encode_command_maps_sixteen_acn_streams_into_one_ambisonic_3_scene() -> None:
    command = build_third_order_iamf_encode_command(
        Path("in.wav"), Path("out.iamf"), integrated_loudness_lufs=-23.0, digital_peak_dbfs=-3.0,
        source_sample_rate_hz=44100,
    )
    joined = " ".join(command)
    assert [command[i + 1] for i, arg in enumerate(command) if arg == "-map"] == [f"[acn{k}]" for k in range(16)]
    assert "pan=mono|c0=c15[acn15]" in joined
    assert "layer=ch_layout=ambisonic 3:ambisonics_mode=mono" in joined
    assert "".join(f":st={k}" for k in range(16)) in joined
    assert "integrated_loudness=-23.00:digital_peak=-3.00" in joined
    assert command[command.index("-ar") + 1] == "48000"  # opus needs 48 kHz
    flac = build_third_order_iamf_encode_command(
        Path("in.wav"), Path("out.iamf"), integrated_loudness_lufs=-np.inf, digital_peak_dbfs=-np.inf,
        source_sample_rate_hz=44100, config=ThirdOrderIamfEncodingConfig(codec=IamfAudioCodec.FLAC),
    )
    assert "flac" in flac and "-ar" not in flac and "integrated_loudness=-128.0" in " ".join(flac)


def test_mp4_mux_command_redeclares_groups_with_unique_non_zero_stream_ids() -> None:
    command = build_iamf_to_mp4_mux_command(Path("in.iamf"), Path("out.mp4"))
    stream_ids = [command[i + 1] for i, arg in enumerate(command) if arg == "-streamid"]
    assert stream_ids == [f"{k}:{k + 1}" for k in range(16)]
    groups = [command[i + 1] for i, arg in enumerate(command) if arg == "-stream_group"]
    assert groups == ["map=0=0" + "".join(f":st={k}" for k in range(16)), "map=0=1:stg=0"]


@requires_ffmpeg
async def test_layout_check_rejects_and_deletes_a_first_order_file(tmp_path: Path) -> None:
    first_order = tmp_path / "foa.iamf"
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "anoisesrc=r=48000:d=0.2", "-filter_complex", ";".join(f"[0:a]pan=mono|c0=c0[a{k}]" for k in range(4)),
        *[arg for k in range(4) for arg in ("-map", f"[a{k}]")],
        *[arg for k in range(4) for arg in ("-streamid", f"{k}:{k}")],
        "-c:a", "flac",
        "-stream_group", "type=iamf_audio_element:id=1:st=0:st=1:st=2:st=3:audio_element_type=scene,"
        "layer=ch_layout=ambisonic 1:ambisonics_mode=mono",
        "-stream_group", "type=iamf_mix_presentation:id=2:stg=0:annotations=en-us=foa,submix=parameter_id=100:parameter_rate=48000:"
        "default_mix_gain=0.0|element=stg=0:headphones_rendering_mode=binaural:annotations=en-us=foa:parameter_id=101:"
        "parameter_rate=48000:default_mix_gain=0.0|layout=sound_system=stereo:integrated_loudness=0:digital_peak=0",
        str(first_order),
    ]
    process = await asyncio.create_subprocess_exec(*command)
    assert await process.wait() == 0
    assert await probe_iamf_audio_element_layouts(first_order) == (("ambisonic 1", 4),)
    with pytest.raises(RuntimeError, match="ambisonic 3"):
        await require_third_order_iamf_layout(first_order)
    assert not first_order.exists()
