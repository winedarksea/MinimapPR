"""One common gain, peak ceiling, TPDF dither only when quantising, BS.1770 meters."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.object_recording_config import ThirdOrderMixdownConfig
from minimappr.export.output_conditioning import (
    AmbixSampleFormat,
    MixMeasurement,
    OutputConditioningConfig,
    condition_mix_to_ambix_wav,
    decide_common_gain,
    quantise_block_to_integer_codes,
)
from minimappr.recording_render.loudness import StreamingIntegratedLoudnessMeter, StreamingTruePeakMeter
from minimappr.export.third_order_mixdown import (
    ArrayFirstOrderBedSource,
    ThirdOrderMixdown,
    ThirdOrderMixdownTimeline,
)
from tests.third_order_mixdown_test_support import (
    SAMPLE_RATE_HZ,
    TIMELINE_START_NS,
    band_limited_noise,
    object_stem_along_directions,
    segment_start_ns,
    sequential_static_objects_mixdown,
)

soundfile = pytest.importorskip("soundfile")

SEGMENT_SAMPLES = 24_000


def _measurement(loudness_lufs: float, true_peak_dbtp: float, oversampling: int = 4) -> MixMeasurement:
    return MixMeasurement(loudness_lufs, 10, true_peak_dbtp, (0.0,), oversampling, 48_000)


def _energy_db(samples: np.ndarray) -> float:
    return float(10.0 * np.log10(np.sum(np.asarray(samples, dtype=np.float64) ** 2)))


def test_integrated_loudness_reads_the_bs1770_sine_reference_and_streams_identically() -> None:
    time_s = np.arange(5 * SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    sine = 0.1 * np.sin(2 * np.pi * 997.0 * time_s)  # -20 dBFS peak -> -23.01 LKFS
    one_shot = StreamingIntegratedLoudnessMeter(SAMPLE_RATE_HZ, (1.0,))
    one_shot.feed(sine[np.newaxis])
    streamed = StreamingIntegratedLoudnessMeter(SAMPLE_RATE_HZ, (1.0,))
    for start in range(0, sine.shape[0], 7777):
        streamed.feed(sine[np.newaxis, start : start + 7777])
    loudness, gated_blocks = one_shot.integrated_loudness()
    assert loudness == pytest.approx(-23.01, abs=0.02)
    assert gated_blocks > 0
    assert streamed.integrated_loudness()[0] == pytest.approx(loudness, abs=1e-9)


def test_relative_gate_ignores_quiet_passages_and_silence_reads_minus_infinity() -> None:
    time_s = np.arange(4 * SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    loud = 0.1 * np.sin(2 * np.pi * 997.0 * time_s)
    meter = StreamingIntegratedLoudnessMeter(SAMPLE_RATE_HZ, (1.0,))
    # Second half is 30 dB down (-53 LKFS): above the absolute gate, below the relative one.
    meter.feed(np.concatenate([loud, 0.0316 * loud])[np.newaxis])
    # Ungated the mean energy halves (~ -26 LKFS); the relative gate keeps the loud half
    # plus the few 400 ms blocks straddling the step.
    assert meter.integrated_loudness()[0] == pytest.approx(-23.01, abs=0.3)
    silent = StreamingIntegratedLoudnessMeter(SAMPLE_RATE_HZ, (1.0,))
    silent.feed(np.zeros((1, SAMPLE_RATE_HZ)))
    assert silent.integrated_loudness() == (-np.inf, 0)


def test_true_peak_meter_sees_intersample_peaks() -> None:
    time_s = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    quarter_rate_sine = np.sin(2 * np.pi * (SAMPLE_RATE_HZ / 4) * time_s + np.pi / 4)  # samples at +-0.707
    meter = StreamingTruePeakMeter(1)
    meter.feed(quarter_rate_sine[np.newaxis])
    assert 20 * np.log10(np.max(np.abs(quarter_rate_sine))) == pytest.approx(-3.01, abs=0.01)
    assert meter.peak_dbfs() == pytest.approx(0.0, abs=0.1)


def test_common_gain_reaches_the_loudness_target_plus_trim() -> None:
    decision = decide_common_gain(_measurement(-30.0, -20.0), OutputConditioningConfig(common_gain_trim_db=-2.0))
    assert decision.loudness_gain_db == pytest.approx(7.0)
    assert decision.common_gain_db == pytest.approx(5.0)
    assert decision.predicted_output_loudness_lufs == pytest.approx(-25.0)
    assert not decision.ceiling_limited


def test_peak_ceiling_lowers_the_common_gain_and_reports_it() -> None:
    decision = decide_common_gain(_measurement(-40.0, -6.0), OutputConditioningConfig())
    assert decision.ceiling_limited
    assert decision.common_gain_db == pytest.approx(5.0)  # -6 dBTP -> -1 dBTP ceiling
    assert decision.ceiling_reduction_db == pytest.approx(12.0)
    assert decision.predicted_output_true_peak_dbtp == pytest.approx(-1.0)
    assert any("lowered" in note for note in decision.notes)


def test_silent_mix_gets_trim_only_with_an_explicit_note() -> None:
    decision = decide_common_gain(_measurement(-np.inf, -np.inf), OutputConditioningConfig(common_gain_trim_db=3.0))
    assert not decision.loudness_normalisation_applied
    assert decision.common_gain_db == pytest.approx(3.0)
    assert decision.notes


def test_config_comes_from_the_c1_mixdown_contract() -> None:
    config = OutputConditioningConfig.from_mixdown_config(
        ThirdOrderMixdownConfig(common_gain_db=1.5, dither_enabled=False, target_loudness_lufs=-18.0),
        sample_format=AmbixSampleFormat.PCM16,
    )
    assert (config.common_gain_trim_db, config.dither_enabled, config.target_loudness_lufs) == (1.5, False, -18.0)
    assert config.sample_format is AmbixSampleFormat.PCM16
    with pytest.raises(ValueError):
        OutputConditioningConfig(peak_ceiling_dbtp=0.5)


def _bed_then_object_mixdown() -> ThirdOrderMixdown:
    """Segment 0: bed only; segment 1: one object only (bed silent there)."""
    bed = np.zeros((4, 2 * SEGMENT_SAMPLES), dtype=np.float32)
    bed[:, :SEGMENT_SAMPLES] = np.random.default_rng(11).standard_normal((4, SEGMENT_SAMPLES)) * 0.003
    stem = object_stem_along_directions(
        "object", band_limited_noise(SEGMENT_SAMPLES, seed=4), segment_start_ns(1, SEGMENT_SAMPLES), [(60.0, 15.0)] * 2
    )
    return ThirdOrderMixdown(
        ArrayFirstOrderBedSource(bed), [stem], ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ)
    )


@pytest.mark.parametrize("sample_format", [AmbixSampleFormat.FLOAT32, AmbixSampleFormat.PCM24])
def test_one_common_gain_preserves_the_bed_to_object_ratio(sample_format: AmbixSampleFormat, tmp_path: Path) -> None:
    mixdown = _bed_then_object_mixdown()
    raw = np.concatenate(list(mixdown.blocks()), axis=1).astype(np.float64)
    config = OutputConditioningConfig(sample_format=sample_format)
    result = condition_mix_to_ambix_wav(mixdown, tmp_path / "mix.wav", config, dither_seed=5)
    written, rate = soundfile.read(tmp_path / "mix.wav", dtype="float64", always_2d=True)
    written = written.T
    assert rate == SAMPLE_RATE_HZ and written.shape == raw.shape
    assert result.gain_decision.predicted_output_loudness_lufs == pytest.approx(config.target_loudness_lufs)
    raw_ratio_db = _energy_db(raw[:, :SEGMENT_SAMPLES]) - _energy_db(raw[:, SEGMENT_SAMPLES:])
    written_ratio_db = _energy_db(written[:, :SEGMENT_SAMPLES]) - _energy_db(written[:, SEGMENT_SAMPLES:])
    assert written_ratio_db == pytest.approx(raw_ratio_db, abs=0.01)
    assert _energy_db(written) - _energy_db(raw) == pytest.approx(result.gain_decision.common_gain_db, abs=0.01)
    assert result.wav_report.clipped_sample_count == 0


def test_dither_is_present_only_when_quantising(tmp_path: Path) -> None:
    # One object in segment 0; segment 1 is digital silence, where dither is the only possible content.
    mixdown = sequential_static_objects_mixdown(
        [(0.0, 0.0)], segment_samples=SEGMENT_SAMPLES, bed=np.zeros((4, 2 * SEGMENT_SAMPLES), dtype=np.float32)
    )

    def written_silent_segment(sample_format: AmbixSampleFormat, dither_enabled: bool) -> tuple[np.ndarray, bool]:
        path = tmp_path / f"{sample_format.value}_{dither_enabled}.wav"
        config = OutputConditioningConfig(sample_format=sample_format, dither_enabled=dither_enabled)
        result = condition_mix_to_ambix_wav(mixdown, path, config, dither_seed=1)
        data, _ = soundfile.read(path, dtype="float64", always_2d=True)
        return data.T[:, SEGMENT_SAMPLES:], result.wav_report.dither_applied

    pcm16_dithered, applied = written_silent_segment(AmbixSampleFormat.PCM16, True)
    assert applied and np.count_nonzero(pcm16_dithered) > 0.25 * pcm16_dithered.size
    assert np.max(np.abs(pcm16_dithered)) <= 1.0 / 32768.0 + 1e-12  # TPDF peak is +-1 LSB
    pcm16_plain, applied = written_silent_segment(AmbixSampleFormat.PCM16, False)
    assert not applied and not np.any(pcm16_plain)
    float_silence, applied = written_silent_segment(AmbixSampleFormat.FLOAT32, True)
    assert not applied and not np.any(float_silence)


def test_quantiser_counts_clipped_samples_instead_of_hiding_them() -> None:
    codes, clipped = quantise_block_to_integer_codes(np.array([[0.5, 1.2, -1.5]]), bits_per_sample=16, rng=None)
    assert clipped == 2
    assert codes.tolist() == [[16384, 32767, -32768]]


def test_rf64_container_is_chosen_past_the_wav_size_limit(tmp_path: Path) -> None:
    mixdown = sequential_static_objects_mixdown([(0.0, 0.0)], segment_samples=4800)
    config = replace(OutputConditioningConfig(), plain_wav_max_riff_bytes=1024)
    result = condition_mix_to_ambix_wav(mixdown, tmp_path / "big.wav", config, dither_seed=0)
    assert result.wav_report.container == "RF64"
    assert (tmp_path / "big.wav").read_bytes()[:4] == b"RF64"
    info = soundfile.info(str(tmp_path / "big.wav"))
    assert (info.channels, info.frames, info.subtype) == (16, 4800, "PCM_24")
