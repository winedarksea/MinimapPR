"""Third-order exports of a rendered scene: AmbiX WAV, IAMF and IAMF-in-MP4.

ACN 0-3 carry the first-order residual bed, ACN 0-15 every stem encoded with
order-3 gains along its listener trajectory (R9 ``ThirdOrderMixdown``). One
common gain, true-peak ceiling and TPDF dither come from the session's
``ThirdOrderMixdownConfig`` (``condition_mix_to_ambix_wav``); the mix is
generated blockwise twice (measure, write), never held whole. IAMF is the
16-stream ``ambisonic 3`` scene element ffmpeg encodes from that WAV, then
remuxed into MP4 with its stream groups re-declared; both are verified with
ffprobe by R9's functions, which raise otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from minimappr.core.object_recording_config import ThirdOrderMixdownConfig
from minimappr.export.output_conditioning import (
    ConditionedAmbixResult,
    OutputConditioningConfig,
    condition_mix_to_ambix_wav,
)
from minimappr.export.third_order_mixdown import (
    ArrayFirstOrderBedSource,
    ThirdOrderMixdown,
    ThirdOrderMixdownRenderConfig,
    ThirdOrderMixdownTimeline,
    ThirdOrderObjectStem,
)
from minimappr.recording_render.ffmpeg_third_order_iamf import (
    DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
    ThirdOrderIamfEncodingConfig,
    encode_third_order_ambix_to_iamf,
    mux_third_order_iamf_to_mp4,
)
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene


@dataclass(frozen=True, slots=True)
class ThirdOrderSceneExportConfig:
    """``dither_seed``: None = fresh TPDF noise per render; tests pin it."""

    mixdown_render: ThirdOrderMixdownRenderConfig = field(default_factory=ThirdOrderMixdownRenderConfig)
    iamf_encoding: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG
    dither_seed: int | None = None


def build_scene_third_order_mixdown(
    scene: RenderedObjectScene, config: ThirdOrderSceneExportConfig = ThirdOrderSceneExportConfig()
) -> ThirdOrderMixdown:
    objects = [
        ThirdOrderObjectStem(obj.source_id, obj.stem.samples, obj.stem.start_time_ns, obj.block_directions)
        for obj in scene.objects
    ]
    return ThirdOrderMixdown(
        ArrayFirstOrderBedSource(scene.bed_first_order),
        objects,
        ThirdOrderMixdownTimeline(scene.start_time_ns, scene.sample_rate_hz),
        config.mixdown_render,
    )


def export_scene_to_third_order_ambix(
    scene: RenderedObjectScene,
    output_path: Path,
    mixdown_config: ThirdOrderMixdownConfig,
    config: ThirdOrderSceneExportConfig = ThirdOrderSceneExportConfig(),
) -> ConditionedAmbixResult:
    """Blocking (two blockwise passes + file I/O); callers run it in a worker thread."""
    mixdown = build_scene_third_order_mixdown(scene, config)
    return condition_mix_to_ambix_wav(
        mixdown,
        Path(output_path),
        OutputConditioningConfig.from_mixdown_config(mixdown_config),
        dither_seed=config.dither_seed,
    )


async def export_third_order_iamf(
    ambix_wav_path: Path,
    conditioned: ConditionedAmbixResult,
    output_iamf_path: Path,
    config: ThirdOrderSceneExportConfig = ThirdOrderSceneExportConfig(),
) -> None:
    await encode_third_order_ambix_to_iamf(
        Path(ambix_wav_path),
        Path(output_iamf_path),
        integrated_loudness_lufs=conditioned.gain_decision.predicted_output_loudness_lufs,
        digital_peak_dbfs=conditioned.gain_decision.predicted_output_true_peak_dbtp,
        source_sample_rate_hz=conditioned.wav_report.sample_rate_hz,
        config=config.iamf_encoding,
    )


async def export_third_order_iamf_mp4(
    iamf_path: Path, output_mp4_path: Path, config: ThirdOrderSceneExportConfig = ThirdOrderSceneExportConfig()
) -> None:
    await mux_third_order_iamf_to_mp4(Path(iamf_path), Path(output_mp4_path), config=config.iamf_encoding)
