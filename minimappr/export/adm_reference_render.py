"""Reference render of an ADM BWF through the EBU ADM Renderer (BS.2127).

Runs the renderer in-process through `ear.cmdline.render_file.
OfflineRenderDriver` (the same code path the `ear-render` CLI uses) and returns
per-loudspeaker arrays instead of writing a file. Used by acceptance tests to
check that exported objects land where their metadata says.

Strict by default: `ear` only *warns* about audioBlockFormat timing problems
(gaps, overlaps, interpolation longer than the block). Those warnings are
promoted to errors so a malformed export can never pass a render check.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.export.adm_bwf_writer import import_ear_module

RENDER_PATH_EAR_PYTHON_API = "ear_python_api_offline_render_driver"


class AdmTimingValidationError(ValueError):
    """Raised when `ear` reports audioBlockFormat timing problems in strict mode."""


@dataclass(frozen=True)
class AdmReferenceRenderConfig:
    """target_layout: BS.2051 system name (e.g. "0+5+0", "4+5+0").
    fail_on_block_timing_warnings: promote ear timing warnings to errors.
    low_frequency_effects_speaker_prefix: speaker-name prefix excluded from
        energy shares (objects are never routed to LFE).
    """

    target_layout: str = "0+5+0"
    output_gain_db: float = 0.0
    fail_on_block_timing_warnings: bool = True
    low_frequency_effects_speaker_prefix: str = "LFE"


@dataclass(frozen=True)
class AdmReferenceRenderResult:
    """Loudspeaker feeds (speakers x frames) in the layout's channel order.

    rendered_frames can exceed input_frames by the renderer's tail.
    """

    speaker_names: tuple[str, ...]
    speaker_signals: np.ndarray
    sample_rate_hz: int
    input_frames: int
    target_layout: str
    render_path: str = RENDER_PATH_EAR_PYTHON_API

    def signal_for_speaker(self, speaker_name: str) -> np.ndarray:
        return self.speaker_signals[self.speaker_names.index(speaker_name)]


def render_adm_bwf_to_loudspeakers(
    adm_bwf_path: str | Path, config: AdmReferenceRenderConfig = AdmReferenceRenderConfig()
) -> AdmReferenceRenderResult:
    """Render an ADM BWF to `config.target_layout`; return per-speaker arrays."""
    render_file_module = import_ear_module("ear.cmdline.render_file")
    fileio_module = import_ear_module("ear.fileio")
    timing_fixes_module = import_ear_module("ear.fileio.adm.timing_fixes")

    driver = render_file_module.OfflineRenderDriver(
        target_layout=config.target_layout,
        speakers_file=None,
        output_gain_db=config.output_gain_db,
        fail_on_overload=False,
        enable_block_duration_fix=False,
    )
    speaker_layout, upmix_matrix, _channel_count = driver.load_output_layout()
    speaker_names = tuple(channel.name for channel in speaker_layout.channels)

    rendered_blocks: list[np.ndarray] = []
    with fileio_module.openBw64Adm(str(adm_bwf_path)) as adm_reader:
        adm_reader.adm.validate()
        with warnings.catch_warnings(record=True) as timing_warnings:
            warnings.simplefilter("always")
            timing_fixes_module.check_blockFormat_timings(adm_reader.adm, fix=False)
        timing_messages = [str(w.message) for w in timing_warnings]
        if timing_messages and config.fail_on_block_timing_warnings:
            raise AdmTimingValidationError(
                f"{adm_bwf_path}: ear reported audioBlockFormat timing problems: {timing_messages}"
            )
        sample_rate_hz = int(adm_reader.sampleRate)
        input_frames = int(len(adm_reader._bw64))  # Bw64AdmReader exposes no frame count
        for output_block in driver.render_input_file(adm_reader, speaker_layout, upmix_matrix):
            rendered_blocks.append(np.asarray(output_block, dtype=np.float64))

    frames_by_speakers = (
        np.concatenate(rendered_blocks, axis=0) if rendered_blocks else np.zeros((0, len(speaker_names)))
    )
    return AdmReferenceRenderResult(
        speaker_names=speaker_names,
        speaker_signals=frames_by_speakers.T.copy(),
        sample_rate_hz=sample_rate_hz,
        input_frames=input_frames,
        target_layout=config.target_layout,
    )


def loudspeaker_energy_shares(
    render_result: AdmReferenceRenderResult,
    start_s: float,
    end_s: float,
    config: AdmReferenceRenderConfig = AdmReferenceRenderConfig(),
) -> dict[str, float]:
    """Fraction of signal energy per (non-LFE) speaker over [start_s, end_s)."""
    start_frame = int(round(start_s * render_result.sample_rate_hz))
    end_frame = int(round(end_s * render_result.sample_rate_hz))
    if not 0 <= start_frame < end_frame <= render_result.speaker_signals.shape[1]:
        raise ValueError(f"window [{start_s}, {end_s}) s is outside the rendered signal")
    energies = {
        name: float(np.sum(render_result.speaker_signals[index, start_frame:end_frame] ** 2))
        for index, name in enumerate(render_result.speaker_names)
        if not name.startswith(config.low_frequency_effects_speaker_prefix)
    }
    total_energy = sum(energies.values())
    if total_energy <= 0.0:
        raise ValueError(f"no rendered energy in [{start_s}, {end_s}) s")
    return {name: energy / total_energy for name, energy in energies.items()}
