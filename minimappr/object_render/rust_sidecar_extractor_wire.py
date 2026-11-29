"""Wire format between the Python client and the Rust sidecar LCMV extractor.

The client owns ``SourceTrajectory`` handling (ns -> sample span rounding,
per-frame position interpolation; both cheap and already exercised by the
Python reference) and sends sample spans plus per-frame centroid-relative
positions. Everything from the STFT onwards runs in Rust
(``minimappr-core/src/object_render``). The sidecar answers with a numeric
report; this module turns it back into the same ``ExtractionReport`` notes
the Python extractor writes, so manifests do not depend on the backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectExtractionConfig
from minimappr.object_render.activity_frames import activity_intervals_in_samples
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.steering_vectors import frame_center_times_ns, source_positions_at_times
from minimappr.object_render.stft_block_processing import StftFrameGrid
from minimappr.object_render.types import (
    CovarianceTier,
    DroppedNull,
    DroppedNullReason,
    ExtractionReport,
    SourceTrajectory,
    StemExtractionSummary,
)

# Sidecar wire values of ``PostfilterDisabledReason`` -> Python summary wording.
_POSTFILTER_DISABLED_WORDING = {
    "no_target_silent_noise_estimate": "no target-silent noise estimate",
    "floor_zero_decibels": "floor 0 dB",
}


def object_extraction_parameters(config: ObjectExtractionConfig, tuning: LcmvExtractorTuning) -> dict[str, Any]:
    """``ObjectExtractionParameters`` JSON (Rust ``extraction_types.rs``)."""
    return {
        "stft_size": int(config.stft_size),
        "stft_hop": int(config.stft_hop),
        "diagonal_loading_trace_relative": float(config.effective_diagonal_loading_trace_relative),
        "leak_robust_enabled": bool(config.leak_robust_enabled),
        "max_nulls": int(config.max_nulls),
        "postfilter_floor_db": float(config.postfilter_floor_db),
        "activity_fade_ms": float(config.activity_fade_ms),
        "frames_per_block": int(tuning.frames_per_block),
        "min_target_silent_frames": int(tuning.min_target_silent_frames),
        "target_activity_guard_ms": float(tuning.target_activity_guard_ms),
        "min_null_angular_separation_deg": float(tuning.min_null_angular_separation_deg),
        "explicit_null_min_frequency_hz": float(tuning.explicit_null_min_frequency_hz),
        "postfilter_power_smoothing_ms": float(tuning.postfilter_power_smoothing_ms),
        "speed_of_sound_mps": float(tuning.speed_of_sound_mps),
    }


def source_sample_spans(trajectory: SourceTrajectory, start_time_ns: int, sample_rate_hz: int) -> list[list[int]]:
    return activity_intervals_in_samples(trajectory, start_time_ns, sample_rate_hz).tolist()


def source_positions_per_frame(
    trajectories: Sequence[SourceTrajectory], grid: StftFrameGrid, start_time_ns: int, sample_rate_hz: int
) -> NDArray[np.float64]:
    """(S, frames, 3) centroid-relative positions at frame centres (as the Python extractor)."""
    frame_times_ns = frame_center_times_ns(grid.frame_center_samples(np.arange(grid.frame_count)), start_time_ns, sample_rate_hz)
    if not trajectories:
        return np.zeros((0, grid.frame_count, 3))
    return np.stack([source_positions_at_times(trajectory, frame_times_ns) for trajectory in trajectories])


def _covariance_notes(stem: Mapping[str, Any], min_target_silent_frames: int) -> tuple[str, ...]:
    if stem["covariance_tier"] == CovarianceTier.SPATIALLY_WHITE.value:
        return (
            f"spatially_white: {stem['target_silent_frame_count']} target-silent frames < required "
            f"{min_target_silent_frames}; identity covariance, explicit nulls only, post-filter off",
        )
    if stem["zero_energy_bin_count"] > 0:
        return (f"{stem['zero_energy_bin_count']} bins had zero-energy target-silent frames; identity used there",)
    return ()


def _postfilter_note(stem: Mapping[str, Any]) -> str:
    disabled = stem["postfilter_disabled_reason"]
    if disabled is not None:
        return f"post-filter disabled ({_POSTFILTER_DISABLED_WORDING[disabled]})"
    evaluated = stem["postfilter_evaluated_cell_count"]
    share = stem["postfilter_floor_limited_cell_count"] / evaluated if evaluated else 0.0
    floor_db = 20.0 * math.log10(stem["postfilter_floor_gain"])
    return f"post-filter floor {floor_db:.1f} dB hit in {100.0 * share:.1f}% of target-active cells"


def stem_gain_notes(stem: Mapping[str, Any], tuning: LcmvExtractorTuning) -> tuple[str, ...]:
    return _covariance_notes(stem, tuning.min_target_silent_frames) + (_postfilter_note(stem),)


def dropped_nulls_from_wire(stem: Mapping[str, Any], source_ids: Sequence[str]) -> tuple[DroppedNull, ...]:
    return tuple(
        DroppedNull(
            interferer_source_id=source_ids[int(entry["interferer_index"])],
            reason=DroppedNullReason(entry["reason"]),
            angular_separation_deg=float(entry["angular_separation_deg"]),
            affected_frame_count=int(entry["affected_frame_count"]),
        )
        for entry in stem["dropped_nulls"]
    )


def stem_summary_from_wire(
    stem: Mapping[str, Any], source_ids: Sequence[str], tuning: LcmvExtractorTuning
) -> StemExtractionSummary:
    return StemExtractionSummary(
        source_id=str(stem["source_id"]),
        covariance_tier=CovarianceTier(stem["covariance_tier"]),
        target_silent_frame_count=int(stem["target_silent_frame_count"]),
        target_active_frame_count=int(stem["target_active_frame_count"]),
        diagonal_loading_trace_relative=float(stem["diagonal_loading_trace_relative"]),
        nulled_source_ids=tuple(source_ids[int(index)] for index in stem["nulled_source_indices"]),
        dropped_nulls=dropped_nulls_from_wire(stem, source_ids),
        gain_notes=stem_gain_notes(stem, tuning),
    )


def extractor_report_notes(source_count: int, tuning: LcmvExtractorTuning) -> tuple[str, ...]:
    """Same wording as ``LcmvMultiSourceExtractor._report_notes`` (pinned by the parity test)."""
    if source_count == 0:
        return ("no sources: residual equals the input",)
    return (
        f"explicit nulls only at >= {tuning.explicit_null_min_frequency_hz:.0f} Hz (distortionless-only below)",
        f"target-silent covariance excludes +/-{tuning.target_activity_guard_ms:.0f} ms around target activity",
        "residual re-projects the delivered (post-filtered, gated) stems",
    )


def extraction_report_from_wire(
    report: Mapping[str, Any], node_id: str, source_ids: Sequence[str], tuning: LcmvExtractorTuning
) -> ExtractionReport:
    return ExtractionReport(
        node_id=node_id,
        sample_rate_hz=int(report["sample_rate_hz"]),
        stft_size=int(report["stft_size"]),
        stft_hop=int(report["stft_hop"]),
        stems=tuple(stem_summary_from_wire(stem, source_ids, tuning) for stem in report["stems"]),
        residual_bed_mic_domain=True,
        notes=extractor_report_notes(len(source_ids), tuning),
    )
