"""Single-node object render: every source -> its own stem, plus a residual AmbiX bed.

Replaces the old one-slot path (per-track MVDR + bed-domain subtraction of a
single selected object). For one node's capture:

1. ``LcmvMultiSourceExtractor`` (R4) extracts one stem per trajectory (no
   selection: all stems are kept) and the microphone-domain residual
   ``x_res = x - sum_k d_k * s_k``.
2. The residual is A-to-B'd (R2 ``atob_foa``, AmbiX ACN/SN3D, listener frame
   == node-local frame for a single-node render) into the bed. With zero
   sources the residual is the capture itself, so the bed equals the plain
   A-to-B bed.
3. Each trajectory is resampled onto direction blocks (R5) with the extractor's
   activity fade, so the object position metadata and the stem's gate share one
   fade constant. Provenance counts per stem are kept for the manifest.

Pure and synchronous (NumPy); callers run it in an executor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectExtractionConfig
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.listener_frame_trajectory_resampling import (
    ResampledSourceTrajectory,
    resample_trajectory_to_block_times,
)
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.types import (
    ExtractedStem,
    ExtractionReport,
    MultiSourceExtractor,
    SourceTrajectory,
)
from minimappr.spatial_audio.linear_atob import atob_foa

NANOSECONDS_PER_SECOND = 1_000_000_000

# (residual_microphone_signals, sample_rate_hz, microphone_positions_m) -> (4, n) AmbiX bed.
ResidualBedEncoder = Callable[[NDArray[np.float32], int, NDArray[np.float64]], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class SingleNodeObjectRenderSettings:
    """Module-local render constants (not operator settings).

    - ``direction_block_samples``: spacing (capture-rate samples) of the
      per-object direction blocks. 512 samples = 10.7 ms at 48 kHz, the IAMF
      frame size the rest of the render uses (``render_types.SUBTRACT_BLOCK``).
    - ``bed_atob_block_size``: FFT size of the residual A-to-B; the same default
      as ``atob_foa`` so the zero-object bed equals the plain A-to-B bed.
    """

    direction_block_samples: int = 512
    bed_atob_block_size: int = 4096

    def __post_init__(self) -> None:
        if self.direction_block_samples <= 0:
            raise ValueError("direction_block_samples must be > 0")
        if self.bed_atob_block_size <= 0 or self.bed_atob_block_size & (self.bed_atob_block_size - 1):
            raise ValueError("bed_atob_block_size must be a positive power of two")


DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS = SingleNodeObjectRenderSettings()


@dataclass(frozen=True, slots=True, eq=False)
class RenderedSourceObject:
    """One source's delivered stem, its node-local trajectory and per-block directions."""

    stem: ExtractedStem
    trajectory: SourceTrajectory
    block_directions: ResampledSourceTrajectory

    @property
    def source_id(self) -> str:
        return self.stem.source_id

    def manifest_entry(self) -> dict[str, Any]:
        """Per-stem facts R12's session manifest records (tier, nulls, provenance)."""
        return {
            "source_id": self.stem.source_id,
            "track_id": self.stem.track_id,
            "node_id": self.stem.node_id,
            "label": self.trajectory.label,
            "label_category": self.trajectory.label_category,
            "trajectory_origin": self.trajectory.origin.value,
            "covariance_tier": self.stem.covariance_tier.value,
            "nulled_source_ids": list(self.stem.nulled_source_ids),
            "dropped_nulls": [
                {
                    "interferer_source_id": dropped.interferer_source_id,
                    "reason": dropped.reason.value,
                    "angular_separation_deg": dropped.angular_separation_deg,
                    "affected_frame_count": dropped.affected_frame_count,
                }
                for dropped in self.stem.dropped_nulls
            ],
            "gain_notes": list(self.stem.gain_notes),
            "direction_provenance_counts": self.block_directions.provenance_counts(),
            "distance_observed": bool(np.all(self.block_directions.distance_observed)),
        }


@dataclass(frozen=True, slots=True, eq=False)
class SingleNodeObjectRender:
    """Everything the single-node render produced, at the capture rate."""

    node_id: str
    sample_rate_hz: int
    start_time_ns: int
    objects: tuple[RenderedSourceObject, ...]
    residual_microphone_signals: NDArray[np.float32]
    residual_bed_ambix: NDArray[np.float32]
    extraction_report: ExtractionReport
    microphone_geometry_source: str

    def manifest_payload(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "sample_rate_hz": self.sample_rate_hz,
            "start_time_ns": self.start_time_ns,
            "microphone_geometry_source": self.microphone_geometry_source,
            "stft_size": self.extraction_report.stft_size,
            "stft_hop": self.extraction_report.stft_hop,
            "residual_bed_mic_domain": self.extraction_report.residual_bed_mic_domain,
            "extraction_notes": list(self.extraction_report.notes),
            "objects": [rendered.manifest_entry() for rendered in self.objects],
        }


def direction_block_times_ns(
    sample_count: int, sample_rate_hz: int, start_time_ns: int, block_samples: int
) -> NDArray[np.int64]:
    """Centre time of each ``block_samples`` block covering ``sample_count`` samples."""
    block_count = max(1, -(-int(sample_count) // int(block_samples)))
    centre_samples = np.arange(block_count, dtype=np.float64) * block_samples + 0.5 * block_samples
    return (int(start_time_ns) + np.round(centre_samples * NANOSECONDS_PER_SECOND / sample_rate_hz)).astype(np.int64)


def render_single_node_objects(
    *,
    node_id: str,
    microphone_signals: NDArray[np.floating],
    sample_rate_hz: int,
    start_time_ns: int,
    microphone_positions_node_local_m: NDArray[np.float64],
    microphone_geometry_source: str,
    trajectories: tuple[SourceTrajectory, ...],
    extraction_config: ObjectExtractionConfig,
    settings: SingleNodeObjectRenderSettings = DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS,
    extractor: MultiSourceExtractor | None = None,
    extractor_tuning: LcmvExtractorTuning | None = None,
    residual_bed_encoder: ResidualBedEncoder | None = None,
) -> SingleNodeObjectRender:
    """Extract all stems, A-to-B the microphone-domain residual, resample trajectories.

    ``residual_bed_encoder`` replaces the whole-signal ``atob_foa`` call (R13 passes a
    chunked, memmap-backed equivalent so long sessions stay memory-bounded).
    """
    signals = np.asarray(microphone_signals, dtype=np.float32)
    positions = np.asarray(microphone_positions_node_local_m, dtype=np.float64)
    resolved_extractor = extractor or LcmvMultiSourceExtractor(extraction_config, extractor_tuning)
    extraction = resolved_extractor.extract(
        node_id=node_id,
        microphone_signals=signals,
        sample_rate_hz=int(sample_rate_hz),
        start_time_ns=int(start_time_ns),
        microphone_positions_node_local_m=positions,
        trajectories=tuple(trajectories),
    )
    if residual_bed_encoder is None:
        residual_bed = atob_foa(
            extraction.residual_microphone_signals,
            int(sample_rate_hz),
            block_size=settings.bed_atob_block_size,
            mic_positions_m=positions,
        )
    else:
        residual_bed = residual_bed_encoder(extraction.residual_microphone_signals, int(sample_rate_hz), positions)
    block_times = direction_block_times_ns(
        signals.shape[1], int(sample_rate_hz), int(start_time_ns), settings.direction_block_samples
    )
    trajectory_by_source = {trajectory.source_id: trajectory for trajectory in trajectories}
    objects = tuple(
        RenderedSourceObject(
            stem=stem,
            trajectory=trajectory_by_source[stem.source_id],
            block_directions=resample_trajectory_to_block_times(
                trajectory_by_source[stem.source_id],
                block_times,
                activity_fade_ms=extraction_config.activity_fade_ms,
            ),
        )
        for stem in extraction.stems
    )
    return SingleNodeObjectRender(
        node_id=node_id,
        sample_rate_hz=int(sample_rate_hz),
        start_time_ns=int(start_time_ns),
        objects=objects,
        residual_microphone_signals=extraction.residual_microphone_signals,
        residual_bed_ambix=residual_bed,
        extraction_report=extraction.report,
        microphone_geometry_source=microphone_geometry_source,
    )
