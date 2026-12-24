"""Offline multi-source LCMV extractor (Python/NumPy reference, R4).

Implements ``types.MultiSourceExtractor`` for one node's capture:

1. Full-band STFT at the capture rate (``stft_block_processing``), streamed in
   blocks so a 30-minute recording never materialises its spectrogram.
2. Per-source activity frames from the trajectories' activity intervals and a
   per-frame centroid-relative position (``activity_frames``, ``steering_vectors``).
3. Pass 1: per-target noise covariance over target-silent frames (``noise_covariance``).
4. Pass 2: per frame, LCMV with unit gain on the target and nulls on up to
   ``max_nulls`` other active sources (``lcmv_weights``), floor-limited Wiener
   post-filter (``postfilter``), synthesis; then the activity gate with fades.
5. Microphone-domain residual from the delivered stems (``mic_domain_residual``).

Every tier choice, dropped null and post-filter decision is written into the
``ExtractionReport``; nothing falls back silently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectExtractionConfig
from minimappr.object_render.activity_frames import (
    SourceActivityFrames,
    activity_gate_for_samples,
    frames_overlapping_sample_spans,
    source_activity_frames,
)
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.lcmv_weights import (
    TargetNullPlan,
    lcmv_weights_for_constraints,
    null_constraints_hold,
    plan_target_nulls,
)
from minimappr.object_render.mic_domain_residual import StemReprojectionInput, microphone_domain_residual
from minimappr.object_render.noise_covariance import (
    NoiseCovarianceAccumulator,
    NoiseCovarianceEstimate,
    resolve_noise_covariance,
)
from minimappr.object_render.postfilter import FloorLimitedWienerPostfilter, recursive_smoothing_coefficient
from minimappr.object_render.steering_vectors import (
    ArraySteeringGeometry,
    frame_center_times_ns,
    source_positions_at_times,
)
from minimappr.object_render.stft_block_processing import (
    StftFrameGrid,
    analyse_frame_block,
    iterate_frame_blocks,
    overlap_add_frame_block,
)
from minimappr.object_render.types import (
    ExtractedStem,
    ExtractionReport,
    ExtractionResult,
    SourceTrajectory,
    StemExtractionSummary,
)


@dataclass(frozen=True, slots=True, eq=False)
class _TargetState:
    index: int
    activity: SourceActivityFrames
    output_frames: NDArray[np.bool_]
    # The ``output_frames`` that reach a delivered sample: they cover a real clip sample the
    # activity gate lets through. Frames meeting the target only in the STFT padding do not.
    contributing_frames: NDArray[np.bool_]
    covariance: NoiseCovarianceEstimate
    null_plan: TargetNullPlan
    # Shaped as ``null_plan.nulled_frames``. Starts False and is set by the filter pass once a
    # frame's solved weights are seen to hold the null, so a frame it missed counts as not nulled.
    applied_null_frames: NDArray[np.bool_]
    postfilter: FloorLimitedWienerPostfilter

    def every_output_frame_nulled_source_indices(self) -> tuple[int, ...]:
        return self.null_plan.source_indices_nulled_in_all(self.contributing_frames, self.applied_null_frames)


@dataclass(frozen=True, slots=True, eq=False)
class ComponentExtraction:
    """Extraction result plus each target's filter applied to known mixture components.

    ``component_outputs[source_id][component_name]`` is that component passed
    through exactly the weights, post-filter gains and gate used for the stem
    (linear given those), so SIR is measured without a projection estimate.
    """

    result: ExtractionResult
    component_outputs: dict[str, dict[str, NDArray[np.float32]]]


class LcmvMultiSourceExtractor:
    def __init__(self, config: ObjectExtractionConfig, tuning: LcmvExtractorTuning | None = None) -> None:
        if config.max_nulls < 0:
            raise ValueError("max_nulls must be >= 0")
        self._config = config
        self._tuning = tuning or LcmvExtractorTuning()

    def extract(
        self,
        *,
        node_id: str,
        microphone_signals: NDArray[np.float32],
        sample_rate_hz: int,
        start_time_ns: int,
        microphone_positions_node_local_m: NDArray[np.float64],
        trajectories: tuple[SourceTrajectory, ...],
        must_null_source_ids: frozenset[str] = frozenset(),
    ) -> ExtractionResult:
        """``must_null_source_ids`` get the first nulls of every other source's stem, over the whole
        stem; ``every_output_frame_nulled_source_ids`` says for which of them that succeeded."""
        return self.extract_with_components(
            node_id=node_id,
            microphone_signals=microphone_signals,
            sample_rate_hz=sample_rate_hz,
            start_time_ns=start_time_ns,
            microphone_positions_node_local_m=microphone_positions_node_local_m,
            trajectories=trajectories,
            component_microphone_signals={},
            must_null_source_ids=must_null_source_ids,
        ).result

    def extract_with_components(
        self,
        *,
        node_id: str,
        microphone_signals: NDArray[np.float32],
        sample_rate_hz: int,
        start_time_ns: int,
        microphone_positions_node_local_m: NDArray[np.float64],
        trajectories: tuple[SourceTrajectory, ...],
        component_microphone_signals: Mapping[str, NDArray[np.floating]],
        must_null_source_ids: frozenset[str] = frozenset(),
    ) -> ComponentExtraction:
        signals = np.asarray(microphone_signals)
        geometry = ArraySteeringGeometry(
            microphone_positions_node_local_m,
            np.fft.rfftfreq(self._config.stft_size, d=1.0 / float(sample_rate_hz)),
            self._tuning.speed_of_sound_mps,
        )
        _validate_inputs(node_id, signals, geometry, trajectories, component_microphone_signals, must_null_source_ids)
        grid = StftFrameGrid(self._config.stft_size, self._config.stft_hop, int(signals.shape[1]))
        source_ids = tuple(trajectory.source_id for trajectory in trajectories)
        positions_per_frame = self._positions_per_frame(trajectories, grid, start_time_ns, sample_rate_hz)
        fade_samples = round(self._config.activity_fade_ms * sample_rate_hz / 1000.0)
        guard_samples = round(self._tuning.target_activity_guard_ms * sample_rate_hz / 1000.0)
        activities = [
            source_activity_frames(
                trajectory, grid, start_time_ns=start_time_ns, sample_rate_hz=sample_rate_hz, guard_samples=guard_samples
            )
            for trajectory in trajectories
        ]
        targets = self._prepare_targets(
            signals, grid, geometry, activities, positions_per_frame, source_ids, fade_samples, sample_rate_hz, must_null_source_ids
        )
        # Key "" is the capture itself; other keys are optional known components.
        inputs = {"": signals, **dict(component_microphone_signals)}
        stem_buffers = {name: np.zeros((len(targets), grid.sample_count), dtype=np.float32) for name in inputs}
        self._filter_pass(inputs, stem_buffers, grid, geometry, targets, positions_per_frame)
        self._apply_activity_gates(stem_buffers, targets, grid, fade_samples)
        stems = tuple(
            self._stem(trajectories[target.index], stem_buffers[""][slot], node_id, sample_rate_hz, start_time_ns, target, source_ids)
            for slot, target in enumerate(targets)
        )
        residual = microphone_domain_residual(
            signals,
            [StemReprojectionInput(stem.samples, positions_per_frame[target.index]) for stem, target in zip(stems, targets)],
            grid,
            geometry,
            self._tuning.frames_per_block,
        )
        report = ExtractionReport(
            node_id=node_id,
            sample_rate_hz=int(sample_rate_hz),
            stft_size=grid.stft_size,
            stft_hop=grid.stft_hop,
            stems=tuple(self._summary(target, source_ids) for target in targets),
            residual_bed_mic_domain=True,
            notes=self._report_notes(len(targets)),
        )
        component_outputs = {
            source_ids[target.index]: {name: stem_buffers[name][slot] for name in component_microphone_signals}
            for slot, target in enumerate(targets)
        }
        return ComponentExtraction(ExtractionResult(stems, residual, report), component_outputs)

    def _positions_per_frame(self, trajectories, grid, start_time_ns, sample_rate_hz) -> NDArray[np.float64]:
        frame_times_ns = frame_center_times_ns(
            grid.frame_center_samples(np.arange(grid.frame_count)), start_time_ns, sample_rate_hz
        )
        if not trajectories:
            return np.zeros((0, grid.frame_count, 3))
        return np.stack([source_positions_at_times(trajectory, frame_times_ns) for trajectory in trajectories])

    def _prepare_targets(
        self, signals, grid, geometry, activities, positions_per_frame, source_ids, fade_samples, sample_rate_hz, must_null_source_ids
    ) -> list[_TargetState]:
        faded_spans = [activity.sample_spans + np.array([-fade_samples, fade_samples]) for activity in activities]
        output_frames = [frames_overlapping_sample_spans(grid, spans) for spans in faded_spans]
        contributing_frames = [
            frames_overlapping_sample_spans(grid, np.clip(spans, 0, grid.sample_count)) for spans in faded_spans
        ]
        max_nulls = self._config.max_nulls
        if must_null_source_ids:
            # M capsules satisfy at most M constraints, one of them the target's. One null too many
            # breaks all of them, so ordinary sources must not push the count over.
            max_nulls = min(max_nulls, geometry.channel_count - 1)
        accumulators = [NoiseCovarianceAccumulator(grid.bin_count, geometry.channel_count) for _ in activities]
        for first_frame, block_frame_count in iterate_frame_blocks(grid, self._tuning.frames_per_block):
            frames = slice(first_frame, first_frame + block_frame_count)
            spectra = analyse_frame_block(signals, grid, first_frame, block_frame_count)
            for accumulator, activity in zip(accumulators, activities):
                accumulator.add_frames(spectra, activity.silent_for_covariance[frames])
        active_matrix = (
            np.stack([activity.active for activity in activities]) if activities else np.zeros((0, grid.frame_count), bool)
        )
        smoothing = recursive_smoothing_coefficient(
            self._tuning.postfilter_power_smoothing_ms, grid.stft_hop, sample_rate_hz
        )
        targets: list[_TargetState] = []
        for index, (activity, accumulator) in enumerate(zip(activities, accumulators)):
            covariance = resolve_noise_covariance(
                accumulator,
                channel_count=geometry.channel_count,
                bin_count=grid.bin_count,
                min_target_silent_frames=self._tuning.min_target_silent_frames,
                diagonal_loading_trace_relative=self._config.effective_diagonal_loading_trace_relative,
                leak_robust_enabled=self._config.leak_robust_enabled,
            )
            null_plan = plan_target_nulls(
                target_index=index,
                source_ids=source_ids,
                active_frames=active_matrix,
                output_frames=output_frames[index],
                positions_per_frame=positions_per_frame,
                max_nulls=max_nulls,
                min_null_angular_separation_deg=self._tuning.min_null_angular_separation_deg,
                must_null_source_ids=must_null_source_ids,
                min_must_null_angular_separation_deg=self._tuning.min_must_null_angular_separation_deg,
            )
            postfilter = FloorLimitedWienerPostfilter(
                noise_covariance=covariance.covariance,
                floor_db=self._config.postfilter_floor_db,
                smoothing_coefficient=smoothing,
            )
            targets.append(
                _TargetState(
                    index=index,
                    activity=activity,
                    output_frames=output_frames[index],
                    contributing_frames=contributing_frames[index],
                    covariance=covariance,
                    null_plan=null_plan,
                    applied_null_frames=np.zeros_like(null_plan.nulled_frames),
                    postfilter=postfilter,
                )
            )
        return targets

    def _filter_pass(self, inputs, stem_buffers, grid, geometry, targets, positions_per_frame) -> None:
        null_enabled_bins = geometry.frequencies_hz >= self._tuning.explicit_null_min_frequency_hz
        for first_frame, block_frame_count in iterate_frame_blocks(grid, self._tuning.frames_per_block):
            frames = slice(first_frame, first_frame + block_frame_count)
            if not any(target.output_frames[frames].any() for target in targets):
                continue
            spectra_by_input = {
                name: analyse_frame_block(signals, grid, first_frame, block_frame_count) for name, signals in inputs.items()
            }
            for slot, target in enumerate(targets):
                output_mask = target.output_frames[frames]
                if not output_mask.any():
                    continue
                weights = self._block_weights(target, frames, output_mask, geometry, positions_per_frame, null_enabled_bins)
                beamformed = np.einsum("tfm,mtf->tf", np.conj(weights), spectra_by_input[""], optimize=True)
                gains = target.postfilter.gains(beamformed, weights, target.activity.active[frames])
                gains[~output_mask] = 0.0
                for name, spectra in spectra_by_input.items():
                    output = beamformed if name == "" else np.einsum("tfm,mtf->tf", np.conj(weights), spectra, optimize=True)
                    overlap_add_frame_block(
                        (output * gains)[None, :, :], grid, first_frame, stem_buffers[name][slot : slot + 1]
                    )

    def _block_weights(self, target, frames, output_mask, geometry, positions_per_frame, null_enabled_bins):
        """Weights (frames, bins, M) for one block; zero outside ``output_mask``. Records in
        ``target.applied_null_frames`` which planned nulls these weights hold.

        Frames sharing an identical constraint set (static sources) are solved once.
        """
        block_frame_count = output_mask.size
        weights = np.zeros((block_frame_count, geometry.frequencies_hz.size, geometry.channel_count), dtype=np.complex128)
        nulled = target.null_plan.nulled_frames[frames]
        ranked = np.asarray(target.null_plan.ranked_interferer_indices, dtype=np.int64)
        target_positions = positions_per_frame[target.index, frames]
        interferer_positions = positions_per_frame[ranked][:, frames] if ranked.size else np.zeros((0, block_frame_count, 3))
        descriptor = np.concatenate(
            [target_positions, nulled.astype(np.float64)]
            + [interferer_positions[column] * nulled[:, column : column + 1] for column in range(ranked.size)],
            axis=1,
        )
        frame_offsets = np.flatnonzero(output_mask)
        unique_descriptors, first_offsets, inverse = np.unique(
            descriptor[frame_offsets], axis=0, return_index=True, return_inverse=True
        )
        inverse = np.asarray(inverse).reshape(-1)
        group_weights = np.zeros((unique_descriptors.shape[0],) + weights.shape[1:], dtype=np.complex128)
        group_applied_nulls = np.zeros((unique_descriptors.shape[0], ranked.size), dtype=bool)
        group_frames = frame_offsets[first_offsets]
        null_counts = nulled[group_frames].sum(axis=1)
        for null_count in np.unique(null_counts):
            groups = np.flatnonzero(null_counts == null_count)
            constraint_positions = [target_positions[group_frames[groups]]]
            null_columns = [np.flatnonzero(nulled[frame]) for frame in group_frames[groups]]
            for constraint in range(int(null_count)):
                constraint_positions.append(
                    np.stack([interferer_positions[columns[constraint], frame] for columns, frame in zip(null_columns, group_frames[groups])])
                )
            steering = np.stack([geometry.steering(positions) for positions in constraint_positions], axis=-1)
            group_weights[groups] = lcmv_weights_for_constraints(
                target.covariance.loaded_inverse, steering, null_enabled_bins
            )
            if null_count > 0:
                group_applied_nulls[groups[:, None], np.stack(null_columns)] = null_constraints_hold(
                    group_weights[groups], steering, null_enabled_bins, self._tuning.applied_null_max_response_db
                )
        weights[frame_offsets] = group_weights[inverse]
        target.applied_null_frames[frames.start + frame_offsets] = group_applied_nulls[inverse]
        return weights

    def _apply_activity_gates(self, stem_buffers, targets, grid, fade_samples) -> None:
        gate_block_samples = self._tuning.frames_per_block * grid.stft_hop
        for slot, target in enumerate(targets):
            for block_start in range(0, grid.sample_count, gate_block_samples):
                block_length = min(gate_block_samples, grid.sample_count - block_start)
                gate = activity_gate_for_samples(target.activity.sample_spans, block_start, block_length, fade_samples)
                for buffer in stem_buffers.values():
                    buffer[slot, block_start : block_start + block_length] *= gate.astype(np.float32)

    def _stem(self, trajectory, samples, node_id, sample_rate_hz, start_time_ns, target, source_ids) -> ExtractedStem:
        return ExtractedStem(
            source_id=trajectory.source_id,
            track_id=trajectory.track_id,
            node_id=node_id,
            samples=samples,
            sample_rate_hz=int(sample_rate_hz),
            start_time_ns=int(start_time_ns),
            covariance_tier=target.covariance.tier,
            nulled_source_ids=tuple(source_ids[index] for index in target.null_plan.nulled_source_indices()),
            dropped_nulls=target.null_plan.dropped_nulls,
            gain_notes=self._gain_notes(target),
            every_output_frame_nulled_source_ids=_every_output_frame_nulled_source_ids(target, source_ids),
        )

    def _gain_notes(self, target: _TargetState) -> tuple[str, ...]:
        return target.covariance.notes + (target.postfilter.summary_note(),)

    def _summary(self, target: _TargetState, source_ids) -> StemExtractionSummary:
        return StemExtractionSummary(
            source_id=source_ids[target.index],
            covariance_tier=target.covariance.tier,
            target_silent_frame_count=target.covariance.target_silent_frame_count,
            target_active_frame_count=int(np.count_nonzero(target.activity.active)),
            diagonal_loading_trace_relative=target.covariance.diagonal_loading_trace_relative,
            nulled_source_ids=tuple(source_ids[index] for index in target.null_plan.nulled_source_indices()),
            dropped_nulls=target.null_plan.dropped_nulls,
            gain_notes=self._gain_notes(target),
            every_output_frame_nulled_source_ids=_every_output_frame_nulled_source_ids(target, source_ids),
            contributing_output_frame_count=int(np.count_nonzero(target.contributing_frames)),
        )

    def _report_notes(self, source_count: int) -> tuple[str, ...]:
        if source_count == 0:
            return ("no sources: residual equals the input",)
        return (
            f"explicit nulls only at >= {self._tuning.explicit_null_min_frequency_hz:.0f} Hz "
            "(distortionless-only below)",
            f"target-silent covariance excludes +/-{self._tuning.target_activity_guard_ms:.0f} ms around target activity",
            "residual re-projects the delivered (post-filtered, gated) stems",
        )


def _every_output_frame_nulled_source_ids(target: _TargetState, source_ids: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(source_ids[index] for index in target.every_output_frame_nulled_source_indices())


def _validate_inputs(node_id, signals, geometry, trajectories, components, must_null_source_ids) -> None:
    if signals.ndim != 2 or signals.shape[0] != geometry.channel_count:
        raise ValueError(f"microphone_signals must be ({geometry.channel_count}, samples), got {signals.shape}")
    source_ids = [trajectory.source_id for trajectory in trajectories]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError(f"duplicate source ids in trajectories: {source_ids}")
    foreign = [trajectory.source_id for trajectory in trajectories if trajectory.node_id != node_id]
    if foreign:
        raise ValueError(f"trajectories {foreign} are not in node {node_id!r}'s local frame")
    unknown = sorted(must_null_source_ids - set(source_ids))
    if unknown:
        raise ValueError(f"must_null_source_ids {unknown} have no trajectory")
    for name, component in components.items():
        if name == "" or np.shape(component) != signals.shape:
            raise ValueError(f"component {name!r} must be non-empty-named with shape {signals.shape}")


def scoreboard_separator(mixture: np.ndarray, ground_truth) -> dict[str, np.ndarray]:
    """Separation-scoreboard entry point (``lcmv_multi_source_extractor``, M5 registry):
    ``SceneSeparator(mixture, SeparationSceneGroundTruth) -> {source_id: estimate}`` using the
    ground-truth trajectories and the default ``ObjectExtractionConfig``. The adapter is imported
    lazily so the production extractor never depends on ``minimappr.sim``-shaped inputs."""
    from minimappr.object_render.separation_scoreboard_adapter import lcmv_scoreboard_separation

    return lcmv_scoreboard_separation(mixture, ground_truth)
