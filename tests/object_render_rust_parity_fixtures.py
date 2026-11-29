"""Python-reference goldens for the Rust object_render port (R16).

``build_parity_fixtures()`` runs the Python reference (``minimappr/object_render``)
on small deterministic inputs and returns the goldens the Rust tests
(``minimappr-core/src/object_render/parity_tests.rs``) compare against.
``tests/test_object_render_rust_parity.py`` regenerates them and asserts the
checked-in files still match, so the goldens cannot drift from Python.

Regenerate after an intentional reference change::

    PYTHONPATH=$PWD python -m tests.object_render_rust_parity_fixtures

Files (``tests/fixtures/object_render_parity/``):
* ``per_bin_goldens.json``: steering, loading/inverse, LCMV weights, post-filter
  gains, WOLA analysis/synthesis, activity frames/gate, null planning.
* ``two_source_scene.json`` + ``two_source_scene_*.f32le``: the full extractor on a
  two-source scene (inputs exactly as the sidecar client sends them, plus the
  Python stems, residual and report in the sidecar's report schema).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.object_render.activity_frames import activity_gate_for_samples, frames_overlapping_sample_spans
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning, default_object_extraction_config
from minimappr.object_render.lcmv_weights import lcmv_weights_for_constraints, plan_target_nulls
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.noise_covariance import apply_trace_relative_loading
from minimappr.object_render.postfilter import FloorLimitedWienerPostfilter
from minimappr.object_render.rust_sidecar_extractor_wire import (
    object_extraction_parameters,
    source_positions_per_frame,
    source_sample_spans,
)
from minimappr.object_render.steering_vectors import centroid_relative_microphone_positions, near_field_steering_vectors
from minimappr.object_render.stft_block_processing import (
    StftFrameGrid,
    analyse_frame_block,
    iterate_frame_blocks,
    overlap_add_frame_block,
)
from minimappr.object_render.types import (
    ActivityInterval,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.spatial_audio.ambisonic_convention import unit_direction_from_azimuth_elevation
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M, SPEED_OF_SOUND_MPS

FIXTURE_DIRECTORY = Path(__file__).resolve().parent / "fixtures" / "object_render_parity"
PER_BIN_GOLDENS_FILE = "per_bin_goldens.json"
SCENE_METADATA_FILE = "two_source_scene.json"
SCENE_INPUT_FILE = "two_source_scene_input.f32le"
SCENE_STEMS_FILE = "two_source_scene_stems.f32le"
SCENE_RESIDUAL_FILE = "two_source_scene_residual.f32le"

SCENE_SAMPLE_RATE_HZ = 16_000
SCENE_DURATION_S = 0.6
SCENE_NODE_ID = "node-parity"
SCENE_START_TIME_NS = 1_700_000_000_000_000_000
SCENE_STFT_SIZE = 256
SCENE_STFT_HOP = 64
# Small blocks so the scene spans several blocks (post-filter state carry, block skipping).
SCENE_FRAMES_PER_BLOCK = 40
NANOSECONDS_PER_SECOND = 1_000_000_000


def _complex(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.complex128)
    return {"shape": list(array.shape), "re": array.real.ravel().tolist(), "im": array.imag.ravel().tolist()}


def _real(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {"shape": list(array.shape), "values": array.ravel().tolist()}


def _random_complex(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _steering_golden(centred: np.ndarray) -> dict[str, Any]:
    positions = np.array([[0.3, 0.1, -0.05], [3.0 * np.cos(0.4), 3.0 * np.sin(0.4), 0.5], [-20.0, 45.0, 3.0]])
    frequencies = np.fft.rfftfreq(64, d=1.0 / 48_000.0)
    steering = near_field_steering_vectors(positions, frequencies, centred, SPEED_OF_SOUND_MPS)
    return {
        "centred_microphone_positions_m": _real(centred),
        "source_positions_m": _real(positions),
        "frequencies_hz": _real(frequencies),
        "speed_of_sound_mps": SPEED_OF_SOUND_MPS,
        "steering": _complex(steering),
    }


def _covariance_and_weights_golden(rng: np.random.Generator, centred: np.ndarray) -> dict[str, Any]:
    frequencies = np.array([100.0, 250.0, 1000.0, 4000.0, 12000.0])
    snapshots = _random_complex(rng, (frequencies.size, 4, 40))
    covariance = snapshots @ np.conj(np.swapaxes(snapshots, -1, -2)) / snapshots.shape[-1]
    loading = 1e-3
    loaded = apply_trace_relative_loading(covariance, loading)
    loaded_inverse = np.linalg.inv(loaded)
    positions = np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.2], [-1.0, -2.0, 0.5]])
    steering = near_field_steering_vectors(positions, frequencies, centred, SPEED_OF_SOUND_MPS)
    constraint_steering = np.moveaxis(steering, 0, -1)[None, ...]  # (1, F, M, K)
    null_enabled_bins = frequencies >= 300.0
    weights_with_nulls = lcmv_weights_for_constraints(loaded_inverse, constraint_steering, null_enabled_bins)[0]
    weights_mvdr = lcmv_weights_for_constraints(loaded_inverse, constraint_steering[..., :1], null_enabled_bins)[0]
    return {
        "covariance": _complex(covariance),
        "loading": loading,
        "loaded": _complex(loaded),
        "loaded_inverse": _complex(loaded_inverse),
        "constraint_steering": _complex(constraint_steering[0]),
        "null_enabled_bins": null_enabled_bins.tolist(),
        "weights_with_nulls": _complex(weights_with_nulls),
        "weights_mvdr": _complex(weights_mvdr),
    }


def _postfilter_golden(rng: np.random.Generator) -> dict[str, Any]:
    frames, bins, channels = 12, 5, 4
    snapshots = _random_complex(rng, (bins, channels, 30))
    noise_covariance = 0.05 * snapshots @ np.conj(np.swapaxes(snapshots, -1, -2)) / snapshots.shape[-1]
    beamformed = _random_complex(rng, (frames, bins))
    weights = 0.5 * _random_complex(rng, (frames, bins, channels))
    counted = rng.random(frames) < 0.7
    split = 7
    postfilter = FloorLimitedWienerPostfilter(noise_covariance=noise_covariance, floor_db=-15.0, smoothing_coefficient=0.6)
    gains = np.concatenate(
        [
            postfilter.gains(beamformed[:split], weights[:split], counted[:split]),
            postfilter.gains(beamformed[split:], weights[split:], counted[split:]),
        ]
    )
    return {
        "noise_covariance": _complex(noise_covariance),
        "beamformed": _complex(beamformed),
        "weights": _complex(weights),
        "counted_frames": counted.tolist(),
        "floor_db": -15.0,
        "smoothing_coefficient": 0.6,
        "split_frame": split,
        "gains": _real(gains),
        "floor_limited_cell_count": postfilter.floor_limited_cell_count,
        "evaluated_cell_count": postfilter.evaluated_cell_count,
    }


def _wola_golden(rng: np.random.Generator) -> dict[str, Any]:
    grid = StftFrameGrid(32, 8, 300)
    signals = rng.standard_normal((2, grid.sample_count)).astype(np.float32)
    analysed = analyse_frame_block(signals, grid, 3, 10)
    spectra = analyse_frame_block(signals, grid, 0, grid.frame_count)
    bin_gains = np.exp(1j * np.linspace(0.0, 2.0, grid.bin_count)) * np.linspace(1.0, 0.2, grid.bin_count)
    synthesised = np.zeros((2, grid.sample_count), dtype=np.float32)
    for first_frame, count in iterate_frame_blocks(grid, 7):
        overlap_add_frame_block(spectra[:, first_frame : first_frame + count] * bin_gains, grid, first_frame, synthesised)
    return {
        "stft_size": grid.stft_size,
        "stft_hop": grid.stft_hop,
        "signals": _real(signals),
        "analysis_first_frame": 3,
        "analysis_frame_count": 10,
        "analysed": _complex(analysed),
        "synthesis_bin_gains": _complex(bin_gains),
        "synthesis_frames_per_block": 7,
        "synthesised": _real(synthesised),
    }


def _activity_golden() -> dict[str, Any]:
    grid = StftFrameGrid(32, 8, 300)
    spans = np.array([[-5, 40], [100, 101], [250, 400]], dtype=np.int64)
    return {
        "stft_size": grid.stft_size,
        "stft_hop": grid.stft_hop,
        "sample_count": grid.sample_count,
        "sample_spans": spans.tolist(),
        "frames": frames_overlapping_sample_spans(grid, spans).tolist(),
        "gate_fade_samples": 6,
        "gate": _real(activity_gate_for_samples(spans, 0, grid.sample_count, 6)),
    }


def _null_plan_golden(rng: np.random.Generator) -> dict[str, Any]:
    source_ids = ("tgt", "zeta", "alpha", "near")
    frames = 20
    active = rng.random((len(source_ids), frames)) < 0.6
    active[0, :] = True
    output = np.ones(frames, dtype=bool)
    output[:2] = False
    positions = np.zeros((len(source_ids), frames, 3))
    positions[0] = [3.0, 0.0, 0.0]
    positions[1] = [0.0, 3.0, 0.0]
    positions[2] = [-3.0, 0.5, 0.0]
    positions[3] = [3.0, 0.1, 0.0]  # ~1.9 deg from the target: too close
    plan = plan_target_nulls(
        target_index=0,
        source_ids=source_ids,
        active_frames=active,
        output_frames=output,
        positions_per_frame=positions,
        max_nulls=1,
        min_null_angular_separation_deg=5.0,
    )
    return {
        "source_ids": list(source_ids),
        "active_frames": active.tolist(),
        "output_frames": output.tolist(),
        "positions_per_frame": _real(positions),
        "max_nulls": 1,
        "min_null_angular_separation_deg": 5.0,
        "ranked_interferer_indices": list(plan.ranked_interferer_indices),
        "nulled_frames": plan.nulled_frames.tolist(),
        "dropped_nulls": [
            {
                "interferer_index": source_ids.index(dropped.interferer_source_id),
                "reason": dropped.reason.value,
                "angular_separation_deg": dropped.angular_separation_deg,
                "affected_frame_count": dropped.affected_frame_count,
            }
            for dropped in plan.dropped_nulls
        ],
    }


def build_per_bin_goldens() -> dict[str, Any]:
    rng = np.random.default_rng(20261129)
    centred = centroid_relative_microphone_positions(SIRITH_MIC_POSITIONS_M)
    return {
        "steering": _steering_golden(centred),
        "covariance_and_weights": _covariance_and_weights_golden(rng, centred),
        "postfilter": _postfilter_golden(rng),
        "wola": _wola_golden(rng),
        "activity": _activity_golden(),
        "null_plan": _null_plan_golden(rng),
    }


# ---- full extractor scene ---------------------------------------------------------------------------------------


def _trajectory(source_id: str, directions_deg: list[tuple[float, float, float]], spans_s: list[tuple[float, float]]):
    """``directions_deg``: (time_s, azimuth, elevation) samples at 3 m."""
    samples = tuple(
        SourceDirectionSample(
            time_ns=SCENE_START_TIME_NS + int(time_s * NANOSECONDS_PER_SECOND),
            node_local_azimuth_deg=azimuth,
            node_local_elevation_deg=elevation,
            node_local_distance_m=3.0,
            listener_azimuth_deg=azimuth,
            listener_elevation_deg=elevation,
            listener_distance_m=3.0,
            distance_observed=True,
        )
        for time_s, azimuth, elevation in directions_deg
    )
    intervals = tuple(
        ActivityInterval(
            SCENE_START_TIME_NS + int(start_s * NANOSECONDS_PER_SECOND),
            SCENE_START_TIME_NS + int(end_s * NANOSECONDS_PER_SECOND),
        )
        for start_s, end_s in spans_s
    )
    return SourceTrajectory(source_id, None, SCENE_NODE_ID, TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER, samples, intervals)


def _render_static(dry: np.ndarray, azimuth_deg: float, elevation_deg: float, centred: np.ndarray) -> np.ndarray:
    position = unit_direction_from_azimuth_elevation(np.radians(azimuth_deg), np.radians(elevation_deg)) * 3.0
    fft_size = 1 << int(np.ceil(np.log2(dry.size + 1024)))
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / SCENE_SAMPLE_RATE_HZ)
    steering = near_field_steering_vectors(position[None, :], frequencies, centred, SPEED_OF_SOUND_MPS)[0]
    return np.fft.irfft(steering.T * np.fft.rfft(dry, n=fft_size)[None, :], n=fft_size, axis=1)[:, : dry.size]


def scene_extraction_inputs():
    """(signals float32 (4, n), trajectories, config, tuning) of the two-source parity scene."""
    rng = np.random.default_rng(16)
    sample_count = int(SCENE_DURATION_S * SCENE_SAMPLE_RATE_HZ)
    centred = centroid_relative_microphone_positions(SIRITH_MIC_POSITIONS_M)
    spans = {"bird-a": [(0.0, 0.33)], "bird-b": [(0.25, 0.6)]}
    mixture = 1e-3 * rng.standard_normal((4, sample_count))
    for source_id, azimuth in (("bird-a", 30.0), ("bird-b", -60.0)):
        dry = rng.standard_normal(sample_count)
        gate = np.zeros(sample_count)
        for start_s, end_s in spans[source_id]:
            gate[int(start_s * SCENE_SAMPLE_RATE_HZ) : int(end_s * SCENE_SAMPLE_RATE_HZ)] = 1.0
        mixture += 0.2 * _render_static(dry * gate, azimuth, 0.0, centred)
    trajectories = (
        _trajectory("bird-a", [(0.0, 30.0, 0.0)], spans["bird-a"]),
        # Moving source: exercises per-frame steering and constraint-set changes.
        _trajectory("bird-b", [(0.0, -70.0, 5.0), (0.6, -50.0, -5.0)], spans["bird-b"]),
    )
    config = replace(default_object_extraction_config(), stft_size=SCENE_STFT_SIZE, stft_hop=SCENE_STFT_HOP)
    tuning = LcmvExtractorTuning(
        frames_per_block=SCENE_FRAMES_PER_BLOCK, min_target_silent_frames=32, target_activity_guard_ms=20.0
    )
    return mixture.astype(np.float32), trajectories, config, tuning


class _TargetCapturingExtractor(LcmvMultiSourceExtractor):
    """Keeps the per-target state so post-filter counters can go into the golden report."""

    def _prepare_targets(self, *args, **kwargs):
        self.captured_targets = super()._prepare_targets(*args, **kwargs)
        return self.captured_targets


def _sidecar_schema_report(extractor: _TargetCapturingExtractor, result, source_ids: tuple[str, ...], grid) -> dict:
    stems = []
    for target, summary in zip(extractor.captured_targets, result.report.stems):
        postfilter = target.postfilter
        disabled = None
        if not postfilter.enabled:
            disabled = "no_target_silent_noise_estimate" if postfilter._noise_covariance is None else "floor_zero_decibels"
        zero_energy_bins = 0
        for note in target.covariance.notes:
            if "zero-energy" in note:
                zero_energy_bins = int(note.split(" ", 1)[0])
        stems.append(
            {
                "source_id": summary.source_id,
                "covariance_tier": summary.covariance_tier.value,
                "target_silent_frame_count": summary.target_silent_frame_count,
                "target_active_frame_count": summary.target_active_frame_count,
                "diagonal_loading_trace_relative": summary.diagonal_loading_trace_relative,
                "zero_energy_bin_count": zero_energy_bins,
                "nulled_source_indices": [source_ids.index(source_id) for source_id in summary.nulled_source_ids],
                "dropped_nulls": [
                    {
                        "interferer_index": source_ids.index(dropped.interferer_source_id),
                        "reason": dropped.reason.value,
                        "angular_separation_deg": dropped.angular_separation_deg,
                        "affected_frame_count": dropped.affected_frame_count,
                    }
                    for dropped in summary.dropped_nulls
                ],
                "postfilter_disabled_reason": disabled,
                "postfilter_floor_gain": postfilter._floor_gain,
                "postfilter_floor_limited_cell_count": postfilter.floor_limited_cell_count,
                "postfilter_evaluated_cell_count": postfilter.evaluated_cell_count,
            }
        )
    return {
        "sample_rate_hz": result.report.sample_rate_hz,
        "stft_size": grid.stft_size,
        "stft_hop": grid.stft_hop,
        "frame_count": grid.frame_count,
        "bin_count": grid.bin_count,
        "stems": stems,
    }


def build_scene_goldens() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    signals, trajectories, config, tuning = scene_extraction_inputs()
    extractor = _TargetCapturingExtractor(config, tuning)
    result = extractor.extract(
        node_id=SCENE_NODE_ID,
        microphone_signals=signals,
        sample_rate_hz=SCENE_SAMPLE_RATE_HZ,
        start_time_ns=SCENE_START_TIME_NS,
        microphone_positions_node_local_m=SIRITH_MIC_POSITIONS_M,
        trajectories=trajectories,
    )
    grid = StftFrameGrid(config.stft_size, config.stft_hop, signals.shape[1])
    source_ids = tuple(trajectory.source_id for trajectory in trajectories)
    positions = source_positions_per_frame(trajectories, grid, SCENE_START_TIME_NS, SCENE_SAMPLE_RATE_HZ)
    metadata = {
        "sample_rate_hz": SCENE_SAMPLE_RATE_HZ,
        "channel_count": int(signals.shape[0]),
        "sample_count": int(signals.shape[1]),
        "microphone_positions_m": np.asarray(SIRITH_MIC_POSITIONS_M, dtype=np.float64).tolist(),
        "sources": [
            {
                "source_id": trajectory.source_id,
                "sample_spans": source_sample_spans(trajectory, SCENE_START_TIME_NS, SCENE_SAMPLE_RATE_HZ),
                "positions_per_frame": positions[index].tolist(),
            }
            for index, trajectory in enumerate(trajectories)
        ],
        "parameters": object_extraction_parameters(config, tuning),
        "expected_report": _sidecar_schema_report(extractor, result, source_ids, grid),
    }
    arrays = {
        SCENE_INPUT_FILE: signals,
        SCENE_STEMS_FILE: np.stack([stem.samples for stem in result.stems]).astype(np.float32),
        SCENE_RESIDUAL_FILE: result.residual_microphone_signals.astype(np.float32),
    }
    return metadata, arrays


def build_parity_fixtures() -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """({json file name: content}, {binary file name: float32 array})."""
    scene_metadata, scene_arrays = build_scene_goldens()
    return {PER_BIN_GOLDENS_FILE: build_per_bin_goldens(), SCENE_METADATA_FILE: scene_metadata}, scene_arrays


def write_parity_fixtures(directory: Path = FIXTURE_DIRECTORY) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    json_files, binary_files = build_parity_fixtures()
    for name, content in json_files.items():
        (directory / name).write_text(json.dumps(content) + "\n")
    for name, array in binary_files.items():
        array.astype("<f4").tofile(directory / name)


if __name__ == "__main__":
    write_parity_fixtures()
