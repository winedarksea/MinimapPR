"""Range-matrix cells solved the way Python direct ingest solves them, without running the app.

The rendered audio goes through the production sensor buffer (packet clock errors included), is
cut by the production window rules around the frame that triggers, conditioned, and handed to the
production dispatcher with node ids, clock uncertainty and stated position errors. The solve
result itself is scored. Guard off and on solve the same windows, so a seed is a true pair.

Left out: trigger admission and choosing microphones by level. Every microphone takes part.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from minimappr.audio_processing import create_localization_preprocessor
from minimappr.config import Settings
from minimappr.core import cartesian_tdoa
from minimappr.core.audio_buffer import SensorStreamBuffer
from minimappr.core.localization import LocalizationError
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.localization_event_timing import EventTimingConfig, cross_node_geometry, derive_event_timing
from minimappr.core.python_ingest_event_span import broadband_window_holding_last_arrival, event_span_sensor_buffer_seconds
from minimappr.models import LocalizationResult, NodeType
from scripts.guard_matrix_rows import (
    CELL_SET_POSITION_ERROR,
    GUARD_OFF,
    GUARD_ON,
    ROUTE_DIRECT,
    STATUS_OK,
    MatrixRow,
    describe_run,
    watched_guard,
)
from tests.range_matrix_cells import (
    LOCALIZATION_WINDOW_SECONDS,
    SAMPLE_RATE_HZ,
    SCENE_HUMIDITY_FRACTION,
    SCENE_TEMPERATURE_C,
    SOUND_SPEED_MPS,
    NEAREST_SENSOR_IN_BAND_SNR_DB,
    RangeMatrixCell,
    RealizedCell,
    realize_cell,
)
from tests.range_matrix_live_run import (
    PRE_ROLL_SECONDS,
    RANGE_MATRIX_APP_ENVIRONMENT,
    SENSOR_NOISE_RMS,
    SOURCE_BURST,
)
from tests.range_matrix_position_error_cells import realize_position_error_cell
from tests.range_matrix_scoring import event_arrival_span_ns, score_cell
from tests.realistic_capture_synthesis import Emission, render_calibrated_captures
from tests.realistic_scene_full_app_run import FRAME_SAMPLES, FRAMES_PER_UPLOAD
from tests.rust_sidecar_e2e_helpers import FAKE_CLASSIFIER_LABEL

NANOSECONDS_PER_SECOND = 1_000_000_000
# Any instant after the epoch: the buffer works on absolute packet times.
CAPTURE_START_NS = 1_700_000_000 * NANOSECONDS_PER_SECOND
UPLOAD_SECONDS = FRAME_SAMPLES * FRAMES_PER_UPLOAD / SAMPLE_RATE_HZ
# Audio kept before the first arrival: more than half the widest layout's solve window.
QUIET_LEAD_SECONDS = 0.5
CAPTURE_TAIL_SECONDS = 0.2
TRIGGER_RMS = float(RANGE_MATRIX_APP_ENVIRONMENT["MINIMAPPR_TRIGGER_RMS"])


@dataclass(frozen=True)
class RenderedCell:
    realized: RealizedCell
    captures_by_node: dict[str, np.ndarray]
    # After the capture start; negative when the silence before a far source's arrival is skipped.
    emission_seconds: float


def render_cell(cell_set: str, cell: RangeMatrixCell, seed: int) -> RenderedCell:
    """The matrix's own scene and frame phase, minus the uploads in which only the travel time passes."""
    realized = (
        realize_position_error_cell(cell, seed) if cell_set == CELL_SET_POSITION_ERROR else realize_cell(cell)
    )
    first_arrival_s, last_arrival_end_s = realized.scene.emission_to_arrival_span_seconds(SOURCE_BURST.duration_seconds)
    skipped_uploads = math.floor((PRE_ROLL_SECONDS + first_arrival_s - QUIET_LEAD_SECONDS) / UPLOAD_SECONDS)
    emission_seconds = PRE_ROLL_SECONDS - skipped_uploads * UPLOAD_SECONDS
    captures = render_calibrated_captures(
        realized.scene,
        [Emission(emission_seconds, NEAREST_SENSOR_IN_BAND_SNR_DB, SOURCE_BURST)],
        sensor_gain_relative_to_reference=realized.sensor_gain_relative_to_nearest,
        capture_seconds=emission_seconds + last_arrival_end_s + CAPTURE_TAIL_SECONDS,
        sensor_noise_rms=SENSOR_NOISE_RMS,
        noise_seed=seed,
    )
    return RenderedCell(realized, captures, emission_seconds)


def _trigger_frame_end_ns(rendered: RenderedCell) -> int:
    """End, in its node's packet time, of the first loud frame in upload order (nodes take turns)."""
    captures = rendered.captures_by_node
    frame_count = min(capture.shape[1] for capture in captures.values()) // FRAME_SAMPLES
    for first_frame in range(0, frame_count, FRAMES_PER_UPLOAD):
        for reported in rendered.realized.reported_nodes:
            capture = captures[reported.scene_node.node_id]
            for frame in range(first_frame, min(first_frame + FRAMES_PER_UPLOAD, frame_count)):
                samples = capture[:, frame * FRAME_SAMPLES : (frame + 1) * FRAME_SAMPLES]
                if np.sqrt(np.mean(np.square(samples), axis=1)).max() >= TRIGGER_RMS:
                    end_seconds = (frame + 1) * FRAME_SAMPLES / SAMPLE_RATE_HZ
                    return CAPTURE_START_NS + reported.packet_clock_error_ns + round(end_seconds * NANOSECONDS_PER_SECOND)
    raise RuntimeError(f"no frame of {rendered.realized.cell.cell_id} is loud enough to trigger")


def _stated_sensor_positions(realized: RealizedCell) -> dict[str, np.ndarray]:
    """Where the server believes the microphones are: the operator's entry, else the packet GPS fix."""
    true_positions = realized.scene.sensor_positions_enu_m()
    stated: dict[str, np.ndarray] = {}
    for reported in realized.reported_nodes:
        node = reported.scene_node
        shift_m = (
            np.zeros(3)
            if reported.entered_position_enu_m is None
            else np.asarray(reported.entered_position_enu_m) - realized.scene.node_position_enu_m(node.node_id)
        )
        stated |= {sensor_id: true_positions[sensor_id] + shift_m for sensor_id in node.sensor_ids}
    return stated


class DirectRoute:
    """One dispatcher per guard setting; each worker process keeps one of these."""

    def __init__(self) -> None:
        self._settings = Settings()
        self._localizers = {
            guard: build_localizer_from_settings(
                replace(self._settings, localization_network_curvature_guard_enabled=guard == GUARD_ON)
            )
            for guard in (GUARD_OFF, GUARD_ON)
        }
        self._preprocessor = create_localization_preprocessor(self._settings.localization_config())

    def solve_arguments(self, rendered: RenderedCell) -> dict[str, object]:
        realized = rendered.realized
        positions = _stated_sensor_positions(realized)
        node_ids, clock_std_s, position_std_m, buffers = {}, {}, {}, {}
        for reported in realized.reported_nodes:
            node = reported.scene_node
            capture = rendered.captures_by_node[node.node_id]
            for channel, sensor_id in enumerate(node.sensor_ids):
                node_ids[sensor_id] = node.node_id
                clock_std_s[sensor_id] = reported.clock_std_seconds
                if reported.entered_position_enu_m is not None:
                    position_std_m[sensor_id] = reported.stated_position_std_m
                buffers[sensor_id] = SensorStreamBuffer(SAMPLE_RATE_HZ, event_span_sensor_buffer_seconds(self._settings))
                buffers[sensor_id].append(CAPTURE_START_NS + reported.packet_clock_error_ns, capture[channel])
        event_timing = derive_event_timing(
            cross_node_geometry(positions, node_ids),
            SOUND_SPEED_MPS,
            EventTimingConfig.from_settings(self._settings, node_local_window_seconds=LOCALIZATION_WINDOW_SECONDS),
        )
        half_window_ns = round(0.5 * LOCALIZATION_WINDOW_SECONDS * NANOSECONDS_PER_SECOND)
        center_ns, event_timing = broadband_window_holding_last_arrival(
            _trigger_frame_end_ns(rendered) - half_window_ns,
            event_timing,
            node_local_window_seconds=LOCALIZATION_WINDOW_SECONDS,
            coverage_wait_enabled=self._settings.localization_coverage_wait_all_streaming_nodes_enabled,
        )
        windows = {}
        for sensor_id, buffer in buffers.items():
            window = buffer.get_window(center_ns, event_timing.event_span_seconds)
            if window is None:
                raise RuntimeError(f"the rendered capture does not hold the solve window of {sensor_id}")
            windows[sensor_id] = (
                window if self._preprocessor is None else self._preprocessor.process_window(window, SAMPLE_RATE_HZ)
            )
        arguments: dict[str, object] = {
            "sensor_positions": positions,
            "sensor_windows": windows,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "temperature_c": SCENE_TEMPERATURE_C,
            "humidity_fraction": SCENE_HUMIDITY_FRACTION,
            "sensor_timing_uncertainty_seconds": clock_std_s,
            "sensor_node_ids": node_ids,
            "node_position_std_m": position_std_m,
            "sensor_gain_offsets_db": dict.fromkeys(positions, 0.0),
            # The matrix states no live weather, so ingest counts its sound speed as assumed.
            "sound_speed_uncertainty_fraction": self._settings.localization_assumed_sound_speed_uncertainty_fraction,
        }
        if len(realized.reported_nodes) == 1:
            planar = realized.reported_nodes[0].scene_node.node_type == NodeType.SIRITH_PLANAR
            arguments["half_space"] = self._settings.localization_planar_half_space if planar else "none"
        return arguments

    def run(self, cell_set: str, cell: RangeMatrixCell, seed: int) -> list[MatrixRow]:
        """Two rows, guard off and on, from one rendering."""
        rendered = render_cell(cell_set, cell, seed)
        arguments = self.solve_arguments(rendered)
        rows = []
        for guard, localizer in self._localizers.items():
            with watched_guard(cartesian_tdoa) as watch:
                try:
                    result = localizer.localize(**arguments)
                except LocalizationError:
                    # Ingest then stores the sound at its node, without a direction.
                    result = None
            rows.append(MatrixRow(
                route=ROUTE_DIRECT, cell_set=cell_set, cell=cell.cell_id, seed=seed, guard=guard, status=STATUS_OK,
                **scored_result(rendered, result), **watch.columns(),
            ))
        return rows


def scored_result(rendered: RenderedCell, result: LocalizationResult | None) -> dict[str, object]:
    """The solve result judged by the matrix's own scorer, dressed as the detection it would become."""
    realized = rendered.realized
    verdict = realized.oracle_verdict()
    emission_ns = CAPTURE_START_NS + round(rendered.emission_seconds * NANOSECONDS_PER_SECOND)
    span_ns = event_arrival_span_ns(realized, emission_ns, SOURCE_BURST.duration_seconds)
    detection: dict[str, object] = {
        "source_node_id": realized.reported_nodes[0].scene_node.node_id,
        "timestamp_ns": span_ns[0],
        "label": FAKE_CLASSIFIER_LABEL,
        "reporting_modality": "omni",
        "feature_summary": {"rust_render_start_ns": span_ns[0], "rust_render_end_ns": span_ns[1]},
    }
    if result is not None and np.all(np.isfinite(result.position_m)):
        detection |= {
            "reporting_modality": "localized",
            "position_m": list(result.position_m),
            "position_covariance_m2": result.position_covariance_m2,
            "confidence": result.confidence,
        }
        detection["feature_summary"] |= {
            "localization_range_projection_mode": result.range_projection_mode,
            "localization_range_observability": result.range_observability,
            "localization_method": result.resolved_algorithm,
            "localization_residual_rms_seconds": result.residual_rms_seconds,
        }
    outcome = score_cell(
        realized, verdict, [detection], emission_packet_time_ns=emission_ns, burst_seconds=SOURCE_BURST.duration_seconds
    )
    truth_m = np.asarray(realized.scene.source_position_enu_m, dtype=np.float64)
    return describe_run(outcome, verdict, [detection], truth_m)
