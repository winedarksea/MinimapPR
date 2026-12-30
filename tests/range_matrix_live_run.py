"""Run one range-matrix cell through the real sidecar and the full app, then score it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.range_matrix_cells import (
    COORDINATE_MODE,
    LOCALIZATION_WINDOW_SECONDS,
    NEAREST_SENSOR_IN_BAND_SNR_DB,
    SCENE_HUMIDITY_FRACTION,
    SCENE_TEMPERATURE_C,
    SITE_ORIGIN,
    SOURCE_BAND_HZ,
    RangeMatrixCell,
    realize_cell,
)
from tests.range_matrix_scoring import CellOutcome, detections_overlapping_span, event_arrival_span_ns, score_cell
from tests.realistic_capture_synthesis import Emission, SourceBurstSpec, render_calibrated_captures
from tests.realistic_scene_full_app_run import StreamingNode, run_streaming_scene_through_full_app

# Suburban ambient over the whole 0-24 kHz band (-80 dBFS).
SENSOR_NOISE_RMS = 1.0e-4
SENSOR_NOISE_SEED = 5050
SOURCE_BURST = SourceBurstSpec(duration_seconds=0.5, band_hz=SOURCE_BAND_HZ, edge_ramp_seconds=0.005, seed=20261124)
PRE_ROLL_SECONDS = 1.0
TAIL_SECONDS = 2.0
# A ceiling, not a delay: the wait ends as soon as a detection overlaps the
# event. The 1 km four-node cell's solve on the debug-build sidecar took
# 29-46 s on a shared machine at load average 40-80, so a 20 s ceiling scored
# a slow solve as NOT_HEARD (same at fe1ea1b and a6fe5d31; not a pipeline change).
DETECTION_WAIT_SECONDS = 120.0

RANGE_MATRIX_APP_ENVIRONMENT = {
    "MINIMAPPR_SITE_ORIGIN_SOURCE": "manual",
    "MINIMAPPR_SITE_ORIGIN_LAT": repr(SITE_ORIGIN.lat),
    "MINIMAPPR_SITE_ORIGIN_LON": repr(SITE_ORIGIN.lon),
    "MINIMAPPR_SITE_ORIGIN_ALT_M": repr(SITE_ORIGIN.alt_m),
    "MINIMAPPR_COORDINATE_MODE": COORDINATE_MODE,
    "MINIMAPPR_DEFAULT_TEMPERATURE_C": repr(SCENE_TEMPERATURE_C),
    "MINIMAPPR_DEFAULT_HUMIDITY": repr(SCENE_HUMIDITY_FRACTION),
    # Absolute gate 12 dB over the ambient floor: every cell's nearest sensor
    # is 30 dB over it in band, so E5 never measures trigger admission (E7 does).
    "MINIMAPPR_TRIGGER_RMS": repr(4.0 * SENSOR_NOISE_RMS),
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "5.0",
    # Render interval = classification window - 2 s BirdNET overlap = 1 s.
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "3.0",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS": "0.25",
    "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS": repr(LOCALIZATION_WINDOW_SECONDS),
    # Settings defaults (the shared e2e base narrows them for small scenes).
    "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M": "0.5",
    "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M": "2.0",
}


@dataclass
class LiveCellResult:
    outcome: CellOutcome
    detection_count: int
    manifest_count: int
    manifests_by_id: dict[str, dict] | None = None
    # Stored detections whose render overlaps the event (what the cell is scored on).
    event_detections: list[dict] | None = None


def run_range_matrix_cell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cell: RangeMatrixCell,
    *,
    source_burst: SourceBurstSpec = SOURCE_BURST,
    pre_roll_seconds: float = PRE_ROLL_SECONDS,
    nearest_sensor_in_band_snr_db: float = NEAREST_SENSOR_IN_BAND_SNR_DB,
    detection_wait_seconds: float = DETECTION_WAIT_SECONDS,
    replay_manifests_over_sse: bool = False,
    noise_seed: int = SENSOR_NOISE_SEED,
    extra_app_environment: Mapping[str, str] | None = None,
) -> LiveCellResult:
    """The keyword arguments serve the off-matrix km-range tests: an impulsive
    burst, a fainter source, enough pre-roll that the buffers already hold a
    km network's cross-node lag of history when the event triggers, and a
    longer wait for its multi-second solve on the debug-build sidecar. The
    noise seed and extra environment serve scripts/run_guard_matrix.py."""
    realized = realize_cell(cell)
    verdict = realized.oracle_verdict()
    _first_arrival_s, last_arrival_end_s = realized.scene.emission_to_arrival_span_seconds(source_burst.duration_seconds)
    captures = render_calibrated_captures(
        realized.scene,
        [Emission(pre_roll_seconds, nearest_sensor_in_band_snr_db, source_burst)],
        sensor_gain_relative_to_reference=realized.sensor_gain_relative_to_nearest,
        capture_seconds=pre_roll_seconds + last_arrival_end_s + TAIL_SECONDS,
        sensor_noise_rms=SENSOR_NOISE_RMS,
        noise_seed=noise_seed,
    )
    streaming_nodes = [
        StreamingNode(
            scene_node=reported.scene_node,
            time_quality=reported.time_quality,
            packet_clock_error_ns=reported.packet_clock_error_ns,
            entered_position_enu_m=reported.entered_position_enu_m,
            entered_position_std_m=reported.stated_position_std_m if reported.entered_position_enu_m else None,
        )
        for reported in realized.reported_nodes
    ]
    emission_offset_ns = int(round(pre_roll_seconds * 1e9))

    def event_detected(result) -> bool:
        span = event_arrival_span_ns(
            realized, result.capture_start_packet_time_ns + emission_offset_ns, source_burst.duration_seconds
        )
        return bool(detections_overlapping_span(result.detections, span))

    run = run_streaming_scene_through_full_app(
        monkeypatch,
        tmp_path,
        scene=realized.scene,
        nodes=streaming_nodes,
        captures_by_node=captures,
        app_environment={**RANGE_MATRIX_APP_ENVIRONMENT, **(extra_app_environment or {})},
        detection_wait_seconds=detection_wait_seconds,
        replay_manifests_over_sse=replay_manifests_over_sse,
        detections_complete=event_detected,
    )
    outcome = score_cell(
        realized,
        verdict,
        run.detections,
        emission_packet_time_ns=run.capture_start_packet_time_ns + emission_offset_ns,
        burst_seconds=source_burst.duration_seconds,
    )
    event_span_ns = event_arrival_span_ns(
        realized, run.capture_start_packet_time_ns + emission_offset_ns, source_burst.duration_seconds
    )
    return LiveCellResult(
        outcome=outcome,
        detection_count=len(run.detections),
        manifest_count=len(run.manifests_by_id),
        manifests_by_id=run.manifests_by_id,
        event_detections=detections_overlapping_span(run.detections, event_span_ns),
    )
