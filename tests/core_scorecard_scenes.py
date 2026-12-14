"""Window synthesis and E5 range-matrix cells for the Python-vs-Rust scorecard.

The full E5 matrix (``tests/test_localization_range_matrix_realistic.py``)
drives the whole app through the Rust sidecar, so it scores the pipeline, not
one estimator, and cannot run the Python twin. The scorecard instead realizes
every E5 cell (same geometry, clock classes, hand-measured position errors,
source band and 30 dB nearest-sensor SNR), renders one 80 ms window per cell
in *reported* time (each node's packet clock error applied), and hands the
same window to both estimators. Each result is judged by the E5 scorer
(``score_cell``) as a one-detection run.

Neither oracle takes the stated clock or position uncertainty, so neither
side gets it here; covariance containment is therefore reported apart from
pass/fail (production widens the covariance from those inputs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tests.acoustic_scene_synthesis import fractionally_delayed
from tests.range_matrix_cells import (
    NEAREST_SENSOR_IN_BAND_SNR_DB,
    ORACLE_CONFIG,
    SAMPLE_RATE_HZ,
    SOUND_SPEED_MPS,
    LOCALIZATION_WINDOW_SECONDS,
    RealizedCell,
    all_cells,
    realize_cell,
)
from tests.range_matrix_live_run import SENSOR_NOISE_RMS, SOURCE_BURST
from tests.range_matrix_scoring import score_cell
from tests.range_observability_oracle import PassClass, sensor_arrival_noise_std_seconds
from tests.realistic_capture_synthesis import SourceBurstSpec, unit_rms_burst, white_noise_in_band_rms
from tests.rust_sidecar_e2e_helpers import FAKE_CLASSIFIER_LABEL

WINDOW_PRE_ROLL_SECONDS = 0.005
EMISSION_PACKET_TIME_NS = 1_000_000_000_000
CROSS_NODE_SOURCE_NODE_ID = "cross_node"


@dataclass(frozen=True)
class WindowScene:
    """One solve's input: reported geometry and the rendered window (sorted sensor order)."""

    sensor_ids: tuple[str, ...]
    reported_positions_m: dict[str, np.ndarray]
    sensor_node_ids: dict[str, str]
    windows: dict[str, np.ndarray]
    # Reported-time arrival of the source at each sensor (clock error included).
    arrival_seconds: dict[str, float]
    truth_m: np.ndarray
    observer_m: np.ndarray


def render_window_scene(
    *,
    true_positions_m: dict[str, np.ndarray],
    reported_positions_m: dict[str, np.ndarray],
    sensor_node_ids: dict[str, str],
    clock_error_seconds_by_node: dict[str, float],
    source_m: np.ndarray,
    nearest_in_band_snr_db: float,
    seed: int,
    burst: SourceBurstSpec = SOURCE_BURST,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    sound_speed_mps: float = SOUND_SPEED_MPS,
    window_seconds: float = LOCALIZATION_WINDOW_SECONDS,
    noise_rms: float = SENSOR_NOISE_RMS,
    observer_m: np.ndarray | None = None,
) -> WindowScene:
    """Spherical spreading from the nearest sensor; window opens just before the first reported arrival."""
    sensor_ids = tuple(sorted(true_positions_m))
    distances_m = {sid: float(np.linalg.norm(source_m - true_positions_m[sid])) for sid in sensor_ids}
    nearest_m = min(distances_m.values())
    arrival_s = {
        sid: distances_m[sid] / sound_speed_mps + clock_error_seconds_by_node[sensor_node_ids[sid]] for sid in sensor_ids
    }
    window_start_s = min(arrival_s.values()) - WINDOW_PRE_ROLL_SECONDS
    window_samples = int(round(window_seconds * sample_rate_hz))
    reference_rms = white_noise_in_band_rms(noise_rms, burst.band_hz, sample_rate_hz) * 10.0 ** (nearest_in_band_snr_db / 20.0)
    waveform = reference_rms * unit_rms_burst(burst, sample_rate_hz)
    rng = np.random.default_rng(seed)
    windows = {}
    for sid in sensor_ids:
        delayed = fractionally_delayed(waveform, (arrival_s[sid] - window_start_s) * sample_rate_hz, window_samples)
        windows[sid] = (nearest_m / distances_m[sid] * delayed + noise_rms * rng.standard_normal(window_samples)).astype(
            np.float32
        )
    if observer_m is None:
        observer_m = np.mean(np.stack([true_positions_m[sid] for sid in sensor_ids]), axis=0)
    return WindowScene(
        sensor_ids=sensor_ids,
        reported_positions_m={sid: np.asarray(reported_positions_m[sid], dtype=np.float64) for sid in sensor_ids},
        sensor_node_ids=dict(sensor_node_ids),
        windows=windows,
        arrival_seconds=arrival_s,
        truth_m=np.asarray(source_m, dtype=np.float64),
        observer_m=np.asarray(observer_m, dtype=np.float64),
    )


@dataclass(frozen=True)
class E5CellScene:
    realized: RealizedCell
    scene: WindowScene
    single_node_id: str | None


def e5_cell_scenes(cell_ids: set[str] | None = None) -> list[E5CellScene]:
    cells = []
    for index, cell in enumerate(all_cells()):
        if cell_ids is not None and cell.cell_id not in cell_ids:
            continue
        realized = realize_cell(cell)
        true_positions = realized.scene.sensor_positions_enu_m()
        reported_positions, node_of_sensor, clock_errors = {}, {}, {}
        for reported in realized.reported_nodes:
            node_id = reported.scene_node.node_id
            clock_errors[node_id] = reported.packet_clock_error_ns * 1e-9
            node_true_m = realized.scene.node_position_enu_m(node_id)
            shift_m = (
                np.zeros(3)
                if reported.entered_position_enu_m is None
                else np.asarray(reported.entered_position_enu_m) - node_true_m
            )
            for sensor_id in reported.scene_node.sensor_ids:
                node_of_sensor[sensor_id] = node_id
                reported_positions[sensor_id] = true_positions[sensor_id] + shift_m
        scene = render_window_scene(
            true_positions_m=true_positions,
            reported_positions_m=reported_positions,
            sensor_node_ids=node_of_sensor,
            clock_error_seconds_by_node=clock_errors,
            source_m=np.asarray(realized.scene.source_position_enu_m, dtype=np.float64),
            nearest_in_band_snr_db=NEAREST_SENSOR_IN_BAND_SNR_DB,
            seed=7000 + index,
            observer_m=realized.observer_position_m,
        )
        single = realized.reported_nodes[0].scene_node.node_id if len(realized.reported_nodes) == 1 else None
        cells.append(E5CellScene(realized=realized, scene=scene, single_node_id=single))
    return cells


@dataclass(frozen=True)
class E5Score:
    achieved: str
    passed: bool
    containment_violation: bool


def score_e5_estimate(
    cell: E5CellScene,
    *,
    position_m,
    covariance_m2,
    range_projection_mode: str | None,
    range_observability: float | None,
) -> E5Score:
    """Score one estimate (``position_m`` None = no fix) with the E5 cell scorer.

    Pass = reaches the oracle's guaranteed class without claiming past its max
    honest class; containment is reported, not gated (see module doc).
    """
    verdict = cell.realized.oracle_verdict()
    burst_seconds = SOURCE_BURST.duration_seconds
    first_s, last_s = cell.realized.scene.emission_to_arrival_span_seconds(burst_seconds)
    span = (EMISSION_PACKET_TIME_NS + int(first_s * 1e9), EMISSION_PACKET_TIME_NS + int(last_s * 1e9))
    detection = {
        "label": FAKE_CLASSIFIER_LABEL,
        "label_category": "unknown",
        "timestamp_ns": span[0],
        "source_node_id": cell.single_node_id or CROSS_NODE_SOURCE_NODE_ID,
        "reporting_modality": "localized" if position_m is not None else "omni",
        "position_m": None if position_m is None else [float(v) for v in position_m],
        "position_covariance_m2": None if covariance_m2 is None else np.asarray(covariance_m2, dtype=np.float64).tolist(),
        "feature_summary": {
            "rust_render_start_ns": span[0],
            "rust_render_end_ns": span[1],
            "localization_range_projection_mode": range_projection_mode,
            "localization_range_observability": range_observability,
        },
    }
    if position_m is None:
        # Heard but not localized: an omni row carries the node position.
        detection["position_m"] = [float(v) for v in cell.scene.observer_m]
    outcome = score_cell(
        cell.realized, verdict, [detection], emission_packet_time_ns=EMISSION_PACKET_TIME_NS, burst_seconds=burst_seconds
    )
    gating = [v for v in outcome.violations if v.startswith("reached ") or " claims " in v]
    containment = [v for v in outcome.violations if v not in gating]
    return E5Score(
        achieved=PassClass(outcome.achieved_class).name,
        passed=not gating,
        containment_violation=bool(containment),
    )


def e5_cell_meta(cell: E5CellScene) -> tuple[str, str, str]:
    verdict = cell.realized.oracle_verdict()
    return cell.realized.cell.cell_id, verdict.guaranteed_class.name, verdict.max_honest_class.name


def arrival_noise_std_seconds(in_band_snr_db: float) -> float:
    """Physical per-sensor lag noise (quantisation + time-delay CRLB) at the E5 settings."""
    return sensor_arrival_noise_std_seconds(in_band_snr_db, ORACLE_CONFIG)
