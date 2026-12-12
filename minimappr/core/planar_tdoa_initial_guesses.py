"""Start points for the fixed-height (2D) TDOA least-squares solve.

Why more than the centroid: with mixed clocks (a compact array on one clock
plus a point node on NTP) the cross-node rows carry ~1e-5 of the intra-array
weight. Near the centroid the intra-array rows only constrain azimuth, the
weak rows' gradient falls under scipy's absolute tolerances, and the solve
stopped a few metres from its start: exact TDOAs for a source 100 m out came
back 20-110 m off, inside the network (``tests/test_planar_tdoa_initial_guesses.py``).
The cost there is not flat, only small, so extra starts that already sit in
the right basin fix it without touching the weights or the covariance:

* the linearised (spherical-interpolation) solution, exact for noise-free
  TDOAs with at least three reference pairs;
* points along the plane-wave bearing at ranges spanning the network.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Ranges along the plane-wave bearing, as multiples of the network aperture:
# covers a source inside the network out to several apertures beyond it.
BEARING_START_RANGE_APERTURE_MULTIPLES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
# Another start replaces the centroid start only when its robust cost is lower
# by this relative margin, so a solve the centroid already fits (every
# single-array solve with consistent TDOAs) keeps its exact previous result.
RELATIVE_COST_IMPROVEMENT_TO_REPLACE_CENTROID_START = 1.0e-3


def linearised_planar_initial_guess(
    *,
    sensor_positions: dict[str, np.ndarray],
    reference_sensor: str,
    tdoa_seconds: dict[str, float],
    pair_weights: dict[str, float],
    sound_speed_mps: float,
    fixed_z_m: float,
) -> np.ndarray | None:
    """Weighted spherical-interpolation fix (x, y), or None when underdetermined.

    With ``d_i = c tau_i`` and ``r`` the range to the reference sensor,
    ``|p - s_i|^2 = (r + d_i)^2`` is linear in (x, y, r) after subtracting the
    reference equation. Each row keeps its pair's sqrt-weight, so a weak-clock
    pair cannot dominate. Needs three independent pairs (three unknowns).
    """
    measured_sensor_ids = list(tdoa_seconds)
    if len(measured_sensor_ids) < 3:
        return None
    reference_position = np.asarray(sensor_positions[reference_sensor], dtype=np.float64).copy()
    reference_position[2] -= fixed_z_m
    rows: list[np.ndarray] = []
    right_hand_side: list[float] = []
    for sensor_id in measured_sensor_ids:
        sensor_position = np.asarray(sensor_positions[sensor_id], dtype=np.float64).copy()
        sensor_position[2] -= fixed_z_m
        path_difference_m = sound_speed_mps * float(tdoa_seconds[sensor_id])
        weight = float(pair_weights.get(sensor_id, 1.0))
        # Expanding |p - s_i|^2 - |p - s_ref|^2 = d_i^2 + 2 r d_i with p_z = 0
        # (heights measured from the solve plane).
        rows.append(
            weight
            * np.asarray(
                [
                    2.0 * (reference_position[0] - sensor_position[0]),
                    2.0 * (reference_position[1] - sensor_position[1]),
                    -2.0 * path_difference_m,
                ]
            )
        )
        right_hand_side.append(
            weight
            * (
                path_difference_m**2
                - float(sensor_position @ sensor_position)
                + float(reference_position @ reference_position)
            )
        )
    design = np.vstack(rows)
    if np.linalg.matrix_rank(design) < 3:
        return None
    try:
        solution, *_ = np.linalg.lstsq(design, np.asarray(right_hand_side), rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(solution)):
        return None
    return np.asarray(solution[:2], dtype=np.float64)


def planar_initial_guesses(
    *,
    centroid_xy: np.ndarray,
    network_aperture_m: float,
    plane_wave_direction: np.ndarray | None,
    linearised_guess_xy: np.ndarray | None,
) -> list[np.ndarray]:
    """Start points after the centroid (which the caller always runs first)."""
    starts: list[np.ndarray] = []
    if linearised_guess_xy is not None:
        starts.append(np.asarray(linearised_guess_xy, dtype=np.float64))
    if plane_wave_direction is not None and network_aperture_m > 0.0:
        horizontal_direction = np.asarray(plane_wave_direction[:2], dtype=np.float64)
        direction_norm = float(np.linalg.norm(horizontal_direction))
        if direction_norm > 0.0:
            horizontal_direction /= direction_norm
            for aperture_multiple in BEARING_START_RANGE_APERTURE_MULTIPLES:
                starts.append(centroid_xy + horizontal_direction * network_aperture_m * aperture_multiple)
    return starts


# scipy least_squares status for "maximum number of function evaluations
# exceeded": a finite position the far-field guard can still judge.
LEAST_SQUARES_STATUS_MAX_EVALUATIONS = 0


def run_is_usable(result) -> bool:
    """Converged, or ran out of evaluations at a finite position.

    The second happens when the cost keeps falling toward infinite range (a
    plane wave fits better than any near point); the caller's far-field model
    selection decides that case and raises if it does not.
    """
    return (
        (bool(result.success) or result.status == LEAST_SQUARES_STATUS_MAX_EVALUATIONS)
        and bool(np.all(np.isfinite(result.x)))
        and bool(np.isfinite(result.cost))
    )


def _run_rank(result) -> tuple[int, float]:
    """Converged runs outrank out-of-evaluation runs; then lower robust cost.

    An out-of-evaluation run only stands when nothing converged, because the
    caller raises on it unless the far-field model fits: letting it displace a
    converged fix would turn a reportable solve into a dropped one.
    """
    if not run_is_usable(result):
        return (2, float("inf"))
    return (0 if result.success else 1, float(result.cost))


def best_of_starts(
    *,
    run_from: Callable[[np.ndarray], object],
    centroid_xy: np.ndarray,
    other_starts: list[np.ndarray],
    centroid_run_is_good_enough: Callable[[object], bool],
):
    """Best least-squares run, the centroid's preferred unless clearly beaten.

    The extra starts run only when the centroid run converged to a fit that
    ``centroid_run_is_good_enough`` rejects (a local minimum), or failed
    outright: they cost up to five more solves, which on every 2D-tier solve
    made the planar solve ~8x slower (C6 timing).
    ``run_from`` returns a scipy ``OptimizeResult``; when nothing is usable the
    centroid run is returned so the caller's own failure checks apply.
    """
    centroid_result = run_from(centroid_xy)
    if run_is_usable(centroid_result) and (
        not centroid_result.success or centroid_run_is_good_enough(centroid_result)
    ):
        # Out of evaluations means the cost still falls toward infinite range:
        # every bearing start runs off the same way (measured), so only the
        # caller's far-field model can settle it.
        return centroid_result
    centroid_rank = _run_rank(centroid_result)
    best_result, best_rank = centroid_result, centroid_rank
    for start in other_starts:
        candidate = run_from(start)
        candidate_rank = _run_rank(candidate)
        if candidate_rank < best_rank:
            best_result, best_rank = candidate, candidate_rank
    if best_result is centroid_result:
        return centroid_result
    if best_rank[0] < centroid_rank[0]:
        return best_result
    # Same class: replace only on a clear cost improvement.
    if best_rank[1] < centroid_rank[1] * (1.0 - RELATIVE_COST_IMPROVEMENT_TO_REPLACE_CENTROID_START):
        return best_result
    return centroid_result
