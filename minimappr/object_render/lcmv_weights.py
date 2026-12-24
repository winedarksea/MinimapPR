"""LCMV weights and per-frame null planning for one target.

Weights per bin: ``w = Rl^-1 C (C^H Rl^-1 C)^-1 f`` with ``C = [d_target,
d_null_1, ...]`` and ``f = [1, 0, ...]`` (unit gain on the target, nulls on up
to ``max_nulls`` other active sources). ``Rl^-1`` comes from
``noise_covariance`` (already loaded).

Null planning (per frame, explicit and reported):
* Candidates are interferers active in the frame.
* An interferer closer than ``min_null_angular_separation_deg`` to the target
  is dropped (``too_close_to_target``): the constraint matrix is ill-conditioned
  and the null would trade target fidelity for noise gain.
* Remaining candidates are ranked once per target by how many target-active
  frames they overlap (ties by source id) so the null set is stable over time;
  candidates beyond ``max_nulls`` are dropped (``null_budget_exceeded``).
* Must-null sources rank before all others, are candidates in every output
  frame, whatever their tracked activity says, and must stand
  ``min_must_null_angular_separation_deg`` away from the target.
* Below ``explicit_null_min_frequency_hz`` the 5 cm aperture cannot separate
  directions (steering vectors nearly collinear, white-noise gain explodes), so
  only the distortionless constraint is applied there; adaptive suppression
  still comes from the target-silent covariance. Reported in the extraction notes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.steering_vectors import angular_separation_deg
from minimappr.object_render.types import DroppedNull, DroppedNullReason


def lcmv_weights_for_constraints(
    loaded_inverse: NDArray[np.complex128],
    constraint_steering: NDArray[np.complex128],
    null_enabled_bins: NDArray[np.bool_],
) -> NDArray[np.complex128]:
    """Weights (G, F, M) for ``G`` constraint sets ``constraint_steering`` (G, F, M, K).

    Column 0 is the target (unit response), columns 1.. are nulls. Bins where
    ``null_enabled_bins`` is False use the target column only (MVDR form).
    """
    groups, bins, channels, constraint_count = constraint_steering.shape
    target_steering = constraint_steering[..., :1]
    inverse = np.broadcast_to(loaded_inverse, (groups, bins, channels, channels))
    weights = _solve_lcmv(inverse, target_steering)
    if constraint_count > 1 and np.any(null_enabled_bins):
        weights[:, null_enabled_bins] = _solve_lcmv(
            inverse[:, null_enabled_bins], constraint_steering[:, null_enabled_bins]
        )
    return weights


def null_constraints_hold(
    weights: NDArray[np.complex128],
    constraint_steering: NDArray[np.complex128],
    null_enabled_bins: NDArray[np.bool_],
    max_null_response_db: float,
) -> NDArray[np.bool_]:
    """(G, K-1): True where a null column's response is negligible in every null-enabled bin.

    A solve can return without raising and still miss its constraints (more
    constraints than capsules, a direction the array cannot tell from the target),
    so a planned null counts as applied only after this check. A NaN response fails it.
    """
    groups, _, _, constraint_count = constraint_steering.shape
    if not np.any(null_enabled_bins):
        return np.zeros((groups, constraint_count - 1), dtype=bool)
    responses = np.einsum("gfm,gfmk->gfk", np.conj(weights), constraint_steering[..., 1:])[:, null_enabled_bins]
    return np.all(np.abs(responses) <= 10.0 ** (max_null_response_db / 20.0), axis=1)


def _solve_lcmv(inverse: NDArray[np.complex128], constraints: NDArray[np.complex128]) -> NDArray[np.complex128]:
    inverse_times_constraints = inverse @ constraints
    gram = np.conj(np.swapaxes(constraints, -1, -2)) @ inverse_times_constraints
    response = np.zeros(gram.shape[:-1] + (1,), dtype=np.complex128)
    response[..., 0, 0] = 1.0
    try:
        coefficients = np.linalg.solve(gram, response)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "LCMV constraint matrix is singular; increase min_null_angular_separation_deg "
            "or explicit_null_min_frequency_hz"
        ) from error
    return (inverse_times_constraints @ coefficients)[..., 0]


@dataclass(frozen=True, slots=True, eq=False)
class TargetNullPlan:
    """Which interferers are to be nulled in which frames for one target."""

    # Interferer indices (into the extractor's source list) in rank order.
    ranked_interferer_indices: tuple[int, ...]
    # (frames, len(ranked_interferer_indices)) True where that interferer is nulled.
    nulled_frames: NDArray[np.bool_]
    dropped_nulls: tuple[DroppedNull, ...]

    def nulled_source_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for column, index in enumerate(self.ranked_interferer_indices)
            if bool(self.nulled_frames[:, column].any())
        )

    def source_indices_nulled_in_all(
        self, frames: NDArray[np.bool_], applied_null_frames: NDArray[np.bool_]
    ) -> tuple[int, ...]:
        """Interferers whose null was applied (``applied_null_frames``, shaped as
        ``nulled_frames``) in every one of ``frames``; none when ``frames`` is empty,
        because then nothing was shown to be nulled."""
        if not frames.any():
            return ()
        nulled_in_all = applied_null_frames[frames].all(axis=0)
        return tuple(index for column, index in enumerate(self.ranked_interferer_indices) if nulled_in_all[column])


def plan_target_nulls(
    *,
    target_index: int,
    source_ids: tuple[str, ...],
    active_frames: NDArray[np.bool_],
    output_frames: NDArray[np.bool_],
    positions_per_frame: NDArray[np.float64],
    max_nulls: int,
    min_null_angular_separation_deg: float,
    must_null_source_ids: frozenset[str] = frozenset(),
    min_must_null_angular_separation_deg: float = 0.0,
) -> TargetNullPlan:
    """``active_frames`` (S, T); ``output_frames`` (T,) frames the target stem is computed in;
    ``positions_per_frame`` (S, T, 3) centroid-relative source positions."""
    target_active = active_frames[target_index]
    interferers = [index for index in range(len(source_ids)) if index != target_index]
    ranked = sorted(
        interferers,
        key=lambda index: (
            source_ids[index] not in must_null_source_ids,
            -int(np.count_nonzero(active_frames[index] & target_active)),
            source_ids[index],
        ),
    )
    frame_count = active_frames.shape[1]
    if not ranked:
        return TargetNullPlan((), np.zeros((frame_count, 0), dtype=bool), ())
    ranked_array = np.asarray(ranked)
    must_null = np.array([source_ids[index] in must_null_source_ids for index in ranked], dtype=bool)
    candidate = (active_frames[ranked_array].T | must_null) & output_frames[:, None]
    separation = np.stack(
        [angular_separation_deg(positions_per_frame[target_index], positions_per_frame[index]) for index in ranked],
        axis=1,
    )
    minimum_separation_deg = np.where(
        must_null, max(min_must_null_angular_separation_deg, min_null_angular_separation_deg), min_null_angular_separation_deg
    )
    too_close = candidate & (separation < minimum_separation_deg)
    eligible = candidate & ~too_close
    nulled = eligible & (np.cumsum(eligible, axis=1) <= max_nulls)
    over_budget = eligible & ~nulled
    dropped: list[DroppedNull] = []
    for column, index in enumerate(ranked):
        for reason, mask in (
            (DroppedNullReason.TOO_CLOSE_TO_TARGET, too_close[:, column]),
            (DroppedNullReason.NULL_BUDGET_EXCEEDED, over_budget[:, column]),
        ):
            affected = mask & target_active
            if not affected.any():
                continue
            dropped.append(
                DroppedNull(
                    interferer_source_id=source_ids[index],
                    reason=reason,
                    angular_separation_deg=float(np.median(separation[affected, column])),
                    affected_frame_count=int(np.count_nonzero(affected)),
                )
            )
    return TargetNullPlan(tuple(ranked), nulled, tuple(dropped))
