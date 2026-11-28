"""Two-point velocity initialisation for new constant-velocity tracks (use-case plan 3D).

A new track starts with zero velocity and a velocity variance of
``kalman_initial_velocity_variance`` (16 m^2/s^2, sigma 4 m/s). A 25 m/s drone
solved every 0.8 s is 20 m away at its second fix, so the zero-velocity
prediction gates it out and every fix births a new track. Two fixes are
enough to observe velocity, so with
``tracking_two_point_velocity_initialization_enabled``:

- birth pairing: a single-fix track's association gate widens by
  ``max_birth_speed_mps * dt`` (its velocity is unobserved, so the bound on a
  plausible target speed stands in for ``|v|``), for fixes at most
  ``max_pairing_seconds`` after it (``core/track_speed_aware_gate.py``);
- the second fix then seeds the Kalman state by two-point differencing
  (Bar-Shalom, "Estimation with Applications to Tracking", 5.5.3):
  ``x = p2``, ``v = (p2 - p1) / dt`` with
  ``P_pp = R2``, ``P_pv = R2 / dt``, ``P_vv = (R1 + R2) / dt^2 + q dt / 3``.
  The ``q dt / 3`` term is the white-noise-acceleration spread between the
  mean velocity over ``dt`` and the velocity at the second fix.

Two fixes very close in time give a velocity variance larger than the
zero-velocity prior's; then the ordinary Kalman update is the better estimate
and is used instead (see ``two_point_state_is_more_informative``).

Tracking runs in Python on both ingest paths; the Rust wildlife-tracking port
(``minimappr-core/src/wildlife_tracking``) mirrors only the default-off
behaviour, which this flag leaves unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Defaults for the two keys the integrator registers (see the 3D report).
# 30 m/s (108 km/h) covers survey / sport multirotors with margin over the
# 25 m/s gate scene. It is also the price: two unclassified sources closer than
# association_distance + speed * dt (32 m at 0.8 s) can pair, so it is kept no
# higher than needed (E6 birds 40 m apart must stay apart).
# 2 s covers one missed 0.8 s solve.
DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS = 30.0
DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS = 2.0
# Spread of the velocity averaged over dt vs the instantaneous velocity under
# the constant-velocity filter's white-noise acceleration: Var = q * dt / 3.
_MEAN_VELOCITY_PROCESS_NOISE_FRACTION = 1.0 / 3.0
_STATE_DIMENSION = 6
_POSITION_DIMENSION = 3


@dataclass(frozen=True, slots=True)
class TwoPointVelocityInitialisationConfig:
    enabled: bool = False
    max_birth_speed_mps: float = DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS
    max_pairing_seconds: float = DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS

    @classmethod
    def from_tracking_config(cls, tracking_config: object) -> "TwoPointVelocityInitialisationConfig":
        """Read from a ``TrackingConfig`` (or Settings). The bound keys default
        here until the integrator projects them into ``TrackingConfig``."""
        return cls(
            enabled=bool(getattr(tracking_config, "tracking_two_point_velocity_initialization_enabled", False)),
            max_birth_speed_mps=float(
                getattr(
                    tracking_config,
                    "tracking_two_point_velocity_initialization_max_birth_speed_mps",
                    DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS,
                )
            ),
            max_pairing_seconds=float(
                getattr(
                    tracking_config,
                    "tracking_two_point_velocity_initialization_max_pairing_seconds",
                    DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS,
                )
            ),
        )

    def birth_gate_widening_m(self, dt_seconds: float) -> float:
        """Extra gate radius for a single-fix track ``dt_seconds`` after its fix."""
        if not self.enabled or dt_seconds <= 0.0 or dt_seconds > self.max_pairing_seconds:
            return 0.0
        return self.max_birth_speed_mps * dt_seconds


@dataclass(frozen=True, slots=True)
class TwoPointKalmanState:
    mean: np.ndarray  # (6,): [x, y, z, vx, vy, vz]
    covariance: np.ndarray  # (6, 6)


def two_point_kalman_state(
    *,
    first_position_m: np.ndarray,
    first_covariance_m2: np.ndarray,
    second_position_m: np.ndarray,
    second_covariance_m2: np.ndarray,
    dt_seconds: float,
    process_noise: float,
) -> TwoPointKalmanState | None:
    """Constant-velocity state at the second fix; ``None`` for a non-positive
    ``dt`` or non-finite inputs (the caller then runs its ordinary update)."""
    if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
        return None
    first_position = np.asarray(first_position_m, dtype=np.float64)
    second_position = np.asarray(second_position_m, dtype=np.float64)
    first_covariance = np.asarray(first_covariance_m2, dtype=np.float64)
    second_covariance = np.asarray(second_covariance_m2, dtype=np.float64)
    inputs = (first_position, second_position, first_covariance, second_covariance)
    if not all(np.all(np.isfinite(value)) for value in inputs):
        return None
    mean = np.empty(_STATE_DIMENSION, dtype=np.float64)
    mean[:_POSITION_DIMENSION] = second_position
    mean[_POSITION_DIMENSION:] = (second_position - first_position) / dt_seconds
    position_velocity_covariance = second_covariance / dt_seconds
    velocity_covariance = (first_covariance + second_covariance) / (dt_seconds * dt_seconds)
    velocity_covariance = velocity_covariance + np.eye(_POSITION_DIMENSION) * (
        max(process_noise, 0.0) * dt_seconds * _MEAN_VELOCITY_PROCESS_NOISE_FRACTION
    )
    covariance = np.block(
        [
            [second_covariance, position_velocity_covariance],
            [position_velocity_covariance.T, velocity_covariance],
        ]
    )
    return TwoPointKalmanState(mean=mean, covariance=0.5 * (covariance + covariance.T))


def two_point_state_is_more_informative(state: TwoPointKalmanState, initial_velocity_variance: float) -> bool:
    """Whether the differenced velocity beats the zero-velocity prior (smaller
    total velocity variance). Fails for two fixes very close in time."""
    velocity_variance_trace = float(np.trace(state.covariance[_POSITION_DIMENSION:, _POSITION_DIMENSION:]))
    return velocity_variance_trace < _POSITION_DIMENSION * float(initial_velocity_variance)
