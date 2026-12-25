"""How much a pair-residual RMS understates the timing noise behind a solved position.

``M`` microphones give up to ``M (M - 1) / 2`` pair delays but only ``M - 1``
independent ones, and the position fit uses up three of those. Averaging the
squared residuals over every pair therefore states too little noise, most of
all for few microphones. Mirrored in ``minimappr-core``
``tdoa_solver::cartesian_solve_quality``.
"""

from __future__ import annotations

import math

_POSITION_UNKNOWNS = 3


def independent_delay_noise_scale(sensor_count: int) -> float:
    """Factor from residual RMS to timing standard deviation for a 3-D solve.

    Four microphones leave nothing to estimate noise from; they count as one
    spare delay so the factor stays finite.
    """
    independent_delays = max(sensor_count - 1, 1)
    spare_delays = max(independent_delays - _POSITION_UNKNOWNS, 1)
    return math.sqrt(independent_delays / spare_delays)
