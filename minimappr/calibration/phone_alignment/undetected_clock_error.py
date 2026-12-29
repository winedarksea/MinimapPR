"""How far one unnoticed mistake could shift each phone's clock.

The fit's covariance trusts the stated accuracies. One blocked direct sound or
one misplaced station is no small error, and only redundancy can expose it. So
each such mistake is allowed for in turn, by loosening its prior by a configured
amount, and the growth of a clock's uncertainty is the part of the mistake that
nothing else holds back: all of it for a clock on a single path, little where
other paths pin the clock.

This also covers what counting a phone's own paths would miss: a phone tied to
GPS time only through another phone, and two paths in similar directions that a
wrong tape shifts alike.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.clock_position_model import ClockPositionModel


@dataclass(frozen=True, slots=True)
class UndetectedClockError:
    std_s: float  # of the worst one
    causes: tuple[str, ...]  # every single mistake that would go unnoticed


def _possible_mistakes(model: ClockPositionModel, excess_path_m: float) -> Iterator[tuple[str, NDArray[np.float64]]]:
    """(what went wrong, prior widths that allow for it)."""

    def loosened(blocks: list[slice], extra_std: float) -> NDArray[np.float64]:
        prior_std = model.prior_std.copy()
        for block in blocks:
            prior_std[block] = np.hypot(prior_std[block], extra_std)
        return prior_std

    # An obstacle stands in both directions of a pair of phones.
    links: dict[tuple[str, ...], list[slice]] = {}
    for emitter_id, receiver_id in model.path_keys():
        link = tuple(sorted((emitter_id, receiver_id)))
        links.setdefault(link, []).append(model.block("path", emitter_id, receiver_id))
    for (first, second), blocks in links.items():
        yield f"a blocked direct sound between {first} and {second}", loosened(blocks, excess_path_m / model.speed_of_sound_mps)
    for station_id in model.station_ids():
        yield f"a wrong position of {station_id}", loosened([model.block("position", station_id)], excess_path_m)


def undetected_clock_errors(
    model: ClockPositionModel, values: NDArray[np.float64], config: ClockSolveConfig
) -> Mapping[tuple[str, int], UndetectedClockError]:
    """(phone, clock stretch) -> what a single unnoticed mistake could add; checked clocks are absent."""
    clocks = {
        (phone_id, segment): model.block("clock", phone_id, segment).start
        for phone_id in model.phone_ids
        for segment in model.clock_segments(phone_id)
    }
    fitted = np.diag(model.covariance(values))
    limit_s = config.unchecked_clock_error_fraction * config.undetected_excess_path_std_m / model.speed_of_sound_mps
    worst: dict[tuple[str, int], UndetectedClockError] = {}
    for cause, prior_std in _possible_mistakes(model, config.undetected_excess_path_std_m):
        allowed = np.diag(model.covariance(values, prior_std))
        for key, index in clocks.items():
            hidden_s = float(np.sqrt(max(allowed[index] - fitted[index], 0.0)))
            if hidden_s > limit_s:
                known = worst.get(key, UndetectedClockError(0.0, ()))
                worst[key] = UndetectedClockError(max(hidden_s, known.std_s), (*known.causes, cause))
    return worst
