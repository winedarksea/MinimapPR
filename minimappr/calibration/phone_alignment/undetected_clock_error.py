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


def _possible_mistakes(model: ClockPositionModel, excess_path_m: float) -> Iterator[tuple[str, list[slice], float]]:
    """(what went wrong, the unknowns it moves together, by how much: 1 sigma)."""
    # An obstacle stands in both directions of a pair of phones.
    links: dict[tuple[str, ...], list[slice]] = {}
    for emitter_id, receiver_id in model.path_keys():
        link = tuple(sorted((emitter_id, receiver_id)))
        links.setdefault(link, []).append(model.block("path", emitter_id, receiver_id))
    for (first, second), blocks in links.items():
        yield f"a blocked direct sound between {first} and {second}", blocks, excess_path_m / model.speed_of_sound_mps
    for station_id in model.station_ids():
        yield f"a wrong position of {station_id}", [model.block("position", station_id)], excess_path_m


def _growth_of_uncertainty(
    model: ClockPositionModel, values: NDArray[np.float64], fitted: NDArray[np.float64], blocks: list[slice], size: float
) -> NDArray[np.float64]:
    """Per unknown: how much less certain a fit that allows for the mistake would be."""
    prior_std = model.prior_std.copy()
    for block in blocks:
        prior_std[block] = np.hypot(prior_std[block], size)
    return np.sqrt(np.maximum(np.diag(model.covariance(values, prior_std)) - np.diag(fitted), 0.0))


def _shift_by_mistake(
    model: ClockPositionModel, fitted: NDArray[np.float64], blocks: list[slice], size: float
) -> NDArray[np.float64]:
    """Per unknown: how far this fit, which does not allow for the mistake, is moved by it.

    A prior mean wrong by d moves the least-squares solution by
    covariance * d / prior variance. The directions of a position add as
    squares; the two directions of one blocked link move together.
    """
    by_direction = [fitted[:, block] / model.prior_std[block] ** 2 for block in blocks]
    return size * np.linalg.norm(np.sum(by_direction, axis=0), axis=1)


def undetected_clock_errors(
    model: ClockPositionModel, values: NDArray[np.float64], config: ClockSolveConfig, *, arrivals_hint_at_mistake: bool
) -> Mapping[tuple[str, int], UndetectedClockError]:
    """(phone, clock stretch) -> what a single unnoticed mistake could add; checked clocks are absent.

    ``arrivals_hint_at_mistake``: the arrivals fit poorly, so one was probably
    made. Then no clock is checked, and what counts is how far it moved this fit.
    """
    clocks = {
        (phone_id, segment): model.block("clock", phone_id, segment).start
        for phone_id in model.phone_ids
        for segment in model.clock_segments(phone_id)
    }
    fitted = model.covariance(values)
    limit_s = config.unchecked_clock_error_fraction * config.undetected_excess_path_std_m / model.speed_of_sound_mps
    worst: dict[tuple[str, int], UndetectedClockError] = {}
    for cause, blocks, size in _possible_mistakes(model, config.undetected_excess_path_std_m):
        if arrivals_hint_at_mistake:
            limit_s, hidden_s = 0.0, _shift_by_mistake(model, fitted, blocks, size)
        else:
            hidden_s = _growth_of_uncertainty(model, values, fitted, blocks, size)
        for key, index in clocks.items():
            if hidden_s[index] > limit_s:
                known = worst.get(key, UndetectedClockError(0.0, ()))
                worst[key] = UndetectedClockError(max(float(hidden_s[index]), known.std_s), (*known.causes, cause))
    return worst


def position_shift_by_mistake_m(
    model: ClockPositionModel, values: NDArray[np.float64], config: ClockSolveConfig
) -> dict[str, float]:
    """Phone -> how far, horizontally, the worst single mistake would move it."""
    fitted = model.covariance(values)
    shifts = [
        _shift_by_mistake(model, fitted, blocks, size)
        for _, blocks, size in _possible_mistakes(model, config.undetected_excess_path_std_m)
    ]
    return {
        phone_id: max(float(shift[model.block("position", phone_id)][:2].max()) for shift in shifts)
        for phone_id in model.phone_ids
    }
