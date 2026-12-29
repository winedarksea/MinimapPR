"""Joint least-squares model of phone clocks, positions, play times and the air.

Unknowns and what is known about them before any sound:

==================  =====================================================
play time           nothing: one free time per sweep. The app's requested
                    play time is never used; the phone's own recording ties
                    the sweep to its clock.
phone clock         offset per continuous stretch: nothing. Rate offset and
                    its slow change: wide priors.
positions           bundle nodes and phones: their stated accuracy.
speaker offset      speaker minus microphone of each phone: stated or its
                    typical size in any direction.
own path            speaker-to-own-microphone distance.
path bias           one per phone-receiver path (reflections, responses);
                    fixed in a session, so it does not average out.
node clock          one bias per boot of a bundle node, sized by its clock error.
air                 sound speed and horizontal wind.
==================  =====================================================

Everything uncertain is an unknown with a prior, so the covariance of the
solution is the full error budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.arrival_table import SweepArrival

PARTS_PER_MILLION = 1e-6
SECONDS_PER_MINUTE = 60.0


@dataclass(frozen=True, slots=True)
class StationPrior:
    position_m: NDArray[np.float64]
    std_m: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PhonePrior(StationPrior):
    own_path_m: float
    own_path_std_m: float
    speaker_offset_m: NDArray[np.float64]
    speaker_offset_std_m: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NodePrior(StationPrior):
    clock_std_s: float
    # Per boot of the node, where they differ: a restarted clock has a new error.
    clock_std_s_by_segment: Mapping[int, float] = field(default_factory=dict)

    def segment_clock_std_s(self, segment: int) -> float:
        return self.clock_std_s_by_segment.get(segment, self.clock_std_s)


@dataclass(frozen=True, slots=True)
class LeastSquaresSolution:
    values: NDArray[np.float64]
    covariance: NDArray[np.float64]
    cost: float  # total chi-square, priors included
    arrival_cost: float
    converged: bool


class ClockPositionModel:
    """Parameter layout, residuals and Jacobian for one set of arrivals."""

    def __init__(
        self,
        arrivals: Sequence[SweepArrival],
        nodes: Mapping[str, NodePrior],
        phones: Mapping[str, PhonePrior],
        speed_of_sound_mps: float,
        speed_of_sound_std_mps: float,
        config: ClockSolveConfig,
        *,
        path_bias_std_s: float | None = None,
    ) -> None:
        self.arrivals = list(arrivals)
        self.config = config
        self.speed_of_sound_mps = speed_of_sound_mps
        self._blocks: dict[tuple, slice] = {}
        self._prior_mean: list[float] = []
        self._prior_std: list[float] = []
        bias_std = config.path_bias_std_seconds if path_bias_std_s is None else path_bias_std_s
        free = np.inf
        for node_id, node in nodes.items():
            self._add(("position", node_id), node.position_m, node.std_m)
        self.phone_ids = list(phones)
        rate_change_std = config.sample_rate_change_std_ppm_per_minute * PARTS_PER_MILLION / SECONDS_PER_MINUTE
        for phone_id, phone in phones.items():
            self._add(("position", phone_id), phone.position_m, phone.std_m)
            self._add(("speaker", phone_id), phone.speaker_offset_m, phone.speaker_offset_std_m)
            self._add(("own_path", phone_id), [phone.own_path_m], [phone.own_path_std_m])
            self._add(
                ("rate", phone_id),
                [0.0, 0.0],
                [config.sample_rate_offset_std_ppm * PARTS_PER_MILLION, rate_change_std],
            )
        self._add(("air",), [0.0, 0.0, 0.0], [speed_of_sound_std_mps, *[config.horizontal_wind_std_mps] * 2])
        for arrival in self.arrivals:
            if arrival.receiver_id in phones:
                self._add_once(("clock", arrival.receiver_id, arrival.segment), free)
            else:
                node_clock_std_s = nodes[arrival.receiver_id].segment_clock_std_s(arrival.segment)
                self._add_once(("node_clock", arrival.receiver_id, arrival.segment), node_clock_std_s)
            if arrival.receiver_id != arrival.emitter_id:
                self._add_once(("path", arrival.emitter_id, arrival.receiver_id), bias_std)
            self._add_once(("play", arrival.emitter_id, arrival.emission_index), free)
        self.parameter_count = len(self._prior_mean)
        self.prior_mean = np.asarray(self._prior_mean)
        self.prior_std = np.asarray(self._prior_std)
        self._std = np.asarray([arrival.std_s for arrival in self.arrivals])
        # Each phone's clock line is written about the middle of its arrivals,
        # where offset and rate errors are least correlated.
        self.clock_reference_s = {
            phone_id: float(np.mean([a.time_s for a in self.arrivals if a.receiver_id == phone_id] or [0.0]))
            for phone_id in phones
        }

    def _add(self, key: tuple, mean: Sequence[float], std: Sequence[float]) -> None:
        start = len(self._prior_mean)
        self._prior_mean += [float(value) for value in mean]
        self._prior_std += [float(value) for value in std]
        self._blocks[key] = slice(start, start + len(mean))

    def _add_once(self, key: tuple, std: float) -> None:
        if key not in self._blocks:
            self._add(key, [0.0], [std])

    def block(self, *key: object) -> slice:
        return self._blocks[tuple(key)]

    def has_block(self, *key: object) -> bool:
        return tuple(key) in self._blocks

    def path_keys(self) -> list[tuple[str, str]]:
        return [(key[1], key[2]) for key in self._blocks if key[0] == "path"]

    def station_ids(self) -> list[str]:
        return [key[1] for key in self._blocks if key[0] == "position"]

    def clock_segments(self, phone_id: str) -> list[int]:
        return sorted(key[2] for key in self._blocks if key[0] == "clock" and key[1] == phone_id)

    def with_positions(self, positions_m: Mapping[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        """Starting values: priors, with these station positions instead."""
        start = self.prior_mean.copy()
        for station_id, position in positions_m.items():
            start[self.block("position", station_id)] = position
        return start

    def _flight(self, values: NDArray[np.float64], arrival: SweepArrival):
        """(flight time, d/d receiver position, d/d air)."""
        emitter = values[self.block("position", arrival.emitter_id)] + values[self.block("speaker", arrival.emitter_id)]
        path = values[self.block("position", arrival.receiver_id)] - emitter
        distance = max(float(np.linalg.norm(path)), 1e-6)
        unit = path / distance
        speed_change, wind_east, wind_north = values[self.block("air")]
        speed = self.speed_of_sound_mps + speed_change + wind_east * unit[0] + wind_north * unit[1]
        by_speed = -distance / speed**2
        return distance / speed, unit / speed, by_speed * np.asarray([1.0, unit[0], unit[1]])

    def residuals_and_jacobian(self, values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Received time on the GPS timeline minus (play time + flight + biases), over its std."""
        count = len(self.arrivals)
        residual = np.zeros(count)
        jacobian = np.zeros((count, self.parameter_count))
        for row, arrival in enumerate(self.arrivals):
            play = self.block("play", arrival.emitter_id, arrival.emission_index)
            received = arrival.time_s
            line = jacobian[row]
            if ("clock", arrival.receiver_id, arrival.segment) in self._blocks:
                clock = self.block("clock", arrival.receiver_id, arrival.segment)
                rate = self.block("rate", arrival.receiver_id)
                elapsed = arrival.time_s - self.clock_reference_s[arrival.receiver_id]
                received += values[clock.start] + values[rate.start] * elapsed
                received += 0.5 * values[rate.start + 1] * elapsed**2
                line[clock.start] = 1.0
                line[rate] = [elapsed, 0.5 * elapsed**2]
            else:
                node_clock = self.block("node_clock", arrival.receiver_id, arrival.segment)
                received += values[node_clock.start]
                line[node_clock.start] = 1.0
            predicted = values[play.start]
            line[play.start] = -1.0
            if arrival.receiver_id == arrival.emitter_id:
                own = self.block("own_path", arrival.emitter_id)
                predicted += values[own.start] / self.speed_of_sound_mps
                line[own.start] = -1.0 / self.speed_of_sound_mps
            else:
                flight, by_receiver, by_air = self._flight(values, arrival)
                bias = self.block("path", arrival.emitter_id, arrival.receiver_id)
                predicted += flight + values[bias.start]
                line[bias.start] = -1.0
                line[self.block("position", arrival.receiver_id)] -= by_receiver
                line[self.block("position", arrival.emitter_id)] += by_receiver
                line[self.block("speaker", arrival.emitter_id)] += by_receiver
                line[self.block("air")] -= by_air
            residual[row] = received - predicted
        return residual / self._std, jacobian / self._std[:, None]

    def _consistent_times(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Fill play times and clock offsets (free, and linear) from the other values."""
        residual, jacobian = self.residuals_and_jacobian(values)
        free = np.flatnonzero(np.isinf(self.prior_std))
        correction = np.linalg.lstsq(jacobian[:, free], -residual, rcond=None)[0]
        filled = values.copy()
        filled[free] += correction
        return filled

    def solve(self, start: NDArray[np.float64]) -> LeastSquaresSolution:
        """Damped Gauss-Newton from ``start``; its free times are filled in first."""
        weight = np.where(np.isinf(self.prior_std), 0.0, 1.0 / self.prior_std)
        values = self._consistent_times(start)

        def evaluate(candidate: NDArray[np.float64]):
            residual, jacobian = self.residuals_and_jacobian(candidate)
            prior = weight * (candidate - self.prior_mean)
            return residual, jacobian, prior, float(residual @ residual + prior @ prior)

        residual, jacobian, prior, cost = evaluate(values)
        damping, converged = 1e-6, False
        for _ in range(self.config.maximum_iterations):
            normal = jacobian.T @ jacobian + np.diag(weight**2)
            gradient = jacobian.T @ residual + weight * prior
            scale = 1.0 / np.sqrt(np.diag(normal))
            scaled = normal * np.outer(scale, scale)
            step = -scale * np.linalg.solve(scaled + damping * np.eye(scaled.shape[0]), scale * gradient)
            trial = evaluate(values + step)
            if trial[3] <= cost + 1e-9:
                values = values + step
                improvement = cost - trial[3]
                residual, jacobian, prior, cost = trial
                damping = max(damping * 0.1, 1e-12)
                if improvement < 1e-6:
                    converged = True
                    break
            else:
                damping *= 10.0
                if damping > 1e6:
                    break
        return LeastSquaresSolution(values, self.covariance(values), cost, float(residual @ residual), converged)

    def covariance(
        self, values: NDArray[np.float64], prior_std: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Of the solution at ``values``; ``prior_std`` asks what it would be with other prior widths."""
        prior_std = self.prior_std if prior_std is None else prior_std
        weight = np.where(np.isinf(prior_std), 0.0, 1.0 / prior_std)
        _, jacobian = self.residuals_and_jacobian(values)
        normal = jacobian.T @ jacobian + np.diag(weight**2)
        scale = 1.0 / np.sqrt(np.diag(normal))
        return np.linalg.pinv(normal * np.outer(scale, scale), hermitian=True) * np.outer(scale, scale)
