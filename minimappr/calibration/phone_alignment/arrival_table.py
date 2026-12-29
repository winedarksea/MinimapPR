"""Every sweep's direct-path arrival at every receiver, with mistimed ones removed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import ArrivalTimingConfig, PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.direct_path_timing import DirectPathTimer
from minimappr.calibration.phone_alignment.prepared_phone import PreparedPhone
from minimappr.calibration.phone_alignment.sweep_identification import SweepIdentification
from minimappr.calibration.phone_alignment.tetra_receivers import BundleReceiver

_MAD_TO_STD = 1.4826


@dataclass(frozen=True, slots=True)
class SweepArrival:
    """One sweep at one receiver.

    ``time_s`` is GPS-timeline seconds at a bundle node; at a phone it is
    capture sample / nominal rate, i.e. the phone's own uncorrected clock.
    """

    emitter_id: str
    emission_index: int
    receiver_id: str
    time_s: float
    std_s: float
    segment: int = 0  # phone receivers: continuous capture stretch; bundle nodes: boot
    # Bundle nodes: each channel's arrival, same timeline (``time_s`` is their mean).
    channel_times_s: tuple[float, ...] = ()


def _node_arrival(
    node: BundleReceiver, timer: DirectPathTimer, expected_time_s: float, emitter_id: str, emission_index: int
) -> SweepArrival | None:
    """Mean over the microphones: exact for the array centre, whatever its heading or channel order."""
    index = node.frame_at_time(expected_time_s)
    if index is None:
        return None
    coarse = node.frame_first_samples[index] + (expected_time_s - node.frame_start_seconds[index]) * node.sample_rate_hz
    times, stds, segments = [], [], set()
    for channel in node.audio:
        arrival = timer.time_sweep(channel, coarse)
        time_s = None if arrival is None else node.time_at_sample(arrival.first_sample)
        if arrival is None or time_s is None:
            return None
        times.append(time_s)
        stds.append(arrival.std_samples / node.sample_rate_hz)
        segments.add(node.segment_at_sample(arrival.first_sample))
    if len(segments) != 1:
        return None  # the node restarted between two microphones' arrivals
    # Outdoor noise is alike at mics 5 cm apart: averaging them does not reduce it.
    std_s = float(np.sqrt(np.mean(np.square(stds))))
    return SweepArrival(emitter_id, emission_index, node.node_id, float(np.mean(times)), std_s, segments.pop(), tuple(times))


def _pair_trend_outliers(own_s: NDArray[np.float64], heard_s: NDArray[np.float64], factor: float, floor_s: float):
    """(outlier mask, scatter): nothing moves, so heard minus own time is a straight line."""
    difference = heard_s - own_s
    if own_s.shape[0] < 3:
        return np.zeros(own_s.shape[0], dtype=bool), 0.0
    i, j = np.triu_indices(own_s.shape[0], k=1)
    slope = float(np.median((difference[j] - difference[i]) / (own_s[j] - own_s[i])))
    residual = difference - slope * own_s
    residual -= np.median(residual)
    scatter = _MAD_TO_STD * float(np.median(np.abs(residual)))
    return np.abs(residual) > max(factor * scatter, floor_s), scatter


def _clean_pair(
    arrivals: list[SweepArrival], emitter: PreparedPhone, config: PhoneAlignmentConfig
) -> tuple[list[SweepArrival], int]:
    """Drop mistimed sweeps of one path; raise the stated noise to the scatter actually seen."""
    kept: list[SweepArrival] = []
    dropped = 0
    rate = emitter.run.sample_rate_hz
    groups: dict[tuple[int, int | None], list[SweepArrival]] = {}
    for arrival in arrivals:
        own = emitter.own_arrivals.get(arrival.emission_index)
        if own is None:
            kept.append(arrival)
            continue
        groups.setdefault((arrival.segment, emitter.segment_of(own.first_sample)), []).append(arrival)
    for group in groups.values():
        own_s = np.asarray([emitter.own_arrivals[item.emission_index].first_sample / rate for item in group])
        heard_s = np.asarray([item.time_s for item in group])
        outlier, scatter = _pair_trend_outliers(
            own_s, heard_s, config.solve.sweep_outlier_mad_factor, config.solve.sweep_outlier_floor_seconds
        )
        dropped += int(np.count_nonzero(outlier))
        kept += [replace(item, std_s=max(item.std_s, scatter)) for item, bad in zip(group, outlier) if not bad]
    return kept, dropped


def _hidden_by_other_phones(
    expected_s: float, duration_s: float, other_sweeps_s: Sequence[tuple[float, float]], config: ArrivalTimingConfig
) -> bool:
    """True when another phone's (start, duration) sweep or its echoes overlap this one.

    On a common period the overlap repeats every time, so it shifts the arrival
    by a constant that no scatter test can see.
    """
    return any(
        start_s - duration_s < expected_s < start_s + other_duration_s + config.overlapping_echo_seconds
        for start_s, other_duration_s in other_sweeps_s
    )


def build_arrival_table(
    nodes: Sequence[BundleReceiver],
    phones: Mapping[str, PreparedPhone],
    identification: SweepIdentification,
    reference_time_ns: int,
    config: PhoneAlignmentConfig,
) -> tuple[list[SweepArrival], int]:
    """(arrivals, number dropped as mistimed or hidden). Only identified phones are timed."""
    offsets_s = identification.unsure_offset_s_by_phone | identification.offset_s_by_phone
    playing = {phone_id: phone for phone_id, phone in phones.items() if phone_id in offsets_s}
    phones = {phone_id: phone for phone_id, phone in phones.items() if phone_id in identification.offset_s_by_phone}
    table: list[SweepArrival] = []
    dropped_total = 0
    timers: dict[tuple, DirectPathTimer] = {}

    def timer_for(emitter: PreparedPhone, rate: int) -> DirectPathTimer:
        key = (emitter.run.sweep, rate)
        if key not in timers:
            timers[key] = DirectPathTimer(emitter.run.sweep, rate, config.timing)
        return timers[key]

    own_times_s = {
        phone_id: {
            index: phone.coarse_time_s(own.first_sample, reference_time_ns) + offsets_s[phone_id]
            for index, own in sorted(phone.own_arrivals.items())
        }
        for phone_id, phone in playing.items()
    }

    def expected_times_s(emitter_id: str, receiver_id: str) -> dict[int, float]:
        if emitter_id == receiver_id:
            return own_times_s[emitter_id]
        match = identification.matches.get(emitter_id, {}).get(receiver_id)
        typical_s = 0.0 if match is None else float(match.median_residual_s or 0.0)
        flight_s = (
            float(np.linalg.norm(positions_m[receiver_id] - positions_m[emitter_id])) / identification.speed_of_sound_mps
        )
        return {index: time_s + flight_s + typical_s for index, time_s in own_times_s[emitter_id].items()}

    positions_m = {node.node_id: node.position_m for node in nodes}
    positions_m |= {phone_id: phone.placement.position_m for phone_id, phone in playing.items()}

    for emitter_id, emitter in phones.items():
        rate = emitter.run.sample_rate_hz
        for index, own in emitter.own_arrivals.items():
            segment = emitter.segment_of(own.first_sample)
            if segment is not None:
                table.append(
                    SweepArrival(emitter_id, index, emitter_id, own.first_sample / rate, own.std_samples / rate, segment)
                )
        for receiver_id in identification.matches[emitter_id]:
            arrivals: list[SweepArrival] = []
            node = next((item for item in nodes if item.node_id == receiver_id), None)
            listener = phones.get(receiver_id)
            if node is None and listener is None:
                continue  # that phone was not identified
            other_sweeps_s = [
                (time_s, other.run.sweep.duration_s)
                for other_id, other in playing.items()
                if other_id != emitter_id
                for time_s in expected_times_s(other_id, receiver_id).values()
            ]
            for index, expected in expected_times_s(emitter_id, receiver_id).items():
                if _hidden_by_other_phones(expected, emitter.run.sweep.duration_s, other_sweeps_s, config.timing):
                    dropped_total += 1
                    continue
                if node is not None:
                    arrival = _node_arrival(node, timer_for(emitter, node.sample_rate_hz), expected, emitter_id, index)
                else:
                    listener_rate = listener.run.sample_rate_hz
                    coarse = listener.sample_at_coarse_time(
                        expected - identification.offset_s_by_phone[receiver_id], reference_time_ns
                    )
                    timed = timer_for(emitter, listener_rate).time_sweep(listener.run.samples, coarse)
                    segment = None if timed is None else listener.segment_of(timed.first_sample)
                    arrival = (
                        None
                        if timed is None or segment is None
                        else SweepArrival(
                            emitter_id,
                            index,
                            receiver_id,
                            timed.first_sample / listener_rate,
                            timed.std_samples / listener_rate,
                            segment,
                        )
                    )
                if arrival is not None:
                    arrivals.append(arrival)
            kept, dropped = _clean_pair(arrivals, emitter, config)
            dropped_total += dropped
            if len(kept) >= config.solve.minimum_shared_sweeps:
                table += kept
    return table, dropped_total
