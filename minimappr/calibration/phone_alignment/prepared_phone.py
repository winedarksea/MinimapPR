"""One phone ready for alignment: its own sweeps timed in its own recording, its breaks, its priors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.approximate_phone_clock import ApproximatePhoneClock
from minimappr.calibration.phone_alignment.capture_breaks import (
    CaptureBreak,
    breaks_from_gap_events,
    breaks_from_own_sweep_intervals,
    breaks_from_timestamps,
    merge_overlapping_breaks,
    segment_index_of,
)
from minimappr.calibration.phone_alignment.direct_path_timing import DirectPathArrival, DirectPathTimer
from minimappr.calibration.phone_alignment.phone_run_folder import PhoneRunFolder
from minimappr.calibration.phone_alignment.session_description import PhonePlacementPrior, PhoneSessionEntry
from minimappr.calibration.phone_alignment.sweep_detection import CoarseDetection, detect_sweeps


class PhoneNotUsableError(ValueError):
    """This phone cannot be aligned; the message is the reason given to the operator."""


@dataclass(frozen=True, slots=True)
class PreparedPhone:
    node_id: str
    entry: PhoneSessionEntry
    run: PhoneRunFolder
    placement: PhonePlacementPrior
    breaks: tuple[CaptureBreak, ...]
    approximate_clock: ApproximatePhoneClock
    # emission index -> its arrival at this phone's own microphone
    own_arrivals: Mapping[int, DirectPathArrival]
    # Sweep-like sounds that are not this phone's own.
    remote_detections: tuple[CoarseDetection, ...]

    def segment_of(self, sample: float) -> int | None:
        return segment_index_of(sample, self.breaks)

    def _nano_time_at_reference(self, reference_time_ns: int) -> int:
        if self.run.wall_minus_nano_ns is not None:
            return reference_time_ns - self.run.wall_minus_nano_ns
        # No wall time: seconds since the recording's first timestamp, with an arbitrary origin.
        return self.run.capture_timestamps[0].nano_time

    def coarse_time_s(self, sample: float, reference_time_ns: int) -> float:
        """Phone wall time after the reference, in seconds; see ``_nano_time_at_reference`` without one."""
        nano = self.approximate_clock.nano_time_at_sample(sample)
        return (nano - self._nano_time_at_reference(reference_time_ns)) / 1e9

    def sample_at_coarse_time(self, seconds: float, reference_time_ns: int) -> float:
        return self.approximate_clock.sample_at_nano_time(seconds * 1e9 + self._nano_time_at_reference(reference_time_ns))


def _own_coarse_samples(
    run: PhoneRunFolder,
    clock: ApproximatePhoneClock,
    detections: list[CoarseDetection],
    half_window_samples: float,
) -> dict[int, float]:
    """Each played sweep's loudest detection near its logged play time."""
    samples = np.asarray([detection.first_sample for detection in detections])
    strengths = np.asarray([detection.peak_to_noise for detection in detections])
    located: dict[int, float] = {}
    for sweep in run.played_sweeps:
        expected = clock.sample_at_nano_time(sweep.target_nano_time)
        near = np.flatnonzero(np.abs(samples - expected) <= half_window_samples) if samples.size else np.zeros(0, int)
        if near.size:
            located[sweep.emission_index] = float(samples[near[np.argmax(strengths[near])]])
    return located


def _time_own_sweeps(
    run: PhoneRunFolder, coarse: Mapping[int, float], breaks: tuple[CaptureBreak, ...], timer: DirectPathTimer
) -> dict[int, DirectPathArrival]:
    arrivals: dict[int, DirectPathArrival] = {}
    for emission_index, coarse_sample in coarse.items():
        arrival = timer.time_sweep(run.samples, coarse_sample)
        if arrival is not None and segment_index_of(arrival.first_sample, breaks) is not None:
            arrivals[emission_index] = arrival
    return arrivals


def prepare_phone(
    entry: PhoneSessionEntry, run: PhoneRunFolder, placement: PhonePlacementPrior, config: PhoneAlignmentConfig
) -> PreparedPhone:
    rate = run.sample_rate_hz
    if not run.played_sweeps:
        raise PhoneNotUsableError("the phone logged no played sweeps")
    breaks = breaks_from_timestamps(run.capture_timestamps, rate, config.recording)
    breaks += breaks_from_gap_events(run.events, breaks, rate, config.recording)
    merged = merge_overlapping_breaks(breaks)
    clock = ApproximatePhoneClock(run.capture_timestamps, merged, rate, run.samples.shape[0])
    detections = detect_sweeps(run.samples[None, :], rate, run.sweep, config.detection)
    coarse = _own_coarse_samples(
        run, clock, detections, config.recording.own_sweep_search_half_window_seconds * rate
    )
    timer = DirectPathTimer(run.sweep, rate, config.timing)
    own = _time_own_sweeps(run, coarse, merged, timer)
    if len(own) < config.solve.minimum_shared_sweeps:
        cut_short = run.missing_end_seconds >= config.recording.reported_missing_end_seconds
        raise PhoneNotUsableError(
            f"only {len(own)} of {len(run.played_sweeps)} played sweeps are audible in the phone's own recording"
            + (f", which lacks its last {run.missing_end_seconds:.0f} s" if cut_short else "")
        )
    ordered = sorted(own)
    frames = {sweep.emission_index: sweep.output_frame_index for sweep in run.played_sweeps}
    own_samples: NDArray[np.float64] = np.asarray([own[index].first_sample for index in ordered])
    slip_breaks, mistimed = breaks_from_own_sweep_intervals(
        np.asarray([frames[index] for index in ordered], dtype=np.float64), own_samples, rate, config.recording
    )
    # A slip next to a loss already located is that loss.
    new_breaks = [
        item
        for item in slip_breaks
        if not any(known.first_sample < item.last_sample and known.last_sample > item.first_sample for known in merged)
    ]
    if new_breaks:
        merged = merge_overlapping_breaks([*merged, *new_breaks])
    own = {index: own[index] for index, bad in zip(ordered, mistimed) if not bad}
    echo_samples = config.identification.echo_window_seconds * rate
    lead_samples = config.timing.search_before_seconds * rate
    remote = tuple(
        detection
        for detection in detections
        if not any(-lead_samples <= detection.first_sample - sample <= echo_samples for sample in coarse.values())
    )
    return PreparedPhone(
        node_id=entry.node_id,
        entry=entry,
        run=run,
        placement=placement,
        breaks=merged,
        approximate_clock=clock,
        own_arrivals=own,
        remote_detections=remote,
    )
