"""From a tetra bundle and phone run folders to phone clocks on GPS time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.ground_truth_events import site_frame_from_manifest
from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig, PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.arrival_table import SweepArrival, build_arrival_table
from minimappr.calibration.phone_alignment.clock_position_model import NodePrior, PhonePrior
from minimappr.calibration.phone_alignment.clock_position_solve import SessionPriors, SessionSolution, solve_session
from minimappr.calibration.phone_alignment.phone_run_folder import PhoneRunFolderError, load_phone_run_folder
from minimappr.calibration.phone_alignment.prepared_phone import PhoneNotUsableError, PreparedPhone, prepare_phone
from minimappr.calibration.phone_alignment.session_description import (
    PhonePlacementPrior,
    PhoneSessionEntry,
    phone_placement_prior,
)
from minimappr.calibration.phone_alignment.session_sound_speed import SessionSoundSpeed, session_sound_speed
from minimappr.calibration.phone_alignment.sweep_detection import detect_sweeps
from minimappr.calibration.phone_alignment.sweep_identification import (
    ListeningStation,
    PlayingPhone,
    SweepIdentification,
    SweepIdentifier,
)
from minimappr.calibration.phone_alignment.tetra_receivers import (
    BundleReceiver,
    load_bundle_receivers,
)


class SessionNotAlignableError(ValueError):
    """No phone could be put on GPS time; the message lists why, phone by phone."""


@dataclass(frozen=True, slots=True)
class SessionAlignment:
    """``nodes`` are the bundle nodes with usable audio; ``unused_reason_by_node`` names the others."""

    reference_time_ns: int  # all solution times are seconds after this
    nodes: tuple[BundleReceiver, ...]
    phones: dict[str, PreparedPhone]  # only those identified
    solution: SessionSolution
    priors: SessionPriors
    arrivals: tuple[SweepArrival, ...]
    sound_speed: SessionSoundSpeed
    identification: SweepIdentification
    unaligned_reason_by_phone: dict[str, str]
    mistimed_arrival_count: int
    unused_reason_by_node: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _node_station(node: BundleReceiver, phones: Sequence[PreparedPhone], config: PhoneAlignmentConfig) -> ListeningStation:
    times: list[float] = []
    for sweep in {phone.run.sweep for phone in phones}:
        for detection in detect_sweeps(node.audio, node.sample_rate_hz, sweep, config.detection):
            time_s = node.time_at_sample(detection.first_sample)
            if time_s is not None:
                times.append(time_s)
    # Frames back to back are one listening span; a lost packet or a reboot splits it.
    ends = node.frame_start_seconds + node.frame_sample_counts / node.sample_rate_hz
    is_gap = node.frame_start_seconds[1:] - ends[:-1] > 1.0 / node.sample_rate_hz
    splits = np.flatnonzero(is_gap | (np.diff(node.frame_segments) != 0)) + 1
    spans = tuple(
        (float(node.frame_start_seconds[part[0]]), float(ends[part[-1]]))
        for part in np.split(np.arange(ends.shape[0]), splits)
    )
    return ListeningStation(node.node_id, np.sort(np.asarray(times)), spans, node.position_m, node.position_std_m)


def _playing_phone(phone: PreparedPhone, reference_time_ns: int, config: PhoneAlignmentConfig) -> PlayingPhone:
    own = np.asarray([phone.own_arrivals[index].first_sample for index in sorted(phone.own_arrivals)])
    detections = np.sort([detection.first_sample for detection in phone.remote_detections])
    total = phone.run.samples.shape[0]
    own_times_s = np.asarray([phone.coarse_time_s(sample, reference_time_ns) for sample in own])
    masks_before_s = config.identification.own_sweep_masks_before_seconds
    masks_after_s = config.identification.own_sweep_masks_after_seconds
    hearing_starts = [phone.coarse_time_s(0.0, reference_time_ns), *(own_times_s + masks_after_s)]
    hearing_ends = [*(own_times_s - masks_before_s), phone.coarse_time_s(total, reference_time_ns)]
    station = ListeningStation(
        phone.node_id,
        np.asarray([phone.coarse_time_s(sample, reference_time_ns) for sample in detections]),
        tuple((float(start), float(end)) for start, end in zip(hearing_starts, hearing_ends) if end > start),
        phone.placement.position_m,
        float(np.max(phone.placement.std_m[:2])),
    )
    seed = -(phone.entry.phone_minus_true_clock_s or 0.0)
    seed_std = phone.entry.clock_seed_std_s or config.identification.wall_clock_seed_std_seconds
    if phone.run.wall_minus_nano_ns is None:
        seed, seed_std = 0.0, np.inf
    return PlayingPhone(station, own_times_s, seed, seed_std)


def _phone_prior(entry: PhoneSessionEntry, placement: PhonePlacementPrior, config: ClockSolveConfig) -> PhonePrior:
    own_path_m = entry.self_path_m if entry.self_path_m is not None else config.default_own_path_m
    own_path_std_m = entry.self_path_std_m
    if own_path_std_m is None:
        own_path_std_m = config.default_own_path_std_m
    if entry.speaker_offset_world_m is not None:
        offset, offset_std = np.asarray(entry.speaker_offset_world_m), np.full(3, own_path_std_m)
    else:
        # Known length, unknown direction: the same variance on every axis.
        offset, offset_std = np.zeros(3), np.full(3, own_path_m / np.sqrt(3.0))
    return PhonePrior(placement.position_m, placement.std_m, own_path_m, own_path_std_m, offset, offset_std)


def _load_phones(
    entries: Sequence[PhoneSessionEntry],
    bundle: CalibrationBundle,
    nodes: Sequence[BundleReceiver],
    config: PhoneAlignmentConfig,
) -> tuple[dict[str, PreparedPhone], dict[str, str], list[str]]:
    frame = site_frame_from_manifest(bundle.manifest)
    node_positions = np.asarray([node.position_m for node in nodes])
    phones: dict[str, PreparedPhone] = {}
    reasons: dict[str, str] = {}
    warnings: list[str] = []
    for entry in entries:
        try:
            run = load_phone_run_folder(entry.run_directory)
            placement = phone_placement_prior(entry, run.gnss_fixes, frame, node_positions, config.solve)
            phone = prepare_phone(entry, run, placement, config)
        except (PhoneRunFolderError, PhoneNotUsableError) as exc:
            reasons[entry.node_id] = str(exc)
            continue
        if run.wall_minus_nano_ns is None:
            unused = "" if entry.phone_minus_true_clock_s is None else "; phone_minus_true_clock_s has nothing to refer to and is not used"
            warnings.append(f"{entry.node_id}: the recording holds no wall-clock time; its sweeps were searched for at any time{unused}")
        if placement.source == "unknown":
            warnings.append(f"{entry.node_id}: neither a taped position nor a GNSS fix")
        if run.missing_end_seconds >= config.recording.reported_missing_end_seconds:
            warnings.append(f"{entry.node_id}: capture.wav lacks its last {run.missing_end_seconds:.0f} s (cut short)")
        if run.unusable_gnss_event_count:
            warnings.append(f"{entry.node_id}: {run.unusable_gnss_event_count} GNSS event(s) without position or accuracy")
        if phone.breaks:
            warnings.append(
                f"{entry.node_id}: {len(phone.breaks)} capture break(s): {', '.join(item.reason for item in phone.breaks)}"
            )
        if entry.self_path_m is None:
            warnings.append(f"{entry.node_id}: speaker-to-microphone distance not stated; assumed "
                            f"{config.solve.default_own_path_m} +/- {config.solve.default_own_path_std_m} m")
        phones[entry.node_id] = phone
    return phones, reasons, warnings


def _node_warnings(nodes: Sequence[BundleReceiver], unused_reason_by_node: dict[str, str]) -> list[str]:
    warnings = [f"{node_id}: not used: {reason}" for node_id, reason in unused_reason_by_node.items()]
    for node in nodes:
        if not node.carries_gps_time:
            warnings.append(f"{node.node_id}: not used: its clock cannot carry GPS time ({node.stated_clock})")
            continue
        if node.silent_channels:
            warnings.append(
                f"{node.node_id}: microphone(s) {list(node.silent_channels)} recorded only silence and are left out: "
                "check the board"
            )
        if not node.position_std_was_stated:
            warnings.append(f"{node.node_id}: no position_std_m in the bundle; assumed {node.position_std_m} m")
        if node.receipt_timed_seconds > 0.0:
            warnings.append(
                f"{node.node_id}: {node.receipt_timed_seconds:.1f} s of audio left out: timed by the server's receipt, "
                "not by the node's packets"
            )
        if node.poorly_timed_seconds > 0.0:
            warnings.append(f"{node.node_id}: {node.poorly_timed_seconds:.1f} s of audio left out: its clock was too uncertain then")
        if node.reboot_count:
            warnings.append(f"{node.node_id}: restarted {node.reboot_count} time(s); each boot has its own clock error")
    return warnings


def _solution_warnings(solution: SessionSolution, identification: SweepIdentification) -> list[str]:
    warnings = [
        f"{phone_id}: the phone's clock is about {error_s:+.1f} s off true time, far beyond its seed; the sweeps still "
        "name one alignment only"
        for phone_id, error_s in identification.clock_error_beyond_seed_s_by_phone.items()
    ]
    warnings += [
        f"path {emitter_id} -> {receiver_id} dropped: it contradicts all the others (blocked direct sound?)"
        for emitter_id, receiver_id in solution.dropped_paths
    ]
    if solution.is_doubtful:
        warnings.append(
            f"the arrivals agree poorly (probability {solution.contradiction_probability:.3f}): a blocked direct sound or a "
            "position a few decimetres off is likely; the stated errors allow for one. Check the tape and the lines of sight"
        )
    for phone_id, phone in solution.phones.items():
        undetected = phone.undetected_clock_error
        if undetected is not None and not solution.is_doubtful:  # said once above
            warnings.append(
                f"{phone_id}: clock NOT CHECKED: {' or '.join(undetected.causes)} would shift it and nothing here would show it; "
                f"{undetected.std_s * 1e6:.0f} us are included in its stated error for that (the fit alone says "
                f"{phone.fitted_clock_std_s * 1e6:.0f} us). More tetras or phones around it, in different directions, check it"
            )
    return warnings


def align_session(
    bundle: CalibrationBundle, entries: Sequence[PhoneSessionEntry], config: PhoneAlignmentConfig | None = None
) -> SessionAlignment:
    config = config or PhoneAlignmentConfig()
    bundle_node_ids = {str(node.get("node_id")) for node in bundle.manifest.get("nodes", [])}
    entry_ids = [entry.node_id for entry in entries]
    if len(set(entry_ids)) != len(entry_ids) or bundle_node_ids & set(entry_ids):
        raise SessionNotAlignableError(f"phone node ids must be unique and not bundle nodes: {entry_ids}")
    reference_time_ns = int(bundle.manifest["time_window"]["start_ns"])
    nodes, unused_reason_by_node = load_bundle_receivers(bundle, reference_time_ns=reference_time_ns, config=config.solve)
    reference_nodes = [node for node in nodes if node.carries_gps_time]
    if not reference_nodes:
        states = {node.node_id: node.stated_clock for node in nodes} | unused_reason_by_node
        raise SessionNotAlignableError(
            f"no node with a position and a clock within {config.solve.maximum_reference_clock_std_seconds * 1e6:.0f} us "
            f"of GPS time (nodes: {states})"
        )
    phones, reasons, warnings = _load_phones(entries, bundle, nodes, config)
    warnings += _node_warnings(nodes, unused_reason_by_node)
    sound_speed = session_sound_speed(bundle.manifest, config.solve)
    if not sound_speed.temperature_was_measured:
        warnings.append("the bundle has no live temperature; the speed of sound is the default and very uncertain")
    if not phones:
        raise SessionNotAlignableError(_reason_text(reasons))

    identification = SweepIdentifier(
        [_node_station(node, list(phones.values()), config) for node in reference_nodes],
        [_playing_phone(phone, reference_time_ns, config) for phone in phones.values()],
        sound_speed.speed_mps,
        config.identification,
    ).identify()
    reasons |= identification.unaligned_reason_by_phone
    identified = {key: phone for key, phone in phones.items() if key in identification.offset_s_by_phone}
    if not identified:
        raise SessionNotAlignableError(_reason_text(reasons))
    arrivals, mistimed_count = build_arrival_table(reference_nodes, phones, identification, reference_time_ns, config)
    priors = SessionPriors(
        nodes={
            node.node_id: NodePrior(
                node.position_m,
                np.full(3, node.position_std_m),
                max(node.clock_std_seconds_by_segment.values()),
                node.clock_std_seconds_by_segment,
            )
            for node in reference_nodes
        },
        phones={
            key: _phone_prior(phone.entry, phone.placement, config.solve) for key, phone in identified.items()
        },
        speed_of_sound_mps=sound_speed.speed_mps,
        speed_of_sound_std_mps=sound_speed.std_mps,
    )
    rates = {key: phone.run.sample_rate_hz for key, phone in identified.items()}
    solution = solve_session(arrivals, priors, rates, config.solve)
    for key in identified:
        if key not in solution.phones:
            reasons[key] = f"fewer than {config.solve.minimum_shared_sweeps} timed sweeps shared with GPS-timed nodes"
    warnings += _solution_warnings(solution, identification)
    return SessionAlignment(
        reference_time_ns=reference_time_ns,
        nodes=tuple(nodes),
        phones=identified,
        solution=solution,
        priors=priors,
        arrivals=tuple(arrivals),
        sound_speed=sound_speed,
        identification=identification,
        unaligned_reason_by_phone=reasons,
        mistimed_arrival_count=mistimed_count,
        unused_reason_by_node=unused_reason_by_node,
        warnings=tuple(warnings),
    )


def _reason_text(reasons: dict[str, str]) -> str:
    return "no phone could be aligned: " + "; ".join(f"{key}: {reason}" for key, reason in reasons.items())
