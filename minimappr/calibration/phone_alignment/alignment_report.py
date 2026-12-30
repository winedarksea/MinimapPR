"""The alignment result as JSON for later and as a few lines for the operator."""

from __future__ import annotations

from typing import Any

from minimappr.calibration.phone_alignment.merged_bundle_writer import MergedBundleSummary
from minimappr.calibration.phone_alignment.session_alignment import SessionAlignment
from minimappr.calibration.phone_alignment.tetra_accuracy_report import TAPED_REFERENCE

_MICROSECONDS_PER_SECOND = 1e6


def alignment_report(
    alignment: SessionAlignment, accuracy: dict[str, Any], merged: MergedBundleSummary | None
) -> dict[str, Any]:
    solution = alignment.solution
    phones = {}
    for node_id, phone in solution.phones.items():
        undetected = phone.undetected_clock_error
        phones[node_id] = {
            "clock_std_us": phone.clock_std_s * _MICROSECONDS_PER_SECOND,
            "clock_std_from_fit_us": phone.fitted_clock_std_s * _MICROSECONDS_PER_SECOND,
            "clock_is_determined": phone.clock_is_determined,
            "clock_is_checked": phone.clock_is_checked,
            "mistakes_that_would_go_unnoticed": list(undetected.causes) if undetected is not None else [],
            "rate_offset_ppm": phone.rate_offset_ppm,
            "rate_offset_std_ppm": phone.rate_offset_std_ppm,
            "position_m": phone.position_m.tolist(),
            "position_std_m": phone.position_std_m,
            "position_is_determined": phone.position_is_determined,
            "position_prior": alignment.phones[node_id].placement.source,
            "axes_known_only_from_prior": list(phone.prior_only_axes),
            "undetermined": list(phone.undetermined),
        }
    paths: dict[str, int] = {}
    for item in solution.arrivals_used:
        key = f"{item.emitter_id}->{item.receiver_id}"
        paths[key] = paths.get(key, 0) + 1
    nodes = {
        node.node_id: {
            "carries_gps_time": node.carries_gps_time,
            "stated_clock": node.stated_clock,
            "clock_std_us_by_boot": [std * _MICROSECONDS_PER_SECOND for std in node.clock_std_seconds_by_segment.values()],
            "silent_channels_left_out": list(node.silent_channels),
            "receipt_timed_seconds_left_out": node.receipt_timed_seconds,
            "poorly_timed_seconds_left_out": node.poorly_timed_seconds,
        }
        for node in alignment.nodes
    }
    return {
        "phones": phones,
        "nodes": nodes,
        "unused_nodes": alignment.unused_reason_by_node,
        "unaligned_phones": alignment.unaligned_reason_by_phone,
        "speed_of_sound_mps": solution.speed_of_sound_mps,
        "speed_of_sound_std_mps": solution.speed_of_sound_std_mps,
        "temperature_was_measured": alignment.sound_speed.temperature_was_measured,
        "timed_sweeps_by_path": paths,
        "mistimed_arrivals_dropped": alignment.mistimed_arrival_count,
        "contradicting_paths_dropped": [list(path) for path in solution.dropped_paths],
        "consistency_probability": solution.contradiction_probability,
        "identity_log_likelihood_margin": alignment.identification.log_likelihood_margin,
        "warnings": list(alignment.warnings),
        "tetra_accuracy": accuracy,
        "merged_bundle": None
        if merged is None
        else {
            "path": str(merged.path),
            "phones": list(merged.merged_phone_ids),
            "omitted_phones": merged.omitted_phones,
            "ground_truth_events": merged.ground_truth_event_count,
        },
    }


def _signed(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{value:+.2f} {unit}"


def report_lines(report: dict[str, Any]) -> list[str]:
    lines = []
    for node_id, phone in report["phones"].items():
        state = "aligned" if phone["clock_is_determined"] else "UNDETERMINED"
        state += "" if phone["clock_is_checked"] else ", NOT CHECKED"
        lines.append(
            f"{node_id}: {state}, clock +/-{phone['clock_std_us']:.0f} us (1 sigma), "
            f"rate {phone['rate_offset_ppm']:+.2f} +/-{phone['rate_offset_std_ppm']:.2f} ppm, "
            f"position +/-{phone['position_std_m']:.2f} m"
        )
        lines += [f"  undetermined: {text}" for text in phone["undetermined"]]
    lines += [f"{node_id}: NOT ALIGNED: {reason}" for node_id, reason in report["unaligned_phones"].items()]
    for heading in report["tetra_accuracy"]["headings"]:
        if heading.get("fitted_yaw_deg") is None:
            lines.append(f"{heading['node_id']}: yaw not measured ({heading['reason']})")
            continue
        checked = "" if heading["yaw_is_cross_checked"] else " (one phone only, not cross-checked)"
        untaped = f"; rests on solved, not taped, positions of {', '.join(heading['untaped_phone_ids'])}" if heading["untaped_phone_ids"] else ""
        geometry = "" if heading["microphone_geometry_fits"] else "; arrivals do NOT fit the recorded microphone order"
        recorded = (
            "no yaw was recorded"
            if heading["yaw_error_deg"] is None
            else f"recorded yaw is off by {_signed(heading['yaw_error_deg'], 'deg')}"
        )
        lines.append(
            f"{heading['node_id']}: fitted yaw {heading['fitted_yaw_deg']:.1f} deg, "
            f"{recorded}{checked}{untaped}{geometry}"
        )
    for source in report["tetra_accuracy"]["sources"]:
        is_taped = source["reference"] == TAPED_REFERENCE
        comparison = "error" if is_taped else "difference_from_solver"
        meaning = "error against the taped position" if is_taped else "agreement with the solver's own position, NOT accuracy"
        no_yaw = source["nodes_without_recorded_yaw"]
        no_fix_reason = f"no recorded yaw: {', '.join(no_yaw)}" if no_yaw else source["no_help_reason"] or "too few microphones"
        for name in ("tetras_only", "tetras_and_other_phones"):
            placed = source[name]
            text = (
                f"no fix ({no_fix_reason})"
                if placed is None
                else f"range {_signed(placed[f'range_{comparison}_m'], 'm')}, "
                f"bearing {_signed(placed[f'bearing_{comparison}_deg'], 'deg')} ({meaning})"
            )
            lines.append(f"{source['phone_id']} at {source['reference_range_m']:.1f} m, {name}: {text}")
    lines += [f"warning: {warning}" for warning in report["warnings"]]
    return lines
