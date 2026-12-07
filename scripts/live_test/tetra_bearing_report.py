"""Render a scored tetra phone-bearing session as Markdown and a short summary."""

from __future__ import annotations

from tetra_detection_scoring import BEARING_TYPES


def _format(value, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _percent(share) -> str:
    return "-" if share is None else f"{100.0 * share:.0f}%"


def _phone_table(results: dict) -> list[str]:
    lines = [
        "| phone | truth | clips | dets | solve mean / std | position mean / std | tdoa-fit mean / std | tdoa-fit clean mean / std | tdoa-fit elev | impossible | all-zero | fit ambiguous | modes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for phone in results["phones"]:
        cells = [phone["phone"], _format(phone["truth_bearing_deg"], suffix="°"), str(phone["clip_count"]), str(phone["detection_count"])]
        for bearing_type in BEARING_TYPES:
            stats = phone[bearing_type]
            cells.append(f"{_format(stats['circular_mean_deg'], suffix='°')} / {_format(stats['circular_std_deg'], suffix='°')} (n={stats['count']})")
        cells.append(_format(phone["tdoa_fit_bearing"]["mean_elevation_deg"], suffix="°"))
        cells += [_percent(phone["impossible_share"]), _percent(phone["all_zero_share"]),
                  _percent(phone["tdoa_fit_ambiguous_share"]),
                  ", ".join(f"{mode}:{count}" for mode, count in phone["mode_counts"].items()) or "-"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    for phone in results["phones"]:
        labels = ", ".join(f"{label} ×{count}" for label, count in phone["labels"].items()) or "none"
        lines.append(f"- **{phone['phone']}** labels: {labels}")
    return lines


def _global_section(bearing_type: str, scored: dict) -> list[str]:
    lines = [f"### {bearing_type}", ""]
    if scored.get("phone_count", 0) == 0:
        return lines + ["No phone has a mean for this bearing type.", ""]
    lines.append(f"- phones with a mean: {scored['phone_count']}")
    lines.append(f"- rotation sense: **{scored['rotation_sense']}**")
    lines.append(f"- best-fit yaw offset (measured − truth): **{_format(scored['best_fit_yaw_offset_deg'], suffix='°')}**")
    errors = ", ".join(f"{name} {_format(error, suffix='°')}" for name, error in scored["per_phone_error_after_offset_deg"].items())
    lines.append(f"- per-phone error after offset: {errors}")
    for separation in scored["separations"]:
        lines.append(
            f"- clockwise {separation['from']} → {separation['to']}: measured {_format(separation['measured_clockwise_deg'], suffix='°')}"
            f" vs truth {_format(separation['truth_clockwise_deg'], suffix='°')} (error {_format(separation['error_deg'], suffix='°')})"
        )
    lines += ["", "Cyclic shifts list `phone←source`: the phone's truth is compared with the source phone's measured mean.", "",
              "| hypothesis | parameter | RMS residual |", "|---|---|---|"]
    for name, hypothesis in scored["hypotheses"].items():
        if "axis_deg" in hypothesis:
            parameter = f"axis {_format(hypothesis['axis_deg'], suffix='°')}"
        else:
            parameter = f"offset {_format(hypothesis['offset_deg'], suffix='°')}"
            if "assignment" in hypothesis:
                parameter += " (" + ", ".join(f"{phone}←{source}" for phone, source in hypothesis["assignment"].items()) + ")"
        marker = " **best**" if name == scored["best_hypothesis"] else ""
        lines.append(f"| {name}{marker} | {parameter} | {_format(hypothesis['rms_residual_deg'], suffix='°')} |")
    return lines + [""]


def render_markdown_report(results: dict, header: dict | None) -> str:
    header = header or {}
    lines = [
        f"# Tetra phone-source bearing test — {results['node_id']}",
        "",
        f"- log: `{results.get('log_path', '-')}`",
        f"- dry run: {header.get('dry_run', '-')}, volume: {header.get('volume', '-')}, gap: {header.get('gap_s', '-')} s",
        f"- node position (site ENU): {results.get('node_position_m')}, orientation: {results.get('node_orientation')}",
        f"- speed of sound: {results['speed_of_sound_m_s']:.1f} m/s; match window: start − {results['window']['pre_s']} s .. end + {results['window']['post_s']} s",
        f"- clips: {results['clip_count']}, matched detections: {results['matched_detection_count']}, detections fetched: {results.get('fetched_detection_count', '-')}",
        "",
        "Bearings are compass degrees (clockwise from north). Range is unobservable at a 5 cm aperture, so only bearing and elevation are scored.",
        "`solve` = feature_summary.localization_solve_bearing; `position` = bearing of position_m from the node; "
        "`tdoa-fit` = independent far-field plane-wave fit of tdoa_s; `clean` drops impossible (>160 us) and all-zero (<3 us) detections. "
        "With only two lags the fit has a reflection twin (`fit ambiguous`); the twin nearer the horizon is used.",
        "",
        "## Per phone",
        "",
        *_phone_table(results),
        "",
        "## Global geometry",
        "",
    ]
    for bearing_type in BEARING_TYPES:
        lines += _global_section(bearing_type, results["global"][bearing_type])
    return "\n".join(lines) + "\n"


def short_summary(results: dict) -> str:
    lines = [f"{results['matched_detection_count']} detections matched over {results['clip_count']} clips"]
    for phone in results["phones"]:
        parts = [f"{phone['phone']:>8s} truth {phone['truth_bearing_deg']:6.1f}° n={phone['detection_count']:3d}"]
        for bearing_type in BEARING_TYPES:
            mean = phone[bearing_type]["circular_mean_deg"]
            parts.append(f"{bearing_type.removesuffix('_bearing')} {_format(mean, suffix='°'):>7s}")
        parts.append(f"imp {_percent(phone['impossible_share'])} zero {_percent(phone['all_zero_share'])}")
        lines.append("  ".join(parts))
    for bearing_type in BEARING_TYPES:
        scored = results["global"][bearing_type]
        if scored.get("phone_count", 0) >= 2:
            lines.append(
                f"{bearing_type}: sense {scored['rotation_sense']}, yaw offset {_format(scored['best_fit_yaw_offset_deg'], suffix='°')}, "
                f"best hypothesis {scored['best_hypothesis']} ({_format(scored['hypotheses'][scored['best_hypothesis']]['rms_residual_deg'], suffix='°')} RMS)"
            )
    return "\n".join(lines)
