#!/usr/bin/env python3
"""Fit a node's heading (yaw) from swept-sine calibration bundles of sources at taped positions.

Play the exponential sweep stimulus (4 x 0.5 s, 300 Hz-12 kHz, 1 s apart; see
``BenchSweepStimulus``) from each source in turn and capture one calibration
bundle per source. Then:

  tetra_heading_refit.py \\
      --source 3a   data/live_test/.../s3a_r7_bundle  0.063,1.449 \\
      --source a03s data/live_test/.../sa03s_r7_bundle 0.964,0.530

Source and node positions are ENU metres in one frame (the node defaults to
the origin of a taped layout); a source's height is optional and not trusted
(elevation is fitted per source). Sensor offsets, pitch and roll default to
what the bundles captured. Sources whose own fit leaves more than
``--max-fit-rms-us`` of arrival residual are rejected (blocked port, weak
direct path), and so is a source whose own yaw disagrees with the others by
more than ``--max-yaw-disagreement-deg``; the yaw is fitted jointly over the
rest. A yaw needs at least ``--min-sources`` agreeing sources to count as
consistent: one source always fits itself, even off a reflection.

``--apply`` PATCHes ``overrides.orientation`` on ``--server-url``; a split
``minimappr ingest`` process picks it up within its override poll interval.
It refuses when the fit is not consistent, or when the server's current sensor
offsets or pitch/roll differ from the ones the yaw was fitted at (pass
``--sensor-offsets`` / ``--overwrite-pitch-roll`` to send them too). When the
fitted offsets are firmware-reported ones with a baked heading theta, the
registry de-rotates them under the override, so the applied yaw is the fitted
yaw + theta (``minimappr/calibration/heading_apply_frame.py``); if the server
can't say theta, ``--baked-heading-deg`` is required.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minimappr.calibration.heading_apply_frame import (  # noqa: E402
    BakedHeadingUnknownError,
    override_yaw_deg,
    registry_baked_heading_deg,
)
from minimappr.calibration.heading_calibration import (  # noqa: E402
    HeadingCalibrationResult,
    HeadingSourceInput,
    calibrate_heading,
)
from minimappr.calibration.heading_calibration_config import (  # noqa: E402
    HeadingFitConfig,
    SweepImpulseResponseConfig,
)
from minimappr.calibration.sweep_direct_path_arrivals import bench_reference_sweep  # noqa: E402

DEFAULT_SERVER_URL = "http://192.168.1.250:8080"
NODES_PATH = "/api/v1/nodes"
CONFIG_PATH = "/api/v1/config"
HTTP_TIMEOUT_S = 10.0
EXIT_NO_CONSISTENT_YAW = 2
EXIT_APPLY_REFUSED = 3
# Yaw is PATCHed at this precision; the fit is good to a few tenths of a degree.
APPLIED_YAW_DECIMALS = 1
OFFSET_MATCH_TOLERANCE_M = 1e-6
ANGLE_MATCH_TOLERANCE_DEG = 1e-6


def _enu(text: str) -> tuple[float, float, float]:
    values = [float(part) for part in text.split(",")]
    if len(values) not in (2, 3):
        raise argparse.ArgumentTypeError(f"expected E,N or E,N,U metres, got {text!r}")
    return (values[0], values[1], values[2] if len(values) == 3 else 0.0)


def _build_parser() -> argparse.ArgumentParser:
    fit_defaults = HeadingFitConfig()
    impulse_defaults = SweepImpulseResponseConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--reference", type=Path,
        help="reference sweep .npy (one sweep); default: the bench stimulus sweep, generated in code",
    )
    parser.add_argument("--reference-sample-rate-hz", type=int, default=impulse_defaults.reference_sample_rate_hz)
    parser.add_argument(
        "--source", nargs=3, action="append", required=True, metavar=("LABEL", "BUNDLE", "E,N[,U]"),
        help="a source bundle (directory or .zip) and the source's ENU position",
    )
    parser.add_argument("--node-position", type=_enu, default=(0.0, 0.0, 0.0), metavar="E,N[,U]")
    parser.add_argument("--node-id", help="node in the bundles (needed only for multi-node bundles)")
    parser.add_argument("--sensor-offsets", help="JSON list of body-frame offsets [[x,y,z],...] to fit against")
    parser.add_argument("--pitch-deg", type=float)
    parser.add_argument("--roll-deg", type=float)
    parser.add_argument("--speed-of-sound", type=float, default=fit_defaults.speed_of_sound_mps, help="m/s")
    parser.add_argument("--max-fit-rms-us", type=float, default=fit_defaults.maximum_source_fit_rms_microseconds)
    parser.add_argument("--elevation-limit-deg", type=float, default=fit_defaults.elevation_search_limit_deg)
    parser.add_argument("--min-sweeps", type=int, default=fit_defaults.minimum_sweeps_per_source)
    parser.add_argument("--min-sources", type=int, default=fit_defaults.minimum_sources_for_consistency)
    parser.add_argument("--max-yaw-disagreement-deg", type=float, default=fit_defaults.maximum_yaw_disagreement_deg)
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--apply", action="store_true", help="PATCH the fitted yaw to the server")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument(
        "--overwrite-pitch-roll", action="store_true",
        help="with --apply: replace the server's pitch/roll with the ones the yaw was fitted at",
    )
    parser.add_argument(
        "--baked-heading-deg", type=float,
        help="with --apply: heading the firmware baked into the reported offsets, when the server can't say",
    )
    return parser


def _format_optional(value: float | None, width: int, decimals: int) -> str:
    return f"{value:{width}.{decimals}f}" if value is not None else " " * (width - 1) + "-"


def render_text_report(result: HeadingCalibrationResult) -> str:
    lines = [
        f"node {result.node_id}  pitch {result.pitch_deg:.1f}  roll {result.roll_deg:.1f}  "
        f"reject above {result.maximum_source_fit_rms_us:.1f} us RMS",
        "source        sweeps  own-yaw  own-rms(us)  yaw-disagree  rms@yaw(us)  bearing-err  elev  status",
    ]
    for source in result.sources:
        status = "ok" if source.accepted else f"REJECTED {source.rejection_reason}"
        lines.append(
            f"{source.label:<12} {source.sweep_count:>6}  {_format_optional(source.own_best_yaw_deg, 7, 1)}  "
            f"{_format_optional(source.own_best_rms_us, 11, 2)}  {_format_optional(source.yaw_disagreement_deg, 12, 1)}  "
            f"{_format_optional(source.rms_at_yaw_us, 11, 2)}  {_format_optional(source.bearing_error_deg, 11, 1)}  "
            f"{_format_optional(source.bearing_elevation_at_yaw_deg, 4, 0)}  {status}"
        )
        if source.sweep_count:
            lines.append(
                "    arrival rel ch0 us "
                + " ".join(f"{value:7.1f}" for value in source.arrival_rel_ch0_us)
                + " | spread " + " ".join(f"{value:5.1f}" for value in source.arrival_spread_us)
                + " | direct level dB " + " ".join(f"{value:6.1f}" for value in source.direct_level_db)
            )
    if result.yaw_deg is None:
        lines.append("no yaw: every source was rejected")
    else:
        if result.consistent:
            verdict = "consistent"
        elif not result.verified:
            verdict = (
                f"UNVERIFIED (needs {result.minimum_sources_for_consistency} agreeing sources; "
                "one source fits itself even off a reflection)"
            )
        else:
            verdict = "INCONSISTENT (an accepted source misfits or disagrees with the joint yaw)"
        lines.append(f"yaw {result.yaw_deg:.1f} deg over {len(result.accepted_sources)} source(s), {verdict}")
    return "\n".join(lines)


def _http_json(method: str, url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def apply_yaw(
    result: HeadingCalibrationResult,
    fitted_offsets_m: np.ndarray,
    server_url: str,
    *,
    send_offsets: bool,
    overwrite_pitch_roll: bool = False,
    explicit_baked_heading_deg: float | None = None,
) -> tuple[str, float | None]:
    """PATCH the yaw (with the pitch/roll it was fitted at); returns (refusal reason or '', applied yaw)."""
    if not result.consistent or result.yaw_deg is None:
        return "the fit is not consistent; nothing applied", None
    node_url = f"{server_url.rstrip('/')}{NODES_PATH}/{result.node_id}"
    current = _http_json("GET", node_url)
    server_offsets = np.asarray(current.get("sensor_offsets_m") or [], dtype=np.float64)
    if not send_offsets and (
        server_offsets.shape != fitted_offsets_m.shape
        or not np.allclose(server_offsets, fitted_offsets_m, atol=OFFSET_MATCH_TOLERANCE_M)
    ):
        return "the server's sensor offsets differ from the fitted ones; pass --sensor-offsets to send both", None
    server_orientation = current.get("orientation") or {}
    server_pitch_roll = (float(server_orientation.get("pitch_deg", 0.0)), float(server_orientation.get("roll_deg", 0.0)))
    if not overwrite_pitch_roll and not np.allclose(
        server_pitch_roll, (result.pitch_deg, result.roll_deg), atol=ANGLE_MATCH_TOLERANCE_DEG
    ):
        return (
            f"the server's pitch/roll {server_pitch_roll} differ from the fitted {(result.pitch_deg, result.roll_deg)}; "
            "refit at --pitch-deg/--roll-deg or pass --overwrite-pitch-roll"
        ), None
    server_config = _http_json("GET", f"{server_url.rstrip('/')}{CONFIG_PATH}")
    try:
        baked_heading_deg = registry_baked_heading_deg(
            current,
            reported_position_fix_enabled=bool(server_config.get("reported_position_fix_enabled", False)),
            sending_offsets_override=send_offsets,
            explicit_baked_heading_deg=explicit_baked_heading_deg,
        )
    except BakedHeadingUnknownError as exc:
        return str(exc), None
    applied_yaw_deg = round(override_yaw_deg(result.yaw_deg, baked_heading_deg), APPLIED_YAW_DECIMALS)
    overrides: dict = {
        "orientation": {
            "yaw_deg": applied_yaw_deg,
            "pitch_deg": result.pitch_deg,
            "roll_deg": result.roll_deg,
        }
    }
    if send_offsets:
        overrides["sensor_offsets_m"] = fitted_offsets_m.tolist()
    _http_json("PATCH", node_url, {"overrides": overrides})
    return "", applied_yaw_deg


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.min_sources < 2:
        parser.error("--min-sources must be >= 2: one source fits itself and cannot verify a yaw")
    fit_config = dataclasses.replace(
        HeadingFitConfig(),
        speed_of_sound_mps=args.speed_of_sound,
        maximum_source_fit_rms_microseconds=args.max_fit_rms_us,
        elevation_search_limit_deg=args.elevation_limit_deg,
        minimum_sweeps_per_source=args.min_sweeps,
        minimum_sources_for_consistency=args.min_sources,
        maximum_yaw_disagreement_deg=args.max_yaw_disagreement_deg,
    )
    impulse_config = dataclasses.replace(SweepImpulseResponseConfig(), reference_sample_rate_hz=args.reference_sample_rate_hz)
    explicit_offsets = np.asarray(json.loads(args.sensor_offsets), dtype=np.float64) if args.sensor_offsets else None
    sources = [HeadingSourceInput(label, Path(bundle), _enu(position)) for label, bundle, position in args.source]
    result = calibrate_heading(
        sources,
        reference_sweep=np.load(args.reference) if args.reference else bench_reference_sweep(),
        node_position_m=args.node_position,
        node_id=args.node_id,
        sensor_offsets_m=explicit_offsets,
        pitch_deg=args.pitch_deg,
        roll_deg=args.roll_deg,
        impulse_config=impulse_config,
        fit_config=fit_config,
    )
    if args.json:
        print(
            json.dumps(
                {**dataclasses.asdict(result), "verified": result.verified, "consistent": result.consistent}, indent=2
            )
        )
    else:
        print(render_text_report(result))
    if not result.consistent:
        return EXIT_NO_CONSISTENT_YAW
    if args.apply:
        refusal, applied_yaw_deg = apply_yaw(
            result,
            np.asarray(result.sensor_offsets_m),
            args.server_url,
            send_offsets=explicit_offsets is not None,
            overwrite_pitch_roll=args.overwrite_pitch_roll,
            explicit_baked_heading_deg=args.baked_heading_deg,
        )
        if refusal:
            print(f"--apply refused: {refusal}", file=sys.stderr)
            return EXIT_APPLY_REFUSED
        print(
            f"applied yaw {applied_yaw_deg} to {result.node_id} on {args.server_url} "
            f"(fitted {result.yaw_deg:.1f} in the captured offsets' frame)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
