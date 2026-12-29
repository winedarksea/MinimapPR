"""The capture format around the tool: schema 2 in and out, the session runner's files, honest reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.bundle_validation import validate_calibration_bundle
from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig, PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.phone_gnss_fixes import parse_gnss_fixes
from minimappr.calibration.phone_alignment.session_alignment import align_session
from minimappr.calibration.phone_alignment.session_description import load_session_file
from minimappr.calibration.phone_alignment.session_sound_speed import session_sound_speed
from minimappr.calibration.phone_alignment.tetra_receivers import load_bundle_receivers, load_tetra_bundle
from minimappr.config import Settings
from minimappr.core.capture_completeness import CaptureAudioLosses
from minimappr.core.sound_speed import speed_of_sound_mps
from scripts.align_phone_session import main as align_phone_session_main
from scripts.measure_phone_alignment import clock_errors_at_heard_sweeps
from tests.phone_alignment_session_simulator import (
    START_NS,
    SimulatedPhone,
    SimulatedTetra,
    SimulationSetup,
    simulate_session,
)
from tests.test_phone_alignment_bad_input import _rewrite_zip

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "chirp_lab"))

from field_session_manifest import SessionRecord  # noqa: E402

PHONE_PLACE = (6.0, 9.0, 1.2)


def _simulate(folder: Path, *, seconds: float = 60.0, tetra_changes: dict | None = None, phone_changes: dict | None = None, **setup):
    phone = SimulatedPhone("phone-a", PHONE_PLACE, 0.0, period_count=int(seconds / 4.0) - 3, **(phone_changes or {}))
    tetra = SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0, **(tetra_changes or {}))
    return simulate_session(folder, SimulationSetup([phone], [tetra], seconds=seconds, **setup), 1)


def _align(session_path: Path):
    bundle_path, entries = load_session_file(session_path)
    return align_session(load_tetra_bundle(bundle_path), entries)


def _receivers(session_path: Path):
    bundle = load_tetra_bundle(session_path.parent / "tetras.zip")
    receivers, reasons = load_bundle_receivers(bundle, reference_time_ns=START_NS, config=ClockSolveConfig())
    assert reasons == {}
    return receivers


def _change_manifest(session_path: Path, change) -> None:
    def rewritten(name: str, content: bytes) -> bytes:
        if name != "manifest.json":
            return content
        manifest = json.loads(content)
        change(manifest)
        return json.dumps(manifest).encode()

    _rewrite_zip(session_path.parent / "tetras.zip", rewritten)


# ── reading ────────────────────────────────────────────────────────────────


def test_schema_1_and_2_bundles_align_alike(tmp_path: Path) -> None:
    clocks = [
        _align(_simulate(tmp_path / str(schema), frame_timing_schema=schema)[0]).solution.phones["phone-a"].clock
        for schema in (1, 2)
    ]
    assert float(clocks[0].time_at_sample(1e6, 0)) == float(clocks[1].time_at_sample(1e6, 0))


def test_receipt_timed_audio_is_left_out_and_reported(tmp_path: Path) -> None:
    session_path, truth = _simulate(tmp_path / "receipt", tetra_changes={"receipt_timed_span_s": (20.0, 32.0)})
    (receiver,) = _receivers(session_path)
    assert receiver.receipt_timed_seconds == pytest.approx(12.0, abs=0.05)
    assert receiver.time_at_sample(25.0 * receiver.sample_rate_hz) is None
    alignment = _align(session_path)
    assert any("12.0 s of audio left out" in warning and "receipt" in warning for warning in alignment.warnings)
    heard_s = [item.time_s for item in alignment.solution.arrivals_used if item.receiver_id == "tetra-1"]
    assert heard_s and not any(19.9 < time_s < 32.1 for time_s in heard_s)
    errors = clock_errors_at_heard_sweeps(alignment.solution, "phone-a", truth)
    assert all(abs(item["error_us"]) < 1.96 * item["std_us"] for item in errors.values())


def test_a_reboot_splits_the_nodes_clock_and_the_better_boot_leads(tmp_path: Path) -> None:
    changes = {"reboot_at_s": 32.0, "second_boot_clock_error_s": 120e-6, "second_boot_predicted_error_ns": 150_000}
    session_path, truth = _simulate(tmp_path / "reboot", tetra_changes=changes)
    (receiver,) = _receivers(session_path)
    assert receiver.reboot_count == 1
    assert receiver.clock_std_seconds_by_segment == {0: pytest.approx(1e-6), 1: pytest.approx(150e-6)}
    alignment = _align(session_path)
    assert {item.segment for item in alignment.solution.arrivals_used if item.receiver_id == "tetra-1"} == {0, 1}
    assert alignment.mistimed_arrival_count == 0
    assert any("restarted 1 time" in warning for warning in alignment.warnings)
    errors = clock_errors_at_heard_sweeps(alignment.solution, "phone-a", truth)
    assert all(abs(item["error_us"]) < 1.96 * item["std_us"] for item in errors.values())


def test_the_nodes_own_clock_estimate_replaces_its_class_and_bad_stretches_are_left_out(tmp_path: Path) -> None:
    """Holdover: the class says 100 us; the node says 5 us at first and 900 us in the end."""
    session_path, _ = _simulate(tmp_path / "holdover", seconds=16.0)

    def holdover(name: str, content: bytes) -> bytes:
        if not name.startswith("frame_timing/"):
            return content
        table = json.loads(content)
        for index, frame in enumerate(table["frames"]):
            frame |= {"time_quality": "gps_holdover", "predicted_clock_error_ns": 5_000 if index < 400 else 900_000}
        return json.dumps(table).encode()

    _rewrite_zip(session_path.parent / "tetras.zip", holdover)
    (receiver,) = _receivers(session_path)
    assert receiver.clock_std_seconds_by_segment == {0: pytest.approx(5e-6)}
    assert receiver.frame_first_samples.shape[0] == 400
    assert receiver.poorly_timed_seconds == pytest.approx(16.0 - 400 * 0.020, abs=0.02)


def test_effective_microphone_offsets_win_over_stored_ones(tmp_path: Path) -> None:
    session_path, _ = _simulate(tmp_path / "offsets", seconds=16.0)
    effective = [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.4, 0.0, 0.0]]
    _change_manifest(session_path, lambda manifest: manifest["nodes"][0].update(effective_sensor_offsets_m=effective))
    assert _receivers(session_path)[0].sensor_offsets_m.tolist() == effective


@pytest.mark.parametrize(
    ("site", "node", "temperature_c", "is_measured"),
    [
        ({"temperature_c": 20.0, "source": "live"}, {}, 20.0, True),
        ({"temperature_c": 20.0, "source": "fallback"}, {"environment": {"temperature_c": 3.0}}, 3.0, True),
        ({"temperature_c": 20.0, "source": "live"}, {"environment": {"temperature_c": 3.0}, "temperature_override_c": 5.0}, 5.0, True),
        ({"temperature_c": 20.0, "source": "fallback"}, {"environment": None}, 20.0, False),
    ],
)
def test_air_temperature_comes_from_the_nodes_first(site, node, temperature_c, is_measured) -> None:
    config = ClockSolveConfig()
    air = session_sound_speed({"environment": site | {"humidity_fraction": 0.4}, "nodes": [node]}, config)
    assert air.speed_mps == pytest.approx(speed_of_sound_mps(temperature_c, 0.4))
    assert air.temperature_was_measured == is_measured


def test_the_apps_gnss_event_is_read_as_written() -> None:
    """The line ``GnssRunEventsTest.kt`` expects the app to write."""
    line = (
        '{"type":"gnss_fix","latitude_deg":1.5,"longitude_deg":2.5,"altitude_m":null,"horizontal_accuracy_m":3.0,'
        '"vertical_accuracy_m":null,"utc_ms":1000,"elapsed_realtime_ns":2000,"elapsed_realtime_now_ns":2500,'
        '"provider":"gps","satellites_used":null,"satellites_in_view":null}'
    )
    (fix,), unusable_count = parse_gnss_fixes([json.loads(line), {"type": "gnss_state", "state": "started"}])
    assert (fix.latitude_deg, fix.longitude_deg, fix.horizontal_accuracy_m, fix.utc_ms) == (1.5, 2.5, 3.0, 1000.0)
    assert unusable_count == 0


# ── the session runner's folder, in; the merged bundle, out ────────────────


@pytest.fixture(scope="module")
def runner_session(tmp_path_factory):
    """(report, merged bundle path, truth) of a folder filed by the runner's own code, with a capture break."""
    folder = tmp_path_factory.mktemp("runner") / "20260102_030405_bench"
    _, truth = _simulate(folder, seconds=80.0, phone_changes={"capture_drop": (30.0, 0.5)})
    (folder / "tetras.zip").rename(folder / "calibration_bundle.zip")
    (folder / "session.json").unlink()
    nothing = dict.fromkeys(("self_path_std_m", "speaker_offset_world_m"))
    phones = [
        {"device": "phone-a", "run_directory": "phone-a", "taped_position_m": PHONE_PLACE, "position_std_m": 0.05,
         "self_path_m": 0.15, "pulled": True, **nothing},
        {"device": "phone-b", "run_directory": "phone-b", "taped_position_m": None, "position_std_m": None,
         "self_path_m": None, "pulled": False, **nothing},
    ]
    SessionRecord(folder, {"server": {"bundle": "calibration_bundle.zip"}, "phones": phones}).write_alignment_session()
    output = folder.parent / "aligned"
    assert align_phone_session_main([str(folder / "alignment_session.json"), "--output-dir", str(output)]) == 0
    report = json.loads((output / f"{folder.name}_alignment.json").read_text())
    return report, output / f"{folder.name}_merged.zip", truth


def test_the_runners_session_aligns_and_its_unchecked_clock_reaches_every_output(runner_session) -> None:
    report, merged_path, _ = runner_session
    phone = report["phones"]["phone-a"]
    assert phone["clock_is_checked"] is False
    assert "a blocked direct sound between phone-a and tetra-1" in phone["mistakes_that_would_go_unnoticed"]
    assert phone["clock_std_us"] > 1000.0 > phone["clock_std_from_fit_us"]
    assert any("phone-a: clock NOT CHECKED" in warning for warning in report["warnings"])
    bundle = load_bundle(merged_path)
    entry = bundle.node_manifest("phone-a")
    assert entry["phone_alignment"]["clock_is_checked"] is False
    frames = bundle.node_frame_timing("phone-a").frames
    assert min(frame.predicted_clock_error_ns for frame in frames) > 1_000_000
    assert min(event["emission_time_std_s"] for event in bundle.events) > 1e-3


def test_merged_phone_nodes_follow_the_capture_format(runner_session) -> None:
    _, merged_path, _ = runner_session
    bundle = load_bundle(merged_path)
    entry, table = bundle.node_manifest("phone-a"), bundle.node_frame_timing("phone-a")
    assert table.to_json_payload()["schema_version"] == 2
    by_class = Settings().localization_clock_class_uncertainty_seconds
    assert len({frame.time_quality for frame in table.frames}) == 1
    for frame in table.frames:
        assert by_class[frame.time_quality] >= frame.predicted_clock_error_ns / 1e9
        assert frame.start_time_is_packet_time is True
        assert (frame.boot_session, frame.boot_id, frame.holdover_active, frame.holdover_age_ms) == (None,) * 4
    assert entry["position_source"] == "operator_override"
    assert 0.0 < entry["position_std_m"] < 0.1
    assert entry["orientation_source"] is None
    losses = CaptureAudioLosses(**entry["audio_losses"])
    # The second or so in which the capture broke has no time, at the phone's 48 kHz.
    assert 0.5 * 48_000 < losses.samples_not_placed < 5.0 * 48_000
    assert losses.timeline_resets == losses.samples_beyond_bound == losses.samples_before_start == 0


def test_the_validator_finds_nothing_wrong_with_the_merged_phone(runner_session) -> None:
    report = validate_calibration_bundle(runner_session[1])
    findings = {finding.code.value for finding in report.findings if finding.node_id == "phone-a" and finding.severity.value != "info"}
    assert not report.has_errors, report.findings
    # Both true: the phone lost audio at its capture break, and started after the window did.
    assert findings <= {"node_audio_lost", "node_gap_fraction_high"}


def test_measured_errors_use_the_clock_of_their_own_stretch(tmp_path: Path) -> None:
    session_path, truth = _simulate(tmp_path / "broken", seconds=80.0, phone_changes={"capture_drop": (30.0, 0.5)})
    solution = _align(session_path).solution
    assert len(solution.phones["phone-a"].clock.offset_s_by_segment) == 2
    errors = clock_errors_at_heard_sweeps(solution, "phone-a", truth)
    assert abs(errors["last"]["error_us"]) < 3.0 * errors["last"]["std_us"]


# ── what a comparison is against ───────────────────────────────────────────


def test_a_phone_without_a_tape_is_not_presented_as_truth(tmp_path: Path, capsys) -> None:
    phones = [
        SimulatedPhone("taped", PHONE_PLACE, 0.0, period_count=8),
        SimulatedPhone("placed-by-gnss", (-8.0, 5.0, 1.0), 1.3, period_count=8, position_source="gnss"),
        SimulatedPhone("also-taped", (3.0, -12.0, 1.4), 2.7, period_count=8),
    ]
    tetras = [SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0), SimulatedTetra("tetra-2", (14.0, 3.0, 1.6), -30.0)]
    session_path, _ = simulate_session(tmp_path / "mixed", SimulationSetup(phones, tetras, seconds=44.0), 2)
    align_phone_session_main([str(session_path), "--output-dir", str(tmp_path)])
    accuracy = json.loads((tmp_path / "mixed_alignment.json").read_text())["tetra_accuracy"]
    by_phone = {source["phone_id"]: source for source in accuracy["sources"]}
    assert by_phone["taped"]["reference"] == "taped_position"
    assert "range_error_m" in by_phone["taped"]["tetras_only"]
    untaped = by_phone["placed-by-gnss"]
    assert untaped["reference"] == "solver_position"
    assert not any("error" in key for key in untaped["tetras_only"])
    assert all(heading["untaped_phone_ids"] == ["placed-by-gnss"] for heading in accuracy["headings"])
    printed = capsys.readouterr().out.splitlines()
    assert any("placed-by-gnss at" in line and "NOT accuracy" in line for line in printed)
    assert any(line.startswith("taped at") and "against the taped position" in line for line in printed)
    truth_notes = {
        event["emitted_by_node_id"]: event["notes"] for event in load_bundle(tmp_path / "mixed_merged.zip").events
    }
    assert "not measured" in truth_notes["placed-by-gnss"] and truth_notes["taped"].endswith("taped")
