"""A dead microphone sends exact zeros: say so on site, and still use the rest of the array."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle_validation import validate_calibration_bundle
from minimappr.calibration.phone_alignment.session_alignment import SessionNotAlignableError, align_session
from minimappr.calibration.phone_alignment.session_description import load_session_file
from minimappr.calibration.phone_alignment.tetra_receivers import load_tetra_bundle
from minimappr.calibration.silent_channels import silent_channel_indices
from scripts.align_phone_session import main as align_phone_session_main
from scripts.measure_phone_alignment import clock_errors_at_heard_sweeps
from tests.phone_alignment_session_simulator import SimulatedPhone, SimulatedTetra, SimulationSetup, simulate_session

PHONE_PLACES = ((6.0, 9.0, 1.2), (-8.0, 5.0, 1.0), (3.0, -12.0, 1.4))


def _session(folder: Path, dead_channels: tuple[int, ...], phone_count: int = 1):
    phones = [SimulatedPhone(f"phone-{i}", PHONE_PLACES[i], i * 1.3, period_count=8) for i in range(phone_count)]
    tetra = SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0, dead_channels=dead_channels)
    return simulate_session(folder, SimulationSetup(phones, [tetra], seconds=44.0), 1)


def _align(session_path: Path):
    bundle_path, entries = load_session_file(session_path)
    return align_session(load_tetra_bundle(bundle_path), entries)


def test_only_digital_silence_counts_as_dead() -> None:
    generator = np.random.default_rng(1)
    quiet = np.where(generator.random(32_000) < 0.4, 1.0 / 32_768, 0.0)
    crackle = np.zeros(32_000)
    crackle[:50] = 0.5
    stuck = np.full(32_000, -1.0 / 32_768)
    assert silent_channel_indices(np.stack([quiet, np.zeros(32_000), crackle, stuck])) == [1, 2, 3]
    assert silent_channel_indices(np.zeros((4, 0))) == []


@pytest.mark.parametrize("dead_channels", [(1,), (0, 1)])
def test_the_working_microphones_still_time_the_phone(tmp_path: Path, dead_channels: tuple[int, ...]) -> None:
    session_path, truth = _session(tmp_path / "s", dead_channels)
    alignment = _align(session_path)
    assert any(f"microphone(s) {list(dead_channels)} recorded only silence" in warning for warning in alignment.warnings)
    errors = clock_errors_at_heard_sweeps(alignment.solution, "phone-0", truth)
    assert all(abs(item["error_us"]) < 1.96 * item["std_us"] for item in errors.values())
    # The centre of the working microphones lies up to a few centimetres off the node's own point.
    assert alignment.priors.nodes["tetra-1"].std_m[0] > 0.051


def test_two_working_microphones_claim_no_heading(tmp_path: Path) -> None:
    session_path, _ = _session(tmp_path / "s", (0, 1))
    assert align_phone_session_main([str(session_path), "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "s_alignment.json").read_text())
    assert report["tetra_accuracy"]["headings"] == []
    assert report["nodes"]["tetra-1"]["silent_channels_left_out"] == [0, 1]


def test_three_working_microphones_still_measure_the_heading(tmp_path: Path) -> None:
    session_path, _ = _session(tmp_path / "s", (1,), phone_count=3)
    align_phone_session_main([str(session_path), "--output-dir", str(tmp_path)])
    (heading,) = json.loads((tmp_path / "s_alignment.json").read_text())["tetra_accuracy"]["headings"]
    assert abs(heading["yaw_error_deg"]) < 5.0
    assert heading["microphone_geometry_fits"]


def test_a_node_without_a_working_microphone_is_named_as_the_reason(tmp_path: Path) -> None:
    session_path, _ = _session(tmp_path / "s", (0, 1, 2, 3))
    with pytest.raises(SessionNotAlignableError, match="every microphone recorded only silence"):
        _align(session_path)


def test_the_validator_names_the_dead_microphones(tmp_path: Path) -> None:
    for name, dead_channels in (("dead", (0, 1)), ("whole", ())):
        session_path, _ = _session(tmp_path / name, dead_channels)
        report = validate_calibration_bundle(session_path.parent / "tetras.zip")
        found = [finding for finding in report.findings if finding.code.value == "node_channel_silent"]
        assert [finding.details["silent_channels"] for finding in found] == ([[0, 1]] if dead_channels else [])
        assert all(finding.severity.value == "warning" for finding in found)
