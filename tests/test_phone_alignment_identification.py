"""Phones whose clock is far off, or has no wall time at all: found, or refused with the true reason."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.alignment_config import SweepIdentificationConfig
from minimappr.calibration.phone_alignment.session_alignment import SessionNotAlignableError, align_session
from minimappr.calibration.phone_alignment.session_description import load_session_file
from minimappr.calibration.phone_alignment.sweep_identification import ListeningStation, PlayingPhone, SweepIdentifier
from minimappr.calibration.phone_alignment.tetra_receivers import load_tetra_bundle
from tests.phone_alignment_session_simulator import SimulatedPhone, SimulatedTetra, SimulationSetup, simulate_session

SPEED = 344.0
PERIOD_S = 4.0
TETRA_PLACES = ((0.0, 0.0, 1.5), (14.0, 3.0, 1.6))
PHONE_PLACE = np.asarray((6.0, 9.0, 1.2))


def _identify(clock_error_s: float, *, tetra_count: int, seed_std_s: float = 1.5, seed_error_s: float = 0.0):
    """20 sweeps from true time 10 s on, inside a 120 s capture; the phone's clock is ``clock_error_s`` ahead."""
    played_s = 10.0 + PERIOD_S * np.arange(20)
    stations = [
        ListeningStation(
            f"tetra-{index}", played_s + np.linalg.norm(PHONE_PLACE - place) / SPEED, ((0.0, 120.0),), np.asarray(place), 0.05
        )
        for index, place in enumerate(TETRA_PLACES[:tetra_count])
    ]
    own = ListeningStation("phone", np.zeros(0), (), PHONE_PLACE, 0.05)
    phone = PlayingPhone(own, played_s + clock_error_s, -seed_error_s, seed_std_s)
    return SweepIdentifier(stations, [phone], SPEED, SweepIdentificationConfig()).identify()


@pytest.mark.parametrize("clock_error_s", [0.4, 8.0, -8.0, 180.0, -3600.0])
def test_two_tetras_find_a_clock_however_far_off(clock_error_s: float) -> None:
    result = _identify(clock_error_s, tetra_count=2)
    assert result.unaligned_reason_by_phone == {}
    assert result.offset_s_by_phone["phone"] == pytest.approx(-clock_error_s, abs=0.01)
    beyond_seed = {"phone": pytest.approx(clock_error_s, abs=0.01)} if abs(clock_error_s) > 6.0 else {}
    assert result.clock_error_beyond_seed_s_by_phone == beyond_seed


@pytest.mark.parametrize("clock_error_s", [8.0, 180.0])
def test_one_tetra_cannot_tell_the_period_and_the_reason_says_what_to_do(clock_error_s: float) -> None:
    result = _identify(clock_error_s, tetra_count=1)
    assert result.offset_s_by_phone == {}
    reason = result.unaligned_reason_by_phone["phone"]
    for part in ("too far off", f"{clock_error_s:+.1f} s", "phone_minus_true_clock_s", "clock_seed_std_s", "period (4.0 s)"):
        assert part in reason
    # The seed the reason asks for settles it.
    seeded = _identify(clock_error_s, tetra_count=1, seed_std_s=0.5, seed_error_s=clock_error_s + 0.2)
    assert seeded.offset_s_by_phone["phone"] == pytest.approx(-clock_error_s, abs=0.01)


def _session(folder: Path, *, tetra_count: int, clock_error_s: float):
    phone = SimulatedPhone("phone-a", tuple(PHONE_PLACE), 0.0, period_count=12, clock_error_s=clock_error_s)
    tetras = [SimulatedTetra(f"tetra-{i}", place) for i, place in enumerate(TETRA_PLACES[:tetra_count])]
    return simulate_session(folder, SimulationSetup([phone], tetras, seconds=65.0), 1)


def _remove_wall_time(folder: Path) -> None:
    path = folder / "phone-a" / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("\n".join(json.dumps({key: event[key] for key in event if key != "wall_ms"}) for event in events) + "\n")


def _aligned_error_s(session_path: Path, truth) -> tuple[float, tuple[str, ...]]:
    bundle_path, entries = load_session_file(session_path)
    alignment = align_session(load_tetra_bundle(bundle_path), entries)
    clock = alignment.solution.phones["phone-a"].clock
    return float(clock.time_at_sample(1e6, 0)) - float(truth.phone_time_s("phone-a", 1e6)), alignment.warnings


def test_a_clock_three_minutes_off_aligns_with_a_warning(tmp_path: Path) -> None:
    error_s, warnings = _aligned_error_s(*_session(tmp_path, tetra_count=2, clock_error_s=180.0))
    assert abs(error_s) < 1.5e-3
    assert any("about +180.0 s off true time" in warning for warning in warnings)


def test_without_wall_time_a_stated_clock_error_is_not_used_and_two_tetras_suffice(tmp_path: Path) -> None:
    session_path, truth = _session(tmp_path, tetra_count=2, clock_error_s=0.4)
    _remove_wall_time(tmp_path)
    session = json.loads(session_path.read_text())
    session["phones"][0] |= {"phone_minus_true_clock_s": 0.4, "clock_seed_std_s": 0.1}
    session_path.write_text(json.dumps(session))
    error_s, warnings = _aligned_error_s(session_path, truth)
    assert abs(error_s) < 1.5e-3
    assert any("no wall-clock time" in warning and "phone_minus_true_clock_s" in warning for warning in warnings)


def test_without_wall_time_one_tetra_refuses_for_that_reason(tmp_path: Path) -> None:
    session_path, _ = _session(tmp_path, tetra_count=1, clock_error_s=0.4)
    _remove_wall_time(tmp_path)
    bundle_path, entries = load_session_file(session_path)
    with pytest.raises(SessionNotAlignableError, match="ambiguous sweep identity.*holds no wall-clock time"):
        align_session(load_tetra_bundle(bundle_path), entries)


def test_the_run_start_gives_wall_time_when_the_timestamps_do_not(tmp_path: Path) -> None:
    """The app also writes both clocks of the run's start into session.json."""
    session_path, truth = _session(tmp_path, tetra_count=1, clock_error_s=0.4)
    stamp = next(
        event
        for event in map(json.loads, (tmp_path / "phone-a" / "events.jsonl").read_text().splitlines())
        if event["type"] == "capture_timestamp"
    )
    _remove_wall_time(tmp_path)
    run_session = tmp_path / "phone-a" / "session.json"
    run_session.write_text(
        json.dumps(json.loads(run_session.read_text()) | {"started_ns": stamp["t_ns"], "started_wall_ms": stamp["wall_ms"]})
    )
    error_s, _ = _aligned_error_s(session_path, truth)
    assert abs(error_s) < 3e-3
