"""Reading phone run folders: truncated files, capture breaks and GNSS events."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.alignment_config import PhoneRecordingConfig
from minimappr.calibration.phone_alignment.approximate_phone_clock import ApproximatePhoneClock
from minimappr.calibration.phone_alignment.capture_breaks import (
    CaptureBreak,
    CaptureTimestamp,
    breaks_from_gap_events,
    breaks_from_own_sweep_intervals,
    breaks_from_timestamps,
    merge_overlapping_breaks,
    segment_index_of,
    segment_sample_ranges,
)
from minimappr.calibration.phone_alignment.phone_gnss_fixes import parse_gnss_fixes
from minimappr.calibration.phone_alignment.phone_run_folder import PhoneRunFolderError, load_phone_run_folder
from minimappr.calibration.phone_alignment.session_description import SessionDescriptionError, load_session_file

RATE = 48_000
CONFIG = PhoneRecordingConfig()


def _wav(samples: np.ndarray, declared_bytes: int) -> bytes:
    data = samples.astype("<i2").tobytes()
    fields = [(16, 4), (1, 2), (1, 2), (RATE, 4), (RATE * 2, 4), (2, 2), (16, 2)]
    fmt = b"".join(value.to_bytes(size, "little") for value, size in fields)
    return b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + fmt + b"data" + declared_bytes.to_bytes(4, "little") + data


def _write_run(folder: Path, events: list[dict], tail: str = "") -> Path:
    folder.mkdir()
    (folder / "capture.wav").write_bytes(_wav(np.arange(1000), declared_bytes=0))
    waveform = {"kind": "updown_hfm", "band_low_hz": 400.0, "band_high_hz": 3200.0, "duration_s": 0.05}
    (folder / "session.json").write_text(json.dumps({"schedule": {"waveform": waveform}}))
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n" + tail)
    return folder


STAMP = {"t_ns": 10, "type": "capture_timestamp", "frame_position": 0, "nano_time": 5, "wall_ms": 1}


def test_a_killed_run_still_loads(tmp_path: Path) -> None:
    """Header says 0 bytes and the last event line is cut: both happen when the app is killed."""
    emission = {"t_ns": 20, "type": "emission", "emission_index": 1, "output_frame_index": 9, "target_ns": 30}
    skipped = {**emission, "emission_index": 2, "played": False}
    run = load_phone_run_folder(_write_run(tmp_path / "run", [STAMP, emission, skipped], '{"t_ns": 3, "ty'))
    assert run.samples.shape == (1000,)
    assert [sweep.emission_index for sweep in run.played_sweeps] == [1]
    assert run.unparsed_event_line_count == 1
    assert run.wall_minus_nano_ns == 1_000_000 - 10


def test_a_run_without_capture_timestamps_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PhoneRunFolderError, match="capture_timestamp"):
        load_phone_run_folder(_write_run(tmp_path / "run", []))


def _stamps(lost_after: int | None = None, outlier: int | None = None) -> list[CaptureTimestamp]:
    stamps = []
    for k in range(20):
        nano = k * 1_000_000_000
        if lost_after is not None and k > lost_after:
            nano += 527_000_000
        if outlier == k:
            nano += 761_000_000
        stamps.append(CaptureTimestamp(k * RATE, nano))
    return stamps


def test_a_persistent_timestamp_step_is_a_break_and_an_outlier_is_not() -> None:
    (found,) = breaks_from_timestamps(_stamps(lost_after=9), RATE, CONFIG)
    assert (found.first_sample, found.last_sample) == (9 * RATE, 10 * RATE)
    assert found.missing_seconds == pytest.approx(0.527, abs=1e-6)
    assert breaks_from_timestamps(_stamps(outlier=9), RATE, CONFIG) == []


@pytest.mark.parametrize("outlier", [7, 19])
def test_one_stray_timestamp_does_not_move_the_phone_clock(outlier: int) -> None:
    clock = ApproximatePhoneClock(_stamps(outlier=outlier), [], RATE, 20 * RATE)
    for second in (0.5, 10.0, 19.5):
        assert clock.nano_time_at_sample(second * RATE) == pytest.approx(second * 1e9, abs=1e3)


def test_the_phone_clock_follows_the_measured_rate() -> None:
    stamps = [CaptureTimestamp(k * RATE, round(k * 1_000_050_000)) for k in range(20)]
    clock = ApproximatePhoneClock(stamps, [], RATE, 20 * RATE)
    assert clock.nano_time_at_sample(19 * RATE) == pytest.approx(19 * 1_000_050_000, abs=1e3)


def test_a_recording_cut_short_is_measured_and_an_empty_one_refused(tmp_path: Path) -> None:
    folder = _write_run(tmp_path / "run", [STAMP, {**STAMP, "frame_position": 1000 + 5 * RATE}])
    assert load_phone_run_folder(folder).missing_end_seconds == pytest.approx(5.0)
    (folder / "capture.wav").write_bytes(_wav(np.zeros(0), declared_bytes=0))
    with pytest.raises(PhoneRunFolderError, match="holds no audio"):
        load_phone_run_folder(folder)


def test_app_gap_reports_add_only_what_timestamps_miss() -> None:
    located = breaks_from_timestamps(_stamps(lost_after=9), RATE, CONFIG)
    same_loss = {"type": "capture_gap", "source": "timestamp_step", "got_frame": 11 * RATE, "missing_frames": 25296}
    other_loss = {"type": "capture_gap", "source": "timestamp_step", "got_frame": 18 * RATE, "missing_frames": 4800}
    failed_read = {"type": "capture_gap", "source": "failed_read", "expected_frame": 700, "got_frame": 701}
    extra = breaks_from_gap_events([same_loss, other_loss, failed_read], located, RATE, CONFIG)
    assert [item.reason for item in extra] == ["reported_capture_gap", "failed_read"]
    assert extra[0].last_sample == 18 * RATE and extra[0].missing_seconds == pytest.approx(0.1)


def test_a_small_slip_between_own_sweeps_is_a_break_and_one_bad_pick_is_not() -> None:
    played = np.arange(20) * 4.0 * RATE
    slipped = 1000.0 + played * (1.0 + 20e-6) - np.where(np.arange(20) >= 12, 200.0, 0.0)
    breaks, mistimed = breaks_from_own_sweep_intervals(played, slipped, RATE, CONFIG)
    assert [(item.first_sample, item.last_sample) for item in breaks] == [(slipped[11], slipped[12])]
    assert not mistimed.any()
    hopped = 1000.0 + played + np.where(np.arange(20) == 7, 12.0, 0.0)
    breaks, mistimed = breaks_from_own_sweep_intervals(played, hopped, RATE, CONFIG)
    assert breaks == [] and np.flatnonzero(mistimed).tolist() == [7]


def test_audio_where_a_break_may_lie_belongs_to_no_stretch() -> None:
    breaks = merge_overlapping_breaks([CaptureBreak(100.0, 200.0, "a"), CaptureBreak(150.0, 300.0, "b")])
    assert [(item.first_sample, item.last_sample) for item in breaks] == [(150.0, 200.0)]
    assert [segment_index_of(sample, breaks) for sample in (10.0, 175.0, 250.0)] == [0, None, 1]
    assert segment_sample_ranges(breaks, 400) == [(0, 150), (200, 400)]


def test_gnss_fixes_without_an_accuracy_are_counted_not_guessed() -> None:
    good = {"type": "gnss_fix", "latitude_deg": 45.0, "longitude_deg": -93.0, "horizontal_accuracy_m": 4.0, "utc_ms": 7}
    events = [
        good,
        {**good, "horizontal_accuracy_m": None},
        {**good, "latitude_deg": math.nan},
        {**good, "horizontal_accuracy_m": 0.0},
        {"type": "marker"},
    ]
    fixes, unusable = parse_gnss_fixes(events)
    assert len(fixes) == 1 and fixes[0].horizontal_accuracy_m == 4.0 and fixes[0].utc_ms == 7.0
    assert unusable == 3


@pytest.mark.parametrize(
    "phone",
    [
        {"node_id": "a", "run_directory": "a", "taped_position_m": [1, 2, 3]},  # no accuracy
        {"node_id": "a", "run_directory": "a", "taped_positon_m": [1, 2, 3], "position_std_m": 0.1},  # typo
        {"node_id": "a", "run_directory": "a", "phone_minus_true_clock_s": 0.5},  # no seed accuracy
    ],
)
def test_incomplete_operator_statements_are_refused(tmp_path: Path, phone: dict) -> None:
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"bundle": "b.zip", "phones": [phone]}))
    with pytest.raises(SessionDescriptionError):
        load_session_file(path)
