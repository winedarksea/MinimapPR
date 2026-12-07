"""Pure parts of scripts/live_test/tetra_phone_source_bearing.py: plane-wave
fit, circular stats, global geometry scoring and detection matching."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "live_test"))

from tetra_bearing_math import (  # noqa: E402
    circular_mean_deg,
    circular_std_deg,
    clockwise_separation_deg,
    compass_bearing_deg,
    fit_plane_wave_direction,
    predicted_tdoa_s,
    rotation_sense,
    score_global_geometry,
    sensor_offsets_enu,
    unit_direction_from_compass,
    wrap_signed_deg,
)
from tetra_detection_scoring import MatchWindow, detection_bearings, match_detections_to_clips, score_session  # noqa: E402
from tetra_phone_playback import parse_volume_output, pink_noise_samples  # noqa: E402

TETRA_OFFSETS_M = [
    [-0.016238, 0.025, -0.010205],
    [0.027063, 0.0, -0.010205],
    [-0.016238, -0.025, -0.010205],
    [0.005413, 0.0, 0.030615],
]
NODE_ID = "sirith-tetra-6b9b"
REFERENCE_INDEX = 3
SPEED_OF_SOUND_M_S = 343.0
TRUTH_BEARINGS_DEG = [267.5, 2.5, 61.2]
PHONE_NAMES = ["pixel7a", "pixel3a", "a03s"]


def synthetic_tdoas(bearing_deg: float, elevation_deg: float, orientation: dict | None = None) -> dict[int, float]:
    offsets = sensor_offsets_enu(TETRA_OFFSETS_M, orientation)
    direction = unit_direction_from_compass(bearing_deg, elevation_deg)
    lags = predicted_tdoa_s(offsets, [0, 1, 2], REFERENCE_INDEX, direction, SPEED_OF_SOUND_M_S)
    return {index: float(lag) for index, lag in zip([0, 1, 2], lags)}


@pytest.mark.parametrize("bearing_deg,elevation_deg", [(267.5, 0.0), (2.0, 10.0), (61.0, -20.0), (180.0, 45.0)])
def test_plane_wave_fit_recovers_synthetic_direction(bearing_deg, elevation_deg):
    offsets = sensor_offsets_enu(TETRA_OFFSETS_M, None)
    fit = fit_plane_wave_direction(synthetic_tdoas(bearing_deg, elevation_deg), REFERENCE_INDEX, offsets, SPEED_OF_SOUND_M_S)
    assert fit is not None and fit.measurement_count == 3
    assert abs(wrap_signed_deg(fit.bearing_deg - bearing_deg)) <= 1.0
    assert abs(fit.elevation_deg - elevation_deg) <= 1.0
    # 1 deg grid: a half-step miss costs up to ~1.3 us on a 146 us aperture.
    assert fit.rms_residual_s < 1.5e-6
    assert fit.alternate_bearing_deg is None


def test_plane_wave_fit_applies_node_yaw():
    # yaw 90: body +x points north, so a source along body +x sits at compass 0.
    orientation = {"yaw_deg": 90.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    offsets = sensor_offsets_enu(TETRA_OFFSETS_M, orientation)
    np.testing.assert_allclose(offsets[1], [0.0, 0.027063, -0.010205], atol=1e-9)
    fit = fit_plane_wave_direction(synthetic_tdoas(0.0, 0.0, orientation), REFERENCE_INDEX, offsets, SPEED_OF_SOUND_M_S)
    assert abs(wrap_signed_deg(fit.bearing_deg)) <= 1.0


def test_sign_convention_sensor_nearer_source_arrives_first():
    # Source due east: ch1 (+x) is nearer than the reference, so tdoa < 0.
    lags = synthetic_tdoas(90.0, 0.0)
    assert lags[1] < 0.0


def test_two_lag_fit_reports_reflection_twin():
    tdoas = synthetic_tdoas(100.0, 0.0)
    two_lags = {0: tdoas[0], 1: tdoas[1]}  # plane ch0-ch1-ch3 is tilted
    fit = fit_plane_wave_direction(two_lags, REFERENCE_INDEX, sensor_offsets_enu(TETRA_OFFSETS_M, None), SPEED_OF_SOUND_M_S)
    assert fit.alternate_bearing_deg is not None
    assert abs(wrap_signed_deg(fit.bearing_deg - 100.0)) <= 1.5
    assert abs(fit.elevation_deg) <= abs(fit.alternate_elevation_deg)


def test_fit_needs_two_non_reference_lags():
    offsets = sensor_offsets_enu(TETRA_OFFSETS_M, None)
    assert fit_plane_wave_direction({0: 1e-5, 3: 0.0}, REFERENCE_INDEX, offsets, SPEED_OF_SOUND_M_S) is None


def test_circular_statistics_wrap_through_north():
    assert circular_mean_deg([350.0, 10.0]) == pytest.approx(0.0, abs=1e-9) or circular_mean_deg([350.0, 10.0]) == pytest.approx(360.0)
    assert circular_mean_deg([]) is None
    assert circular_mean_deg([0.0, 180.0]) is None
    assert circular_std_deg([42.0, 42.0, 42.0]) == pytest.approx(0.0, abs=1e-6)
    assert circular_std_deg([350.0, 10.0]) == pytest.approx(10.0, rel=0.02)
    assert compass_bearing_deg(-1.958, -0.085) == pytest.approx(267.51, abs=0.01)
    assert compass_bearing_deg(0.964, 0.530) == pytest.approx(61.2, abs=0.1)
    assert clockwise_separation_deg(350.0, 10.0) == pytest.approx(20.0)
    assert wrap_signed_deg(190.0) == pytest.approx(-170.0)


def test_pure_rotation_is_recovered():
    measured = [(truth + 30.0) % 360.0 for truth in TRUTH_BEARINGS_DEG]
    scored = score_global_geometry(PHONE_NAMES, TRUTH_BEARINGS_DEG, measured)
    assert scored["rotation_sense"] == "same"
    assert scored["best_fit_yaw_offset_deg"] == pytest.approx(30.0, abs=1e-6)
    assert scored["best_hypothesis"] == "rotation"
    assert all(abs(error) < 1e-6 for error in scored["per_phone_error_after_offset_deg"].values())
    assert all(abs(separation["error_deg"]) < 1e-6 for separation in scored["separations"])
    assert sum(separation["truth_clockwise_deg"] for separation in scored["separations"]) == pytest.approx(360.0)


def test_mirror_is_detected():
    axis_deg = 40.0
    measured = [(2.0 * axis_deg - truth) % 360.0 for truth in TRUTH_BEARINGS_DEG]
    scored = score_global_geometry(PHONE_NAMES, TRUTH_BEARINGS_DEG, measured)
    assert scored["rotation_sense"] == "mirrored"
    assert scored["best_hypothesis"] == "mirror"
    assert scored["hypotheses"]["mirror"]["rms_residual_deg"] < 1e-6
    assert scored["hypotheses"]["mirror"]["axis_deg"] % 180.0 == pytest.approx(axis_deg)
    assert rotation_sense(TRUTH_BEARINGS_DEG, measured) == "mirrored"


def test_cyclic_permutation_is_detected():
    # Truth clockwise order is pixel3a (2.5), a03s (61.2), pixel7a (267.5);
    # each phone reports the next phone's bearing (+ 10 deg), so the truth of
    # a03s matches what pixel3a measured: a03s takes pixel3a's measured mean.
    measured_by_name = {"pixel3a": 71.2, "a03s": 277.5, "pixel7a": 12.5}
    scored = score_global_geometry(PHONE_NAMES, TRUTH_BEARINGS_DEG, [measured_by_name[name] for name in PHONE_NAMES])
    assert scored["best_hypothesis"] == "cyclic_shift_2"
    assert scored["hypotheses"]["cyclic_shift_2"]["offset_deg"] == pytest.approx(10.0, abs=1e-6)
    assert scored["hypotheses"]["cyclic_shift_2"]["assignment"]["a03s"] == "pixel3a"
    assert scored["hypotheses"]["cyclic_shift_2"]["rms_residual_deg"] < 1e-6


def test_two_phones_skip_mirror_and_sense():
    scored = score_global_geometry(PHONE_NAMES[:2], TRUTH_BEARINGS_DEG[:2], [270.0, 5.0])
    assert scored["rotation_sense"] == "undetermined"
    assert set(scored["hypotheses"]) == {"rotation"}


def _node() -> dict:
    return {"id": NODE_ID, "position_m": [10.0, 20.0, 0.3], "sensor_offsets_m": TETRA_OFFSETS_M,
            "orientation": {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}}


def _detection(identifier: str, time_s: float, bearing_deg: float, **extra) -> dict:
    tdoas = synthetic_tdoas(bearing_deg, 0.0)
    east, north = np.sin(np.radians(bearing_deg)), np.cos(np.radians(bearing_deg))
    return {
        "id": identifier, "source_node_id": NODE_ID, "timestamp_ns": int(time_s * 1e9),
        "position_m": [10.0 + 5.0 * east, 20.0 + 5.0 * north, 0.3], "spatial_display_mode": "bearing_only",
        "label": "Silence", "confidence": 0.5,
        "tdoa_s": {f"{NODE_ID}:ch{index}": lag for index, lag in tdoas.items()},
        "reference_sensor": f"{NODE_ID}:ch{REFERENCE_INDEX}",
        "feature_summary": {"localization_solve_bearing": {"bearing_deg": bearing_deg, "elevation_deg": 0.0, "range_observable": False}},
        **extra,
    }


def test_detection_bearings_agree_and_flags():
    row = detection_bearings(_detection("a", 100.0, 61.0), _node(), SPEED_OF_SOUND_M_S)
    assert row["solve_bearing_deg"] == pytest.approx(61.0)
    assert row["position_bearing_deg"] == pytest.approx(61.0, abs=1e-6)
    assert abs(wrap_signed_deg(row["tdoa_fit_bearing_deg"] - 61.0)) <= 1.0
    assert not row["impossible"] and not row["all_zero"]
    impossible = _detection("b", 100.0, 61.0, tdoa_s={f"{NODE_ID}:ch0": 3e-4, f"{NODE_ID}:ch1": 0.0})
    assert detection_bearings(impossible, _node(), SPEED_OF_SOUND_M_S)["impossible"]
    zero = _detection("c", 100.0, 61.0, tdoa_s={f"{NODE_ID}:ch0": 1e-6, f"{NODE_ID}:ch1": -2e-6})
    assert detection_bearings(zero, _node(), SPEED_OF_SOUND_M_S)["all_zero"]


def test_matching_windows_dedupe_and_score_session():
    clips = [
        {"type": "clip", "index": 0, "phone": "pixel3a", "truth_bearing_deg": 2.5, "mac_start_s": 100.0, "mac_end_s": 102.5},
        {"type": "clip", "index": 1, "phone": "a03s", "truth_bearing_deg": 61.2, "mac_start_s": 109.0, "mac_end_s": 111.5},
    ]
    detections = [
        _detection("d1", 101.0, 2.0),
        _detection("d1", 101.0, 2.0),  # duplicate id across polls
        _detection("d2", 104.4, 3.0),  # inside end + 2.0 s
        _detection("d3", 108.6, 60.0),  # inside start - 0.5 s
        _detection("d4", 105.0, 200.0),  # between windows
        {**_detection("d5", 101.0, 2.0), "source_node_id": "other-node"},
    ]
    pairs = match_detections_to_clips(clips, detections, NODE_ID, MatchWindow())
    assert [(clip["phone"], detection["id"]) for clip, detection in pairs] == [("pixel3a", "d1"), ("pixel3a", "d2"), ("a03s", "d3")]
    results = score_session(clips, detections, _node(), MatchWindow(), SPEED_OF_SOUND_M_S)
    by_phone = {phone["phone"]: phone for phone in results["phones"]}
    assert by_phone["pixel3a"]["detection_count"] == 2
    assert by_phone["pixel3a"]["solve_bearing"]["circular_mean_deg"] == pytest.approx(2.5, abs=1e-6)
    assert results["global"]["solve_bearing"]["phone_count"] == 2


def test_volume_parse_and_pink_noise_band():
    assert parse_volume_output("volume is 18 in range [0..25]\n") == (18, 0, 25)
    assert parse_volume_output("garbage") is None
    samples = pink_noise_samples()
    assert np.max(np.abs(samples)) == pytest.approx(0.89)
    assert abs(samples[0]) < 1e-6 and abs(samples[-1]) < 1e-6
    spectrum = np.abs(np.fft.rfft(samples))
    frequencies = np.fft.rfftfreq(samples.size, d=1.0 / 48_000)
    out_of_band = spectrum[(frequencies > 4000.0)].sum() / spectrum.sum()
    assert out_of_band < 0.02


def test_dry_run_playback_is_round_robin_and_issues_expected_adb(tmp_path):
    from tetra_phone_playback import DEFAULT_PHONES, AdbPhone, Layout, PlaybackOptions, Stimulus, run_playback

    stimulus = Stimulus("pink_noise", tmp_path / "burst.wav", 1.0)
    phones = [AdbPhone(placement, dry_run=True) for placement in DEFAULT_PHONES]
    options = PlaybackOptions(volume=15, repeats=2, gap_s=4.0, play_margin_s=1.5, lead_in_s=2.0, maximum_clip_s=None,
                              component=None, stop_package="com.example.player", dry_run=True)
    records = run_playback(Layout(), phones, [stimulus], options, tmp_path / "log.jsonl", clock=lambda: 1000.0)
    assert [record["phone"] for record in records] == ["pixel7a", "pixel3a", "a03s"] * 2
    assert records[0]["mac_start_s"] == pytest.approx(1002.0)
    assert records[0]["mac_end_s"] == pytest.approx(1004.5)
    assert records[1]["mac_start_s"] == pytest.approx(1008.5)
    commands = [" ".join(command[3:]) for command in phones[0].issued_commands]
    assert "push " + str(tmp_path / "burst.wav") + " /sdcard/Download/mmpr_live/burst.wav" in commands
    assert any(command.startswith("shell am start -a android.intent.action.VIEW -d file:///sdcard/Download/mmpr_live/burst.wav") for command in commands)
    assert "shell am force-stop com.example.player" in commands
    assert "shell cmd media_session volume --stream 3 --set 15" in commands
