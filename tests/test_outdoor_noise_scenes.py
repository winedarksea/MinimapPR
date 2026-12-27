"""The outdoor noise tests themselves, on made-up captures: no private recording is needed."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.io import wavfile

from scripts import measure_bearing_band, measure_noise_realism
from tests import pair_weight_scenes, recorded_outdoor_noise
from tests.noise_covariance_bearings import NoiseCovarianceBearings
from tests.paired_error_statistics import Estimate, cluster_bootstrap_picks, mean_difference, percentile_changes
from tests.pair_weight_scenes import LAYOUTS, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, SceneSpec, draw_scene

RATE_HZ = 32_000
GAP_SAMPLES = (64_000, 67_200)
EVENT_SAMPLES = (160_000, 176_000)
TRUE_GAINS = np.array([1.0, 0.95, 0.1, 1.05])


@pytest.fixture(scope="module")
def capture_path(tmp_path_factory):
    """Ten seconds: shared sound of changing level, own noise loudest on channel 2, a gap and an event."""
    rng = np.random.default_rng(1)
    count = 10 * RATE_HZ
    level = np.repeat(np.exp(rng.normal(0.0, 0.8, 100)), count // 100)
    level[slice(*EVENT_SAMPLES)] = 60.0
    shared = np.convolve(rng.standard_normal(count) * level, np.ones(4) / 4.0, mode="same")
    samples = 100.0 * (TRUE_GAINS[:, None] * shared + np.array([0.1, 0.1, 0.8, 0.1])[:, None] * rng.standard_normal((4, count)))
    samples[:, slice(*GAP_SAMPLES)] = 0.0
    path = tmp_path_factory.mktemp("capture") / "0123456789.wav"
    wavfile.write(path, RATE_HZ, np.clip(samples, -32_000, 32_000).T.astype(np.int16))
    description = {
        "sample_count": count, "channel_sensor_ids": ["a", "b", "c", "d"], "sample_rate_hz": RATE_HZ,
        "missing_audio_samples": [GAP_SAMPLES],
    }
    path.with_suffix(".json").write_text(json.dumps(description), encoding="utf-8")
    return path


def test_stretches_avoid_missing_audio_and_events(capture_path) -> None:
    capture = recorded_outdoor_noise.read_capture(capture_path)
    block = int(recorded_outdoor_noise.LEVEL_BLOCK_SECONDS * SAMPLE_RATE_HZ)
    wanted = SAMPLE_RATE_HZ
    starts = capture.stretch_starts(wanted)
    assert starts.size
    scale = SAMPLE_RATE_HZ / RATE_HZ
    for start in starts:
        first, end = start * block, (start + 1) * block + wanted  # wherever in the block it begins
        for low, high in (GAP_SAMPLES, EVENT_SAMPLES):
            assert end <= low * scale or first >= high * scale
    assert capture.stretch_starts(5 * SAMPLE_RATE_HZ).size == 0


def test_a_short_read_fails(capture_path, tmp_path) -> None:
    rate_hz, samples = wavfile.read(capture_path)
    short = tmp_path / capture_path.name
    wavfile.write(short, rate_hz, samples[:-1])
    short.with_suffix(".json").write_text(capture_path.with_suffix(".json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected"):
        recorded_outdoor_noise.read_capture(short)


def test_sensitivity_is_that_for_shared_sound_not_the_plain_level(capture_path) -> None:
    capture = recorded_outdoor_noise.read_capture(capture_path)
    np.testing.assert_allclose(capture.channel_sensitivity, TRUE_GAINS / np.median(TRUE_GAINS), rtol=0.15)
    levels = np.median(np.abs(capture.samples), axis=1)  # the event hardly counts
    assert levels[2] / np.median(levels) > 2.0 * TRUE_GAINS[2]


def test_unrelated_channels_show_no_sensitivity() -> None:
    noise = np.random.default_rng(0).standard_normal((4, 5 * SAMPLE_RATE_HZ))
    assert recorded_outdoor_noise.shared_sound_sensitivity(noise, np.ones(noise.shape[1], dtype=bool)) is None


@pytest.fixture()
def one_capture(monkeypatch, capture_path):
    capture = recorded_outdoor_noise.read_capture(capture_path)
    monkeypatch.setattr(recorded_outdoor_noise, "load_captures", lambda _set: (capture,))
    monkeypatch.setattr(recorded_outdoor_noise, "capture_sensitivity", lambda _set, _name: capture.channel_sensitivity)
    return capture


def test_a_scene_gets_history_and_window_from_one_unbroken_stretch(one_capture) -> None:
    scene = draw_scene(SceneSpec("tetra", "mid", "faint", 3, "coyote", "recorded", noise_history_seconds=0.5))
    assert scene.noise_recording == one_capture.name
    sensor_ids = sorted(scene.sensor_positions)
    history = np.array([scene.sensor_noise_history[sensor_id] for sensor_id in sensor_ids], dtype=np.float64)
    assert history.shape == (4, SAMPLE_RATE_HZ // 2)
    # Found in the capture up to one factor and a constant, and the window's scale is the same.
    heard = history[0] - history[0].mean()
    power = np.convolve(one_capture.samples[0] ** 2, np.ones(heard.size), mode="valid")
    first = int(np.argmax(np.correlate(one_capture.samples[0], heard, mode="valid") / np.sqrt(np.maximum(power, 1.0))))
    original = one_capture.samples[:, first : first + heard.size]
    centred = original - original.mean(axis=1, keepdims=True)
    scale = float(heard @ centred[0] / (centred[0] @ centred[0]))
    assert scale > 0.0
    np.testing.assert_allclose(history - history.mean(axis=1, keepdims=True), scale * centred, atol=1e-3 * np.abs(history).max())
    # The window goes on where the history ends, at the same scale: channel 2 hardly hears the call.
    window = scene.sensor_windows[sensor_ids[2]].astype(np.float64)
    behind = one_capture.samples[2, first + heard.size : first + heard.size + window.size]
    assert float(window @ behind / (behind @ behind)) == pytest.approx(scale, rel=0.1)
    # Channel 2 hears the call as weakly as it hears any shared sound.
    snr_db = np.array([scene.sensor_snr_db[sensor_id] for sensor_id in sensor_ids])
    assert snr_db[2] < snr_db[[0, 1, 3]].min() - 10.0


def test_the_other_channel_reading_moves_the_weak_microphone(one_capture) -> None:
    weakest = {}
    for reading in recorded_outdoor_noise.CHANNEL_READINGS:
        scene = draw_scene(SceneSpec("tetra", "mid", "faint", 3, "coyote", "recorded", channel_reading=reading))
        weakest[reading] = min(scene.sensor_snr_db, key=scene.sensor_snr_db.get)
    assert weakest == {"as stored": "node-0:2", "2 and 3 swapped": "node-0:3"}


@pytest.mark.parametrize("reading", recorded_outdoor_noise.CHANNEL_READINGS)
def test_the_layout_without_the_weak_channel_lacks_it_in_both_readings(one_capture, reading: str) -> None:
    scene = draw_scene(SceneSpec("tetra, 3 mics", "mid", "medium", 3, "coyote", "recorded", channel_reading=reading))
    assert min(scene.sensor_snr_db.values()) > max(scene.sensor_snr_db.values()) - 5.0
    heights_m = [position[2] for position in scene.sensor_positions.values()]
    # As stored the lost microphone is one of the level base; read the other way it is the top one.
    assert (np.ptp(heights_m) < 1e-9) == (reading != "as stored")


def test_one_recording_is_never_given_to_several_nodes() -> None:
    with pytest.raises(ValueError, match="one tetra node"):
        draw_scene(SceneSpec("tetra x3, 12 m", "mid", "faint", 0, "coyote", "recorded"))


@pytest.mark.parametrize("method", ["today", "noise_subtracted", "whitened", "whitened_with_switch"])
def test_every_example_method_finds_a_clear_call(method: str) -> None:
    positions_m = np.asarray(LAYOUTS["tetra"].node_offsets_m[0])
    rng = np.random.default_rng(3)
    direction = np.array([math.cos(2.0), math.sin(2.0), 0.2])
    direction /= np.linalg.norm(direction)
    samples = 3_840
    spectrum = np.fft.rfft(rng.standard_normal(samples)) * (np.fft.rfftfreq(samples, 1 / SAMPLE_RATE_HZ) < 6_000)
    frequencies_hz = np.fft.rfftfreq(samples, 1.0 / SAMPLE_RATE_HZ)
    call = np.array([
        np.fft.irfft(spectrum * np.exp(2j * np.pi * frequencies_hz * float(offset @ direction) / SOUND_SPEED_MPS), n=samples)
        for offset in positions_m - positions_m.mean(axis=0)
    ])
    noise = 0.03 * rng.standard_normal((4, SAMPLE_RATE_HZ))
    bearings = NoiseCovarianceBearings(call + noise[:, :samples], noise, positions_m, SAMPLE_RATE_HZ, SOUND_SPEED_MPS)
    assert measure_noise_realism.azimuth_error_deg(getattr(bearings, method)(), direction) < 5.0


def test_intervals_treat_one_recording_as_one_sample() -> None:
    rng = np.random.default_rng(4)
    recordings = np.repeat(np.arange(6), 50)
    old = np.full(300, 10.0)
    new = old * np.exp(0.5 * rng.standard_normal(6))[recordings]
    width = lambda clusters: (lambda e: e.high - e.low)(percentile_changes(old, new, (50,), cluster_bootstrap_picks(clusters))[0][0])  # noqa: E731
    assert width(recordings) > 3.0 * width(np.arange(300))
    change = mean_difference(np.zeros(300), np.ones(300), cluster_bootstrap_picks(recordings))
    assert change == Estimate(1.0, 1.0, 1.0)


def realism_result(real_ratio: float, swapped_factor: float = 4.0, jump_deg: float = 80.0) -> dict:
    """Scores as ``measure_noise_realism`` saves them, with chosen outcomes."""
    rng, scenes = np.random.default_rng(6), []
    for noise, ratio in (("road", 0.2), ("recorded", real_ratio)):
        for index in range(160):
            error = 10.0 * math.exp(0.3 * rng.standard_normal())
            errors = {"today": error, "engine": error, "engine, node turned 90 deg": 9.0 * error, "engine, two channels swapped": swapped_factor * error}
            errors |= dict.fromkeys(measure_noise_realism.METHODS, ratio * error)
            recording = f"capture-{index % 8}" if noise == "recorded" else None
            scenes.append({"noise": noise, "reading": "as stored", "recording": recording, "errors_deg": errors})
    return {"scenes": scenes, "noise_only": [{"reading": "as stored", "jumps_deg": [jump_deg] * 9}]}


def test_the_verdict_passes_noise_that_exposes_the_bad_example_and_fails_every_broken_kind() -> None:
    assert measure_noise_realism.report(realism_result(1.0))
    for broken in (
        realism_result(0.2),  # real noise flatters the bad example as simulated traffic did
        realism_result(1.0, swapped_factor=1.2),
        realism_result(1.0, jump_deg=5.0),
    ):
        assert not measure_noise_realism.report(broken)


def test_the_bearing_scorer_gives_every_build_the_same_full_scenes() -> None:
    specs = measure_bearing_band.scene_specs(range(2), ("tetra",), ("mid",), ("recorded", "road"), with_history=True)
    recorded = [spec for spec in specs if spec.noise_kind == "recorded"]
    assert {spec.channel_reading for spec in recorded} == set(recorded_outdoor_noise.CHANNEL_READINGS)
    assert all(spec.capsule_errors for spec in recorded)
    assert all(spec.noise_history_seconds == measure_bearing_band.HISTORY_SECONDS for spec in specs)
    assert len(specs) == len(set(specs)) == 2 * 9 * 3 * 3


def test_the_scene_digest_covers_all_that_the_solvers_get() -> None:
    digests = set()
    changes = ("none", "source_m", "sensor_windows", "sensor_noise_history", "sensor_positions", "sensor_clock_std_s", "sensor_node_ids")
    for change in changes:
        scene = draw_scene(SceneSpec("tetra", "mid", "faint", 3, "coyote", noise_history_seconds=0.1))
        if change == "source_m":
            scene.source_m[0] += 1.0e-3
        elif change == "sensor_node_ids":
            scene.sensor_node_ids["node-0:1"] = "node-9"
        elif change != "none":
            by_sensor = getattr(scene, change)
            by_sensor["node-0:1"] = by_sensor["node-0:1"] + 1.0e-3
        digests.add(measure_bearing_band.scene_digest(scene))
    assert len(digests) == len(changes)


def test_capsule_errors_change_the_call_by_gain_phase_and_position(monkeypatch) -> None:
    drawn_errors, windows = pair_weight_scenes._capsule_errors, []
    for kept in ("none", "gain", "phase", "position"):
        def some_errors(spec, count, kept=kept):
            gains, shifts_m = drawn_errors(spec, count)
            kept_gains = {"gain": np.abs(gains), "phase": gains / np.abs(gains)}.get(kept, np.ones_like(gains))
            return kept_gains, shifts_m * (kept == "position")

        monkeypatch.setattr(pair_weight_scenes, "_capsule_errors", some_errors)
        scene = draw_scene(SceneSpec("tetra", "mid", "strong", 3, "coyote", capsule_errors=True))
        windows.append(np.array([scene.sensor_windows[sensor_id] for sensor_id in sorted(scene.sensor_windows)]))
    for changed in windows[1:]:
        assert not np.allclose(changed, windows[0], atol=1e-3 * np.abs(windows[0]).max())


def test_the_open_bearing_report_refuses_recorded_noise() -> None:
    with pytest.raises(ValueError, match="localization_change_gate"):
        measure_bearing_band.compare([{"recording": "a"}], "azimuth_deg")
