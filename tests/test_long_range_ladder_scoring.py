"""Fast tests of the long-range ladder gate (use-case plan 0F): sources, scene
layout, per-emission scoring, aggregates, criteria and the admission adapter.
The full gate is opt-in (``tests/test_long_range_ladder_gate.py``)."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.sim.fixture_audio_scenarios import SIM_ENVIRONMENT
from minimappr.sim.long_range_admission_criteria import (
    admission_cell_metrics,
    modelled_trigger_flags,
    offline_trigger_noise_metrics,
)
from minimappr.config import Settings
from minimappr.sim.long_range_ladder_app_environment import ladder_app_environment, production_default_environment
from minimappr.sim.long_range_ladder_config import (
    SOURCE_KIND_HOWL,
    SOURCE_KIND_IMPULSE,
    LadderSceneConfig,
    LadderScoringConfig,
    LongRangeLadderCriteriaConfig,
    SyntheticSourceConfig,
    quick_gate_config,
)
from minimappr.sim.long_range_ladder_gate import _parse_environment_assignments, _selected_backends
from minimappr.sim.long_range_ladder_metrics import cell_table, gate_criteria, ladder_summary_metrics
from minimappr.sim.long_range_ladder_scenes import (
    LadderBundle,
    LadderEmission,
    ladder_scenario,
    pcm16_wav_bytes,
    silence_between_calls_seconds,
    triangle_node_devices,
)
from minimappr.sim.long_range_ladder_scoring import (
    EmissionScore,
    NoiseTailScore,
    direct_observations,
    labelled_event_ids,
    merged_trigger_event_count,
    node_for_sensor,
    score_emissions,
    score_noise_tail,
    sidecar_observations,
)
from minimappr.sim.long_range_ladder_sources import (
    loudest_window,
    prepare_source_clips,
    synthetic_howl,
    synthetic_howl_frequency_track_hz,
    synthetic_impulse,
)
from minimappr.sim.replay_app_session import UploadReceipt
from minimappr.sim.synthetic_noise_backgrounds import RAIN_BACKGROUND
from minimappr.sim.use_case_replay_bridge import IngestBackend

NS = 1_000_000_000
BUNDLE_START_NS = 1_763_700_000_000_000_000
SHIFT_NS = 5 * NS
NODE_POSITIONS = {"tetra-a": (0.0, 46.0, 1.5), "tetra-b": (-40.0, -23.0, 1.5), "tetra-c": (40.0, -23.0, 1.5)}
SCORING = LadderScoringConfig()


def _emission(event_id: str, kind: str, position, emission_start: float, duration: float, snr: float = 6.0) -> LadderEmission:
    speed = 343.0
    arrivals = {
        node: emission_start + math.dist(position, node_position) / speed for node, node_position in NODE_POSITIONS.items()
    }
    return LadderEmission(
        event_id=event_id,
        kind_name=kind,
        individual_id=event_id,
        distance_m=math.dist(position[:2], (0.0, 0.0)),
        target_snr_db=snr,
        measured_snr_db=snr,
        source_level_db_spl_at_1m=100.0,
        position_m=position,
        emission_start_seconds=emission_start,
        duration_seconds=duration,
        arrival_start_seconds_by_node=arrivals,
        nearest_node_id=min(arrivals, key=arrivals.get),
    )


def _bundle(*emissions: LadderEmission, capture_seconds: float = 60.0) -> LadderBundle:
    return LadderBundle(
        kind_name=emissions[0].kind_name if emissions else "rain_noise",
        bundle_path=Path("unused.zip"),
        node_positions_m=NODE_POSITIONS,
        bundle_start_ns=BUNDLE_START_NS,
        capture_seconds=capture_seconds,
        emissions=tuple(emissions),
    )


def _replay_ns(bundle_seconds: float) -> int:
    return BUNDLE_START_NS + SHIFT_NS + int(bundle_seconds * NS)


def _to_bundle_seconds(replay_ns: int) -> float:
    return (replay_ns - SHIFT_NS - BUNDLE_START_NS) / NS


# ---------------------------------------------------------------- sources


def test_synthetic_impulse_is_a_30_ms_blast_with_an_instant_rise():
    config = SyntheticSourceConfig()
    impulse = synthetic_impulse(config)
    assert impulse.size == round(config.impulse_duration_seconds * config.wav_sample_rate_hz)
    energy = np.cumsum(impulse.astype(np.float64) ** 2)
    # Most energy in the first 5 ms, peak within the first half millisecond.
    assert energy[int(0.005 * config.wav_sample_rate_hz)] / energy[-1] > 0.6
    assert int(np.argmax(np.abs(impulse))) < int(0.0005 * config.wav_sample_rate_hz)


def test_synthetic_howl_stays_narrowband_between_its_start_and_peak_frequencies():
    config = SyntheticSourceConfig()
    times = np.arange(int(config.howl_duration_seconds * 1000)) / 1000.0
    track = synthetic_howl_frequency_track_hz(config, times)
    assert track.min() >= config.howl_start_hz - config.howl_vibrato_depth_hz - 1e-6
    assert track.max() <= config.howl_peak_hz + config.howl_vibrato_depth_hz + 1e-6
    howl = synthetic_howl(config)
    spectrum = np.abs(np.fft.rfft(howl))
    frequencies = np.fft.rfftfreq(howl.size, 1.0 / config.wav_sample_rate_hz)
    in_fundamental = (frequencies >= config.howl_start_hz - 50) & (frequencies <= config.howl_peak_hz + 50)
    assert np.sum(spectrum[in_fundamental] ** 2) / np.sum(spectrum**2) > 0.7


def test_loudest_window_finds_the_call_inside_silence():
    sample_rate = 1000
    recording = np.zeros(10 * sample_rate)
    recording[6000:7000] = 1.0
    window = loudest_window(recording, sample_rate, window_seconds=2.0, hop_seconds=0.1)
    assert window.size == 2 * sample_rate and np.sum(window) == pytest.approx(1000.0)


def test_prepare_source_clips_names_each_snr_step_and_needs_coyote_recordings(tmp_path):
    clips = prepare_source_clips(SOURCE_KIND_IMPULSE, (3.0, 20.0), tmp_path, SyntheticSourceConfig())
    assert [clip.clip.short_code for clip in clips] == ["snr0", "snr1"]
    assert [clip.target_snr_db for clip in clips] == [3.0, 20.0]
    assert all(clip.clip.file_path.is_file() for clip in clips)
    with pytest.raises(FileNotFoundError):
        prepare_source_clips("coyote", (3.0,), tmp_path, SyntheticSourceConfig(), coyote_recordings=[])


# ---------------------------------------------------------------- scenes


def test_ladder_scenario_places_every_cell_around_a_triangle_without_overlapping_arrivals(tmp_path):
    scene = LadderSceneConfig(distances_m=(100.0, 1000.0), snr_steps_db=(3.0, 20.0))
    clips = prepare_source_clips(SOURCE_KIND_HOWL, scene.snr_steps_db, tmp_path, SyntheticSourceConfig())
    scenario, cells = ladder_scenario(SOURCE_KIND_HOWL, clips, scene)
    devices = triangle_node_devices(scene)
    assert scenario["devices"] == devices and len(devices) == 3
    centroid = np.mean([device["position_m"][:2] for device in devices], axis=0)
    assert np.allclose(centroid, 0.0, atol=1e-3)
    assert len(scenario["sources"]) == len(cells) == 4
    speed = 331.3 + 0.606 * SIM_ENVIRONMENT["temperature_c"]
    windows = []
    for source in scenario["sources"]:
        call = source["calls"][0]
        assert call["level_db_spl_at_1m"] == scene.calibration_source_level_db_spl_at_1m
        clip, _distance = cells[source["individual_id"]]
        delays = [math.dist(source["position_m"], device["position_m"]) / speed for device in devices]
        windows.append((call["start_s"] + min(delays), call["start_s"] + max(delays) + clip.clip.duration_s))
    windows.sort()
    assert all(earlier[1] < later[0] for earlier, later in zip(windows, windows[1:]))
    assert silence_between_calls_seconds(scene) > 1000.0 / speed


def test_pcm16_wav_bytes_round_trips_through_the_bundle_reader_scale():
    audio = np.array([[0.5, -0.25, 0.0], [0.1, 0.2, -0.3]])
    with wave.open(io.BytesIO(pcm16_wav_bytes(audio, 48_000))) as reader:
        assert reader.getnchannels() == 2 and reader.getframerate() == 48_000
        decoded = np.frombuffer(reader.readframes(3), dtype="<i2").reshape(3, 2).T / 32767.0
    assert np.allclose(decoded, audio, atol=1.0 / 32767.0)


# ---------------------------------------------------------------- scoring


MINIMUM_LOCALIZATION_CONFIDENCE = 0.3


def _sidecar_manifest(
    manifest_type: str,
    centre_s: float,
    position,
    *,
    cross_node: bool,
    solve_id: str,
    attempt="event_trigger_noise_floor_relative",
    confidence: float = 0.8,
):
    return {
        "manifest_type": manifest_type,
        "localization": {
            "resolved_algorithm": "srp_phat",
            "confidence": confidence,
            "position_m": position,
            "pair_tdoas": [{"ch_a": 0, "ch_b": 4, "is_cross_node": cross_node}],
            "solve_provenance": {
                "attempt_kind": attempt,
                "solve_id": solve_id,
                "reporting_node_id": "tetra-a",
                "window_center_time_ns": _replay_ns(centre_s),
            },
        },
    }


def test_sidecar_scoring_reads_triggers_cross_node_solves_and_event_clips():
    impulse = _emission("e1", SOURCE_KIND_IMPULSE, (0.0, 1000.0, 3.0), 2.0, 0.03)
    missed = _emission("e2", SOURCE_KIND_IMPULSE, (300.0, 0.0, 3.0), 12.0, 0.03)
    demoted = _emission("e3", SOURCE_KIND_IMPULSE, (0.0, -600.0, 3.0), 22.0, 0.03)
    bundle = _bundle(impulse, missed, demoted)
    arrival = impulse.first_arrival_seconds
    clip_manifest = {
        "manifest_type": "classifier_render",
        "classifier_render": {"render_start_ns": _replay_ns(arrival - 0.5), "render_end_ns": _replay_ns(arrival + 2.5), "clip_kind": "event"},
    }
    manifests = [
        _sidecar_manifest("localization_result", arrival + 0.05, [10.0, 990.0, 3.0], cross_node=True, solve_id="s1"),
        _sidecar_manifest("classifier_render", arrival + 0.05, [10.0, 990.0, 3.0], cross_node=True, solve_id="s1"),
        # A scheduled render's solve is neither a trigger nor an event solve.
        _sidecar_manifest("localization_result", missed.first_arrival_seconds, [300.0, 0.0, 3.0], cross_node=False, solve_id="s2", attempt="scheduled_classifier_render"),
        # Below min_localization_confidence: published by the sidecar, demoted by the app.
        _sidecar_manifest(
            "localization_result", demoted.first_arrival_seconds + 0.05, [0.0, -600.0, 3.0], cross_node=True, solve_id="s3", confidence=0.1
        ),
        clip_manifest,
    ]
    observations = sidecar_observations(
        manifests, [], _to_bundle_seconds, minimum_localization_confidence=MINIMUM_LOCALIZATION_CONFIDENCE
    )
    assert len(observations.triggers) == 2 and len(observations.solves) == 1
    first, second, third = score_emissions(bundle, observations, set(), SCORING)
    assert first.detected and first.localized and first.cross_node_solve and first.clipped and first.bearing_correct
    assert first.best_bearing_error_deg < 1.0
    assert not (second.detected or second.localized or second.clipped)
    assert third.detected and not (third.localized or third.cross_node_solve)


def test_direct_scoring_reads_triggered_frames_and_localized_detections():
    howl = _emission("h1", SOURCE_KIND_HOWL, (500.0, 0.0, 3.0), 3.0, 2.5)
    bundle = _bundle(howl)
    arrival = howl.first_arrival_seconds
    receipt = UploadReceipt(
        node_id="tetra-c", upload_index=0, accepted=True,
        frame_results=({"start_time_ns": _replay_ns(arrival + 0.02), "triggered": True}, {"start_time_ns": _replay_ns(arrival + 0.04), "triggered": False}),
    )
    detection = {
        "timestamp_ns": _replay_ns(arrival + 0.1),
        "reporting_modality": "localized",
        "position_m": [480.0, -60.0, 2.0],
        "source_node_id": "tetra-c",
        "reference_sensor": "tetra-c:ch0",
        "source_sensors": ["tetra-c:ch0", "tetra-b:ch1"],
        "tdoa_s": {"tetra-b:ch1": 0.01},
        "report_window_start_ns": _replay_ns(arrival - 15.0),
        "report_window_end_ns": _replay_ns(arrival + 15.0),
        "label": "howl",
    }
    observations = direct_observations([receipt], [detection], list(NODE_POSITIONS), _to_bundle_seconds)
    (score,) = score_emissions(bundle, observations, set(), SCORING)
    # Two nodes' sensors in one solve: cross-node, measured from the centroid.
    assert score.detected and score.localized and score.cross_node_solve
    assert not score.clipped  # a 30 s report window is a survey render, not an event clip
    assert score.position_error_m == pytest.approx(math.dist((480.0, -60.0), (500.0, 0.0)))


def test_direct_scoring_reads_the_impulse_event_clip_span_over_the_report_window():
    shot = _emission("i1", SOURCE_KIND_IMPULSE, (0.0, 200.0, 3.0), 2.0, 0.03)
    bundle = _bundle(shot)
    arrival = shot.first_arrival_seconds
    detection = {
        "timestamp_ns": _replay_ns(arrival),
        "reporting_modality": "omni",
        "position_m": None,
        "report_window_start_ns": _replay_ns(arrival - 15.0),
        "report_window_end_ns": _replay_ns(arrival + 15.0),
        # Stamped by core/impulse_detector_family.impulse_detection_features: a 1 s event clip.
        "feature_summary": {
            "classifier_clip_start_ns": _replay_ns(arrival - 0.1),
            "classifier_clip_end_ns": _replay_ns(arrival + 0.9),
            "classifier_clip_kind": "event",
        },
    }
    observations = direct_observations([], [detection], list(NODE_POSITIONS), _to_bundle_seconds)
    assert [clip.clip_kind for clip in observations.clips] == ["event"]
    (score,) = score_emissions(bundle, observations, set(), SCORING)
    assert score.clipped


def test_labels_are_associated_at_arrival_time_not_emission_time():
    far = _emission("c1", "coyote", (0.0, 1000.0, 3.0), 2.0, 3.0)
    near = _emission("c2", "coyote", (0.0, 120.0, 3.0), 20.0, 3.0)
    bundle = _bundle(far, near)
    detections = [
        # Stamped at the far call's arrival (~2.8 s after emission): beyond the 2 s slop of the emission window.
        {"timestamp_ns": _replay_ns(far.first_arrival_seconds + 0.5), "label": "Coyote", "reporting_modality": "omni", "position_m": None},
        {"timestamp_ns": _replay_ns(near.first_arrival_seconds + 0.5), "label": "winter wren", "reporting_modality": "omni", "position_m": None},
    ]
    assert labelled_event_ids(bundle, detections, SHIFT_NS, SCORING) == {"c1"}


def test_noise_tail_merges_multi_node_triggers_and_counts_target_labels():
    impulse = _emission("e1", SOURCE_KIND_IMPULSE, (0.0, 200.0, 3.0), 2.0, 0.03)
    bundle = _bundle(impulse, capture_seconds=40.0)
    tail_start = bundle.noise_tail_start_seconds(SCORING.noise_tail_exclusion_seconds)
    receipts = [
        UploadReceipt(node_id=node, upload_index=0, accepted=True, frame_results=({"start_time_ns": _replay_ns(tail_start + offset), "triggered": True},))
        for node, offset in (("tetra-a", 5.0), ("tetra-b", 5.2), ("tetra-c", 15.0))
    ]
    detections = [{"timestamp_ns": _replay_ns(tail_start + 6.0), "label": "Gunshot, gunfire"}]
    observations = direct_observations(receipts, detections, list(NODE_POSITIONS), _to_bundle_seconds)
    tail = score_noise_tail(bundle, observations, frozenset({"gunshot, gunfire"}), SCORING)
    assert tail.false_trigger_events == 2 and tail.false_target_label_detections == 1
    assert tail.exposure_seconds == pytest.approx(40.0 - tail_start)
    assert merged_trigger_event_count([], 0.8) == 0


def test_node_for_sensor_matches_whole_node_prefixes():
    assert node_for_sensor("tetra-a:ch3", ["tetra-a", "tetra-b"]) == "tetra-a"
    assert node_for_sensor("other:ch0", ["tetra-a"]) is None


# ---------------------------------------------------------------- metrics and criteria


def _score(kind: str, snr: float, **flags) -> EmissionScore:
    defaults = dict(detected=False, localized=False, bearing_correct=False, cross_node_solve=False, clipped=False, labelled=False)
    defaults.update(flags)
    return EmissionScore(
        event_id=f"{kind}-{snr}", kind_name=kind, distance_m=1000.0, target_snr_db=snr, measured_snr_db=snr,
        source_level_db_spl_at_1m=100.0, source_recording=None, best_bearing_error_deg=2.0 if flags.get("localized") else None,
        position_error_m=None, **defaults,
    )


def test_summary_metrics_feed_the_impulse_and_howl_criteria():
    scores = [
        _score(SOURCE_KIND_IMPULSE, 20.0, detected=True, localized=True, bearing_correct=True, clipped=True),
        _score(SOURCE_KIND_IMPULSE, 3.0),
        _score(SOURCE_KIND_HOWL, 3.0, detected=True, localized=True, cross_node_solve=True),
        _score(SOURCE_KIND_HOWL, 6.0),
        _score(SOURCE_KIND_HOWL, 20.0, cross_node_solve=True),
    ]
    rain = NoiseTailScore("rain_noise", exposure_seconds=60.0, false_trigger_events=2, false_target_label_detections=0)
    metrics = ladder_summary_metrics(scores, [], rain, SCORING)
    assert metrics["ladder_impulse_localized_and_clipped_count"] == 1
    assert metrics["ladder_howl_low_snr_cross_node_solve_fraction"] == pytest.approx(0.5)
    assert metrics["rain_scene_false_triggers_per_hour"] == pytest.approx(120.0)
    assert metrics["ladder_impulse_detected_rate"] == pytest.approx(0.5)
    rows = cell_table(scores)
    assert {(row["kind"], row["target_snr_db"]) for row in rows} == {(score.kind_name, score.target_snr_db) for score in scores}


def test_criteria_follow_the_wave2_flip_bars_per_backend():
    criteria = LongRangeLadderCriteriaConfig(rain_scene_false_triggers_per_hour_baseline_by_backend={"rust_sidecar": 10.0, "python_direct": 20.0})
    direct = {criterion.name: criterion for criterion in gate_criteria(IngestBackend.PYTHON_DIRECT, criteria)}
    sidecar = {criterion.name: criterion for criterion in gate_criteria(IngestBackend.RUST_SIDECAR, criteria)}
    assert direct["relative_trigger_quiet_admission"].threshold == 0.69
    assert direct["relative_trigger_rain_false_triggers_per_hour"].threshold == 77.0
    # The relative bar reads the broadband trigger's own rate (impulse openings excluded).
    assert direct["relative_trigger_rain_false_triggers_per_hour"].metric == "offline_rain_steady_broadband_false_triggers_per_hour"
    assert direct["impulse_chips_admitted"].threshold == 0.75
    assert direct["impulse_startup_false_triggers_30s"].threshold == 6
    assert direct["rain_false_triggers_not_above_baseline"].threshold == 20.0
    assert sidecar["rain_false_triggers_not_above_baseline"].threshold == 10.0
    assert set(direct) - set(sidecar) == {"relative_trigger_quiet_admission", "relative_trigger_rain_false_triggers_per_hour"}


# ---------------------------------------------------------------- admission adapter and environment


def test_modelled_trigger_flags_follow_each_backend():
    settings = SimpleNamespace(
        trigger_noise_floor_relative_enabled=False,
        trigger_short_block_excess_enabled=True,
        localization_trigger_noise_floor_relative_enabled=True,
        localization_trigger_short_block_excess_enabled=False,
    )
    assert modelled_trigger_flags(IngestBackend.PYTHON_DIRECT, settings) == (False, True)
    assert modelled_trigger_flags(IngestBackend.RUST_SIDECAR, settings) == (True, False)


def test_admission_cell_metrics_count_chips_like_the_sweep_table():
    rows = [SimpleNamespace(kind="chip", admitted=index < 6, solved=False, received=True) for index in range(8)]
    rows += [SimpleNamespace(kind="syllable", admitted=False, solved=False, received=True) for _ in range(2)]
    cell = SimpleNamespace(rows=rows, false_triggers=0, false_triggers_per_hour=0.0, false_trigger_exposure_seconds=45.0, wall_seconds=1.0)
    metrics = admission_cell_metrics(cell, "admission_quiet")
    assert metrics["admission_quiet_chip_admitted_count"] == 6
    assert metrics["admission_quiet_chip_admitted_fraction"] == pytest.approx(0.75)
    assert metrics["admission_quiet_admitted_fraction"] == pytest.approx(0.6)


def test_offline_trigger_noise_metrics_report_both_backgrounds():
    from minimappr.config import Settings

    metrics = offline_trigger_noise_metrics(IngestBackend.RUST_SIDECAR, Settings(), replay_seconds=60.0)
    for background in ("quiet", "rain"):
        assert f"offline_{background}_steady_false_triggers_per_hour" in metrics
        assert f"offline_{background}_startup_false_triggers" in metrics
    assert metrics["offline_relative_trigger_modelled"] is True


def test_ladder_environment_restores_shipped_trigger_settings_and_keeps_overrides():
    defaults = production_default_environment()
    environment = ladder_app_environment({"MINIMAPPR_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED": "true", "MINIMAPPR_TRIGGER_RMS": "0.002"})
    assert float(defaults["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"]) > 0.0
    assert environment["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"] == defaults["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"]
    assert environment["MINIMAPPR_TRIGGER_RMS"] == "0.002"
    assert environment["MINIMAPPR_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED"] == "true"
    assert float(environment["MINIMAPPR_DEFAULT_TEMPERATURE_C"]) == SIM_ENVIRONMENT["temperature_c"]
    # The replay bridge pins one fusion worker; the shipped gates run production's count.
    assert int(environment["MINIMAPPR_FUSION_WORKER_COUNT"]) == Settings().fusion_worker_count


def test_cli_helpers_and_quick_config():
    assert _parse_environment_assignments(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    assert _selected_backends("both") == [IngestBackend.RUST_SIDECAR, IngestBackend.PYTHON_DIRECT]
    quick = quick_gate_config()
    assert len(quick.scene.distances_m) == 2 and min(quick.scene.snr_steps_db) <= quick.scoring.low_snr_max_db
    assert not quick.admission.include_rain_cell


def test_moved_backgrounds_are_the_ones_the_sweep_fixtures_export():
    from tests.faint_admission_offline_replays import replay_python_trigger_on_noise as reexported_replay
    from tests.faint_admission_sweep_fixtures import RAIN_BACKGROUND as fixture_rain
    from minimappr.sim.trigger_noise_replay import replay_python_trigger_on_noise

    assert fixture_rain is RAIN_BACKGROUND
    assert reexported_replay is replay_python_trigger_on_noise


def test_sidecar_offline_trigger_model_reads_the_localization_trigger_keys():
    from minimappr.config import Settings
    from minimappr.sim.long_range_admission_criteria import modelled_relative_trigger_parameters, modelled_trigger_flags
    from minimappr.sim.use_case_replay_bridge import IngestBackend

    settings = Settings(
        localization_trigger_noise_floor_relative_enabled=False,
        localization_trigger_noise_floor_relative_db=9.5,
        localization_trigger_short_block_seconds=0.004,
    )
    assert modelled_trigger_flags(IngestBackend.RUST_SIDECAR, settings)[0] is False
    sidecar_config, sidecar_block_seconds = modelled_relative_trigger_parameters(IngestBackend.RUST_SIDECAR, settings)
    assert (sidecar_config.snr_db, sidecar_block_seconds) == (9.5, 0.004)
    python_config, python_block_seconds = modelled_relative_trigger_parameters(IngestBackend.PYTHON_DIRECT, settings)
    assert python_config == settings.relative_trigger_config()
    assert python_block_seconds == settings.trigger_short_block_seconds
