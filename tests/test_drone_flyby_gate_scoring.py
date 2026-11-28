"""Fast tests of the drone flyby gate's scoring, scene assets and live-feed recorder (no replay)."""

from __future__ import annotations

import queue
import time
import tomllib

import numpy as np
import pytest

from minimappr.calibration.ground_truth_events import GroundTruthEvent
from minimappr.sim.drone_flyby_audibility import AudibilityTimeline, best_node_snr_db, windowed_band_power
from minimappr.sim.drone_flyby_audio_assets import (
    crossfade_cycle,
    drone_only_companion,
    level_segments_to_unit_rms,
    load_scene_dictionary,
    split_moving_emissions_into_segments,
)
from minimappr.sim.drone_flyby_gate import continuous_source_cadence_seconds, scene_criteria
from minimappr.sim.drone_flyby_gate_config import (
    ALL_FLYBY_GATE_SCENES,
    AMBIENT_LABEL_CATEGORY,
    AMBIENT_ONLY_SCENE,
    DRONE_INDIVIDUAL_ID,
    FAST_CLOSE_SCENE,
    MEDIUM_MID_SCENE,
    AudibilityConfig,
    DroneFlybyGateConfig,
    FlybyAudioAssetConfig,
    FlybyScoringConfig,
    FlybySceneKind,
    LiveFeedObservationConfig,
)
from minimappr.sim.drone_flyby_live_feed_recorder import (
    LiveFeedRecorder,
    LiveFeedRecording,
    LiveMessage,
    PostedUpload,
    StoragePollSnapshot,
)
from minimappr.sim.drone_flyby_scene_preparation import FlybyGeometry, PreparedFlybyScene, flyby_geometry
from minimappr.sim.drone_flyby_scoring import (
    association_radius_m,
    audible_drone_event,
    audio_instant_wall_ns,
    closest_approach_m,
    live_detection_track_updates,
    live_feed_track_updates,
    score_flyby_view,
    storage_poll_track_updates,
    trajectory_speed_mps,
)
from minimappr.sim.fixture_audio_scenarios import scenario_to_toml

SECOND_NS = 1_000_000_000
SHIFT_NS = 7 * SECOND_NS
WALL_ZERO_NS = 1_000 * SECOND_NS
SAMPLE_RATE_HZ = 48_000
RECORDER_WAIT_SECONDS = 5.0


def _drone_event(start_s: float = 0.0, end_s: float = 10.0) -> GroundTruthEvent:
    # Moves +10 m/s along x from the origin.
    return GroundTruthEvent(
        event_id="drone-seg-0",
        individual_id=DRONE_INDIVIDUAL_ID,
        label="drone",
        label_category="vehicle",
        species=[],
        start_ns=int(start_s * SECOND_NS),
        end_ns=int(end_s * SECOND_NS),
        waypoints_local_m=[(0, np.array([0.0, 0.0, 20.0])), (40 * SECOND_NS, np.array([400.0, 0.0, 20.0]))],
    )


def _track(track_id: str, t_s: float, x: float, label: str | None = None) -> dict:
    return {"id": track_id, "last_seen_ns": int(t_s * SECOND_NS) + SHIFT_NS, "position_m": [x, 0.0, 20.0], "label": label}


def _message(wall_s: float, payload: dict) -> LiveMessage:
    return LiveMessage(WALL_ZERO_NS + int(wall_s * SECOND_NS), payload)


# ── scoring ──────────────────────────────────────────────────────────────────


def test_live_feed_view_reads_only_frontend_track_tags_and_drops_repeats() -> None:
    recording = LiveFeedRecording(
        messages=[
            _message(2.0, {"type": "track_update", **_track("trk-1", 1.0, 10.0)}),
            _message(2.1, {"type": "track_update", "track": _track("trk-1", 1.0, 10.0)}),  # same fix again
            _message(2.5, {"type": "track_updated", "track": _track("trk-1", 1.5, 15.0)}),  # dropped by the frontend
            _message(3.0, {"type": "track_update", "track_id": "trk-1", "last_update_ns": 2 * SECOND_NS + SHIFT_NS,
                           "position": {"local_m": [20.0, 0.0, 20.0]}}),
        ]
    )
    updates = live_feed_track_updates(recording, SHIFT_NS, LiveFeedObservationConfig())
    assert [(u.track_id, u.position_time_ns, u.position_m[0]) for u in updates] == [
        ("trk-1", 1 * SECOND_NS, 10.0),
        ("trk-1", 2 * SECOND_NS, 20.0),
    ]


def test_live_detection_view_prefers_the_embedded_track_and_needs_a_track_id() -> None:
    recording = LiveFeedRecording(
        messages=[
            _message(1.0, {"type": "detection", "detection": {"id": "det-1", "timestamp_ns": SHIFT_NS,
                                                              "position_m": [1.0, 0.0, 20.0]}, "track": None}),
            _message(2.0, {"type": "detection", "detection": {"id": "det-2", "track_id": "trk-2",
                                                              "timestamp_ns": SECOND_NS + SHIFT_NS,
                                                              "position_m": [9.0, 0.0, 20.0]}, "track": None}),
            _message(3.0, {"type": "detection", "detection": {"id": "det-3"}, "track": _track("trk-3", 2.0, 21.0)}),
        ]
    )
    updates = live_detection_track_updates(recording, SHIFT_NS)
    assert [(u.track_id, u.position_m[0]) for u in updates] == [("trk-2", 9.0), ("trk-3", 21.0)]


def test_storage_poll_view_counts_a_track_once_per_new_state() -> None:
    recording = LiveFeedRecording(
        storage_snapshots=[
            StoragePollSnapshot(WALL_ZERO_NS, (_track("trk-1", 1.0, 10.0),)),
            StoragePollSnapshot(WALL_ZERO_NS + 3 * SECOND_NS, (_track("trk-1", 1.0, 10.0),)),
            StoragePollSnapshot(WALL_ZERO_NS + 6 * SECOND_NS, (_track("trk-1", 4.0, 40.0),)),
        ]
    )
    updates = storage_poll_track_updates(recording, SHIFT_NS)
    assert [u.visible_wall_ns - WALL_ZERO_NS for u in updates] == [0, 6 * SECOND_NS]


def test_score_flyby_view_latency_interval_switches_and_error() -> None:
    recording = LiveFeedRecording(
        messages=[
            _message(3.0, {"type": "track_update", **_track("trk-1", 2.0, 22.0, "drone")}),
            _message(3.5, {"type": "track_update", **_track("trk-1", 2.5, 25.0, "drone")}),
            _message(4.5, {"type": "track_update", **_track("trk-2", 3.5, 36.0)}),
            # Far from the truth: not the drone.
            _message(5.0, {"type": "track_update", **_track("trk-9", 4.0, 300.0)}),
        ]
    )
    updates = live_feed_track_updates(recording, SHIFT_NS, LiveFeedObservationConfig())
    metrics = score_flyby_view(updates, _drone_event(), WALL_ZERO_NS + int(1.5 * SECOND_NS), 20.0, FlybyScoringConfig())
    assert metrics["first_visible_track_latency_seconds"] == pytest.approx(1.5)
    # The dominant drone track (trk-1) updated 0.5 s apart.
    assert metrics["median_update_interval_seconds"] == pytest.approx(0.5)
    assert metrics["drone_track_count"] == 2
    assert metrics["identity_switches"] == 1
    assert metrics["total_track_count"] == 3
    assert metrics["drone_labelled_track_count"] == 1
    assert metrics["position_error_median_m"] == pytest.approx(1.0)


def test_interleaved_duplicate_tracks_do_not_halve_the_update_interval() -> None:
    messages = []
    for index in range(6):
        t_s = 1.0 + index
        messages.append(_message(t_s + 1.0, {"type": "track_update", **_track("trk-a", t_s, 10.0 * t_s)}))
        messages.append(_message(t_s + 1.5, {"type": "track_update", **_track("trk-b", t_s + 0.5, 10.0 * t_s + 5.0)}))
    updates = live_feed_track_updates(LiveFeedRecording(messages=messages), SHIFT_NS, LiveFeedObservationConfig())
    metrics = score_flyby_view(updates, _drone_event(), WALL_ZERO_NS, 20.0, FlybyScoringConfig())
    assert metrics["drone_track_count"] == 2
    assert metrics["median_update_interval_seconds"] == pytest.approx(1.0)


def test_nested_track_update_is_not_visible_to_the_frontend() -> None:
    recording = LiveFeedRecording(messages=[_message(2.0, {"type": "track_update", "track": _track("trk-1", 1.0, 10.0)})])
    assert live_feed_track_updates(recording, SHIFT_NS, LiveFeedObservationConfig()) == []


def test_score_flyby_view_without_updates_reports_none_not_zero() -> None:
    metrics = score_flyby_view([], _drone_event(), WALL_ZERO_NS, 20.0, FlybyScoringConfig())
    assert metrics["first_visible_track_latency_seconds"] is None
    assert metrics["median_update_interval_seconds"] is None
    assert metrics["drone_track_count"] == 0


def test_audio_instant_maps_to_the_first_upload_holding_it() -> None:
    frame_ns = 20_000_000
    uploads = [PostedUpload("a", index * 5 * frame_ns, 5, WALL_ZERO_NS + index) for index in range(10)]
    assert audio_instant_wall_ns(uploads, 250_000_000, frame_ns) == WALL_ZERO_NS + 2
    assert audio_instant_wall_ns(uploads, 10 * SECOND_NS, frame_ns) is None


def test_audible_drone_event_spans_the_audible_part_of_all_segments() -> None:
    segments = [_drone_event(0.0, 1.0), _drone_event(1.0, 2.0)]
    merged = audible_drone_event(segments, DRONE_INDIVIDUAL_ID, SECOND_NS // 2, 3 * SECOND_NS // 2)
    assert (merged.start_ns, merged.end_ns) == (SECOND_NS // 2, 3 * SECOND_NS // 2)
    assert merged.position_at(SECOND_NS)[0] == pytest.approx(10.0)


def test_geometry_helpers() -> None:
    rows = [[0.0, -100.0, 30.0, 40.0], [10.0, 100.0, 30.0, 40.0]]
    assert closest_approach_m(rows, [0.0, 0.0, 0.0]) == pytest.approx(50.0)
    assert trajectory_speed_mps(rows) == pytest.approx(20.0)
    config = FlybyScoringConfig()
    assert association_radius_m(20.0, config) == config.association_radius_minimum_m
    assert association_radius_m(300.0, config) == pytest.approx(300.0 * config.association_radius_fraction_of_closest_approach)


# ── audibility ───────────────────────────────────────────────────────────────


def test_audible_span_needs_a_sustained_run() -> None:
    timeline = AudibilityTimeline(
        window_start_ns=tuple(index * SECOND_NS // 2 for index in range(8)),
        window_seconds=0.5,
        best_node_snr_db=(-5.0, 3.0, -5.0, 2.0, 4.0, 1.0, -2.0, -9.0),
        threshold_db=0.0,
        minimum_run_windows=2,
    )
    assert timeline.audible_window_indices == [3, 4, 5]
    assert timeline.audible_start_ns == 3 * SECOND_NS // 2
    assert timeline.audible_end_ns == 3 * SECOND_NS
    assert timeline.audible_seconds == pytest.approx(1.5)


def test_band_power_rejects_out_of_band_tone_and_snr_takes_the_best_node() -> None:
    time_s = np.arange(SAMPLE_RATE_HZ * 2) / SAMPLE_RATE_HZ
    in_band = np.sin(2 * np.pi * 1000.0 * time_s)[None, :]
    out_of_band = np.sin(2 * np.pi * 50.0 * time_s)[None, :]
    config = AudibilityConfig()
    in_power = windowed_band_power(in_band, SAMPLE_RATE_HZ, config)
    out_power = windowed_band_power(out_of_band, SAMPLE_RATE_HZ, config)
    assert len(in_power) == 4
    assert np.all(in_power > 100.0 * out_power)
    snr = best_node_snr_db([np.array([1.0, 1.0]), np.array([10.0, 0.1])], [np.array([1.0, 1.0]), np.array([1.0, 1.0])])
    assert snr == pytest.approx([10.0, 0.0])


# ── scene assets ─────────────────────────────────────────────────────────────


def test_crossfade_cycle_and_segment_levelling() -> None:
    rng = np.random.default_rng(1)
    clips = [rng.standard_normal(4800) for _ in range(3)]
    stream = crossfade_cycle(clips, 48_000, 240)
    assert stream.size == 48_000
    assert np.sqrt(np.mean(stream**2)) == pytest.approx(1.0, rel=0.1)
    levelled = level_segments_to_unit_rms(stream * np.linspace(0.5, 2.0, stream.size), 12_000)
    for start in range(0, levelled.size, 12_000):
        assert np.sqrt(np.mean(levelled[start : start + 12_000] ** 2)) == pytest.approx(1.0)


def test_moving_emission_is_split_into_abutting_segments() -> None:
    scene = load_scene_dictionary(FAST_CLOSE_SCENE.scenario_path)
    split = split_moving_emissions_into_segments(scene, 1.0)
    drone = next(source for source in split["sources"] if source["individual_id"] == DRONE_INDIVIDUAL_ID)
    assert len(drone["calls"]) == 40
    for index, call in enumerate(drone["calls"]):
        assert call["start_s"] == pytest.approx(index)
        assert call["generator"]["trim_start_s"] == pytest.approx(index)
        assert call["generator"]["max_duration_s"] == pytest.approx(1.0)
    beds = [source for source in split["sources"] if source["label_category"] == AMBIENT_LABEL_CATEGORY]
    assert all(len(source["calls"]) == 1 for source in beds)
    # The emitted copy is valid TOML that keeps the trajectory.
    reparsed = tomllib.loads(scenario_to_toml(split))
    assert reparsed["sources"][-1]["trajectory"] == drone["trajectory"]


def test_drone_only_companion_keeps_only_the_drone_and_silences_the_mics() -> None:
    scene = load_scene_dictionary(FAST_CLOSE_SCENE.scenario_path)
    companion = drone_only_companion(scene, FlybyAudioAssetConfig())
    assert [source["individual_id"] for source in companion["sources"]] == [DRONE_INDIVIDUAL_ID]
    assert companion["ambient_noise"]["enabled"] is False
    assert all(device["mic_response"]["self_noise_db_spl"] < 0.0 for device in companion["devices"])
    reparsed = tomllib.loads(scenario_to_toml(companion))
    assert reparsed["devices"][0]["mic_response"]["highpass_hz"] == pytest.approx(40.0)


def test_committed_scenes_share_the_site_and_span_the_planned_flight_envelope() -> None:
    scenes = {scene: load_scene_dictionary(scene.scenario_path) for scene in ALL_FLYBY_GATE_SCENES}
    reference = scenes[AMBIENT_ONLY_SCENE]
    for scene, dictionary in scenes.items():
        for key in ("duration_s", "sample_rate_hz", "site", "devices", "ambient_noise"):
            assert dictionary[key] == reference[key], (scene.name, key)
        beds = [source for source in dictionary["sources"] if source["label_category"] == AMBIENT_LABEL_CATEGORY]
        assert beds == reference["sources"]
    geometries = [flyby_geometry(scenes[scene]) for scene in ALL_FLYBY_GATE_SCENES if scene.kind is FlybySceneKind.FLYBY]
    assert all(5.0 <= geometry.speed_mps <= 25.0 for geometry in geometries)
    assert all(19.0 <= geometry.closest_approach_m <= 301.0 for geometry in geometries)
    assert max(geometry.speed_mps for geometry in geometries) == pytest.approx(25.0)
    assert min(geometry.closest_approach_m for geometry in geometries) < 25.0
    assert max(geometry.closest_approach_m for geometry in geometries) > 290.0


# ── criteria ─────────────────────────────────────────────────────────────────


def _prepared(scene, speed_mps: float | None) -> PreparedFlybyScene:
    geometry = None if speed_mps is None else FlybyGeometry(closest_approach_m=50.0, speed_mps=speed_mps)
    return PreparedFlybyScene(scene, scene.scenario_path, SAMPLE_RATE_HZ, 40.0, geometry, None)


def test_criteria_follow_the_wave3_bar() -> None:
    config = DroneFlybyGateConfig()
    fast = {criterion.name: criterion for criterion in scene_criteria(_prepared(FAST_CLOSE_SCENE, 25.0), 0.5, config)}
    assert fast["first_visible_track_latency"].threshold == 2.0
    assert fast["median_update_interval"].threshold == pytest.approx(0.75)
    assert fast["one_track_per_flyby"].comparison == "=="
    medium = {criterion.name for criterion in scene_criteria(_prepared(MEDIUM_MID_SCENE, 12.0), 0.5, config)}
    assert "one_track_per_flyby" not in medium
    ambient = {criterion.name: criterion for criterion in scene_criteria(_prepared(AMBIENT_ONLY_SCENE, None), 0.5, config)}
    no_drone = ambient["no_drone_track_on_ambient"]
    assert (no_drone.metric, no_drone.comparison, no_drone.threshold) == ("drone_labelled_track_count_any_view", "<=", 0)
    # An empty recording cannot pass the ambient scene vacuously.
    assert not ambient["storage_polled"].evaluate({"storage_poll_count": 0}).passed
    assert not ambient["live_feed_recorder_without_errors"].evaluate({"recorder_error_count": 1}).passed
    assert {"storage_polled", "live_feed_recorder_without_errors"} <= set(fast)


def test_cadence_comes_from_the_family_policy_settings() -> None:
    assert continuous_source_cadence_seconds({}) == pytest.approx(0.5)
    overridden = {"localization_detector_family_policies": {"continuous_source": {"cadence_seconds": 0.25}}}
    assert continuous_source_cadence_seconds(overridden) == pytest.approx(0.25)


# ── recorder ─────────────────────────────────────────────────────────────────


class _FakeSession:
    def __init__(self) -> None:
        self.inbox: queue.Queue = queue.Queue()
        self.sent: list[dict] = []

    def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    def receive(self) -> dict:
        message = self.inbox.get()
        if isinstance(message, Exception):
            raise message
        return message


class _FakeWebsocketContext:
    def __init__(self, session: _FakeSession) -> None:
        self.session = session

    def __enter__(self) -> _FakeSession:
        return self.session

    def __exit__(self, *args) -> None:
        self.session.inbox.put(RuntimeError("closed"))


class _FakeResponse:
    status_code = 200

    def json(self) -> list[dict]:
        return [_track("trk-1", 1.0, 10.0)]


class _FakeClient:
    def __init__(self) -> None:
        self.session = _FakeSession()
        self.polled_paths: list[str] = []

    def websocket_connect(self, path: str) -> _FakeWebsocketContext:
        assert path == "/ws/live"
        return _FakeWebsocketContext(self.session)

    def get(self, path: str, params: dict) -> _FakeResponse:
        self.polled_paths.append(path)
        return _FakeResponse()


def test_recorder_captures_messages_polls_and_stops_cleanly() -> None:
    client = _FakeClient()
    recorder = LiveFeedRecorder(LiveFeedObservationConfig(storage_poll_interval_seconds=0.01))
    recorder.on_app_started(client, request=None)
    client.session.inbox.put({"type": "websocket.send", "text": '{"type": "detection"}'})
    client.session.inbox.put({"type": "websocket.send", "text": '{"type": "track_update", "id": "trk-1"}'})
    deadline = time.monotonic() + RECORDER_WAIT_SECONDS
    while time.monotonic() < deadline and (
        len(recorder.recording.storage_snapshots) < 3 or len(recorder.recording.messages) < 2
    ):
        time.sleep(0.01)
    recorder.on_replay_finished(client)
    assert client.session.sent[0]["action"] == "set_filter"
    assert recorder.recording.message_type_counts() == {"detection": 1, "track_update": 1}
    assert client.polled_paths[0] == "/api/v1/tracks"
    assert recorder.recording.errors == []
