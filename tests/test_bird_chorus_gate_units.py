"""Fast tests for the bird chorus gate (scenes, environment, scoring, criteria,
baseline lookup). The replay itself is the opt-in ``test_bird_chorus_gate.py``."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import pytest

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.config import Settings
from minimappr.sim import bird_chorus_gate_scenes as scenes
from minimappr.sim.bird_chorus_gate import DetectionCountStable, _parse_environment_assignments, build_argument_parser
from minimappr.sim.bird_chorus_gate_environment import (
    BENCH_TUNED_ENVIRONMENT_VARIABLES,
    bird_chorus_app_environment,
    settings_field_for_environment_variable,
    shipped_default_environment,
)
from minimappr.sim.bird_chorus_gate_scoring import (
    DEFAULT_BASELINE_RUN_LABEL,
    BIRD_CHORUS_GATE_NAME,
    SURVEY_RENDER_RECALL_METRIC,
    ChorusReplayCapture,
    bird_chorus_criteria,
    clip_kind_by_manifest_id,
    detection_clip_kind,
    detections_on_bundle_clock,
    entity_maps_from_listing,
    SurveyRenderBaselineUnavailable,
    load_recorded_survey_render_baseline,
    survey_labels_by_manifest_id,
    score_bird_chorus_capture,
    species_precision_recall,
)
from minimappr.sim.fixture_audio_scenarios import (
    FIELD_AUDIO_MANIFEST_PATH,
    build_species_gate_scenario,
    load_fixture_bird_clips,
    scenario_to_toml,
)
from minimappr.sim.server_track_gate import FIXTURE_SCENE_EXPECTATIONS, FIXTURE_SCENE_SPECIES

SECOND_NS = 1_000_000_000
START_NS = 1_763_700_000_000_000_000


# ── scenes ────────────────────────────────────────────────────────────────


def _call_windows(scenario: dict) -> dict[str, list[tuple[float, float]]]:
    durations = {str(clip.file_path): clip.duration_s for clip in load_fixture_bird_clips()}
    return {
        source["individual_id"]: [
            (call["start_s"], call["start_s"] + durations[call["generator"]["path"]]) for call in source["calls"]
        ]
        for source in scenario["sources"]
    }


def _overlaps(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def test_four_bird_scene_is_the_s_gate_fixture_scene() -> None:
    clips = {clip.species: clip for clip in load_fixture_bird_clips()}
    expected = build_species_gate_scenario([clips[name] for name in FIXTURE_SCENE_SPECIES], seed=0, bouts_per_bird=2)
    assert scenes.build_scene_scenario(scenes.FOUR_BIRD_SCENE, seed=0) == expected


def test_same_band_pair_overlaps_two_clips_of_one_band_group() -> None:
    scenario = scenes.build_scene_scenario(scenes.SAME_BAND_PAIR_SCENE)
    manifest = tomllib.loads(FIELD_AUDIO_MANIFEST_PATH.read_text(encoding="utf-8"))
    groups = {clip["species"]: clip.get("same_band_group") for clip in manifest["clip"]}
    species = [source["species"] for source in scenario["sources"]]
    assert len(species) == 2 and groups[species[0]] == groups[species[1]] is not None
    first, second = _call_windows(scenario).values()
    assert all(_overlaps(a, b) for a, b in zip(first, second))


def test_countersinging_pair_alternates_without_overlap() -> None:
    scenario = scenes.build_scene_scenario(scenes.COUNTERSINGING_SCENE)
    assert len({source["species"] for source in scenario["sources"]}) == 1
    windows = _call_windows(scenario)
    assert len(windows) == 2
    merged = sorted((window, individual) for individual, calls in windows.items() for window in calls)
    for (window, individual), (next_window, next_individual) in zip(merged, merged[1:]):
        assert individual != next_individual and not _overlaps(window, next_window)


@pytest.mark.parametrize("scene_name,caller_count", [(scenes.THREE_CALLER_SCENE, 3), (scenes.SIX_CALLER_SCENE, 6)])
def test_multi_caller_scenes_overlap_distinct_species(scene_name: str, caller_count: int) -> None:
    scenario = scenes.build_scene_scenario(scene_name)
    assert len({source["species"] for source in scenario["sources"]}) == caller_count
    first_bouts = [calls[0] for calls in _call_windows(scenario).values()]
    assert all(_overlaps(a, b) for a, b in zip(first_bouts, first_bouts[1:]))
    perches = {tuple(source["position_m"]) for source in scenario["sources"]}
    assert len(perches) == caller_count


def test_every_scene_is_long_enough_for_one_survey_render_and_serialises() -> None:
    timing = scenes.ChorusSceneTiming()
    for scene_name in scenes.ALL_SCENES:
        scenario = scenes.build_scene_scenario(scene_name)
        last_end = max(end for calls in _call_windows(scenario).values() for _, end in calls)
        assert scenario["duration_s"] >= last_end
        if scene_name != scenes.FOUR_BIRD_SCENE:
            assert scenario["duration_s"] >= timing.minimum_scene_seconds
        assert tomllib.loads(scenario_to_toml(scenario))["sources"]
    with pytest.raises(ValueError):
        scenes.build_scene_scenario("no_such_scene")


# ── environment ───────────────────────────────────────────────────────────


def test_shipped_defaults_replace_bench_values_and_restore_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in BENCH_TUNED_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    shipped = Settings.from_env()
    monkeypatch.setenv("MINIMAPPR_TRIGGER_RMS", "0.000001")
    environment = shipped_default_environment()
    assert set(environment) == set(BENCH_TUNED_ENVIRONMENT_VARIABLES)
    assert float(environment["MINIMAPPR_TRIGGER_RMS"]) == pytest.approx(shipped.trigger_rms)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    round_trip = Settings.from_env()
    for name in BENCH_TUNED_ENVIRONMENT_VARIABLES:
        field_name = settings_field_for_environment_variable(name)
        assert getattr(round_trip, field_name) == getattr(shipped, field_name)
    monkeypatch.setenv("MINIMAPPR_TRIGGER_RMS", "0.000001")
    shipped_default_environment()

    assert os.environ["MINIMAPPR_TRIGGER_RMS"] == "0.000001"


def test_app_environment_overrides_win() -> None:
    environment = bird_chorus_app_environment({"MINIMAPPR_TRIGGER_RMS": "0.002", "MINIMAPPR_EXTRA_FLAG": "true"})
    assert environment["MINIMAPPR_TRIGGER_RMS"] == "0.002"
    assert environment["MINIMAPPR_EXTRA_FLAG"] == "true"


def test_cli_parses_environment_assignments_and_backends() -> None:
    assert _parse_environment_assignments(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    with pytest.raises(Exception):
        _parse_environment_assignments(["missing_separator"])
    arguments = build_argument_parser().parse_args(["--backend", "python_direct", "--classifier", "stub"])
    assert arguments.backend == "python_direct" and arguments.classifier == "stub"


def test_detection_count_stable_waits_for_a_quiet_period() -> None:
    now = [0.0]
    predicate = DetectionCountStable(5.0, clock=lambda: now[0])
    assert not predicate([], 0)
    now[0] = 4.0
    assert not predicate([], 0)
    now[0] = 5.0
    assert predicate([], 0)
    assert not predicate([{}], 0)
    now[0] = 9.0
    assert not predicate([{}], 0)
    now[0] = 10.0
    assert predicate([{}], 0)


# ── scoring ───────────────────────────────────────────────────────────────


def _event(event_id: str, individual: str, label: str, start_s: float, end_s: float, position: list[float]) -> dict:
    return {
        "event_id": event_id,
        "individual_id": individual,
        "label": label,
        "species": [{"label": label}, {"label": label.title(), "status": "candidate"}],
        "start_ns": START_NS + int(start_s * SECOND_NS),
        "end_ns": START_NS + int(end_s * SECOND_NS),
        "geometry": {"type": "static", "position_m": position},
    }


def _bundle() -> CalibrationBundle:
    manifest = {
        "site": {"origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}},
        "nodes": [
            {"node_id": f"tetra-{name}", "position_m": position, "audio_start_time_ns": START_NS}
            for name, position in (("a", [0.0, 0.0, 1.5]), ("b", [20.0, 0.0, 1.5]), ("c", [10.0, 18.0, 1.5]))
        ],
    }
    events = [
        _event("robin-1", "amro-1", "american robin", 1.0, 7.0, [6.0, 6.0, 3.0]),
        _event("robin-2", "amro-1", "american robin", 20.0, 26.0, [6.0, 6.0, 3.0]),
        _event("jay-1", "blja-1", "blue jay", 2.0, 6.0, [14.0, 7.0, 3.0]),
    ]

    return CalibrationBundle(
        zip_path=Path("unused.zip"), manifest=manifest, events=events, expectations=FIXTURE_SCENE_EXPECTATIONS, detections=[]
    )


def _detection(detection_id: str, t_s: float, label: str, position, **extra) -> dict:
    return {
        "id": detection_id,
        "timestamp_ns": START_NS + int(t_s * SECOND_NS),
        "label": label,
        "label_confidence": 0.9,
        "position_m": position,
        "source_node_id": "tetra-a",
        "track_id": extra.pop("track_id", None),
        "feature_summary": extra.pop("feature_summary", {}),
        **extra,
    }


def test_detections_move_to_the_bundle_clock() -> None:
    shifted = detections_on_bundle_clock([{"timestamp_ns": 105, "id": "a"}, {"id": "b"}], 100)
    assert shifted == [{"timestamp_ns": 5, "id": "a"}, {"id": "b"}]


def test_entity_maps_from_api_listing() -> None:
    by_detection, by_track, positions = entity_maps_from_listing(
        [
            {"id": "ent-1", "canonical_detection_id": "det-1", "track_id": "trk-1", "position_m": [1, 2, 3]},
            {"id": "ent-2", "canonical_detection_id": None, "track_id": None, "position_m": None},
        ]
    )
    assert by_detection == {"det-1": "ent-1"}
    assert by_track == {"trk-1": "ent-1"}
    assert positions == {"ent-1": [1.0, 2.0, 3.0]}


def test_clip_kind_resolution_from_manifest_or_feature_summary() -> None:
    kinds = clip_kind_by_manifest_id(
        [
            {"manifest_type": "classifier_render", "manifest_id": "m-survey", "classifier_render": {}},
            {"manifest_type": "classifier_render", "manifest_id": "m-event", "classifier_render": {"clip_kind": "event"}},
            {"manifest_type": "localization_result", "manifest_id": "m-loc"},
        ]
    )
    assert kinds == {"m-survey": "survey", "m-event": "event"}
    assert detection_clip_kind({"feature_summary": {"rust_manifest_id": "m-event"}}, kinds) == "event"
    assert detection_clip_kind({"feature_summary": {"rust_manifest_id": "m-missing"}}, kinds) is None
    assert detection_clip_kind({"feature_summary": {}}, kinds) == "survey"
    assert detection_clip_kind({"feature_summary": {"classifier_clip_kind": "event"}}, kinds) == "event"


def test_species_precision_recall_ignores_non_species_labels() -> None:
    truth = {"american robin": frozenset({"american robin", "American Robin"}), "blue jay": frozenset({"blue jay"})}
    scores = species_precision_recall(["american robin", "Silence", "house sparrow", "american robin"], truth)
    assert scores["species_precision"] == pytest.approx(0.5)
    assert scores["species_recall"] == pytest.approx(0.5)
    assert scores["detection_label_precision"] == pytest.approx(2 / 3)
    assert scores["non_species_detection_count"] == 1
    empty = species_precision_recall([], truth)
    assert empty["species_precision"] is None and empty["species_recall"] == 0.0


def test_score_capture_counts_recall_duplicates_and_survey_render_recall() -> None:
    bundle = _bundle()
    rows = [
        # Robin bout 1 and 2 on one track (one entity), survey render.
        _detection("d1", 3.0, "american robin", [6.2, 6.1, 2.0], track_id="trk-1"),
        _detection("d2", 22.0, "american robin", [5.9, 6.0, 2.5], track_id="trk-1"),
        # Jay on its own track, from an event clip: not survey.
        _detection("d3", 4.0, "blue jay", [14.0, 7.2, 2.0], track_id="trk-2", feature_summary={"classifier_clip_kind": "event"}),
        # A second, untracked robin row: a duplicate entity.
        _detection("d4", 23.0, "american robin", [6.0, 6.3, 2.0]),
        _detection("d5", 0.1, "Silence", None),
    ]
    capture = ChorusReplayCapture(rows=rows, visible_track_ids=["trk-1", "trk-2"])
    metrics = score_bird_chorus_capture(bundle, capture)
    assert metrics["localized_and_classified_individual_recall"] == pytest.approx(1.0)
    assert metrics["duplicate_entities"] == 1
    assert metrics["label_swap_count"] == 0
    assert metrics["species_recall"] == pytest.approx(1.0)
    assert metrics["species_precision"] == pytest.approx(1.0)
    assert metrics[SURVEY_RENDER_RECALL_METRIC] == pytest.approx(0.5)
    assert metrics["survey_render_detection_count"] == 4
    assert metrics["clip_kind_unresolved_detection_count"] == 0
    assert metrics["median_position_error_m"] is not None
    round_trip = ChorusReplayCapture.from_json(json.loads(json.dumps(capture.as_json())))
    assert score_bird_chorus_capture(bundle, round_trip)[SURVEY_RENDER_RECALL_METRIC] == pytest.approx(0.5)


def test_survey_render_recall_scores_what_survey_renders_named_not_only_stored_labels() -> None:
    """Wave 1 review redefinition: survey renders' own labels (manifest top label,
    segment rows, survey-kind rows' timed labels) count even when an event clip
    labelled the surfaced detection."""
    manifests = [
        {
            "manifest_type": "classifier_render",
            "manifest_id": "m-survey",
            "classifier_render": {"clip_kind": "survey"},
            "birdnet": {"label": "Bird", "segment_rows": [{"label": "blue jay"}, {"label": None}]},
        },
        {
            "manifest_type": "classifier_render",
            "manifest_id": "m-event",
            "classifier_render": {"clip_kind": "event"},
            "birdnet": {"label": "american robin"},
        },
    ]
    assert survey_labels_by_manifest_id(manifests) == {"m-survey": ["Bird", "blue jay"]}
    rows = [
        _detection("d1", 3.0, "american robin", [6.2, 6.1, 2.0], track_id="trk-1",
                   feature_summary={"rust_manifest_id": "m-event"}),
        _detection("d2", 4.0, "blue jay", [14.0, 7.2, 2.0], track_id="trk-2",
                   feature_summary={"rust_manifest_id": "m-event"}),
    ]
    capture = ChorusReplayCapture(
        rows=rows,
        visible_track_ids=["trk-1", "trk-2"],
        clip_kind_by_manifest_id=clip_kind_by_manifest_id(manifests),
        survey_labels_by_manifest_id=survey_labels_by_manifest_id(manifests),
    )
    metrics = score_bird_chorus_capture(_bundle(), capture)
    assert metrics[SURVEY_RENDER_RECALL_METRIC] == pytest.approx(0.5)  # blue jay, from the survey render
    assert metrics["survey_labelled_detection_species_recall"] == pytest.approx(0.0)
    # Python direct: a survey-kind row's timed labels count, event rows do not.
    python_rows = [
        _detection("p1", 3.0, "american robin", [6.2, 6.1, 2.0], feature_summary={"classifier_clip_kind": "event"}),
        _detection("p2", 3.5, "Bird", [6.2, 6.1, 2.0], feature_summary={
            "classifier_clip_kind": "survey", "timed_labels": [{"label": "blue jay"}, {"label": "american robin"}]}),
    ]
    python_metrics = score_bird_chorus_capture(_bundle(), ChorusReplayCapture(rows=python_rows, visible_track_ids=[]))
    assert python_metrics[SURVEY_RENDER_RECALL_METRIC] == pytest.approx(1.0)
    # Old captures (no survey label map) still re-score.
    legacy = {key: value for key, value in capture.as_json().items() if key != "survey_labels_by_manifest_id"}
    assert ChorusReplayCapture.from_json(legacy).survey_labels_by_manifest_id == {}


def test_swapped_label_on_an_overlapping_caller_counts_as_a_swap() -> None:
    capture = ChorusReplayCapture(
        rows=[_detection("d1", 3.0, "blue jay", [6.1, 6.0, 2.0], track_id="trk-1")], visible_track_ids=["trk-1"]
    )
    metrics = score_bird_chorus_capture(_bundle(), capture)
    assert metrics["label_swap_count"] == 1
    assert metrics["localized_and_classified_individual_recall"] == pytest.approx(0.0)


# ── criteria and baseline ────────────────────────────────────────────────


def test_flip_bar_criteria_only_on_the_four_bird_scene() -> None:
    four_bird = bird_chorus_criteria(is_flip_bar_scene=True, survey_render_baseline=0.5)
    other = bird_chorus_criteria(is_flip_bar_scene=False, survey_render_baseline=0.5)
    assert [criterion.name for criterion in four_bird] == [
        "individual_recall",
        "zero_label_swaps",
        "zero_duplicate_entities",
        "survey_render_recall_not_below_baseline",
    ]
    assert [criterion.name for criterion in other] == ["survey_render_recall_not_below_baseline"]
    passing = {
        "localized_and_classified_individual_recall": 0.75,
        "label_swap_count": 0,
        "duplicate_entities": 0,
        SURVEY_RENDER_RECALL_METRIC: 0.5,
    }
    assert all(criterion.evaluate(passing).passed for criterion in four_bird)
    assert not four_bird[0].evaluate({**passing, "localized_and_classified_individual_recall": 0.5}).passed
    assert not four_bird[3].evaluate({**passing, SURVEY_RENDER_RECALL_METRIC: None}).passed


def _write_record(directory: Path, name: str, **fields) -> None:
    record = {
        "scenario": "four_bird_real_audio",
        "backend": "rust_sidecar",
        "classifier_mode": "real",
        "run_label": DEFAULT_BASELINE_RUN_LABEL,
        "recorded_at_utc": "2026-11-28T00:00:00+00:00",
        "metrics": {SURVEY_RENDER_RECALL_METRIC: 0.5},
    }
    record.update(fields)
    (directory / name).write_text(json.dumps(record), encoding="utf-8")


def test_recorded_baseline_lookup_takes_the_latest_matching_record(tmp_path: Path) -> None:
    directory = tmp_path / BIRD_CHORUS_GATE_NAME / "four_bird_real_audio"
    directory.mkdir(parents=True)
    lookup = dict(scenario="four_bird_real_audio", backend="rust_sidecar", classifier_mode="real")
    assert load_recorded_survey_render_baseline(tmp_path, **lookup) is None
    _write_record(directory, "a.json")
    _write_record(directory, "b.json", recorded_at_utc="2026-11-29T00:00:00+00:00", metrics={SURVEY_RENDER_RECALL_METRIC: 0.75})
    _write_record(directory, "c.json", run_label="latest", recorded_at_utc="2026-12-01T00:00:00+00:00", metrics={SURVEY_RENDER_RECALL_METRIC: 0.0})
    _write_record(directory, "d.json", backend="python_direct", metrics={SURVEY_RENDER_RECALL_METRIC: 0.25})
    assert load_recorded_survey_render_baseline(tmp_path, **lookup) == pytest.approx(0.75)
    assert load_recorded_survey_render_baseline(tmp_path, **{**lookup, "backend": "python_direct"}) == pytest.approx(0.25)
    _write_record(directory, "e.json", recorded_at_utc="2026-11-30T00:00:00+00:00", metrics={SURVEY_RENDER_RECALL_METRIC: None})
    with pytest.raises(SurveyRenderBaselineUnavailable):
        load_recorded_survey_render_baseline(tmp_path, **lookup)


def test_missing_survey_baseline_only_allowed_for_the_baseline_run(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from minimappr.sim.bird_chorus_gate import resolve_survey_render_baseline
    from minimappr.sim.use_case_classifier_mode import ClassifierMode
    from minimappr.sim.use_case_replay_bridge import IngestBackend

    run = SimpleNamespace(scene="four_bird_real_audio", backend=IngestBackend.RUST_SIDECAR, classifier_mode=ClassifierMode.REAL)
    common = dict(explicit_baseline=None, results_root=tmp_path, baseline_run_label=DEFAULT_BASELINE_RUN_LABEL)
    threshold, _ = resolve_survey_render_baseline(run, **common, run_label=DEFAULT_BASELINE_RUN_LABEL)
    assert threshold == 0.0
    with pytest.raises(SurveyRenderBaselineUnavailable):
        resolve_survey_render_baseline(run, **common, run_label="latest")
    directory = tmp_path / BIRD_CHORUS_GATE_NAME / "four_bird_real_audio"
    directory.mkdir(parents=True)
    _write_record(directory, "a.json", metrics={SURVEY_RENDER_RECALL_METRIC: 0.6})
    threshold, _ = resolve_survey_render_baseline(run, **common, run_label="latest")
    assert threshold == pytest.approx(0.6)
