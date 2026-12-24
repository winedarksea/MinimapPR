"""A talker one array hears far away has no track: the recent solve gives its direction, and the
capture policy judges that direction for every row of the utterance (``speech_untracked_directions``)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core import speech_extraction, speech_utterance_pipeline
from minimappr.core.assembly_track_resolution import _note_solve_label
from minimappr.core.recent_solve_memory import RecentSolveMemory, RecentSolveMemoryConfig
from minimappr.core.speech_beam_extractors import SpeechBeamExtractorDependencies, register_speech_beam_extractors
from minimappr.core.speech_capture_judgement import judge_speech_capture
from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy
from minimappr.core.speech_contracts import TranscriptQuery
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    SpeechExtractorBuildContext,
)
from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
from minimappr.core.speech_track_activity_sources import SpeechTrackActivityCandidate
from minimappr.core.speech_track_attribution import SpeechTrackAttributionSet
from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline
from minimappr.object_render.types import ActivityInterval
from minimappr.storage.db import Storage
from tests.speech_attribution_test_helpers import (
    NODE_ID,
    NS_PER_SECOND,
    SENSOR_IDS,
    BoxZoneMatcher,
    StubNodeRegistry,
    build_attributor,
    make_solve,
    make_track,
    remember_track_solve,
)
from tests.speech_pipeline_test_helpers import (
    StubPinnedBuffer,
    StubSpeechToTextEngine,
    make_node_only_attribution,
    make_utterance,
)

ZONES = {"zone-node": (-1.0, 1.0, -1.0, 1.0), "zone-north": (-1.0, 1.0, 2.0, 4.0)}
FAR_NORTH, FAR_SOUTH, FAR_EAST = (0.0, 50.0, 1.5), (0.0, -50.0, 1.5), (50.0, 0.0, 1.5)
DENY_NORTH = {"speech_capture_deny_zone_ids": "zone-north"}
# The talker, heard from a side without a deny zone. Speech with no direction at all would be blocked.
KNOWN_TALKER = make_solve("known-talker", FAR_SOUTH)
UTTERANCE_END_NS = 11 * NS_PER_SECOND  # make_utterance: 10 s to 11 s


@pytest.fixture
async def storage(tmp_path: Path):
    store = Storage(tmp_path / "speech.db")
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def run(storage, monkeypatch):
    """Runs one utterance; returns the stored rows' track ids and the pipeline's counters."""
    monkeypatch.setattr(speech_extraction, "_SPEECH_EXTRACTOR_BUILDERS", dict(speech_extraction._SPEECH_EXTRACTOR_BUILDERS))

    async def _run(
        memory, *, tracks=(), remember_tracks=True, extra_sources=(), zones=ZONES, engine=None, during_transcription=None,
        wall_clock_ns=None, settings=None, **settings_overrides,
    ):
        """``during_transcription(settings)`` is what else happens while the first row is transcribed."""
        for track in tracks if remember_tracks else ():
            remember_track_solve(memory, track)
        settings = settings or Settings(**{"stt_enabled": True, **DENY_NORTH, **settings_overrides})
        engine = engine or StubSpeechToTextEngine()
        if during_transcription is not None:
            transcribe = engine.transcribe

            def _transcribe_meanwhile(*args, **kwargs):
                during_transcription(settings)
                return transcribe(*args, **kwargs)

            engine.transcribe = _transcribe_meanwhile
        register_speech_beam_extractors(
            SpeechBeamExtractorDependencies(
                node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=StubNodeRegistry()),
                object_recording_config_provider=settings.object_recording_config,
            )
        )
        buffer = StubPinnedBuffer({sensor_id: 0.1 * (index + 1) for index, sensor_id in enumerate(SENSOR_IDS)})
        pipeline = SpeechUtterancePipeline(
            speech_config_provider=settings.speech_config,
            attributor=build_attributor(
                settings=settings, tracks=tracks, zone_boxes=zones, recent_solves=memory, extra_sources=extra_sources
            ),
            extractor_resolver=CachingSpeechExtractorResolver(
                SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(buffer))
            ),
            stt_engine_factory=lambda: engine,
            storage=storage,
            buffer=buffer,
            **({"wall_clock_ns": wall_clock_ns} if wall_clock_ns else {}),
        )
        await pipeline.process_utterance_rows(make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS, buffer_pin_id="pin"))
        assert buffer.unpinned == ["pin"]
        rows = (await storage.query_transcripts(TranscriptQuery())).rows
        return [row["track_id"] for row in rows], pipeline.counters()

    return _run


def _memory(*solves, labels=()):
    memory = RecentSolveMemory()
    for solve in solves:
        memory.remember(solve)
        for label in labels:
            memory.note_label_category(solve.solve_id, label)
    return memory


@pytest.mark.parametrize(
    "unmeasured_range",
    [
        {"range_mode": "range_asymptotic"},
        {"range_mode": "range_boundary"},
        {"range_mode": "range_refined", "range_observability": 0.05},
    ],
    ids=lambda case: "_".join(str(value) for value in case.values()),
)
async def test_direction_of_a_solve_without_a_track_decides(run, unmeasured_range):
    kept, _ = await run(_memory(make_solve("s", FAR_SOUTH, **unmeasured_range)))
    assert kept == [None]
    kept, counters = await run(_memory(make_solve("s", FAR_NORTH, **unmeasured_range)))
    assert kept == [None]  # only the first run's row
    assert counters["policy_skip_bearing_touches_deny_zone"] == counters["policy_skipped_untracked_directions"] == 1


async def test_one_of_several_directions_is_enough_to_block(run):
    memory = _memory(make_solve("a", FAR_EAST), make_solve("b", FAR_NORTH), make_solve("c", FAR_SOUTH))
    assert (await run(memory))[0] == []


async def test_allow_list_needs_every_direction_inside(run):
    allow = {
        "speech_capture_deny_zone_ids": "",
        "speech_capture_policy": "allow_listed_zones_only",
        "speech_capture_allow_zone_ids": "zone-node",
    }
    kept, counters = await run(_memory(make_solve("s", FAR_NORTH)), **allow)
    assert kept == [] and counters["policy_skip_bearing_not_inside_allow_zones"] == 1
    # Within the node's own zone, the same speech is recorded.
    assert (await run(_memory(make_solve("s", FAR_NORTH)), **allow, speech_capture_bearing_range_m=0.9))[0] == [None]


@pytest.mark.parametrize(
    ("labels", "blocks"),
    [((), True), (("unknown",), True), (("human",), True), (("wildlife",), False), (("wildlife", "human"), True)],
)
async def test_only_a_label_that_cannot_speak_clears_a_direction(run, labels, blocks):
    memory = _memory(make_solve("s", FAR_NORTH), labels=labels)
    memory.remember(KNOWN_TALKER)
    kept, _ = await run(memory)
    assert kept == ([] if blocks else [None])


@pytest.mark.parametrize(("extraction_method", "expected"), [("clearest_channel", []), ("lcmv_beam", ["trk-east"])])
async def test_other_talkers_row_survives_only_if_the_direction_is_nulled(run, extraction_method, expected):
    talker = make_track("trk-east", position_m=(3.0, 0.0, 1.5))
    kept, counters = await run(
        _memory(make_solve("s", FAR_NORTH)), tracks=[talker], speech_extraction_method=extraction_method
    )
    assert kept == expected
    assert counters.get("rows_skipped_policy_skipped_talker_not_nulled", 0) == (0 if expected else 1)


@pytest.mark.parametrize(
    ("talker_north_m", "direction_deg", "deny_zone", "extraction_method", "expected"),
    [
        pytest.param(3.0, 0.0, (-1.0, 1.0, 6.0, 10.0), "clearest_channel", [], id="second_person_behind"),
        # No null can be aimed where the row's own talker is.
        pytest.param(3.0, 0.0, (-1.0, 1.0, 6.0, 10.0), "lcmv_beam", [], id="second_person_behind_lcmv"),
        pytest.param(8.0, 0.0, (-1.0, 1.0, 1.5, 3.5), "clearest_channel", [], id="second_person_in_front"),
        pytest.param(3.0, 19.0, (1.6, 3.6, 6.5, 8.5), "clearest_channel", [], id="second_person_19_degrees_off"),
        pytest.param(3.0, 19.0, (1.6, 3.6, 6.5, 8.5), "lcmv_beam", [], id="second_person_19_degrees_off_lcmv"),
        pytest.param(3.0, 25.0, (2.3, 4.3, 6.2, 8.2), "lcmv_beam", ["trk"], id="second_person_25_degrees_off_nulled"),
        pytest.param(3.0, 0.0, (5.0, 8.0, -1.0, 1.0), "clearest_channel", ["trk"], id="no_deny_zone_that_way"),
    ],
)
async def test_measured_talker_does_not_explain_a_direction_that_reaches_a_deny_zone(
    run, talker_north_m, direction_deg, deny_zone, extraction_method, expected
):
    direction = math.radians(direction_deg)
    kept, _ = await run(
        _memory(make_solve("s", (50.0 * math.sin(direction), 50.0 * math.cos(direction), 1.5)), labels=("human",)),
        tracks=[make_track("trk", position_m=(0.0, talker_north_m, 1.5))],
        zones={"deny": deny_zone}, speech_capture_deny_zone_ids="deny", speech_extraction_method=extraction_method,
    )
    assert kept == expected


@pytest.mark.parametrize(
    ("position_m", "labels", "overrides", "blocks"),
    [
        pytest.param((0.0, 3.0, 1.5), (), {}, True, id="in_the_deny_zone"),
        pytest.param((0.0, 3.0, 1.5), ("wildlife",), {}, False, id="bird_in_the_deny_zone"),
        # A direction would reach the deny zone from here; the measured range says nobody is in it.
        pytest.param((0.0, 6.0, 1.5), (), {}, False, id="behind_the_deny_zone"),
        pytest.param((0.0, 6.0, 1.5), (), {"speech_capture_unzoned_action": "skip"}, True, id="in_no_zone"),
    ],
)
async def test_measured_solve_without_a_track_is_judged_at_its_position(run, position_m, labels, overrides, blocks):
    memory = _memory(make_solve("s", position_m, range_mode="range_refined"), labels=labels)
    memory.remember(KNOWN_TALKER)
    kept, counters = await run(memory, **overrides)
    assert kept == ([] if blocks else [None])
    assert counters.get("policy_skipped_untracked_directions", 0) == int(blocks)


async def test_unzoned_action_does_not_apply_to_a_direction(run):
    zones = {"zone-east": (2.0, 4.0, -1.0, 1.0), "zone-north": ZONES["zone-north"]}
    talker = make_track("trk", position_m=(3.0, 0.0, 1.5))
    unzoned_skip = {"zones": zones, "speech_capture_unzoned_action": "skip"}
    assert (await run(_memory(make_solve("s", FAR_SOUTH)), tracks=[talker], **unzoned_skip))[0] == ["trk"]
    # Without a track the row itself is judged at the node, which is in no zone: no second row.
    kept, counters = await run(_memory(make_solve("s", FAR_SOUTH)), **unzoned_skip)
    assert kept == ["trk"] and counters["policy_skip_unzoned"] == 1


async def test_any_direction_blocks_when_the_node_itself_is_in_a_deny_zone(run):
    talker = make_track("trk", position_m=(3.0, 0.0, 1.5))
    kept, counters = await run(
        _memory(make_solve("s", FAR_SOUTH)), tracks=[talker], speech_capture_deny_zone_ids="zone-node"
    )
    assert kept == [] and counters["policy_skip_bearing_touches_deny_zone"] == 1


async def test_solve_on_an_attributed_track_is_not_a_second_talker(run):
    track = make_track("trk", position_m=(3.0, 0.0, 1.5))
    memory = _memory(make_solve("s", FAR_NORTH, time_s=8.5))
    memory.note_track("s", "trk")
    kept, counters = await run(memory, tracks=[track])
    assert "policy_skipped_untracked_directions" not in counters
    # Its range is doubtful then, which the track's own row answers for.
    assert kept == [] and counters["policy_skip_bearing_touches_deny_zone"] == 1


async def test_solve_on_a_track_that_is_not_shown_still_counts(run):
    memory = _memory(make_solve("s", FAR_NORTH))
    memory.note_track("s", "hidden-track")
    assert (await run(memory))[0] == []


@pytest.mark.parametrize("ray_point", [None, FAR_EAST])
async def test_track_without_a_position_does_not_hide_its_far_solve_or_its_doubt(run, ray_point):
    """A source that knows the track was active but no more (its points are gone), or only a ray."""

    class _ActivityOnly:
        source_name = "activity_only"

        async def candidates(self, *, node_id, start_ns, end_ns):
            return [SpeechTrackActivityCandidate("trk", (ActivityInterval(start_ns, end_ns),), None, ray_point, "test", "human")]

    memory = _memory(make_solve("s", FAR_NORTH))
    memory.note_track("s", "trk")
    kept, counters = await run(memory, extra_sources=(_ActivityOnly(),))
    assert kept == [] and counters["policy_skip_bearing_touches_deny_zone"] == 1
    without_solve, counters = await run(_memory(), extra_sources=(_ActivityOnly(),))
    assert without_solve == []
    reason = "unknown_direction_near" if ray_point is None else "bearing_touches"
    assert counters[f"policy_skip_{reason}_deny_zone"] == 1


async def test_measured_track_stays_measured_when_its_solves_are_older_than_the_utterance(run):
    memory = _memory(make_solve("old", (3.0, 0.0, 1.5), range_mode="range_refined", time_s=6.0))
    memory.note_track("old", "trk")
    talker = make_track("trk", position_m=(3.0, 0.0, 1.5), first_seen_ns=0)
    assert (await run(memory, tracks=[talker], remember_tracks=False))[0] == ["trk"]


async def test_solve_named_as_speech_counts_although_its_track_is_named_a_bird(run):
    bird = make_track("trk", position_m=(3.0, 0.0, 1.5), label="robin", label_category="wildlife")
    for labels, expected in (((), [None]), (("human",), [None])):
        memory = _memory(make_solve("s", FAR_NORTH), labels=labels)
        memory.note_track("s", "trk")
        memory.remember(KNOWN_TALKER)
        kept, counters = await run(memory, tracks=[bird])
        assert kept == expected  # the first run's row; the second adds none
    assert counters["policy_skipped_untracked_directions"] == 1


async def test_solves_of_other_nodes_and_other_times_do_not_count(run):
    elsewhere = make_solve("other-node", FAR_NORTH, node_id="node-b", sensor_ids=("node-b:ch0",))
    before = make_solve("before", FAR_NORTH, time_s=7.9)
    after = make_solve("after", FAR_NORTH, time_s=13.1)
    assert (await run(_memory(elsewhere, before, after, KNOWN_TALKER)))[0] == [None]
    # Nor do they say where the talker is.
    without_talker = _memory(*(make_solve(solve.solve_id, FAR_SOUTH, time_s=time_s) for solve, time_s in ((before, 7.9), (after, 13.1))))
    _, counters = await run(without_talker)
    assert counters["policy_skip_unknown_direction_near_deny_zone"] == 1


async def test_solve_shared_with_another_array_blocks_on_any_side(run):
    # Reported by node-b, but this node's microphones took part; the ray starts between the arrays.
    shared = make_solve(
        "shared", FAR_SOUTH, node_id="node-b", sensor_ids=(*SENSOR_IDS, "node-b:ch0"),
        range_mode="range_bearing_projected", ray_origin_m=(30.0, 0.0, 1.5),
    )
    assert (await run(_memory(shared)))[0] == []


# -- no direction at all --------------------------------------------------------------

BLOCKED_NEAR_DENY_ZONE = "policy_skip_unknown_direction_near_deny_zone"
BIRD = make_track("trk", position_m=(3.0, 0.0, 1.5), label="robin", label_category="wildlife")
BRIEF_TALKER = make_track("trk", position_m=(3.0, 0.0, 1.5), first_seen_ns=0, last_seen_ns=int(9.2 * NS_PER_SECOND))


@pytest.mark.parametrize(
    ("overrides", "blocked_by"),
    [
        pytest.param({}, BLOCKED_NEAR_DENY_ZONE, id="deny_zone_in_range"),
        pytest.param({"speech_capture_bearing_range_m": 1.9}, None, id="deny_zone_out_of_range"),
        pytest.param({"speech_capture_deny_zone_ids": ""}, None, id="no_zone_rule"),
        pytest.param({"speech_capture_deny_zone_ids": "not-stored"}, None, id="deny_zone_does_not_exist"),
        pytest.param({"speech_capture_deny_zone_ids": "zone-node"}, "policy_skip_deny_zone", id="node_in_the_deny_zone"),
        pytest.param(
            {"speech_capture_policy": "allow_listed_zones_only", "speech_capture_allow_zone_ids": "zone-node"},
            BLOCKED_NEAR_DENY_ZONE, id="deny_zone_wins_over_allow_list",
        ),
        pytest.param(
            {
                "speech_capture_policy": "allow_listed_zones_only", "speech_capture_allow_zone_ids": "zone-node",
                "speech_capture_deny_zone_ids": "",
            },
            "policy_skip_unknown_direction_not_inside_allow_zones", id="allow_zone_smaller_than_the_range",
        ),
        pytest.param(
            {
                "speech_capture_policy": "allow_listed_zones_only", "speech_capture_allow_zone_ids": "zone-node",
                "speech_capture_deny_zone_ids": "", "speech_capture_bearing_range_m": 0.9,
            },
            None, id="allow_zone_covers_the_range",
        ),
    ],
)
async def test_speech_without_a_direction_may_be_anywhere_in_range(run, overrides, blocked_by):
    engine = StubSpeechToTextEngine()
    kept, counters = await run(_memory(), engine=engine, **overrides)
    assert kept == ([] if blocked_by else [None])
    assert {key for key in counters if key.startswith("policy_skip_")} == ({blocked_by} if blocked_by else set())
    assert len(engine.calls) == len(kept)


@pytest.mark.parametrize("track", [pytest.param(BIRD, id="bird"), pytest.param(BRIEF_TALKER, id="talker_heard_only_briefly")])
async def test_track_that_does_not_account_for_the_speech_gives_it_no_direction(run, track):
    kept, counters = await run(_memory(), tracks=[track])
    assert kept == [] and counters[BLOCKED_NEAR_DENY_ZONE] == 1
    # As before where no deny zone is in range.
    assert (await run(_memory(), tracks=[track], speech_capture_bearing_range_m=1.9))[0] == [None]


async def test_talker_with_a_direction_leaves_other_speech_unnoticed(run):
    # Known limit: nothing says that part of the speech came from elsewhere.
    talker = make_track("trk", position_m=(3.0, 0.0, 1.5))
    assert (await run(_memory(), tracks=[talker]))[0] == ["trk"]


async def test_direction_that_arrives_during_the_settle_wait_can_clear_the_speech(run, waits):
    memory = _memory()
    waits.on_wait = lambda: memory.remember(KNOWN_TALKER)
    assert (await run(memory, wall_clock_ns=lambda: UTTERANCE_END_NS))[0] == [None]


async def test_row_is_dropped_when_its_only_direction_turns_out_to_be_a_bird(run):
    memory = _memory(KNOWN_TALKER)
    kept, counters = await run(
        memory, during_transcription=lambda _: memory.note_label_category(KNOWN_TALKER.solve_id, "wildlife")
    )
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == 1


async def test_track_row_is_dropped_when_its_track_turns_out_to_be_a_bird(run):
    tracks = [make_track("trk", position_m=(3.0, 0.0, 1.5))]

    def _relabel(_):
        tracks[0].label, tracks[0].label_category = "robin", "wildlife"

    kept, counters = await run(_memory(), tracks=tracks, during_transcription=_relabel)
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == 1


# -- timing ---------------------------------------------------------------------------


@pytest.fixture
def waits(monkeypatch):
    """Replaces the settle wait; ``on_wait`` is what happens in the meantime."""

    class _Waits(list):
        on_wait = staticmethod(lambda: None)

    recorded = _Waits()

    async def _sleep(seconds):
        recorded.append(seconds)
        recorded.on_wait()

    monkeypatch.setattr(speech_utterance_pipeline.asyncio, "sleep", _sleep)
    return recorded


async def test_solve_and_label_that_arrive_just_after_the_utterance_are_waited_for(run, waits):
    memory = _memory(KNOWN_TALKER)
    waits.on_wait = lambda: memory.remember(make_solve("late", FAR_NORTH))
    just_ended = {"wall_clock_ns": lambda: UTTERANCE_END_NS + NS_PER_SECOND // 2}
    assert (await run(memory, **just_ended))[0] == []
    assert waits == [pytest.approx(1.5)]
    waits.on_wait = lambda: memory.note_label_category("late", "wildlife")
    assert (await run(memory, **just_ended))[0] == [None]


@pytest.mark.parametrize(
    ("overrides", "clock_ns", "expected"),
    [
        pytest.param({}, UTTERANCE_END_NS + 5 * NS_PER_SECOND, [], id="old_enough"),
        pytest.param({}, UTTERANCE_END_NS - 60 * NS_PER_SECOND, [2.0], id="packet_time_ahead_of_the_clock"),
        pytest.param({"speech_capture_deny_zone_ids": ""}, UTTERANCE_END_NS, [], id="position_does_not_matter"),
        pytest.param(
            {"speech_capture_deny_zone_ids": "", "speech_capture_unzoned_action": "skip"}, UTTERANCE_END_NS, [2.0], id="unzoned_skip"
        ),
        pytest.param({"speech_capture_direction_settle_seconds": 0.0}, UTTERANCE_END_NS, [], id="switched_off"),
    ],
)
async def test_settle_wait_is_bounded_and_only_when_position_matters(run, waits, overrides, clock_ns, expected):
    assert (await run(_memory(KNOWN_TALKER), wall_clock_ns=lambda: clock_ns, **overrides))[0] == [None]
    assert waits == expected


async def test_solve_that_arrives_during_transcription_still_blocks_the_row(run):
    memory = _memory(KNOWN_TALKER)
    kept, counters = await run(memory, during_transcription=lambda _: memory.remember(make_solve("late", FAR_NORTH)))
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == 1


async def test_audio_already_known_to_be_denied_is_not_transcribed(run):
    memory, engine = _memory(), StubSpeechToTextEngine()
    talkers = [make_track("trk-east", position_m=(3.0, 0.0, 1.5)), make_track("trk-south", position_m=(0.0, -3.0, 1.5))]
    kept, counters = await run(
        memory, tracks=talkers, engine=engine, during_transcription=lambda _: memory.remember(make_solve("late", FAR_NORTH))
    )
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == 2
    assert len(engine.calls) == 1  # the second row was dropped before its turn


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param({"speech_capture_deny_zone_ids": ""}, {"speech_capture_deny_zone_ids": "zone-node"}, id="denied"),
        pytest.param(
            {"speech_capture_deny_zone_ids": "", "zones": {}}, {"speech_capture_unzoned_action": "skip"}, id="unzoned_skipped"
        ),
        pytest.param({}, {"speech_capture_deny_zone_ids": ""}, id="no_longer_denied"),
    ],
)
async def test_last_judgement_needs_both_the_starting_and_the_current_settings(run, before, after):
    memory = _memory(KNOWN_TALKER)

    def _meanwhile(settings):
        memory.remember(make_solve("late", FAR_NORTH))
        for key, value in after.items():
            setattr(settings, key, value)

    kept, counters = await run(memory, during_transcription=_meanwhile, **before)
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == 1


@pytest.mark.parametrize("edited_during", ["settle_wait", "transcription"])
@pytest.mark.parametrize(
    ("key", "before", "after", "expected"),
    [
        ("speech_capture_bearing_range_m", 10.0, 1.0, []),
        ("speech_capture_bearing_range_m", 1.0, 10.0, []),
        ("speech_capture_bearing_range_m", 1.0, 1.5, [None]),
        ("speech_capture_bearing_half_angle_deg", 20.0, 5.0, []),
        ("speech_capture_bearing_half_angle_deg", 5.0, 20.0, []),
        ("speech_capture_bearing_half_angle_deg", 5.0, 6.0, [None]),
    ],
)
async def test_starting_and_current_settings_each_judge_their_own_wedge(run, waits, key, before, after, expected, edited_during):
    # 40 degrees east of north, 13 degrees from the nearest corner of zone-north.
    direction = make_solve("s", (50.0 * math.sin(math.radians(40.0)), 50.0 * math.cos(math.radians(40.0)), 1.5))
    settings = Settings(stt_enabled=True, **DENY_NORTH, **{key: before})
    memory = _memory(KNOWN_TALKER)

    def _edit_and_hear(*_):
        memory.remember(direction)
        setattr(settings, key, after)

    if edited_during == "settle_wait":
        waits.on_wait = _edit_and_hear
        meanwhile = None
    else:
        meanwhile = _edit_and_hear
    kept, _ = await run(memory, settings=settings, during_transcription=meanwhile, wall_clock_ns=lambda: UTTERANCE_END_NS)
    assert kept == expected


async def test_row_is_dropped_when_the_zones_cannot_be_read_for_its_last_judgement(run, monkeypatch):
    async def _fail(*_):
        raise RuntimeError("database is locked")

    kept, counters = await run(
        _memory(KNOWN_TALKER), during_transcription=lambda _: monkeypatch.setattr(BoxZoneMatcher, "read", _fail)
    )
    assert kept == [] and counters["rows_skipped_after_late_evidence"] == counters["attribution_failures"] == 1


def test_second_judgement_can_withdraw_the_row_of_speech_without_a_track():
    # The operator denies the node's own zone while its speech is being transcribed.
    policy = ZoneListSpeechCapturePolicy(Settings(speech_capture_deny_zone_ids="zone-node").speech_config().capture_policy)
    attribution_set = SpeechTrackAttributionSet("utt", (make_node_only_attribution(("zone-node",)),))
    assert not judge_speech_capture(policy, attribution_set).permits_row(None, ())


# -- memory -----------------------------------------------------------------------------


def test_memory_is_bounded_and_keeps_the_newest():
    memory = RecentSolveMemory(RecentSolveMemoryConfig(max_entries=2))
    for solve_id in ("a", "b", "c"):
        memory.remember(make_solve(solve_id, FAR_NORTH))
    near = memory.solves_near(start_ns=10 * NS_PER_SECOND, end_ns=11 * NS_PER_SECOND, margin_ns=0)
    assert [solve.solve_id for solve in near] == ["b", "c"]


@pytest.mark.parametrize("modes", [("range_refined", "range_asymptotic"), ("range_asymptotic", "range_refined")])
def test_repeated_solve_counts_as_unmeasured_if_either_delivery_says_so(modes):
    memory = RecentSolveMemory()
    memory.remember(make_solve("s", FAR_NORTH, range_mode=modes[0]))
    memory.note_track("s", "trk")
    memory.note_label_category("s", "human")
    memory.remember(make_solve("s", FAR_NORTH, range_mode=modes[1]))
    (solve,) = memory.solves_of_track("trk")
    assert not solve.range_observed and solve.label_categories == {"human"}


def test_label_below_the_display_threshold_does_not_clear_a_solve():
    class _Observations:
        recent_solves = _memory(make_solve("s", FAR_NORTH))

    def categories_after(features):
        _note_solve_label(_Observations(), "s", "wildlife", features)
        (solve,) = _Observations.recent_solves.solves_near(start_ns=0, end_ns=UTTERANCE_END_NS, margin_ns=0)
        return solve.label_categories

    assert categories_after({"below_display_threshold": True}) == set()
    assert categories_after({}) == {"wildlife"}
