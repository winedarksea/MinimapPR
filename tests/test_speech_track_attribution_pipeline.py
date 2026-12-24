"""S5 acceptance through the S3 utterance pipeline and real storage:
two overlapping tracks -> two rows (distinct track_id + zone); no track -> one
``node_only`` row; steered methods fan out per track and refuse direction-less rows;
conversation ids group an exchange and split after the gap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core import speech_extraction
from minimappr.core.recent_solve_memory import RecentSolveMemory
from minimappr.core.speech_beam_extractors import SpeechBeamExtractorDependencies, register_speech_beam_extractors
from minimappr.core.speech_contracts import TranscriptQuery
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    SpeechExtractorBuildContext,
)
from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline
from minimappr.storage.db import Storage
from tests.speech_attribution_test_helpers import (
    NODE_ID,
    NS_PER_SECOND,
    SENSOR_IDS,
    StubNodeRegistry,
    build_attributor,
    make_solve,
    make_track,
    remember_track_solve,
)
from tests.speech_pipeline_test_helpers import StubPinnedBuffer, StubSpeechToTextEngine, make_utterance

ZONES = {"zone-node": (-1.0, 1.0, -1.0, 1.0), "zone-east": (2.0, 4.0, -1.0, 1.0), "zone-north": (-1.0, 1.0, 2.0, 4.0)}
TWO_TALKERS = (make_track("trk-east", position_m=(3.0, 0.0, 1.5)), make_track("trk-north", position_m=(0.0, 3.0, 1.5)))


@pytest.fixture
async def storage(tmp_path: Path):
    store = Storage(tmp_path / "speech.db")
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def isolated_extractor_registry(monkeypatch):
    monkeypatch.setattr(speech_extraction, "_SPEECH_EXTRACTOR_BUILDERS", dict(speech_extraction._SPEECH_EXTRACTOR_BUILDERS))


def _pipeline(*, storage, tmp_path, tracks=(), settings_overrides=None, zones=ZONES, recent_solves=None):
    settings = Settings(speech_audio_dir=tmp_path / "speech_audio", **{"stt_enabled": True, **(settings_overrides or {})})
    buffer = StubPinnedBuffer({sensor_id: 0.1 * (index + 1) for index, sensor_id in enumerate(SENSOR_IDS)})
    engine = StubSpeechToTextEngine()
    consumed: list = []

    async def _consumer(record) -> None:
        consumed.append(record)

    pipeline = SpeechUtterancePipeline(
        speech_config_provider=settings.speech_config,
        attributor=build_attributor(settings=settings, tracks=tracks, zone_boxes=zones, recent_solves=recent_solves),
        extractor_resolver=CachingSpeechExtractorResolver(
            SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(buffer))
        ),
        stt_engine_factory=lambda: engine,
        storage=storage,
        buffer=buffer,
    )
    pipeline.add_consumer(_consumer)
    return pipeline, buffer, engine, consumed, settings


def _utterance(utterance_id="utt-1", start_s=10.0, duration_s=1.0):
    return make_utterance(
        utterance_id,
        node_id=NODE_ID,
        sensor_ids=SENSOR_IDS,
        start_ns=int(start_s * NS_PER_SECOND),
        duration_ns=int(duration_s * NS_PER_SECOND),
        buffer_pin_id=f"pin-{utterance_id}",
    )


async def _rows(storage):
    rows = (await storage.query_transcripts(TranscriptQuery())).rows
    return tuple({**row, "zone_ids": json.loads(row["zone_ids_json"])} for row in rows)


async def test_two_overlapping_tracks_write_two_rows_with_distinct_track_and_zone(storage, tmp_path):
    pipeline, buffer, engine, consumed, _ = _pipeline(storage=storage, tmp_path=tmp_path, tracks=TWO_TALKERS)
    transcript_ids = await pipeline.process_utterance_rows(_utterance())
    assert len(transcript_ids) == 2
    rows = await _rows(storage)
    assert sorted((row["track_id"], tuple(row["zone_ids"]), row["attribution_tier"]) for row in rows) == [
        ("trk-east", ("zone-east",), "track_position"),
        ("trk-north", ("zone-north",), "track_position"),
    ]
    assert len(engine.calls) == 2 and len(consumed) == 2
    assert buffer.unpinned == ["pin-utt-1"]  # one pin, released once after both extractions
    assert pipeline.counters()["utterances_fanned_out"] == 1


async def test_no_track_writes_one_node_only_row(storage, tmp_path):
    pipeline, _, _, _, _ = _pipeline(storage=storage, tmp_path=tmp_path)
    assert len(await pipeline.process_utterance_rows(_utterance())) == 1
    (row,) = await _rows(storage)
    assert row["attribution_tier"] == "node_only" and row["track_id"] is None
    assert row["zone_ids"] == ["zone-node"]


def _register_beams(settings) -> None:
    register_speech_beam_extractors(
        SpeechBeamExtractorDependencies(
            node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=StubNodeRegistry()),
            object_recording_config_provider=settings.object_recording_config,
        )
    )


async def test_deny_zone_talker_leaks_into_no_unnulled_row(storage, tmp_path):
    # clearest_channel nulls nothing: the allowed talker's raw-mic row would carry
    # the deny-zone talker's words, so it is dropped too (no STT, no row).
    pipeline, buffer, engine, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=TWO_TALKERS, settings_overrides={"speech_capture_deny_zone_ids": "zone-north"}
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert await _rows(storage) == () and engine.calls == []
    counters = pipeline.counters()
    assert counters["policy_skip_deny_zone"] == 1
    assert counters["rows_skipped_policy_skipped_talker_not_nulled"] == 1
    assert buffer.unpinned == ["pin-utt-1"]


async def test_policy_applies_per_track_when_lcmv_nulls_the_denied_talker(storage, tmp_path, isolated_extractor_registry):
    pipeline, _, engine, _, settings = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=TWO_TALKERS,
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north", "speech_extraction_method": "lcmv_beam"},
    )
    _register_beams(settings)
    await pipeline.process_utterance_rows(_utterance())
    assert [row["track_id"] for row in await _rows(storage)] == ["trk-east"]
    assert len(engine.calls) == 1
    assert pipeline.counters()["policy_skip_deny_zone"] == 1


async def _rows_with_denied_talkers(storage, tmp_path, denied_positions, *, allowed_positions=()):
    """LCMV pipeline run: trk-east plus the named talkers, everyone in ``denied_positions`` in a deny zone."""
    zones = {
        f"zone-{track_id}": (x - 0.02, x + 0.02, y - 0.02, y + 0.02) for track_id, (x, y, _z) in denied_positions.items()
    }
    tracks = [TWO_TALKERS[0]]
    tracks += [make_track(track_id, position_m=position) for track_id, position in (*denied_positions.items(), *allowed_positions)]
    pipeline, _, engine, _, settings = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=tracks,
        zones=zones,
        settings_overrides={"speech_capture_deny_zone_ids": ",".join(zones), "speech_extraction_method": "lcmv_beam"},
    )
    _register_beams(settings)
    await pipeline.process_utterance_rows(_utterance())
    return {row["track_id"] for row in await _rows(storage)}, pipeline.counters(), engine


async def test_denied_talker_ranked_last_of_four_is_nulled_so_the_other_rows_are_kept(
    storage, tmp_path, isolated_extractor_registry
):
    allowed = (("trk-a", (-3.0, 0.5, 3.0)), ("trk-b", (0.5, -3.0, 0.5)), ("trk-c", (0.0, 0.5, 5.0)))
    kept, counters, _ = await _rows_with_denied_talkers(
        storage, tmp_path, {"trk-z": (0.0, 3.0, 1.5)}, allowed_positions=allowed
    )
    assert kept == {"trk-east", "trk-a", "trk-b", "trk-c"}
    assert "rows_skipped_policy_skipped_talker_not_nulled" not in counters


@pytest.mark.parametrize(
    "denied_positions",
    [
        pytest.param(
            {"trk-a": (-3.0, 0.5, 3.0), "trk-b": (0.5, -3.0, 0.5), "trk-c": (0.0, 0.5, 5.0), "trk-z": (0.0, 3.0, 1.5)},
            id="more_denied_talkers_than_nulls",
        ),
        pytest.param({"trk-z": (3.0, 0.1, 1.5)}, id="denied_talker_too_close_to_the_target"),
    ],
)
async def test_row_is_dropped_when_a_denied_talker_cannot_be_nulled(
    storage, tmp_path, isolated_extractor_registry, denied_positions
):
    kept, counters, engine = await _rows_with_denied_talkers(storage, tmp_path, denied_positions)
    assert kept == set() and engine.calls == []
    assert counters["rows_skipped_policy_skipped_talker_not_nulled"] == 1


async def test_sub_threshold_deny_zone_talker_still_blocks_unnulled_rows(storage, tmp_path):
    # trk-north overlaps the 1 s voiced span by 0.2 s (< 0.5 minimum): no row of
    # its own, but it is audible, so the raw-mic row for trk-east is dropped.
    brief_north = make_track("trk-north", position_m=(0.0, 3.0, 1.5), first_seen_ns=0, last_seen_ns=int(9.2 * NS_PER_SECOND))
    pipeline, _, engine, _, _ = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=(TWO_TALKERS[0], brief_north),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north"},
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert engine.calls == []
    counters = pipeline.counters()
    assert counters["policy_skipped_sub_threshold_talkers"] == 1
    assert counters["rows_skipped_policy_skipped_talker_not_nulled"] == 1


async def test_mislabelled_non_speech_track_in_deny_zone_blocks_the_node_only_row(storage, tmp_path):
    # A deny-zone talker whose track is labelled "vehicle" gets no row of its own; the
    # no-track node_only row (node zone not denied) would carry its words, so it is dropped.
    mislabelled = make_track("trk-north", position_m=(0.0, 3.0, 1.5), label="engine", label_category="vehicle")
    # The short range keeps the zone clear of the node_only row itself, whose talker has no direction.
    pipeline, buffer, engine, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=(mislabelled,),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north", "speech_capture_bearing_range_m": 1.5},
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert await _rows(storage) == () and engine.calls == []
    counters = pipeline.counters()
    assert counters["policy_skipped_non_speech_interferers"] == 1
    assert counters["rows_skipped_policy_skipped_talker_not_nulled"] == 1
    assert buffer.unpinned == ["pin-utt-1"]


async def test_non_speech_track_outside_deny_zones_does_not_block_rows(storage, tmp_path):
    piano = make_track("trk-north", position_m=(0.0, 3.0, 1.5), label="piano", label_category="music")
    pipeline, _, _, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=(TWO_TALKERS[0], piano), settings_overrides={"speech_capture_deny_zone_ids": "zone-west"}
    )
    assert len(await pipeline.process_utterance_rows(_utterance())) == 1
    assert [row["track_id"] for row in await _rows(storage)] == ["trk-east"]
    assert "policy_skipped_non_speech_interferers" not in pipeline.counters()


# Two arrays 60 m apart solve a far talker: a visible full_3d track on a placeholder 50 m out,
# on a ray that starts between the arrays.
PLACEHOLDER_M = (30.0, -50.0, 1.5)


def _projected(track_id="trk-far", **kwargs):
    return make_track(track_id, position_m=PLACEHOLDER_M, **kwargs)


def _solves(*, measured=(), projected=()):
    memory = RecentSolveMemory()
    for track in measured:
        remember_track_solve(memory, track)
    for track in projected:
        remember_track_solve(memory, track, range_mode="range_bearing_projected")
    return memory


@pytest.mark.parametrize("extraction_method", ["clearest_channel", "lcmv_beam"])
async def test_far_talker_of_several_arrays_is_blocked_by_a_deny_zone_on_any_side(
    storage, tmp_path, isolated_extractor_registry, extraction_method
):
    # From this node the placeholder points away from the zone, but the talker may be in it. Nor
    # can LCMV null a talker whose direction is not known, so the other talker's row goes too.
    far = _projected()
    pipeline, buffer, engine, _, settings = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=(TWO_TALKERS[0], far),
        recent_solves=_solves(measured=TWO_TALKERS[:1], projected=[far]),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north", "speech_extraction_method": extraction_method},
    )
    _register_beams(settings)
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert await _rows(storage) == () and engine.calls == []
    assert pipeline.counters()["policy_skip_bearing_touches_deny_zone"] == 1
    assert pipeline.counters()["rows_skipped_policy_skipped_talker_not_nulled"] == 1
    assert buffer.unpinned == ["pin-utt-1"]


async def test_far_talker_of_several_arrays_is_recorded_when_no_deny_zone_is_near(storage, tmp_path):
    # The placeholder itself lies in a deny zone, but nothing says the talker does.
    far, zones = _projected(), {"zone-placeholder": (29.0, 31.0, -51.0, -49.0)}
    pipeline, _, _, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=(far,), recent_solves=_solves(projected=[far]), zones=zones,
        settings_overrides={"speech_capture_deny_zone_ids": "zone-placeholder"},
    )
    assert len(await pipeline.process_utterance_rows(_utterance())) == 1
    (row,) = await _rows(storage)
    assert row["track_id"] == "trk-far" and row["attribution_tier"] == "node_bearing"


async def test_brief_far_talker_blocks_unnulled_rows(storage, tmp_path):
    brief = _projected(first_seen_ns=0, last_seen_ns=int(9.2 * NS_PER_SECOND))
    pipeline, _, engine, _, _ = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=(TWO_TALKERS[0], brief),
        recent_solves=_solves(measured=TWO_TALKERS[:1], projected=[brief]),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north"},
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert engine.calls == []
    assert pipeline.counters()["policy_skipped_sub_threshold_talkers"] == 1


async def test_far_bird_near_a_deny_zone_does_not_block_speech(storage, tmp_path):
    bird = _projected(label="robin", label_category="wildlife")
    pipeline, _, _, _, _ = _pipeline(
        storage=storage,
        tmp_path=tmp_path,
        tracks=(TWO_TALKERS[0], bird),
        recent_solves=_solves(measured=TWO_TALKERS[:1], projected=[bird]),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north"},
    )
    assert len(await pipeline.process_utterance_rows(_utterance())) == 1
    assert [row["track_id"] for row in await _rows(storage)] == ["trk-east"]


@pytest.mark.parametrize("known_solves", ["none", "one measured, one not"])
@pytest.mark.parametrize(
    ("deny_zone", "action"),
    [("zone-east", "policy_skip_deny_zone"), ("zone-north", "policy_skip_bearing_touches_deny_zone")],
)
async def test_live_position_of_doubtful_range_is_tested_both_ways(storage, tmp_path, known_solves, deny_zone, action):
    # In zone-east if the position is right; if it is a placeholder, zone-north is as likely.
    track, memory = TWO_TALKERS[0], RecentSolveMemory()
    if known_solves != "none":
        remember_track_solve(memory, track)
        projected = make_solve("projected", PLACEHOLDER_M, range_mode="range_bearing_projected", time_s=10.0)
        memory.remember(projected)
        memory.note_track("projected", track.id)
    pipeline, _, _, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=(track,), recent_solves=memory,
        settings_overrides={"speech_capture_deny_zone_ids": deny_zone},
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert pipeline.counters()[action] == 1


async def test_measured_live_position_is_judged_at_that_position_alone(storage, tmp_path):
    pipeline, _, _, _, _ = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=TWO_TALKERS[:1], recent_solves=_solves(measured=TWO_TALKERS[:1]),
        settings_overrides={"speech_capture_deny_zone_ids": "zone-north,zone-node"},
    )
    assert len(await pipeline.process_utterance_rows(_utterance())) == 1


async def test_steered_method_extracts_each_row_towards_its_track(storage, tmp_path, isolated_extractor_registry):
    pipeline, _, _, _, settings = _pipeline(
        storage=storage, tmp_path=tmp_path, tracks=TWO_TALKERS, settings_overrides={"speech_extraction_method": "lcmv_beam"}
    )
    register_speech_beam_extractors(
        SpeechBeamExtractorDependencies(
            node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=StubNodeRegistry()),
            object_recording_config_provider=settings.object_recording_config,
        )
    )
    assert len(await pipeline.process_utterance_rows(_utterance())) == 2
    rows = await _rows(storage)
    assert {row["extraction_method"] for row in rows} == {"lcmv_beam"}
    assert {row["track_id"] for row in rows} == {"trk-east", "trk-north"}


async def test_steered_method_refuses_node_only_row_without_fallback(storage, tmp_path, isolated_extractor_registry):
    pipeline, buffer, engine, _, settings = _pipeline(
        storage=storage, tmp_path=tmp_path, settings_overrides={"speech_extraction_method": "delay_and_sum_beam"}
    )
    register_speech_beam_extractors(
        SpeechBeamExtractorDependencies(
            node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=StubNodeRegistry()),
            object_recording_config_provider=settings.object_recording_config,
        )
    )
    assert await pipeline.process_utterance_rows(_utterance()) == ()
    assert await _rows(storage) == ()
    assert engine.calls == [] and buffer.extract_calls == []
    assert pipeline.counters()["extraction_failures_SpeechExtractionDirectionUnavailableError"] == 1
    assert buffer.unpinned == ["pin-utt-1"]


async def test_conversation_ids_group_an_exchange_and_split_after_the_gap(storage, tmp_path):
    # One talker track in zone-east across the exchange; the last utterance follows 25 s of silence.
    talker = make_track("trk-east", position_m=(3.0, 0.0, 1.5), first_seen_ns=0, last_seen_ns=60 * NS_PER_SECOND)
    pipeline, _, _, _, _ = _pipeline(storage=storage, tmp_path=tmp_path, tracks=(talker,))
    for index, start_s in enumerate((10.0, 13.0, 17.0, 43.0)):
        await pipeline.process_utterance_rows(_utterance(f"utt-{index}", start_s=start_s, duration_s=2.0))
    rows = await _rows(storage)
    conversation_ids = [row["conversation_id"] for row in rows]
    assert len(set(conversation_ids[:3])) == 1 and conversation_ids[0] is not None
    assert conversation_ids[3] != conversation_ids[0]
    assert (await storage.query_transcripts(TranscriptQuery(conversation_id=conversation_ids[0]))).rows[2]["utterance_start_ns"] == 17 * NS_PER_SECOND
