"""S4 hand-off API: filtered transcript query with cursor pagination + conversation view."""

from __future__ import annotations

import random
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from minimappr.api.speech_routes import speech_router
from minimappr.storage.db import Storage
from tests.speech_transcript_helpers import make_transcript_record

BASE_AUDIO_TIME_NS = 1_800_000_000_000_000_000
SECOND_NS = 1_000_000_000


def _build_app(db_path: Path) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        storage = Storage(db_path)
        await storage.initialize()
        app.state.storage = storage
        try:
            yield
        finally:
            await storage.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(speech_router)
    return app


@pytest.fixture()
def client(tmp_path: Path):
    with TestClient(_build_app(tmp_path / "speech.db")) as test_client:
        yield test_client


def _insert(client: TestClient, record) -> None:
    client.portal.call(client.app.state.storage.insert_transcript_record, record)


def _page_through(client: TestClient, params: dict, *, between_pages=None) -> list[dict]:
    collected: list[dict] = []
    cursor = None
    page_index = 0
    while True:
        response = client.get("/api/v1/speech/transcripts", params={**params, **({"cursor": cursor} if cursor else {})})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["count"] == len(body["transcripts"])
        collected.extend(body["transcripts"])
        cursor = body["next_cursor"]
        if cursor is None:
            return collected
        if between_pages is not None:
            between_pages(page_index, collected)
        page_index += 1


def _seed_mixed_rows(client: TestClient, row_count: int, *, seed: int = 7) -> list:
    rng = random.Random(seed)
    records = []
    for index in range(row_count):
        # Coarse audio times force ties so the id tiebreak is exercised.
        audio_time_ns = BASE_AUDIO_TIME_NS + rng.randrange(0, row_count // 3) * SECOND_NS
        zones = rng.choice([("zone-a",), ("zone-b",), ("zone-a", "zone-b"), ()])
        record = make_transcript_record(
            f"txt-{index:04d}",
            utterance_start_ns=audio_time_ns,
            node_id=rng.choice(["node-a", "node-b"]),
            track_id=rng.choice([None, "trk-1", "trk-2"]),
            zone_ids=zones,
            attribution_tier=rng.choice(["track_position", "node_bearing", "node_only"]),
            conversation_id=rng.choice([None, "conv-1"]),
        )
        records.append(record)
        _insert(client, record)
    return records


def _expected_ids(records, predicate) -> list[str]:
    matching = [record for record in records if predicate(record)]
    return [record.id for record in sorted(matching, key=lambda record: (record.utterance_start_ns, record.id))]


@pytest.mark.parametrize(
    ("params", "predicate"),
    [
        ({}, lambda record: True),
        ({"zone_id": "zone-a"}, lambda record: "zone-a" in record.zone_ids),
        ({"track_id": "trk-1"}, lambda record: record.track_id == "trk-1"),
        ({"node_id": "node-b", "attribution_tier": "node_only"},
         lambda record: record.node_id == "node-b" and record.attribution_tier == "node_only"),
        ({"conversation_id": "conv-1", "zone_id": "zone-b"},
         lambda record: record.conversation_id == "conv-1" and "zone-b" in record.zone_ids),
        ({"start_ns": BASE_AUDIO_TIME_NS + 5 * SECOND_NS, "end_ns": BASE_AUDIO_TIME_NS + 15 * SECOND_NS},
         lambda record: BASE_AUDIO_TIME_NS + 5 * SECOND_NS <= record.utterance_start_ns
         < BASE_AUDIO_TIME_NS + 15 * SECOND_NS),
    ],
)
def test_cursor_round_trip_returns_every_matching_row_once_in_audio_time_order(client, params, predicate) -> None:
    records = _seed_mixed_rows(client, 90)
    expected = _expected_ids(records, predicate)
    assert expected, "filter should match some seeded rows"

    collected = _page_through(client, {**params, "limit": 7})

    assert [row["id"] for row in collected] == expected


def test_cursor_paging_is_stable_under_concurrent_inserts(client) -> None:
    records = _seed_mixed_rows(client, 60)
    inserted_after_cursor: list = []
    inserted_before_cursor: list = []

    def insert_while_paging(page_index: int, collected: list[dict]) -> None:
        last_audio_time_ns = collected[-1]["utterance_start_ns"]
        ahead = make_transcript_record(
            f"late-ahead-{page_index}", utterance_start_ns=last_audio_time_ns + 1, zone_ids=("zone-a",)
        )
        behind = make_transcript_record(
            f"late-behind-{page_index}", utterance_start_ns=last_audio_time_ns - 1, zone_ids=("zone-a",)
        )
        _insert(client, ahead)
        _insert(client, behind)
        inserted_after_cursor.append(ahead)
        inserted_before_cursor.append(behind)

    collected = _page_through(client, {"zone_id": "zone-a", "limit": 5}, between_pages=insert_while_paging)
    collected_ids = [row["id"] for row in collected]

    assert len(collected_ids) == len(set(collected_ids)), "no duplicates across pages"
    original_matches = _expected_ids(records, lambda record: "zone-a" in record.zone_ids)
    assert set(original_matches) <= set(collected_ids), "no pre-existing row missed"
    assert {record.id for record in inserted_after_cursor} <= set(collected_ids)
    # Rows inserted behind the cursor are documented as not revisited.
    assert not {record.id for record in inserted_before_cursor} & set(collected_ids)
    assert len(collected_ids) == len(original_matches) + len(inserted_after_cursor)
    sort_keys = [(row["utterance_start_ns"], row["id"]) for row in collected]
    assert sort_keys == sorted(sort_keys)


def test_utterance_shape_decodes_json_columns_and_hides_server_paths(client, tmp_path: Path) -> None:
    timings = [{"word": "hello", "start_ns": 1, "end_ns": 2, "confidence": 0.9}]
    _insert(client, make_transcript_record(
        "txt-shape", utterance_start_ns=BASE_AUDIO_TIME_NS, zone_ids=("zone-a", "zone-b"), track_id="trk-9",
        attribution_tier="track_position", conversation_id="conv-9", word_timings=timings,
        audio_path=str(tmp_path / "txt-shape.wav"),
    ))

    utterance = client.get("/api/v1/speech/transcripts").json()["transcripts"][0]

    assert utterance["zone_ids"] == ["zone-a", "zone-b"]
    assert utterance["word_timings"] == timings
    assert utterance["has_audio"] is True
    assert utterance["audio_url"] == "/api/v1/transcripts/txt-shape/audio"
    assert "audio_path" not in utterance
    assert utterance["clip_start_ns"] < utterance["utterance_start_ns"] < utterance["utterance_end_ns"]
    assert (utterance["track_id"], utterance["attribution_tier"], utterance["conversation_id"]) == (
        "trk-9", "track_position", "conv-9")


def test_conversation_endpoint_returns_its_utterances_in_order(client) -> None:
    for index, offset_s in enumerate([30, 10, 20]):
        _insert(client, make_transcript_record(
            f"conv-utt-{index}", utterance_start_ns=BASE_AUDIO_TIME_NS + offset_s * SECOND_NS,
            conversation_id="conv-x", zone_ids=("zone-a",), track_id=f"trk-{index}",
        ))
    _insert(client, make_transcript_record("other", utterance_start_ns=BASE_AUDIO_TIME_NS, conversation_id="conv-y"))

    body = client.get("/api/v1/speech/conversations/conv-x").json()

    assert [u["id"] for u in body["utterances"]] == ["conv-utt-1", "conv-utt-2", "conv-utt-0"]
    assert body["count"] == 3 and body["next_cursor"] is None
    assert body["zone_ids"] == ["zone-a"] and body["track_ids"] == ["trk-0", "trk-1", "trk-2"]
    assert body["start_ns"] == BASE_AUDIO_TIME_NS + 10 * SECOND_NS
    assert body["end_ns"] == BASE_AUDIO_TIME_NS + 30 * SECOND_NS + 1_000_000_000

    paged = client.get("/api/v1/speech/conversations/conv-x", params={"limit": 2}).json()
    rest = client.get("/api/v1/speech/conversations/conv-x", params={"cursor": paged["next_cursor"]}).json()
    assert [u["id"] for u in paged["utterances"] + rest["utterances"]] == ["conv-utt-1", "conv-utt-2", "conv-utt-0"]


def test_query_errors_are_explicit(client) -> None:
    assert client.get("/api/v1/speech/conversations/missing").status_code == 404
    assert client.get("/api/v1/speech/transcripts", params={"cursor": "not-a-cursor"}).status_code == 400
    assert client.get("/api/v1/speech/transcripts", params={"attribution_tier": "psychic"}).status_code == 422
    assert client.get("/api/v1/speech/transcripts", params={"start_ns": 5, "end_ns": 5}).status_code == 400
    assert client.get("/api/v1/speech/transcripts", params={"limit": 2001}).status_code == 422


@pytest.mark.parametrize(("retention_enabled", "expected_status"), [(True, 200), (False, 404)])
def test_transcript_audio_is_not_served_once_retention_is_off(
    client: TestClient, tmp_path: Path, retention_enabled: bool, expected_status: int
) -> None:
    from minimappr.config import Settings

    audio_path = tmp_path / "txt-audio.wav"
    audio_path.write_bytes(b"RIFF")
    client.app.state.settings = Settings(speech_audio_retention_enabled=retention_enabled)
    _insert(client, make_transcript_record("txt-audio", utterance_start_ns=BASE_AUDIO_TIME_NS, audio_path=str(audio_path)))

    assert client.get("/api/v1/transcripts/txt-audio/audio").status_code == expected_status
