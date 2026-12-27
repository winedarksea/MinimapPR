"""``GET /api/v1/review/queue``: which calls wait for a decision, and that the total is all of them."""

from __future__ import annotations

import itertools
import time
from typing import Any

import httpx
import pytest

from tests.analytics_route_test_helpers import MINUTE_NS, NOW_NS, analysis_client, review_call, store_call

DAY_MINUTES = 24 * 60
QUEUE = "/api/v1/review/queue"
_alert_numbers = itertools.count()


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


async def link_alert(storage, detection_id: str) -> None:
    await storage.insert_alert(
        timestamp_ns=NOW_NS, rule_id="rule", detection_id=detection_id, track_id=None, destination="cop",
        priority="high", status="sent", alert_id=f"alert-{next(_alert_numbers)}",
    )


async def queue_page(client: httpx.AsyncClient, **params: Any) -> dict[str, Any]:
    answer = await client.get(QUEUE, params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def queue_pages(client: httpx.AsyncClient, **params: Any) -> list[dict[str, Any]]:
    pages = [await queue_page(client, **params)]
    while pages[-1]["next_cursor"]:
        pages.append(await queue_page(client, **params, cursor=pages[-1]["next_cursor"]))
    return pages


def listed(pages: list[dict[str, Any]]) -> list[str]:
    return [call["id"] for page in pages for call in page["calls"]]


async def store_mixture(storage) -> dict[str, str]:
    calls = {
        "robin": await store_call(storage, category="wildlife"),
        "configured bird": await store_call(storage, category="Bird", minutes_ago=11),
        "uncertain robin": await store_call(storage, category="wildlife", score=0.05, minutes_ago=12),
        "engine": await store_call(storage, "Engine", category="vehicle", minutes_ago=13),
        "uncertain engine": await store_call(storage, "Engine", category="vehicle", score=0.1, minutes_ago=14),
        "chainsaw": await store_call(storage, "Chainsaw", category="human", minutes_ago=15),
        "alarmed gunshot": await store_call(storage, "Gunshot", category="security", minutes_ago=16),
        "uncertain alarmed gunshot": await store_call(
            storage, "Gunshot", category="security", score=0.2, minutes_ago=17
        ),
        "old robin": await store_call(storage, category="wildlife", minutes_ago=7 * DAY_MINUTES + 1),
        "confirmed robin": await store_call(storage, category="wildlife", review=("confirmed", None)),
        "rejected robin": await store_call(storage, category="wildlife", review=("rejected", None)),
    }
    for name in ("alarmed gunshot", "uncertain alarmed gunshot", "alarmed gunshot"):
        await link_alert(storage, calls[name])  # One has two alerts and is still one call.
    return calls


SCOPES = {
    (False, False): ["robin", "configured bird", "alarmed gunshot"],
    (True, False): ["robin", "configured bird", "uncertain robin", "alarmed gunshot", "uncertain alarmed gunshot"],
    (False, True): ["robin", "configured bird", "engine", "chainsaw", "alarmed gunshot"],
    (True, True): [
        "robin", "configured bird", "uncertain robin", "engine", "uncertain engine", "chainsaw", "alarmed gunshot",
        "uncertain alarmed gunshot",
    ],
}


@pytest.mark.parametrize("limit", [1, 2, 3, 200])
@pytest.mark.parametrize("toggles", list(SCOPES))
async def test_the_total_is_the_number_of_calls_reached_by_paging(served, toggles, limit) -> None:
    client, storage = served
    calls = await store_mixture(storage)
    include_uncertain, all_sounds = toggles
    pages = await queue_pages(client, include_uncertain=include_uncertain, all_sounds=all_sounds, limit=limit)
    assert listed(pages) == [calls[name] for name in SCOPES[toggles]]
    assert {page["total"] for page in pages} == {len(SCOPES[toggles])}
    assert pages[0]["scope"] == {
        "include_uncertain": include_uncertain, "all_sounds": all_sounds, "recent_days": 7, "normal_confidence": 0.4,
    }


async def test_the_normal_score_is_the_one_of_the_live_list(served, monkeypatch) -> None:
    client, storage = served
    on_limit = await store_call(storage, score=0.4)
    await store_call(storage, score=0.39)
    assert listed(await queue_pages(client)) == [on_limit]
    from minimappr.main import app

    monkeypatch.setattr(app.state.settings, "detection_min_confidence", 0.3)
    page = await queue_page(client)
    assert (page["total"], page["scope"]["normal_confidence"]) == (2, 0.3)


VOICES = [
    ("Speech", "human"), ("speech", "unknown"), ("Conversation", "unknown"), ("Human vocal", "human"),
    ("Child speech, kid speaking", "wildlife"), ("Homo sapiens", "human"), ("Somebody new", "speech"),
    ("Hubbub, speech noise, speech babble", "unknown"), (" WHISPERING ", "unknown"),
    # What the taxonomy says of these YAMNet classes is "unknown".
    *((label, "unknown") for label in (
        "Choir", "Yodeling", "Chant", "Mantra", "Rapping", "Humming", "Beatboxing", "Vocal music", "A capella", "Opera",
        "Gospel music", "Lullaby", "Cheering",
    )),
]


@pytest.mark.parametrize(("label", "category"), VOICES)
async def test_a_voice_is_in_no_scope_not_even_behind_an_alert(served, label, category) -> None:
    client, storage = served
    voice = await store_call(storage, label, category=category)
    await link_alert(storage, voice)
    page = await queue_page(client, include_uncertain=True, all_sounds=True)
    assert (page["total"], page["calls"]) == (0, [])
    answer = (await client.get(f"{QUEUE}/calls/{voice}", params={"include_uncertain": True, "all_sounds": True})).json()
    assert (answer["call"], answer["not_listed_because"]) == (None, ["voice"])


async def test_an_animal_stays_listed_when_yamnet_also_heard_a_voice(served) -> None:
    client, storage = served
    heard_too = {"yamnet": {"Speech": 0.9, "Humming": 0.8, "Choir": 0.7}}
    animals = [
        await store_call(storage, label, category="wildlife", minutes_ago=index, classifier_scores=heard_too)
        for index, label in enumerate(("Ruby-throated Hummingbird", "Coyote", "Whoop", "Laughter"), start=1)
    ]
    assert listed(await queue_pages(client)) == animals


async def test_a_call_ahead_of_the_servers_clock(served, monkeypatch) -> None:
    client, storage = served
    from minimappr.main import app

    monkeypatch.setattr(app.state.settings, "review_queue_clock_tolerance_seconds", 60.0, raising=False)
    slightly_ahead = await store_call(storage, minutes_ago=-0.9)
    far_ahead = await store_call(storage, minutes_ago=-1.1)
    assert listed(await queue_pages(client)) == [slightly_ahead]
    answer = (await client.get(f"{QUEUE}/calls/{far_ahead}")).json()
    assert (answer["call"]["id"], answer["not_listed_because"]) == (far_ahead, ["ahead_of_clock"])


async def test_the_queue_is_read_beside_the_connection_that_stores_calls(served, monkeypatch) -> None:
    client, storage = served
    call = await store_call(storage)

    def refuse():
        raise AssertionError("the queue was read on the connection that stores calls")

    monkeypatch.setattr(storage, "_require_db", refuse)
    assert listed(await queue_pages(client)) == [call]
    assert (await client.get(f"{QUEUE}/calls/{call}")).json()["not_listed_because"] == []


async def test_a_label_noted_without_a_decision_keeps_the_call_unless_it_is_a_voice(served) -> None:
    client, storage = served
    noted = await store_call(storage, review=("unreviewed", "Veery"))
    voice = await store_call(storage, minutes_ago=20)
    await review_call(storage, voice, "unreviewed", "Conversation")
    without_category = await store_call(storage, minutes_ago=30, review=("unreviewed", "Veery"))
    db = storage._require_db()
    await db.execute("UPDATE detections SET review_label_category = NULL WHERE id = ?", (without_category,))
    await db.commit()
    assert listed(await queue_pages(client, include_uncertain=True, all_sounds=True)) == [noted, without_category]


async def test_calls_that_arrive_or_get_a_decision_between_pages(served, monkeypatch) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 8)]
    stored.append(await store_call(storage, minutes_ago=7 * DAY_MINUTES))  # On the edge of "recent".
    pages = [await queue_page(client, limit=3)]
    await store_call(storage, minutes_ago=0.5)
    await store_call(storage, minutes_ago=5.5)
    await review_call(storage, stored[0], "confirmed")  # Decided from the first page: reached already.
    monkeypatch.setattr(time, "time_ns", lambda: NOW_NS + 60 * MINUTE_NS)
    pages.append(await queue_page(client, limit=3, cursor=pages[0]["next_cursor"]))
    pages.append(await queue_page(client, limit=3, cursor=pages[1]["next_cursor"]))
    assert listed(pages) == stored
    assert [page["total"] for page in pages] == [8, 8, 8]
    assert pages[-1]["next_cursor"] is None


async def test_a_cursor_works_only_with_its_own_toggles(served) -> None:
    client, storage = served
    for _ in range(3):
        await store_call(storage)
    cursor = (await queue_page(client, limit=1))["next_cursor"]
    for params in ({"cursor": cursor, "all_sounds": True}, {"cursor": "nonsense"}):
        answer = await client.get(QUEUE, params=params)
        assert answer.status_code == 400
        assert "start again" in answer.json()["detail"]
    for limit in (0, 100_000):
        assert (await client.get(QUEUE, params={"limit": limit})).status_code == 422


async def test_a_listed_call_says_what_the_list_shows(served) -> None:
    client, storage = served
    gunshot = await store_call(storage, "Gunshot", category="security", score=0.8)
    await link_alert(storage, gunshot)
    (call,) = (await queue_page(client))["calls"]
    assert call == {
        "id": gunshot, "label": "Gunshot", "label_category": "security", "label_confidence": 0.8,
        "timestamp_ns": NOW_NS - 10 * MINUTE_NS, "source_node_id": None, "has_clip": False, "is_alert_linked": True,
        "review_updated_ns": None,
    }


async def test_one_call_says_why_the_queue_does_not_list_it(served) -> None:
    client, storage = served
    calls = await store_mixture(storage)

    async def reasons(name: str, **params: Any) -> list[str]:
        answer = await client.get(f"{QUEUE}/calls/{calls[name]}", params=params)
        assert answer.status_code == 200, answer.text
        assert answer.json()["call"]["id"] == calls[name]
        return answer.json()["not_listed_because"]

    assert await reasons("robin") == []
    assert await reasons("alarmed gunshot") == []
    assert await reasons("uncertain robin") == ["uncertain"]
    assert await reasons("uncertain robin", include_uncertain=True) == []
    assert await reasons("uncertain engine") == ["uncertain", "not_a_bird"]
    assert await reasons("old robin") == ["not_recent"]
    assert await reasons("rejected robin") == ["decided"]
    assert (await client.get(f"{QUEUE}/calls/nobody")).status_code == 404
